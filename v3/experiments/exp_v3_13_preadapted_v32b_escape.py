"""Volume 3 V3.2c (exp_v3_13): Pre-Adapted Embodied 2-Comp GF Escape (Cooperative Hill n=2 TTMn).

Fixes the two clean experimental confounds surfaced by `exp_v3_09`:
  1. `Shrink_Contract` started cold with a huge dark disc (`r = 0.95`) at `t = 0`, causing an
     artificial OFF-flash jump (`z_peak = 2.81 mm` at `t = 20 ms`). Fixed with a standard `250 ms`
     (`125` frame) static pre-adaptation hold showing each condition's own initial static frame
     (`r = 0.05` Loom, `0.0` bright Cloud, static `r = 0.95` dark disc Shrink) before `t = 0`.
  2. `mujoco_fly_v32b_worker.py` had a single-spike hair-trigger `TTMn` step (`tau_j = 6 ms`,
     `if act_ttmn > 0.15`), causing brief `Cloud_Dim` micro-hops (`14–16/16`). Replaced with
     `EmbodiedFlyV32cBody` (`tau_j = 14 ms` + smooth `Hill n = 2`, zero `if > 0.15` step).

Zero thorax shortcuts, zero backprop, `@torch.no_grad()`, zero per-edge edits.
4 causal arms (`Loom_Expand / Cloud_Dim / Shrink_Contract x 16 = B = 48`, `250 ms` adapt + `800 ms` test):
  1. `chem_only_a0`              (alpha=0.00, use_2comp=False, g_rect=0.0)
  2. `2comp_rect3_ax0.10_a0`     (alpha=0.00, raw connectome + 10 ms traces)
  3. `2comp_rect3_ax0.10_a60`    (alpha=0.60 [0.4,5.0] vnc_motor + 10 ms traces)
  4. `2comp_rect3_ax0.10_an_sil_a0` (alpha=0.00, AN silenced)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.job52_rosters import LEGS
from v2.engine.optic_eye_map import LaminaL1TrueBioFilter
from v3.engine.embodied_fly_v32c import (
    EmbodiedFlyV32cBody,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v32b_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.optic_v3 import (
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_13_preadapted_v32b_escape.json"

GE = 0.0053
GI = 0.0075
SENS_GAIN = 0.05
FRAME_STEPS = 20
DS_FRAMES = 5
GRADED_GAIN_HZ = 1000.0
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
ADAPT_DUR_MS = 250.0
ESCAPE_DUR_MS = 800.0


def _loom_radius(frac: float) -> float:
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - np.hypot(u, v)) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


def _scale_csr_rows_by_motor_rin(
    raw: dict[str, Any], alpha: float, lo: float, hi: float, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device), {"alpha": 0.0, "lo": 1.0, "hi": 1.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** alpha, lo, hi).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha), "lo": float(lo), "hi": float(hi), "deg_med": deg_med,
        "scale_min": float(scale[vm].min()), "scale_med": float(np.median(scale[vm])), "scale_max": float(scale[vm].max()),
    }
    print(f"  [R_in scaling] {meta}", flush=True)
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device), meta


def _pool_top2(pool_counts: torch.Tensor, frame_s: float) -> torch.Tensor:
    rates = pool_counts / frame_s
    k = min(2, int(rates.shape[0]))
    return torch.topk(rates, k=k, dim=0).values.mean(dim=0)


@torch.no_grad()
def _run_escape_arm(
    arm_name: str,
    use_2comp: bool,
    g_rect: float,
    g_axial: float,
    silence_an: bool,
    alpha_rin: float,
    save_traces: bool,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    gf_idx: list[int],
    ro: dict[str, Any],
    ro_esc: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 6301,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    conds = ["Loom_Expand", "Cloud_Dim", "Shrink_Contract"]
    B = len(conds) * n_reps
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_adapt = int(round(ADAPT_DUR_MS / fms))
    n_stim = int(round(ESCAPE_DUR_MS / fms))
    n_tot = n_adapt + n_stim
    n_ds = n_stim // DS_FRAMES

    l1L, u1L, v1L = eye["l1_L"]
    l1R, u1R, v1R = eye["l1_R"]
    l2L, u2L, v2L = eye["l2_L"]
    l2R, u2R, v2R = eye["l2_R"]
    l3L, u3L, v3L = eye["l3_L"]
    l3R, u3R, v3R = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        g_gap=0.0, g_gap_ohmic=0.0, g_gap_rect=g_rect, rect_gap_symmetric=True,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        g_axial_gf=g_axial, ap_peak_mv=20.0, ap_dur_ms=0.8,
    )
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np,
        gap_pairs=gap_pairs if g_rect > 0.0 else None,
        gf_2comp_idx=gf_idx if use_2comp else None,
        silence_idx=ro["an_idx"] if silence_an else None,
        device=dev, seed=seed,
    )

    f1L = [LaminaL1TrueBioFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1TrueBioFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    sens_t = torch.from_numpy(sens_idx).to(dev)
    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro["mn36_order"]]
    ttmn_l_t = torch.tensor(ro["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro["TTMn_R"], dtype=torch.int64, device=dev)

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_esc}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    z_peak = np.zeros(B, dtype=np.float64)
    air_ms = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    takeoff_ms = np.full(B, np.nan, dtype=np.float64)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)

    if save_traces:
        ds_com = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_rpy = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_jpos = np.zeros((n_ds, B, 18), dtype=np.float32)
        ds_tf = np.zeros((n_ds, B, 6), dtype=np.float32)
        ds_ttmn = np.zeros((n_ds, B), dtype=np.float32)

    with EmbodiedFlyV32cBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds)

        for fi in range(n_tot):
            in_stim = (fi >= n_adapt)
            if not in_stim:
                # Standard static pre-adaptation hold: initial visual frame of each condition!
                r_exp = _loom_radius(0.0)
                r_shr = _loom_radius(1.0)
                area_dim = 0.0
            else:
                frac = ((fi - n_adapt + 0.5) * fms) / ESCAPE_DUR_MS
                r_exp = _loom_radius(frac)
                r_shr = _loom_radius(1.0 - frac)
                area_dim = float(min(1.0, math.pi * (r_exp ** 2) / 4.0))

            mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
            for ci, cond in enumerate(conds):
                b0, b1 = ci * n_reps, (ci + 1) * n_reps
                if cond == "Loom_Expand":
                    d1L, d1R = _disc_dark(u1L, v1L, r_exp), _disc_dark(u1R, v1R, r_exp)
                    d2L, d2R = _disc_dark(u2L, v2L, r_exp), _disc_dark(u2R, v2R, r_exp)
                    d3L, d3R = _disc_dark(u3L, v3L, r_exp), _disc_dark(u3R, v3R, r_exp)
                elif cond == "Cloud_Dim":
                    d1L, d1R = np.full(len(l1L), area_dim, np.float32), np.full(len(l1R), area_dim, np.float32)
                    d2L, d2R = np.full(len(l2L), area_dim, np.float32), np.full(len(l2R), area_dim, np.float32)
                    d3L, d3R = np.full(len(l3L), area_dim, np.float32), np.full(len(l3R), area_dim, np.float32)
                else:
                    d1L, d1R = _disc_dark(u1L, v1L, r_shr), _disc_dark(u1R, v1R, r_shr)
                    d2L, d2R = _disc_dark(u2L, v2L, r_shr), _disc_dark(u2R, v2R, r_shr)
                    d3L, d3R = _disc_dark(u3L, v3L, r_shr), _disc_dark(u3R, v3R, r_shr)
                r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
                r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
                r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
                col = np.concatenate([
                    r1L * L1_DEPOL_MV, r1R * L1_DEPOL_MV,
                    r2L * L2_DEPOL_MV, r2R * L2_DEPOL_MV,
                    r3L * L3_DEPOL_MV, r3R * L3_DEPOL_MV,
                ], axis=0)
                mat[:, b0:b1] = col[:, None]

            g_mv = torch.from_numpy(mat).to(dev)
            sr = obs_v32b_to_sensory_rates_hz(prev_obs, sens_gain=SENS_GAIN)
            sens_mat = build_v3_sensory_rate_matrix(sr, ro["poi_group_pos"], n_sens, B, LEGS)
            pi, pp = sim.configure_poisson_inputs(sens_t, torch.from_numpy(sens_mat).to(dev), zero_refractory_on_active=True)

            f_counts = [torch.zeros((len(mt), B), dtype=torch.float32, device=dev) for mt in mn36_t]
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
                sf = spk.to(torch.float32)
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))
                if in_stim:
                    pop_acc.add_(sf.mean(0))
                    for k, t in ro_esc.items():
                        cnt[k].add_(sf.index_select(0, t).mean(0))

            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                mn_hz[:, mi] = _pool_top2(f_counts[mi], frame_s).cpu().numpy()
            cmds[:, 0:36] = mn_hz
            tt_l = (f_tl / frame_s).cpu().numpy()
            tt_r = (f_tr / frame_s).cpu().numpy()
            cmds[:, 36] = tt_l
            cmds[:, 37] = tt_r
            obs = body.step(cmds)
            prev_obs = obs

            if in_stim:
                sf_i = fi - n_adapt
                z_peak = np.maximum(z_peak, obs[:, 50].astype(np.float64))
                up_acc += obs[:, 54].astype(np.float64)
                air_now = obs[:, 58] > 0.5
                air_ms += air_now.astype(np.float64) * fms
                first_air = np.isnan(takeoff_ms) & air_now
                takeoff_ms[first_air] = (sf_i + 1) * fms

                bi = sf_i // DS_FRAMES
                if save_traces and bi < n_ds:
                    ds_com[bi] += obs[:, 48:51] / DS_FRAMES
                    ds_rpy[bi] += obs[:, 51:54] / DS_FRAMES
                    ds_jpos[bi] += obs[:, 0:18] / DS_FRAMES
                    ds_tf[bi] += obs[:, 36:42] / DS_FRAMES
                    ds_ttmn[bi] += (0.5 * (tt_l + tt_r)) / DS_FRAMES

    dur_s = n_stim * frame_s
    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    up_frac = up_acc / n_stim
    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        zp = z_peak[c0:c1]
        am = air_ms[c0:c1]
        to = takeoff_ms[c0:c1]
        to_fin = to[np.isfinite(to)]
        cd: dict[str, Any] = {
            "pop_hz_mean": float(pop_hz[c0:c1].mean()),
            "upright_frac_mean": float(up_frac[c0:c1].mean()),
            "z_peak_mm_mean": float(zp.mean()),
            "z_peak_mm_median": float(np.median(zp)),
            "z_peak_mm_max": float(zp.max()),
            "z_peak_mm_sd": float(zp.std(ddof=1)),
            "z_peak_mm_trials": [float(x) for x in zp],
            "airborne_flies": int((am > 0.0).sum()),
            "air_ms_mean": float(am.mean()),
            "air_ms_sd": float(am.std(ddof=1)),
            "air_ms_trials": [float(x) for x in am],
            "takeoff_latency_ms_mean": float(to_fin.mean()) if len(to_fin) else None,
        }
        for k in ro_esc:
            vals = cpu[k][c0:c1]
            cd[f"{k}_mean"] = float(vals.mean())
            cd[f"{k}_sd"] = float(vals.std(ddof=1))
            cd[f"{k}_trials"] = [float(x) for x in vals]
        if save_traces:
            med_lane = c0 + int(np.argsort(zp)[n_reps // 2])
            cd["traces_10ms"] = {
                "lane_global_idx": int(med_lane),
                "com_mean_mm": np.round(ds_com[:, c0:c1, :].mean(axis=1), 3).tolist(),
                "com_rep_mm": np.round(ds_com[:, med_lane, :], 3).tolist(),
                "rpy_rep_rad": np.round(ds_rpy[:, med_lane, :], 4).tolist(),
                "jpos_rep_rad": np.round(ds_jpos[:, med_lane, :], 4).tolist(),
                "tars_bw_rep": np.round(ds_tf[:, med_lane, :], 3).tolist(),
                "ttmn_hz_mean": np.round(ds_ttmn[:, c0:c1].mean(axis=1), 2).tolist(),
                "ttmn_hz_rep": np.round(ds_ttmn[:, med_lane], 2).tolist(),
            }
        by_cond[cond] = cd

    L, C, S = by_cond["Loom_Expand"], by_cond["Cloud_Dim"], by_cond["Shrink_Contract"]
    print(
        f"  [ESC13 {arm_name:28s}] z_L/C/S={L['z_peak_mm_mean']:.2f}/{C['z_peak_mm_mean']:.2f}/{S['z_peak_mm_mean']:.2f}mm "
        f"| air_L/C/S={L['airborne_flies']}/{C['airborne_flies']}/{S['airborne_flies']} ({L['air_ms_mean']:.1f}/{C['air_ms_mean']:.1f}/{S['air_ms_mean']:.1f}ms) "
        f"| GF={L['GF_mean']:.2f}/{C['GF_mean']:.2f}/{S['GF_mean']:.2f} TTMn={L['TTMn_mean']:.2f}/{C['TTMn_mean']:.2f}/{S['TTMn_mean']:.2f} PSI={L['PSI_mean']:.2f} "
        f"up_L={L['upright_frac_mean']:.2f} pop={L['pop_hz_mean']:.2f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "use_2comp": use_2comp,
        "g_gap_rect": g_rect,
        "g_axial_gf": g_axial,
        "an_silenced": silence_an,
        "alpha_rin": alpha_rin,
        "sens_gain": SENS_GAIN,
        "adapt_dur_ms": ADAPT_DUR_MS,
        "bounded_under_100mm": bool(float(z_peak.max()) < 100.0 and np.all(np.isfinite(z_peak))),
        "conditions": by_cond,
        "stats": {
            "z_peak_loom_vs_cloud": welch_or_exact(L["z_peak_mm_trials"], C["z_peak_mm_trials"]),
            "z_peak_loom_vs_shrink": welch_or_exact(L["z_peak_mm_trials"], S["z_peak_mm_trials"]),
            "air_ms_loom_vs_cloud": welch_or_exact(L["air_ms_trials"], C["air_ms_trials"]),
            "air_ms_loom_vs_shrink": welch_or_exact(L["air_ms_trials"], S["air_ms_trials"]),
            "LC4_loom_vs_cloud": welch_or_exact(L["LC4_trials"], C["LC4_trials"]),
            "GF_loom_vs_cloud": welch_or_exact(L["GF_trials"], C["GF_trials"]),
            "GF_loom_vs_shrink": welch_or_exact(L["GF_trials"], S["GF_trials"]),
            "TTMn_loom_vs_cloud": welch_or_exact(L["TTMn_trials"], C["TTMn_trials"]),
            "TTMn_loom_vs_shrink": welch_or_exact(L["TTMn_trials"], S["TTMn_trials"]),
            "PSI_loom_vs_cloud": welch_or_exact(L["PSI_trials"], C["PSI_trials"]),
        },
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)

    print("[V3.13] Loading MaleCNS v1.0 min_w=1 + Job 48/55 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    ro = load_v32b_embodied_rosters(raw)

    mp = j48["section_3_shakb_giant_fiber_escape"]["matched_lr_pairs_for_w_gap"]
    gf_l, gf_r = id_to_idx[int(mp["DNp01_GF"]["L"][0])], id_to_idx[int(mp["DNp01_GF"]["R"][0])]
    ttmn_l, ttmn_r = id_to_idx[int(mp["TTMn"]["L"][0])], id_to_idx[int(mp["TTMn"]["R"][0])]
    psi_l, psi_r = id_to_idx[int(mp["PSI"]["L"][0])], id_to_idx[int(mp["PSI"]["R"][0])]
    gci_l = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["L"]]
    gci_r = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["R"]]
    gf_idx = [gf_l, gf_r]
    gap_pairs: list[tuple[int, int, bool]] = [(gf_l, ttmn_l, True), (gf_r, ttmn_r, True), (gf_l, psi_l, True), (gf_r, psi_r, True)]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))

    ro_esc = {
        "LPLC2": torch.tensor(mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "LC4": torch.tensor(mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "GF": torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev),
        "TTMn": torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev),
        "PSI": torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev),
        "DLMn_ab": torch.tensor(ro["DLMn_ab"], dtype=torch.int64, device=dev),
    }

    arms: dict[str, Any] = {}
    csrs_a0, rin_a0 = _scale_csr_rows_by_motor_rin(raw, 0.0, 1.0, 1.0, dev)
    arms["chem_only_a0"] = _run_escape_arm(
        "chem_only_a0", False, 0.0, 0.5, False, 0.0, False,
        n, csrs_a0, eye, gap_pairs, gf_idx, ro, ro_esc, dev, seed=6301,
    )
    arms["2comp_rect3_ax0.10_a0"] = _run_escape_arm(
        "2comp_rect3_ax0.10_a0", True, 3.0, 0.10, False, 0.0, True,
        n, csrs_a0, eye, gap_pairs, gf_idx, ro, ro_esc, dev, seed=6302,
    )
    arms["2comp_rect3_ax0.10_an_sil_a0"] = _run_escape_arm(
        "2comp_rect3_ax0.10_an_sil_a0", True, 3.0, 0.10, True, 0.0, False,
        n, csrs_a0, eye, gap_pairs, gf_idx, ro, ro_esc, dev, seed=6304,
    )
    del csrs_a0

    csrs_a60, rin_a60 = _scale_csr_rows_by_motor_rin(raw, 0.60, 0.4, 5.0, dev)
    arms["2comp_rect3_ax0.10_a60"] = _run_escape_arm(
        "2comp_rect3_ax0.10_a60", True, 3.0, 0.10, False, 0.60, True,
        n, csrs_a60, eye, gap_pairs, gf_idx, ro, ro_esc, dev, seed=6303,
    )
    del csrs_a60

    ec = arms["chem_only_a0"]["conditions"]["Loom_Expand"]
    e0 = arms["2comp_rect3_ax0.10_a0"]["conditions"]["Loom_Expand"]
    e6 = arms["2comp_rect3_ax0.10_a60"]["conditions"]["Loom_Expand"]
    ea = arms["2comp_rect3_ax0.10_an_sil_a0"]["conditions"]["Loom_Expand"]
    h2h = {
        "2comp_a0_vs_chem_z_peak": welch_or_exact(e0["z_peak_mm_trials"], ec["z_peak_mm_trials"]),
        "2comp_a0_vs_chem_TTMn": welch_or_exact(e0["TTMn_trials"], ec["TTMn_trials"]),
        "2comp_a0_vs_chem_PSI": welch_or_exact(e0["PSI_trials"], ec["PSI_trials"]),
        "a60_vs_a0_z_peak": welch_or_exact(e6["z_peak_mm_trials"], e0["z_peak_mm_trials"]),
        "a60_vs_a0_TTMn": welch_or_exact(e6["TTMn_trials"], e0["TTMn_trials"]),
        "an_sil_vs_a0_GF": welch_or_exact(ea["GF_trials"], e0["GF_trials"]),
        "an_sil_vs_a0_TTMn": welch_or_exact(ea["TTMn_trials"], e0["TTMn_trials"]),
        "an_sil_vs_a0_z_peak": welch_or_exact(ea["z_peak_mm_trials"], e0["z_peak_mm_trials"]),
    }

    all_bounded = all(a["bounded_under_100mm"] for a in arms.values())
    out = {
        "schema_version": "exp_v3_13_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32c_hill2_ttmn_zero_shortcut",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI, "sens_gain": SENS_GAIN, "readout": "top2",
            "adapt_dur_ms": ADAPT_DUR_MS, "dur_ms": ESCAPE_DUR_MS, "tau_j_ms": 14.0, "ttmn_hill_n": 2,
            "n_reps": 16, "rin_a0": rin_a0, "rin_a60": rin_a60,
        },
        "arms": arms,
        "h2h_stats": h2h,
        "all_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.13] ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
