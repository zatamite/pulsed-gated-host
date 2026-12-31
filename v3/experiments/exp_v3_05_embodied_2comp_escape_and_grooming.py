"""Volume 3 V3.2 (exp_v3_05): Zero-Shortcut Embodied 2-Comp GF Escape & T1L Eye-Dust Grooming.

Part A — Embodied 2-Comp Active-AP GF Escape (g_gap_rect=3.0, g_axial_gf=0.10, KCL-exact sym ShakB):
  Pixel-driven graded looming (Loom_Expand / Cloud_Dim / Shrink_Contract x 16 flies = B=48, 800 ms,
  graded_noise_mv_std=0.35 mV) wired to zero-shortcut 3-DoF/leg MuJoCo 4.2.0 (`TTMn_L/R` directly
  fire `T2` CTr/FTi jump legs against ground — ZERO thorax jump impulse!).
  3 arms: `chem_only`, `2comp_rect3_ax0.10`, `2comp_rect3_ax0.10_an_silenced`.

Part B — Embodied T1L Eye-Dust Grooming (BM_InOm_L 200 Hz, B=16, 1,000 ms):
  ZERO `groom_hz` flag hack! Real `T1L` ThC/CTr/FTi MN firing rates directly drive the fixed-sign `T1L` leg.
  3 arms: `dust_intact`, `nodust_ctrl`, `dust_proprio_open_loop`.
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
from v3.engine.embodied_fly_v3 import (
    EmbodiedFlyV3Body,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v3_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32_embodied_rosters
from v3.engine.optic_v3 import (
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_05_embodied_2comp_escape_and_grooming.json"

GE = 0.0053
GI = 0.0080
FRAME_STEPS = 20
GRADED_GAIN_HZ = 1000.0
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
ESCAPE_DUR_MS = 800.0
GROOM_DUR_MS = 1000.0


def _loom_radius(frac: float) -> float:
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - np.hypot(u, v)) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def _run_escape_arm(
    arm_name: str,
    use_2comp: bool,
    g_rect: float,
    g_axial: float,
    silence_an: bool,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    gf_idx: list[int],
    ro32: dict[str, Any],
    ro_esc: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 4201,
) -> dict[str, Any]:
    conds = ["Loom_Expand", "Cloud_Dim", "Shrink_Contract"]
    B = len(conds) * n_reps
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(ESCAPE_DUR_MS / fms))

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
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np,
        gap_pairs=gap_pairs if g_rect > 0.0 else None,
        gf_2comp_idx=gf_idx if use_2comp else None,
        silence_idx=ro32["an_idx"] if silence_an else None,
        device=dev, seed=seed,
    )

    f1L = [LaminaL1TrueBioFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1TrueBioFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    sens_idx = ro32["all_sens_idx"]
    n_sens = len(sens_idx)
    sens_t = torch.from_numpy(sens_idx).to(dev)
    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro32["mn36_order"]]
    ttmn_l_t = torch.tensor(ro32["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro32["TTMn_R"], dtype=torch.int64, device=dev)

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_esc}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    z_peak = np.zeros(B, dtype=np.float64)
    air_ms = np.zeros(B, dtype=np.float64)
    takeoff_ms = np.full(B, np.nan, dtype=np.float64)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)

    with EmbodiedFlyV3Body(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds)

        for fi in range(n_frames):
            frac = ((fi + 0.5) * fms) / ESCAPE_DUR_MS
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
            sr = obs_v3_to_sensory_rates_hz(prev_obs)
            sens_mat = build_v3_sensory_rate_matrix(sr, ro32["poi_group_pos"], n_sens, B, LEGS)
            pi, pp = sim.configure_poisson_inputs(sens_t, torch.from_numpy(sens_mat).to(dev), zero_refractory_on_active=True)

            f_mn = torch.zeros((B, 36), dtype=torch.float32, device=dev)
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_mn[:, mi].add_(sf.index_select(0, mt).mean(0))
                if fi >= 50:  # skip first 100 ms
                    for k, t in ro_esc.items():
                        cnt[k].add_(sf.index_select(0, t).mean(0))

            cmds[:, 0:36] = (f_mn / frame_s).cpu().numpy()
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()
            obs = body.step(cmds)
            prev_obs = obs

            z_peak = np.maximum(z_peak, obs[:, 50].astype(np.float64))
            air_now = obs[:, 58] > 0.5
            air_ms += air_now.astype(np.float64) * fms
            first_air = np.isnan(takeoff_ms) & air_now
            takeoff_ms[first_air] = (fi + 1) * fms

    dur_s = (n_frames - 50) * frame_s
    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / (n_frames * frame_s)).cpu().numpy().astype(np.float64)
    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        zp = z_peak[c0:c1]
        am = air_ms[c0:c1]
        to = takeoff_ms[c0:c1]
        to_fin = to[np.isfinite(to)]
        cd: dict[str, Any] = {
            "pop_hz_mean": float(pop_hz[c0:c1].mean()),
            "z_peak_mm_mean": float(zp.mean()),
            "z_peak_mm_median": float(np.median(zp)),
            "z_peak_mm_max": float(zp.max()),
            "z_peak_mm_sd": float(zp.std(ddof=1)),
            "z_peak_mm_trials": [float(x) for x in zp],
            "airborne_flies": int((am > 0.0).sum()),
            "air_ms_mean": float(am.mean()),
            "takeoff_latency_ms_mean": float(to_fin.mean()) if len(to_fin) else None,
        }
        for k in ro_esc:
            vals = cpu[k][c0:c1]
            cd[f"{k}_mean"] = float(vals.mean())
            cd[f"{k}_sd"] = float(vals.std(ddof=1))
            cd[f"{k}_trials"] = [float(x) for x in vals]
        by_cond[cond] = cd

    L, C, S = by_cond["Loom_Expand"], by_cond["Cloud_Dim"], by_cond["Shrink_Contract"]
    print(
        f"  [ESC {arm_name:28s}] z_L/C/S={L['z_peak_mm_mean']:.2f}/{C['z_peak_mm_mean']:.2f}/{S['z_peak_mm_mean']:.2f}mm "
        f"(med={L['z_peak_mm_median']:.2f}, max={L['z_peak_mm_max']:.2f}) | air={L['airborne_flies']}/16 ({L['air_ms_mean']:.1f}ms) "
        f"| GF={L['GF_mean']:.2f} TTMn={L['TTMn_mean']:.2f} PSI={L['PSI_mean']:.2f} pop={L['pop_hz_mean']:.2f}",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "use_2comp": use_2comp,
        "g_gap_rect": g_rect,
        "g_axial_gf": g_axial,
        "an_silenced": silence_an,
        "bounded_under_100mm": bool(float(z_peak.max()) < 100.0 and np.all(np.isfinite(z_peak))),
        "conditions": by_cond,
        "stats": {
            "z_peak_loom_vs_cloud": welch_or_exact(L["z_peak_mm_trials"], C["z_peak_mm_trials"]),
            "z_peak_loom_vs_shrink": welch_or_exact(L["z_peak_mm_trials"], S["z_peak_mm_trials"]),
            "LC4_loom_vs_cloud": welch_or_exact(L["LC4_trials"], C["LC4_trials"]),
            "GF_loom_vs_cloud": welch_or_exact(L["GF_trials"], C["GF_trials"]),
            "TTMn_loom_vs_cloud": welch_or_exact(L["TTMn_trials"], C["TTMn_trials"]),
        },
    }


@torch.no_grad()
def _run_groom_arm(
    arm_name: str,
    dust_hz: float,
    open_loop: bool,
    n: int,
    csrs: dict[str, Any],
    ro32: dict[str, Any],
    dev: torch.device,
    n_flies: int = 16,
    seed: int = 4301,
) -> dict[str, Any]:
    B = n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(GROOM_DUR_MS / fms))

    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI)
    sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], device=dev, seed=seed)

    bm_idx = ro32["BM_InOm_L"]
    sens_idx = ro32["all_sens_idx"]
    n_bm = len(bm_idx)
    n_sens = len(sens_idx)
    poi_all = torch.tensor(np.concatenate([bm_idx, sens_idx]).astype(np.int64), dtype=torch.int64, device=dev)

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro32["mn36_order"]]
    adn_t = torch.tensor(ro32["aDN"], dtype=torch.int64, device=dev)
    ttmn_l_t = torch.tensor(ro32["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro32["TTMn_R"], dtype=torch.int64, device=dev)

    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    t1l_acc = np.zeros((B, 6), dtype=np.float64)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)

    with EmbodiedFlyV3Body(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds)
        rest_sens = build_v3_sensory_rate_matrix(obs_v3_to_sensory_rates_hz(prev_obs), ro32["poi_group_pos"], n_sens, B, LEGS)

        for _fi in range(n_frames):
            sens_mat = rest_sens if open_loop else build_v3_sensory_rate_matrix(obs_v3_to_sensory_rates_hz(prev_obs), ro32["poi_group_pos"], n_sens, B, LEGS)
            rates_np = np.zeros((n_bm + n_sens, B), dtype=np.float32)
            if dust_hz > 0.0:
                rates_np[:n_bm, :] = dust_hz
            rates_np[n_bm:, :] = sens_mat
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_np).to(dev), zero_refractory_on_active=True)

            f_mn = torch.zeros((B, 36), dtype=torch.float32, device=dev)
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                adn_acc.add_(sf.index_select(0, adn_t).mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_mn[:, mi].add_(sf.index_select(0, mt).mean(0))

            mn_hz = (f_mn / frame_s).cpu().numpy()
            cmds[:, 0:36] = mn_hz
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()
            obs = body.step(cmds)
            prev_obs = obs

            prox = obs[:, 55].astype(np.float64)  # T1L head proximity
            prox_max = np.maximum(prox_max, prox)
            prox_acc += prox
            up_acc += obs[:, 54].astype(np.float64)
            t1l_acc += mn_hz[:, 0:6]

    dur_s = GROOM_DUR_MS * 1e-3
    adn_vals = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    pop_vals = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    t1l_mean = t1l_acc / n_frames
    print(
        f"  [GRM {arm_name:24s}] prox_max={prox_max.mean():.3f} (sd={prox_max.std(ddof=1):.3f}) "
        f"| prox_mean={float((prox_acc/n_frames).mean()):.3f} | up={float((up_acc/n_frames).mean()):.3f} "
        f"| aDN={adn_vals.mean():.1f}Hz | T1L(pro/lev/flx)={t1l_mean[:,0].mean():.1f}/{t1l_mean[:,2].mean():.1f}/{t1l_mean[:,4].mean():.1f}Hz | pop={pop_vals.mean():.2f}",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "dust_hz": dust_hz,
        "open_loop": open_loop,
        "pop_hz_mean": float(pop_vals.mean()),
        "t1l_prox_max_mean": float(prox_max.mean()),
        "t1l_prox_max_sd": float(prox_max.std(ddof=1)),
        "t1l_prox_max_trials": [float(x) for x in prox_max],
        "t1l_prox_mean": float((prox_acc / n_frames).mean()),
        "upright_frac_mean": float((up_acc / n_frames).mean()),
        "aDN_hz_mean": float(adn_vals.mean()),
        "aDN_hz_trials": [float(x) for x in adn_vals],
        "T1L_rates_hz": {
            "ThC_pro": float(t1l_mean[:, 0].mean()),
            "ThC_ret": float(t1l_mean[:, 1].mean()),
            "CTr_lev": float(t1l_mean[:, 2].mean()),
            "CTr_dep": float(t1l_mean[:, 3].mean()),
            "FTi_flex": float(t1l_mean[:, 4].mean()),
            "FTi_ext": float(t1l_mean[:, 5].mean()),
        },
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.05] Loading MaleCNS v1.0 min_w=1 + Job 48/55 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    ro32 = load_v32_embodied_rosters(raw)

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
        "DLMn_ab": torch.tensor(ro32["DLMn_ab"], dtype=torch.int64, device=dev),
    }

    print("[V3.05] Part A: Embodied 2-Comp Active-AP GF Escape (T2 leg jump, zero thorax force)...", flush=True)
    esc_arms = {
        "chem_only": _run_escape_arm("chem_only", False, 0.0, 0.5, False, n, csrs, eye, gap_pairs, gf_idx, ro32, ro_esc, dev, seed=4201),
        "2comp_rect3_ax0.10": _run_escape_arm("2comp_rect3_ax0.10", True, 3.0, 0.10, False, n, csrs, eye, gap_pairs, gf_idx, ro32, ro_esc, dev, seed=4202),
        "2comp_rect3_ax0.10_an_silenced": _run_escape_arm("2comp_rect3_ax0.10_an_silenced", True, 3.0, 0.10, True, n, csrs, eye, gap_pairs, gf_idx, ro32, ro_esc, dev, seed=4203),
    }
    ec = esc_arms["chem_only"]["conditions"]["Loom_Expand"]
    e2 = esc_arms["2comp_rect3_ax0.10"]["conditions"]["Loom_Expand"]
    ea = esc_arms["2comp_rect3_ax0.10_an_silenced"]["conditions"]["Loom_Expand"]
    esc_h2h = {
        "2comp_vs_chem_z_peak": welch_or_exact(e2["z_peak_mm_trials"], ec["z_peak_mm_trials"]),
        "2comp_vs_chem_TTMn": welch_or_exact(e2["TTMn_trials"], ec["TTMn_trials"]),
        "2comp_vs_chem_PSI": welch_or_exact(e2["PSI_trials"], ec["PSI_trials"]),
        "an_sil_vs_2comp_GF": welch_or_exact(ea["GF_trials"], e2["GF_trials"]),
        "an_sil_vs_2comp_z_peak": welch_or_exact(ea["z_peak_mm_trials"], e2["z_peak_mm_trials"]),
    }

    print("[V3.05] Part B: Embodied T1L Eye-Dust Grooming (ZERO groom_hz flag hack)...", flush=True)
    grm_arms = {
        "dust_intact": _run_groom_arm("dust_intact", 200.0, False, n, csrs, ro32, dev, seed=4301),
        "nodust_ctrl": _run_groom_arm("nodust_ctrl", 0.0, False, n, csrs, ro32, dev, seed=4302),
        "dust_proprio_open_loop": _run_groom_arm("dust_proprio_open_loop", 200.0, True, n, csrs, ro32, dev, seed=4303),
    }
    gd, gn, go = grm_arms["dust_intact"], grm_arms["nodust_ctrl"], grm_arms["dust_proprio_open_loop"]
    grm_h2h = {
        "dust_vs_nodust_prox_max": welch_or_exact(gd["t1l_prox_max_trials"], gn["t1l_prox_max_trials"]),
        "dust_vs_nodust_aDN": welch_or_exact(gd["aDN_hz_trials"], gn["aDN_hz_trials"]),
        "dust_vs_open_loop_prox_max": welch_or_exact(gd["t1l_prox_max_trials"], go["t1l_prox_max_trials"]),
        "dust_vs_open_loop_aDN": welch_or_exact(gd["aDN_hz_trials"], go["aDN_hz_trials"]),
    }

    out = {
        "schema_version": "exp_v3_05_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32_3dof_zero_shortcut",
        "part_a_escape": {
            "arms": esc_arms,
            "h2h_stats": esc_h2h,
            "all_bounded": all(a["bounded_under_100mm"] for a in esc_arms.values()),
        },
        "part_b_grooming": {
            "arms": grm_arms,
            "h2h_stats": grm_h2h,
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.05] ESC_BOUNDED={out['part_a_escape']['all_bounded']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
