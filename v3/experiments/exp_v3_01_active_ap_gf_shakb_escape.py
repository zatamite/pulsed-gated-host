"""Volume 3 V3.1 (exp_v3_01): 2-Compartment Active-AP GF + KCL-Exact Symmetric ShakB Escape.

Tests whether adding a realistic 2-compartment Giant Fiber (`v_dend` + active axonal AP
clamped at `+20 mV` for `0.8 ms`, `g_axial_gf=0.5`) rescues KCL-exact symmetric rectifying
`ShakB` escape (`GF -> TTMn / PSI`) that collapsed in Volume 2 V2.3 (`exp_v2_06`: GF 2.05->0.00 Hz).

Two head-to-head parts (zero backprop, @torch.no_grad(), zero per-edge weight edits):
  Part A — Direct `LPLC2 + LC4` burst latency probe (`t=50..150 ms`, `B=16`, `250 ms`):
           Measures `GF -> TTMn` and `GF -> PSI` spike latency (`< 5 ms` biological target).
  Part B — Pixel-driven graded looming escape (`Loom / Cloud / Shrink / Static_Bright`,
           `n_reps=16`, `B=64`, `800 ms`, `graded_noise_mv_std=0.35 mV`).

Both parts sweep:
  chem_only, 1comp_sym_ohm0_rect5.0,
  2comp_sym_ohm0_rect{1.5, 3.0, 5.0, 8.0}, and 2comp_sym_ohm0.5_rect5.0.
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
from v3.engine.optic_v3 import (
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v2.engine.optic_eye_map import LaminaL1TrueBioFilter
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_01_active_ap_gf_shakb_escape.json"

FRAME_STEPS = 20
GE = 0.0053
GI = 0.0080
GRADED_GAIN_HZ = 1000.0
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
LOOM_DUR_MS = 800.0
G_AXIAL_GF = 0.5
AP_PEAK_MV = 20.0
AP_DUR_MS = 0.8

ARMS: list[tuple[str, bool, float, float]] = [
    ("chem_only", False, 0.0, 0.0),
    ("1comp_sym_ohm0.0_rect5.0", False, 0.0, 5.0),
    ("2comp_sym_ohm0.0_rect1.5", True, 0.0, 1.5),
    ("2comp_sym_ohm0.0_rect3.0", True, 0.0, 3.0),
    ("2comp_sym_ohm0.0_rect5.0", True, 0.0, 5.0),
    ("2comp_sym_ohm0.0_rect8.0", True, 0.0, 8.0),
    ("2comp_sym_ohm0.5_rect5.0", True, 0.5, 5.0),
]


def _loom_radius(frac: float) -> float:
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - np.hypot(u, v)) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def _run_latency_arm(
    label: str,
    use_2comp: bool,
    g_ohm: float,
    g_rect: float,
    n: int,
    csrs: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    gf_idx: list[int],
    lplc2_lc4_idx: np.ndarray,
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 3101,
) -> dict[str, Any]:
    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        g_gap=0.0, g_gap_ohmic=g_ohm, g_gap_rect=g_rect, rect_gap_symmetric=True,
        g_axial_gf=G_AXIAL_GF, ap_peak_mv=AP_PEAK_MV, ap_dur_ms=AP_DUR_MS,
    )
    sim = V3BiophysicalSimulator(
        n, n_reps, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        gap_pairs=gap_pairs if (g_ohm > 0.0 or g_rect > 0.0) else None,
        gf_2comp_idx=gf_idx if use_2comp else None,
        device=dev, seed=seed,
    )
    dt = params.dt
    st_on = int(round(50.0 / dt))
    st_off = int(round(150.0 / dt))
    st_tot = int(round(250.0 / dt))
    stim_dur_s = (st_tot - st_on) * dt * 1e-3

    poi_t = torch.from_numpy(lplc2_lc4_idx).to(dev)
    rates = torch.full((len(lplc2_lc4_idx), n_reps), 200.0, dtype=torch.float32, device=dev)
    pi, pp = sim.configure_poisson_inputs(poi_t, rates)

    first_gf = np.full(n_reps, np.nan, dtype=np.float64)
    first_ttmn = np.full(n_reps, np.nan, dtype=np.float64)
    first_psi = np.full(n_reps, np.nan, dtype=np.float64)
    cnt = {k: torch.zeros(n_reps, dtype=torch.float32, device=dev) for k in ("GF", "TTMn", "PSI", "AMMC_A1", "DLMn_ab")}

    for st in range(st_tot):
        spk = sim.step(pi, pp) if (st_on <= st < st_off) else sim.step(None, None)
        if st >= st_on:
            t_rel_ms = (st - st_on + 1) * dt
            sf = spk.to(torch.float32)
            for k in cnt:
                cnt[k].add_(sf.index_select(0, ro[k]).mean(0))
            gf_hit = (spk.index_select(0, ro["GF"]).any(0)).cpu().numpy()
            tt_hit = (spk.index_select(0, ro["TTMn"]).any(0)).cpu().numpy()
            ps_hit = (spk.index_select(0, ro["PSI"]).any(0)).cpu().numpy()
            first_gf[np.isnan(first_gf) & gf_hit] = t_rel_ms
            first_ttmn[np.isnan(first_ttmn) & tt_hit] = t_rel_ms
            first_psi[np.isnan(first_psi) & ps_hit] = t_rel_ms

    d_ttmn = first_ttmn - first_gf
    d_psi = first_psi - first_gf
    fin_gf = first_gf[np.isfinite(first_gf)]
    fin_tt = first_ttmn[np.isfinite(first_ttmn)]
    fin_ps = first_psi[np.isfinite(first_psi)]
    fin_dtt = d_ttmn[np.isfinite(d_ttmn)]
    fin_dps = d_psi[np.isfinite(d_psi)]

    rates_out = {k: (v / stim_dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    res = {
        "label": label,
        "use_2comp_gf": use_2comp,
        "g_gap_ohmic": g_ohm,
        "g_gap_rect": g_rect,
        "n_reps": n_reps,
        "gf_responders": int(len(fin_gf)),
        "ttmn_responders": int(len(fin_tt)),
        "psi_responders": int(len(fin_ps)),
        "gf_lat_ms_mean": float(fin_gf.mean()) if len(fin_gf) else None,
        "ttmn_lat_ms_mean": float(fin_tt.mean()) if len(fin_tt) else None,
        "psi_lat_ms_mean": float(fin_ps.mean()) if len(fin_ps) else None,
        "gf_to_ttmn_ms_mean": float(fin_dtt.mean()) if len(fin_dtt) else None,
        "gf_to_ttmn_ms_sd": float(fin_dtt.std(ddof=1)) if len(fin_dtt) > 1 else None,
        "gf_to_ttmn_trials": [float(x) for x in fin_dtt],
        "gf_to_psi_ms_mean": float(fin_dps.mean()) if len(fin_dps) else None,
        "gf_to_psi_ms_sd": float(fin_dps.std(ddof=1)) if len(fin_dps) > 1 else None,
        "gf_to_psi_trials": [float(x) for x in fin_dps],
        "GF_hz_mean": float(rates_out["GF"].mean()),
        "GF_hz_sd": float(rates_out["GF"].std(ddof=1)),
        "TTMn_hz_mean": float(rates_out["TTMn"].mean()),
        "TTMn_hz_sd": float(rates_out["TTMn"].std(ddof=1)),
        "TTMn_trials": [float(x) for x in rates_out["TTMn"]],
        "PSI_hz_mean": float(rates_out["PSI"].mean()),
        "PSI_hz_sd": float(rates_out["PSI"].std(ddof=1)),
        "PSI_trials": [float(x) for x in rates_out["PSI"]],
        "AMMC_A1_hz_mean": float(rates_out["AMMC_A1"].mean()),
        "DLMn_ab_hz_mean": float(rates_out["DLMn_ab"].mean()),
        "ttmn_sub_5ms_pass": bool(len(fin_dtt) >= (n_reps // 2) and float(fin_dtt.mean()) < 5.0),
        "psi_sub_5ms_pass": bool(len(fin_dps) >= (n_reps // 2) and float(fin_dps.mean()) < 5.0),
    }
    tt_s = f"{res['gf_to_ttmn_ms_mean']:5.2f}ms" if res["gf_to_ttmn_ms_mean"] is not None else "  NONE "
    ps_s = f"{res['gf_to_psi_ms_mean']:5.2f}ms" if res["gf_to_psi_ms_mean"] is not None else "  NONE "
    print(
        f"  [LAT {label:24s}] GF={res['GF_hz_mean']:5.1f}Hz ({res['gf_responders']:2d}/16) "
        f"| TTMn={res['TTMn_hz_mean']:5.1f}Hz ({res['ttmn_responders']:2d}/16, d={tt_s}) "
        f"| PSI={res['PSI_hz_mean']:5.1f}Hz ({res['psi_responders']:2d}/16, d={ps_s}) "
        f"| AMMC={res['AMMC_A1_hz_mean']:4.1f} | DLMn={res['DLMn_ab_hz_mean']:5.1f}",
        flush=True,
    )
    del sim
    return res


@torch.no_grad()
def _run_loom_arm(
    label: str,
    use_2comp: bool,
    g_ohm: float,
    g_rect: float,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    gf_idx: list[int],
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 3201,
) -> dict[str, Any]:
    conds = ["Loom_Expand", "Cloud_Dim", "Shrink_Contract", "Static_Bright"]
    B = len(conds) * n_reps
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
        g_gap=0.0, g_gap_ohmic=g_ohm, g_gap_rect=g_rect, rect_gap_symmetric=True,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        g_axial_gf=G_AXIAL_GF, ap_peak_mv=AP_PEAK_MV, ap_dur_ms=AP_DUR_MS,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np,
        gap_pairs=gap_pairs if (g_ohm > 0.0 or g_rect > 0.0) else None,
        gf_2comp_idx=gf_idx if use_2comp else None,
        device=dev, seed=seed,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    f1L = [LaminaL1TrueBioFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1TrueBioFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    n_steps = int(round(LOOM_DUR_MS / dt))
    start_st = int(round(100.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for c0_st in range(0, n_steps, FRAME_STEPS):
        frac = ((c0_st + 0.5 * FRAME_STEPS) * dt) / LOOM_DUR_MS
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
            elif cond == "Shrink_Contract":
                d1L, d1R = _disc_dark(u1L, v1L, r_shr), _disc_dark(u1R, v1R, r_shr)
                d2L, d2R = _disc_dark(u2L, v2L, r_shr), _disc_dark(u2R, v2R, r_shr)
                d3L, d3R = _disc_dark(u3L, v3L, r_shr), _disc_dark(u3R, v3R, r_shr)
            else:
                d1L, d1R = np.zeros(len(l1L), np.float32), np.zeros(len(l1R), np.float32)
                d2L, d2R = np.zeros(len(l2L), np.float32), np.zeros(len(l2R), np.float32)
                d3L, d3R = np.zeros(len(l3L), np.float32), np.zeros(len(l3R), np.float32)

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
        for st in range(c0_st, min(c0_st + FRAME_STEPS, n_steps)):
            spk = sim.step(None, None, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
            if st >= start_st:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k, t in ro.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)

    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {"pop_hz": float(pop_hz[c0:c1].mean()), "pop_sd": float(pop_hz[c0:c1].std(ddof=1))}
        for k in ro:
            vals = cpu[k][c0:c1]
            cd[f"{k}_mean"] = float(vals.mean())
            cd[f"{k}_sd"] = float(vals.std(ddof=1))
            cd[f"{k}_trials"] = [float(x) for x in vals]
        by_cond[cond] = cd

    st_out = {}
    for k in ("LPLC2", "LC4", "GF", "TTMn", "PSI", "DLMn_ab"):
        st_out[f"{k}_loom_vs_cloud"] = welch_or_exact(by_cond["Loom_Expand"][f"{k}_trials"], by_cond["Cloud_Dim"][f"{k}_trials"])
        st_out[f"{k}_loom_vs_shrink"] = welch_or_exact(by_cond["Loom_Expand"][f"{k}_trials"], by_cond["Shrink_Contract"][f"{k}_trials"])

    L, C, S = by_cond["Loom_Expand"], by_cond["Cloud_Dim"], by_cond["Shrink_Contract"]
    lplc2_ls = float(L["LPLC2_mean"] / max(1e-6, S["LPLC2_mean"]))
    dlmn_ls = float(L["DLMn_ab_mean"] / max(1e-6, S["DLMn_ab_mean"]))
    checks = {
        "gf_alive_loom_gt_0": bool(L["GF_mean"] > 0.0),
        "ttmn_alive_loom_gt_0": bool(L["TTMn_mean"] > 0.0),
        "gf_loom_gt_cloud_p_lt_0_001": bool(st_out["GF_loom_vs_cloud"]["diff"] > 0 and st_out["GF_loom_vs_cloud"]["p"] < 0.001),
        "lc4_loom_gt_cloud_p_lt_0_001": bool(st_out["LC4_loom_vs_cloud"]["diff"] > 0 and st_out["LC4_loom_vs_cloud"]["p"] < 0.001),
        "lplc2_loom_gt_cloud_p_lt_0_001": bool(st_out["LPLC2_loom_vs_cloud"]["diff"] > 0 and st_out["LPLC2_loom_vs_cloud"]["p"] < 0.001),
        "no_seizure_pop_lt_10hz": bool(max(by_cond[c]["pop_hz"] for c in conds) < 10.0),
        "dlmn_loom_gt_shrink": bool(L["DLMn_ab_mean"] > S["DLMn_ab_mean"]),
        "psi_alive_loom_gt_0": bool(L["PSI_mean"] > 0.0),
    }
    print(
        f"  [LOOM {label:24s}] GF={L['GF_mean']:4.2f}/{C['GF_mean']:4.2f}/{S['GF_mean']:4.2f} "
        f"| TTMn={L['TTMn_mean']:5.2f} (sd={L['TTMn_sd']:.2f}) | PSI={L['PSI_mean']:4.2f} "
        f"| AMMC={L['AMMC_A1_mean']:4.2f} | LC4={L['LC4_mean']:4.2f}/{C['LC4_mean']:4.2f}/{S['LC4_mean']:4.2f} "
        f"| LPLC2_LS={lplc2_ls:.2f} | DLMn={L['DLMn_ab_mean']:.1f}/{S['DLMn_ab_mean']:.1f} | pop={L['pop_hz']:.2f}",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "use_2comp_gf": use_2comp,
        "g_gap_ohmic": g_ohm,
        "g_gap_rect": g_rect,
        "rect_gap_symmetric": True,
        "lplc2_loom_over_shrink_ratio": lplc2_ls,
        "dlmn_loom_over_shrink_ratio": dlmn_ls,
        "conditions": by_cond,
        "stats": st_out,
        "checks": checks,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[V3.01] Loading MaleCNS v1.0 min_w=1 (2-comp GF g_axial={G_AXIAL_GF}, AP={AP_PEAK_MV}mV/{AP_DUR_MS}ms)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    mp = j48["section_3_shakb_giant_fiber_escape"]["matched_lr_pairs_for_w_gap"]
    gf_l, gf_r = id_to_idx[int(mp["DNp01_GF"]["L"][0])], id_to_idx[int(mp["DNp01_GF"]["R"][0])]
    ttmn_l, ttmn_r = id_to_idx[int(mp["TTMn"]["L"][0])], id_to_idx[int(mp["TTMn"]["R"][0])]
    psi_l, psi_r = id_to_idx[int(mp["PSI"]["L"][0])], id_to_idx[int(mp["PSI"]["R"][0])]
    gci_l = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["L"]]
    gci_r = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["R"]]
    dlmab = [id_to_idx[int(b)] for b in (mp["DLMn_a_b"]["L"] + mp["DLMn_a_b"]["R"])]
    gf_idx = [gf_l, gf_r]

    gap_pairs: list[tuple[int, int, bool]] = [
        (gf_l, ttmn_l, True), (gf_r, ttmn_r, True),
        (gf_l, psi_l, True), (gf_r, psi_r, True),
    ]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))

    lplc2_np = mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx)
    lc4_np = mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx)
    lplc2_lc4_np = np.unique(np.concatenate([lplc2_np, lc4_np])).astype(np.int64)

    ro = {
        "LPLC2": torch.tensor(lplc2_np, dtype=torch.int64, device=dev),
        "LC4": torch.tensor(lc4_np, dtype=torch.int64, device=dev),
        "GF": torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev),
        "TTMn": torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev),
        "PSI": torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev),
        "DLMn_ab": torch.tensor(dlmab, dtype=torch.int64, device=dev),
        "AMMC_A1": torch.tensor(gci_l + gci_r, dtype=torch.int64, device=dev),
        "T4a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
    }

    print(f"[V3.01] Part A: Direct LPLC2+LC4 ({len(lplc2_lc4_np)} neurons) -> GF -> TTMn/PSI Latency Probe...", flush=True)
    lat_arms = [
        _run_latency_arm(lbl, u2c, go, gr, n, csrs, gap_pairs, gf_idx, lplc2_lc4_np, ro, dev, seed=3101 + i)
        for i, (lbl, u2c, go, gr) in enumerate(ARMS)
    ]

    print("[V3.01] Part B: Pixel-Driven Graded Looming Escape Sweep...", flush=True)
    loom_arms = [
        _run_loom_arm(lbl, u2c, go, gr, n, csrs, eye, gap_pairs, gf_idx, ro, dev, seed=3201 + i)
        for i, (lbl, u2c, go, gr) in enumerate(ARMS)
    ]

    # Head-to-head stats vs chem_only and 1comp_sym_ohm0.0_rect5.0
    chem_l = loom_arms[0]["conditions"]["Loom_Expand"]
    one_l = loom_arms[1]["conditions"]["Loom_Expand"]
    h2h_stats: dict[str, Any] = {}
    for arm in loom_arms[2:]:
        lbl = arm["label"]
        al = arm["conditions"]["Loom_Expand"]
        h2h_stats[lbl] = {
            "GF_vs_1comp": welch_or_exact(al["GF_trials"], one_l["GF_trials"]),
            "TTMn_vs_chem": welch_or_exact(al["TTMn_trials"], chem_l["TTMn_trials"]),
            "TTMn_vs_1comp": welch_or_exact(al["TTMn_trials"], one_l["TTMn_trials"]),
            "PSI_vs_chem": welch_or_exact(al["PSI_trials"], chem_l["PSI_trials"]),
        }

    lat_chem = lat_arms[0]
    lat_one = lat_arms[1]
    lat_h2h: dict[str, Any] = {}
    for arm in lat_arms[2:]:
        lat_h2h[arm["label"]] = {
            "TTMn_hz_vs_chem": welch_or_exact(arm["TTMn_trials"], lat_chem["TTMn_trials"]),
            "TTMn_hz_vs_1comp": welch_or_exact(arm["TTMn_trials"], lat_one["TTMn_trials"]),
            "PSI_hz_vs_chem": welch_or_exact(arm["PSI_trials"], lat_chem["PSI_trials"]),
        }

    any_lat_sub5 = any(a["ttmn_sub_5ms_pass"] for a in lat_arms[2:])
    any_loom_rescue = any(
        a["checks"]["gf_alive_loom_gt_0"]
        and a["checks"]["gf_loom_gt_cloud_p_lt_0_001"]
        and h2h_stats[a["label"]]["TTMn_vs_chem"]["diff"] > 0
        and h2h_stats[a["label"]]["TTMn_vs_chem"]["p"] < 0.001
        for a in loom_arms[2:]
    )

    out = {
        "schema_version": "exp_v3_01_v1",
        "dataset": "malecns_v1.0_traced_only",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI,
            "GRADED_GAIN_HZ": GRADED_GAIN_HZ, "TAU_M_GRADED_MS": TAU_M_GRADED_MS,
            "GRADED_EXT_G": GRADED_EXT_G, "NOISE_MV_STD": NOISE_MV_STD,
            "g_axial_gf": G_AXIAL_GF, "ap_peak_mv": AP_PEAK_MV, "ap_dur_ms": AP_DUR_MS,
            "rect_gap_symmetric": True,
        },
        "part_a_direct_latency": lat_arms,
        "part_a_h2h_stats": lat_h2h,
        "part_b_pixel_loom": loom_arms,
        "part_b_h2h_stats": h2h_stats,
        "summary": {
            "any_2comp_ttmn_sub_5ms": any_lat_sub5,
            "any_2comp_loom_escape_rescued_p_lt_0_001": any_loom_rescue,
            "verdict": "PASS" if (any_lat_sub5 and any_loom_rescue) else ("PARTIAL" if (any_lat_sub5 or any_loom_rescue) else "FAIL"),
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.01] VERDICT={out['summary']['verdict']} (sub5ms={any_lat_sub5}, loom_rescue={any_loom_rescue}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
