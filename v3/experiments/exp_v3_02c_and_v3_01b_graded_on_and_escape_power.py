"""Volume 3 Mini-Probe 3 (exp_v3_02c + exp_v3_01b): 50/50 Graded ON-T4, High-Power Escape (n=64) & DLMn_ab Map.

Directly answers Mac Job 56 Rank-3 pre-V3.2 recommendation:
  Part A (`exp_v3_02c`): 50/50 duty-cycle mean-luminance-matched bright-bar grating (`pop < 10 Hz`!)
    testing (i) spiking Mi1/Tm3 baseline, (ii) graded (non-spiking) Mi1/Tm3 release,
    (iii) graded Mi1/Tm3 + gentle tonic g=0.10, and (iv) gentle T4a/T4b resting conductance
    g in {0.10, 0.14} (plus combined graded Mi1/Tm3 + T4 g=0.12).
  Part B (`exp_v3_01b`): High-power `n_reps=64` pixel-driven looming (`Loom_Expand` vs `Cloud_Dim`
    vs `Shrink_Contract` packed in 2 clean B=64 batches? Actually Loom + Cloud x 64 = 128 -> run
    2 x B=64 half-batches for <2.5 GB VRAM!) comparing `chem_only` vs `2comp_sym_ohm0.0_rect3.0`
    at `g_axial_gf in {0.10, 0.25, 0.50}` (tests biological ~0.7 ms latency & TTMn_vs_chem p<0.001!).
  Part C (`dlmn_ab_map`, 0 RTX): Exact 1-hop & 2-hop signed connectome pathway audit from
    LPLC2 / LC4 / T4 / T5 / GF onto DLMn_ab explaining the persistent Loom < Shrink inversion.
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
from v2.engine.optic_eye_map import LaminaL1TrueBioFilter
from v3.engine.optic_v3 import (
    LaminaL1BipolarFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_02c_and_v3_01b_graded_on_and_escape_power.json"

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
K_U = 1.5
SPEED_U = 2.0
LOOM_DUR_MS = 800.0


def _dsi(pref: float, null: float) -> float:
    denom = abs(pref) + abs(null)
    return float((pref - null) / denom) if denom > 1e-6 else 0.0


def _loom_radius(frac: float) -> float:
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - np.hypot(u, v)) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def _run_on_5050_arm(
    label: str,
    grade_mi_tm: bool,
    tonic_groups: list[tuple[np.ndarray, float]] | None,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    mi1_tm3_idx: np.ndarray,
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 3801,
) -> dict[str, Any]:
    conds = ["Bright_CW", "Bright_CCW", "Flicker", "Static_Grey"]
    B = len(conds) * n_reps
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)
    graded_idx_np = np.unique(np.concatenate([ext_idx_np, mi1_tm3_idx])) if grade_mi_tm else ext_idx_np

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=graded_idx_np,
        tonic_groups=tonic_groups,
        device=dev, seed=seed,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    # 50/50 duty-cycle mean dark=0.50 everywhere
    f1L = [LaminaL1BipolarFilter(len(l1L), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=0.5) for _ in conds]
    f1R = [LaminaL1BipolarFilter(len(l1R), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=0.5) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    n_steps = int(round(1000.0 / dt))
    start_st = int(round(150.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for c0_st in range(0, n_steps, FRAME_STEPS):
        t_s = ((c0_st + 0.5 * FRAME_STEPS) * dt) * 1e-3
        mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
        for ci, cond in enumerate(conds):
            b0, b1 = ci * n_reps, (ci + 1) * n_reps
            if cond == "Bright_CW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L + SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L + SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L + SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R - SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R - SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R - SPEED_U * t_s)) >= 0.0).astype(np.float32)
            elif cond == "Bright_CCW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L - SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L - SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L - SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R + SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R + SPEED_U * t_s)) >= 0.0).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R + SPEED_U * t_s)) >= 0.0).astype(np.float32)
            elif cond == "Flicker":
                val = 1.0 if (math.sin(2.0 * math.pi * SPEED_U * t_s) >= 0.0) else 0.0
                d1L, d1R = np.full(len(l1L), val, np.float32), np.full(len(l1R), val, np.float32)
                d2L, d2R = np.full(len(l2L), val, np.float32), np.full(len(l2R), val, np.float32)
                d3L, d3R = np.full(len(l3L), val, np.float32), np.full(len(l3R), val, np.float32)
            else:  # Static_Grey (0.50 mean luminance)
                d1L, d1R = np.full(len(l1L), 0.5, np.float32), np.full(len(l1R), 0.5, np.float32)
                d2L, d2R = np.full(len(l2L), 0.5, np.float32), np.full(len(l2R), 0.5, np.float32)
                d3L, d3R = np.full(len(l3L), 0.5, np.float32), np.full(len(l3R), 0.5, np.float32)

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
        cd: dict[str, Any] = {"pop_hz": float(pop_hz[c0:c1].mean())}
        for k in ("T4a", "T4b", "T5a", "T5b", "HS", "DNp15"):
            rl = cpu[f"{k}_R"][c0:c1] - cpu[f"{k}_L"][c0:c1]
            cd[f"{k}_R"] = float(cpu[f"{k}_R"][c0:c1].mean())
            cd[f"{k}_R_trials"] = [float(x) for x in cpu[f"{k}_R"][c0:c1]]
            cd[f"{k}_RL_mean"] = float(rl.mean())
            cd[f"{k}_RL_trials"] = [float(x) for x in rl]
        by_cond[cond] = cd

    cw, ccw = by_cond["Bright_CW"], by_cond["Bright_CCW"]
    dsi = {
        "T4a_R": _dsi(cw["T4a_R"], ccw["T4a_R"]),
        "T4b_R": _dsi(ccw["T4b_R"], cw["T4b_R"]),
        "T5a_R": _dsi(cw["T5a_R"], ccw["T5a_R"]),
        "T5b_R": _dsi(ccw["T5b_R"], cw["T5b_R"]),
    }
    stats = {
        "T4a_R_cw_vs_ccw": welch_or_exact(cw["T4a_R_trials"], ccw["T4a_R_trials"]),
        "T4b_R_cw_vs_ccw": welch_or_exact(cw["T4b_R_trials"], ccw["T4b_R_trials"]),
        "HS_RL_cw_vs_ccw": welch_or_exact(cw["HS_RL_trials"], ccw["HS_RL_trials"]),
    }
    max_pop = max(by_cond[c]["pop_hz"] for c in conds)
    passed = bool(
        dsi["T4a_R"] > 0.30 and dsi["T4b_R"] > 0.30
        and stats["T4a_R_cw_vs_ccw"]["p"] < 0.001
        and stats["T4b_R_cw_vs_ccw"]["p"] < 0.001
        and max_pop < 10.0
    )
    print(
        f"  [ON5050 {label:28s}] T4a={cw['T4a_R']:4.2f}/{ccw['T4a_R']:4.2f} (DSI={dsi['T4a_R']:+.3f}) "
        f"| T4b={cw['T4b_R']:4.2f}/{ccw['T4b_R']:4.2f} (DSI={dsi['T4b_R']:+.3f}) "
        f"| T5a DSI={dsi['T5a_R']:+.3f} HS={cw['HS_RL_mean']:+.1f}/{ccw['HS_RL_mean']:+.1f} "
        f"| max_pop={max_pop:.2f} | PASS={passed}",
        flush=True,
    )
    del sim
    return {"label": label, "grade_mi_tm": grade_mi_tm, "conds": by_cond, "dsi": dsi, "stats": stats, "max_pop_hz": max_pop, "pass_gate": passed}


@torch.no_grad()
def _run_loom_n64_arm(
    label: str,
    use_2comp: bool,
    g_rect: float,
    g_axial: float,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    gf_idx: list[int],
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    seed_base: int = 3901,
) -> dict[str, Any]:
    """Run n_reps=64 Loom_Expand vs Cloud_Dim using 2 x B=64 batches (<2.5 GB VRAM)."""
    l1L, u1L, v1L = eye["l1_L"]
    l1R, u1R, v1R = eye["l1_R"]
    l2L, u2L, v2L = eye["l2_L"]
    l2R, u2R, v2R = eye["l2_R"]
    l3L, u3L, v3L = eye["l3_L"]
    l3R, u3R, v3R = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)
    conds = ["Loom_Expand", "Cloud_Dim"]
    half_reps = 32  # B = 64 per half-batch x 2 half-batches = 64 total reps per cond
    rec: dict[str, dict[str, list[float]]] = {c: {k: [] for k in ro} for c in conds}
    pop_all: list[float] = []

    for hb in range(2):
        B = len(conds) * half_reps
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
            device=dev, seed=seed_base + hb * 101,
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
            area_dim = float(min(1.0, math.pi * (r_exp ** 2) / 4.0))
            mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
            for ci, cond in enumerate(conds):
                b0, b1 = ci * half_reps, (ci + 1) * half_reps
                if cond == "Loom_Expand":
                    d1L, d1R = _disc_dark(u1L, v1L, r_exp), _disc_dark(u1R, v1R, r_exp)
                    d2L, d2R = _disc_dark(u2L, v2L, r_exp), _disc_dark(u2R, v2R, r_exp)
                    d3L, d3R = _disc_dark(u3L, v3L, r_exp), _disc_dark(u3R, v3R, r_exp)
                else:
                    d1L, d1R = np.full(len(l1L), area_dim, np.float32), np.full(len(l1R), area_dim, np.float32)
                    d2L, d2R = np.full(len(l2L), area_dim, np.float32), np.full(len(l2R), area_dim, np.float32)
                    d3L, d3R = np.full(len(l3L), area_dim, np.float32), np.full(len(l3R), area_dim, np.float32)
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

        pop_all.extend((pop_acc / dur_s).cpu().numpy().tolist())
        for ci, cond in enumerate(conds):
            b0, b1 = ci * half_reps, (ci + 1) * half_reps
            for k in ro:
                rec[cond][k].extend(((cnt[k][b0:b1] / dur_s).cpu().numpy()).tolist())
        del sim

    L = rec["Loom_Expand"]
    C = rec["Cloud_Dim"]
    summary = {}
    for k in ro:
        lv = np.asarray(L[k], dtype=np.float64)
        cv = np.asarray(C[k], dtype=np.float64)
        summary[f"{k}_loom_mean"] = float(lv.mean())
        summary[f"{k}_loom_sd"] = float(lv.std(ddof=1))
        summary[f"{k}_loom_trials"] = [float(x) for x in lv]
        summary[f"{k}_cloud_mean"] = float(cv.mean())
    print(
        f"  [LOOM64 {label:24s}] GF={summary['GF_loom_mean']:4.2f} (sd={summary['GF_loom_sd']:.2f}) "
        f"| TTMn={summary['TTMn_loom_mean']:5.2f} (sd={summary['TTMn_loom_sd']:.2f}) "
        f"| PSI={summary['PSI_loom_mean']:4.2f} (sd={summary['PSI_loom_sd']:.2f}) | pop={np.mean(pop_all):.2f}",
        flush=True,
    )
    return {
        "label": label,
        "use_2comp": use_2comp,
        "g_gap_rect": g_rect,
        "g_axial_gf": g_axial,
        "n_reps": 64,
        "pop_hz_mean": float(np.mean(pop_all)),
        "metrics": summary,
    }


def _dlmn_ab_inversion_map(raw: dict[str, Any], dlmab: list[int], s2: dict[str, Any]) -> dict[str, Any]:
    """Pure connectome 1-hop & 2-hop signed input map onto DLMn_ab (0 GPU)."""
    pre = raw["pre"]
    post = raw["post"]
    scnt = raw["signed_cnt"]
    ntype = raw["node_type"]
    id_to_idx = raw["id_to_idx"]
    dlm_set = set(int(x) for x in dlmab)

    m_to_dlm = np.isin(post, dlmab)
    in_pre = pre[m_to_dlm]
    in_w = scnt[m_to_dlm]
    by_type_exc: dict[str, float] = {}
    by_type_inh: dict[str, float] = {}
    for pi, ww in zip(in_pre, in_w):
        tname = str(ntype[int(pi)])
        if ww > 0:
            by_type_exc[tname] = by_type_exc.get(tname, 0.0) + float(ww)
        else:
            by_type_inh[tname] = by_type_inh.get(tname, 0.0) + float(-ww)

    top_exc = sorted(by_type_exc.items(), key=lambda x: -x[1])[:12]
    top_inh = sorted(by_type_inh.items(), key=lambda x: -x[1])[:12]

    # Check 1-hop & 2-hop signed path sums from visual populations (LPLC2, LC4, T4, T5, HS, DNp15) to DLMn_ab
    vis_pools = {
        "LPLC2": mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
        "LC4": mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
        "T4": np.where(np.isin(ntype, ["T4a", "T4b", "T4c", "T4d"]))[0],
        "T5": np.where(np.isin(ntype, ["T5a", "T5b", "T5c", "T5d"]))[0],
        "DNp15": mcl.ids_from_records(s2["DNp15"]["neurons"], id_to_idx),
    }
    # Build direct vector w_to_dlm[i] = sum signed weights i -> dlmab
    w_to_dlm = np.zeros(int(raw["n_neurons"]), dtype=np.float64)
    np.add.at(w_to_dlm, in_pre, in_w)

    # 1-hop & 2-hop summary
    # For 2-hop: source -> mid -> DLMn_ab where mid has nonzero w_to_dlm
    mid_nonzero = np.where(np.abs(w_to_dlm) > 0)[0]
    m_to_mid = np.isin(post, mid_nonzero)
    path_summary: dict[str, Any] = {}
    for pname, pidx in vis_pools.items():
        h1_exc = float(np.sum(np.maximum(0.0, w_to_dlm[pidx])))
        h1_inh = float(np.sum(np.maximum(0.0, -w_to_dlm[pidx])))
        pm = np.isin(pre, pidx) & m_to_mid
        signed_2h = scnt[pm].astype(np.float64) * w_to_dlm[post[pm]]
        pos_2h = float(np.sum(signed_2h[signed_2h > 0]))
        neg_2h = float(np.sum(-signed_2h[signed_2h < 0]))
        # Dominant mediating cell types for negative (disynaptic inhibitory) vs positive paths
        med_neg: dict[str, float] = {}
        med_pos: dict[str, float] = {}
        for mid_i, val in zip(post[pm], signed_2h):
            tn = str(ntype[int(mid_i)])
            if val < 0:
                med_neg[tn] = med_neg.get(tn, 0.0) + float(-val)
            elif val > 0:
                med_pos[tn] = med_pos.get(tn, 0.0) + float(val)
        path_summary[pname] = {
            "hop1_exc_syn": h1_exc,
            "hop1_inh_syn": h1_inh,
            "hop2_net_pos_path": pos_2h,
            "hop2_net_neg_path": neg_2h,
            "hop2_signed_ei_index": float((pos_2h - neg_2h) / max(1.0, pos_2h + neg_2h)),
            "top_neg_mediators": sorted(med_neg.items(), key=lambda x: -x[1])[:6],
            "top_pos_mediators": sorted(med_pos.items(), key=lambda x: -x[1])[:6],
        }
    return {
        "n_dlmn_ab": len(dlm_set),
        "total_direct_exc_syn": float(sum(by_type_exc.values())),
        "total_direct_inh_syn": float(sum(by_type_inh.values())),
        "top_1hop_exc_types": top_exc,
        "top_1hop_inh_types": top_inh,
        "visual_1hop_2hop_to_dlmn_ab": path_summary,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.02c/01b] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    mi1_idx = np.where(raw["node_type"] == "Mi1")[0].astype(np.int64)
    tm3_idx = np.where(raw["node_type"] == "Tm3")[0].astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([mi1_idx, tm3_idx])).astype(np.int64)
    t4ab_idx = np.where(np.isin(raw["node_type"], ["T4a", "T4b"]))[0].astype(np.int64)

    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]
    ro_on = {
        "T4a_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4a"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4b_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4b"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5a_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5b_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "HS_L": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "L"), dtype=torch.int64, device=dev),
        "HS_R": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNp15_L": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNp15_R": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
    }

    print("[V3.02c] Part A: 50/50 Mean-Luminance-Matched ON-Pathway (T4a/T4b)...", flush=True)
    on_arms = [
        _run_on_5050_arm("spiking_base_g0.00", False, None, n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=3801),
        _run_on_5050_arm("graded_mi1tm3_g0.00", True, None, n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=3802),
        _run_on_5050_arm("graded_mi1tm3_g0.10", True, [(mi1_tm3_idx, 0.10)], n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=3803),
        _run_on_5050_arm("spiking_t4_tonic_0.10", False, [(t4ab_idx, 0.10)], n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=3804),
        _run_on_5050_arm("spiking_t4_tonic_0.14", False, [(t4ab_idx, 0.14)], n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=3805),
        _run_on_5050_arm("graded_mi1tm3_t4_0.12", True, [(t4ab_idx, 0.12)], n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=3806),
    ]

    print("[V3.01b] Part B: High-Power n_reps=64 Looming Escape (rect=3.0, g_axial sweep)...", flush=True)
    mp = j48["section_3_shakb_giant_fiber_escape"]["matched_lr_pairs_for_w_gap"]
    gf_l, gf_r = id_to_idx[int(mp["DNp01_GF"]["L"][0])], id_to_idx[int(mp["DNp01_GF"]["R"][0])]
    ttmn_l, ttmn_r = id_to_idx[int(mp["TTMn"]["L"][0])], id_to_idx[int(mp["TTMn"]["R"][0])]
    psi_l, psi_r = id_to_idx[int(mp["PSI"]["L"][0])], id_to_idx[int(mp["PSI"]["R"][0])]
    gci_l = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["L"]]
    gci_r = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["R"]]
    dlmab = [id_to_idx[int(b)] for b in (mp["DLMn_a_b"]["L"] + mp["DLMn_a_b"]["R"])]
    gf_idx = [gf_l, gf_r]
    gap_pairs: list[tuple[int, int, bool]] = [(gf_l, ttmn_l, True), (gf_r, ttmn_r, True), (gf_l, psi_l, True), (gf_r, psi_r, True)]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))
    ro_loom = {
        "GF": torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev),
        "TTMn": torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev),
        "PSI": torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev),
    }

    loom_arms = [
        _run_loom_n64_arm("chem_only_n64", False, 0.0, 0.5, n, csrs, eye, gap_pairs, gf_idx, ro_loom, dev, seed_base=3901),
        _run_loom_n64_arm("2comp_rect3_ax0.10", True, 3.0, 0.10, n, csrs, eye, gap_pairs, gf_idx, ro_loom, dev, seed_base=3901),
        _run_loom_n64_arm("2comp_rect3_ax0.25", True, 3.0, 0.25, n, csrs, eye, gap_pairs, gf_idx, ro_loom, dev, seed_base=3901),
        _run_loom_n64_arm("2comp_rect3_ax0.50", True, 3.0, 0.50, n, csrs, eye, gap_pairs, gf_idx, ro_loom, dev, seed_base=3901),
    ]
    chem_m = loom_arms[0]["metrics"]
    loom_stats = {}
    for arm in loom_arms[1:]:
        am = arm["metrics"]
        loom_stats[arm["label"]] = {
            "TTMn_vs_chem": welch_or_exact(am["TTMn_loom_trials"], chem_m["TTMn_loom_trials"]),
            "PSI_vs_chem": welch_or_exact(am["PSI_loom_trials"], chem_m["PSI_loom_trials"]),
            "GF_vs_chem": welch_or_exact(am["GF_loom_trials"], chem_m["GF_loom_trials"]),
        }
        print(
            f"  [STATS {arm['label']:20s}] TTMn_vs_chem d={loom_stats[arm['label']]['TTMn_vs_chem']['diff']:+.2f} "
            f"p={loom_stats[arm['label']]['TTMn_vs_chem']['p']:.2e} | PSI_vs_chem d={loom_stats[arm['label']]['PSI_vs_chem']['diff']:+.2f} "
            f"p={loom_stats[arm['label']]['PSI_vs_chem']['p']:.2e}",
            flush=True,
        )

    print("[Part C] Computing 1-2 hop visual -> DLMn_ab inversion map (0 GPU)...", flush=True)
    dlmn_map = _dlmn_ab_inversion_map(raw, dlmab, s2)

    on_pass = any(a["pass_gate"] for a in on_arms)
    ttmn_n64_pass = any(v["TTMn_vs_chem"]["diff"] > 0 and v["TTMn_vs_chem"]["p"] < 0.001 for v in loom_stats.values())

    out = {
        "schema_version": "exp_v3_02c_and_v3_01b_v1",
        "dataset": "malecns_v1.0_traced_only",
        "part_a_on_5050": {"arms": on_arms, "any_pass": on_pass, "passing": [a["label"] for a in on_arms if a["pass_gate"]]},
        "part_b_loom_n64": {"arms": loom_arms, "stats_vs_chem": loom_stats, "ttmn_p_lt_0_001": ttmn_n64_pass},
        "part_c_dlmn_ab_inversion_map": dlmn_map,
        "summary": {
            "on_5050_t4_pass": on_pass,
            "loom_n64_ttmn_p_lt_0_001": ttmn_n64_pass,
            "verdict": "PASS" if (on_pass and ttmn_n64_pass) else ("PARTIAL" if (on_pass or ttmn_n64_pass) else "FAIL"),
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.02c/01b] VERDICT={out['summary']['verdict']} (ON={on_pass}, TTMn_n64={ttmn_n64_pass}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
