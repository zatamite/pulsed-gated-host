"""Volume 2 V2.3 (exp_v2_06): Split ShakB Sweep + Stochastic n_eff=16 Optomotor/Looming Check.

Directly addresses all 5 Job 51 pre-V2.3 conditions:
  - Uses symmetric current-conserving rectifying ShakB (rect_gap_symmetric=True).
  - Splits g_gap_ohmic (GF<->AMMC-A1) vs g_gap_rect (GF->TTMn/PSI) across 6 pairs:
      (0.0, 0.0), (0.0, 5.0), (0.0, 15.0), (0.5, 5.0), (0.5, 15.0), (5.0, 5.0).
  - Adds graded photoreceptor stochastic noise (graded_noise_mv_std=0.35 mV) so all 16 lanes
    carry true independent variance (n_eff=16, sd > 0, real Welch t-tests!).
  - Expands checks beyond V2.2b: tracks GF>0, PSI, DLMn_ab Loom vs Shrink, LPLC2 Loom/Shrink
    ratio, AMMC_A1, T4a/T4b, and lane-wise SDs.
  - Confirms stochastic V2.2b optomotor (CW/CCW/Flicker/Static_Bright) keeps HS & DNp15
    sign inversions at Welch p < 0.001.

ZERO per-edge edits, ZERO backprop, ZERO DC subtraction, ZERO manual T4/T5 hacks.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw
from v2.engine.optic_eye_map import (
    LaminaL1TrueBioFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_06_shakb_split_and_stochastic_check.json"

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
OPTO_DUR_MS = 1000.0
K_U = 1.5
SPEED_U = 2.0


def _loom_radius(frac: float) -> float:
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - np.hypot(u, v)) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


def _dsi(pref: float, null: float) -> float:
    denom = abs(pref) + abs(null)
    return float((pref - null) / denom) if denom > 1e-6 else 0.0


@torch.no_grad()
def _run_loom_arm(
    g_ohm: float,
    g_rect: float,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 2601,
) -> dict[str, Any]:
    label = f"ohm_{g_ohm:.1f}_rect_{g_rect:.1f}"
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

    params = V2Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        g_gap=0.0, g_gap_ohmic=g_ohm, g_gap_rect=g_rect, rect_gap_symmetric=True,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
    )
    sim = V2BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np,
        gap_pairs=gap_pairs if (g_ohm > 0.0 or g_rect > 0.0) else None,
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
    lplc2_ls_ratio = float(L["LPLC2_mean"] / max(1e-6, S["LPLC2_mean"]))
    dlmn_ls_ratio = float(L["DLMn_ab_mean"] / max(1e-6, S["DLMn_ab_mean"]))
    checks = {
        "lplc2_loom_gt_cloud_p_lt_0_001": bool(st_out["LPLC2_loom_vs_cloud"]["diff"] > 0 and st_out["LPLC2_loom_vs_cloud"]["p"] < 0.001),
        "lplc2_loom_gt_shrink_p_lt_0_001": bool(st_out["LPLC2_loom_vs_shrink"]["diff"] > 0 and st_out["LPLC2_loom_vs_shrink"]["p"] < 0.001),
        "lc4_loom_gt_cloud_p_lt_0_001": bool(st_out["LC4_loom_vs_cloud"]["diff"] > 0 and st_out["LC4_loom_vs_cloud"]["p"] < 0.001),
        "gf_alive_loom_gt_0": bool(L["GF_mean"] > 0.0),
        "ttmn_alive_loom_gt_0": bool(L["TTMn_mean"] > 0.0),
        "stochastic_variance_present": bool(L["LPLC2_sd"] > 0.0 and L["LC4_sd"] > 0.0),
        "no_seizure_pop_lt_10hz": bool(max(by_cond[c]["pop_hz"] for c in conds) < 10.0),
        # Expanded honest diagnostics (logged separately so we never hide DLMn_ab inversion or T4=0)
        "dlmn_loom_gt_shrink": bool(L["DLMn_ab_mean"] > S["DLMn_ab_mean"]),
        "t4_active": bool(max(L["T4a_R_mean"], L["T4b_R_mean"]) > 0.0),
    }
    print(
        f"  [{label:18s}] GF={L['GF_mean']:4.2f} (sd={L['GF_sd']:.2f}) | TTMn={L['TTMn_mean']:4.2f} "
        f"| PSI={L['PSI_mean']:4.2f} | AMMC={L['AMMC_A1_mean']:4.2f} | LC4={L['LC4_mean']:4.2f}/{C['LC4_mean']:4.2f}/{S['LC4_mean']:4.2f} "
        f"| LPLC2_L/S={lplc2_ls_ratio:.2f} | DLMn L/S={L['DLMn_ab_mean']:.1f}/{S['DLMn_ab_mean']:.1f} | pop={L['pop_hz']:.2f}",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "g_gap_ohmic": float(g_ohm),
        "g_gap_rect": float(g_rect),
        "rect_gap_symmetric": True,
        "graded_noise_mv_std": NOISE_MV_STD,
        "lplc2_loom_over_shrink_ratio": lplc2_ls_ratio,
        "dlmn_loom_over_shrink_ratio": dlmn_ls_ratio,
        "conditions": by_cond,
        "stats": st_out,
        "checks": checks,
    }


@torch.no_grad()
def _run_stochastic_optomotor(
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    ro_opto: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 2699,
) -> dict[str, Any]:
    conds = ["CW", "CCW", "Flicker", "Static_Bright"]
    B = len(conds) * n_reps
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    params = V2Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
    )
    sim = V2BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np, device=dev, seed=seed,
    )
    dt = params.dt
    fms = FRAME_STEPS * dt
    f1L = [LaminaL1TrueBioFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1TrueBioFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    n_steps = int(round(OPTO_DUR_MS / dt))
    start_st = int(round(150.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_opto}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for c0_st in range(0, n_steps, FRAME_STEPS):
        t_s = ((c0_st + 0.5 * FRAME_STEPS) * dt) * 1e-3
        mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
        for ci, cond in enumerate(conds):
            b0, b1 = ci * n_reps, (ci + 1) * n_reps
            if cond == "CW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R - SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "CCW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R + SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "Flicker":
                fv = 1.0 if math.sin(2.0 * math.pi * SPEED_U * t_s) < -0.5 else 0.0
                d1L, d1R = np.full(len(l1L), fv, np.float32), np.full(len(l1R), fv, np.float32)
                d2L, d2R = np.full(len(l2L), fv, np.float32), np.full(len(l2R), fv, np.float32)
                d3L, d3R = np.full(len(l3L), fv, np.float32), np.full(len(l3R), fv, np.float32)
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
                for k, t in ro_opto.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)

    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        hs_rl = cpu["HS_R"][c0:c1] - cpu["HS_L"][c0:c1]
        dn_rl = cpu["DNp15_R"][c0:c1] - cpu["DNp15_L"][c0:c1]
        by_cond[cond] = {
            "pop_hz": float(pop_hz[c0:c1].mean()),
            "HS_RL_mean": float(hs_rl.mean()),
            "HS_RL_sd": float(hs_rl.std(ddof=1)),
            "HS_RL_trials": [float(x) for x in hs_rl],
            "DNp15_RL_mean": float(dn_rl.mean()),
            "DNp15_RL_sd": float(dn_rl.std(ddof=1)),
            "DNp15_RL_trials": [float(x) for x in dn_rl],
            "T5a_R_mean": float(cpu["T5a_R"][c0:c1].mean()),
            "T5b_R_mean": float(cpu["T5b_R"][c0:c1].mean()),
            "T4a_R_mean": float(cpu["T4a_R"][c0:c1].mean()),
            "T4b_R_mean": float(cpu["T4b_R"][c0:c1].mean()),
        }

    st_hs = welch_or_exact(by_cond["CW"]["HS_RL_trials"], by_cond["CCW"]["HS_RL_trials"])
    st_dn = welch_or_exact(by_cond["CW"]["DNp15_RL_trials"], by_cond["CCW"]["DNp15_RL_trials"])
    t5a_dsi = _dsi(by_cond["CW"]["T5a_R_mean"], by_cond["CCW"]["T5a_R_mean"])
    t5b_dsi = _dsi(by_cond["CCW"]["T5b_R_mean"], by_cond["CW"]["T5b_R_mean"])
    checks = {
        "t5a_r_dsi_gt_0_3": bool(t5a_dsi > 0.3),
        "t5b_r_dsi_gt_0_3": bool(t5b_dsi > 0.3),
        "hs_sign_inverts_p_lt_0_001": bool(by_cond["CW"]["HS_RL_mean"] > 0 and by_cond["CCW"]["HS_RL_mean"] < 0 and st_hs["p"] < 0.001),
        "dnp15_sign_inverts_p_lt_0_001": bool(by_cond["CW"]["DNp15_RL_mean"] > 0 and by_cond["CCW"]["DNp15_RL_mean"] < 0 and st_dn["p"] < 0.001),
        "stochastic_variance_present": bool(by_cond["CW"]["HS_RL_sd"] > 0.0 and by_cond["CCW"]["DNp15_RL_sd"] > 0.0),
        "no_seizure_pop_lt_10hz": bool(max(by_cond[c]["pop_hz"] for c in conds) < 10.0),
    }
    n_pass = sum(int(v) for v in checks.values())
    print(
        f"  [STOCH_OPTO        ] T5a={t5a_dsi:+.3f} T5b={t5b_dsi:+.3f} "
        f"| HS CW={by_cond['CW']['HS_RL_mean']:+.2f} (sd={by_cond['CW']['HS_RL_sd']:.2f}) CCW={by_cond['CCW']['HS_RL_mean']:+.2f} "
        f"| DNp15 CW={by_cond['CW']['DNp15_RL_mean']:+.2f} CCW={by_cond['CCW']['DNp15_RL_mean']:+.2f} "
        f"| pop={by_cond['CW']['pop_hz']:.2f} Hz | {n_pass}/{len(checks)}",
        flush=True,
    )
    del sim
    return {
        "graded_noise_mv_std": NOISE_MV_STD,
        "t5a_r_dsi": t5a_dsi,
        "t5b_r_dsi": t5b_dsi,
        "conditions": by_cond,
        "stats": {"HS_CW_vs_CCW": st_hs, "DNp15_CW_vs_CCW": st_dn},
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": "PASS" if n_pass == len(checks) else "PARTIAL",
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[V2.06] Loading MaleCNS v1.0 min_w=1 (ge={GE}, gi={GI}, noise={NOISE_MV_STD} mV, sym_rect=True)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    j48 = __import__("json").loads(JOB48_JSON.read_text(encoding="utf-8"))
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

    gap_pairs: list[tuple[int, int, bool]] = [
        (gf_l, ttmn_l, True), (gf_r, ttmn_r, True),
        (gf_l, psi_l, True), (gf_r, psi_r, True),
    ]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))

    ro_loom = {
        "LPLC2": torch.tensor(mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "LC4": torch.tensor(mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "GF": torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev),
        "TTMn": torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev),
        "PSI": torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev),
        "DLMn_ab": torch.tensor(dlmab, dtype=torch.int64, device=dev),
        "AMMC_A1": torch.tensor(gci_l + gci_r, dtype=torch.int64, device=dev),
        "T4a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
    }
    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]
    ro_opto = {
        "HS_L": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "L"), dtype=torch.int64, device=dev),
        "HS_R": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNp15_L": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNp15_R": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "T4a_R": ro_loom["T4a_R"],
        "T4b_R": ro_loom["T4b_R"],
        "T5a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
    }

    sweep_pairs = [(0.0, 0.0), (0.0, 5.0), (0.0, 15.0), (0.5, 5.0), (0.5, 15.0), (5.0, 5.0)]
    loom_arms = [
        _run_loom_arm(go, gr, n, csrs, eye, gap_pairs, ro_loom, dev, seed=2601 + i)
        for i, (go, gr) in enumerate(sweep_pairs)
    ]

    # Pick best split keeping GF > 0, LPLC2/LC4 loom selective, and maximizing TTMn escape
    alive_gf = [a for a in loom_arms if a["checks"]["gf_alive_loom_gt_0"] and a["checks"]["lc4_loom_gt_cloud_p_lt_0_001"] and a["checks"]["lplc2_loom_gt_cloud_p_lt_0_001"]]
    if alive_gf:
        best = max(alive_gf, key=lambda a: (a["conditions"]["Loom_Expand"]["TTMn_mean"], a["conditions"]["Loom_Expand"]["GF_mean"]))
    else:
        best = loom_arms[0]

    opto_res = _run_stochastic_optomotor(n, csrs, eye, ro_opto, dev)

    out = {
        "schema_version": "exp_v2_06_v1",
        "dataset": "malecns_v1.0_traced_only",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI,
            "GRADED_GAIN_HZ": GRADED_GAIN_HZ, "TAU_M_GRADED_MS": TAU_M_GRADED_MS,
            "GRADED_EXT_G": GRADED_EXT_G, "NOISE_MV_STD": NOISE_MV_STD,
            "rect_gap_symmetric": True,
        },
        "best_shakb_split": {
            "label": best["label"],
            "g_gap_ohmic": best["g_gap_ohmic"],
            "g_gap_rect": best["g_gap_rect"],
            "GF_loom_hz": best["conditions"]["Loom_Expand"]["GF_mean"],
            "TTMn_loom_hz": best["conditions"]["Loom_Expand"]["TTMn_mean"],
            "PSI_loom_hz": best["conditions"]["Loom_Expand"]["PSI_mean"],
        },
        "loom_shakb_split_sweep": loom_arms,
        "stochastic_optomotor": opto_res,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.06] BEST_SPLIT={best['label']} (GF={best['conditions']['Loom_Expand']['GF_mean']:.2f}, TTMn={best['conditions']['Loom_Expand']['TTMn_mean']:.2f}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
