"""Volume 3 V3.1 (exp_v3_02): Bipolar L1 ON-Pathway (T4a/T4b) Rescue & Dark EPG Ring Persistence.

Tests whether restoring *in vivo* resting baseline physiology rescues Volume 2's two
silent circuits (`T4a/T4b = 0.00 Hz` and `Dark EPG = 0/32`) with ZERO per-edge weight edits,
ZERO backprop, ZERO DC subtraction, and matched `g_tonic_e = 0.0` / `NoCue` controls:

  Part A — ON-Pathway (`LaminaL1BipolarFilter` rest=0.65, dark->1.0, bright ON->0.0)
           + tonic resting excitatory conductance on `Mi1 + Tm3`
           sweep `g_tonic_e` in {0.0, 0.14, 0.17, 0.20, 0.23} (`B=64`: Bright_CW, Bright_CCW,
           Dark_CW, Dark_CCW x 16 reps, 1,000 ms, `noise=0.35 mV`).
           Also checks Flicker/Static_Bright at the best `g_tonic_e`.

  Part B — Dark `EPG` Ring Attractor Persistence (`200 ms` cue -> `1,000 ms` dark vs `NoCue`
           packed in `B=64`, 8 headings x 4 reps each)
           + graded `Delta7` + slow NMDA-like `PEN_a -> EPG` (`tau_slow=100 ms`, exact split)
           + tonic resting conductance on `EPG + PEN_a`
           sweep `g_tonic_e` in {0.0, 0.14, 0.17, 0.20, 0.23} (+ fast `PEN_a` ablation at best).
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
from cx_utils import circular_diff, decode_population_heading, save_json_finite, von_mises_rates, welch_or_exact
from v3.engine.optic_v3 import (
    LaminaL1BipolarFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_02_on_pathway_t4_and_dark_epg.json"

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
TONIC_SWEEP = [0.0, 0.14, 0.17, 0.20, 0.23]


def _dsi(pref: float, null: float) -> float:
    denom = abs(pref) + abs(null)
    return float((pref - null) / denom) if denom > 1e-6 else 0.0


def _collect_bids(obj: Any) -> list[int]:
    if isinstance(obj, list):
        return [int(x["bodyId"]) if isinstance(x, dict) else int(x) for x in obj]
    if isinstance(obj, dict):
        out: list[int] = []
        for k in ("bodyIds", "bodyIds_L", "bodyIds_R", "neurons"):
            if k in obj and isinstance(obj[k], list):
                out.extend(_collect_bids(obj[k]))
        if "bodyIds_by_side" in obj and isinstance(obj["bodyIds_by_side"], dict):
            for v in obj["bodyIds_by_side"].values():
                if isinstance(v, list):
                    out.extend(_collect_bids(v))
        return out
    return []


def _get_type_idx(raw: dict[str, Any], types: tuple[str, ...]) -> np.ndarray:
    nt = raw["node_type"]
    return np.where(np.isin(nt, types))[0].astype(np.int64)


@torch.no_grad()
def _run_on_arm(
    g_tonic: float,
    conds: list[str],
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    mi1_tm3_idx: np.ndarray,
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 3301,
) -> dict[str, Any]:
    B = len(conds) * n_reps
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        g_tonic_e=g_tonic,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np,
        tonic_idx=mi1_tm3_idx if g_tonic > 0.0 else None,
        device=dev, seed=seed,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    # Init dark matches background luminance of each condition (bright bars live on dark=1.0; dark bars on bright=0.0)
    init_d = [1.0 if c.startswith("Bright_") else (0.5 if c == "Flicker" else 0.0) for c in conds]
    f1L = [LaminaL1BipolarFilter(len(l1L), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=id_) for id_ in init_d]
    f1R = [LaminaL1BipolarFilter(len(l1R), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=id_) for id_ in init_d]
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
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L + SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L + SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L + SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R - SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R - SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R - SPEED_U * t_s)) >= -0.5).astype(np.float32)
            elif cond == "Bright_CCW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L - SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L - SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L - SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R + SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R + SPEED_U * t_s)) >= -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R + SPEED_U * t_s)) >= -0.5).astype(np.float32)
            elif cond == "Dark_CW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R - SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "Dark_CCW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R + SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "Flicker":
                val = 1.0 if (math.sin(2.0 * math.pi * SPEED_U * t_s) < -0.5) else 0.0
                d1L, d1R = np.full(len(l1L), val, np.float32), np.full(len(l1R), val, np.float32)
                d2L, d2R = np.full(len(l2L), val, np.float32), np.full(len(l2R), val, np.float32)
                d3L, d3R = np.full(len(l3L), val, np.float32), np.full(len(l3R), val, np.float32)
            else:  # Static_Bright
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
        for k in ("T4a", "T4b", "T5a", "T5b", "HS", "DNp15"):
            rl = cpu[f"{k}_R"][c0:c1] - cpu[f"{k}_L"][c0:c1]
            cd[f"{k}_L"] = float(cpu[f"{k}_L"][c0:c1].mean())
            cd[f"{k}_R"] = float(cpu[f"{k}_R"][c0:c1].mean())
            cd[f"{k}_R_trials"] = [float(x) for x in cpu[f"{k}_R"][c0:c1]]
            cd[f"{k}_RL_mean"] = float(rl.mean())
            cd[f"{k}_RL_sd"] = float(rl.std(ddof=1))
            cd[f"{k}_RL_trials"] = [float(x) for x in rl]
        for k in ("Mi1", "Tm3"):
            vals = cpu[k][c0:c1]
            cd[f"{k}_mean"] = float(vals.mean())
            cd[f"{k}_sd"] = float(vals.std(ddof=1))
        by_cond[cond] = cd

    res: dict[str, Any] = {"g_tonic_e": g_tonic, "conds": by_cond}
    if "Bright_CW" in by_cond and "Bright_CCW" in by_cond:
        bcw, bccw = by_cond["Bright_CW"], by_cond["Bright_CCW"]
        res["bright_dsi"] = {
            "T4a_R": _dsi(bcw["T4a_R"], bccw["T4a_R"]),
            "T4b_R": _dsi(bccw["T4b_R"], bcw["T4b_R"]),
            "T5a_R": _dsi(bcw["T5a_R"], bccw["T5a_R"]),
            "T5b_R": _dsi(bccw["T5b_R"], bcw["T5b_R"]),
        }
        res["bright_stats"] = {
            "T4a_R_cw_vs_ccw": welch_or_exact(bcw["T4a_R_trials"], bccw["T4a_R_trials"]),
            "T4b_R_cw_vs_ccw": welch_or_exact(bcw["T4b_R_trials"], bccw["T4b_R_trials"]),
            "HS_RL_cw_vs_ccw": welch_or_exact(bcw["HS_RL_trials"], bccw["HS_RL_trials"]),
            "DNp15_RL_cw_vs_ccw": welch_or_exact(bcw["DNp15_RL_trials"], bccw["DNp15_RL_trials"]),
        }
    if "Dark_CW" in by_cond and "Dark_CCW" in by_cond:
        dcw, dccw = by_cond["Dark_CW"], by_cond["Dark_CCW"]
        res["dark_dsi"] = {
            "T4a_R": _dsi(dcw["T4a_R"], dccw["T4a_R"]),
            "T4b_R": _dsi(dccw["T4b_R"], dcw["T4b_R"]),
            "T5a_R": _dsi(dcw["T5a_R"], dccw["T5a_R"]),
            "T5b_R": _dsi(dccw["T5b_R"], dcw["T5b_R"]),
        }
        res["dark_stats"] = {
            "HS_RL_cw_vs_ccw": welch_or_exact(dcw["HS_RL_trials"], dccw["HS_RL_trials"]),
            "DNp15_RL_cw_vs_ccw": welch_or_exact(dcw["DNp15_RL_trials"], dccw["DNp15_RL_trials"]),
        }

    if "Bright_CW" in by_cond:
        bcw, bccw = by_cond["Bright_CW"], by_cond["Bright_CCW"]
        dcw, dccw = by_cond["Dark_CW"], by_cond["Dark_CCW"]
        max_pop = max(by_cond[c]["pop_hz"] for c in conds)
        print(
            f"  [ON g={g_tonic:.2f}] Mi1={bcw['Mi1_mean']:5.1f} Tm3={bcw['Tm3_mean']:5.1f} "
            f"| Br T4a={bcw['T4a_R']:4.2f}/{bccw['T4a_R']:4.2f} (DSI={res['bright_dsi']['T4a_R']:+.3f}) "
            f"T4b={bcw['T4b_R']:4.2f}/{bccw['T4b_R']:4.2f} (DSI={res['bright_dsi']['T4b_R']:+.3f}) "
            f"| Dk T5a DSI={res['dark_dsi']['T5a_R']:+.3f} HS={dcw['HS_RL_mean']:+.1f}/{dccw['HS_RL_mean']:+.1f} "
            f"| pop={max_pop:.2f}Hz",
            flush=True,
        )
    else:
        fl = by_cond.get("Flicker", {})
        st_b = by_cond.get("Static_Bright", {})
        print(
            f"  [ON CTRL g={g_tonic:.2f}] Flicker T4a={fl.get('T4a_R', 0):.2f} HS={fl.get('HS_RL_mean', 0):+.2f} "
            f"| Static T4a={st_b.get('T4a_R', 0):.2f} HS={st_b.get('HS_RL_mean', 0):+.2f}",
            flush=True,
        )
    del sim
    return res


@torch.no_grad()
def _run_dark_epg_arm(
    label: str,
    g_tonic: float,
    use_slow_pena: bool,
    n: int,
    csrs: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    pena_idx: np.ndarray,
    dev: torch.device,
    reps: int = 4,
    seed: int = 3401,
) -> dict[str, Any]:
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_cue = len(starts) * reps  # 32 Cue lanes
    B = n_cue * 2               # 32 Cue + 32 NoCue packed
    epg_idx = cx_ang["epg_idx"]
    epg_rad = np.deg2rad(np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=dev)
    tonic_epg_pena = np.unique(np.concatenate([epg_idx, pena_idx])).astype(np.int64)

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI, g_unit_slow=GE, tau_slow=100.0,
        delta_sfa_mv=0.5, g_tonic_e=g_tonic,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        W_slow=csrs["W_slow"] if use_slow_pena else None,
        epg_idx=epg_idx,
        graded_idx=d7_idx,
        tonic_idx=tonic_epg_pena if g_tonic > 0.0 else None,
        device=dev, seed=seed,
    )

    cue_deg = np.array([h for h in starts for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(n_cue):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)
    # Lanes [n_cue..B) stay 0.0 Hz (NoCue control)
    pi_cue, pp_cue = sim.configure_poisson_inputs(epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=True)

    dt = params.dt
    st_cue = int(round(200.0 / dt))
    st_early_0 = int(round(250.0 / dt))
    st_early_1 = int(round(550.0 / dt))
    st_late_0 = int(round(700.0 / dt))
    st_tot = int(round(1200.0 / dt))

    c_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_early = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_pena = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        spk = sim.step(pi_cue, pp_cue) if st < st_cue else sim.step(None, None)
        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st < st_cue:
            c_cue.add_(sf_epg)
        elif st_early_0 <= st < st_early_1:
            c_early.add_(sf_epg)
        elif st >= st_late_0:
            c_late.add_(sf_epg)
            c_pena.add_(spk.index_select(0, pena_t).to(torch.float32).mean(0))
            pop_acc.add_(spk.to(torch.float32).mean(0))

    r_c = (c_cue / 0.200).cpu().numpy()
    r_e = (c_early / 0.300).cpu().numpy()
    r_l = (c_late / 0.500).cpu().numpy()
    pena_hz = (c_pena / 0.500).cpu().numpy()
    pop_hz = (pop_acc / 0.500).cpu().numpy()

    def _summarize(b0: int, b1: int, is_cue: bool) -> dict[str, Any]:
        _, Rc = decode_population_heading(r_c[:, b0:b1], epg_rad)
        _, Re = decode_population_heading(r_e[:, b0:b1], epg_rad)
        hl_rad, Rl = decode_population_heading(r_l[:, b0:b1], epg_rad)
        errs = []
        pers = 0
        for i in range(b1 - b0):
            rl_i = float(Rl[i])
            if rl_i > 0.0 and math.isfinite(float(hl_rad[i])):
                if is_cue:
                    err = abs(math.degrees(float(circular_diff(float(hl_rad[i]), math.radians(cue_deg[i])))))
                    errs.append(err)
                    if rl_i > 0.4 and err < 35.0:
                        pers += 1
        return {
            "epg_cue_hz": float(r_c[:, b0:b1].mean()),
            "epg_early_hz": float(r_e[:, b0:b1].mean()),
            "epg_late_hz": float(r_l[:, b0:b1].mean()),
            "pena_late_hz": float(pena_hz[b0:b1].mean()),
            "pop_late_hz": float(pop_hz[b0:b1].mean()),
            "R_cue_mean": float(np.mean(Rc)),
            "R_early_mean": float(np.mean(Re)),
            "R_late_mean": float(np.mean(Rl)),
            "R_late_sd": float(np.std(Rl, ddof=1)),
            "R_late_trials": [float(x) for x in Rl],
            "err_late_deg_mean": float(np.mean(errs)) if errs else 180.0,
            "persistent_lanes": int(pers),
            "n_lanes": int(b1 - b0),
        }

    cue_s = _summarize(0, n_cue, True)
    nocue_s = _summarize(n_cue, B, False)
    st_r = welch_or_exact(cue_s["R_late_trials"], nocue_s["R_late_trials"])
    pass_gate = bool(
        cue_s["persistent_lanes"] > (n_cue // 2)
        and cue_s["R_late_mean"] > 0.4
        and cue_s["err_late_deg_mean"] < 35.0
        and cue_s["pop_late_hz"] < 10.0
    )
    print(
        f"  [EPG {label:22s}] cue={cue_s['epg_cue_hz']:4.1f}Hz(R={cue_s['R_cue_mean']:.3f}) "
        f"-> late={cue_s['epg_late_hz']:4.1f}Hz(R={cue_s['R_late_mean']:.3f}, err={cue_s['err_late_deg_mean']:5.1f}°, "
        f"pers={cue_s['persistent_lanes']}/{n_cue}) | NoCue R={nocue_s['R_late_mean']:.3f} "
        f"| PENa={cue_s['pena_late_hz']:4.1f} pop={cue_s['pop_late_hz']:.2f} | PASS={pass_gate}",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "g_tonic_e": g_tonic,
        "use_slow_pena": use_slow_pena,
        "cue": cue_s,
        "nocue": nocue_s,
        "R_late_cue_vs_nocue": st_r,
        "pass_gate": pass_gate,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.02] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    j55_used = JOB55_JSON.exists()
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8")) if j55_used else None
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)

    # Prefer Job 55 rosters when available, verified fallback to raw node_type/Job 48
    mi1_idx = _get_type_idx(raw, ("Mi1",))
    tm3_idx = _get_type_idx(raw, ("Tm3",))
    mi1_tm3_idx = np.unique(np.concatenate([mi1_idx, tm3_idx])).astype(np.int64)
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)

    csrs_nosplit = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    csrs_slow = build_v2_csrs_from_raw(
        raw, w_syn=0.275, device=dev,
        split_slow_pre_idx=pena_idx, split_slow_post_idx=cx_ang["epg_idx"],
    )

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
        "Mi1": torch.tensor(mi1_idx, dtype=torch.int64, device=dev),
        "Tm3": torch.tensor(tm3_idx, dtype=torch.int64, device=dev),
    }

    print(f"[V3.02] Rosters: Mi1={len(mi1_idx)}, Tm3={len(tm3_idx)}, EPG={len(cx_ang['epg_idx'])}, Delta7={len(d7_idx)}, PEN_a={len(pena_idx)} | job55_present={j55_used}", flush=True)
    print("[V3.02] Part A: Bipolar L1 ON-Pathway (Mi1+Tm3 g_tonic_e sweep)...", flush=True)
    on_arms = [
        _run_on_arm(gt, ["Bright_CW", "Bright_CCW", "Dark_CW", "Dark_CCW"], n, csrs_nosplit, eye, mi1_tm3_idx, ro_on, dev, seed=3301 + i)
        for i, gt in enumerate(TONIC_SWEEP)
    ]
    # Pick best non-seizure g_tonic_e by min(T4a_R_DSI, T4b_R_DSI) for Flicker/Static check
    safe_on = [a for a in on_arms if max(a["conds"][c]["pop_hz"] for c in a["conds"]) < 10.0]
    best_on = max(safe_on or on_arms, key=lambda a: (min(a["bright_dsi"]["T4a_R"], a["bright_dsi"]["T4b_R"]), a["conds"]["Bright_CW"]["T4a_R"]))
    on_ctrl = _run_on_arm(best_on["g_tonic_e"], ["Flicker", "Static_Bright"], n, csrs_nosplit, eye, mi1_tm3_idx, ro_on, dev, seed=3399)

    print("[V3.02] Part B: Dark EPG Ring Persistence (EPG+PEN_a g_tonic_e sweep + slow PEN_a)...", flush=True)
    epg_arms = [
        _run_dark_epg_arm(f"slow_pena_g{gt:.2f}", gt, True, n, csrs_slow, cx_ang, d7_idx, pena_idx, dev, seed=3401 + i)
        for i, gt in enumerate(TONIC_SWEEP)
    ]
    safe_epg = [a for a in epg_arms if a["cue"]["pop_late_hz"] < 10.0]
    best_epg = max(safe_epg or epg_arms, key=lambda a: (a["cue"]["persistent_lanes"], a["cue"]["R_late_mean"], -a["cue"]["err_late_deg_mean"]))
    epg_fast_ctrl = _run_dark_epg_arm(f"fast_pena_g{best_epg['g_tonic_e']:.2f}", best_epg["g_tonic_e"], False, n, csrs_nosplit, cx_ang, d7_idx, pena_idx, dev, seed=3499)

    on_pass = any(
        a["bright_dsi"]["T4a_R"] > 0.3
        and a["bright_dsi"]["T4b_R"] > 0.3
        and a["bright_stats"]["T4a_R_cw_vs_ccw"]["p"] < 0.001
        and a["bright_stats"]["T4b_R_cw_vs_ccw"]["p"] < 0.001
        and max(a["conds"][c]["pop_hz"] for c in a["conds"]) < 10.0
        for a in on_arms[1:]
    )
    epg_pass = any(a["pass_gate"] for a in epg_arms[1:])

    out = {
        "schema_version": "exp_v3_02_v1",
        "dataset": "malecns_v1.0_traced_only",
        "job55_present": j55_used,
        "rosters_meta": {
            "n_Mi1": int(len(mi1_idx)),
            "n_Tm3": int(len(tm3_idx)),
            "n_EPG": int(len(cx_ang["epg_idx"])),
            "n_Delta7": int(len(d7_idx)),
            "n_PEN_a": int(len(pena_idx)),
        },
        "part_a_on_pathway": {
            "tonic_sweep": on_arms,
            "best_g_tonic_e": best_on["g_tonic_e"],
            "best_flicker_static_control": on_ctrl,
            "pass_gate": on_pass,
        },
        "part_b_dark_epg": {
            "split_slow_meta": csrs_slow["meta"],
            "tonic_sweep_slow_pena": epg_arms,
            "best_g_tonic_e": best_epg["g_tonic_e"],
            "best_fast_pena_ablation": epg_fast_ctrl,
            "pass_gate": epg_pass,
        },
        "summary": {
            "on_pathway_t4_rescued": on_pass,
            "dark_epg_ring_rescued": epg_pass,
            "verdict": "PASS" if (on_pass and epg_pass) else ("PARTIAL" if (on_pass or epg_pass) else "FAIL"),
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.02] VERDICT={out['summary']['verdict']} (ON_T4={on_pass}, Dark_EPG={epg_pass}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
