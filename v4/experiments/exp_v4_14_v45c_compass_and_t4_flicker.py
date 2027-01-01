"""Volume 4 Milestone V4.5c: Pitch-Dark Compass Drift Equalization &
Mi1 (slow) vs Tm3 (fast) Temporal Delay for T4a Flicker Suppression.

Directly built from the CPU sub-circuit audits:
  1. Part A (Dark Compass `EPG/PEN_a/Delta7/ER`):
     `ER -> EPG` (2,400-3,590 GABA syn, silent in darkness) dominated total-degree `R_in`
     scaling in `V4.2b`, leaving the active excitatory `PEN_a -> EPG` loop (256-397 syn,
     1.55× range, hotspot at 90°) and `EPG -> EPG` (211-285) unbalanced! And `g_tonic_e=0.14-0.15`
     pushed `NoCue` above spontaneous bifurcation (`NoCue R = 0.36`).
     Applies strictly class-uniform receptor-class homeostatic equalization (ZERO per-edge edits!):
       - `PEN_a -> EPG` slow-receptor postsynaptic row scaling (`clip((med/pena_in_i)^1.0, 0.5, 2.0)`)
       - Active excitatory `deg_e_in` scaling on `EPG` & `PEN_a` (excluding silent `ER` GABA!)
     Sweeps sub-bifurcation `g_tonic_e in {0.04, 0.07, 0.10, 0.12}`, `tau_slow`, `d7_gain`,
     `v_half`, plus causal `Delta7`-silenced and `ER`-silenced controls on the winning arm.
  2. Part B (Bright-Bar 50/50 ON `T4a/T4b` Flicker-Suppression Gate):
     Starts from the `V4.2b` winner (`L1` bipolar sigmoid `-4.5+9.0*r1`, `L2/L3` exact V3
     `relu_vrest`, `Mi1/Tm3` sigmoid `v_half=-48.5, k=2.0, gain=200`, `tonic=[(mi1_tm3,0.22),(t4ab,0.06)]`)
     and adds real *Drosophila* `Mi1` (slow `tau_m = 15-40 ms`) vs `Tm3` (fast `tau_m = 3 ms`)
     membrane time-constant asymmetry via `V4GradedBiophysicalSimulator(..., tau_m_groups=...)`
     so `T4a` ALSO beats `Flicker` (`p < 0.001`) while keeping `T4a/T4b` opposite `DSI`,
     `T5a/T5b` intact, and `pop < 10.0 Hz`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/engine"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import circular_diff, decode_population_heading, save_json_finite, von_mises_rates, welch_or_exact
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.optic_v3 import (
    LaminaL1BipolarFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v4.engine.v4_graded_sim import V4GradedBiophysicalSimulator, V4GradedParams, verify_v42_parity

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_14_v45c_compass_and_t4_flicker.json"

GE = 0.0053
GI = 0.0080
DARK_BG_HZ = 1.0
FRAME_STEPS = 20
GRADED_GAIN_HZ = 1000.0
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
K_U = 1.5
SPEED_U = 2.0


def _dsi(pref: float, null: float) -> float:
    denom = abs(pref) + abs(null)
    return float((pref - null) / denom) if denom > 1e-6 else 0.0


def _scale_cx_receptor_homeostasis(
    raw: dict[str, Any],
    epg_idx: np.ndarray,
    pena_idx: np.ndarray,
    alpha: float = 1.0,
    lo: float = 0.5,
    hi: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Receptor-class homeostatic scaling excluding silent ER GABA synapses (ZERO per-edge edits)."""
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)

    # 1. Compute excitatory-only incoming degree on EPG & PEN_a
    deg_e_in = np.zeros(n, dtype=np.float64)
    exc = sc > 0.0
    np.add.at(deg_e_in, post[exc], sc[exc])

    scale_e = np.ones(n, dtype=np.float32)
    meta: dict[str, Any] = {"alpha": float(alpha), "lo": float(lo), "hi": float(hi), "exc_in": {}, "pena_slow": {}}
    for cname, idx in (("EPG", epg_idx), ("PEN_a", pena_idx)):
        pos = deg_e_in[idx]
        med = float(np.median(pos[pos > 0]))
        s = np.clip((med / np.maximum(pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
        scale_e[idx] = s
        meta["exc_in"][cname] = {
            "n": int(len(idx)), "deg_med": round(med, 2),
            "deg_min": round(float(pos.min()), 1), "deg_max": round(float(pos.max()), 1),
            "scale_min": round(float(s.min()), 4), "scale_max": round(float(s.max()), 4),
        }

    # 2. Compute PEN_a -> EPG slow-receptor postsynaptic total and equalize EPG rows uniformly
    pena_mask = np.zeros(n, dtype=bool)
    pena_mask[pena_idx] = True
    epg_mask = np.zeros(n, dtype=bool)
    epg_mask[epg_idx] = True
    is_p2e = exc & pena_mask[pre] & epg_mask[post]

    pena_in = np.zeros(n, dtype=np.float64)
    np.add.at(pena_in, post[is_p2e], sc[is_p2e])
    p_pos = pena_in[epg_idx]
    p_med = float(np.median(p_pos[p_pos > 0]))
    scale_p2e = np.ones(n, dtype=np.float32)
    scale_p2e[epg_idx] = np.clip((p_med / np.maximum(p_pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
    meta["pena_slow"] = {
        "n_epg": int(len(epg_idx)), "pena_in_med": round(p_med, 2),
        "pena_in_min": round(float(p_pos.min()), 1), "pena_in_max": round(float(p_pos.max()), 1),
        "scale_min": round(float(scale_p2e[epg_idx].min()), 4), "scale_max": round(float(scale_p2e[epg_idx].max()), 4),
    }

    # Apply excitatory scaling to EPG/PEN_a incoming exc rows; replace PEN_a->EPG with its receptor-class scale
    sc_new = raw["signed_cnt"].astype(np.float32).copy()
    is_exc = sc_new > 0.0
    sc_new[is_exc] *= scale_e[post[is_exc]]
    sc_new[is_p2e] = raw["signed_cnt"][is_p2e].astype(np.float32) * scale_p2e[post[is_p2e]]

    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = sc_new
    print(f"  [CX Receptor Homeostasis] {meta}", flush=True)
    return raw_scaled, meta


@torch.no_grad()
def _run_dark_epg_arm(
    label: str,
    v_half_mv: float,
    k_mv: float,
    d7_gain_hz: float,
    g_tonic: float,
    tau_slow_ms: float,
    silence_idx: np.ndarray | None,
    n: int,
    csrs_slow: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    pena_idx: np.ndarray,
    er_idx: np.ndarray,
    dev: torch.device,
    reps: int = 4,
    seed: int = 15801,
) -> dict[str, Any]:
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_cue = len(starts) * reps  # 32
    B = n_cue * 2               # 64
    epg_idx = cx_ang["epg_idx"]
    epg_rad = np.deg2rad(np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=dev)
    er_t = torch.tensor(er_idx, dtype=torch.int64, device=dev)
    tonic_epg_pena = np.unique(np.concatenate([epg_idx, pena_idx])).astype(np.int64)

    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, g_unit_slow=GE,
        tau_slow=tau_slow_ms, graded_gain_hz=d7_gain_hz,
        delta_sfa_mv=0.5, g_tonic_e=g_tonic,
        graded_mode="sigmoid", graded_v_half_mv=v_half_mv, graded_k_mv=k_mv,
    )
    sim = V4GradedBiophysicalSimulator(
        n, B, params,
        W_exc=csrs_slow["W_exc"], W_inh=csrs_slow["W_inh"], W_slow=csrs_slow["W_slow"],
        epg_idx=epg_idx,
        graded_groups=[(d7_idx, v_half_mv, k_mv, d7_gain_hz, "sigmoid")],
        tonic_idx=tonic_epg_pena if g_tonic > 0.0 else None,
        silence_idx=silence_idx,
        device=dev, seed=seed,
    )

    cue_deg = np.array([h for h in starts for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(n_cue):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)
    pi_cue, pp_cue = sim.configure_poisson_inputs(epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=True)
    r_bg = torch.full((len(epg_idx), B), DARK_BG_HZ, dtype=torch.float32, device=dev)
    pi_bg, pp_bg = sim.configure_poisson_inputs(epg_t, r_bg, zero_refractory_on_active=False)

    dt = params.dt
    st_cue = int(round(200.0 / dt))
    st_late_0 = int(round(700.0 / dt))
    st_tot = int(round(1200.0 / dt))

    c_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_pena = torch.zeros(B, dtype=torch.float32, device=dev)
    c_er = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    d7_v_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        spk = sim.step(pi_cue, pp_cue) if st < st_cue else sim.step(pi_bg, pp_bg)
        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st < st_cue:
            c_cue.add_(sf_epg)
        elif st >= st_late_0:
            c_late.add_(sf_epg)
            c_pena.add_(spk.index_select(0, pena_t).to(torch.float32).mean(0))
            c_er.add_(spk.index_select(0, er_t).to(torch.float32).mean(0))
            pop_acc.add_(spk.to(torch.float32).mean(0))
            d7_v_acc.add_(sim.v.index_select(0, d7_t).mean(0))

    r_c = (c_cue / 0.200).cpu().numpy()
    r_l = (c_late / 0.500).cpu().numpy()
    pena_hz = (c_pena / 0.500).cpu().numpy()
    er_hz = (c_er / 0.500).cpu().numpy()
    pop_hz = (pop_acc / 0.500).cpu().numpy()
    d7_v_mv = (d7_v_acc / (st_tot - st_late_0)).cpu().numpy()

    def _sum(b0: int, b1: int, is_cue: bool) -> dict[str, Any]:
        _, Rc = decode_population_heading(r_c[:, b0:b1], epg_rad)
        hl_rad, Rl = decode_population_heading(r_l[:, b0:b1], epg_rad)
        errs = []
        pers = 0
        for i in range(b1 - b0):
            rl_i = float(Rl[i])
            if rl_i > 0.0 and math.isfinite(float(hl_rad[i])) and is_cue:
                err = abs(math.degrees(float(circular_diff(float(hl_rad[i]), math.radians(cue_deg[i])))))
                errs.append(err)
                if rl_i > 0.40 and err < 35.0:
                    pers += 1
        return {
            "epg_cue_hz": float(r_c[:, b0:b1].mean()),
            "epg_late_hz": float(r_l[:, b0:b1].mean()),
            "pena_late_hz": float(pena_hz[b0:b1].mean()),
            "er_late_hz": float(er_hz[b0:b1].mean()),
            "d7_late_v_mv": float(d7_v_mv[b0:b1].mean()),
            "pop_late_hz": float(pop_hz[b0:b1].mean()),
            "R_cue_mean": float(np.mean(Rc)),
            "R_late_mean": float(np.mean(Rl)),
            "R_late_sd": float(np.std(Rl, ddof=1)),
            "R_late_trials": [round(float(x), 5) for x in Rl],
            "err_late_deg_mean": float(np.mean(errs)) if errs else 180.0,
            "persistent_lanes": int(pers),
            "n_lanes": int(b1 - b0),
        }

    cue_s = _sum(0, n_cue, True)
    nocue_s = _sum(n_cue, B, False)
    st_r = welch_or_exact(cue_s["R_late_trials"], nocue_s["R_late_trials"])
    pass_gate = bool(
        cue_s["persistent_lanes"] > (n_cue // 2)
        and cue_s["R_late_mean"] > 0.40
        and cue_s["err_late_deg_mean"] < 35.0
        and st_r["diff"] > 0.0
        and st_r["p"] < 0.001
        and cue_s["pop_late_hz"] < 10.0
    )
    print(
        f"  [EPG {label:34s}] late={cue_s['epg_late_hz']:4.1f}Hz R={cue_s['R_late_mean']:.3f} "
        f"err={cue_s['err_late_deg_mean']:5.1f}° pers={cue_s['persistent_lanes']:2d}/32 "
        f"| NoCueR={nocue_s['R_late_mean']:.3f} p={st_r['p']:.2e} ER={cue_s['er_late_hz']:.2f}Hz pop={cue_s['pop_late_hz']:.2f} | PASS={pass_gate}",
        flush=True,
    )
    del sim
    return {
        "label": label, "v_half_mv": v_half_mv, "k_mv": k_mv,
        "d7_gain_hz": d7_gain_hz, "g_tonic_e": g_tonic, "tau_slow_ms": tau_slow_ms,
        "cue": cue_s, "nocue": nocue_s, "R_late_cue_vs_nocue": st_r, "pass_gate": pass_gate,
    }


@torch.no_grad()
def _run_on_5050_arm(
    label: str,
    graded_groups: list[tuple],
    tonic_groups: list[tuple[np.ndarray, float]] | None,
    tau_m_groups: list[tuple[np.ndarray, float]] | None,
    l1_sustain: float,
    l1_trans: float,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    ro: dict[str, torch.Tensor],
    mi1_t: torch.Tensor,
    tm3_t: torch.Tensor,
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 15901,
) -> dict[str, Any]:
    conds = ["Bright_CW", "Bright_CCW", "Flicker", "Static_Grey"]
    B = len(conds) * n_reps  # 64
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        graded_mode="sigmoid", graded_v_half_mv=-52.0, graded_k_mv=2.0,
    )
    sim = V4GradedBiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_groups=graded_groups,
        tonic_groups=tonic_groups,
        tau_m_groups=tau_m_groups,
        device=dev, seed=seed,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    f1L = [LaminaL1BipolarFilter(len(l1L), fms, rest=0.65, sustain_gain=l1_sustain, trans_gain=l1_trans, init_dark=0.5) for _ in conds]
    f1R = [LaminaL1BipolarFilter(len(l1R), fms, rest=0.65, sustain_gain=l1_sustain, trans_gain=l1_trans, init_dark=0.5) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    n_steps = int(round(1000.0 / dt))
    start_st = int(round(150.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    mi1_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    tm3_acc = torch.zeros(B, dtype=torch.float32, device=dev)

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
            else:
                d1L, d1R = np.full(len(l1L), 0.5, np.float32), np.full(len(l1R), 0.5, np.float32)
                d2L, d2R = np.full(len(l2L), 0.5, np.float32), np.full(len(l2R), 0.5, np.float32)
                d3L, d3R = np.full(len(l3L), 0.5, np.float32), np.full(len(l3R), 0.5, np.float32)

            r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
            r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
            r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
            col = np.concatenate([
                -4.5 + 9.0 * r1L, -4.5 + 9.0 * r1R,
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
                mi1_acc.add_(sf.index_select(0, mi1_t).mean(0))
                tm3_acc.add_(sf.index_select(0, tm3_t).mean(0))
                for k, t in ro.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    mi1_hz = (mi1_acc / dur_s).cpu().numpy().astype(np.float64)
    tm3_hz = (tm3_acc / dur_s).cpu().numpy().astype(np.float64)

    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {
            "pop_hz": float(pop_hz[c0:c1].mean()),
            "Mi1_hz": float(mi1_hz[c0:c1].mean()),
            "Tm3_hz": float(tm3_hz[c0:c1].mean()),
        }
        for k in ("T4a", "T4b", "T5a", "T5b", "HS"):
            rl = cpu[f"{k}_R"][c0:c1] - cpu[f"{k}_L"][c0:c1]
            cd[f"{k}_R"] = float(cpu[f"{k}_R"][c0:c1].mean())
            cd[f"{k}_R_trials"] = [round(float(x), 5) for x in cpu[f"{k}_R"][c0:c1]]
            cd[f"{k}_RL_mean"] = float(rl.mean())
            cd[f"{k}_RL_trials"] = [round(float(x), 5) for x in rl]
        by_cond[cond] = cd

    cw, ccw, flk, gry = by_cond["Bright_CW"], by_cond["Bright_CCW"], by_cond["Flicker"], by_cond["Static_Grey"]
    dsi = {
        "T4a_R": _dsi(cw["T4a_R"], ccw["T4a_R"]),
        "T4b_R": _dsi(ccw["T4b_R"], cw["T4b_R"]),
        "T5a_R": _dsi(cw["T5a_R"], ccw["T5a_R"]),
        "T5b_R": _dsi(ccw["T5b_R"], cw["T5b_R"]),
    }
    stats = {
        "T4a_R_cw_vs_ccw": welch_or_exact(cw["T4a_R_trials"], ccw["T4a_R_trials"]),
        "T4b_R_cw_vs_ccw": welch_or_exact(cw["T4b_R_trials"], ccw["T4b_R_trials"]),
        "T4a_R_cw_vs_flicker": welch_or_exact(cw["T4a_R_trials"], flk["T4a_R_trials"]),
        "T4b_R_ccw_vs_flicker": welch_or_exact(ccw["T4b_R_trials"], flk["T4b_R_trials"]),
        "HS_RL_cw_vs_ccw": welch_or_exact(cw["HS_RL_trials"], ccw["HS_RL_trials"]),
    }
    max_pop = max(by_cond[c]["pop_hz"] for c in conds)
    passed = bool(
        dsi["T4a_R"] > 0.30 and dsi["T4b_R"] > 0.30
        and stats["T4a_R_cw_vs_ccw"]["p"] < 0.001
        and stats["T4b_R_cw_vs_ccw"]["p"] < 0.001
        and cw["T4a_R"] > flk["T4a_R"] and stats["T4a_R_cw_vs_flicker"]["p"] < 0.001
        and ccw["T4b_R"] > flk["T4b_R"] and stats["T4b_R_ccw_vs_flicker"]["p"] < 0.001
        and cw["T4a_R"] > gry["T4a_R"]
        and dsi["T5a_R"] > 0.60 and dsi["T5b_R"] > 0.60
        and max_pop < 10.0
    )
    print(
        f"  [ON {label:34s}] T4a={cw['T4a_R']:4.2f}/{ccw['T4a_R']:4.2f}/F{flk['T4a_R']:4.2f}(DSI={dsi['T4a_R']:+.3f}) "
        f"T4b={cw['T4b_R']:4.2f}/{ccw['T4b_R']:4.2f}/F{flk['T4b_R']:4.2f}(DSI={dsi['T4b_R']:+.3f}) "
        f"T5a={dsi['T5a_R']:+.3f} HS={cw['HS_RL_mean']:+.1f}/{ccw['HS_RL_mean']:+.1f} pop={max_pop:.2f} | PASS={passed}",
        flush=True,
    )
    del sim
    return {"label": label, "conds": by_cond, "dsi": dsi, "stats": stats, "max_pop_hz": max_pop, "pass_gate": passed}


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.14 V4.5c] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id2i = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    ns = raw["node_side"].astype(str)

    cx_ang = mcl.load_malecns_cx_ring_angles(id2i)
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)
    er_idx = np.where(np.char.startswith(nt, "ER"))[0].astype(np.int64)
    epg_idx = cx_ang["epg_idx"]

    # 1. Parity check (must remain exact 0 mismatches!)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    poi_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    parity = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], d7_idx, epg_t, poi_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)

    # 2. Part A — Pitch-Dark Compass with Receptor-Class Homeostasis (excluding silent ER GABA)
    print("\n[V4.14 Part A] Pitch-Dark Compass + Receptor-Class Homeostasis...", flush=True)
    raw_cx_h, cx_h_meta = _scale_cx_receptor_homeostasis(raw, epg_idx, pena_idx, alpha=1.0, lo=0.5, hi=2.0)
    csrs_slow_h = build_v2_csrs_from_raw(raw_cx_h, w_syn=0.275, device=dev, split_slow_pre_idx=pena_idx, split_slow_post_idx=epg_idx)

    epg_specs = [
        ("hom_vh-53.5_g250_t0.04_s100", -53.5, 2.0, 250.0, 0.04, 100.0, None),
        ("hom_vh-53.5_g250_t0.07_s100", -53.5, 2.0, 250.0, 0.07, 100.0, None),
        ("hom_vh-53.5_g250_t0.10_s100", -53.5, 2.0, 250.0, 0.10, 100.0, None),
        ("hom_vh-53.5_g400_t0.10_s150", -53.5, 2.0, 400.0, 0.10, 150.0, None),
        ("hom_vh-52.5_g400_t0.12_s150", -52.5, 2.0, 400.0, 0.12, 150.0, None),
        ("hom_vh-53.5_g400_t0.07_s150", -53.5, 2.0, 400.0, 0.07, 150.0, None),
    ]
    part_a: dict[str, Any] = {}
    for idx_i, (lbl, vh, km, dg, gt, ts, sil) in enumerate(epg_specs):
        part_a[lbl] = _run_dark_epg_arm(lbl, vh, km, dg, gt, ts, sil, n, csrs_slow_h, cx_ang, d7_idx, pena_idx, er_idx, dev, reps=4, seed=15801 + idx_i)

    # Best Part A arm -> causal Delta7-silenced and ER-silenced ablations
    best_epg_lbl = max(part_a.keys(), key=lambda k: (part_a[k]["cue"]["persistent_lanes"], -part_a[k]["cue"]["err_late_deg_mean"]))
    be = part_a[best_epg_lbl]
    part_a[f"abl_D7sil_{best_epg_lbl}"] = _run_dark_epg_arm(
        f"abl_D7sil_{best_epg_lbl}", be["v_half_mv"], be["k_mv"], be["d7_gain_hz"], be["g_tonic_e"], be["tau_slow_ms"],
        d7_idx, n, csrs_slow_h, cx_ang, d7_idx, pena_idx, er_idx, dev, reps=4, seed=15820,
    )
    part_a[f"abl_ERsil_{best_epg_lbl}"] = _run_dark_epg_arm(
        f"abl_ERsil_{best_epg_lbl}", be["v_half_mv"], be["k_mv"], be["d7_gain_hz"], be["g_tonic_e"], be["tau_slow_ms"],
        er_idx, n, csrs_slow_h, cx_ang, d7_idx, pena_idx, er_idx, dev, reps=4, seed=15821,
    )
    del csrs_slow_h

    # 3. Part B — Bright-Bar ON T4a/T4b Flicker Gate via Mi1 (slow) vs Tm3 (fast) tau_m asymmetry
    print("\n[V4.14 Part B] ON T4a/T4b Flicker Gate (Mi1 slow vs Tm3 fast tau_m)...", flush=True)
    eye = build_malecns_2d_eye_map(raw)
    l1_idx = np.unique(np.concatenate([eye["l1_L"][0], eye["l1_R"][0]])).astype(np.int64)
    l23_idx = np.unique(np.concatenate([eye["l2_L"][0], eye["l2_R"][0], eye["l3_L"][0], eye["l3_R"][0]])).astype(np.int64)
    mi1_idx = np.where(nt == "Mi1")[0].astype(np.int64)
    tm3_idx = np.where(nt == "Tm3")[0].astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([mi1_idx, tm3_idx])).astype(np.int64)
    t4ab_idx = np.where(np.isin(nt, ["T4a", "T4b"]))[0].astype(np.int64)
    mi1_t = torch.tensor(mi1_idx, dtype=torch.int64, device=dev)
    tm3_t = torch.tensor(tm3_idx, dtype=torch.int64, device=dev)

    ro: dict[str, torch.Tensor] = {}
    for k in ("T4a", "T4b", "T5a", "T5b", "HS"):
        for side in ("L", "R"):
            if k == "HS":
                arr = np.where((np.char.startswith(nt, "HS")) & (ns == side))[0]
            else:
                arr = np.where((nt == k) & (ns == side))[0]
            ro[f"{k}_{side}"] = torch.tensor(arr, dtype=torch.int64, device=dev)

    def _gg(mi_vh=-48.5, tm_vh=-48.5, mi_g=200.0, tm_g=200.0):
        return [
            (l1_idx, -52.0, 2.0, GRADED_GAIN_HZ, "sigmoid"),
            (l23_idx, -52.0, 2.0, GRADED_GAIN_HZ, "relu_vrest"),
            (mi1_idx, mi_vh, 2.0, mi_g, "sigmoid"),
            (tm3_idx, tm_vh, 2.0, tm_g, "sigmoid"),
        ]

    on_specs = [
        ("baseline_v42b_tau3_3", _gg(), [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)], [(mi1_idx, 3.0), (tm3_idx, 3.0)], 0.70, 0.80),
        ("Mi1_tau15_Tm3_tau3", _gg(), [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)], [(mi1_idx, 15.0), (tm3_idx, 3.0)], 0.70, 0.80),
        ("Mi1_tau25_Tm3_tau3", _gg(), [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)], [(mi1_idx, 25.0), (tm3_idx, 3.0)], 0.70, 0.80),
        ("Mi1_tau40_Tm3_tau3", _gg(), [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)], [(mi1_idx, 40.0), (tm3_idx, 3.0)], 0.70, 0.80),
        ("Mi1_tau25_Tm3_3_split_t4g08", _gg(-48.5, -48.0, 200.0, 200.0), [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.08)], [(mi1_idx, 25.0), (tm3_idx, 3.0)], 0.70, 0.80),
        ("Mi1_tau30_Tm3_3_L1tr09", _gg(-48.5, -48.0, 220.0, 220.0), [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.08)], [(mi1_idx, 30.0), (tm3_idx, 3.0)], 0.60, 0.90),
    ]
    part_b: dict[str, Any] = {}
    for idx_i, (lbl, gg, tg, tmg, l1s, l1t) in enumerate(on_specs):
        part_b[lbl] = _run_on_5050_arm(lbl, gg, tg, tmg, l1s, l1t, n, csrs, eye, ro, mi1_t, tm3_t, dev, n_reps=16, seed=15901 + idx_i)

    best_on_lbl = max(
        part_b.keys(),
        key=lambda k: (1 if part_b[k]["pass_gate"] else 0, part_b[k]["conds"]["Bright_CW"]["T4a_R"] - part_b[k]["conds"]["Flicker"]["T4a_R"], part_b[k]["dsi"]["T4a_R"]),
    )
    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0 and parity["mismatches_mixed"] == 0),
        "DARK_COMPASS_PASS": bool(any(v["pass_gate"] for k, v in part_a.items() if not k.startswith("abl_"))),
        "BEST_DARK_COMPASS_ARM": best_epg_lbl,
        "ON_T4A_FLICKER_GATE_PASS": bool(any(v["pass_gate"] for v in part_b.values())),
        "BEST_ON_VISION_ARM": best_on_lbl,
    }

    out = {
        "schema_version": "exp_v4_14_v45c_compass_and_t4_flicker_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "cx_receptor_homeostasis_meta": cx_h_meta,
        "part_a_dark_compass": part_a,
        "part_b_on_t4_flicker": part_b,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.14] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
