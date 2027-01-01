"""Volume 4 Follow-Up (V4.11b): 360-deg Pitch-Dark Compass via E+I Receptor-Class Homeostasis.

CPU root-cause analysis of `exp_v4_23` revealed why wedges 0/45/90 deg drifted while
135/180/225/270/315 deg held:
  1. Only excitatory inputs to EPG were equalized; inhibitory ER GABA (-123,998 syn) was
     unscaled, imposing up to a 40% heavier GABA load on W2 (90 deg: -3,416/cell) vs
     W5 (225 deg: -2,442/cell).
  2. Local `EPG -> EPG` self-recurrence was lumped together with `(PEG + PEN_a) -> EPG`.
  3. Graded `Delta7` gain was only tested at 150 Hz (over-damping EPG to ~3.8 Hz) and
     0 Hz silenced (R=0.807, pers=18/32), never at intermediate 15-60 Hz.

This script applies strictly uniform per-postsynaptic-cell x per-receptor-class scaling
(ZERO per-edge weight edits, clamp [0.5, 2.0]) across:
  - `exc_in` on PEG and PEN_a (+ `other_exc2e` non-ring exc inputs on EPG)
  - `e2e`: `EPG -> EPG` local NMDA on EPG
  - `pp2e`: `(PEG + PEN_a) -> EPG` bridge NMDA on EPG
  - `inh2e`: all inhibitory (`sc < 0`, ER + Delta7 + GLNO) inputs on EPG

Strictly `@torch.no_grad()`, zero backprop, zero per-edge edits, `zero_refractory_on_active=False`
(true 2.2 ms EPG refractory period in both Cue and NoCue), `preserve_g_slow_on_spike=True`,
full per-wedge (0..315 deg) diagnostics, 3 mandatory causal ablations (`abl_spike_resets_gslow`,
`abl_fast_synapses_only`, `abl_no_inh_homeostasis`), and automatic 2,000 ms long-hold
confirmation if the Stage A winner clears the 1,200 ms gate.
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
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import circular_diff, decode_population_heading, save_json_finite, von_mises_rates, welch_or_exact
from exp_v4_14_v45c_compass_and_t4_flicker import DARK_BG_HZ, GE, GI, JOB48_JSON
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v4.engine.v4_graded_sim import V4GradedBiophysicalSimulator, V4GradedParams, verify_v42_parity

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_23b_dark_compass_ei_homeostasis.json"
STARTS = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]


def _compute_epg_wedge_balance(
    pre: np.ndarray,
    post: np.ndarray,
    sc: np.ndarray,
    epg_idx: np.ndarray,
    peg_idx: np.ndarray,
    pena_idx: np.ndarray,
    er_idx: np.ndarray,
    d7_idx: np.ndarray,
    epg_theta_deg: np.ndarray,
    n: int,
) -> dict[str, Any]:
    """Per-wedge (0..315 deg) mean incoming synapse count per EPG cell by class."""
    epg_m = np.zeros(n, dtype=bool)
    epg_m[epg_idx] = True
    pp_m = np.zeros(n, dtype=bool)
    pp_m[np.concatenate([peg_idx, pena_idx])] = True
    er_m = np.zeros(n, dtype=bool)
    er_m[er_idx] = True
    d7_m = np.zeros(n, dtype=bool)
    d7_m[d7_idx] = True

    exc = sc > 0.0
    inh = sc < 0.0
    post_epg = epg_m[post]

    e2e_in = np.zeros(n, dtype=np.float64)
    pp2e_in = np.zeros(n, dtype=np.float64)
    er2e_in = np.zeros(n, dtype=np.float64)
    d72e_in = np.zeros(n, dtype=np.float64)

    m_e2e = exc & epg_m[pre] & post_epg
    m_pp = exc & pp_m[pre] & post_epg
    m_er = inh & er_m[pre] & post_epg
    m_d7 = inh & d7_m[pre] & post_epg

    np.add.at(e2e_in, post[m_e2e], sc[m_e2e])
    np.add.at(pp2e_in, post[m_pp], sc[m_pp])
    np.add.at(er2e_in, post[m_er], sc[m_er])
    np.add.at(d72e_in, post[m_d7], sc[m_d7])

    theta_rad = np.deg2rad(np.asarray(epg_theta_deg, dtype=np.float64))
    out: dict[str, Any] = {}
    for hd in STARTS:
        hd_rad = math.radians(hd)
        diffs = np.abs(np.array([float(circular_diff(float(t), hd_rad)) for t in theta_rad], dtype=np.float64))
        sel = diffs < math.radians(22.5)
        cells = epg_idx[sel]
        if len(cells) == 0:
            out[f"{int(hd)}"] = {"n_cells": 0, "e2e": 0.0, "pp2e": 0.0, "er": 0.0, "d7": 0.0}
        else:
            out[f"{int(hd)}"] = {
                "n_cells": int(len(cells)),
                "e2e": round(float(e2e_in[cells].mean()), 2),
                "pp2e": round(float(pp2e_in[cells].mean()), 2),
                "er": round(float(er2e_in[cells].mean()), 2),
                "d7": round(float(d72e_in[cells].mean()), 2),
            }
    return out


def _print_wedge_balance(tag: str, wb: dict[str, Any]) -> None:
    print(f"  [Wedge Balance {tag}]", flush=True)
    for hd in STARTS:
        row = wb[f"{int(hd)}"]
        print(
            f"    W {int(hd):3d}° (n={row['n_cells']}): "
            f"e2e={row['e2e']:6.1f}  pp2e={row['pp2e']:6.1f}  ER={row['er']:8.1f}  D7={row['d7']:7.1f}",
            flush=True,
        )


def _scale_epg_ei_receptor_homeostasis(
    raw: dict[str, Any],
    epg_idx: np.ndarray,
    peg_idx: np.ndarray,
    pena_idx: np.ndarray,
    er_idx: np.ndarray,
    d7_idx: np.ndarray,
    epg_theta_deg: np.ndarray,
    alpha: float = 1.0,
    lo: float = 0.5,
    hi: float = 2.0,
    include_inh_homeostasis: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Uniform per-postsynaptic-cell x per-receptor-class E+I homeostasis (ZERO per-edge edits)."""
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    sc0 = raw["signed_cnt"].astype(np.float64)
    exc = sc0 > 0.0
    inh = sc0 < 0.0

    epg_mask = np.zeros(n, dtype=bool)
    epg_mask[epg_idx] = True
    pp_idx = np.unique(np.concatenate([peg_idx, pena_idx])).astype(np.int64)
    pp_mask = np.zeros(n, dtype=bool)
    pp_mask[pp_idx] = True
    ring_pre = np.unique(np.concatenate([epg_idx, pp_idx])).astype(np.int64)
    ring_pre_mask = np.zeros(n, dtype=bool)
    ring_pre_mask[ring_pre] = True

    wb_before = _compute_epg_wedge_balance(
        pre, post, sc0, epg_idx, peg_idx, pena_idx, er_idx, d7_idx, epg_theta_deg, n
    )

    meta: dict[str, Any] = {
        "alpha": float(alpha),
        "lo": float(lo),
        "hi": float(hi),
        "include_inh_homeostasis": bool(include_inh_homeostasis),
        "exc_in": {},
        "epg_pools": {},
        "wedge_balance_before": wb_before,
    }

    # 1. Total excitatory incoming degree equalization for PEG, PEN_a, and EPG's non-ring exc inputs
    deg_e_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_e_in, post[exc], sc0[exc])
    scale_e = np.ones(n, dtype=np.float32)
    for cname, idx in (("EPG", epg_idx), ("PEG", peg_idx), ("PEN_a", pena_idx)):
        pos = deg_e_in[idx]
        med = float(np.median(pos[pos > 0]))
        s = np.clip((med / np.maximum(pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
        scale_e[idx] = s
        meta["exc_in"][cname] = {
            "n": int(len(idx)),
            "deg_med": round(med, 2),
            "deg_min": round(float(pos.min()), 1),
            "deg_max": round(float(pos.max()), 1),
            "scale_min": round(float(s.min()), 4),
            "scale_max": round(float(s.max()), 4),
        }

    # Apply exc_in scaling to PEG, PEN_a (all exc inputs), and EPG (non-ring exc inputs only)
    sc_new = raw["signed_cnt"].astype(np.float32).copy()
    is_other_exc2e = exc & (~ring_pre_mask[pre]) & epg_mask[post]
    peg_pena_mask = np.zeros(n, dtype=bool)
    peg_pena_mask[pp_idx] = True
    is_exc_pp = exc & peg_pena_mask[post]
    sc_new[is_exc_pp] = (sc0[is_exc_pp] * scale_e[post[is_exc_pp]]).astype(np.float32)
    sc_new[is_other_exc2e] = (sc0[is_other_exc2e] * scale_e[post[is_other_exc2e]]).astype(np.float32)

    # 2. Separate receptor pool: e2e (EPG -> EPG local NMDA)
    is_e2e = exc & epg_mask[pre] & epg_mask[post]
    e2e_in = np.zeros(n, dtype=np.float64)
    np.add.at(e2e_in, post[is_e2e], sc0[is_e2e])
    e2e_pos = e2e_in[epg_idx]
    e2e_med = float(np.median(e2e_pos[e2e_pos > 0]))
    scale_e2e = np.ones(n, dtype=np.float32)
    scale_e2e[epg_idx] = np.clip((e2e_med / np.maximum(e2e_pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
    sc_new[is_e2e] = (sc0[is_e2e] * scale_e2e[post[is_e2e]]).astype(np.float32)
    meta["epg_pools"]["e2e"] = {
        "n_edges": int(is_e2e.sum()),
        "syn_sum_before": round(float(sc0[is_e2e].sum()), 1),
        "in_med": round(e2e_med, 2),
        "in_min": round(float(e2e_pos.min()), 1),
        "in_max": round(float(e2e_pos.max()), 1),
        "scale_min": round(float(scale_e2e[epg_idx].min()), 4),
        "scale_max": round(float(scale_e2e[epg_idx].max()), 4),
    }

    # 3. Separate receptor pool: pp2e ((PEG + PEN_a) -> EPG bridge NMDA)
    is_pp2e = exc & pp_mask[pre] & epg_mask[post]
    pp2e_in = np.zeros(n, dtype=np.float64)
    np.add.at(pp2e_in, post[is_pp2e], sc0[is_pp2e])
    pp2e_pos = pp2e_in[epg_idx]
    pp2e_med = float(np.median(pp2e_pos[pp2e_pos > 0]))
    scale_pp2e = np.ones(n, dtype=np.float32)
    scale_pp2e[epg_idx] = np.clip((pp2e_med / np.maximum(pp2e_pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
    sc_new[is_pp2e] = (sc0[is_pp2e] * scale_pp2e[post[is_pp2e]]).astype(np.float32)
    meta["epg_pools"]["pp2e"] = {
        "n_edges": int(is_pp2e.sum()),
        "syn_sum_before": round(float(sc0[is_pp2e].sum()), 1),
        "in_med": round(pp2e_med, 2),
        "in_min": round(float(pp2e_pos.min()), 1),
        "in_max": round(float(pp2e_pos.max()), 1),
        "scale_min": round(float(scale_pp2e[epg_idx].min()), 4),
        "scale_max": round(float(scale_pp2e[epg_idx].max()), 4),
    }

    # 4. Separate receptor pool: inh2e (all inhibitory sc < 0 -> EPG: ER + Delta7 + GLNO)
    is_inh2e = inh & epg_mask[post]
    inh_in_abs = np.zeros(n, dtype=np.float64)
    np.add.at(inh_in_abs, post[is_inh2e], np.abs(sc0[is_inh2e]))
    inh_pos = inh_in_abs[epg_idx]
    inh_med = float(np.median(inh_pos[inh_pos > 0]))
    if include_inh_homeostasis:
        scale_inh2e = np.ones(n, dtype=np.float32)
        scale_inh2e[epg_idx] = np.clip((inh_med / np.maximum(inh_pos, 100.0)) ** alpha, lo, hi).astype(np.float32)
        sc_new[is_inh2e] = (sc0[is_inh2e] * scale_inh2e[post[is_inh2e]]).astype(np.float32)
        smin, smax = float(scale_inh2e[epg_idx].min()), float(scale_inh2e[epg_idx].max())
    else:
        smin, smax = 1.0, 1.0
    meta["epg_pools"]["inh2e"] = {
        "applied": bool(include_inh_homeostasis),
        "n_edges": int(is_inh2e.sum()),
        "syn_sum_abs_before": round(float(np.abs(sc0[is_inh2e]).sum()), 1),
        "in_abs_med": round(inh_med, 2),
        "in_abs_min": round(float(inh_pos.min()), 1),
        "in_abs_max": round(float(inh_pos.max()), 1),
        "scale_min": round(smin, 4),
        "scale_max": round(smax, 4),
    }

    wb_after = _compute_epg_wedge_balance(
        pre, post, sc_new.astype(np.float64), epg_idx, peg_idx, pena_idx, er_idx, d7_idx, epg_theta_deg, n
    )
    meta["wedge_balance_after"] = wb_after

    print(f"  [E+I Receptor Homeostasis include_inh={include_inh_homeostasis}] pools={meta['epg_pools']}", flush=True)
    if include_inh_homeostasis:
        _print_wedge_balance("BEFORE", wb_before)
        _print_wedge_balance("AFTER (E+I)", wb_after)
    else:
        _print_wedge_balance("AFTER (NO inh2e)", wb_after)

    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = sc_new
    return raw_scaled, meta


@torch.no_grad()
def _run_ei_arm(
    label: str,
    slow_mult: float,
    tau_slow_ms: float,
    delta_sfa_mv: float,
    g_tonic: float,
    v_half_mv: float,
    d7_gain_hz: float,
    preserve_g_slow: bool,
    silence_idx: np.ndarray | None,
    n: int,
    csrs_slow: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    peg_idx: np.ndarray,
    pena_idx: np.ndarray,
    er_idx: np.ndarray,
    dev: torch.device,
    dur_ms: float = 1200.0,
    late_start_ms: float = 700.0,
    reps: int = 4,
    seed: int = 23501,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_cue = len(STARTS) * reps  # 32
    B = n_cue * 2               # 64
    epg_idx = cx_ang["epg_idx"]
    epg_rad = np.deg2rad(np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)
    peg_t = torch.tensor(peg_idx, dtype=torch.int64, device=dev)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=dev)
    er_t = torch.tensor(er_idx, dtype=torch.int64, device=dev)
    tonic_ring = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx])).astype(np.int64)

    params = V4GradedParams(
        mode="coba",
        g_unit_e=GE,
        g_unit_i=GI,
        g_unit_slow=GE * float(slow_mult),
        tau_slow=float(tau_slow_ms),
        graded_gain_hz=float(d7_gain_hz),
        delta_sfa_mv=float(delta_sfa_mv),
        g_tonic_e=float(g_tonic),
        graded_mode="sigmoid",
        graded_v_half_mv=float(v_half_mv),
        graded_k_mv=1.5,
        preserve_g_slow_on_spike=bool(preserve_g_slow),
    )
    sim = V4GradedBiophysicalSimulator(
        n,
        B,
        params,
        W_exc=csrs_slow["W_exc"],
        W_inh=csrs_slow["W_inh"],
        W_slow=csrs_slow["W_slow"],
        epg_idx=epg_idx,
        graded_groups=[(d7_idx, float(v_half_mv), 1.5, float(d7_gain_hz), "sigmoid")],
        tonic_idx=tonic_ring if g_tonic > 0.0 else None,
        silence_idx=silence_idx,
        device=dev,
        seed=seed,
    )

    cue_deg = np.array([h for h in STARTS for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(n_cue):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)

    # True 2.2 ms absolute refractory period on EPG in BOTH Cue and NoCue lanes.
    pi_cue, pp_cue = sim.configure_poisson_inputs(epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=False)
    r_bg = torch.full((len(epg_idx), B), DARK_BG_HZ, dtype=torch.float32, device=dev)
    pi_bg, pp_bg = sim.configure_poisson_inputs(epg_t, r_bg, zero_refractory_on_active=False)

    dt = params.dt
    st_cue = int(round(200.0 / dt))
    st_late_0 = int(round(late_start_ms / dt))
    st_tot = int(round(dur_ms / dt))
    late_s = (dur_ms - late_start_ms) * 1e-3

    c_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_peg = torch.zeros(B, dtype=torch.float32, device=dev)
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
            c_peg.add_(spk.index_select(0, peg_t).to(torch.float32).mean(0))
            c_pena.add_(spk.index_select(0, pena_t).to(torch.float32).mean(0))
            c_er.add_(spk.index_select(0, er_t).to(torch.float32).mean(0))
            pop_acc.add_(spk.to(torch.float32).mean(0))
            d7_v_acc.add_(sim.v.index_select(0, d7_t).mean(0))

    r_c = (c_cue / 0.200).cpu().numpy()
    r_l = (c_late / late_s).cpu().numpy()
    peg_hz = (c_peg / late_s).cpu().numpy()
    pena_hz = (c_pena / late_s).cpu().numpy()
    er_hz = (c_er / late_s).cpu().numpy()
    pop_hz = (pop_acc / late_s).cpu().numpy()
    d7_v_mv = (d7_v_acc / max(1, st_tot - st_late_0)).cpu().numpy()

    def _sum(b0: int, b1: int, is_cue: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        _, Rc = decode_population_heading(r_c[:, b0:b1], epg_rad)
        hl_rad, Rl = decode_population_heading(r_l[:, b0:b1], epg_rad)
        errs = []
        pers = 0
        wedge_rows: dict[str, Any] = {}
        for i in range(b1 - b0):
            rl_i = float(Rl[i])
            if rl_i > 0.0 and math.isfinite(float(hl_rad[i])) and is_cue:
                err = abs(math.degrees(float(circular_diff(float(hl_rad[i]), math.radians(cue_deg[i])))))
                errs.append(err)
                if rl_i > 0.40 and err < 35.0:
                    pers += 1
        if is_cue:
            for wi, hd in enumerate(STARTS):
                j0, j1 = wi * reps, (wi + 1) * reps
                w_errs = []
                w_pers = 0
                for j in range(j0, j1):
                    rj = float(Rl[j])
                    if rj > 0.0 and math.isfinite(float(hl_rad[j])):
                        e = abs(math.degrees(float(circular_diff(float(hl_rad[j]), math.radians(hd)))))
                        w_errs.append(e)
                        if rj > 0.40 and e < 35.0:
                            w_pers += 1
                wedge_rows[f"{int(hd)}"] = {
                    "R_late": round(float(np.mean(Rl[j0:j1])), 4),
                    "err_deg": round(float(np.mean(w_errs)), 2) if w_errs else 180.0,
                    "pers": int(w_pers),
                }
        return {
            "epg_cue_hz": round(float(r_c[:, b0:b1].mean()), 3),
            "epg_late_hz": round(float(r_l[:, b0:b1].mean()), 3),
            "peg_late_hz": round(float(peg_hz[b0:b1].mean()), 3),
            "pena_late_hz": round(float(pena_hz[b0:b1].mean()), 3),
            "er_late_hz": round(float(er_hz[b0:b1].mean()), 3),
            "d7_late_v_mv": round(float(d7_v_mv[b0:b1].mean()), 2),
            "pop_late_hz": round(float(pop_hz[b0:b1].mean()), 3),
            "R_cue_mean": round(float(np.mean(Rc)), 4),
            "R_late_mean": round(float(np.mean(Rl)), 4),
            "R_late_sd": round(float(np.std(Rl, ddof=1)), 4),
            "R_late_trials": [round(float(x), 5) for x in Rl],
            "err_late_deg_mean": round(float(np.mean(errs)), 2) if errs else 180.0,
            "persistent_lanes": int(pers),
            "n_lanes": int(b1 - b0),
        }, wedge_rows

    cue_s, wedge_s = _sum(0, n_cue, True)
    nocue_s, _ = _sum(n_cue, B, False)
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
        f"  [{label:26s}] cue={cue_s['epg_cue_hz']:5.1f} late={cue_s['epg_late_hz']:5.1f}Hz "
        f"R={cue_s['R_late_mean']:.3f} err={cue_s['err_late_deg_mean']:5.1f}° pers={cue_s['persistent_lanes']:2d}/32 "
        f"| NC_R={nocue_s['R_late_mean']:.3f} p={st_r['p']:.2e} | D7v={cue_s['d7_late_v_mv']:5.1f} pop={cue_s['pop_late_hz']:.2f} "
        f"PASS={pass_gate} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "params": {
            "slow_mult": slow_mult,
            "tau_slow_ms": tau_slow_ms,
            "delta_sfa_mv": delta_sfa_mv,
            "g_tonic_e": g_tonic,
            "v_half_mv": v_half_mv,
            "d7_gain_hz": d7_gain_hz,
            "preserve_g_slow_on_spike": preserve_g_slow,
            "dur_ms": dur_ms,
            "late_start_ms": late_start_ms,
        },
        "cue": cue_s,
        "nocue": nocue_s,
        "per_wedge": wedge_s,
        "R_late_cue_vs_nocue": st_r,
        "pass_gate": pass_gate,
    }


def _print_per_wedge(tag: str, per_wedge: dict[str, Any]) -> None:
    parts = []
    for hd in STARTS:
        w = per_wedge[f"{int(hd)}"]
        parts.append(f"{int(hd)}°:{w['pers']}/4(R={w['R_late']:.2f},e={w['err_deg']:.1f}°)")
    print(f"  [Per-Wedge {tag}] " + " | ".join(parts), flush=True)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.23b V4.11b] Loading MaleCNS v1.0 min_w=1 for E+I Receptor-Class Homeostasis compass...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id2i = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)

    cx_ang = mcl.load_malecns_cx_ring_angles(id2i)
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)
    peg_idx = np.where(nt == "PEG")[0].astype(np.int64)
    er_idx = np.where(np.char.startswith(nt, "ER"))[0].astype(np.int64)
    epg_idx = cx_ang["epg_idx"]
    epg_theta_deg = np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64)
    ring_pre = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx])).astype(np.int64)

    # 1. Default parity check (preserve_g_slow_on_spike=False MUST have 0 mismatches!)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    poi_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    parity = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], d7_idx, epg_t, poi_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    if parity["mismatches"] != 0 or parity["mismatches_mixed"] != 0:
        raise RuntimeError(f"Parity check failed: {parity}")
    del csrs
    torch.cuda.empty_cache()

    # 2. E+I receptor-class homeostasis + split (EPG+PEG+PEN_a)->EPG into W_slow
    raw_ei, ei_meta = _scale_epg_ei_receptor_homeostasis(
        raw, epg_idx, peg_idx, pena_idx, er_idx, d7_idx, epg_theta_deg,
        alpha=1.0, lo=0.5, hi=2.0, include_inh_homeostasis=True,
    )
    csrs_ei = build_v2_csrs_from_raw(
        raw_ei, w_syn=0.275, device=dev,
        split_slow_pre_idx=ring_pre, split_slow_post_idx=epg_idx,
    )
    del raw_ei

    # 3. Stage A: 6 surgical intact-brain arms (Delta7 sweet spot + SFA + NMDA mult)
    specs = [
        ("ei_m0.033_d7g0_s25",  0.033, 150.0, 0.25, 0.02, -50.5,  0.0),
        ("ei_m0.033_d7g15_s25", 0.033, 150.0, 0.25, 0.02, -50.5, 15.0),
        ("ei_m0.033_d7g30_s25", 0.033, 150.0, 0.25, 0.02, -50.5, 30.0),
        ("ei_m0.033_d7g30_s00", 0.033, 150.0, 0.00, 0.02, -50.5, 30.0),
        ("ei_m0.033_d7g60_s00", 0.033, 150.0, 0.00, 0.02, -50.5, 60.0),
        ("ei_m0.042_d7g50_s15", 0.042, 150.0, 0.15, 0.02, -50.5, 50.0),
    ]
    print(
        "\n[V4.23b Stage A] Sweeping 6 E+I homeostasis + Delta7 sweet-spot arms "
        "(B=64, 1,200 ms, tau_slow=150 ms, ref=2.2 ms, preserve_g_slow=True)...",
        flush=True,
    )
    stage_a: dict[str, Any] = {}
    for i, (lbl, sm, ts, sfa, gt, vh, dg) in enumerate(specs):
        stage_a[lbl] = _run_ei_arm(
            lbl, sm, ts, sfa, gt, vh, dg, True, None,
            n, csrs_ei, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23501 + i,
        )

    def _rank(r: dict[str, Any]):
        return (
            1 if r["pass_gate"] else 0,
            1 if r["cue"]["pop_late_hz"] < 10.0 else 0,
            r["cue"]["persistent_lanes"],
            -r["cue"]["err_late_deg_mean"],
            r["cue"]["R_late_mean"] - r["nocue"]["R_late_mean"],
        )

    best_lbl = max(stage_a.keys(), key=lambda k: _rank(stage_a[k]))
    be = stage_a[best_lbl]
    bp = be["params"]
    print(f"\n[V4.23b Stage A Winner] `{best_lbl}`", flush=True)
    _print_per_wedge(best_lbl, be["per_wedge"])

    # 4. Stage B (part 1): ablations sharing csrs_ei
    print(f"\n[V4.23b Stage B] Causal ablations on `{best_lbl}` (part 1: csrs_ei)...", flush=True)
    stage_b: dict[str, Any] = {
        "abl_spike_resets_gslow": _run_ei_arm(
            f"abl_reset_{best_lbl}", bp["slow_mult"], bp["tau_slow_ms"], bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], False, None,
            n, csrs_ei, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23601,
        ),
        "abl_fast_synapses_only": _run_ei_arm(
            f"abl_fast5_{best_lbl}", 1.0, 5.0, bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], True, None,
            n, csrs_ei, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23602,
        ),
    }

    # 5. Stage C: 2,000 ms long-hold confirmation while csrs_ei is still loaded!
    long_hold: dict[str, Any] | None = None
    if be["pass_gate"]:
        print(f"\n[V4.23b Stage C] Running 2,000 ms long-hold confirmation on `{best_lbl}`...", flush=True)
        long_hold = _run_ei_arm(
            f"confirm_2000ms_{best_lbl}", bp["slow_mult"], bp["tau_slow_ms"], bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], True, None,
            n, csrs_ei, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=2000.0, late_start_ms=1500.0, reps=4, seed=23701,
        )
        _print_per_wedge(f"2000ms_{best_lbl}", long_hold["per_wedge"])

    # Free csrs_ei before building csrs_no_inh (VRAM headroom on 16GB RTX 5070 Ti)
    del csrs_ei
    torch.cuda.empty_cache()

    # 6. Stage B (part 2): causal ablation WITHOUT inh2e (ER/D7/GLNO) homeostasis
    print(f"\n[V4.23b Stage B] Causal ablation (part 2: abl_no_inh_homeostasis) on `{best_lbl}`...", flush=True)
    raw_no_inh, no_inh_meta = _scale_epg_ei_receptor_homeostasis(
        raw, epg_idx, peg_idx, pena_idx, er_idx, d7_idx, epg_theta_deg,
        alpha=1.0, lo=0.5, hi=2.0, include_inh_homeostasis=False,
    )
    csrs_no_inh = build_v2_csrs_from_raw(
        raw_no_inh, w_syn=0.275, device=dev,
        split_slow_pre_idx=ring_pre, split_slow_post_idx=epg_idx,
    )
    del raw_no_inh
    stage_b["abl_no_inh_homeostasis"] = _run_ei_arm(
        f"abl_no_inh_{best_lbl}", bp["slow_mult"], bp["tau_slow_ms"], bp["delta_sfa_mv"],
        bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], True, None,
        n, csrs_no_inh, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
        dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23603,
    )
    _print_per_wedge(f"no_inh_{best_lbl}", stage_b["abl_no_inh_homeostasis"]["per_wedge"])
    del csrs_no_inh
    torch.cuda.empty_cache()

    any_pass = bool(any(r["pass_gate"] for r in stage_a.values()))
    best_beats_nocue = bool(be["R_late_cue_vs_nocue"]["diff"] > 0.0 and be["R_late_cue_vs_nocue"]["p"] < 0.05)
    lh_pass = bool(long_hold["pass_gate"]) if long_hold else False
    w_pers_counts = [int(be["per_wedge"][f"{int(hd)}"]["pers"]) for hd in STARTS]
    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0 and parity["mismatches_mixed"] == 0),
        "DARK_COMPASS_1200MS_PASS": any_pass,
        "DARK_COMPASS_2000MS_PASS": lh_pass,
        "STATUS": "PASS" if lh_pass else ("PARTIAL" if (any_pass or best_beats_nocue) else "NO_GO"),
        "BEST_ARM": best_lbl,
        "BEST_PERS": int(be["cue"]["persistent_lanes"]),
        "BEST_WEDGES_GE2_OF_4": int(sum(1 for x in w_pers_counts if x >= 2)),
        "BEST_WEDGES_PERS_COUNTS": w_pers_counts,
        "BEST_R_LATE": float(be["cue"]["R_late_mean"]),
        "BEST_NOCUE_R": float(be["nocue"]["R_late_mean"]),
        "BEST_ERR_DEG": float(be["cue"]["err_late_deg_mean"]),
        "BEST_POP_HZ": float(be["cue"]["pop_late_hz"]),
        "BEST_CUE_VS_NOCUE_P": float(be["R_late_cue_vs_nocue"]["p"]),
        "ABL_RESET_PERS": int(stage_b["abl_spike_resets_gslow"]["cue"]["persistent_lanes"]),
        "ABL_FAST5_PERS": int(stage_b["abl_fast_synapses_only"]["cue"]["persistent_lanes"]),
        "ABL_NO_INH_PERS": int(stage_b["abl_no_inh_homeostasis"]["cue"]["persistent_lanes"]),
        "ABL_NO_INH_ERR_DEG": float(stage_b["abl_no_inh_homeostasis"]["cue"]["err_late_deg_mean"]),
    }

    save_json_finite(
        {
            "experiment": "exp_v4_23b_dark_compass_ei_homeostasis",
            "milestone": "V4.11b",
            "dataset": "malecns_v1.0_traced_only",
            "parity_check": parity,
            "ei_homeostasis_meta": ei_meta,
            "no_inh_homeostasis_meta": {
                "epg_pools": no_inh_meta["epg_pools"],
                "wedge_balance_after": no_inh_meta["wedge_balance_after"],
            },
            "stage_a_ei_sweep": stage_a,
            "stage_b_ablations": stage_b,
            "stage_c_long_hold_2000ms": long_hold,
            "verdict": verdict,
            "total_runtime_sec": round(time.perf_counter() - t0, 2),
        },
        OUT_JSON,
    )
    print(f"\n[V4.23b] VERDICT={verdict} | total={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
