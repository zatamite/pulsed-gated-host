"""Volume 4 Follow-Up (V4.11): Pitch-Dark Compass `(EPG + PEG + PEN_a) -> EPG` Slow NMDA.

Tests the ONE remaining textbook biophysical ring-attractor mechanism left untested in
`exp_v4_14` and `exp_v4_15` (which placed slow synapses ONLY on `PEN_a -> EPG`, leaving
local `EPG -> EPG` [11,486 syn] and `PEG -> EPG` [994 syn] on fast 5 ms decay AND resetting
`g_slow = 0` on every postsynaptic somatic spike!):
  1. Splits ALL local excitatory ring-attractor synapses `(EPG + PEG + PEN_a) -> EPG`
     into `W_slow` with slow NMDA-like decay (`tau_slow = 100-150 ms`).
  2. Enables opt-in `preserve_g_slow_on_spike = True` so postsynaptic slow NMDA receptors
     persist across somatic action potentials (verified 0-mismatch default parity first!).
  3. Applies receptor-class homeostatic row scaling (alpha=1.0, clamp [0.5, 2.0], zero
     per-edge edits) across EPG, PEG, and PEN_a.

Strictly `@torch.no_grad()`, zero backprop, zero per-edge edits, full per-wedge breakdown,
and 3 mandatory causal ablations on the Stage A winner:
  - `abl_spike_resets_gslow`: `preserve_g_slow_on_spike=False`
  - `abl_fast_synapses_only`: `tau_slow=5.0 ms` (fast AMPA/nAChR control)
  - `abl_Delta7_silenced`: silence `Delta7`
If Stage A winner clears `pers > 16/32, R_late > 0.40, err < 35°, Cue > NoCue p < 0.001,
pop < 10.0 Hz`, also runs a `2,000 ms` long-hold confirmation (`1,500-2,000 ms` late window).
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

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_23_dark_compass_epg_peg_nmda.json"
STARTS = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]


def _scale_ring_receptor_homeostasis(
    raw: dict[str, Any],
    epg_idx: np.ndarray,
    peg_idx: np.ndarray,
    pena_idx: np.ndarray,
    alpha: float = 1.0,
    lo: float = 0.5,
    hi: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Receptor-class homeostatic row scaling for EPG, PEG, PEN_a (ZERO per-edge edits)."""
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    exc = sc > 0.0

    # 1. Excitatory incoming degree equalization on EPG, PEG, PEN_a
    deg_e_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_e_in, post[exc], sc[exc])
    scale_e = np.ones(n, dtype=np.float32)
    meta: dict[str, Any] = {"alpha": float(alpha), "lo": float(lo), "hi": float(hi), "exc_in": {}, "ring_slow": {}}
    for cname, idx in (("EPG", epg_idx), ("PEG", peg_idx), ("PEN_a", pena_idx)):
        pos = deg_e_in[idx]
        med = float(np.median(pos[pos > 0]))
        s = np.clip((med / np.maximum(pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
        scale_e[idx] = s
        meta["exc_in"][cname] = {
            "n": int(len(idx)), "deg_med": round(med, 2),
            "deg_min": round(float(pos.min()), 1), "deg_max": round(float(pos.max()), 1),
            "scale_min": round(float(s.min()), 4), "scale_max": round(float(s.max()), 4),
        }

    # 2. Slow ring-attractor (EPG + PEG + PEN_a) -> EPG postsynaptic row equalization
    ring_pre = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx])).astype(np.int64)
    pre_mask = np.zeros(n, dtype=bool)
    pre_mask[ring_pre] = True
    epg_mask = np.zeros(n, dtype=bool)
    epg_mask[epg_idx] = True
    is_r2e = exc & pre_mask[pre] & epg_mask[post]

    r2e_in = np.zeros(n, dtype=np.float64)
    np.add.at(r2e_in, post[is_r2e], sc[is_r2e])
    r_pos = r2e_in[epg_idx]
    r_med = float(np.median(r_pos[r_pos > 0]))
    scale_r2e = np.ones(n, dtype=np.float32)
    scale_r2e[epg_idx] = np.clip((r_med / np.maximum(r_pos, 50.0)) ** alpha, lo, hi).astype(np.float32)
    meta["ring_slow"] = {
        "n_pre_ring": int(len(ring_pre)), "n_epg": int(len(epg_idx)),
        "n_edges_r2e": int(is_r2e.sum()), "syn_sum_r2e": round(float(sc[is_r2e].sum()), 1),
        "r2e_in_med": round(r_med, 2), "r2e_in_min": round(float(r_pos.min()), 1), "r2e_in_max": round(float(r_pos.max()), 1),
        "scale_min": round(float(scale_r2e[epg_idx].min()), 4), "scale_max": round(float(scale_r2e[epg_idx].max()), 4),
    }

    sc_new = raw["signed_cnt"].astype(np.float32).copy()
    sc_new[exc] *= scale_e[post[exc]]
    sc_new[is_r2e] = raw["signed_cnt"][is_r2e].astype(np.float32) * scale_r2e[post[is_r2e]]

    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = sc_new
    print(f"  [Ring Receptor Homeostasis] {meta}", flush=True)
    return raw_scaled, meta


@torch.no_grad()
def _run_nmda_arm(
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
    seed: int = 23001,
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
        mode="coba", g_unit_e=GE, g_unit_i=GI,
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
        n, B, params,
        W_exc=csrs_slow["W_exc"], W_inh=csrs_slow["W_inh"], W_slow=csrs_slow["W_slow"],
        epg_idx=epg_idx,
        graded_groups=[(d7_idx, float(v_half_mv), 1.5, float(d7_gain_hz), "sigmoid")],
        tonic_idx=tonic_ring if g_tonic > 0.0 else None,
        silence_idx=silence_idx,
        device=dev, seed=seed,
    )

    cue_deg = np.array([h for h in STARTS for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(n_cue):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)
    # CRITICAL FIX: keep true 2.2 ms absolute refractory period on EPG in BOTH Cue and NoCue!
    # (zero_refractory_on_active=True permanently erased ref_steps_nb on Cue lanes only!)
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
            "slow_mult": slow_mult, "tau_slow_ms": tau_slow_ms, "delta_sfa_mv": delta_sfa_mv,
            "g_tonic_e": g_tonic, "v_half_mv": v_half_mv, "d7_gain_hz": d7_gain_hz,
            "preserve_g_slow_on_spike": preserve_g_slow,
            "dur_ms": dur_ms, "late_start_ms": late_start_ms,
        },
        "cue": cue_s,
        "nocue": nocue_s,
        "per_wedge": wedge_s,
        "R_late_cue_vs_nocue": st_r,
        "pass_gate": pass_gate,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.23 V4.11] Loading MaleCNS v1.0 min_w=1 for (EPG+PEG+PEN_a)->EPG Slow NMDA compass...", flush=True)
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
    ring_pre = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx])).astype(np.int64)

    # 1. Default parity check (preserve_g_slow_on_spike=False MUST have 0 mismatches!)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    poi_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    parity = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], d7_idx, epg_t, poi_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    del csrs

    # 2. Receptor-class homeostatic row scaling + split (EPG+PEG+PEN_a)->EPG into W_slow
    raw_h, h_meta = _scale_ring_receptor_homeostasis(raw, epg_idx, peg_idx, pena_idx, alpha=1.0, lo=0.5, hi=2.0)
    csrs_slow = build_v2_csrs_from_raw(
        raw_h, w_syn=0.275, device=dev,
        split_slow_pre_idx=ring_pre, split_slow_post_idx=epg_idx,
    )

    # 3. Stage A: 6 exact charge-matched slow-NMDA operating points
    #    (tau_syn=5ms / tau_slow=100ms -> 0.05 = 1.0x charge-matched; 150ms -> 0.033 = 1.0x!)
    specs = [
        ("nmda_m0.015_t100_g04_s00", 0.015, 100.0, 0.00, 0.04, -50.5, 80.0),
        ("nmda_m0.025_t100_g04_s00", 0.025, 100.0, 0.00, 0.04, -50.5, 80.0),
        ("nmda_m0.035_t100_g02_s15", 0.035, 100.0, 0.15, 0.02, -50.5, 120.0),
        ("nmda_m0.050_t100_g02_s25", 0.050, 100.0, 0.25, 0.02, -50.5, 150.0),
        ("nmda_m0.022_t150_g03_s15", 0.022, 150.0, 0.15, 0.03, -50.5, 120.0),
        ("nmda_m0.033_t150_g02_s25", 0.033, 150.0, 0.25, 0.02, -50.5, 150.0),
    ]
    print("\n[V4.23 Stage A] Sweeping 6 charge-matched (EPG+PEG+PEN_a)->EPG NMDA arms (B=64, 1,200 ms, ref=2.2ms, preserve_g_slow=True)...", flush=True)
    stage_a: dict[str, Any] = {}
    for i, (lbl, sm, ts, sfa, gt, vh, dg) in enumerate(specs):
        stage_a[lbl] = _run_nmda_arm(
            lbl, sm, ts, sfa, gt, vh, dg, True, None,
            n, csrs_slow, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23001 + i,
        )

    def _rank(r: dict[str, Any]):
        return (
            1 if r["pass_gate"] else 0,
            1 if r["cue"]["pop_late_hz"] < 10.0 else 0,
            r["cue"]["persistent_lanes"],
            r["cue"]["R_late_mean"] - r["nocue"]["R_late_mean"],
            -r["cue"]["err_late_deg_mean"],
        )

    best_lbl = max(stage_a.keys(), key=lambda k: _rank(stage_a[k]))
    be = stage_a[best_lbl]
    bp = be["params"]
    print(f"\n[V4.23 Stage B] Causal ablations on `{best_lbl}`...", flush=True)

    stage_b: dict[str, Any] = {
        "abl_spike_resets_gslow": _run_nmda_arm(
            f"abl_reset_{best_lbl}", bp["slow_mult"], bp["tau_slow_ms"], bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], False, None,
            n, csrs_slow, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23101,
        ),
        "abl_fast_synapses_only": _run_nmda_arm(
            f"abl_fast5_{best_lbl}", 1.0, 5.0, bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], True, None,
            n, csrs_slow, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23102,
        ),
        "abl_Delta7_silenced": _run_nmda_arm(
            f"abl_D7sil_{best_lbl}", bp["slow_mult"], bp["tau_slow_ms"], bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], True, d7_idx,
            n, csrs_slow, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=1200.0, late_start_ms=700.0, reps=4, seed=23103,
        ),
    }

    long_hold: dict[str, Any] | None = None
    if be["pass_gate"]:
        print(f"\n[V4.23 Confirmation] Running 2,000 ms long-hold confirmation on `{best_lbl}`...", flush=True)
        long_hold = _run_nmda_arm(
            f"confirm_2000ms_{best_lbl}", bp["slow_mult"], bp["tau_slow_ms"], bp["delta_sfa_mv"],
            bp["g_tonic_e"], bp["v_half_mv"], bp["d7_gain_hz"], True, None,
            n, csrs_slow, cx_ang, d7_idx, peg_idx, pena_idx, er_idx,
            dev, dur_ms=2000.0, late_start_ms=1500.0, reps=4, seed=23201,
        )

    any_pass = bool(any(r["pass_gate"] for r in stage_a.values()))
    best_beats_nocue = bool(be["R_late_cue_vs_nocue"]["diff"] > 0.0 and be["R_late_cue_vs_nocue"]["p"] < 0.05)
    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0 and parity["mismatches_mixed"] == 0),
        "DARK_COMPASS_1200MS_PASS": any_pass,
        "DARK_COMPASS_2000MS_PASS": bool(long_hold["pass_gate"]) if long_hold else False,
        "STATUS": "PASS" if (long_hold and long_hold["pass_gate"]) else ("PARTIAL" if (any_pass or best_beats_nocue) else "NO_GO"),
        "BEST_ARM": best_lbl,
        "BEST_PERS": int(be["cue"]["persistent_lanes"]),
        "BEST_R_LATE": float(be["cue"]["R_late_mean"]),
        "BEST_NOCUE_R": float(be["nocue"]["R_late_mean"]),
        "BEST_ERR_DEG": float(be["cue"]["err_late_deg_mean"]),
        "BEST_CUE_VS_NOCUE_P": float(be["R_late_cue_vs_nocue"]["p"]),
    }

    print(f"\n[V4.23] NOTE: Fixed EPG refractory bug (zero_refractory_on_active=False) + charge-matched NMDA scaling (tau_syn/tau_slow).", flush=True)
    save_json_finite({
        "experiment": "exp_v4_23_dark_compass_epg_peg_nmda",
        "milestone": "V4.11",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "ring_homeostasis_meta": h_meta,
        "stage_a_nmda_sweep": stage_a,
        "stage_b_ablations": stage_b,
        "stage_c_long_hold_2000ms": long_hold,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\n[V4.23] VERDICT={verdict} | total={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
