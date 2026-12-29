"""Arc 6.5 Stage 2 (G_6_5_2): Zero-clamp bilateral PFL3/DNa02 goal steering & matched min_w=5 audit.

Strict discipline:
  - 138,639 neurons (FlyWire v783, zero synapse-count edits)
  - ZERO hub clamping (NoClamp), standard v_rest = -52.0 mV
  - NT_HYGIENE (mute_fc2_5ht=False primary; mute_fc2_5ht=True sensitivity check)
  - Slowpoke SFA on EPG (tau_sfa=120.0 ms, delta_sfa=0.5 mV)
  - fc2_peak = 220.0 Hz, epg_peak = 120.0 Hz, kappa = 3.0, 1000 ms (readout 200..1000 ms)
  - @torch.no_grad(), zero backpropagation, zero edits to frozen src/

Parts:
  - Part A: 4 goals (0 deg N=8; 90/180/270 deg N=4 each) scoring DNa02(L-R),
            PFL3(R-L), PFL2 peak error from (goal+180), and DNa02_L/R min/mean/max Hz.
  - Part B: FC2_OFF (0 Hz, N=8), FC2_UNIFORM (47.1 Hz, N=8),
            FC2_SHUF (8 distinct per-seed FC2 phase shuffles, N=8),
            plus mute_fc2_5ht=True sensitivity (goal=0 deg, N=4).
  - Part C: Matched apples-to-apples min_w=5 vs min_w=1 (goal=0 deg, N=8, exact same
            NoClamp NT_HYGIENE + SFA), reporting BOTH DNa02(L-R) and PFL3(R-L).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.arc6.cx_utils import (
    DATA_FLYWIRE,
    circular_diff,
    decode_population_heading,
    fit_sinusoid,
    load_completeness_map,
    load_cx_ring_atlas,
    save_json_finite,
    validate_cell_records,
    von_mises_rates,
)
from experiments.arc6_5.cx_biophysics import (
    CXBioParams,
    CXBiophysicalSimulator,
    build_nt_hygiene_v783,
)
from src.neurons import LIFParams

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ARC6_5 = REPO_ROOT / "results" / "arc6_5"


@torch.no_grad()
def _run_steering_cond(
    W_main: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    pfl3_idx: np.ndarray,
    pfl3_L_pos: list[int],
    pfl3_R_pos: list[int],
    pfl2_idx: np.ndarray,
    pfl2_theta: np.ndarray,
    dna02_L_idx: int,
    dna02_R_idx: int,
    headings_deg: list[float],
    n_seeds: int,
    goal_deg: float,
    mode: str,
    fc2_peak_hz: float,
    epg_peak_hz: float,
    kappa: float,
    bio: CXBioParams,
    params: LIFParams,
    device: torch.device,
    seed: int,
    total_ms: float = 1000.0,
    readout_start_ms: float = 200.0,
    fc2_unif_hz: float = 47.1,
) -> dict[str, Any]:
    """Run one steering condition across 8 headings x n_seeds with ZERO hub clamping."""
    n_h = len(headings_deg)
    B = n_h * n_seeds
    n_epg = len(epg_idx)
    n_fc2 = len(fc2_idx)
    goal_rad = math.radians(goal_deg)

    sim = CXBiophysicalSimulator(
        n_neurons=n_neurons,
        batch_size=B,
        W_main=W_main,
        W_glucl=None,
        epg_idx=epg_idx,
        pfl3_idx=pfl3_idx,
        bio=bio,
        params=params,
        device=device,
        seed=seed,
        clamp_idx=None,
        ablate_idx=None,
    )

    poi_idx = torch.tensor(list(epg_idx) + list(fc2_idx), dtype=torch.int64, device=device)
    rates_np = np.zeros((n_epg + n_fc2, B), dtype=np.float32)

    # Precompute 8 distinct FC2 theta permutations for FC2_SHUF (one per seed lane)
    shuf_rng = np.random.default_rng(seed + 777)
    shuf_thetas = [shuf_rng.permutation(fc2_theta) for _ in range(n_seeds)]

    for hi, hd in enumerate(headings_deg):
        epg_prof = von_mises_rates(epg_theta, math.radians(hd), peak_hz=epg_peak_hz, kappa=kappa, base_hz=0.0)
        for s in range(n_seeds):
            b = hi * n_seeds + s
            rates_np[:n_epg, b] = epg_prof
            if mode == "goal":
                rates_np[n_epg:, b] = von_mises_rates(fc2_theta, goal_rad, peak_hz=fc2_peak_hz, kappa=kappa, base_hz=0.0)
            elif mode == "off":
                rates_np[n_epg:, b] = 0.0
            elif mode == "uniform":
                rates_np[n_epg:, b] = float(fc2_unif_hz)
            elif mode == "shuf":
                rates_np[n_epg:, b] = von_mises_rates(shuf_thetas[s], goal_rad, peak_hz=fc2_peak_hz, kappa=kappa, base_hz=0.0)
            else:
                raise ValueError(f"Unknown mode: {mode}")

    rates_t = torch.from_numpy(rates_np).to(device)
    pfl3_t = sim.pfl3_t
    pfl2_t = torch.tensor(pfl2_idx, dtype=torch.int64, device=device)
    dna_t = torch.tensor([dna02_L_idx, dna02_R_idx], dtype=torch.int64, device=device)
    epg_t = sim.epg_t

    total_steps = int(round(total_ms / params.dt))
    start_step = int(round(readout_start_ms / params.dt))
    dur_s = (total_ms - readout_start_ms) * 1e-3

    spk_epg = torch.zeros((n_epg, B), dtype=torch.float32, device=device)
    spk_pfl3 = torch.zeros((len(pfl3_idx), B), dtype=torch.float32, device=device)
    spk_pfl2 = torch.zeros((len(pfl2_idx), B), dtype=torch.float32, device=device)
    spk_dna = torch.zeros((2, B), dtype=torch.float32, device=device)

    for st in range(total_steps):
        spk = sim.step_cx(poi_idx, rates_t)
        if st >= start_step:
            spk_epg.add_(spk.index_select(0, epg_t).to(torch.float32))
            spk_pfl3.add_(spk.index_select(0, pfl3_t).to(torch.float32))
            spk_pfl2.add_(spk.index_select(0, pfl2_t).to(torch.float32))
            spk_dna.add_(spk.index_select(0, dna_t).to(torch.float32))

    r_epg = (spk_epg / dur_s).cpu().numpy()
    r_pfl3 = (spk_pfl3 / dur_s).cpu().numpy()
    r_pfl2 = (spk_pfl2 / dur_s).cpu().numpy()
    r_dna = (spk_dna / dur_s).cpu().numpy()

    pfl3_L_mean = np.zeros(n_h, dtype=np.float64)
    pfl3_R_mean = np.zeros(n_h, dtype=np.float64)
    dna_L_mean = np.zeros(n_h, dtype=np.float64)
    dna_R_mean = np.zeros(n_h, dtype=np.float64)
    pfl2_sum_by_h = np.zeros(n_h, dtype=np.float64)
    epg_R_by_h = np.zeros(n_h, dtype=np.float64)
    epg_pk_by_h = np.zeros(n_h, dtype=np.float64)

    for hi in range(n_h):
        sl = slice(hi * n_seeds, (hi + 1) * n_seeds)
        pfl3_L_mean[hi] = float(np.mean(r_pfl3[pfl3_L_pos, sl]))
        pfl3_R_mean[hi] = float(np.mean(r_pfl3[pfl3_R_pos, sl]))
        dna_L_mean[hi] = float(np.mean(r_dna[0, sl]))
        dna_R_mean[hi] = float(np.mean(r_dna[1, sl]))
        pfl2_sum_by_h[hi] = float(np.mean(r_pfl2[:, sl]))
        _, R_h = decode_population_heading(r_epg[:, sl], epg_theta)
        epg_R_by_h[hi] = float(np.nanmean(R_h))
        epg_pk_by_h[hi] = float(np.mean(r_epg[:, sl].max(axis=0)))

    ang_rad = np.radians(headings_deg)
    pfl3_diff = pfl3_R_mean - pfl3_L_mean
    dna_diff = dna_L_mean - dna_R_mean

    fit_pfl3 = fit_sinusoid(ang_rad, pfl3_diff, goal_rad=goal_rad, n_perm=5000, seed=seed + 11)
    fit_dna = fit_sinusoid(ang_rad, dna_diff, goal_rad=goal_rad, n_perm=5000, seed=seed + 17)

    # PFL2 peak heading error relative to goal + 180 deg
    c_p2 = float(np.sum(pfl2_sum_by_h * np.cos(ang_rad)))
    s_p2 = float(np.sum(pfl2_sum_by_h * np.sin(ang_rad)))
    pfl2_peak_deg = (math.degrees(math.atan2(s_p2, c_p2)) % 360.0) if math.hypot(c_p2, s_p2) > 1e-6 else float("nan")
    target_anti_rad = (goal_rad + math.pi)
    pfl2_err_deg = abs(math.degrees(circular_diff(math.radians(pfl2_peak_deg), target_anti_rad))) if np.isfinite(pfl2_peak_deg) else float("nan")

    # Per-seed shuffle stats when mode == "shuf"
    per_seed_shuf = None
    if mode == "shuf":
        n_p3_neg = 0
        n_dn_neg = 0
        p3_sins = []
        dn_sins = []
        for s in range(n_seeds):
            p3_s = np.array([
                float(np.mean(r_pfl3[pfl3_R_pos, hi * n_seeds + s])) - float(np.mean(r_pfl3[pfl3_L_pos, hi * n_seeds + s]))
                for hi in range(n_h)
            ])
            dn_s = np.array([
                float(r_dna[0, hi * n_seeds + s]) - float(r_dna[1, hi * n_seeds + s])
                for hi in range(n_h)
            ])
            fp = fit_sinusoid(ang_rad, p3_s, goal_rad=goal_rad, n_perm=500, seed=seed + 100 + s)
            fd = fit_sinusoid(ang_rad, dn_s, goal_rad=goal_rad, n_perm=500, seed=seed + 200 + s)
            p3_sins.append(fp["sin_amp"])
            dn_sins.append(fd["sin_amp"])
            if fp["sin_amp"] < 0.0:
                n_p3_neg += 1
            if fd["sin_amp"] < 0.0:
                n_dn_neg += 1
        per_seed_shuf = {
            "n_seeds": n_seeds,
            "n_pfl3_neg_sinA": n_p3_neg,
            "n_dna02_neg_sinA": n_dn_neg,
            "pfl3_sinA_per_seed": p3_sins,
            "dna02_sinA_per_seed": dn_sins,
        }

    return {
        "mode": mode,
        "goal_deg": float(goal_deg),
        "n_seeds": n_seeds,
        "batch_size": B,
        "clamped_exr6_5": False,
        "epg_R_mean": float(np.mean(epg_R_by_h)),
        "epg_peak_hz_mean": float(np.mean(epg_pk_by_h)),
        "pfl3_L_hz": [float(x) for x in pfl3_L_mean],
        "pfl3_R_hz": [float(x) for x in pfl3_R_mean],
        "pfl3_R_minus_L_hz": [float(x) for x in pfl3_diff],
        "dna02_L_hz": [float(x) for x in dna_L_mean],
        "dna02_R_hz": [float(x) for x in dna_R_mean],
        "dna02_L_minus_R_hz": [float(x) for x in dna_diff],
        "dna02_L_min_hz": float(np.min(dna_L_mean)),
        "dna02_L_mean_hz": float(np.mean(dna_L_mean)),
        "dna02_L_max_hz": float(np.max(dna_L_mean)),
        "dna02_R_min_hz": float(np.min(dna_R_mean)),
        "dna02_R_mean_hz": float(np.mean(dna_R_mean)),
        "dna02_R_max_hz": float(np.max(dna_R_mean)),
        "pfl2_mean_hz_by_heading": [float(x) for x in pfl2_sum_by_h],
        "pfl2_peak_deg": pfl2_peak_deg,
        "pfl2_err_from_goal_plus_180_deg": pfl2_err_deg,
        "fit_pfl3_R_minus_L": fit_pfl3,
        "fit_dna02_L_minus_R": fit_dna,
        "per_seed_shuf": per_seed_shuf,
    }


def _fmt(tag: str, res: dict[str, Any]) -> str:
    fp = res["fit_pfl3_R_minus_L"]
    fd = res["fit_dna02_L_minus_R"]
    return (
        f"[{tag:20s}] PFL3 r2={fp['r2_free']:.3f} sinA={fp['sin_amp']:+5.1f} amp={fp['free_amp']:4.1f} p={fp['perm_p_free']:.3f} | "
        f"DNa02 r2={fd['r2_free']:.3f} sinA={fd['sin_amp']:+5.1f} amp={fd['free_amp']:4.1f} p={fd['perm_p_free']:.3f} "
        f"(L={res['dna02_L_min_hz']:.0f}..{res['dna02_L_max_hz']:.0f} R={res['dna02_R_min_hz']:.0f}..{res['dna02_R_max_hz']:.0f}) "
        f"| PFL2err={res['pfl2_err_from_goal_plus_180_deg']:.1f}deg"
    )


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6.5 Stage 2] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]

    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    fc2_raw = [r for r in v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["fc2_cells"] if r.get("theta_rad") is not None]
    fc2_recs = validate_cell_records(fc2_raw, id_to_idx, "FC2")
    pfl3_recs = validate_cell_records(v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["pfl3_cells"], id_to_idx, "PFL3")
    pfl2_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["cells"], id_to_idx, "PFL2")
    dna_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["dna02_cells"], id_to_idx, "DNa02")

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_theta = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    fc2_idx = np.array([r["idx"] for r in fc2_recs], dtype=np.int64)
    fc2_theta = np.array([float(r["theta_rad"]) for r in fc2_recs], dtype=np.float64)
    pfl3_idx = np.array([r["idx"] for r in pfl3_recs], dtype=np.int64)
    pfl3_L_pos = [i for i, r in enumerate(pfl3_recs) if r["side"] == "L"]
    pfl3_R_pos = [i for i, r in enumerate(pfl3_recs) if r["side"] == "R"]
    pfl2_idx = np.array([r["idx"] for r in pfl2_recs], dtype=np.int64)
    pfl2_theta = np.array([math.radians(float(r["theta_epg_deg"])) for r in pfl2_recs], dtype=np.float64)
    dna02_L_idx = int([r["idx"] for r in dna_recs if r["side"] == "L"][0])
    dna02_R_idx = int([r["idx"] for r in dna_recs if r["side"] == "R"][0])

    params = LIFParams()
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    fc2_peak_hz = 220.0
    epg_peak_hz = 120.0
    kappa = 3.0
    headings_deg = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

    # Primary whole-brain NT_HYGIENE (mute_fc2_5ht=False)
    W_main, _, meta_keep = build_nt_hygiene_v783(
        DATA_FLYWIRE, w_syn=params.w_syn, device=device, min_w=1, mute_fc2_5ht=False, split_d7_to_epg=False,
    )
    assert meta_keep["n_neurons"] == 138639

    # Part A: 4 goals (0 deg N=8; 90/180/270 N=4)
    part_a: dict[str, Any] = {}
    for gi, (gd, ns) in enumerate([(0.0, 8), (90.0, 4), (180.0, 4), (270.0, 4)]):
        t_c = time.perf_counter()
        res = _run_steering_cond(
            W_main, meta_keep["n_neurons"], epg_idx, epg_theta, fc2_idx, fc2_theta,
            pfl3_idx, pfl3_L_pos, pfl3_R_pos, pfl2_idx, pfl2_theta, dna02_L_idx, dna02_R_idx,
            headings_deg, ns, gd, "goal", fc2_peak_hz, epg_peak_hz, kappa, bio, params, device,
            seed=6520 + gi,
        )
        res["wall_sec"] = round(time.perf_counter() - t_c, 2)
        part_a[f"goal_{int(gd)}"] = res
        print(_fmt(f"A_goal_{int(gd)}_N{ns}", res) + f" ({res['wall_sec']}s)")

    # Part B: Controls (FC2_OFF, FC2_UNIFORM, FC2_SHUF)
    part_b: dict[str, Any] = {}
    for ci, (name, mode, ns) in enumerate([
        ("FC2_OFF", "off", 8),
        ("FC2_UNIFORM", "uniform", 8),
        ("FC2_SHUF", "shuf", 8),
    ]):
        t_c = time.perf_counter()
        res = _run_steering_cond(
            W_main, meta_keep["n_neurons"], epg_idx, epg_theta, fc2_idx, fc2_theta,
            pfl3_idx, pfl3_L_pos, pfl3_R_pos, pfl2_idx, pfl2_theta, dna02_L_idx, dna02_R_idx,
            headings_deg, ns, 0.0, mode, fc2_peak_hz, epg_peak_hz, kappa, bio, params, device,
            seed=6530 + ci,
        )
        res["wall_sec"] = round(time.perf_counter() - t_c, 2)
        part_b[name] = res
        print(_fmt(f"B_{name}", res) + f" ({res['wall_sec']}s)")
        if res["per_seed_shuf"]:
            ps = res["per_seed_shuf"]
            print(f"    SHUF per-seed negative sinA: PFL3={ps['n_pfl3_neg_sinA']}/{ps['n_seeds']} | DNa02={ps['n_dna02_neg_sinA']}/{ps['n_seeds']}")

    # Free W_main before loading mute_fc2_5ht=True sensitivity copy
    del W_main
    torch.cuda.empty_cache()

    W_mute5ht, _, meta_mute = build_nt_hygiene_v783(
        DATA_FLYWIRE, w_syn=params.w_syn, device=device, min_w=1, mute_fc2_5ht=True, split_d7_to_epg=False,
    )
    t_c = time.perf_counter()
    res_m5 = _run_steering_cond(
        W_mute5ht, meta_mute["n_neurons"], epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_idx, pfl3_L_pos, pfl3_R_pos, pfl2_idx, pfl2_theta, dna02_L_idx, dna02_R_idx,
        headings_deg, 4, 0.0, "goal", fc2_peak_hz, epg_peak_hz, kappa, bio, params, device,
        seed=6540,
    )
    res_m5["wall_sec"] = round(time.perf_counter() - t_c, 2)
    part_b["mute_fc2_5ht_goal_0"] = res_m5
    print(_fmt("B_mute5HT_g0_N4", res_m5) + f" ({res_m5['wall_sec']}s)")

    del W_mute5ht
    torch.cuda.empty_cache()

    # Part C: Matched apples-to-apples min_w=5 vs min_w=1 (same NoClamp NT_HYGIENE + SFA, goal=0, N=8)
    W_mw5, _, meta_mw5 = build_nt_hygiene_v783(
        DATA_FLYWIRE, w_syn=params.w_syn, device=device, min_w=5, mute_fc2_5ht=False, split_d7_to_epg=False,
    )
    t_c = time.perf_counter()
    res_mw5 = _run_steering_cond(
        W_mw5, meta_mw5["n_neurons"], epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_idx, pfl3_L_pos, pfl3_R_pos, pfl2_idx, pfl2_theta, dna02_L_idx, dna02_R_idx,
        headings_deg, 8, 0.0, "goal", fc2_peak_hz, epg_peak_hz, kappa, bio, params, device,
        seed=6550,
    )
    res_mw5["wall_sec"] = round(time.perf_counter() - t_c, 2)
    print(_fmt("C_min_w5_g0_N8", res_mw5) + f" ({res_mw5['wall_sec']}s)")

    g0 = part_a["goal_0"]
    ratio_pfl3_free = g0["fit_pfl3_R_minus_L"]["free_amp"] / max(1e-6, res_mw5["fit_pfl3_R_minus_L"]["free_amp"])
    ratio_pfl3_sin = g0["fit_pfl3_R_minus_L"]["sin_amp"] / res_mw5["fit_pfl3_R_minus_L"]["sin_amp"] if abs(res_mw5["fit_pfl3_R_minus_L"]["sin_amp"]) > 1e-6 else None
    ratio_dna_free = g0["fit_dna02_L_minus_R"]["free_amp"] / max(1e-6, res_mw5["fit_dna02_L_minus_R"]["free_amp"])
    ratio_dna_sin = g0["fit_dna02_L_minus_R"]["sin_amp"] / res_mw5["fit_dna02_L_minus_R"]["sin_amp"] if abs(res_mw5["fit_dna02_L_minus_R"]["sin_amp"]) > 1e-6 else None

    part_c = {
        "nt_hygiene_mw5_meta": meta_mw5,
        "min_w1_ref_goal_0": g0,
        "min_w5_goal_0": res_mw5,
        "ratios_mw1_over_mw5": {
            "pfl3_free_amp_ratio": ratio_pfl3_free,
            "pfl3_sin_amp_ratio": ratio_pfl3_sin,
            "dna02_free_amp_ratio": ratio_dna_free,
            "dna02_sin_amp_ratio": ratio_dna_sin,
            "edges_kept_fraction": meta_mw5["n_edges_kept"] / meta_keep["n_edges_total"],
        },
    }

    # Gate checks (revised post-G_6_5_0 antiphase law)
    all4_dna_ok = all(
        (r["fit_dna02_L_minus_R"]["r2_free"] >= 0.65)
        and (r["fit_dna02_L_minus_R"]["sin_amp"] > 0.0)
        and (r["fit_dna02_L_minus_R"]["perm_p_free"] < 0.05)
        for r in part_a.values()
    )
    all4_pfl3_ok = all(
        (r["fit_pfl3_R_minus_L"]["r2_free"] >= 0.65)
        and (r["fit_pfl3_R_minus_L"]["sin_amp"] > 0.0)
        and (r["fit_pfl3_R_minus_L"]["perm_p_free"] < 0.05)
        for r in part_a.values()
    )
    both_dna_awake = all(
        (r["dna02_L_mean_hz"] > 5.0) and (r["dna02_R_mean_hz"] > 5.0)
        for r in part_a.values()
    )
    unif_neg = (part_b["FC2_UNIFORM"]["fit_dna02_L_minus_R"]["sin_amp"] < 0.0)
    shuf_neg = (part_b["FC2_SHUF"]["fit_dna02_L_minus_R"]["sin_amp"] < 0.0)
    off_amp_ratio = part_b["FC2_OFF"]["fit_dna02_L_minus_R"]["free_amp"] / max(1e-6, g0["fit_dna02_L_minus_R"]["free_amp"])
    off_collapsed = (off_amp_ratio < 0.35) or (part_b["FC2_OFF"]["fit_dna02_L_minus_R"]["sin_amp"] < 0.0)

    if all4_dna_ok and all4_pfl3_ok and both_dna_awake and unif_neg and shuf_neg and off_collapsed:
        verdict = "PASS"
    elif all4_dna_ok and both_dna_awake and (unif_neg or shuf_neg or off_collapsed):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    wall_total = round(time.perf_counter() - t0, 2)
    out = {
        "schema_version": "arc6_5_stage2_v1",
        "gate": "G_6_5_2",
        "verdict": verdict,
        "gate_checks": {
            "all4_dna02_r2_ge_0_65_pos_sin_p_lt_0_05": bool(all4_dna_ok),
            "all4_pfl3_r2_ge_0_65_pos_sin_p_lt_0_05": bool(all4_pfl3_ok),
            "both_dna02_L_R_mean_gt_5hz": bool(both_dna_awake),
            "fc2_uniform_negative_sinA": bool(unif_neg),
            "fc2_shuf_negative_sinA": bool(shuf_neg),
            "fc2_off_collapsed_or_negative_sinA": bool(off_collapsed),
            "fc2_off_dna02_amp_ratio": float(off_amp_ratio),
        },
        "total_wall_sec": wall_total,
        "nt_hygiene_meta_keep_fc2_5ht": meta_keep,
        "nt_hygiene_meta_mute_fc2_5ht": meta_mute,
        "biophysics": {
            "clamp_exr6_5": False,
            "v_rest_mV": params.v_rest,
            "v_rest_pfl3_mV": bio.v_rest_pfl3_mv,
            "tau_sfa_ms": bio.tau_sfa_ms,
            "delta_sfa_mv": bio.delta_sfa_mv,
            "tau_glucl_ms": bio.tau_glucl_ms,
            "fc2_peak_hz": fc2_peak_hz,
            "epg_peak_hz": epg_peak_hz,
            "kappa": kappa,
        },
        "part_a_4goals_noclamp": part_a,
        "part_b_controls_and_5ht": part_b,
        "part_c_matched_min_w5": part_c,
    }
    out_path = RESULTS_ARC6_5 / "exp_a6_5_02_bilateral_goal_steering.json"
    save_json_finite(out, out_path)
    print(f"[Arc 6.5 Stage 2] Saved {out_path} | verdict={verdict} | total_wall={wall_total:.2f}s")


if __name__ == "__main__":
    main()
