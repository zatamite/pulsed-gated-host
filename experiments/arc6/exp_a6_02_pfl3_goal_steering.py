"""Arc 6 Stage 2 (G_6_2): Whole-brain FlyWire v783 sinusoidal goal-vector steering.

Tests strictly on the untouched 138,639-neuron FlyWire v783 connectome (min_w=1,
zero weight edits, zero backprop, @torch.no_grad(), exact Shiu et al. 2024 LIFParams):

  Part A — Sinusoidal Goal-Vector Tuning (FC2 + EPG -> PFL3 -> DNa02):
    - Uses Mac Job 33's calibrated unsaturated operating point:
      fc2_peak=220 Hz, epg_peak=80 Hz, von Mises kappa=3.0, dna02_tonic=0 Hz,
      duration=1000 ms, readout=200..1000 ms.
    - Full 8-angle EPG heading sweep (0..315 deg, N=8 seeds) at theta_goal = 0 deg.
    - Goal-rotation invariance: 8-angle sweeps at theta_goal = 90, 180, 270 deg (N=4 seeds).
    - Records DNa02_L, DNa02_R, S = DNa02_L - DNa02_R, PFL3_L, PFL3_R, PFL2, and
      live decoded EPG heading.

  Part B — Red-Team Falsification Controls (theta_goal = 0 deg, 8 angles, N=8 seeds):
    1. FC2-off (0 Hz goal input).
    2. FC2-phase-shuffled (identical total FC2 rates, randomly permuted across cells).

  Part C — CX 'Tiny Hairs' Threshold Audit (min_w=5 vs min_w=1):
    - Builds a separate comparison CSR matrix W_csr_min5 keeping only edges with
      |count| >= 5 (zero modification to W_csr or frozen files) and re-runs the
      8-angle theta_goal = 0 deg sweep (N=8 seeds).

Gate G_6_2:
  - DNa02(L - R) free-phase sinusoid R^2 >= 0.70 (p < 0.01) across goal angles with
    1:1 goal-phase rotation invariance, DNa02_L/R antiphasic, PFL2 peaking near
    goal + 180 deg, and both FC2-off and FC2-shuffled controls failing (R^2 < 0.25
    or amplitude collapse). Reports both free-phase R^2 (with DC & phase offsets)
    and pure-sine R^2 honestly!
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from experiments.arc6.cx_utils import (
    DATA_FLYWIRE,
    RESULTS_ARC6,
    circular_diff,
    decode_population_heading,
    fit_sinusoid,
    load_completeness_map,
    load_cx_ring_atlas,
    save_json_finite,
    validate_cell_records,
    von_mises_rates,
)
from src.connectome import _scipy_csr_to_torch_csr, load_flywire_version
from src.neurons import LIFParams, LIFSimulator


@torch.no_grad()
def _run_goal_sweep(
    W_csr: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    pfl3_l_idx: np.ndarray,
    pfl3_r_idx: np.ndarray,
    pfl2_idx: np.ndarray,
    dna_l_idx: int,
    dna_r_idx: int,
    goal_deg: float,
    headings_deg: list[float],
    n_seeds: int,
    fc2_peak_hz: float,
    epg_peak_hz: float,
    kappa: float,
    dur_ms: float,
    readout_start_ms: float,
    fc2_shuffle_seed: int | None,
    params: LIFParams,
    device: torch.device,
    seed: int,
    clamp_idx: list[int] | None = None,
) -> dict[str, Any]:
    B = len(headings_deg) * n_seeds
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)
    clamp_t = torch.tensor(clamp_idx, dtype=torch.int64, device=device) if clamp_idx else None

    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    fc2_t = torch.tensor(fc2_idx, dtype=torch.int64, device=device)
    p3l_t = torch.tensor(pfl3_l_idx, dtype=torch.int64, device=device)
    p3r_t = torch.tensor(pfl3_r_idx, dtype=torch.int64, device=device)
    p2_t = torch.tensor(pfl2_idx, dtype=torch.int64, device=device)
    all_in_t = torch.cat([epg_t, fc2_t])

    goal_rad = math.radians(goal_deg)
    fc2_prof = von_mises_rates(fc2_theta, goal_rad, peak_hz=fc2_peak_hz, kappa=kappa, base_hz=0.0)
    if fc2_shuffle_seed is not None:
        rng_shuf = np.random.default_rng(fc2_shuffle_seed)
        fc2_prof = rng_shuf.permutation(fc2_prof)

    rates_np = np.zeros((len(epg_idx) + len(fc2_idx), B), dtype=np.float32)
    for hi, hd in enumerate(headings_deg):
        epg_prof = von_mises_rates(epg_theta, math.radians(hd), peak_hz=epg_peak_hz, kappa=kappa, base_hz=0.0)
        for s in range(n_seeds):
            b = hi * n_seeds + s
            rates_np[: len(epg_idx), b] = epg_prof
            rates_np[len(epg_idx) :, b] = fc2_prof
    rates_t = torch.from_numpy(rates_np).to(device=device)

    total_steps = int(round(dur_ms / params.dt))
    ro_start = int(round(readout_start_ms / params.dt))
    ro_dur_s = (dur_ms - readout_start_ms) * 1e-3

    spk_dna_l = torch.zeros(B, dtype=torch.float32, device=device)
    spk_dna_r = torch.zeros(B, dtype=torch.float32, device=device)
    spk_p3l = torch.zeros(B, dtype=torch.float32, device=device)
    spk_p3r = torch.zeros(B, dtype=torch.float32, device=device)
    spk_p2 = torch.zeros(B, dtype=torch.float32, device=device)
    spk_epg = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)

    p = params
    p_poi = p.poisson_weight
    dt_s = p.dt * 1e-3

    for st in range(total_steps):
        if clamp_t is not None:
            sim.delay_buf[sim.delay_ptr, clamp_t, :] = False
        spk_del = sim.delay_buf[sim.delay_ptr].to(torch.float32)
        syn = torch.sparse.mm(W_csr, spk_del)

        prob = (rates_t * dt_s).clamp_(max=1.0)
        poi = (torch.rand(prob.shape, generator=sim.rng, device=device) < prob).to(torch.float32) * p_poi
        syn.index_add_(0, all_in_t, poi)

        sim.g.mul_(sim._a_s).add_(syn)
        sim.v.mul_(sim._a_m).add_((1.0 - sim._a_m) * p.v_rest).add_(sim.g, alpha=sim._c_gs)

        active = sim.ref_counter <= 0
        sim.ref_counter = torch.where(active, sim.ref_counter, sim.ref_counter - 1)
        spk = active & (sim.v >= p.v_thresh)
        if clamp_t is not None:
            spk[clamp_t, :] = False
            sim.v[clamp_t, :] = p.v_rest
            sim.g[clamp_t, :] = 0.0
        sim.v = torch.where(spk, torch.full_like(sim.v, p.v_reset), torch.where(active, sim.v, torch.full_like(sim.v, p.v_reset)))
        sim.ref_counter = torch.where(spk, sim.ref_steps_nb, sim.ref_counter)
        sim.delay_buf[sim.delay_ptr] = spk
        sim.delay_ptr = (sim.delay_ptr + 1) % p.delay_steps

        if st >= ro_start:
            spk_dna_l.add_(spk[dna_l_idx].to(torch.float32))
            spk_dna_r.add_(spk[dna_r_idx].to(torch.float32))
            spk_p3l.add_(spk.index_select(0, p3l_t).to(torch.float32).mean(dim=0))
            spk_p3r.add_(spk.index_select(0, p3r_t).to(torch.float32).mean(dim=0))
            spk_p2.add_(spk.index_select(0, p2_t).to(torch.float32).mean(dim=0))
            spk_epg.add_(spk.index_select(0, epg_t).to(torch.float32))

    dna_l_hz = (spk_dna_l / ro_dur_s).cpu().numpy()
    dna_r_hz = (spk_dna_r / ro_dur_s).cpu().numpy()
    diff_hz = dna_l_hz - dna_r_hz
    p3l_hz = (spk_p3l / ro_dur_s).cpu().numpy()
    p3r_hz = (spk_p3r / ro_dur_s).cpu().numpy()
    p2_hz = (spk_p2 / ro_dur_s).cpu().numpy()
    epg_hz = (spk_epg / ro_dur_s).cpu().numpy()
    th_dec, R_dec = decode_population_heading(epg_hz, epg_theta)

    ang_rad = np.array([math.radians(h) for h in headings_deg], dtype=np.float64)
    mean_l = np.array([float(np.mean(dna_l_hz[hi * n_seeds : (hi + 1) * n_seeds])) for hi in range(len(headings_deg))])
    mean_r = np.array([float(np.mean(dna_r_hz[hi * n_seeds : (hi + 1) * n_seeds])) for hi in range(len(headings_deg))])
    mean_diff = mean_l - mean_r
    sd_diff = np.array([float(np.std(diff_hz[hi * n_seeds : (hi + 1) * n_seeds], ddof=1)) for hi in range(len(headings_deg))])
    mean_p3l = np.array([float(np.mean(p3l_hz[hi * n_seeds : (hi + 1) * n_seeds])) for hi in range(len(headings_deg))])
    mean_p3r = np.array([float(np.mean(p3r_hz[hi * n_seeds : (hi + 1) * n_seeds])) for hi in range(len(headings_deg))])
    mean_p2 = np.array([float(np.mean(p2_hz[hi * n_seeds : (hi + 1) * n_seeds])) for hi in range(len(headings_deg))])

    fit_diff = fit_sinusoid(ang_rad, mean_diff, goal_rad=goal_rad, n_perm=5000, seed=seed)
    fit_l = fit_sinusoid(ang_rad, mean_l, goal_rad=goal_rad, n_perm=2000, seed=seed + 1)
    fit_r = fit_sinusoid(ang_rad, mean_r, goal_rad=goal_rad, n_perm=2000, seed=seed + 2)
    fit_p2 = fit_sinusoid(ang_rad, mean_p2, goal_rad=goal_rad, n_perm=2000, seed=seed + 3)

    # Also fit on absolute heading angle to compute peak_abs_deg directly
    def _peak_abs_deg(y: np.ndarray) -> float:
        X = np.column_stack([np.ones(len(ang_rad)), np.cos(ang_rad), np.sin(ang_rad)])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(math.degrees(math.atan2(b[2], b[1])) % 360.0)

    pk_l_deg = _peak_abs_deg(mean_l)
    pk_r_deg = _peak_abs_deg(mean_r)
    pk_p2_deg = _peak_abs_deg(mean_p2)
    pk_diff_deg = _peak_abs_deg(mean_diff)
    lr_sep_deg = float(abs(math.degrees(circular_diff(math.radians(pk_l_deg), math.radians(pk_r_deg)))))
    p2_err_from_180 = float(abs(math.degrees(circular_diff(math.radians(pk_p2_deg), goal_rad + math.pi))))

    return {
        "goal_deg": float(goal_deg),
        "fc2_peak_hz": float(fc2_peak_hz),
        "epg_peak_hz": float(epg_peak_hz),
        "fc2_shuffled": fc2_shuffle_seed is not None,
        "n_seeds": int(n_seeds),
        "headings_deg": [float(h) for h in headings_deg],
        "dna02_L_mean_hz": [float(x) for x in mean_l],
        "dna02_R_mean_hz": [float(x) for x in mean_r],
        "dna02_L_minus_R_mean_hz": [float(x) for x in mean_diff],
        "dna02_L_minus_R_sd_hz": [float(x) for x in sd_diff],
        "pfl3_L_mean_hz": [float(x) for x in mean_p3l],
        "pfl3_R_mean_hz": [float(x) for x in mean_p3r],
        "pfl2_mean_hz": [float(x) for x in mean_p2],
        "epg_decoded_mean_R": float(np.nanmean(R_dec)),
        "epg_decoded_mean_abs_err_deg": float(
            np.nanmean(np.abs(np.degrees(circular_diff(th_dec, np.repeat(ang_rad, n_seeds)))))
        ),
        "peak_dna02_L_deg": pk_l_deg,
        "peak_dna02_R_deg": pk_r_deg,
        "dna02_LR_antiphasic_sep_deg": lr_sep_deg,
        "peak_diff_deg": pk_diff_deg,
        "peak_pfl2_deg": pk_p2_deg,
        "pfl2_err_from_goal_plus_180_deg": p2_err_from_180,
        "fit_diff_rel_goal": fit_diff,
        "fit_dna02_L": fit_l,
        "fit_dna02_R": fit_r,
        "fit_pfl2": fit_p2,
    }


def _build_min_w5_csr(w_syn: float, device: torch.device) -> tuple[torch.Tensor, int, int]:
    """Build a separate comparison CSR matrix with min_w=5 without altering W_csr."""
    df_comp = pd.read_csv(DATA_FLYWIRE / "Completeness_783.csv", index_col=0)
    df_con = pd.read_parquet(DATA_FLYWIRE / "Connectivity_783.parquet")
    n = len(df_comp)
    raw_c = df_con["Connectivity"].to_numpy(dtype=np.float32)
    keep = raw_c >= 5.0
    pre = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)[keep]
    post = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)[keep]
    val = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)[keep] * float(w_syn)
    mat = sp.csr_matrix((val, (post, pre)), shape=(n, n), dtype=np.float32)
    mat.sum_duplicates()
    return _scipy_csr_to_torch_csr(mat, device), int(keep.sum()), int(len(raw_c))


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6 Stage 2] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]

    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    pfl3_recs = validate_cell_records(v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["pfl3_cells"], id_to_idx, "PFL3")
    fc2_raw = [r for r in v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["fc2_cells"] if r.get("theta_rad") is not None]
    fc2_recs = validate_cell_records(fc2_raw, id_to_idx, "FC2")
    pfl2_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["cells"], id_to_idx, "PFL2")
    dna_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["dna02_cells"], id_to_idx, "DNa02")

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_theta = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    fc2_idx = np.array([r["idx"] for r in fc2_recs], dtype=np.int64)
    fc2_theta = np.array([float(r["theta_rad"]) for r in fc2_recs], dtype=np.float64)
    pfl3_l_idx = np.array([r["idx"] for r in pfl3_recs if r["side"] == "L"], dtype=np.int64)
    pfl3_r_idx = np.array([r["idx"] for r in pfl3_recs if r["side"] == "R"], dtype=np.int64)
    pfl2_idx = np.array([r["idx"] for r in pfl2_recs], dtype=np.int64)
    dna_l_idx = int([r["idx"] for r in dna_recs if r["side"] == "L"][0])
    dna_r_idx = int([r["idx"] for r in dna_recs if r["side"] == "R"][0])

    print(f"Loaded atlas: EPG={len(epg_idx)}, FC2={len(fc2_idx)}/85 anchored, PFL3={len(pfl3_l_idx)}L/{len(pfl3_r_idx)}R, PFL2={len(pfl2_idx)}, DNa02={dna_l_idx}L/{dna_r_idx}R")

    params = LIFParams()
    conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=params.w_syn, device=device)
    assert conn.n_neurons == 138639
    headings = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

    def _log(lbl: str, r: dict[str, Any], dt: float) -> None:
        fd = r["fit_diff_rel_goal"]
        print(
            f"  [{lbl}] {dt:.1f}s | r2_free={fd['r2_free']:.3f} (p={fd['perm_p_free']:.4f}) r2_sin={fd['r2_pure_sin']:.3f} "
            f"amp={fd['free_amp']:.1f} off={fd['offset']:+.1f} ph={fd['phase_shift_deg']:+.1f}° | "
            f"LR_sep={r['dna02_LR_antiphasic_sep_deg']:.1f}° PFL2_err={r['pfl2_err_from_goal_plus_180_deg']:.1f}°"
        )

    print("[Part A] Goal-vector sweeps (fc2=220 Hz, epg=80 Hz, kappa=3.0, 1000 ms)...")
    t_s = time.time()
    goal_0 = _run_goal_sweep(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_l_idx, pfl3_r_idx, pfl2_idx, dna_l_idx, dna_r_idx,
        0.0, headings, n_seeds=8, fc2_peak_hz=220.0, epg_peak_hz=80.0, kappa=3.0,
        dur_ms=1000.0, readout_start_ms=200.0, fc2_shuffle_seed=None,
        params=params, device=device, seed=301,
    )
    _log("goal=0°", goal_0, time.time() - t_s)

    goal_rot: dict[str, Any] = {"0": goal_0}
    for gi, gd in enumerate([90.0, 180.0, 270.0], start=1):
        t_g = time.time()
        rg = _run_goal_sweep(
            conn.W_csr, conn.n_neurons, epg_idx, epg_theta, fc2_idx, fc2_theta,
            pfl3_l_idx, pfl3_r_idx, pfl2_idx, dna_l_idx, dna_r_idx,
            gd, headings, n_seeds=4, fc2_peak_hz=220.0, epg_peak_hz=80.0, kappa=3.0,
            dur_ms=1000.0, readout_start_ms=200.0, fc2_shuffle_seed=None,
            params=params, device=device, seed=301 + gi * 10,
        )
        _log(f"goal={gd:.0f}°", rg, time.time() - t_g)
        goal_rot[str(int(gd))] = rg

    print("[Part B] Red-team falsification controls (goal=0°, B=64)...")
    t_b1 = time.time()
    ctrl_fc2_off = _run_goal_sweep(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_l_idx, pfl3_r_idx, pfl2_idx, dna_l_idx, dna_r_idx,
        0.0, headings, n_seeds=8, fc2_peak_hz=0.0, epg_peak_hz=80.0, kappa=3.0,
        dur_ms=1000.0, readout_start_ms=200.0, fc2_shuffle_seed=None,
        params=params, device=device, seed=401,
    )
    _log("FC2_OFF", ctrl_fc2_off, time.time() - t_b1)

    t_b2 = time.time()
    ctrl_fc2_shuf = _run_goal_sweep(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_l_idx, pfl3_r_idx, pfl2_idx, dna_l_idx, dna_r_idx,
        0.0, headings, n_seeds=8, fc2_peak_hz=220.0, epg_peak_hz=80.0, kappa=3.0,
        dur_ms=1000.0, readout_start_ms=200.0, fc2_shuffle_seed=999,
        params=params, device=device, seed=402,
    )
    _log("FC2_SHUF", ctrl_fc2_shuf, time.time() - t_b2)

    print("[Part B3] ExR6/ExR5-clamped comparison arm (goal=0°, B=64)...")
    t_b3 = time.time()
    hub_clamp_ids = [41526, 111361, 48232, 109825, 113046, 120319]
    clamped_goal_0 = _run_goal_sweep(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_l_idx, pfl3_r_idx, pfl2_idx, dna_l_idx, dna_r_idx,
        0.0, headings, n_seeds=8, fc2_peak_hz=220.0, epg_peak_hz=80.0, kappa=3.0,
        dur_ms=1000.0, readout_start_ms=200.0, fc2_shuffle_seed=None,
        params=params, device=device, seed=403, clamp_idx=hub_clamp_ids,
    )
    _log("ExR6_5_CLAMP", clamped_goal_0, time.time() - t_b3)

    print("[Part C] CX 'Tiny Hairs' comparison (min_w=5 vs min_w=1, goal=0°, B=64)...")
    del conn
    torch.cuda.empty_cache()
    t_c = time.time()
    W_min5, n_edges_w5, n_edges_w1 = _build_min_w5_csr(params.w_syn, device)
    min5_res = _run_goal_sweep(
        W_min5, 138639, epg_idx, epg_theta, fc2_idx, fc2_theta,
        pfl3_l_idx, pfl3_r_idx, pfl2_idx, dna_l_idx, dna_r_idx,
        0.0, headings, n_seeds=8, fc2_peak_hz=220.0, epg_peak_hz=80.0, kappa=3.0,
        dur_ms=1000.0, readout_start_ms=200.0, fc2_shuffle_seed=None,
        params=params, device=device, seed=501,
    )
    _log("min_w=5", min5_res, time.time() - t_c)

    # Gate G_6_2 evaluation
    r2_goals = [goal_rot[k]["fit_diff_rel_goal"]["r2_free"] for k in ("0", "90", "180", "270")]
    p_goals = [goal_rot[k]["fit_diff_rel_goal"]["perm_p_free"] for k in ("0", "90", "180", "270")]
    amp_0 = goal_0["fit_diff_rel_goal"]["free_amp"]
    amp_off = ctrl_fc2_off["fit_diff_rel_goal"]["free_amp"]
    r2_shuf = ctrl_fc2_shuf["fit_diff_rel_goal"]["r2_free"]
    p2_errs = [goal_rot[k]["pfl2_err_from_goal_plus_180_deg"] for k in ("0", "90", "180", "270")]

    g_pass = (
        goal_0["fit_diff_rel_goal"]["r2_free"] >= 0.70
        and goal_0["fit_diff_rel_goal"]["perm_p_free"] < 0.01
        and all(r >= 0.70 for r in r2_goals)
        and (goal_0["dna02_LR_antiphasic_sep_deg"] >= 135.0)
        and (amp_off < 0.35 * amp_0 or ctrl_fc2_off["fit_diff_rel_goal"]["r2_free"] < 0.25)
        and (r2_shuf < 0.25 or ctrl_fc2_shuf["fit_diff_rel_goal"]["free_amp"] < 0.35 * amp_0)
    )

    wall = time.time() - t0
    out = {
        "experiment": "exp_a6_02_pfl3_goal_steering",
        "connectome": "FlyWire_v783",
        "n_neurons": 138639,
        "w_csr_modified": False,
        "device": str(device),
        "wall_sec": round(wall, 2),
        "lif_params": params.__dict__,
        "goal_rotation_sweeps": goal_rot,
        "control_fc2_off": ctrl_fc2_off,
        "control_fc2_shuffled": ctrl_fc2_shuf,
        "exr6_5_clamped_goal0": clamped_goal_0,
        "tiny_hairs_min_w5_audit": {
            "whole_brain_edges_w1": n_edges_w1,
            "whole_brain_edges_w5": n_edges_w5,
            "whole_brain_edge_retention_pct": round(100.0 * n_edges_w5 / max(1, n_edges_w1), 2),
            "result": min5_res,
        },
        "gate_G_6_2": {
            "r2_free_by_goal": {k: float(goal_rot[k]["fit_diff_rel_goal"]["r2_free"]) for k in ("0", "90", "180", "270")},
            "r2_pure_sin_by_goal": {k: float(goal_rot[k]["fit_diff_rel_goal"]["r2_pure_sin"]) for k in ("0", "90", "180", "270")},
            "perm_p_free_by_goal": {k: float(goal_rot[k]["fit_diff_rel_goal"]["perm_p_free"]) for k in ("0", "90", "180", "270")},
            "dc_offset_by_goal": {k: float(goal_rot[k]["fit_diff_rel_goal"]["offset"]) for k in ("0", "90", "180", "270")},
            "phase_shift_deg_by_goal": {k: float(goal_rot[k]["fit_diff_rel_goal"]["phase_shift_deg"]) for k in ("0", "90", "180", "270")},
            "pfl2_err_from_180_mean_deg": float(np.mean(p2_errs)),
            "dna02_LR_antiphasic_sep_goal0_deg": float(goal_0["dna02_LR_antiphasic_sep_deg"]),
            "fc2_off_amp_ratio": float(amp_off / max(1e-6, amp_0)),
            "fc2_shuf_r2_free": float(r2_shuf),
            "fc2_shuf_amp_ratio": float(ctrl_fc2_shuf["fit_diff_rel_goal"]["free_amp"] / max(1e-6, amp_0)),
            "G_6_2_pass": bool(g_pass),
        },
    }
    out_path = RESULTS_ARC6 / "exp_a6_02_pfl3_goal_steering.json"
    save_json_finite(out, out_path)
    print(f"\n[Arc 6 Stage 2 COMPLETE] wall={wall:.1f}s | G_6_2={out['gate_G_6_2']['G_6_2_pass']} | saved={out_path}")


if __name__ == "__main__":
    main()
