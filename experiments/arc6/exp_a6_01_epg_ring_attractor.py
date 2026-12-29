"""Arc 6 Stage 1 (G_6_1): Whole-brain FlyWire v783 EPG ring attractor & PEN_a rotation.

Tests strictly on the untouched 138,639-neuron FlyWire v783 connectome (min_w=1,
zero weight edits, zero backprop, @torch.no_grad(), exact Shiu et al. 2024 LIFParams):

  Part A — Darkness Heading-Bump Persistence (Intact vs Causal Delta7-Ablated):
    - 8 cue headings (0, 45, ..., 315 deg) x 8 seeds (B=64 batched on RTX 5070 Ti).
    - 200 ms localized EPG cue (250 Hz von Mises, kappa=3.0) -> 1,000 ms total darkness.
    - Primary condition: epg_tonic = 0.0 Hz (zero external tonic drive during darkness!).
    - Secondary check: epg_tonic = 10.0 Hz across 4 cardinal headings (0, 90, 180, 270 deg).
    - Causal Delta7 ablation: clamps the 42 Delta7 cells silent in-loop (zero W_csr edits!).

  Part B — PEN_a(PEN1) CW/CCW Angular-Velocity Rotation & GLNO Check:
    - Seed bump at theta = 0 deg (200 ms) -> 100 ms dark hold -> 800 ms drive to:
      PEN_a_CW (10 L cells, 120 Hz), PEN_a_CCW (10 R cells, 120 Hz), Control (0 Hz),
      GLNO_L (150 Hz), GLNO_R (150 Hz) (8 seeds each, B=40).
    - Tracks decoded heading in 50 ms bins to compute unwrapped angular displacement (deg)
      and angular velocity (deg/s) without 180-deg wrap aliasing.

Gate G_6_1:
  - Final-500 ms (700..1200 ms) mean Rayleigh R >= 0.40 & circular abs error < 30 deg
    across all 8 headings (p < 0.01 vs Delta7-ablated control).
  - PEN_a CW vs CCW rotate the bump in opposite angular directions
    (|d_theta_CW - d_theta_CCW| >= 45 deg, opposite signs, p < 0.01).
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
    RESULTS_ARC6,
    circular_diff,
    decode_population_heading,
    load_completeness_map,
    load_cx_ring_atlas,
    save_json_finite,
    validate_cell_records,
    von_mises_rates,
    welch_or_exact,
)
from src.connectome import load_flywire_version
from src.neurons import LIFParams, LIFSimulator


@torch.no_grad()
def _run_persistence_batch(
    W_csr: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    d7_idx: np.ndarray,
    peg_idx: np.ndarray,
    pena_idx: np.ndarray,
    headings_deg: list[float],
    n_seeds: int,
    tonic_hz: float,
    ablate_d7: bool,
    cue_peak_hz: float,
    cue_kappa: float,
    cue_ms: float,
    dark_ms: float,
    params: LIFParams,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    B = len(headings_deg) * n_seeds
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)

    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=device)
    peg_t = torch.tensor(peg_idx, dtype=torch.int64, device=device)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=device)

    cue_rates = np.zeros((len(epg_idx), B), dtype=np.float32)
    target_rad = np.zeros(B, dtype=np.float64)
    lane_heading = np.zeros(B, dtype=np.float64)
    for hi, hd in enumerate(headings_deg):
        hr = math.radians(hd)
        prof = von_mises_rates(epg_theta, hr, peak_hz=cue_peak_hz, kappa=cue_kappa, base_hz=tonic_hz)
        for s in range(n_seeds):
            b = hi * n_seeds + s
            cue_rates[:, b] = prof
            target_rad[b] = hr
            lane_heading[b] = hd

    cue_t = torch.from_numpy(cue_rates).to(device=device)
    dark_t = torch.full((len(epg_idx), B), float(tonic_hz), dtype=torch.float32, device=device)

    cue_steps = int(round(cue_ms / params.dt))
    dark_steps = int(round(dark_ms / params.dt))
    total_steps = cue_steps + dark_steps
    late_start = cue_steps + int(round((dark_ms - 500.0) / params.dt))
    bin_steps = int(round(100.0 / params.dt))
    n_bins = total_steps // bin_steps

    spk_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    spk_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    spk_d7_late = torch.zeros((len(d7_idx), B), dtype=torch.float32, device=device)
    spk_peg_late = torch.zeros((len(peg_idx), B), dtype=torch.float32, device=device)
    spk_pena_late = torch.zeros((len(pena_idx), B), dtype=torch.float32, device=device)
    spk_bin = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    bin_R: list[float] = []
    bin_err: list[float] = []

    p = params
    p_poi = p.poisson_weight
    dt_s = p.dt * 1e-3

    for st in range(total_steps):
        if ablate_d7:
            sim.delay_buf[sim.delay_ptr, d7_t, :] = False

        rates = cue_t if st < cue_steps else dark_t
        prob = (rates * dt_s).clamp_(max=1.0)
        poi = (torch.rand(prob.shape, generator=sim.rng, device=device) < prob).to(torch.float32) * p_poi

        spk_del = sim.delay_buf[sim.delay_ptr].to(torch.float32)
        syn = torch.sparse.mm(W_csr, spk_del)
        syn.index_add_(0, epg_t, poi)

        sim.g.mul_(sim._a_s).add_(syn)
        sim.v.mul_(sim._a_m).add_((1.0 - sim._a_m) * p.v_rest).add_(sim.g, alpha=sim._c_gs)

        active = sim.ref_counter <= 0
        sim.ref_counter = torch.where(active, sim.ref_counter, sim.ref_counter - 1)
        spk = active & (sim.v >= p.v_thresh)
        if ablate_d7:
            spk[d7_t, :] = False
            sim.v[d7_t, :] = p.v_rest
            sim.g[d7_t, :] = 0.0

        sim.v = torch.where(spk, torch.full_like(sim.v, p.v_reset), torch.where(active, sim.v, torch.full_like(sim.v, p.v_reset)))
        sim.ref_counter = torch.where(spk, sim.ref_steps_nb, sim.ref_counter)
        sim.delay_buf[sim.delay_ptr] = spk
        sim.delay_ptr = (sim.delay_ptr + 1) % p.delay_steps

        epg_s = spk.index_select(0, epg_t).to(torch.float32)
        spk_bin.add_(epg_s)
        if st < cue_steps:
            spk_cue.add_(epg_s)
        elif st >= late_start:
            spk_late.add_(epg_s)
            spk_d7_late.add_(spk.index_select(0, d7_t).to(torch.float32))
            spk_peg_late.add_(spk.index_select(0, peg_t).to(torch.float32))
            spk_pena_late.add_(spk.index_select(0, pena_t).to(torch.float32))

        if (st + 1) % bin_steps == 0:
            r_bin = (spk_bin / 0.1).cpu().numpy()
            th_b, r_b = decode_population_heading(r_bin, epg_theta)
            err_b = np.abs(np.degrees(circular_diff(th_b, target_rad)))
            bin_R.append(float(np.nanmean(r_b)))
            bin_err.append(float(np.nanmean(err_b)))
            spk_bin.zero_()

    late_dur = 0.5
    cue_dur = cue_ms * 1e-3
    r_cue = (spk_cue / cue_dur).cpu().numpy()
    r_late = (spk_late / late_dur).cpu().numpy()
    d7_hz = float((spk_d7_late / late_dur).mean().item())
    peg_hz = float((spk_peg_late / late_dur).mean().item())
    pena_hz = float((spk_pena_late / late_dur).mean().item())

    th_cue, R_cue = decode_population_heading(r_cue, epg_theta)
    th_late, R_late = decode_population_heading(r_late, epg_theta)
    abs_err_late = np.abs(np.degrees(circular_diff(th_late, target_rad)))
    signed_err_late = np.degrees(circular_diff(th_late, target_rad))

    per_heading = []
    for hi, hd in enumerate(headings_deg):
        sl = slice(hi * n_seeds, (hi + 1) * n_seeds)
        per_heading.append({
            "heading_deg": float(hd),
            "cue_R_mean": float(np.nanmean(R_cue[sl])),
            "late_R_mean": float(np.nanmean(R_late[sl])),
            "late_R_sd": float(np.nanstd(R_late[sl], ddof=1)),
            "late_abs_err_mean_deg": float(np.nanmean(abs_err_late[sl])),
            "late_abs_err_sd_deg": float(np.nanstd(abs_err_late[sl], ddof=1)),
            "late_signed_err_mean_deg": float(np.nanmean(signed_err_late[sl])),
            "late_epg_mean_hz": float(np.mean(r_late[:, sl])),
            "late_epg_peak_hz": float(np.mean(np.max(r_late[:, sl], axis=0))),
            "late_epg_trough_hz": float(np.mean(np.min(r_late[:, sl], axis=0))),
        })

    return {
        "tonic_hz": float(tonic_hz),
        "ablate_d7": bool(ablate_d7),
        "n_headings": len(headings_deg),
        "n_seeds": int(n_seeds),
        "batch_size": int(B),
        "late_R_all_mean": float(np.nanmean(R_late)),
        "late_R_all_sd": float(np.nanstd(R_late, ddof=1)),
        "late_abs_err_all_mean_deg": float(np.nanmean(abs_err_late)),
        "late_abs_err_all_sd_deg": float(np.nanstd(abs_err_late, ddof=1)),
        "late_epg_mean_hz": float(np.mean(r_late)),
        "late_epg_peak_hz": float(np.mean(np.max(r_late, axis=0))),
        "late_epg_trough_hz": float(np.mean(np.min(r_late, axis=0))),
        "late_delta7_mean_hz": d7_hz,
        "late_peg_mean_hz": peg_hz,
        "late_pena_mean_hz": pena_hz,
        "late_R_per_lane": [float(x) for x in R_late],
        "late_abs_err_per_lane_deg": [float(x) if np.isfinite(x) else None for x in abs_err_late],
        "timecourse_100ms_R": bin_R,
        "timecourse_100ms_abs_err_deg": bin_err,
        "per_heading": per_heading,
    }


@torch.no_grad()
def _run_rotation_batch(
    W_csr: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    pena_cw_idx: np.ndarray,
    pena_ccw_idx: np.ndarray,
    glno_l_idx: np.ndarray,
    glno_r_idx: np.ndarray,
    n_seeds: int,
    cue_peak_hz: float,
    cue_kappa: float,
    pena_drive_hz: float,
    glno_drive_hz: float,
    params: LIFParams,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    conds = ["Control_0Hz", "PEN_a_CW", "PEN_a_CCW", "GLNO_L", "GLNO_R"]
    B = len(conds) * n_seeds
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)

    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    cw_t = torch.tensor(pena_cw_idx, dtype=torch.int64, device=device)
    ccw_t = torch.tensor(pena_ccw_idx, dtype=torch.int64, device=device)
    gl_t = torch.tensor(glno_l_idx, dtype=torch.int64, device=device)
    gr_t = torch.tensor(glno_r_idx, dtype=torch.int64, device=device)

    cue_prof = von_mises_rates(epg_theta, 0.0, peak_hz=cue_peak_hz, kappa=cue_kappa, base_hz=0.0)
    cue_t = torch.from_numpy(cue_prof.astype(np.float32)).to(device).unsqueeze(1).expand(len(epg_idx), B)

    # Stimulation targets during rotation window (300..1100 ms)
    rot_targets = torch.cat([cw_t, ccw_t, gl_t, gr_t])
    rot_rates = torch.zeros((int(rot_targets.numel()), B), dtype=torch.float32, device=device)
    o_cw = len(cw_t)
    o_ccw = o_cw + len(ccw_t)
    o_gl = o_ccw + len(gl_t)
    # cond 1: PEN_a_CW
    rot_rates[:o_cw, 1 * n_seeds : 2 * n_seeds] = float(pena_drive_hz)
    # cond 2: PEN_a_CCW
    rot_rates[o_cw:o_ccw, 2 * n_seeds : 3 * n_seeds] = float(pena_drive_hz)
    # cond 3: GLNO_L
    rot_rates[o_ccw:o_gl, 3 * n_seeds : 4 * n_seeds] = float(glno_drive_hz)
    # cond 4: GLNO_R
    rot_rates[o_gl:, 4 * n_seeds : 5 * n_seeds] = float(glno_drive_hz)

    cue_steps = int(round(200.0 / params.dt))
    hold_steps = int(round(100.0 / params.dt))
    rot_steps = int(round(800.0 / params.dt))
    total_steps = cue_steps + hold_steps + rot_steps
    bin_steps = int(round(50.0 / params.dt))

    spk_bin = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    bin_thetas: list[np.ndarray] = []
    bin_Rs: list[np.ndarray] = []
    bin_times_ms: list[float] = []

    p = params
    p_poi = p.poisson_weight
    dt_s = p.dt * 1e-3

    for st in range(total_steps):
        spk_del = sim.delay_buf[sim.delay_ptr].to(torch.float32)
        syn = torch.sparse.mm(W_csr, spk_del)

        if st < cue_steps:
            prob = (cue_t * dt_s).clamp_(max=1.0)
            poi = (torch.rand(prob.shape, generator=sim.rng, device=device) < prob).to(torch.float32) * p_poi
            syn.index_add_(0, epg_t, poi)
        elif st >= cue_steps + hold_steps:
            prob = (rot_rates * dt_s).clamp_(max=1.0)
            poi = (torch.rand(prob.shape, generator=sim.rng, device=device) < prob).to(torch.float32) * p_poi
            syn.index_add_(0, rot_targets, poi)

        sim.g.mul_(sim._a_s).add_(syn)
        sim.v.mul_(sim._a_m).add_((1.0 - sim._a_m) * p.v_rest).add_(sim.g, alpha=sim._c_gs)

        active = sim.ref_counter <= 0
        sim.ref_counter = torch.where(active, sim.ref_counter, sim.ref_counter - 1)
        spk = active & (sim.v >= p.v_thresh)
        sim.v = torch.where(spk, torch.full_like(sim.v, p.v_reset), torch.where(active, sim.v, torch.full_like(sim.v, p.v_reset)))
        sim.ref_counter = torch.where(spk, sim.ref_steps_nb, sim.ref_counter)
        sim.delay_buf[sim.delay_ptr] = spk
        sim.delay_ptr = (sim.delay_ptr + 1) % p.delay_steps

        spk_bin.add_(spk.index_select(0, epg_t).to(torch.float32))
        if (st + 1) % bin_steps == 0:
            r_bin = (spk_bin / 0.05).cpu().numpy()
            th_b, R_b = decode_population_heading(r_bin, epg_theta)
            bin_thetas.append(th_b)
            bin_Rs.append(R_b)
            bin_times_ms.append((st + 1) * p.dt)
            spk_bin.zero_()

    # Unwrap angular trajectory from end of hold (t=300 ms, bin index 5) through t=1100 ms (bin 21)
    th_mat = np.stack(bin_thetas, axis=0)  # [n_bins, B]
    R_mat = np.stack(bin_Rs, axis=0)
    t_arr = np.array(bin_times_ms, dtype=np.float64)
    start_bin = int(np.argmin(np.abs(t_arr - 300.0)))
    sub_th = th_mat[start_bin:, :]
    sub_R = R_mat[start_bin:, :]

    # Unwrap per lane cleanly (hold last valid angle if a 50ms bin was momentarily silent)
    dtheta_net = np.zeros(B, dtype=np.float64)
    dtheta_early400 = np.zeros(B, dtype=np.float64)
    unwrap_traj = np.zeros_like(sub_th, dtype=np.float64)
    for b in range(B):
        ang_series = sub_th[:, b].copy()
        last = ang_series[0] if np.isfinite(ang_series[0]) else 0.0
        for k in range(len(ang_series)):
            if not np.isfinite(ang_series[k]):
                ang_series[k] = last
            else:
                last = ang_series[k]
        uw = np.unwrap(ang_series)
        rel = np.degrees(uw - uw[0])
        unwrap_traj[:, b] = rel
        dtheta_net[b] = rel[-1]
        idx400 = min(8, len(rel) - 1)
        dtheta_early400[b] = rel[idx400]

    summary: dict[str, Any] = {}
    for ci, cname in enumerate(conds):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        summary[cname] = {
            "dtheta_800ms_mean_deg": float(np.mean(dtheta_net[sl])),
            "dtheta_800ms_sd_deg": float(np.std(dtheta_net[sl], ddof=1)),
            "dtheta_400ms_mean_deg": float(np.mean(dtheta_early400[sl])),
            "omega_deg_per_s_mean": float(np.mean(dtheta_net[sl]) / 0.8),
            "omega_early400_deg_per_s": float(np.mean(dtheta_early400[sl]) / 0.4),
            "end_rayleigh_R_mean": float(np.mean(sub_R[-4:, sl])),
            "dtheta_per_lane_deg": [float(x) for x in dtheta_net[sl]],
            "mean_traj_deg": [float(x) for x in np.mean(unwrap_traj[:, sl], axis=1)],
        }

    cw_vals = dtheta_net[1 * n_seeds : 2 * n_seeds]
    ccw_vals = dtheta_net[2 * n_seeds : 3 * n_seeds]
    gl_vals = dtheta_net[3 * n_seeds : 4 * n_seeds]
    gr_vals = dtheta_net[4 * n_seeds : 5 * n_seeds]

    return {
        "pena_drive_hz": float(pena_drive_hz),
        "glno_drive_hz": float(glno_drive_hz),
        "bin_times_ms_from_hold_end": [float(t - t_arr[start_bin]) for t in t_arr[start_bin:]],
        "conditions": summary,
        "stats_cw_vs_ccw_800ms": welch_or_exact(cw_vals, ccw_vals),
        "stats_cw_vs_ctrl_800ms": welch_or_exact(cw_vals, dtheta_net[:n_seeds]),
        "stats_ccw_vs_ctrl_800ms": welch_or_exact(ccw_vals, dtheta_net[:n_seeds]),
        "stats_glnoL_vs_glnoR_800ms": welch_or_exact(gl_vals, gr_vals),
    }


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6 Stage 1] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]

    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    d7_recs = validate_cell_records(v["section2_wiring_laws"]["2b_delta7_opposition"]["cells"], id_to_idx, "Delta7")
    pena_recs = validate_cell_records(v["section2_wiring_laws"]["2c_pen_a_shift_and_noduli"]["cells"], id_to_idx, "PEN_a")
    glno_blk = v["section2_wiring_laws"]["2c_pen_a_shift_and_noduli"]["glno_and_lno_to_pen_a"]["GLNO"]["per_cell"]
    glno_recs = validate_cell_records(glno_blk, id_to_idx, "GLNO")

    # Also pull PEG indices cleanly from Supplemental_file1_neuron_annotations.tsv
    import pandas as pd
    ann = pd.read_csv(DATA_FLYWIRE / "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    peg_ids = ann.loc[ann["cell_type"] == "PEG", "root_id"].astype(np.int64).tolist()
    peg_idx = np.array(sorted(id_to_idx[r] for r in peg_ids if r in id_to_idx), dtype=np.int64)

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_theta = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    d7_idx = np.array([r["idx"] for r in d7_recs], dtype=np.int64)
    pena_idx = np.array([r["idx"] for r in pena_recs], dtype=np.int64)
    pena_cw_idx = np.array([r["idx"] for r in pena_recs if r["group_pb_d7"] == "CW"], dtype=np.int64)
    pena_ccw_idx = np.array([r["idx"] for r in pena_recs if r["group_pb_d7"] == "CCW"], dtype=np.int64)
    glno_l_idx = np.array([r["idx"] for r in glno_recs if r["side"] == "L"], dtype=np.int64)
    glno_r_idx = np.array([r["idx"] for r in glno_recs if r["side"] == "R"], dtype=np.int64)

    print(
        f"Loaded atlas: EPG={len(epg_idx)}, Delta7={len(d7_idx)}, PEG={len(peg_idx)}, "
        f"PEN_a_CW={len(pena_cw_idx)}, PEN_a_CCW={len(pena_ccw_idx)}, "
        f"GLNO_L={len(glno_l_idx)}, GLNO_R={len(glno_r_idx)}"
    )

    conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=LIFParams().w_syn, device=device)
    assert conn.n_neurons == 138639, f"Expected FlyWire v783 (138639), got {conn.n_neurons}"
    params = LIFParams()
    headings_8 = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    headings_4 = [0.0, 90.0, 180.0, 270.0]

    print("[Part A1] 8-heading intact darkness persistence (epg_tonic=0 Hz, B=64)...")
    t_a1 = time.time()
    part_a_intact = _run_persistence_batch(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, d7_idx, peg_idx, pena_idx,
        headings_8, n_seeds=8, tonic_hz=0.0, ablate_d7=False,
        cue_peak_hz=250.0, cue_kappa=3.0, cue_ms=200.0, dark_ms=1000.0,
        params=params, device=device, seed=101,
    )
    print(f"  done in {time.time()-t_a1:.1f}s | R={part_a_intact['late_R_all_mean']:.3f} err={part_a_intact['late_abs_err_all_mean_deg']:.1f}° D7={part_a_intact['late_delta7_mean_hz']:.1f} Hz")

    print("[Part A2] 8-heading Delta7-ablated darkness control (epg_tonic=0 Hz, B=64)...")
    t_a2 = time.time()
    part_a_nod7 = _run_persistence_batch(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, d7_idx, peg_idx, pena_idx,
        headings_8, n_seeds=8, tonic_hz=0.0, ablate_d7=True,
        cue_peak_hz=250.0, cue_kappa=3.0, cue_ms=200.0, dark_ms=1000.0,
        params=params, device=device, seed=102,
    )
    print(f"  done in {time.time()-t_a2:.1f}s | R={part_a_nod7['late_R_all_mean']:.3f} err={part_a_nod7['late_abs_err_all_mean_deg']:.1f}° D7={part_a_nod7['late_delta7_mean_hz']:.1f} Hz")

    print("[Part A3] 4-heading tonic=10 Hz check (intact vs Delta7-ablated, B=32 each)...")
    t_a3 = time.time()
    part_a_t10_intact = _run_persistence_batch(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, d7_idx, peg_idx, pena_idx,
        headings_4, n_seeds=8, tonic_hz=10.0, ablate_d7=False,
        cue_peak_hz=250.0, cue_kappa=3.0, cue_ms=200.0, dark_ms=1000.0,
        params=params, device=device, seed=103,
    )
    part_a_t10_nod7 = _run_persistence_batch(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta, d7_idx, peg_idx, pena_idx,
        headings_4, n_seeds=8, tonic_hz=10.0, ablate_d7=True,
        cue_peak_hz=250.0, cue_kappa=3.0, cue_ms=200.0, dark_ms=1000.0,
        params=params, device=device, seed=104,
    )
    print(f"  done in {time.time()-t_a3:.1f}s | intact R={part_a_t10_intact['late_R_all_mean']:.3f} err={part_a_t10_intact['late_abs_err_all_mean_deg']:.1f}° | noD7 R={part_a_t10_nod7['late_R_all_mean']:.3f}")

    print("[Part B] PEN_a CW/CCW & GLNO L/R rotation test (800 ms, B=40)...")
    t_b = time.time()
    part_b = _run_rotation_batch(
        conn.W_csr, conn.n_neurons, epg_idx, epg_theta,
        pena_cw_idx, pena_ccw_idx, glno_l_idx, glno_r_idx,
        n_seeds=8, cue_peak_hz=250.0, cue_kappa=3.0,
        pena_drive_hz=120.0, glno_drive_hz=150.0,
        params=params, device=device, seed=201,
    )
    c_cw = part_b["conditions"]["PEN_a_CW"]["dtheta_800ms_mean_deg"]
    c_ccw = part_b["conditions"]["PEN_a_CCW"]["dtheta_800ms_mean_deg"]
    c_ctrl = part_b["conditions"]["Control_0Hz"]["dtheta_800ms_mean_deg"]
    c_gl = part_b["conditions"]["GLNO_L"]["dtheta_800ms_mean_deg"]
    c_gr = part_b["conditions"]["GLNO_R"]["dtheta_800ms_mean_deg"]
    print(f"  done in {time.time()-t_b:.1f}s | ctrl={c_ctrl:+.1f}° CW={c_cw:+.1f}° CCW={c_ccw:+.1f}° GLNO_L={c_gl:+.1f}° GLNO_R={c_gr:+.1f}°")

    stats_R = welch_or_exact(np.array(part_a_intact["late_R_per_lane"]), np.array(part_a_nod7["late_R_per_lane"]))
    stats_err = welch_or_exact(
        np.array([x for x in part_a_intact["late_abs_err_per_lane_deg"] if x is not None]),
        np.array([x for x in part_a_nod7["late_abs_err_per_lane_deg"] if x is not None]),
    )
    stats_t10_R = welch_or_exact(np.array(part_a_t10_intact["late_R_per_lane"]), np.array(part_a_t10_nod7["late_R_per_lane"]))

    pers_pass = (
        part_a_intact["late_R_all_mean"] >= 0.40
        and part_a_intact["late_abs_err_all_mean_deg"] < 30.0
        and stats_R["p"] < 0.01
        and stats_R["diff"] > 0.0
    )
    rot_pass = (
        abs(c_cw - c_ccw) >= 45.0
        and (c_cw * c_ccw < 0.0)
        and part_b["stats_cw_vs_ccw_800ms"]["p"] < 0.01
    )
    wall = time.time() - t0

    out = {
        "experiment": "exp_a6_01_epg_ring_attractor",
        "connectome": "FlyWire_v783",
        "n_neurons": int(conn.n_neurons),
        "n_edges_csr": int(conn.n_edges_csr),
        "w_csr_modified": False,
        "min_w": 1,
        "device": str(device),
        "wall_sec": round(wall, 2),
        "lif_params": params.__dict__,
        "part_a_persistence_tonic0_intact": part_a_intact,
        "part_a_persistence_tonic0_delta7_ablated": part_a_nod7,
        "part_a_stats_tonic0_R_intact_vs_nod7": stats_R,
        "part_a_stats_tonic0_err_intact_vs_nod7": stats_err,
        "part_a_persistence_tonic10_intact": part_a_t10_intact,
        "part_a_persistence_tonic10_delta7_ablated": part_a_t10_nod7,
        "part_a_stats_tonic10_R_intact_vs_nod7": stats_t10_R,
        "part_b_rotation": part_b,
        "gate_G_6_1": {
            "persistence_pass": bool(pers_pass),
            "rotation_pass": bool(rot_pass),
            "G_6_1_pass": bool(pers_pass and rot_pass),
            "cw_minus_ccw_deg": float(c_cw - c_ccw),
        },
    }
    out_path = RESULTS_ARC6 / "exp_a6_01_epg_ring_attractor.json"
    save_json_finite(out, out_path)
    print(f"\n[Arc 6 Stage 1 COMPLETE] wall={wall:.1f}s | G_6_1={out['gate_G_6_1']} | saved={out_path}")


if __name__ == "__main__":
    main()
