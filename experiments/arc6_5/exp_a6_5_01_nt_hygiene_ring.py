"""Arc 6.5 Stage 1 (G_6_5_1): Whole-brain v783 NT_HYGIENE + Slowpoke SFA ring dynamics & GLNO rotation.

Strict discipline:
  - 138,639 neurons (FlyWire v783, zero synapse-count edits, min_w=1)
  - Separate NT_HYGIENE CSR copy (mute_fc2_5ht=False)
  - Slowpoke (dSlo/dSK) SFA on EPG (tau_sfa=120.0 ms, delta_sfa=0.5 mV)
  - epg_tonic = 10.0 Hz during darkness
  - @torch.no_grad(), zero backpropagation, zero edits to frozen src/

Parts:
  - Part A1 (B=64): NoClamp, 8 headings x 8 seeds (200 ms cue + 1000 ms dark)
  - Part A2 (B=64): ExR6/ExR5 Clamp, 8 headings x 8 seeds
  - Part A3 (B=64): Delta7-ablated under winning mode (NoClamp vs Clamp)
  - Part B  (B=24): GLNO_L (150 Hz), GLNO_R (150 Hz), Control_0Hz (8 seeds each,
                    200 ms cue at 0 deg + 800 ms dark, 50 ms unwrapped bins),
                    under winning mode; reports exact stalled-lane count (|dtheta|<30 deg)
                    and BOTH GLNO_L-vs-Ctrl, GLNO_R-vs-Ctrl, and GLNO_L-vs-GLNO_R Welch tests.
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
    load_completeness_map,
    load_cx_ring_atlas,
    save_json_finite,
    validate_cell_records,
    von_mises_rates,
    welch_or_exact,
)
from experiments.arc6_5.cx_biophysics import (
    HUB_CLAMP_IDX,
    CXBioParams,
    CXBiophysicalSimulator,
    build_nt_hygiene_v783,
)
from src.neurons import LIFParams

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ARC6_5 = REPO_ROOT / "results" / "arc6_5"


@torch.no_grad()
def _run_persistence(
    W_main: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    d7_idx: np.ndarray,
    pfl3_idx: np.ndarray,
    pena_idx: np.ndarray,
    clamp_idx: list[int] | None,
    ablate_idx: np.ndarray | None,
    headings_deg: list[float],
    n_seeds: int,
    bio: CXBioParams,
    params: LIFParams,
    epg_tonic_hz: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    B = len(headings_deg) * n_seeds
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
        clamp_idx=clamp_idx,
        ablate_idx=ablate_idx,
    )

    epg_t = sim.epg_t
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=device)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=device)
    hub_t = torch.tensor(HUB_CLAMP_IDX, dtype=torch.int64, device=device)

    cue_rates = np.zeros((len(epg_idx), B), dtype=np.float32)
    target_rad = np.zeros(B, dtype=np.float64)
    for hi, hd in enumerate(headings_deg):
        hr = math.radians(hd)
        prof = von_mises_rates(epg_theta, hr, peak_hz=250.0, kappa=3.0, base_hz=epg_tonic_hz)
        for s in range(n_seeds):
            b = hi * n_seeds + s
            cue_rates[:, b] = prof
            target_rad[b] = hr
    cue_t = torch.from_numpy(cue_rates).to(device)
    tonic_t = torch.full((len(epg_idx), B), float(epg_tonic_hz), dtype=torch.float32, device=device)

    cue_steps = int(round(200.0 / params.dt))
    early_end = cue_steps + int(round(500.0 / params.dt))
    total_steps = cue_steps + int(round(1000.0 / params.dt))
    bin_steps = int(round(100.0 / params.dt))

    spk_early = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    spk_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    spk_d7_late = torch.zeros((len(d7_idx), B), dtype=torch.float32, device=device)
    spk_pena_late = torch.zeros((len(pena_idx), B), dtype=torch.float32, device=device)
    spk_hub_late = torch.zeros((len(HUB_CLAMP_IDX), B), dtype=torch.float32, device=device)
    spk_bin = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    bin_R: list[float] = []
    bin_err: list[float] = []

    for st in range(total_steps):
        rates = cue_t if st < cue_steps else (tonic_t if epg_tonic_hz > 0.0 else None)
        spk = sim.step_cx(epg_t if rates is not None else None, rates)
        epg_s = spk.index_select(0, epg_t).to(torch.float32)
        spk_bin.add_(epg_s)
        if cue_steps <= st < early_end:
            spk_early.add_(epg_s)
        elif st >= early_end:
            spk_late.add_(epg_s)
            spk_d7_late.add_(spk.index_select(0, d7_t).to(torch.float32))
            spk_pena_late.add_(spk.index_select(0, pena_t).to(torch.float32))
            spk_hub_late.add_(spk.index_select(0, hub_t).to(torch.float32))
        if (st + 1) % bin_steps == 0:
            th_b, r_b = decode_population_heading((spk_bin / 0.1).cpu().numpy(), epg_theta)
            err_b = np.abs(np.degrees(circular_diff(th_b, target_rad)))
            bin_R.append(float(np.nanmean(r_b)))
            bin_err.append(float(np.nanmean(err_b)))
            spk_bin.zero_()

    r_early = (spk_early / 0.5).cpu().numpy()
    r_late = (spk_late / 0.5).cpu().numpy()
    th_early, R_early = decode_population_heading(r_early, epg_theta)
    th_late, R_late = decode_population_heading(r_late, epg_theta)
    err_early = np.abs(np.degrees(circular_diff(th_early, target_rad)))
    err_late = np.abs(np.degrees(circular_diff(th_late, target_rad)))
    serr_late = np.degrees(circular_diff(th_late, target_rad))

    per_heading = []
    for hi, hd in enumerate(headings_deg):
        sl = slice(hi * n_seeds, (hi + 1) * n_seeds)
        per_heading.append({
            "heading_deg": float(hd),
            "early_R_mean": float(np.nanmean(R_early[sl])),
            "early_abs_err_deg": float(np.nanmean(err_early[sl])),
            "late_R_mean": float(np.nanmean(R_late[sl])),
            "late_R_sd": float(np.nanstd(R_late[sl], ddof=1)),
            "late_decoded_mean_deg": float(np.degrees(np.arctan2(
                np.nanmean(np.sin(th_late[sl])), np.nanmean(np.cos(th_late[sl]))
            )) % 360.0),
            "late_abs_err_deg": float(np.nanmean(err_late[sl])),
            "late_signed_err_deg": float(np.nanmean(serr_late[sl])),
            "late_epg_peak_hz": float(np.mean(r_late[:, sl].max(axis=0))),
            "late_epg_mean_hz": float(np.mean(r_late[:, sl])),
            "late_epg_trough_hz": float(np.mean(r_late[:, sl].min(axis=0))),
        })

    heading_errs = [h["late_abs_err_deg"] for h in per_heading]
    return {
        "batch_size": B,
        "clamped_exr6_5": clamp_idx is not None,
        "ablated_delta7": ablate_idx is not None,
        "early_R_mean": float(np.nanmean(R_early)),
        "late_R_mean": float(np.nanmean(R_late)),
        "late_R_sd": float(np.nanstd(R_late, ddof=1)),
        "late_R_per_lane": [float(x) for x in R_late],
        "late_abs_err_mean_deg": float(np.nanmean(err_late)),
        "late_abs_err_max_heading_deg": float(np.nanmax(heading_errs)),
        "late_epg_peak_hz_mean": float(np.mean(r_late.max(axis=0))),
        "late_epg_mean_hz": float(np.mean(r_late)),
        "late_epg_trough_hz_mean": float(np.mean(r_late.min(axis=0))),
        "late_delta7_mean_hz": float((spk_d7_late / 0.5).mean().item()),
        "late_pena_mean_hz": float((spk_pena_late / 0.5).mean().item()),
        "late_exr6_5_mean_hz": float((spk_hub_late / 0.5).mean().item()),
        "timecourse_100ms_R": bin_R,
        "timecourse_100ms_abs_err_deg": bin_err,
        "per_heading": per_heading,
    }


@torch.no_grad()
def _run_glno_rotation(
    W_main: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    pfl3_idx: np.ndarray,
    glno_L_idx: list[int],
    glno_R_idx: list[int],
    clamp_idx: list[int] | None,
    n_seeds: int,
    bio: CXBioParams,
    params: LIFParams,
    epg_tonic_hz: float,
    glno_drive_hz: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    conds = ["Control_0Hz", "GLNO_L", "GLNO_R"]
    B = len(conds) * n_seeds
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
        clamp_idx=clamp_idx,
        ablate_idx=None,
    )

    epg_t = sim.epg_t
    glno_all = glno_L_idx + glno_R_idx
    poi_idx = torch.tensor(list(epg_idx) + glno_all, dtype=torch.int64, device=device)
    n_epg = len(epg_idx)

    cue_rates = np.zeros((poi_idx.numel(), B), dtype=np.float32)
    dark_rates = np.zeros((poi_idx.numel(), B), dtype=np.float32)
    prof0 = von_mises_rates(epg_theta, 0.0, peak_hz=250.0, kappa=3.0, base_hz=epg_tonic_hz)
    cue_rates[:n_epg, :] = prof0[:, None]
    dark_rates[:n_epg, :] = float(epg_tonic_hz)

    for ci, cname in enumerate(conds):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        if cname == "GLNO_L":
            dark_rates[n_epg:n_epg + len(glno_L_idx), sl] = float(glno_drive_hz)
        elif cname == "GLNO_R":
            dark_rates[n_epg + len(glno_L_idx):, sl] = float(glno_drive_hz)

    cue_t = torch.from_numpy(cue_rates).to(device)
    dark_t = torch.from_numpy(dark_rates).to(device)

    cue_steps = int(round(200.0 / params.dt))
    rot_steps = int(round(800.0 / params.dt))
    bin_steps = int(round(50.0 / params.dt))
    n_bins = rot_steps // bin_steps

    spk_bin = torch.zeros((n_epg, B), dtype=torch.float32, device=device)
    thetas = np.full((n_bins, B), np.nan, dtype=np.float64)
    Rs = np.zeros((n_bins, B), dtype=np.float64)
    peaks = np.zeros((n_bins, B), dtype=np.float64)

    bi = 0
    for st in range(cue_steps + rot_steps):
        rates = cue_t if st < cue_steps else dark_t
        spk = sim.step_cx(poi_idx, rates)
        if st >= cue_steps:
            spk_bin.add_(spk.index_select(0, epg_t).to(torch.float32))
            if (st - cue_steps + 1) % bin_steps == 0:
                rb = (spk_bin / 0.05).cpu().numpy()
                th_b, r_b = decode_population_heading(rb, epg_theta)
                thetas[bi] = th_b
                Rs[bi] = r_b
                peaks[bi] = rb.max(axis=0)
                spk_bin.zero_()
                bi += 1

    # Unwrap per lane over 50 ms bins
    dtheta_total = np.full(B, np.nan, dtype=np.float64)
    for b in range(B):
        valid = np.isfinite(thetas[:, b])
        if valid.sum() >= 2:
            unw = np.unwrap(thetas[valid, b])
            dtheta_total[b] = math.degrees(float(unw[-1] - unw[0]))

    cond_out: dict[str, Any] = {}
    lanes_by_cond: dict[str, np.ndarray] = {}
    for ci, cname in enumerate(conds):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        dt_c = dtheta_total[sl]
        lanes_by_cond[cname] = dt_c
        stalled = int(np.sum(np.abs(dt_c) < 30.0))
        cond_out[cname] = {
            "d_theta_mean_deg": float(np.nanmean(dt_c)),
            "d_theta_sd_deg": float(np.nanstd(dt_c, ddof=1)),
            "d_theta_min_deg": float(np.nanmin(dt_c)),
            "d_theta_max_deg": float(np.nanmax(dt_c)),
            "d_theta_per_lane_deg": [float(x) for x in dt_c],
            "vel_mean_deg_per_s": float(np.nanmean(dt_c) / 0.75),
            "stalled_lanes_abs_lt_30deg": stalled,
            "n_seeds": n_seeds,
            "mean_R": float(np.nanmean(Rs[:, sl])),
            "end_R_mean": float(np.nanmean(Rs[-2:, sl])),
            "mean_epg_peak_hz": float(np.mean(peaks[:, sl])),
        }

    st_L_vs_C = welch_or_exact(lanes_by_cond["GLNO_L"], lanes_by_cond["Control_0Hz"])
    st_R_vs_C = welch_or_exact(lanes_by_cond["GLNO_R"], lanes_by_cond["Control_0Hz"])
    st_L_vs_R = welch_or_exact(lanes_by_cond["GLNO_L"], lanes_by_cond["GLNO_R"])
    both_opp = (
        cond_out["GLNO_L"]["d_theta_mean_deg"] * cond_out["GLNO_R"]["d_theta_mean_deg"] < 0.0
        and abs(cond_out["GLNO_L"]["d_theta_mean_deg"] - cond_out["GLNO_R"]["d_theta_mean_deg"]) >= 45.0
    )
    both_vs_ctrl_sig = (st_L_vs_C["p"] < 0.05) and (st_R_vs_C["p"] < 0.05)
    return {
        "glno_drive_hz": float(glno_drive_hz),
        "clamped_exr6_5": clamp_idx is not None,
        "conditions": cond_out,
        "glno_L_vs_ctrl": st_L_vs_C,
        "glno_R_vs_ctrl": st_R_vs_C,
        "glno_L_vs_R": st_L_vs_R,
        "opposite_signs_sep_ge_45deg": bool(both_opp),
        "both_vs_ctrl_p_lt_0_05": bool(both_vs_ctrl_sig),
        "total_stalled_GLNO_lanes": int(
            cond_out["GLNO_L"]["stalled_lanes_abs_lt_30deg"] + cond_out["GLNO_R"]["stalled_lanes_abs_lt_30deg"]
        ),
        "total_GLNO_lanes": 2 * n_seeds,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6.5 Stage 1] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]

    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    d7_recs = validate_cell_records(v["section2_wiring_laws"]["2b_delta7_opposition"]["cells"], id_to_idx, "Delta7")
    pena_recs = validate_cell_records(v["section2_wiring_laws"]["2c_pen_a_shift_and_noduli"]["cells"], id_to_idx, "PEN_a")
    pfl3_recs = validate_cell_records(v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["pfl3_cells"], id_to_idx, "PFL3")
    glno_recs = validate_cell_records(
        v["section2_wiring_laws"]["2c_pen_a_shift_and_noduli"]["glno_and_lno_to_pen_a"]["GLNO"]["per_cell"],
        id_to_idx,
        "GLNO",
    )

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_theta = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    d7_idx = np.array([r["idx"] for r in d7_recs], dtype=np.int64)
    pena_idx = np.array([r["idx"] for r in pena_recs], dtype=np.int64)
    pfl3_idx = np.array([r["idx"] for r in pfl3_recs], dtype=np.int64)
    glno_L_idx = [int(r["idx"]) for r in glno_recs if r["side"] == "L"]
    glno_R_idx = [int(r["idx"]) for r in glno_recs if r["side"] == "R"]

    params = LIFParams()
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0)
    epg_tonic_hz = 10.0

    W_main, _, meta = build_nt_hygiene_v783(
        DATA_FLYWIRE,
        w_syn=params.w_syn,
        device=device,
        min_w=1,
        mute_fc2_5ht=False,
        split_d7_to_epg=False,
    )
    assert meta["n_neurons"] == 138639, f"Expected 138639 neurons, got {meta['n_neurons']}"
    print(f"[Arc 6.5 Stage 1] Loaded v783 NT_HYGIENE: {meta}")

    headings_deg = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_seeds = 8

    # Part A1: NoClamp
    t_a1 = time.perf_counter()
    a1 = _run_persistence(
        W_main, meta["n_neurons"], epg_idx, epg_theta, d7_idx, pfl3_idx, pena_idx,
        clamp_idx=None, ablate_idx=None, headings_deg=headings_deg, n_seeds=n_seeds,
        bio=bio, params=params, epg_tonic_hz=epg_tonic_hz, device=device, seed=6501,
    )
    a1["wall_sec"] = round(time.perf_counter() - t_a1, 2)
    print(
        f"[A1 NoClamp] R={a1['late_R_mean']:.3f} err={a1['late_abs_err_mean_deg']:.1f}deg "
        f"(max={a1['late_abs_err_max_heading_deg']:.1f}deg) pk={a1['late_epg_peak_hz_mean']:.1f}Hz "
        f"D7={a1['late_delta7_mean_hz']:.1f}Hz ExR6/5={a1['late_exr6_5_mean_hz']:.1f}Hz ({a1['wall_sec']}s)"
    )

    # Part A2: ExR6/ExR5 Clamp
    t_a2 = time.perf_counter()
    a2 = _run_persistence(
        W_main, meta["n_neurons"], epg_idx, epg_theta, d7_idx, pfl3_idx, pena_idx,
        clamp_idx=HUB_CLAMP_IDX, ablate_idx=None, headings_deg=headings_deg, n_seeds=n_seeds,
        bio=bio, params=params, epg_tonic_hz=epg_tonic_hz, device=device, seed=6502,
    )
    a2["wall_sec"] = round(time.perf_counter() - t_a2, 2)
    print(
        f"[A2 Clamp  ] R={a2['late_R_mean']:.3f} err={a2['late_abs_err_mean_deg']:.1f}deg "
        f"(max={a2['late_abs_err_max_heading_deg']:.1f}deg) pk={a2['late_epg_peak_hz_mean']:.1f}Hz "
        f"D7={a2['late_delta7_mean_hz']:.1f}Hz ExR6/5={a2['late_exr6_5_mean_hz']:.1f}Hz ({a2['wall_sec']}s)"
    )

    # Select winning mode objectively by late_R_mean (tie-break lower err)
    win_is_clamp = (a2["late_R_mean"], -a2["late_abs_err_mean_deg"]) > (a1["late_R_mean"], -a1["late_abs_err_mean_deg"])
    win_mode = "ExR6_ExR5_Clamp" if win_is_clamp else "NoClamp"
    win_clamp = HUB_CLAMP_IDX if win_is_clamp else None
    win_intact = a2 if win_is_clamp else a1
    print(f"[Winner Mode] {win_mode}")

    # Part A3: Delta7-ablated under winning mode
    t_a3 = time.perf_counter()
    a3 = _run_persistence(
        W_main, meta["n_neurons"], epg_idx, epg_theta, d7_idx, pfl3_idx, pena_idx,
        clamp_idx=win_clamp, ablate_idx=d7_idx, headings_deg=headings_deg, n_seeds=n_seeds,
        bio=bio, params=params, epg_tonic_hz=epg_tonic_hz, device=device, seed=6503,
    )
    a3["wall_sec"] = round(time.perf_counter() - t_a3, 2)
    d7_contrast = welch_or_exact(np.array(win_intact["late_R_per_lane"]), np.array(a3["late_R_per_lane"]))
    print(
        f"[A3 NoD7   ] R={a3['late_R_mean']:.3f} err={a3['late_abs_err_mean_deg']:.1f}deg "
        f"D7={a3['late_delta7_mean_hz']:.2f}Hz | vs intact p={d7_contrast['p']:.3e} d={d7_contrast['d']:.2f} ({a3['wall_sec']}s)"
    )

    # Part B: GLNO rotation under winning mode (B=24, 8 seeds x 3 conditions, 800 ms)
    t_b = time.perf_counter()
    pb = _run_glno_rotation(
        W_main, meta["n_neurons"], epg_idx, epg_theta, pfl3_idx, glno_L_idx, glno_R_idx,
        clamp_idx=win_clamp, n_seeds=8, bio=bio, params=params,
        epg_tonic_hz=epg_tonic_hz, glno_drive_hz=150.0, device=device, seed=6504,
    )
    pb["wall_sec"] = round(time.perf_counter() - t_b, 2)
    print(
        f"[B GLNO {win_mode}] Ctrl={pb['conditions']['Control_0Hz']['d_theta_mean_deg']:+.1f}deg | "
        f"GLNO_L={pb['conditions']['GLNO_L']['d_theta_mean_deg']:+.1f}deg (p={pb['glno_L_vs_ctrl']['p']:.3e}) | "
        f"GLNO_R={pb['conditions']['GLNO_R']['d_theta_mean_deg']:+.1f}deg (p={pb['glno_R_vs_ctrl']['p']:.3e}) | "
        f"stalled={pb['total_stalled_GLNO_lanes']}/{pb['total_GLNO_lanes']} ({pb['wall_sec']}s)"
    )

    wall_total = round(time.perf_counter() - t0, 2)
    gate_pass_r_d7 = (win_intact["late_R_mean"] >= 0.45) and (d7_contrast["p"] < 0.001)
    gate_pass_glno = pb["opposite_signs_sep_ge_45deg"] and pb["both_vs_ctrl_p_lt_0_05"] and (pb["total_stalled_GLNO_lanes"] == 0)
    gate_pass_cont_dark = win_intact["late_abs_err_max_heading_deg"] < 35.0

    if gate_pass_r_d7 and gate_pass_glno and gate_pass_cont_dark:
        verdict = "PASS"
    elif gate_pass_r_d7 and (pb["both_vs_ctrl_p_lt_0_05"] or pb["opposite_signs_sep_ge_45deg"]):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    out = {
        "schema_version": "arc6_5_stage1_v1",
        "gate": "G_6_5_1",
        "verdict": verdict,
        "gate_checks": {
            "R_ge_0_45_and_D7_p_lt_0_001": bool(gate_pass_r_d7),
            "continuous_dark_max_err_lt_35deg": bool(gate_pass_cont_dark),
            "glno_both_vs_ctrl_opp_zero_stalled": bool(gate_pass_glno),
        },
        "total_wall_sec": wall_total,
        "nt_hygiene_meta": meta,
        "biophysics": {
            "tau_sfa_ms": bio.tau_sfa_ms,
            "delta_sfa_mv": bio.delta_sfa_mv,
            "tau_glucl_ms": bio.tau_glucl_ms,
            "v_rest_pfl3_mv": bio.v_rest_pfl3_mv,
            "epg_tonic_hz": epg_tonic_hz,
        },
        "winner_mode": win_mode,
        "d7_contrast_vs_intact": d7_contrast,
        "part_a1_noclamp": a1,
        "part_a2_clamp": a2,
        "part_a3_no_delta7_winner": a3,
        "part_b_glno_rotation_winner": pb,
        "glno_indices": {"L": glno_L_idx, "R": glno_R_idx},
    }
    out_path = RESULTS_ARC6_5 / "exp_a6_5_01_nt_hygiene_ring.json"
    save_json_finite(out, out_path)
    print(f"[Arc 6.5 Stage 1] Saved {out_path} | verdict={verdict} | total_wall={wall_total:.2f}s")


if __name__ == "__main__":
    main()
