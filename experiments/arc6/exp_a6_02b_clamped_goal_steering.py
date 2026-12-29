"""Arc 6 Stage 2b (G_6_2b): ExR6/ExR5-clamped 4-goal bilateral PFL3(R-L) & DNa02 steering.

Runs on the 138,639-neuron FlyWire v783 connectome (UNMODIFIED W_csr, min_w=1,
@torch.no_grad(), clamping ONLY ExR6=[41526,111361] + ExR5=[48232,109825,113046,120319]):
  - goal = 0° (N=8 seeds), 90°, 180°, 270° (N=4 seeds each)
  - FC2_OFF control (goal=0°, N=8) & FC2_SHUF control (goal=0°, N=8)
  - 1 bonus NT-hygiene arm (separate CSR copy: FlipInh + MuteMod + ExR6/ExR5 clamp,
    goal=0°, N=4) to test whether silencing whole-brain DA/OA/5HT & fixing mislabeled
    Glu/GABA wakes up DNa02_R!

Evaluates sinusoidal fits on BOTH:
  1. Bilateral PFL3(R - L) (strictly contralateral to DNa02_L/R, balanced across L/R).
  2. DNa02(L - R) (disclosing DNa02_L and DNa02_R honestly).
  3. PFL2 antiphasic tracking (goal + 180 deg).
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
    fit_sinusoid,
    load_completeness_map,
    load_cx_ring_atlas,
    save_json_finite,
    validate_cell_records,
    von_mises_rates,
)
from src.connectome import _scipy_csr_to_torch_csr, load_flywire_version
from src.neurons import LIFParams, LIFSimulator

HUB_CLAMP_IDX = [41526, 111361, 48232, 109825, 113046, 120319]


def _peak_abs_deg(ang_rad: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(ang_rad)), np.cos(ang_rad), np.sin(ang_rad)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(math.degrees(math.atan2(b[2], b[1])) % 360.0)


@torch.no_grad()
def _run_arm(
    W_csr: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    p3l_idx: np.ndarray,
    p3r_idx: np.ndarray,
    p2_idx: np.ndarray,
    dna_l_idx: int,
    dna_r_idx: int,
    goal_deg: float,
    headings_deg: list[float],
    n_seeds: int,
    fc2_peak_hz: float,
    epg_peak_hz: float,
    fc2_shuffle_seed: int | None,
    params: LIFParams,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    B = len(headings_deg) * n_seeds
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)

    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    fc2_t = torch.tensor(fc2_idx, dtype=torch.int64, device=device)
    p3l_t = torch.tensor(p3l_idx, dtype=torch.int64, device=device)
    p3r_t = torch.tensor(p3r_idx, dtype=torch.int64, device=device)
    p2_t = torch.tensor(p2_idx, dtype=torch.int64, device=device)
    clamp_t = torch.tensor(HUB_CLAMP_IDX, dtype=torch.int64, device=device)
    in_t = torch.cat([epg_t, fc2_t])

    goal_rad = math.radians(goal_deg)
    fc2_prof = von_mises_rates(fc2_theta, goal_rad, peak_hz=fc2_peak_hz, kappa=3.0, base_hz=0.0)
    if fc2_shuffle_seed is not None:
        fc2_prof = np.random.default_rng(fc2_shuffle_seed).permutation(fc2_prof)

    rates_np = np.zeros((len(epg_idx) + len(fc2_idx), B), dtype=np.float32)
    for hi, hd in enumerate(headings_deg):
        epg_prof = von_mises_rates(epg_theta, math.radians(hd), peak_hz=epg_peak_hz, kappa=3.0, base_hz=0.0)
        for s in range(n_seeds):
            b = hi * n_seeds + s
            rates_np[: len(epg_idx), b] = epg_prof
            rates_np[len(epg_idx) :, b] = fc2_prof
    rates_t = torch.from_numpy(rates_np).to(device)

    total_steps = int(round(1000.0 / params.dt))
    ro_start = int(round(200.0 / params.dt))
    ro_dur = 0.8

    s_dl = torch.zeros(B, dtype=torch.float32, device=device)
    s_dr = torch.zeros(B, dtype=torch.float32, device=device)
    s_p3l = torch.zeros(B, dtype=torch.float32, device=device)
    s_p3r = torch.zeros(B, dtype=torch.float32, device=device)
    s_p2 = torch.zeros(B, dtype=torch.float32, device=device)

    p = params
    p_poi = p.poisson_weight
    dt_s = p.dt * 1e-3

    for st in range(total_steps):
        sim.delay_buf[sim.delay_ptr, clamp_t, :] = False
        syn = torch.sparse.mm(W_csr, sim.delay_buf[sim.delay_ptr].to(torch.float32))
        prob = (rates_t * dt_s).clamp_(max=1.0)
        poi = (torch.rand(prob.shape, generator=sim.rng, device=device) < prob).to(torch.float32) * p_poi
        syn.index_add_(0, in_t, poi)

        sim.g.mul_(sim._a_s).add_(syn)
        sim.v.mul_(sim._a_m).add_((1.0 - sim._a_m) * p.v_rest).add_(sim.g, alpha=sim._c_gs)
        act = sim.ref_counter <= 0
        sim.ref_counter = torch.where(act, sim.ref_counter, sim.ref_counter - 1)
        spk = act & (sim.v >= p.v_thresh)
        spk[clamp_t, :] = False
        sim.v[clamp_t, :] = p.v_rest
        sim.g[clamp_t, :] = 0.0
        sim.v = torch.where(spk, torch.full_like(sim.v, p.v_reset), torch.where(act, sim.v, torch.full_like(sim.v, p.v_reset)))
        sim.ref_counter = torch.where(spk, sim.ref_steps_nb, sim.ref_counter)
        sim.delay_buf[sim.delay_ptr] = spk
        sim.delay_ptr = (sim.delay_ptr + 1) % p.delay_steps

        if st >= ro_start:
            s_dl.add_(spk[dna_l_idx].to(torch.float32))
            s_dr.add_(spk[dna_r_idx].to(torch.float32))
            s_p3l.add_(spk.index_select(0, p3l_t).to(torch.float32).mean(dim=0))
            s_p3r.add_(spk.index_select(0, p3r_t).to(torch.float32).mean(dim=0))
            s_p2.add_(spk.index_select(0, p2_t).to(torch.float32).mean(dim=0))

    def _agg(t: torch.Tensor) -> np.ndarray:
        arr = (t / ro_dur).cpu().numpy()
        return np.array([float(np.mean(arr[hi * n_seeds : (hi + 1) * n_seeds])) for hi in range(len(headings_deg))])

    m_dl, m_dr = _agg(s_dl), _agg(s_dr)
    m_p3l, m_p3r, m_p2 = _agg(s_p3l), _agg(s_p3r), _agg(s_p2)
    m_p3diff = m_p3r - m_p3l  # contralateral to DNa02(L - R)
    m_ddiff = m_dl - m_dr

    ang_rad = np.array([math.radians(h) for h in headings_deg], dtype=np.float64)
    fit_p3 = fit_sinusoid(ang_rad, m_p3diff, goal_rad=goal_rad, n_perm=5000, seed=seed)
    fit_dna = fit_sinusoid(ang_rad, m_ddiff, goal_rad=goal_rad, n_perm=5000, seed=seed + 1)
    fit_p3l = fit_sinusoid(ang_rad, m_p3l, goal_rad=goal_rad, n_perm=2000, seed=seed + 2)
    fit_p3r = fit_sinusoid(ang_rad, m_p3r, goal_rad=goal_rad, n_perm=2000, seed=seed + 3)

    pk_p3l = _peak_abs_deg(ang_rad, m_p3l)
    pk_p3r = _peak_abs_deg(ang_rad, m_p3r)
    pk_p2 = _peak_abs_deg(ang_rad, m_p2)
    p3_sep = float(abs(math.degrees(circular_diff(math.radians(pk_p3l), math.radians(pk_p3r)))))
    p2_err = float(abs(math.degrees(circular_diff(math.radians(pk_p2), goal_rad + math.pi))))

    return {
        "goal_deg": float(goal_deg),
        "n_seeds": int(n_seeds),
        "headings_deg": [float(h) for h in headings_deg],
        "pfl3_L_mean_hz": [float(x) for x in m_p3l],
        "pfl3_R_mean_hz": [float(x) for x in m_p3r],
        "pfl3_R_minus_L_mean_hz": [float(x) for x in m_p3diff],
        "dna02_L_mean_hz": [float(x) for x in m_dl],
        "dna02_R_mean_hz": [float(x) for x in m_dr],
        "dna02_L_minus_R_mean_hz": [float(x) for x in m_ddiff],
        "pfl2_mean_hz": [float(x) for x in m_p2],
        "peak_pfl3_L_deg": pk_p3l,
        "peak_pfl3_R_deg": pk_p3r,
        "pfl3_LR_sep_deg": p3_sep,
        "peak_pfl2_deg": pk_p2,
        "pfl2_err_from_goal_plus_180_deg": p2_err,
        "fit_pfl3_R_minus_L": fit_p3,
        "fit_dna02_L_minus_R": fit_dna,
        "fit_pfl3_L": fit_p3l,
        "fit_pfl3_R": fit_p3r,
    }


def _build_nt_hygiene_csr(w_syn: float, device: torch.device) -> torch.Tensor:
    df_comp = pd.read_csv(DATA_FLYWIRE / "Completeness_783.csv", index_col=0)
    df_con = pd.read_parquet(DATA_FLYWIRE / "Connectivity_783.parquet")
    ann = pd.read_csv(DATA_FLYWIRE / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "top_nt"], low_memory=False)
    id_to_nt = dict(zip(ann["root_id"].astype(np.int64), ann["top_nt"].fillna("").astype(str).str.lower()))
    rids = df_comp.index.to_numpy(dtype=np.int64)
    node_nt = np.array([id_to_nt.get(int(r), "") for r in rids], dtype=object)
    pre = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    counts = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32).copy()
    edge_nt = node_nt[pre]
    inh_bug = ((edge_nt == "gaba") | (edge_nt == "glutamate")) & (counts > 0)
    mod_mask = (edge_nt == "dopamine") | (edge_nt == "octopamine") | (edge_nt == "serotonin")
    counts[inh_bug] = -np.abs(counts[inh_bug])
    counts[mod_mask] = 0.0
    mat = sp.csr_matrix((counts * float(w_syn), (post, pre)), shape=(len(rids), len(rids)), dtype=np.float32)
    mat.sum_duplicates()
    return _scipy_csr_to_torch_csr(mat, device)


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6 Stage 2b — ExR6/ExR5 Clamped 4-Goal Bilateral PFL3 & DNa02] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]
    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    fc2_recs = validate_cell_records([r for r in v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["fc2_cells"] if r.get("theta_rad") is not None], id_to_idx, "FC2")
    p3_recs = validate_cell_records(v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["pfl3_cells"], id_to_idx, "PFL3")
    p2_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["cells"], id_to_idx, "PFL2")
    dna_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["dna02_cells"], id_to_idx, "DNa02")

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_th = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    fc2_idx = np.array([r["idx"] for r in fc2_recs], dtype=np.int64)
    fc2_th = np.array([float(r["theta_rad"]) for r in fc2_recs], dtype=np.float64)
    p3l_idx = np.array([r["idx"] for r in p3_recs if r["side"] == "L"], dtype=np.int64)
    p3r_idx = np.array([r["idx"] for r in p3_recs if r["side"] == "R"], dtype=np.int64)
    p2_idx = np.array([r["idx"] for r in p2_recs], dtype=np.int64)
    dna_l = int([r["idx"] for r in dna_recs if r["side"] == "L"][0])
    dna_r = int([r["idx"] for r in dna_recs if r["side"] == "R"][0])

    params = LIFParams()
    conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=params.w_syn, device=device)
    headings = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

    def _log(lbl: str, r: dict[str, Any], dt: float) -> None:
        fp, fd = r["fit_pfl3_R_minus_L"], r["fit_dna02_L_minus_R"]
        print(
            f"  [{lbl:14s}] {dt:.1f}s | PFL3(R-L) r2={fp['r2_free']:.3f} sin={fp['r2_pure_sin']:.3f} amp={fp['free_amp']:4.1f} sinA={fp['sin_amp']:+5.1f} off={fp['offset']:+4.1f} ph={fp['phase_shift_deg']:+5.1f}° p={fp['perm_p_free']:.4f} | "
            f"DNa02 L-R r2={fd['r2_free']:.3f} (R_max={max(r['dna02_R_mean_hz']):.1f}Hz) | PFL2_err={r['pfl2_err_from_goal_plus_180_deg']:.1f}°"
        )

    goals: dict[str, Any] = {}
    for gi, (gd, ns) in enumerate([(0.0, 8), (90.0, 4), (180.0, 4), (270.0, 4)]):
        ts = time.time()
        res = _run_arm(
            conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
            p3l_idx, p3r_idx, p2_idx, dna_l, dna_r,
            gd, headings, n_seeds=ns, fc2_peak_hz=220.0, epg_peak_hz=80.0,
            fc2_shuffle_seed=None, params=params, device=device, seed=600 + gi * 10,
        )
        _log(f"goal={int(gd)}°", res, time.time() - ts)
        goals[str(int(gd))] = res

    ts = time.time()
    c_off = _run_arm(
        conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
        p3l_idx, p3r_idx, p2_idx, dna_l, dna_r,
        0.0, headings, n_seeds=8, fc2_peak_hz=0.0, epg_peak_hz=80.0,
        fc2_shuffle_seed=None, params=params, device=device, seed=700,
    )
    _log("FC2_OFF", c_off, time.time() - ts)

    ts = time.time()
    c_shuf = _run_arm(
        conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
        p3l_idx, p3r_idx, p2_idx, dna_l, dna_r,
        0.0, headings, n_seeds=8, fc2_peak_hz=220.0, epg_peak_hz=80.0,
        fc2_shuffle_seed=999, params=params, device=device, seed=710,
    )
    _log("FC2_SHUF", c_shuf, time.time() - ts)

    print("[Bonus] NT-hygiene (FlipInh + MuteMod) + ExR6/ExR5 clamp (goal=0°, N=4)...")
    del conn
    torch.cuda.empty_cache()
    ts = time.time()
    W_nt = _build_nt_hygiene_csr(params.w_syn, device)
    nt_res = _run_arm(
        W_nt, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
        p3l_idx, p3r_idx, p2_idx, dna_l, dna_r,
        0.0, headings, n_seeds=4, fc2_peak_hz=220.0, epg_peak_hz=80.0,
        fc2_shuffle_seed=None, params=params, device=device, seed=720,
    )
    _log("NT_HYGIENE_g0", nt_res, time.time() - ts)

    p3_r2s = {k: goals[k]["fit_pfl3_R_minus_L"]["r2_free"] for k in ("0", "90", "180", "270")}
    p3_sin_r2s = {k: goals[k]["fit_pfl3_R_minus_L"]["r2_pure_sin"] for k in ("0", "90", "180", "270")}
    p3_ps = {k: goals[k]["fit_pfl3_R_minus_L"]["perm_p_free"] for k in ("0", "90", "180", "270")}
    amp0 = goals["0"]["fit_pfl3_R_minus_L"]["free_amp"]
    off_ratio = c_off["fit_pfl3_R_minus_L"]["free_amp"] / max(1e-6, amp0)
    shuf_ratio = c_shuf["fit_pfl3_R_minus_L"]["free_amp"] / max(1e-6, amp0)
    g_pass = (
        all(r >= 0.70 for r in p3_r2s.values())
        and all(p < 0.05 for p in p3_ps.values())
        and (c_off["fit_pfl3_R_minus_L"]["r2_free"] < 0.25 or off_ratio < 0.35)
        and (c_shuf["fit_pfl3_R_minus_L"]["r2_free"] < 0.25 or shuf_ratio < 0.35)
    )
    wall = time.time() - t0
    out = {
        "experiment": "exp_a6_02b_clamped_goal_steering",
        "connectome": "FlyWire_v783",
        "n_neurons": 138639,
        "w_csr_modified": False,
        "clamped_hub_cells": HUB_CLAMP_IDX,
        "wall_sec": round(wall, 2),
        "goal_rotation_sweeps": goals,
        "control_fc2_off": c_off,
        "control_fc2_shuffled": c_shuf,
        "bonus_nt_hygiene_goal0": nt_res,
        "gate_G_6_2b": {
            "pfl3_r2_free_by_goal": p3_r2s,
            "pfl3_r2_pure_sin_by_goal": p3_sin_r2s,
            "pfl3_perm_p_by_goal": p3_ps,
            "pfl3_fc2_off_amp_ratio": float(off_ratio),
            "pfl3_fc2_shuf_amp_ratio": float(shuf_ratio),
            "pfl3_fc2_off_r2_free": float(c_off["fit_pfl3_R_minus_L"]["r2_free"]),
            "pfl3_fc2_shuf_r2_free": float(c_shuf["fit_pfl3_R_minus_L"]["r2_free"]),
            "G_6_2b_pass": bool(g_pass),
        },
    }
    out_path = RESULTS_ARC6 / "exp_a6_02b_clamped_goal_steering.json"
    save_json_finite(out, out_path)
    print(f"\n[Arc 6 Stage 2b COMPLETE] wall={wall:.1f}s | G_6_2b={g_pass} | saved={out_path}")


if __name__ == "__main__":
    main()
