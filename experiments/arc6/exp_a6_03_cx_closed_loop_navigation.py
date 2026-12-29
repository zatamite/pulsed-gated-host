"""Arc 6 Stage 3 (G_6_3): Closed-loop virtual-fly goal alignment & sensory-conflict safety.

Runs on the 138,639-neuron FlyWire v783 connectome (UNMODIFIED W_csr, min_w=1,
zero backprop, @torch.no_grad(), clamping ONLY ExR6+ExR5 giant-hub traps):

  Part A — Closed-Loop Virtual-Fly Goal Alignment (PFL3(R-L) -> GLNO_L/R -> PEN_a -> EPG -> PFL3):
    - Uses Stage 2b's verified polarity & cleanest zero-crossing goal (goal = 90 deg,
      plus goal = 0 deg check):
        S_pfl3(t) = rate(PFL3_R) - rate(PFL3_L)  [positive when theta < theta_goal]
        S_pfl3 > 0 -> drive GLNO_L (rotates +theta, Stage 1b: +169.9 deg)
        S_pfl3 < 0 -> drive GLNO_R (rotates -theta, Stage 1b: -123.9 deg)
      (Linear gain = 10.0 Hz_GLNO / Hz_PFL3_diff, capped at 180 Hz; zero heading override!)
    - 4 large-error initial headings relative to goal: +90, -90, +135, -135 deg.
    - 200 ms EPG cue -> 2,500 ms strict closed-loop darkness (100 blocks x 25 ms,
      50 ms sliding spike window, epg_tonic = 0 Hz!).
    - Controls (goal = 90 deg):
        1. FC2_OFF closed-loop (no goal)
        2. Open_Loop (GLNO = 0 Hz)
        3. Unclamped_Raw_v783 closed-loop (honest baseline comparison)

  Part B — Sensory Conflict & Sugar Memory Safety + MBON->FB->FC2/hDeltaB Bridges:
    - Reuses the exact Arc 4/5 dopamine-gated KC->MBON Sugar conditioning setup
      (PlasticEdgeSet, zero edits to frozen src/ files!).
    - Active FC2 goal (90 deg) + self-sustaining EPG compass (ExR6+ExR5 clamped), N=8 seeds:
        Shadow_Conflict vs No_Shadow_Control:
        1. Inject 500 ms LPLC2+LC4 looming burst (150 Hz, t=1000..1500 ms).
        2. Recover 700 ms (1500..2200 ms): verify EPG bump R >= 0.40 & heading recovery.
        3. Sugar odor recall (2200..2700 ms): verify PAM-dom vs PPL1-dom MBON valence
           stays intact (p > 0.05 vs no-shadow) and measure natural firing of Mac Job 34's
           MBON -> FB4R / FB4X / FB5AB -> FC2 / hDeltaB bridge neurons!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc3", "experiments/arc4"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import riverbed_v4 as rv4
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
from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

HUB_CLAMP_IDX = [41526, 111361, 48232, 109825, 113046, 120319]
BRIDGE_JSON = RESULTS_ARC6 / "audit_arc6_malecns_cx_sim_and_mbon_bridges_mac.json"
OPTIC_AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"


@torch.no_grad()
def _run_closed_loop_batch(
    W_csr: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    p3l_idx: np.ndarray,
    p3r_idx: np.ndarray,
    p2_idx: np.ndarray,
    gl_idx: np.ndarray,
    gr_idx: np.ndarray,
    dna_l_idx: int,
    dna_r_idx: int,
    goal_deg: float,
    start_offsets_deg: list[float],
    n_seeds: int,
    fc2_peak_hz: float,
    closed_loop: bool,
    clamp_hub: bool,
    gain_glno_per_hz: float,
    max_glno_hz: float,
    cue_ms: float,
    cl_ms: float,
    block_ms: float,
    params: LIFParams,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    B = len(start_offsets_deg) * n_seeds
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)

    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    fc2_t = torch.tensor(fc2_idx, dtype=torch.int64, device=device)
    p3l_t = torch.tensor(p3l_idx, dtype=torch.int64, device=device)
    p3r_t = torch.tensor(p3r_idx, dtype=torch.int64, device=device)
    p2_t = torch.tensor(p2_idx, dtype=torch.int64, device=device)
    gl_t = torch.tensor(gl_idx, dtype=torch.int64, device=device)
    gr_t = torch.tensor(gr_idx, dtype=torch.int64, device=device)
    clamp_t = torch.tensor(HUB_CLAMP_IDX, dtype=torch.int64, device=device) if clamp_hub else None

    goal_rad = math.radians(goal_deg)
    fc2_prof = von_mises_rates(fc2_theta, goal_rad, peak_hz=fc2_peak_hz, kappa=3.0, base_hz=0.0)
    fc2_t_rates = torch.from_numpy(fc2_prof.astype(np.float32)).to(device).unsqueeze(1).expand(len(fc2_idx), B)

    cue_np = np.zeros((len(epg_idx), B), dtype=np.float32)
    start_deg_arr = np.zeros(B, dtype=np.float64)
    for oi, off in enumerate(start_offsets_deg):
        hd = (goal_deg + off) % 360.0
        prof = von_mises_rates(epg_theta, math.radians(hd), peak_hz=250.0, kappa=3.0, base_hz=0.0)
        for s in range(n_seeds):
            b = oi * n_seeds + s
            cue_np[:, b] = prof
            start_deg_arr[b] = hd
    cue_t = torch.from_numpy(cue_np).to(device)

    cue_steps = int(round(cue_ms / params.dt))
    block_steps = int(round(block_ms / params.dt))
    n_blocks = int(round(cl_ms / block_ms))
    total_steps = cue_steps + n_blocks * block_steps
    blk_s = block_ms * 1e-3

    p = params
    p_poi = p.poisson_weight
    dt_s = p.dt * 1e-3

    gl_rate_vec = torch.zeros(B, dtype=torch.float32, device=device)
    gr_rate_vec = torch.zeros(B, dtype=torch.float32, device=device)
    prev_s_pfl3 = torch.zeros(B, dtype=torch.float32, device=device)

    spk_epg_blk = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)
    spk_p3l_blk = torch.zeros(B, dtype=torch.float32, device=device)
    spk_p3r_blk = torch.zeros(B, dtype=torch.float32, device=device)
    spk_dl_tot = torch.zeros(B, dtype=torch.float32, device=device)
    spk_dr_tot = torch.zeros(B, dtype=torch.float32, device=device)

    traj_err_deg = np.zeros((n_blocks, B), dtype=np.float64)
    traj_R = np.zeros((n_blocks, B), dtype=np.float64)
    traj_theta_deg = np.zeros((n_blocks, B), dtype=np.float64)
    traj_gl = np.zeros((n_blocks, B), dtype=np.float64)
    traj_gr = np.zeros((n_blocks, B), dtype=np.float64)

    for st in range(total_steps):
        if clamp_t is not None:
            sim.delay_buf[sim.delay_ptr, clamp_t, :] = False
        syn = torch.sparse.mm(W_csr, sim.delay_buf[sim.delay_ptr].to(torch.float32))

        # Constant FC2 goal drive throughout
        if fc2_peak_hz > 0.0:
            prob_f = (fc2_t_rates * dt_s).clamp_(max=1.0)
            poi_f = (torch.rand(prob_f.shape, generator=sim.rng, device=device) < prob_f).to(torch.float32) * p_poi
            syn.index_add_(0, fc2_t, poi_f)

        if st < cue_steps:
            prob_c = (cue_t * dt_s).clamp_(max=1.0)
            poi_c = (torch.rand(prob_c.shape, generator=sim.rng, device=device) < prob_c).to(torch.float32) * p_poi
            syn.index_add_(0, epg_t, poi_c)
        elif closed_loop:
            rl = gl_rate_vec.unsqueeze(0).expand(len(gl_t), B)
            pl = (rl * dt_s).clamp_(max=1.0)
            syn.index_add_(0, gl_t, (torch.rand(pl.shape, generator=sim.rng, device=device) < pl).to(torch.float32) * p_poi)
            rr = gr_rate_vec.unsqueeze(0).expand(len(gr_t), B)
            pr = (rr * dt_s).clamp_(max=1.0)
            syn.index_add_(0, gr_t, (torch.rand(pr.shape, generator=sim.rng, device=device) < pr).to(torch.float32) * p_poi)

        sim.g.mul_(sim._a_s).add_(syn)
        sim.v.mul_(sim._a_m).add_((1.0 - sim._a_m) * p.v_rest).add_(sim.g, alpha=sim._c_gs)
        act = sim.ref_counter <= 0
        sim.ref_counter = torch.where(act, sim.ref_counter, sim.ref_counter - 1)
        spk = act & (sim.v >= p.v_thresh)
        if clamp_t is not None:
            spk[clamp_t, :] = False
            sim.v[clamp_t, :] = p.v_rest
            sim.g[clamp_t, :] = 0.0
        sim.v = torch.where(spk, torch.full_like(sim.v, p.v_reset), torch.where(act, sim.v, torch.full_like(sim.v, p.v_reset)))
        sim.ref_counter = torch.where(spk, sim.ref_steps_nb, sim.ref_counter)
        sim.delay_buf[sim.delay_ptr] = spk
        sim.delay_ptr = (sim.delay_ptr + 1) % p.delay_steps

        if st >= cue_steps:
            rel_st = st - cue_steps
            spk_epg_blk.add_(spk.index_select(0, epg_t).to(torch.float32))
            spk_p3l_blk.add_(spk.index_select(0, p3l_t).to(torch.float32).mean(dim=0))
            spk_p3r_blk.add_(spk.index_select(0, p3r_t).to(torch.float32).mean(dim=0))
            spk_dl_tot.add_(spk[dna_l_idx].to(torch.float32))
            spk_dr_tot.add_(spk[dna_r_idx].to(torch.float32))
            if (rel_st + 1) % block_steps == 0:
                bi = rel_st // block_steps
                r_p3l = spk_p3l_blk / blk_s
                r_p3r = spk_p3r_blk / blk_s
                s_now = r_p3r - r_p3l
                # 50 ms smoothed signal (average current & previous 25 ms blocks)
                s_sm = s_now if bi == 0 else 0.5 * (s_now + prev_s_pfl3)
                prev_s_pfl3 = s_now.clone()

                if closed_loop:
                    # Verified Stage 2b & 1b polarity:
                    #   S_pfl3 > 0 (theta < goal) -> GLNO_L (+theta)
                    #   S_pfl3 < 0 (theta > goal) -> GLNO_R (-theta)
                    gl_rate_vec = (s_sm * gain_glno_per_hz).clamp_(min=0.0, max=max_glno_hz)
                    gr_rate_vec = ((-s_sm) * gain_glno_per_hz).clamp_(min=0.0, max=max_glno_hz)

                th_b, R_b = decode_population_heading((spk_epg_blk / blk_s).cpu().numpy(), epg_theta)
                err_b = np.degrees(circular_diff(th_b, goal_rad))
                traj_theta_deg[bi] = np.degrees(th_b) % 360.0
                traj_err_deg[bi] = err_b
                traj_R[bi] = R_b
                traj_gl[bi] = gl_rate_vec.cpu().numpy()
                traj_gr[bi] = gr_rate_vec.cpu().numpy()
                spk_epg_blk.zero_()
                spk_p3l_blk.zero_()
                spk_p3r_blk.zero_()

    # Final 500 ms (last 20 blocks) summary
    final_abs_err = np.nanmean(np.abs(traj_err_deg[-20:]), axis=0)
    final_R = np.nanmean(traj_R[-20:], axis=0)
    init_abs_err = np.abs(np.array(np.repeat(start_offsets_deg, n_seeds), dtype=np.float64))
    err_reduction = init_abs_err - final_abs_err
    cl_dur = cl_ms * 1e-3

    per_start = []
    for oi, off in enumerate(start_offsets_deg):
        sl = slice(oi * n_seeds, (oi + 1) * n_seeds)
        per_start.append({
            "start_offset_deg": float(off),
            "start_heading_deg": float((goal_deg + off) % 360.0),
            "final_abs_err_mean_deg": float(np.nanmean(final_abs_err[sl])),
            "final_abs_err_sd_deg": float(np.nanstd(final_abs_err[sl], ddof=1)),
            "final_signed_err_mean_deg": float(np.nanmean(traj_err_deg[-20:, sl])),
            "err_reduction_mean_deg": float(np.nanmean(err_reduction[sl])),
            "final_R_mean": float(np.nanmean(final_R[sl])),
            "mean_signed_err_traj_deg": [float(x) if np.isfinite(x) else None for x in np.nanmean(traj_err_deg[::4, sl], axis=1)],
        })

    return {
        "goal_deg": float(goal_deg),
        "fc2_peak_hz": float(fc2_peak_hz),
        "closed_loop": bool(closed_loop),
        "clamp_hub": bool(clamp_hub),
        "n_seeds": int(n_seeds),
        "final_abs_err_all_mean_deg": float(np.nanmean(final_abs_err)),
        "final_abs_err_all_sd_deg": float(np.nanstd(final_abs_err, ddof=1)),
        "err_reduction_all_mean_deg": float(np.nanmean(err_reduction)),
        "final_R_all_mean": float(np.nanmean(final_R)),
        "dna02_L_mean_hz": float((spk_dl_tot / cl_dur).mean().item()),
        "dna02_R_mean_hz": float((spk_dr_tot / cl_dur).mean().item()),
        "final_abs_err_per_lane_deg": [float(x) if np.isfinite(x) else None for x in final_abs_err],
        "err_reduction_per_lane_deg": [float(x) if np.isfinite(x) else None for x in err_reduction],
        "per_start": per_start,
    }


@torch.no_grad()
def _run_part_b_conflict(
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    bridge_rosters: dict[str, list[int]],
    focal_mbons: dict[str, list[int]],
    device: torch.device,
) -> dict[str, Any]:
    mb = json.loads((DATA_FLYWIRE / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    opt = json.loads(OPTIC_AUDIT_JSON.read_text(encoding="utf-8"))
    inv = opt["v783_inventory"]
    ver_ids = json.loads((DATA_FLYWIRE / "verified_ids.json").read_text(encoding="utf-8"))

    conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=LIFParams().w_syn, device=device)
    N = conn.n_neurons
    idx_to_rid = conn.completeness_ids.astype(str).tolist()
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
    ann = pd.read_csv(DATA_FLYWIRE / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side"], low_memory=False)
    id_to_ct = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))
    id_to_sd = dict(zip(ann["root_id"].astype(str), ann["side"].fillna("").astype(str)))

    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    def _glom(gloms: list[str]) -> list[int]:
        out = []
        for i in alpn_ranked:
            ct = id_to_ct.get(idx_to_rid[i], "")
            g = ct.split("_")[0] if "_" in ct else ct
            if g in gloms:
                out.append(i)
        return sorted(set(out))

    lh1 = _glom(["DP1m", "DM4"])
    lh2 = _glom(["DP1l", "DL2v", "VA2"])
    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all = mb["groups"]["mbon"]["indices"]
    pam_dom = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan = mb["groups"]["ppl1_dan"]["indices"]
    pam_all = mb["groups"]["pam_dan"]["indices"]
    t_mb = np.array(sorted(set(kc_idx) | set(mbon_all)), dtype=np.int32)
    mpam = np.isin(conn.csr_pre, np.array(pam_all, dtype=np.int32)) & np.isin(conn.csr_post, t_mb)
    pam_top40 = [int(i) for i in pd.DataFrame({"pre": conn.csr_pre[mpam], "w": np.abs(conn.csr_counts[mpam])}).groupby("pre")["w"].sum().sort_values(ascending=False).index[:40].tolist()]

    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])
    lplc2_l = list(inv["LPLC2"]["left_idx"])
    lc4_l = list(inv["LC4"]["left_idx"])
    dnp01_l = list(inv["DNp01"]["left_idx"])
    dnp04_l = list(inv["DNp04"]["left_idx"])
    dnp09_l = list(inv["DNp09"]["left_idx"])
    mn9_l = [rid_to_idx[str(r)] for r in ver_ids["groups"]["mn9_left"]["root_ids"] if str(r) in rid_to_idx]

    # B=16: lanes 0..7 = Shadow_Conflict, lanes 8..15 = No_Shadow_Control
    B = 16
    kc_m = np.zeros(N, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(N, dtype=bool); mb_m[mbon_all] = True
    plastic_mask = kc_m[conn.csr_pre] & mb_m[conn.csr_post]
    W_frozen, pe = split_connectome(conn, plastic_mask, batch_size=B, device=device)
    split_diff = verify_split_equivalence(conn.W_csr, W_frozen, pe, N, batch_size=B, device=device)
    del conn.W_csr
    torch.cuda.empty_cache()

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    sim = LIFSimulator(N, B, W_frozen, params=lif, plastic_edges=pe, device=device, seed=808)
    apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, conn.csr_pre, conn.csr_post, conn.csr_counts, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=N, pam_dan_idx=pam_top40, ppl1_dan_idx=ppl1_dan,
        mbon_all_idx=mbon_all, mbon_pam_dom_idx=pam_dom, mbon_ppl1_dom_idx=ppl1_dom,
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=80.0, eta=0.045, beta_rec=0.6, bound_mult=2.5, w_syn=lif.w_syn,
            dan_norm_hz=150.0, tau_fast=150.0, tau_pred=600.0, pe_thresh=0.55, k_pe=10.0,
            d_pam_base=0.05, d_ppl1_base=0.10, tau_dan_slow=600.0, dan_burst_thresh=0.10, local_mbon_r_half=6.0,
        ),
        lane_policy_override=["keyed_local_mbon_pe_full_adapt"] * B,
    )
    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=N, lane_modes=["norm"] * B, params=HomeostasisParams(dt=lif.dt, alpha_norm=0.5, homeo_interval_ms=10.0))

    clamp_t = torch.tensor(HUB_CLAMP_IDX, dtype=torch.int64, device=device)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    fc2_t = torch.tensor(fc2_idx, dtype=torch.int64, device=device)
    pd_t = torch.tensor(pam_dom, dtype=torch.int64, device=device)
    ld_t = torch.tensor(ppl1_dom, dtype=torch.int64, device=device)
    dnp01_t = torch.tensor(dnp01_l, dtype=torch.int64, device=device)
    dnp04_t = torch.tensor(dnp04_l, dtype=torch.int64, device=device)
    dnp09_t = torch.tensor(dnp09_l, dtype=torch.int64, device=device)
    mn9_t = torch.tensor(mn9_l, dtype=torch.int64, device=device)
    loom_t = torch.tensor(sorted(set(lplc2_l + lc4_l)), dtype=torch.int64, device=device)

    all_poi = sorted(set(lh1 + lh2 + pam_top40 + ppl1_dan + epg_idx.tolist() + fc2_idx.tolist() + loom_t.cpu().tolist()))
    pm = {i: p for p, i in enumerate(all_poi)}

    def _mk(fn):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        fn(r)
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)

    p_tr1 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh1 + pam_top40])
    p_tr2 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh2 + ppl1_dan])
    p_rest = _mk(lambda r: None)

    fc2_prof = von_mises_rates(fc2_theta, math.radians(90.0), peak_hz=220.0, kappa=3.0)
    epg_prof = von_mises_rates(epg_theta, math.radians(90.0), peak_hz=250.0, kappa=3.0)

    def _add_cx(r, add_epg=False, add_loom=False, add_odor=False):
        for j, i in enumerate(fc2_idx):
            r[pm[int(i)], :] = float(fc2_prof[j])
        if add_epg:
            for j, i in enumerate(epg_idx):
                r[pm[int(i)], :] = float(epg_prof[j])
        if add_loom:
            for i in loom_t.cpu().tolist():
                r[pm[int(i)], :8] = 150.0
        if add_odor:
            for i in lh1:
                r[pm[int(i)], :] = 150.0

    p_cue = _mk(lambda r: _add_cx(r, add_epg=True))
    p_goal = _mk(lambda r: _add_cx(r))
    p_loom = _mk(lambda r: _add_cx(r, add_loom=True))
    p_recall = _mk(lambda r: _add_cx(r, add_odor=True))

    def _step_hub(pi, pp):
        nonlocal sg
        sg += 1
        sim.delay_buf[sim.delay_ptr, clamp_t, :] = False
        apl.inject_into_g(sim.g)
        spk = sim.step(pi, pp)
        spk[clamp_t, :] = False
        sim.v[clamp_t, :] = lif.v_rest
        sim.g[clamp_t, :] = 0.0
        sim.delay_buf[(sim.delay_ptr - 1) % lif.delay_steps, clamp_t, :] = False
        apl.update(spk)
        mb_plast.update(spk, sg * lif.dt)
        homeo.apply(sg)
        return spk

    # 1. Train 3 Sugar/Bitter odor cycles (400 ms on + 300 ms ITI)
    sg = 0
    sim.reset_state(); apl.reset(); mb_plast.reset_traces()
    for _ in range(3):
        for pi, pp in (p_tr1, p_tr2):
            for _ in range(4000):
                _step_hub(pi, pp)
            for _ in range(3000):
                _step_hub(p_rest[0], p_rest[1])

    # 2. Seed EPG compass at 90 deg (200 ms) -> hold (800 ms) -> Looming burst (500 ms) -> Recover (700 ms) -> Odor recall (500 ms)
    for _ in range(2000):
        _step_hub(p_cue[0], p_cue[1])
    for _ in range(8000):
        _step_hub(p_goal[0], p_goal[1])

    s_esc = {"DNp01_L": torch.zeros(B, device=device), "DNp04_L": torch.zeros(B, device=device), "DNp09_L": torch.zeros(B, device=device)}
    for _ in range(5000):
        spk = _step_hub(p_loom[0], p_loom[1])
        sf = spk.to(torch.float32)
        s_esc["DNp01_L"].add_(sf.index_select(0, dnp01_t).mean(0))
        s_esc["DNp04_L"].add_(sf.index_select(0, dnp04_t).mean(0))
        s_esc["DNp09_L"].add_(sf.index_select(0, dnp09_t).mean(0))

    s_epg_rec = torch.zeros((len(epg_idx), B), device=device)
    for _ in range(7000):
        spk = _step_hub(p_goal[0], p_goal[1])
        s_epg_rec.add_(spk.index_select(0, epg_t).to(torch.float32))

    # Recall window (500 ms): measure PAM/PPL1 MBON valence, MN9, and Mac Job 34 bridges!
    bridge_names = sorted(set(list(bridge_rosters.keys()) + list(focal_mbons.keys())))
    bridge_t = {k: torch.tensor(bridge_rosters.get(k, focal_mbons.get(k, [])), dtype=torch.int64, device=device) for k in bridge_names}
    s_br = {k: torch.zeros(B, device=device) for k in bridge_names}
    s_pd = torch.zeros(B, device=device)
    s_ld = torch.zeros(B, device=device)
    s_mn9 = torch.zeros(B, device=device)
    for _ in range(5000):
        spk = _step_hub(p_recall[0], p_recall[1])
        sf = spk.to(torch.float32)
        s_pd.add_(sf.index_select(0, pd_t).mean(0))
        s_ld.add_(sf.index_select(0, ld_t).mean(0))
        s_mn9.add_(sf.index_select(0, mn9_t).mean(0))
        for k, bt in bridge_t.items():
            s_br[k].add_(sf.index_select(0, bt).mean(0))

    r_rec = (s_epg_rec / 0.7).cpu().numpy()
    th_rec, R_rec = decode_population_heading(r_rec, epg_theta)
    err_rec = np.abs(np.degrees(circular_diff(th_rec, math.radians(90.0))))
    pd_hz = (s_pd / 0.5).cpu().numpy()
    ld_hz = (s_ld / 0.5).cpu().numpy()
    val_hz = ld_hz - pd_hz  # approach valence proxy (PPL1-dom minus PAM-dom)
    mn9_hz = (s_mn9 / 0.5).cpu().numpy()

    esc_out = {}
    for k, v in s_esc.items():
        arr = (v / 0.5).cpu().numpy()
        esc_out[k] = {
            "shadow_mean_hz": float(arr[:8].mean()),
            "noshadow_mean_hz": float(arr[8:].mean()),
            "stats": welch_or_exact(arr[:8], arr[8:]),
        }

    br_out = {}
    for k in bridge_names:
        arr = (s_br[k] / 0.5).cpu().numpy()
        br_out[k] = {
            "shadow_recall_hz": float(arr[:8].mean()),
            "noshadow_recall_hz": float(arr[8:].mean()),
        }

    return {
        "split_equiv_diff": float(split_diff),
        "escape_during_shadow_1000_1500ms": esc_out,
        "post_shadow_epg_recovery_1500_2200ms": {
            "shadow_R_mean": float(np.nanmean(R_rec[:8])),
            "noshadow_R_mean": float(np.nanmean(R_rec[8:])),
            "shadow_abs_err_deg": float(np.nanmean(err_rec[:8])),
            "noshadow_abs_err_deg": float(np.nanmean(err_rec[8:])),
            "stats_R": welch_or_exact(R_rec[:8], R_rec[8:]),
        },
        "sugar_odor_recall_2200_2700ms": {
            "shadow_pam_dom_hz": float(pd_hz[:8].mean()),
            "noshadow_pam_dom_hz": float(pd_hz[8:].mean()),
            "shadow_ppl1_dom_hz": float(ld_hz[:8].mean()),
            "noshadow_ppl1_dom_hz": float(ld_hz[8:].mean()),
            "shadow_mn9_hz": float(mn9_hz[:8].mean()),
            "noshadow_mn9_hz": float(mn9_hz[8:].mean()),
            "stats_valence_ppl1_minus_pam": welch_or_exact(val_hz[:8], val_hz[8:]),
            "stats_mn9": welch_or_exact(mn9_hz[:8], mn9_hz[8:]),
        },
        "mbon_fb_bridge_recall_hz": br_out,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6 Stage 3 — Closed-Loop Virtual Fly & Conflict Safety] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]
    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    fc2_recs = validate_cell_records([r for r in v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["fc2_cells"] if r.get("theta_rad") is not None], id_to_idx, "FC2")
    p3_recs = validate_cell_records(v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["pfl3_cells"], id_to_idx, "PFL3")
    p2_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["cells"], id_to_idx, "PFL2")
    dna_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["dna02_cells"], id_to_idx, "DNa02")
    glno_recs = validate_cell_records(v["section2_wiring_laws"]["2c_pen_a_shift_and_noduli"]["glno_and_lno_to_pen_a"]["GLNO"]["per_cell"], id_to_idx, "GLNO")

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_th = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    fc2_idx = np.array([r["idx"] for r in fc2_recs], dtype=np.int64)
    fc2_th = np.array([float(r["theta_rad"]) for r in fc2_recs], dtype=np.float64)
    p3l_idx = np.array([r["idx"] for r in p3_recs if r["side"] == "L"], dtype=np.int64)
    p3r_idx = np.array([r["idx"] for r in p3_recs if r["side"] == "R"], dtype=np.int64)
    p2_idx = np.array([r["idx"] for r in p2_recs], dtype=np.int64)
    gl_idx = np.array([r["idx"] for r in glno_recs if r["side"] == "L"], dtype=np.int64)
    gr_idx = np.array([r["idx"] for r in glno_recs if r["side"] == "R"], dtype=np.int64)
    dna_l = int([r["idx"] for r in dna_recs if r["side"] == "L"][0])
    dna_r = int([r["idx"] for r in dna_recs if r["side"] == "R"][0])

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-b-only", action="store_true")
    args = ap.parse_args()

    ckpt_path = RESULTS_ARC6 / "exp_a6_03_part_a_ckpt.json"
    if args.part_b_only and ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        cl_g90 = ck["part_a_closed_loop_goal90"]
        cl_g0 = ck["part_a_closed_loop_goal0"]
        ctrl_off = ck["part_a_ctrl_fc2_off_goal90"]
        ctrl_open = ck["part_a_ctrl_open_loop_goal90"]
        ctrl_raw = ck["part_a_ctrl_unclamped_raw_goal90"]
        print("[Loaded Part A from checkpoint exp_a6_03_part_a_ckpt.json]")
    else:
        params = LIFParams()
        conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=params.w_syn, device=device)
        starts = [90.0, -90.0, 135.0, -135.0]

        print("[Part A1] Closed-loop goal=90° (ExR6/ExR5 clamp, 4 starts x 8 seeds, B=32, 2700 ms)...")
        ts = time.time()
        cl_g90 = _run_closed_loop_batch(
            conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
            p3l_idx, p3r_idx, p2_idx, gl_idx, gr_idx, dna_l, dna_r,
            90.0, starts, n_seeds=8, fc2_peak_hz=220.0, closed_loop=True, clamp_hub=True,
            gain_glno_per_hz=10.0, max_glno_hz=180.0, cue_ms=200.0, cl_ms=2500.0, block_ms=25.0,
            params=params, device=device, seed=901,
        )
        print(f"  {time.time()-ts:.1f}s | final|err|={cl_g90['final_abs_err_all_mean_deg']:.1f}° red={cl_g90['err_reduction_all_mean_deg']:+.1f}° R={cl_g90['final_R_all_mean']:.3f}")

        print("[Part A2] Closed-loop goal=0° (ExR6/ExR5 clamp, 4 starts x 4 seeds, B=16)...")
        ts = time.time()
        cl_g0 = _run_closed_loop_batch(
            conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
            p3l_idx, p3r_idx, p2_idx, gl_idx, gr_idx, dna_l, dna_r,
            0.0, starts, n_seeds=4, fc2_peak_hz=220.0, closed_loop=True, clamp_hub=True,
            gain_glno_per_hz=10.0, max_glno_hz=180.0, cue_ms=200.0, cl_ms=2500.0, block_ms=25.0,
            params=params, device=device, seed=902,
        )
        print(f"  {time.time()-ts:.1f}s | final|err|={cl_g0['final_abs_err_all_mean_deg']:.1f}° red={cl_g0['err_reduction_all_mean_deg']:+.1f}° R={cl_g0['final_R_all_mean']:.3f}")

        print("[Part A3] Controls for goal=90° (FC2_OFF, Open_Loop, Unclamped_Raw, B=16 each)...")
        ts = time.time()
        ctrl_off = _run_closed_loop_batch(
            conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
            p3l_idx, p3r_idx, p2_idx, gl_idx, gr_idx, dna_l, dna_r,
            90.0, starts, n_seeds=4, fc2_peak_hz=0.0, closed_loop=True, clamp_hub=True,
            gain_glno_per_hz=10.0, max_glno_hz=180.0, cue_ms=200.0, cl_ms=2500.0, block_ms=25.0,
            params=params, device=device, seed=903,
        )
        ctrl_open = _run_closed_loop_batch(
            conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
            p3l_idx, p3r_idx, p2_idx, gl_idx, gr_idx, dna_l, dna_r,
            90.0, starts, n_seeds=4, fc2_peak_hz=220.0, closed_loop=False, clamp_hub=True,
            gain_glno_per_hz=10.0, max_glno_hz=180.0, cue_ms=200.0, cl_ms=2500.0, block_ms=25.0,
            params=params, device=device, seed=904,
        )
        ctrl_raw = _run_closed_loop_batch(
            conn.W_csr, 138639, epg_idx, epg_th, fc2_idx, fc2_th,
            p3l_idx, p3r_idx, p2_idx, gl_idx, gr_idx, dna_l, dna_r,
            90.0, starts, n_seeds=4, fc2_peak_hz=220.0, closed_loop=True, clamp_hub=False,
            gain_glno_per_hz=10.0, max_glno_hz=180.0, cue_ms=200.0, cl_ms=2500.0, block_ms=25.0,
            params=params, device=device, seed=905,
        )
        print(f"  {time.time()-ts:.1f}s | FC2_OFF |err|={ctrl_off['final_abs_err_all_mean_deg']:.1f}° | OPEN |err|={ctrl_open['final_abs_err_all_mean_deg']:.1f}° | RAW |err|={ctrl_raw['final_abs_err_all_mean_deg']:.1f}°")

        save_json_finite({
            "part_a_closed_loop_goal90": cl_g90,
            "part_a_closed_loop_goal0": cl_g0,
            "part_a_ctrl_fc2_off_goal90": ctrl_off,
            "part_a_ctrl_open_loop_goal90": ctrl_open,
            "part_a_ctrl_unclamped_raw_goal90": ctrl_raw,
        }, ckpt_path)
        del conn
        torch.cuda.empty_cache()

    print("[Part B] Sugar KC->MBON Memory + LPLC2/LC4 Shadow Conflict + MBON->FB Bridges (B=16)...")
    br = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["task_a_bridge_atlas"]["flywire_v783"]["A1_mbon_to_fb_fc2_hdeltab_pfl3"]
    br_rosters = {k: [int(x["idx"]) for x in vals] for k, vals in br["bridge_neuron_rosters"].items()}
    fc_mbons = {k: [int(x["idx"]) for x in vals] for k, vals in br["focal_mbon_rosters"].items()}
    ts = time.time()
    part_b = _run_part_b_conflict(epg_idx, epg_th, fc2_idx, fc2_th, br_rosters, fc_mbons, device)
    print(
        f"  {time.time()-ts:.1f}s | DNp04={part_b['escape_during_shadow_1000_1500ms']['DNp04_L']['shadow_mean_hz']:.2f} vs {part_b['escape_during_shadow_1000_1500ms']['DNp04_L']['noshadow_mean_hz']:.2f} Hz | "
        f"PostR={part_b['post_shadow_epg_recovery_1500_2200ms']['shadow_R_mean']:.3f} | "
        f"val_p={part_b['sugar_odor_recall_2200_2700ms']['stats_valence_ppl1_minus_pam']['p']:.3f}"
    )

    st_vs_off = welch_or_exact(np.array([x for x in cl_g90["final_abs_err_per_lane_deg"] if x is not None]), np.array([x for x in ctrl_off["final_abs_err_per_lane_deg"] if x is not None]))
    st_vs_open = welch_or_exact(np.array([x for x in cl_g90["final_abs_err_per_lane_deg"] if x is not None]), np.array([x for x in ctrl_open["final_abs_err_per_lane_deg"] if x is not None]))

    align_pass = cl_g90["final_abs_err_all_mean_deg"] < 25.0 and st_vs_off["p"] < 0.01 and st_vs_open["p"] < 0.01
    conflict_pass = (
        part_b["escape_during_shadow_1000_1500ms"]["DNp04_L"]["shadow_mean_hz"] > part_b["escape_during_shadow_1000_1500ms"]["DNp04_L"]["noshadow_mean_hz"]
        and part_b["post_shadow_epg_recovery_1500_2200ms"]["shadow_R_mean"] >= 0.40
        and part_b["sugar_odor_recall_2200_2700ms"]["stats_valence_ppl1_minus_pam"]["p"] > 0.05
    )

    wall = time.time() - t0
    out = {
        "experiment": "exp_a6_03_cx_closed_loop_navigation",
        "connectome": "FlyWire_v783",
        "n_neurons": 138639,
        "w_csr_modified": False,
        "clamped_hub_cells": HUB_CLAMP_IDX,
        "steering_loop": "PFL3(R-L) -> GLNO_L/R -> PEN_a -> EPG -> PFL3 (gain=10.0, cap=180 Hz)",
        "wall_sec": round(wall, 2),
        "part_a_closed_loop_goal90": cl_g90,
        "part_a_closed_loop_goal0": cl_g0,
        "part_a_ctrl_fc2_off_goal90": ctrl_off,
        "part_a_ctrl_open_loop_goal90": ctrl_open,
        "part_a_ctrl_unclamped_raw_goal90": ctrl_raw,
        "part_a_stats_g90_vs_fc2_off": st_vs_off,
        "part_a_stats_g90_vs_open_loop": st_vs_open,
        "part_b_conflict_and_memory": part_b,
        "gate_G_6_3": {
            "alignment_pass": bool(align_pass),
            "conflict_safety_pass": bool(conflict_pass),
            "G_6_3_pass": bool(align_pass and conflict_pass),
        },
    }
    out_path = RESULTS_ARC6 / "exp_a6_03_cx_closed_loop_navigation.json"
    save_json_finite(out, out_path)
    if ckpt_path.is_file():
        ckpt_path.unlink()
    print(f"\n[Arc 6 Stage 3 COMPLETE] wall={wall:.1f}s | G_6_3={out['gate_G_6_3']} | saved={out_path}")


if __name__ == "__main__":
    main()
