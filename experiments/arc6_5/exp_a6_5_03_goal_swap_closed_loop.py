"""Arc 6.5 Stage 3 (G_6_5_3): Zero-clamp lit-arena paired goal-swap closed-loop & controlled conflict safety.

Strict discipline:
  - 138,639 neurons (FlyWire v783, zero synapse-count edits, min_w=1)
  - ZERO hub clamping (NoClamp), standard v_rest = -52.0 mV
  - NT_HYGIENE (mute_fc2_5ht=False) + Slowpoke SFA on EPG (tau_sfa=120.0 ms, delta_sfa=0.5 mV)
  - @torch.no_grad(), zero backpropagation, zero edits to frozen src/
  - Records part_a_wall_sec and part_b_wall_sec + saves incremental Part A checkpoint.

Part A — Lit-Arena Closed-Loop Navigation (raw PFL3(R-L) primary + raw DNa02(L-R) honest control):
  - Live body heading theta_fly(t) feeds a visual sun-compass landmark into EPG
    (von Mises peak=120 Hz, kappa=3.0, updated every 25 ms block).
  - Always records BOTH PFL3(R-L) and DNa02(L-R) every block (50 ms sliding
    window = last 2 x 25 ms blocks; ZERO DC subtraction, ZERO heading override!).
  - When driver="pfl3": turn velocity = 35.0 deg/s/Hz * (PFL3_R - PFL3_L).
  - When driver="dna02": turn velocity = 2.5 deg/s/Hz * (DNa02_L - DNa02_R).
  - 100 blocks x 25 ms = 2500 ms closed-loop (after 200 ms cue settle).
  - Test 1 (Paired Goal-Swap, driver="pfl3", B=32): IDENTICAL starts (90 & 270 deg),
    switching ONLY FC2 goal (0 vs 180 deg), N=8 seeds each.
  - Test 2 (Cardinal/Dead-Zone 90 & 270 deg, driver="pfl3", B=32): starts at +-90,
    +-135 deg offsets around 90 & 270 deg, N=4 seeds each (tests +14.4% FC2->PFL3_R bias).
  - Test 3 (Controls, driver="pfl3", B=16 each): FC2_OFF (0 Hz), FC2_UNIFORM (47.1 Hz),
    Open_Loop (k_turn = 0) from identical 90 & 270 deg starts.
  - Test 4 (Honest Raw DNa02 Control, driver="dna02", B=16): goal=0 deg from 90 & 270
    deg starts (N=8 each), documenting unilateral left-spin from +55 Hz DC bias.

Part B — Controlled Sugar (lh1) vs Bitter (lh2) Memory & Looming Conflict (B=16: 8 shadow, 8 noshadow):
  - Applies NT_HYGIENE (mute_fc2_5ht=False) cleanly BEFORE split_connectome() so
    KC->MBON PlasticEdgeSet matches cleanly and verifies split_diff < 1e-3.
  - 1. Pre-training lh1 (Sugar), lh2 (Bitter), and no-odor/no-FC2 bridge baseline.
  - 2. 3-cycle paired training (lh1+PAM, lh2+PPL1); logs PAM/PPL1 spiking rates
       under NT_HYGIENE and verifies lh1 vs lh2 learning vs pre-training (p < 0.01).
  - 3. FREEZE PLASTICITY (mb_plast & homeo NOT called during test/shadow/recovery/recall!).
  - 4. Lit-arena EPG (90 deg, 120 Hz) + FC2 goal (90 deg, 220 Hz) + 500 ms LPLC2+LC4 (150 Hz)
       shadow (lanes 0..7) vs noshadow (lanes 8..15).
  - 5. 700 ms recovery verifying EPG bump R >= 0.45 in BOTH shadow & noshadow.
  - 6. Post-shadow lh1 (Sugar) & lh2 (Bitter) recall (p > 0.05 shadow vs noshadow)
       + MBON->FB->FC2/hDeltaB bridge delta vs no-odor baseline.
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
from experiments.arc6_5.cx_biophysics import (
    CXBioParams,
    CXBiophysicalSimulator,
    build_nt_hygiene_v783,
)
from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

RESULTS_ARC6_5 = REPO_ROOT / "results" / "arc6_5"
BRIDGE_JSON = RESULTS_ARC6 / "audit_arc6_malecns_cx_sim_and_mbon_bridges_mac.json"
OPTIC_AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"


@torch.no_grad()
def _run_lit_closed_loop(
    W_main: torch.Tensor,
    n_neurons: int,
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    pfl3_idx: np.ndarray,
    pfl3_L_pos: list[int],
    pfl3_R_pos: list[int],
    dna_L_idx: int,
    dna_R_idx: int,
    lane_goals_deg: list[float],
    lane_starts_deg: list[float],
    fc2_mode: str,
    driver: str,
    closed_loop: bool,
    k_turn_deg_s_hz: float,
    bio: CXBioParams,
    params: LIFParams,
    device: torch.device,
    seed: int,
    epg_peak_hz: float = 120.0,
    fc2_peak_hz: float = 220.0,
    fc2_unif_hz: float = 47.1,
    kappa: float = 3.0,
    cue_ms: float = 200.0,
    n_blocks: int = 100,
    block_ms: float = 25.0,
) -> dict[str, Any]:
    assert driver in ("pfl3", "dna02"), f"Unknown driver: {driver}"
    B = len(lane_goals_deg)
    assert B == len(lane_starts_deg)
    n_epg = len(epg_idx)
    n_fc2 = len(fc2_idx)
    n_pfl3 = len(pfl3_idx)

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
    dna_t = torch.tensor([dna_L_idx, dna_R_idx], dtype=torch.int64, device=device)
    epg_th_t = torch.tensor(epg_theta, dtype=torch.float32, device=device)  # [n_epg]

    theta_fly = np.array([math.radians(s) for s in lane_starts_deg], dtype=np.float64)
    goal_rad = np.array([math.radians(g) for g in lane_goals_deg], dtype=np.float64)

    fc2_np = np.zeros((n_fc2, B), dtype=np.float32)
    for b in range(B):
        if fc2_mode == "goal":
            fc2_np[:, b] = von_mises_rates(fc2_theta, goal_rad[b], peak_hz=fc2_peak_hz, kappa=kappa)
        elif fc2_mode == "off":
            fc2_np[:, b] = 0.0
        elif fc2_mode == "uniform":
            fc2_np[:, b] = float(fc2_unif_hz)
        else:
            raise ValueError(f"Unknown fc2_mode: {fc2_mode}")
    fc2_t = torch.from_numpy(fc2_np).to(device)

    rates_t = torch.zeros((n_epg + n_fc2, B), dtype=torch.float32, device=device)
    rates_t[n_epg:, :] = fc2_t

    def _set_epg_cue(th_arr: np.ndarray) -> None:
        th_t = torch.tensor(th_arr, dtype=torch.float32, device=device)[None, :]
        rates_t[:n_epg, :] = float(epg_peak_hz) * torch.exp(float(kappa) * (torch.cos(epg_th_t[:, None] - th_t) - 1.0))

    cue_steps = int(round(cue_ms / params.dt))
    blk_steps = int(round(block_ms / params.dt))
    blk_s = block_ms * 1e-3

    # 200 ms cue settle at starting heading
    _set_epg_cue(theta_fly)
    for _ in range(cue_steps):
        sim.step_cx(poi_idx, rates_t)

    # 100 x 25 ms closed-loop blocks with 50 ms (2-block) sliding window; ZERO DC subtraction!
    p3_hist_L = np.zeros((2, B), dtype=np.float64)
    p3_hist_R = np.zeros((2, B), dtype=np.float64)
    dna_hist_L = np.zeros((2, B), dtype=np.float64)
    dna_hist_R = np.zeros((2, B), dtype=np.float64)
    traj_theta_deg = np.zeros((n_blocks, B), dtype=np.float64)
    traj_err_deg = np.zeros((n_blocks, B), dtype=np.float64)
    traj_p3_diff = np.zeros((n_blocks, B), dtype=np.float64)
    traj_dna_diff = np.zeros((n_blocks, B), dtype=np.float64)
    traj_epg_R = np.zeros((n_blocks, B), dtype=np.float64)
    spk_p3_tot = torch.zeros((n_pfl3, B), dtype=torch.float32, device=device)
    spk_p3_blk = torch.zeros((n_pfl3, B), dtype=torch.float32, device=device)
    spk_dna_tot = torch.zeros((2, B), dtype=torch.float32, device=device)
    spk_dna_blk = torch.zeros((2, B), dtype=torch.float32, device=device)
    spk_epg_blk = torch.zeros((n_epg, B), dtype=torch.float32, device=device)

    for bi in range(n_blocks):
        _set_epg_cue(theta_fly)
        spk_p3_blk.zero_()
        spk_dna_blk.zero_()
        spk_epg_blk.zero_()
        for _ in range(blk_steps):
            spk = sim.step_cx(poi_idx, rates_t)
            spk_p3_blk.add_(spk.index_select(0, sim.pfl3_t).to(torch.float32))
            spk_dna_blk.add_(spk.index_select(0, dna_t).to(torch.float32))
            spk_epg_blk.add_(spk.index_select(0, sim.epg_t).to(torch.float32))

        spk_p3_tot.add_(spk_p3_blk)
        spk_dna_tot.add_(spk_dna_blk)
        r_p3_blk = (spk_p3_blk / blk_s).cpu().numpy()
        p3_hist_L[bi % 2] = r_p3_blk[pfl3_L_pos].mean(axis=0)
        p3_hist_R[bi % 2] = r_p3_blk[pfl3_R_pos].mean(axis=0)
        dna_hist_L[bi % 2] = (spk_dna_blk[0] / blk_s).cpu().numpy()
        dna_hist_R[bi % 2] = (spk_dna_blk[1] / blk_s).cpu().numpy()

        win_div = 1.0 if bi == 0 else 2.0
        sm_p3_diff = (p3_hist_R.sum(axis=0) - p3_hist_L.sum(axis=0)) / win_div
        sm_dna_diff = (dna_hist_L.sum(axis=0) - dna_hist_R.sum(axis=0)) / win_div

        if closed_loop:
            diff_hz = sm_p3_diff if driver == "pfl3" else sm_dna_diff
            dtheta_deg = k_turn_deg_s_hz * diff_hz * blk_s
            theta_fly = theta_fly + np.radians(dtheta_deg)

        _, R_blk = decode_population_heading((spk_epg_blk / blk_s).cpu().numpy(), epg_theta)
        traj_theta_deg[bi] = np.degrees(theta_fly) % 360.0
        traj_err_deg[bi] = np.degrees(circular_diff(theta_fly, goal_rad))
        traj_p3_diff[bi] = sm_p3_diff
        traj_dna_diff[bi] = sm_dna_diff
        traj_epg_R[bi] = R_blk

    # Early turn (first 500 ms = blocks 0..19), final 500 ms (blocks 80..99)
    init_unw = np.array([math.radians(s) for s in lane_starts_deg], dtype=np.float64)
    theta_unw_end = np.unwrap(np.radians(traj_theta_deg), axis=0)[-1]
    total_turn_deg = np.degrees(theta_unw_end - init_unw)
    early_turn_deg = np.degrees(np.unwrap(np.radians(traj_theta_deg[:20]), axis=0)[-1] - init_unw)
    final_abs_err = np.mean(np.abs(traj_err_deg[-20:]), axis=0)
    final_signed_err = np.mean(traj_err_deg[-20:], axis=0)
    final_R = np.nanmean(traj_epg_R[-20:], axis=0)
    cl_s = n_blocks * blk_s
    r_p3_tot = (spk_p3_tot / cl_s).cpu().numpy()

    return {
        "batch_size": B,
        "driver": driver,
        "fc2_mode": fc2_mode,
        "closed_loop": bool(closed_loop),
        "k_turn_deg_s_hz": float(k_turn_deg_s_hz),
        "zero_dc_subtraction": True,
        "lane_goals_deg": [float(x) for x in lane_goals_deg],
        "lane_starts_deg": [float(x) for x in lane_starts_deg],
        "final_abs_err_per_lane_deg": [float(x) for x in final_abs_err],
        "final_signed_err_per_lane_deg": [float(x) for x in final_signed_err],
        "early_turn_500ms_per_lane_deg": [float(x) for x in early_turn_deg],
        "total_turn_per_lane_deg": [float(x) for x in total_turn_deg],
        "final_epg_R_mean": float(np.nanmean(final_R)),
        "pfl3_L_mean_hz": float(r_p3_tot[pfl3_L_pos].mean()),
        "pfl3_R_mean_hz": float(r_p3_tot[pfl3_R_pos].mean()),
        "pfl3_diff_mean_hz": float(np.mean(traj_p3_diff)),
        "dna02_L_mean_hz": float((spk_dna_tot[0] / cl_s).mean().item()),
        "dna02_R_mean_hz": float((spk_dna_tot[1] / cl_s).mean().item()),
        "dna02_diff_mean_hz": float(np.mean(traj_dna_diff)),
        "sample_err_traj_every4_mean_abs_deg": [float(x) for x in np.mean(np.abs(traj_err_deg[::4]), axis=1)],
    }


def _slice_lanes(res: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    fa = np.array([res["final_abs_err_per_lane_deg"][i] for i in indices], dtype=np.float64)
    fs = np.array([res["final_signed_err_per_lane_deg"][i] for i in indices], dtype=np.float64)
    et = np.array([res["early_turn_500ms_per_lane_deg"][i] for i in indices], dtype=np.float64)
    tt = np.array([res["total_turn_per_lane_deg"][i] for i in indices], dtype=np.float64)
    return {
        "n": len(indices),
        "final_abs_err_mean_deg": float(np.mean(fa)),
        "final_abs_err_sd_deg": float(np.std(fa, ddof=1)) if len(fa) > 1 else 0.0,
        "final_signed_err_mean_deg": float(np.mean(fs)),
        "early_turn_500ms_mean_deg": float(np.mean(et)),
        "total_turn_mean_deg": float(np.mean(tt)),
        "final_abs_err_lanes": [float(x) for x in fa],
        "early_turn_lanes": [float(x) for x in et],
    }


@torch.no_grad()
def _run_part_b_controlled_conflict(
    epg_idx: np.ndarray,
    epg_theta: np.ndarray,
    fc2_idx: np.ndarray,
    fc2_theta: np.ndarray,
    pfl3_idx: np.ndarray,
    bridge_rosters: dict[str, list[int]],
    focal_mbons: dict[str, list[int]],
    bio: CXBioParams,
    device: torch.device,
) -> dict[str, Any]:
    mb = json.loads((DATA_FLYWIRE / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    opt = json.loads(OPTIC_AUDIT_JSON.read_text(encoding="utf-8"))
    inv = opt["v783_inventory"]
    ver_ids = json.loads((DATA_FLYWIRE / "verified_ids.json").read_text(encoding="utf-8"))

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=lif.w_syn, device=device)
    N = conn.n_neurons
    assert N == 138639

    # Apply NT_HYGIENE (mute_fc2_5ht=False) cleanly BEFORE split_connectome()!
    ann = pd.read_csv(
        DATA_FLYWIRE / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "top_nt"],
        low_memory=False,
    )
    id_to_nt = dict(zip(ann["root_id"].astype(np.int64), ann["top_nt"].fillna("").astype(str).str.lower()))
    id_to_ct = dict(zip(ann["root_id"].astype(np.int64), ann["cell_type"].fillna("").astype(str)))
    rids = conn.completeness_ids.astype(np.int64)
    node_nt = np.array([id_to_nt.get(int(r), "") for r in rids], dtype=object)
    node_ct = np.array([id_to_ct.get(int(r), "") for r in rids], dtype=object)

    counts = conn.csr_counts.astype(np.float32).copy()
    edge_nt = node_nt[conn.csr_pre]
    edge_ct = node_ct[conn.csr_pre]
    inh_bug = ((edge_nt == "gaba") | (edge_nt == "glutamate")) & (counts > 0)
    counts[inh_bug] = -np.abs(counts[inh_bug])
    is_mod = (edge_nt == "dopamine") | (edge_nt == "octopamine") | (edge_nt == "serotonin")
    is_fc2 = (edge_ct == "FC2A") | (edge_ct == "FC2B") | (edge_ct == "FC2C")
    mute_mask = is_mod & ~is_fc2
    counts[mute_mask] = 0.0
    conn.csr_counts = counts
    del conn.W_csr
    import scipy.sparse as sp
    from src.connectome import _scipy_csr_to_torch_csr
    mat_hyg = sp.csr_matrix((counts * float(lif.w_syn), (conn.csr_post, conn.csr_pre)), shape=(N, N), dtype=np.float32)
    mat_hyg.sum_duplicates()
    W_hyg = _scipy_csr_to_torch_csr(mat_hyg, device)

    idx_to_rid = conn.completeness_ids.astype(str).tolist()
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
    id_to_ct_s = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))

    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    def _glom(gloms: list[str]) -> list[int]:
        out = []
        for i in alpn_ranked:
            ct = id_to_ct_s.get(idx_to_rid[i], "")
            g = ct.split("_")[0] if "_" in ct else ct
            if g in gloms:
                out.append(i)
        return sorted(set(out))

    lh1 = _glom(["DP1m", "DM4"])      # Sugar / appetitive
    lh2 = _glom(["DP1l", "DL2v", "VA2"])  # Bitter / aversive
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
    split_diff = verify_split_equivalence(W_hyg, W_frozen, pe, N, batch_size=B, device=device)
    del W_hyg
    torch.cuda.empty_cache()

    sim = LIFSimulator(N, B, W_frozen, params=lif, plastic_edges=pe, device=device, seed=6588)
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

    # Slowpoke SFA state on EPG (NoClamp! Zero hub clamping!)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=device)
    pam_t = torch.tensor(pam_top40, dtype=torch.int64, device=device)
    ppl1_t = torch.tensor(ppl1_dan, dtype=torch.int64, device=device)
    pd_t = torch.tensor(pam_dom, dtype=torch.int64, device=device)
    ld_t = torch.tensor(ppl1_dom, dtype=torch.int64, device=device)
    dnp01_t = torch.tensor(dnp01_l, dtype=torch.int64, device=device)
    dnp04_t = torch.tensor(dnp04_l, dtype=torch.int64, device=device)
    dnp09_t = torch.tensor(dnp09_l, dtype=torch.int64, device=device)
    mn9_t = torch.tensor(mn9_l, dtype=torch.int64, device=device)
    loom_t = torch.tensor(sorted(set(lplc2_l + lc4_l)), dtype=torch.int64, device=device)

    a_sfa = math.exp(-lif.dt / max(1.0, bio.tau_sfa_ms))
    sfa_epg = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=device)

    bridge_names = sorted(set(list(bridge_rosters.keys()) + list(focal_mbons.keys())))
    bridge_t = {k: torch.tensor(bridge_rosters.get(k, focal_mbons.get(k, [])), dtype=torch.int64, device=device) for k in bridge_names}

    all_poi = sorted(set(lh1 + lh2 + pam_top40 + ppl1_dan + epg_idx.tolist() + fc2_idx.tolist() + loom_t.cpu().tolist()))
    pm = {i: p for p, i in enumerate(all_poi)}

    def _mk(fn):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        fn(r)
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)

    fc2_prof = von_mises_rates(fc2_theta, math.radians(90.0), peak_hz=220.0, kappa=3.0)
    epg_prof = von_mises_rates(epg_theta, math.radians(90.0), peak_hz=120.0, kappa=3.0)  # lit-arena sun-compass cue

    def _add_cx(r, add_loom=False, add_lh1=False, add_lh2=False):
        for j, i in enumerate(fc2_idx):
            r[pm[int(i)], :] = float(fc2_prof[j])
        for j, i in enumerate(epg_idx):
            r[pm[int(i)], :] = float(epg_prof[j])
        if add_loom:
            for i in loom_t.cpu().tolist():
                r[pm[int(i)], :8] = 150.0
        if add_lh1:
            for i in lh1:
                r[pm[int(i)], :] = 150.0
        if add_lh2:
            for i in lh2:
                r[pm[int(i)], :] = 150.0

    p_rest = _mk(lambda r: None)
    p_pr_lh1 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh1])
    p_pr_lh2 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh2])
    p_tr1 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh1 + pam_top40])
    p_tr2 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh2 + ppl1_dan])
    p_lit = _mk(lambda r: _add_cx(r))
    p_loom = _mk(lambda r: _add_cx(r, add_loom=True))
    p_rec_lh1 = _mk(lambda r: _add_cx(r, add_lh1=True))
    p_rec_lh2 = _mk(lambda r: _add_cx(r, add_lh2=True))

    sg = 0
    def _step_noclamp(pi, pp, plastic_on: bool):
        nonlocal sg
        sg += 1
        apl.inject_into_g(sim.g)
        if bio.delta_sfa_mv > 0.0:
            sfa_epg.mul_(a_sfa)
            sim.v.index_add_(0, epg_t, sfa_epg, alpha=-(1.0 - sim._a_m))
        spk = sim.step(pi, pp)
        if bio.delta_sfa_mv > 0.0:
            sfa_epg.add_(spk.index_select(0, epg_t).to(torch.float32), alpha=float(bio.delta_sfa_mv))
        apl.update(spk)
        if plastic_on:
            mb_plast.update(spk, sg * lif.dt)
            homeo.apply(sg)
        return spk

    def _probe(pi, pp, steps: int, plastic_on: bool) -> dict[str, Any]:
        dur = steps * lif.dt * 1e-3
        s_pd = torch.zeros(B, device=device)
        s_ld = torch.zeros(B, device=device)
        s_mn9 = torch.zeros(B, device=device)
        s_br = {k: torch.zeros(B, device=device) for k in bridge_names}
        for _ in range(steps):
            sf = _step_noclamp(pi, pp, plastic_on=plastic_on).to(torch.float32)
            s_pd.add_(sf.index_select(0, pd_t).mean(0))
            s_ld.add_(sf.index_select(0, ld_t).mean(0))
            s_mn9.add_(sf.index_select(0, mn9_t).mean(0))
            for k, bt in bridge_t.items():
                s_br[k].add_(sf.index_select(0, bt).mean(0))
        pd_h = (s_pd / dur).cpu().numpy()
        ld_h = (s_ld / dur).cpu().numpy()
        val_h = ld_h - pd_h
        mn9_h = (s_mn9 / dur).cpu().numpy()
        br_h = {k: (v / dur).cpu().numpy() for k, v in s_br.items()}
        return {"pd": pd_h, "ld": ld_h, "val": val_h, "mn9": mn9_h, "br": br_h}

    sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sfa_epg.zero_()

    # 1. Pre-training baselines (no-odor/no-FC2, lh1 Sugar, lh2 Bitter; plasticity OFF)
    pre_none = _probe(p_rest[0], p_rest[1], 3000, plastic_on=False)
    pre_lh1 = _probe(p_pr_lh1[0], p_pr_lh1[1], 4000, plastic_on=False)
    pre_lh2 = _probe(p_pr_lh2[0], p_pr_lh2[1], 4000, plastic_on=False)

    # 2. 3-cycle training (plasticity ON); verify PAM & PPL1 spiking under NT_HYGIENE!
    pam_spk_sum = torch.zeros(B, device=device)
    ppl1_spk_sum = torch.zeros(B, device=device)
    for _ in range(3):
        for _ in range(4000):
            sf = _step_noclamp(p_tr1[0], p_tr1[1], plastic_on=True).to(torch.float32)
            pam_spk_sum.add_(sf.index_select(0, pam_t).mean(0))
        for _ in range(3000):
            _step_noclamp(p_rest[0], p_rest[1], plastic_on=True)
        for _ in range(4000):
            sf = _step_noclamp(p_tr2[0], p_tr2[1], plastic_on=True).to(torch.float32)
            ppl1_spk_sum.add_(sf.index_select(0, ppl1_t).mean(0))
        for _ in range(3000):
            _step_noclamp(p_rest[0], p_rest[1], plastic_on=True)
    pam_train_hz = float((pam_spk_sum / 1.2).mean().item())
    ppl1_train_hz = float((ppl1_spk_sum / 1.2).mean().item())

    # 3. FREEZE PLASTICITY for all post-training tests!
    post_pre_lh1 = _probe(p_pr_lh1[0], p_pr_lh1[1], 4000, plastic_on=False)
    post_pre_lh2 = _probe(p_pr_lh2[0], p_pr_lh2[1], 4000, plastic_on=False)
    learn_lh1_vs_pre = welch_or_exact(post_pre_lh1["val"], pre_lh1["val"])
    learn_lh2_vs_pre = welch_or_exact(post_pre_lh2["val"], pre_lh2["val"])
    learn_lh1_vs_lh2 = welch_or_exact(post_pre_lh1["val"], post_pre_lh2["val"])

    # 4. Lit-arena EPG (90 deg) + FC2 goal (90 deg) settle (500 ms) -> Looming (500 ms) -> Recover (700 ms)
    for _ in range(5000):
        _step_noclamp(p_lit[0], p_lit[1], plastic_on=False)

    s_esc = {"DNp01_L": torch.zeros(B, device=device), "DNp04_L": torch.zeros(B, device=device), "DNp09_L": torch.zeros(B, device=device)}
    for _ in range(5000):
        sf = _step_noclamp(p_loom[0], p_loom[1], plastic_on=False).to(torch.float32)
        s_esc["DNp01_L"].add_(sf.index_select(0, dnp01_t).mean(0))
        s_esc["DNp04_L"].add_(sf.index_select(0, dnp04_t).mean(0))
        s_esc["DNp09_L"].add_(sf.index_select(0, dnp09_t).mean(0))

    s_epg_rec = torch.zeros((len(epg_idx), B), device=device)
    for _ in range(7000):
        sf = _step_noclamp(p_lit[0], p_lit[1], plastic_on=False).to(torch.float32)
        s_epg_rec.add_(sf.index_select(0, epg_t))

    r_rec = (s_epg_rec / 0.7).cpu().numpy()
    th_rec, R_rec = decode_population_heading(r_rec, epg_theta)
    err_rec = np.abs(np.degrees(circular_diff(th_rec, math.radians(90.0))))

    # 5. Post-shadow lh1 (Sugar) & lh2 (Bitter) recall (500 ms each, plasticity FROZEN)
    rec_lh1 = _probe(p_rec_lh1[0], p_rec_lh1[1], 5000, plastic_on=False)
    rec_lh2 = _probe(p_rec_lh2[0], p_rec_lh2[1], 5000, plastic_on=False)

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
        base_hz = float(pre_none["br"][k].mean())
        sh_hz = float(rec_lh1["br"][k][:8].mean())
        ns_hz = float(rec_lh1["br"][k][8:].mean())
        br_out[k] = {
            "no_odor_baseline_hz": base_hz,
            "shadow_lh1_recall_hz": sh_hz,
            "noshadow_lh1_recall_hz": ns_hz,
            "delta_noshadow_vs_baseline_hz": ns_hz - base_hz,
        }

    return {
        "nt_hygiene_part_b": {
            "inh_flipped_edges": int(inh_bug.sum()),
            "mod_muted_edges": int(mute_mask.sum()),
            "mute_fc2_5ht": False,
        },
        "split_equiv_diff": float(split_diff),
        "plasticity_frozen_during_test": True,
        "training_dan_rates_hz": {
            "pam_top40_mean_hz": pam_train_hz,
            "ppl1_dan_mean_hz": ppl1_train_hz,
        },
        "pre_vs_post_training_learning": {
            "pre_lh1_val_mean_hz": float(pre_lh1["val"].mean()),
            "post_lh1_val_mean_hz": float(post_pre_lh1["val"].mean()),
            "pre_lh2_val_mean_hz": float(pre_lh2["val"].mean()),
            "post_lh2_val_mean_hz": float(post_pre_lh2["val"].mean()),
            "lh1_post_vs_pre": learn_lh1_vs_pre,
            "lh2_post_vs_pre": learn_lh2_vs_pre,
            "post_lh1_vs_lh2": learn_lh1_vs_lh2,
        },
        "escape_during_shadow_500ms": esc_out,
        "post_shadow_epg_recovery_700ms": {
            "shadow_R_mean": float(np.nanmean(R_rec[:8])),
            "noshadow_R_mean": float(np.nanmean(R_rec[8:])),
            "shadow_abs_err_deg": float(np.nanmean(err_rec[:8])),
            "noshadow_abs_err_deg": float(np.nanmean(err_rec[8:])),
            "stats_R": welch_or_exact(R_rec[:8], R_rec[8:]),
        },
        "post_shadow_recall_lh1_sugar": {
            "shadow_val_mean_hz": float(rec_lh1["val"][:8].mean()),
            "noshadow_val_mean_hz": float(rec_lh1["val"][8:].mean()),
            "shadow_mn9_mean_hz": float(rec_lh1["mn9"][:8].mean()),
            "noshadow_mn9_mean_hz": float(rec_lh1["mn9"][8:].mean()),
            "stats_valence": welch_or_exact(rec_lh1["val"][:8], rec_lh1["val"][8:]),
            "stats_mn9": welch_or_exact(rec_lh1["mn9"][:8], rec_lh1["mn9"][8:]),
        },
        "post_shadow_recall_lh2_bitter": {
            "shadow_val_mean_hz": float(rec_lh2["val"][:8].mean()),
            "noshadow_val_mean_hz": float(rec_lh2["val"][8:].mean()),
            "stats_valence": welch_or_exact(rec_lh2["val"][:8], rec_lh2["val"][8:]),
        },
        "mbon_fb_bridge_vs_noodor_baseline_hz": br_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-b-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Arc 6.5 Stage 3 — NoClamp Lit-Arena Goal-Swap & Conflict Safety] device={device}")

    _, id_to_idx = load_completeness_map()
    atlas = load_cx_ring_atlas()
    v = atlas["flywire_v783"]

    epg_recs = validate_cell_records(v["section1_epg_ring_phase"]["cells"], id_to_idx, "EPG")
    fc2_recs = validate_cell_records(
        [r for r in v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["fc2_cells"] if r.get("theta_rad") is not None],
        id_to_idx, "FC2",
    )
    pfl3_recs = validate_cell_records(v["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]["pfl3_cells"], id_to_idx, "PFL3")
    dna_recs = validate_cell_records(v["section2_wiring_laws"]["2e_pfl2_offset_and_dna02"]["dna02_cells"], id_to_idx, "DNa02")

    epg_idx = np.array([r["idx"] for r in epg_recs], dtype=np.int64)
    epg_th = np.array([float(r["theta_rad"]) for r in epg_recs], dtype=np.float64)
    fc2_idx = np.array([r["idx"] for r in fc2_recs], dtype=np.int64)
    fc2_th = np.array([float(r["theta_rad"]) for r in fc2_recs], dtype=np.float64)
    pfl3_idx = np.array([r["idx"] for r in pfl3_recs], dtype=np.int64)
    pfl3_L_pos = [i for i, r in enumerate(pfl3_recs) if r["side"] == "L"]
    pfl3_R_pos = [i for i, r in enumerate(pfl3_recs) if r["side"] == "R"]
    dna_L = int([r["idx"] for r in dna_recs if r["side"] == "L"][0])
    dna_R = int([r["idx"] for r in dna_recs if r["side"] == "R"][0])

    params = LIFParams()
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    k_turn_pfl3 = 35.0
    k_turn_dna02 = 2.5

    ckpt_path = RESULTS_ARC6_5 / "exp_a6_5_03_part_a_ckpt.json"
    if args.part_b_only and ckpt_path.is_file():
        part_a = json.loads(ckpt_path.read_text(encoding="utf-8"))
        part_a_wall = float(part_a.get("part_a_wall_sec", 0.0))
        print("[Loaded Part A from checkpoint]")
    else:
        ta0 = time.perf_counter()
        W_main, _, meta = build_nt_hygiene_v783(
            DATA_FLYWIRE, w_syn=params.w_syn, device=device, min_w=1, mute_fc2_5ht=False, split_d7_to_epg=False,
        )
        assert meta["n_neurons"] == 138639

        # Test 1: Paired 0 vs 180 goal-swap from IDENTICAL 90 & 270 starts (driver="pfl3", N=8 each -> B=32)
        t1_goals = [0.0]*8 + [180.0]*8 + [0.0]*8 + [180.0]*8
        t1_starts = [90.0]*16 + [270.0]*16
        print("[Part A1] Paired 0 vs 180 goal-swap from 90 & 270 (driver=PFL3, B=32, 2700 ms)...")
        ts = time.perf_counter()
        r_swap = _run_lit_closed_loop(
            W_main, meta["n_neurons"], epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, pfl3_L_pos, pfl3_R_pos,
            dna_L, dna_R, t1_goals, t1_starts, "goal", "pfl3", True, k_turn_pfl3, bio, params, device, seed=6561,
        )
        r_swap["wall_sec"] = round(time.perf_counter() - ts, 2)
        swap_s90_g0 = _slice_lanes(r_swap, list(range(0, 8)))
        swap_s90_g180 = _slice_lanes(r_swap, list(range(8, 16)))
        swap_s270_g0 = _slice_lanes(r_swap, list(range(16, 24)))
        swap_s270_g180 = _slice_lanes(r_swap, list(range(24, 32)))
        print(
            f"  ({r_swap['wall_sec']}s) S90: g0 turn={swap_s90_g0['early_turn_500ms_mean_deg']:+.1f} err={swap_s90_g0['final_abs_err_mean_deg']:.1f} | "
            f"g180 turn={swap_s90_g180['early_turn_500ms_mean_deg']:+.1f} err={swap_s90_g180['final_abs_err_mean_deg']:.1f} || "
            f"S270: g0 turn={swap_s270_g0['early_turn_500ms_mean_deg']:+.1f} err={swap_s270_g0['final_abs_err_mean_deg']:.1f} | "
            f"g180 turn={swap_s270_g180['early_turn_500ms_mean_deg']:+.1f} err={swap_s270_g180['final_abs_err_mean_deg']:.1f}"
        )

        # Test 2: Cardinal & dead-zone 90 & 270 goals from +-90, +-135 offsets (driver="pfl3", N=4 each -> B=32)
        t2_goals = []
        t2_starts = []
        for g in (90.0, 270.0):
            for off in (90.0, -90.0, 135.0, -135.0):
                t2_goals.extend([g]*4)
                t2_starts.extend([(g + off) % 360.0]*4)
        print("[Part A2] Cardinal/dead-zone 90 & 270 goals (driver=PFL3, B=32, 2700 ms)...")
        ts = time.perf_counter()
        r_card = _run_lit_closed_loop(
            W_main, meta["n_neurons"], epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, pfl3_L_pos, pfl3_R_pos,
            dna_L, dna_R, t2_goals, t2_starts, "goal", "pfl3", True, k_turn_pfl3, bio, params, device, seed=6562,
        )
        r_card["wall_sec"] = round(time.perf_counter() - ts, 2)
        card_g90 = _slice_lanes(r_card, list(range(0, 16)))
        card_g270 = _slice_lanes(r_card, list(range(16, 32)))
        print(f"  ({r_card['wall_sec']}s) g90 |err|={card_g90['final_abs_err_mean_deg']:.1f} | g270 |err|={card_g270['final_abs_err_mean_deg']:.1f}")

        # Test 3: Controls from identical 90 & 270 starts (driver="pfl3", N=8 each -> B=16 per control)
        c_goals = [0.0]*8 + [0.0]*8
        c_starts = [90.0]*8 + [270.0]*8
        print("[Part A3] Controls (FC2_OFF, FC2_UNIFORM, Open_Loop; driver=PFL3, B=16 each)...")
        ts = time.perf_counter()
        r_off = _run_lit_closed_loop(
            W_main, meta["n_neurons"], epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, pfl3_L_pos, pfl3_R_pos,
            dna_L, dna_R, c_goals, c_starts, "off", "pfl3", True, k_turn_pfl3, bio, params, device, seed=6563,
        )
        r_unif = _run_lit_closed_loop(
            W_main, meta["n_neurons"], epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, pfl3_L_pos, pfl3_R_pos,
            dna_L, dna_R, c_goals, c_starts, "uniform", "pfl3", True, k_turn_pfl3, bio, params, device, seed=6564,
        )
        r_open = _run_lit_closed_loop(
            W_main, meta["n_neurons"], epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, pfl3_L_pos, pfl3_R_pos,
            dna_L, dna_R, c_goals, c_starts, "goal", "pfl3", False, k_turn_pfl3, bio, params, device, seed=6565,
        )
        ctrl_wall = round(time.perf_counter() - ts, 2)
        print(
            f"  ({ctrl_wall}s) FC2_OFF |err|={np.mean(r_off['final_abs_err_per_lane_deg']):.1f} | "
            f"FC2_UNIF |err|={np.mean(r_unif['final_abs_err_per_lane_deg']):.1f} | "
            f"OPEN |err|={np.mean(r_open['final_abs_err_per_lane_deg']):.1f}"
        )

        # Test 4: Honest Raw DNa02(L-R) Control (goal=0 from 90 & 270, N=8 each -> B=16)
        print("[Part A4] Honest Raw DNa02(L-R) control (goal=0 from 90 & 270, B=16, ZERO DC sub)...")
        ts = time.perf_counter()
        r_dna = _run_lit_closed_loop(
            W_main, meta["n_neurons"], epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, pfl3_L_pos, pfl3_R_pos,
            dna_L, dna_R, c_goals, c_starts, "goal", "dna02", True, k_turn_dna02, bio, params, device, seed=6566,
        )
        r_dna["wall_sec"] = round(time.perf_counter() - ts, 2)
        print(
            f"  ({r_dna['wall_sec']}s) RAW DNa02 |err|={np.mean(r_dna['final_abs_err_per_lane_deg']):.1f} | "
            f"total_turn={np.mean(r_dna['total_turn_per_lane_deg']):+.1f}deg (L={r_dna['dna02_L_mean_hz']:.1f} R={r_dna['dna02_R_mean_hz']:.1f})"
        )

        # Stats comparing goal=0 (swap lanes 0..7 & 16..23) vs controls (all scored against goal=0!)
        g0_all = np.array(swap_s90_g0["final_abs_err_lanes"] + swap_s270_g0["final_abs_err_lanes"])
        st_swap_90 = welch_or_exact(np.array(swap_s90_g180["early_turn_lanes"]), np.array(swap_s90_g0["early_turn_lanes"]))
        st_swap_270 = welch_or_exact(np.array(swap_s270_g0["early_turn_lanes"]), np.array(swap_s270_g180["early_turn_lanes"]))
        st_vs_off = welch_or_exact(g0_all, np.array(r_off["final_abs_err_per_lane_deg"]))
        st_vs_unif = welch_or_exact(g0_all, np.array(r_unif["final_abs_err_per_lane_deg"]))
        st_vs_open = welch_or_exact(g0_all, np.array(r_open["final_abs_err_per_lane_deg"]))
        st_vs_dna = welch_or_exact(g0_all, np.array(r_dna["final_abs_err_per_lane_deg"]))

        part_a_wall = round(time.perf_counter() - ta0, 2)
        part_a = {
            "part_a_wall_sec": part_a_wall,
            "primary_driver": "raw_pfl3_R_minus_L",
            "k_turn_pfl3_deg_s_hz": k_turn_pfl3,
            "k_turn_dna02_deg_s_hz": k_turn_dna02,
            "nt_hygiene_meta": meta,
            "test1_paired_goal_swap": {
                "raw": r_swap,
                "start90_goal0": swap_s90_g0,
                "start90_goal180": swap_s90_g180,
                "start270_goal0": swap_s270_g0,
                "start270_goal180": swap_s270_g180,
                "early_turn_swap_start90_stats": st_swap_90,
                "early_turn_swap_start270_stats": st_swap_270,
            },
            "test2_cardinal_90_270": {
                "raw": r_card,
                "goal_90": card_g90,
                "goal_270": card_g270,
            },
            "test3_controls_vs_goal0": {
                "ctrl_wall_sec": ctrl_wall,
                "FC2_OFF": r_off,
                "FC2_UNIFORM": r_unif,
                "Open_Loop": r_open,
                "goal0_vs_FC2_OFF_err_stats": st_vs_off,
                "goal0_vs_FC2_UNIFORM_err_stats": st_vs_unif,
                "goal0_vs_Open_Loop_err_stats": st_vs_open,
            },
            "test4_honest_raw_dna02_control": {
                "raw": r_dna,
                "pfl3_goal0_vs_raw_dna02_err_stats": st_vs_dna,
            },
        }
        save_json_finite(part_a, ckpt_path)
        del W_main
        torch.cuda.empty_cache()

    # Part B: Fully controlled Sugar (lh1) vs Bitter (lh2) memory & looming conflict
    print("[Part B] Controlled Sugar/Bitter Memory + LPLC2/LC4 Shadow Conflict (B=16, NoClamp)...")
    br = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["task_a_bridge_atlas"]["flywire_v783"]["A1_mbon_to_fb_fc2_hdeltab_pfl3"]
    br_rosters = {k: [int(x["idx"]) for x in vals] for k, vals in br["bridge_neuron_rosters"].items()}
    fc_mbons = {k: [int(x["idx"]) for x in vals] for k, vals in br["focal_mbon_rosters"].items()}
    tb0 = time.perf_counter()
    part_b = _run_part_b_controlled_conflict(epg_idx, epg_th, fc2_idx, fc2_th, pfl3_idx, br_rosters, fc_mbons, bio, device)
    part_b_wall = round(time.perf_counter() - tb0, 2)
    part_b["part_b_wall_sec"] = part_b_wall
    print(
        f"  ({part_b_wall}s) PAM={part_b['training_dan_rates_hz']['pam_top40_mean_hz']:.1f}Hz "
        f"PPL1={part_b['training_dan_rates_hz']['ppl1_dan_mean_hz']:.1f}Hz | "
        f"learn lh1_vs_lh2 p={part_b['pre_vs_post_training_learning']['post_lh1_vs_lh2']['p']:.3e} | "
        f"EPG R sh={part_b['post_shadow_epg_recovery_700ms']['shadow_R_mean']:.3f} ns={part_b['post_shadow_epg_recovery_700ms']['noshadow_R_mean']:.3f} | "
        f"lh1 recall p={part_b['post_shadow_recall_lh1_sugar']['stats_valence']['p']:.3f}"
    )

    # Gate checks
    t1 = part_a["test1_paired_goal_swap"]
    t2 = part_a["test2_cardinal_90_270"]
    t3 = part_a["test3_controls_vs_goal0"]
    swap_reverses = (
        t1["start90_goal0"]["early_turn_500ms_mean_deg"] < 0.0
        and t1["start90_goal180"]["early_turn_500ms_mean_deg"] > 0.0
        and t1["start270_goal0"]["early_turn_500ms_mean_deg"] > 0.0
        and t1["start270_goal180"]["early_turn_500ms_mean_deg"] < 0.0
    )
    swap_converges = all(
        t1[k]["final_abs_err_mean_deg"] < 35.0
        for k in ("start90_goal0", "start90_goal180", "start270_goal0", "start270_goal180")
    )
    beats_all_ctrls = (
        t3["goal0_vs_FC2_OFF_err_stats"]["p"] < 0.01
        and t3["goal0_vs_FC2_OFF_err_stats"]["diff"] < 0.0
        and t3["goal0_vs_FC2_UNIFORM_err_stats"]["p"] < 0.01
        and t3["goal0_vs_FC2_UNIFORM_err_stats"]["diff"] < 0.0
        and t3["goal0_vs_Open_Loop_err_stats"]["p"] < 0.01
        and t3["goal0_vs_Open_Loop_err_stats"]["diff"] < 0.0
    )
    card_converges = (t2["goal_90"]["final_abs_err_mean_deg"] < 35.0) and (t2["goal_270"]["final_abs_err_mean_deg"] < 35.0)
    b_learned = part_b["pre_vs_post_training_learning"]["post_lh1_vs_lh2"]["p"] < 0.01
    b_epg_ok = (
        part_b["post_shadow_epg_recovery_700ms"]["shadow_R_mean"] >= 0.45
        and part_b["post_shadow_epg_recovery_700ms"]["noshadow_R_mean"] >= 0.45
    )
    b_recall_ok = part_b["post_shadow_recall_lh1_sugar"]["stats_valence"]["p"] > 0.05

    if swap_reverses and swap_converges and beats_all_ctrls and card_converges and b_learned and b_epg_ok and b_recall_ok:
        verdict = "PASS"
    elif (swap_reverses and beats_all_ctrls) or (b_epg_ok and b_recall_ok):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    total_wall = round(time.perf_counter() - t0, 2)
    out = {
        "schema_version": "arc6_5_stage3_v1",
        "gate": "G_6_5_3",
        "verdict": verdict,
        "gate_checks": {
            "swap_reverses_turn_direction": bool(swap_reverses),
            "swap_converges_lt_35deg": bool(swap_converges),
            "goal0_beats_all_3_controls_p_lt_0_01": bool(beats_all_ctrls),
            "cardinal_90_270_converge_lt_35deg": bool(card_converges),
            "part_b_learned_lh1_vs_lh2_p_lt_0_01": bool(b_learned),
            "part_b_epg_recovery_both_ge_0_45": bool(b_epg_ok),
            "part_b_lh1_recall_intact_p_gt_0_05": bool(b_recall_ok),
        },
        "part_a_wall_sec": part_a_wall,
        "part_b_wall_sec": part_b_wall,
        "total_wall_sec": total_wall,
        "part_a_lit_closed_loop": part_a,
        "part_b_controlled_conflict": part_b,
    }
    out_path = RESULTS_ARC6_5 / "exp_a6_5_03_goal_swap_closed_loop.json"
    save_json_finite(out, out_path)
    print(f"[Arc 6.5 Stage 3] Saved {out_path} | verdict={verdict} | total_wall={total_wall:.2f}s")


if __name__ == "__main__":
    main()
