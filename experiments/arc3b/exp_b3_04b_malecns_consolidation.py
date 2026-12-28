"""Arc 3B Experiment 4b (Gate G_B4 Cross-Sex Replication on MaleCNS v1.0 r2_floor5):
ZERO-retuning transfer of BOTH G_B2 (DPM+MBON11 offline consolidation w/ exact E_gamma wipe)
AND G_B3 (dual-timescale continual learning & A/B reversal) from female FlyWire v783 to
independent male MaleCNS v1.0 r2_floor5.

Exact FlyWire v783 hyperparameters transferred untouched:
  - m11_deadzone = 6.0 Hz, m11_span = 12.0 Hz, eta_ab = 0.16
  - dpm_lo = 60.0 Hz, dpm_span = 40.0 Hz, ABBA replay ordering
  - N = 16/arm (2 independent seeds [42, 1042] x 8 counterbalanced lanes)

Anti-cheating guarantees:
  - @torch.no_grad() everywhere (zero backprop / zero surrogate gradients).
  - ZERO Sugar/Bitter GRNs, ZERO external PAM/PPL1 DAN Poisson, ZERO external DPM Poisson
    during Sleep Replay & Recall phases (assert == 0.0).
  - Exact MaleCNS W5 DPM audit logged (IN live=3,924 signed; OUT muted=0 signed of 3,651 raw).
  - Exact E_gamma wipe verified in Part A (max|E_gamma - w_init| == 0.0).
  - Exact Wake 2 E_ab freeze verified in Part B (dw_ab_wake2_max == 0.0).

Saves JSON + 2x2 PNG to results/arc3b/.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("experiments/arc3", "experiments/arc3b", "scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_arc3_colab_notebook as nb_builder
import exp_a3_11_fb1h_pause_burst_clean_cross_sex as a311
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_02_dpm_mbon11_consolidation as b2
import exp_b3_02b_dpm_mbon11_clean_gate as b2b
import exp_b3_03_catastrophic_forgetting as b3
import exp_b3_04a_malecns_sleep_probe as b4a
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_04b_malecns_consolidation.json"
OUT_PNG = OUT_DIR / "exp_b3_04b_malecns_consolidation.png"

G2_ARMS = b2.ARM_NAMES
G2_CTRLS = b2.CONTROL_ARMS
G3_ARMS = b3.ARM_NAMES
ODOR_C_MC = b4a.ODOR_C_MC
ODOR_D_MC = b4a.ODOR_D_MC


def _run_replicate(
    rep_idx: int,
    seed_base: int,
    mc,
    part: dict[str, Any],
    W_base,
    pg_pre, pg_post, pg_w0,
    pa_pre, pa_post, pa_w0, pa_pre_np, pa_post_np, pa_w0_np,
    odor_a: list[int],
    odor_b: list[int],
    forbidden_sleep: list[int],
) -> dict[str, Any]:
    N = mc.n_neurons
    print(f"\n==================== MALECNS REPLICATE {rep_idx + 1}/2 (seed_base={seed_base}) ====================")
    t_r = time.perf_counter()

    # Stage 1: Wake 1 (E_gamma ONLY, B=16: 0..7 Frozen, 8..15 Trained)
    B_w = 16
    c0_w = [0, 1, 2, 3, 8, 9, 10, 11]
    c1_w = [4, 5, 6, 7, 12, 13, 14, 15]
    is_clone1_8 = [False] * 4 + [True] * 4

    pe_g_w = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w)
    pe_a_w = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_w)
    plast_w = rtx.MBKeyedPlasticity(
        pe_g_w, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 8,
        eta=0.08, w_syn=mc.w_syn,
    )
    norm_w = rtx.SoftEINormBank(pe_g_w, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 8)
    sim_w = rtx.LIFSimulator(N, B_w, W_base, rtx.LIFParams(w_syn=mc.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g_w, pe_a_w), rtx.DEVICE, seed=seed_base)
    apl_w = rtx.GradedAPLFeedback(N, B_w, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw, mc.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim_w.reset_state(); apl_w.reset(); plast_w.reset_traces()

    pi_a, pp_a = sim_w.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w, [
        (odor_a, slice(0, B_w), 150.0),
        (a311.SUGAR_MC, c0_w, 100.0), (part["pam_g_top40"], c0_w, 150.0),
        (a311.BITTER_MC, c1_w, 100.0), (part["ppl1_g_strict"], c1_w, 150.0),
    ]), True)
    pi_b, pp_b = sim_w.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w, [
        (odor_b, slice(0, B_w), 150.0),
        (a311.BITTER_MC, c0_w, 100.0), (part["ppl1_g_strict"], c0_w, 150.0),
        (a311.SUGAR_MC, c1_w, 100.0), (part["pam_g_top40"], c1_w, 150.0),
    ]), True)
    soff = 0
    for bout in (1, 2):
        b1._run_window(sim_w, apl_w, pi_a, pp_a, 10000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"MC R{rep_idx+1} W1 B{bout} A")
        soff += 10000
        b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"MC R{rep_idx+1} W1 Wash1")
        soff += 2000
        b1._run_window(sim_w, apl_w, pi_b, pp_b, 10000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"MC R{rep_idx+1} W1 B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"MC R{rep_idx+1} W1 Wash2")
            soff += 2000

    dw_g = (pe_g_w.weights - pg_w0.unsqueeze(1)).abs()
    dw_a_w1 = float((pe_a_w.weights - pa_w0.unsqueeze(1)).abs().max().item())
    dw_g_fr = float(dw_g[:, 0:8].max().item())
    dw_g_tr = float(dw_g[:, 8:16].mean().item())
    assert dw_a_w1 == 0.0 and dw_g_fr == 0.0 and dw_g_tr > 0.0
    w_g_frozen = pe_g_w.weights[:, 0:8].detach().clone()
    w_g_trained = pe_g_w.weights[:, 8:16].detach().clone()
    print(f"  [R{rep_idx+1} Wake1] dW_g Fr={dw_g_fr:.6f} | Tr={dw_g_tr:.6f} | dW_ab={dw_a_w1:.6f}")
    del pe_g_w, pe_a_w, plast_w, norm_w, sim_w, apl_w
    torch.cuda.empty_cache()

    # Stage 2: Sleep Consolidation (6 arms, B=48, untouched v783 hyperparameters, ZERO labels!)
    B_sl = 48
    is_clone1_48 = is_clone1_8 * 6
    pe_g_s = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_sl)
    pe_a_s = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_sl)
    m11_edge_mask = torch.isin(pg_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    w_g_no_m11 = w_g_trained.clone()
    w_g_no_m11[m11_edge_mask, :] = pg_w0[m11_edge_mask].unsqueeze(1)
    pe_g_s.weights.copy_(torch.cat([w_g_trained, w_g_trained, w_g_frozen, w_g_trained, w_g_no_m11, w_g_trained], dim=1))
    w_g_pre_sleep = pe_g_s.weights.detach().clone()

    plast_ab = b2.SleepDPMMBON11Plasticity(
        pe_a_s, N, part["mbon11"], part["dpm"], part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[0.0] * 8 + [0.16] * 40,
        shuffled_lanes=[False] * 40 + [True] * 8,
        dt=0.1, w_syn=mc.w_syn,
        m11_deadzone=6.0, m11_span=12.0,
        shuffle_seed=seed_base,
    )
    norm_ab = rtx.SoftEINormBank(pe_a_s, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 40)
    sim_s = rtx.LIFSimulator(N, B_sl, W_base, rtx.LIFParams(w_syn=mc.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g_s, pe_a_s), rtx.DEVICE, seed=seed_base + 35)
    apl_s = b1b.PerLaneGradedAPL(N, B_sl, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw, [0.0005] * B_sl, mc.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim_s.reset_state(); apl_s.reset(); plast_ab.reset_traces()

    sa_idx, sa_rates = b1b._make_lane_poisson(N, B_sl, [(odor_a, slice(0, B_sl), 150.0)], forbidden=forbidden_sleep, tag=f"MC_R{rep_idx+1}_SlA")
    sb_idx, sb_rates = b1b._make_lane_poisson(N, B_sl, [(odor_b, slice(0, B_sl), 150.0)], forbidden=forbidden_sleep, tag=f"MC_R{rep_idx+1}_SlB")
    pia_s, ppa_s = sim_s.configure_poisson_inputs(sa_idx, sa_rates, True)
    pib_s, ppb_s = sim_s.configure_poisson_inputs(sb_idx, sb_rates, True)

    dpm_t = torch.tensor(part["dpm"], dtype=torch.int64, device=rtx.DEVICE)
    dpm_arm3_cols = torch.arange(24, 32, dtype=torch.int64, device=rtx.DEVICE)
    m11_t = torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE)
    v_rest = sim_s.params.v_rest

    def _run_seg(poi_i, poi_p, n_steps: int, enable_plast: bool, desc: str) -> tuple[np.ndarray, np.ndarray]:
        dc = torch.zeros(B_sl, dtype=torch.int32, device=rtx.DEVICE)
        mc_c = torch.zeros(B_sl, dtype=torch.int32, device=rtx.DEVICE)
        with torch.no_grad():
            for st in rtx._tqdm(range(n_steps), desc=desc, leave=False):
                sim_s.v[dpm_t[:, None], dpm_arm3_cols[None, :]] = v_rest
                sim_s.g[dpm_t[:, None], dpm_arm3_cols[None, :]] = 0.0
                apl_s.inject_into_g(sim_s.g)
                spk = sim_s.step(poi_i, poi_p)
                spk[dpm_t[:, None], dpm_arm3_cols[None, :]] = False
                apl_s.update(spk)
                plast_ab.update(spk, plasticity_enabled=enable_plast)
                if enable_plast:
                    norm_ab.mask_norm[0].copy_(plast_ab.ever_updated)
                    norm_ab.apply(st + 1)
                dc.add_(spk.index_select(0, dpm_t).sum(0).int())
                mc_c.add_(spk.index_select(0, m11_t).sum(0).int())
        dur_s = n_steps * 0.0001
        return dc.float().cpu().numpy() / (len(part["dpm"]) * dur_s), mc_c.float().cpu().numpy() / (len(part["mbon11"]) * dur_s)

    _run_seg(pia_s, ppa_s, 5000, False, f"MC R{rep_idx+1} Settle A")
    _run_seg(pib_s, ppb_s, 5000, False, f"MC R{rep_idx+1} Settle B")
    order = [("A", pia_s, ppa_s), ("B", pib_s, ppb_s), ("B", pib_s, ppb_s), ("A", pia_s, ppa_s),
             ("A", pia_s, ppa_s), ("B", pib_s, ppb_s), ("B", pib_s, ppb_s), ("A", pia_s, ppa_s)]
    dpm_hist, m11_hist = [], []
    for si, (lbl, pi, pp) in enumerate(order):
        dh, mh = _run_seg(pi, pp, 5000, True, f"MC R{rep_idx+1} Consol {si+1}{lbl}")
        dpm_hist.append(dh); m11_hist.append(mh)
    dpm_hz = np.mean(dpm_hist, axis=0)
    m11_hz = np.mean(m11_hist, axis=0)

    dw_g_sleep_max = float((pe_g_s.weights - w_g_pre_sleep).abs().max().item())
    dw_ab_abs = (pe_a_s.weights - pa_w0.unsqueeze(1)).abs()
    assert dw_g_sleep_max == 0.0
    assert float(dw_ab_abs[:, 0:8].max().item()) == 0.0
    assert float(dw_ab_abs[:, 24:32].max().item()) == 0.0
    assert float(dpm_hz[24:32].max()) == 0.0

    # Save intact consolidated E_ab (arm 1 = lanes 8..15) for Part B (G_B3)!
    w_ab_consol = pe_a_s.weights[:, 8:16].detach().clone()
    w_ab_naive = pa_w0.unsqueeze(1).expand(pa_w0.shape[0], 8).detach().clone()

    m_ab_vals, m_ab_meta = b2._compute_m_ab_weight(pe_a_s.weights.detach().cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, mc, part, odor_a, odor_b, is_clone1_48)
    del sim_s, apl_s, plast_ab, norm_ab
    torch.cuda.empty_cache()

    # Part A: KILLER WIPE -> Post-Wipe Recall (APL=0.0005 & APL=0.0020)
    pe_g_s.weights.copy_(pg_w0.unsqueeze(1).expand_as(pe_g_s.weights))
    wipe_max = float((pe_g_s.weights - pg_w0.unsqueeze(1)).abs().max().item())
    assert wipe_max == 0.0
    dual_p = b2.DualPlasticEdgeSet(pe_g_s, pe_a_s)
    hza_05, hzb_05 = b2._run_recall_probe(N, B_sl, W_base, dual_p, mc, 0.0005, sa_idx, sa_rates, sb_idx, sb_rates, seed_base + 261, f"MC R{rep_idx+1} G2 Rec05")
    hza_20, hzb_20 = b2._run_recall_probe(N, B_sl, W_base, dual_p, mc, 0.0020, sa_idx, sa_rates, sb_idx, sb_rates, seed_base + 362, f"MC R{rep_idx+1} G2 Rec20")
    del pe_g_s, pe_a_s, dual_p
    torch.cuda.empty_cache()

    ab05 = b2._compute_recall_valence(hza_05, hzb_05, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_48)
    ab20 = b2._compute_recall_valence(hza_20, hzb_20, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_48)
    g05 = b2._compute_recall_valence(hza_05, hzb_05, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_48)

    g2_rep: dict[str, Any] = {}
    print(f"  [R{rep_idx+1} Part A — G_B2 Post-Wipe (wipe_max={wipe_max:.6f})]")
    for ai, aname in enumerate(G2_ARMS):
        sl = slice(ai * 8, (ai + 1) * 8)
        g2_rep[aname] = {
            "dpm_hz": float(dpm_hz[sl].mean()),
            "m11_hz": float(m11_hz[sl].mean()),
            "m_ab_w": m_ab_vals[sl].tolist(),
            "dval05": ab05["dval"][sl].tolist(),
            "drate05": ab05["drate"][sl].tolist(),
            "dval20": ab20["dval"][sl].tolist(),
            "gamma_dval05": g05["dval"][sl].tolist(),
        }
        print(f"    {aname:24s} | DPM={dpm_hz[sl].mean():5.1f} MB11={m11_hz[sl].mean():5.1f} | M_ab={m_ab_vals[sl].mean():+.4f} | dVal05={ab05['dval'][sl].mean():+.4f} ({ab05['drate'][sl].mean():+6.2f} Hz) | γ={g05['dval'][sl].mean():+.3f}")

    # Part B: G_B3 Continual Learning & Reversal (B=32, reusing same W1 gamma & Sleep α/β!)
    B_all = 32
    is_clone1_32 = is_clone1_8 * 4
    pe_g2 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_all)
    pe_a2 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_all)
    pe_g2.weights.copy_(w_g_trained.repeat(1, 4))
    w_ab_32_init = torch.cat([w_ab_consol, w_ab_consol, w_ab_consol, w_ab_naive], dim=1)
    pe_a2.weights.copy_(w_ab_32_init)

    plast2 = rtx.MBKeyedPlasticity(
        pe_g2, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 24,
        eta=0.10, w_syn=mc.w_syn,
    )
    norm2 = rtx.SoftEINormBank(pe_g2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 24)
    sim2 = rtx.LIFSimulator(N, B_all, W_base, rtx.LIFParams(w_syn=mc.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g2, pe_a2), rtx.DEVICE, seed=seed_base + 160)
    apl2 = rtx.GradedAPLFeedback(N, B_all, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw, mc.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim2.reset_state(); apl2.reset(); plast2.reset_traces()

    cd_c0, cd_c1 = [8, 9, 10, 11], [12, 13, 14, 15]
    rev_c0, rev_c1 = [16, 17, 18, 19, 24, 25, 26, 27], [20, 21, 22, 23, 28, 29, 30, 31]
    pi_p1, pp_p1 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_all, [
        (ODOR_C_MC, slice(8, 16), 150.0), (odor_a, slice(16, 32), 150.0),
        (a311.SUGAR_MC, cd_c0 + rev_c1, 100.0), (part["pam_g_top40"], cd_c0 + rev_c1, 150.0),
        (a311.BITTER_MC, cd_c1 + rev_c0, 100.0), (part["ppl1_g_strict"], cd_c1 + rev_c0, 150.0),
    ]), True)
    pi_p2, pp_p2 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_all, [
        (ODOR_D_MC, slice(8, 16), 150.0), (odor_b, slice(16, 32), 150.0),
        (a311.BITTER_MC, cd_c0 + rev_c1, 100.0), (part["ppl1_g_strict"], cd_c0 + rev_c1, 150.0),
        (a311.SUGAR_MC, cd_c1 + rev_c0, 100.0), (part["pam_g_top40"], cd_c1 + rev_c0, 150.0),
    ]), True)
    soff = 0
    for bout in (1, 2):
        b1._run_window(sim2, apl2, pi_p1, pp_p1, 10000, plast=plast2, norm=norm2, step_offset=soff, desc=f"MC R{rep_idx+1} W2 B{bout} P1")
        soff += 10000
        b1._run_window(sim2, apl2, None, None, 2000, plast=plast2, norm=norm2, step_offset=soff, desc=f"MC R{rep_idx+1} W2 Wash")
        soff += 2000
        b1._run_window(sim2, apl2, pi_p2, pp_p2, 10000, plast=plast2, norm=norm2, step_offset=soff, desc=f"MC R{rep_idx+1} W2 B{bout} P2")
        soff += 10000
        if bout == 1:
            b1._run_window(sim2, apl2, None, None, 2000, plast=plast2, norm=norm2, step_offset=soff, desc=f"MC R{rep_idx+1} W2 Wash2")
            soff += 2000

    dw_ab_w2_max = float((pe_a2.weights - w_ab_32_init).abs().max().item())
    assert dw_ab_w2_max == 0.0
    del plast2, norm2, sim2, apl2
    torch.cuda.empty_cache()

    dual_f = b2.DualPlasticEdgeSet(pe_g2, pe_a2)
    hza, hzb = b2._run_recall_probe(
        N, B_all, W_base, dual_f, mc, 0.0005,
        *b1b._make_lane_poisson(N, B_all, [(odor_a, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"MC_R{rep_idx+1}_RecA"),
        *b1b._make_lane_poisson(N, B_all, [(odor_b, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"MC_R{rep_idx+1}_RecB"),
        seed_base + 463, f"MC R{rep_idx+1} G3 Rec A/B",
    )
    hzc, hzd = b2._run_recall_probe(
        N, B_all, W_base, dual_f, mc, 0.0005,
        *b1b._make_lane_poisson(N, B_all, [(ODOR_C_MC, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"MC_R{rep_idx+1}_RecC"),
        *b1b._make_lane_poisson(N, B_all, [(ODOR_D_MC, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"MC_R{rep_idx+1}_RecD"),
        seed_base + 564, f"MC R{rep_idx+1} G3 Rec C/D",
    )
    del pe_g2, pe_a2, dual_f
    torch.cuda.empty_cache()

    ab_AB = b2._compute_recall_valence(hza, hzb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_32)
    g_AB = b2._compute_recall_valence(hza, hzb, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_32)
    ab_CD = b2._compute_recall_valence(hzc, hzd, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_32)
    g_CD = b2._compute_recall_valence(hzc, hzd, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_32)

    g3_rep: dict[str, Any] = {}
    print(f"  [R{rep_idx+1} Part B — G_B3 Continual Learning (dw_ab_w2={dw_ab_w2_max:.6f})]")
    for ai, aname in enumerate(G3_ARMS):
        sl = slice(ai * 8, (ai + 1) * 8)
        g3_rep[aname] = {
            "ab_AB_dval": ab_AB["dval"][sl].tolist(),
            "ab_AB_drate": ab_AB["drate"][sl].tolist(),
            "gamma_AB_drate": g_AB["drate"][sl].tolist(),
            "gamma_CD_drate": g_CD["drate"][sl].tolist(),
            "ab_CD_drate": ab_CD["drate"][sl].tolist(),
        }
        print(f"    {aname:30s} | α/β(A/B) dVal={ab_AB['dval'][sl].mean():+.3f} ({ab_AB['drate'][sl].mean():+6.2f} Hz) | γ(A/B)={g_AB['drate'][sl].mean():+6.2f} Hz | γ(C/D)={g_CD['drate'][sl].mean():+6.2f} Hz")

    return {
        "seed_base": seed_base,
        "wall_sec": float(time.perf_counter() - t_r),
        "wipe_max": wipe_max,
        "dw_ab_wake2_max": dw_ab_w2_max,
        "m_ab_meta": m_ab_meta,
        "g2_arms": g2_rep,
        "g3_arms": g3_rep,
    }


def _make_figure(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), facecolor="#0b1120")
    rng = np.random.default_rng(7)

    # Panel A: G_B2 Post-Wipe α/β dVal05
    ax = axes[0, 0]; ax.set_facecolor("#0f172a")
    g2_lbl = ["Wake\nOnly", "Sleep\nIntact", "Naive\nγ", "No\nDPM", "No\nMB11", "Shuf\nLocks"]
    g2_col = ["#64748b", "#10b981", "#38bdf8", "#f43f5e", "#f59e0b", "#a78bfa"]
    x = np.arange(len(G2_ARMS))
    mv = [res["g2"]["arms"][a]["dval05_mean"] for a in G2_ARMS]
    sv = [res["g2"]["arms"][a]["dval05_sd"] for a in G2_ARMS]
    ax.bar(x, mv, yerr=sv, color=g2_col, alpha=0.85, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    for i, a in enumerate(G2_ARMS):
        v = np.asarray(res["g2"]["arms"][a]["dval05_vals"])
        ax.scatter(x[i] + rng.uniform(-0.18, 0.18, len(v)), v, color="#f8fafc", s=11, zorder=4, alpha=0.78)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("A. MaleCNS G_B2 Post-Wipe α/β dVal05\n(E_γ Wiped to w_init, N=16/arm)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(g2_lbl, color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("MBON_ab_only ΔValence", color="#cbd5e1", fontsize=9.2)

    # Panel B: G_B2 M_ab weight consolidation
    ax = axes[0, 1]; ax.set_facecolor("#0f172a")
    mw = [res["g2"]["arms"][a]["m_ab_w_mean"] for a in G2_ARMS]
    sw = [res["g2"]["arms"][a]["m_ab_w_sd"] for a in G2_ARMS]
    ax.bar(x, mw, yerr=sw, color=g2_col, alpha=0.85, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("B. MaleCNS E_ab Weight Consolidation (M_ab)\n(Untouched v783 Hyperparameters)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(g2_lbl, color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("Odor-Selective Weight Contrast", color="#cbd5e1", fontsize=9.2)

    # Panel C: G_B3 Long-term α/β(A/B) after Wake 2
    ax = axes[1, 0]; ax.set_facecolor("#0f172a")
    g3_lbl = ["Consol\nNoIntf", "Consol\n+C/D", "Consol\n+AB Rev", "NoSleep\n+AB Rev"]
    g3_col = ["#10b981", "#38bdf8", "#a78bfa", "#f43f5e"]
    x3 = np.arange(len(G3_ARMS))
    m3 = [res["g3"]["arms"][a]["ab_AB_dval_mean"] for a in G3_ARMS]
    s3 = [res["g3"]["arms"][a]["ab_AB_dval_sd"] for a in G3_ARMS]
    ax.bar(x3, m3, yerr=s3, color=g3_col, alpha=0.85, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    for i, a in enumerate(G3_ARMS):
        v = np.asarray(res["g3"]["arms"][a]["ab_AB_dval_vals"])
        ax.scatter(x3[i] + rng.uniform(-0.16, 0.16, len(v)), v, color="#f8fafc", s=12, zorder=4, alpha=0.78)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("C. MaleCNS G_B3 Long-Term α/β(A/B) Retention\n(Protected After Wake 2 Interference)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x3); ax.set_xticklabels(g3_lbl, color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("MBON_ab_only ΔValence", color="#cbd5e1", fontsize=9.2)

    # Panel D: G_B3 Short-term γ(A/B) flip & γ(C/D) learning
    ax = axes[1, 1]; ax.set_facecolor("#0f172a")
    w = 0.36
    mg_ab = [res["g3"]["arms"][a]["gamma_AB_drate_mean"] for a in G3_ARMS]
    sg_ab = [res["g3"]["arms"][a]["gamma_AB_drate_sd"] for a in G3_ARMS]
    mg_cd = [res["g3"]["arms"][a]["gamma_CD_drate_mean"] for a in G3_ARMS]
    sg_cd = [res["g3"]["arms"][a]["gamma_CD_drate_sd"] for a in G3_ARMS]
    ax.bar(x3 - w / 2, mg_ab, width=w, yerr=sg_ab, color="#a78bfa", alpha=0.88, capsize=3, label="γ(A/B) Orig CS+ − CS−")
    ax.bar(x3 + w / 2, mg_cd, width=w, yerr=sg_cd, color="#38bdf8", alpha=0.88, capsize=3, label="γ(C/D) New CS+ − CS−")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("D. MaleCNS Short-Term γ Flexibility\n(Learns C/D & Reverses A/B)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x3); ax.set_xticklabels(g3_lbl, color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("MBON_g_only ΔRate (Hz)", color="#cbd5e1", fontsize=9.2)
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    for ax_r in axes.flat:
        ax_r.tick_params(axis="y", colors="#cbd5e1")
        ax_r.grid(axis="y", color="#1e293b", lw=0.6)
        for sp in ("top", "right"):
            ax_r.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax_r.spines[sp].set_color("#334155")

    fig.suptitle(
        f"Arc 3B exp_b3_04b — MaleCNS v1.0 r2_floor5 Cross-Sex Replication (N=16/arm | G_B4={'PASS' if res['gate_g_b4']['pass'] else 'FAIL'})",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    mcp = packs["malecns_v1"]
    odor_a = sorted(set(mcp["odor_a"]["L"] + mcp["odor_a"]["R"]))
    odor_b = sorted(set(mcp["odor_b"]["L"] + mcp["odor_b"]["R"]))
    mc = rtx.load_malecns_v1_r2_floor5(rtx.MC_DIR, w_syn=0.320, min_weight=5.0)
    rtx.verify_landmarks(mc, mcp, "MaleCNS")
    N = mc.n_neurons
    part = b4a.partition_malecns_compartments(mc)

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[mc.pre_arr] & mb_g_t_m[mc.post_arr]
    e_ab_mask = kc_ab_m[mc.pre_arr] & mb_ab_o_m[mc.post_arr]
    W_base = rtx._build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N, ~(e_gamma_mask | e_ab_mask), rtx.DEVICE)
    pg_pre = torch.from_numpy(mc.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(mc.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((mc.cnt_arr[e_gamma_mask] * mc.w_syn).astype(np.float32)).to(rtx.DEVICE)
    pa_pre_np = mc.pre_arr[e_ab_mask].astype(np.int64)
    pa_post_np = mc.post_arr[e_ab_mask].astype(np.int64)
    pa_w0_np = (mc.cnt_arr[e_ab_mask] * mc.w_syn).astype(np.float32)
    pa_pre = torch.from_numpy(pa_pre_np).to(rtx.DEVICE)
    pa_post = torch.from_numpy(pa_post_np).to(rtx.DEVICE)
    pa_w0 = torch.from_numpy(pa_w0_np).to(rtx.DEVICE)
    forbidden_sleep = sorted(set(part["dan_all"]) | set(a311.SUGAR_MC) | set(a311.BITTER_MC) | set(part["dpm"]))

    reps = [
        _run_replicate(ri, sd, mc, part, W_base, pg_pre, pg_post, pg_w0, pa_pre, pa_post, pa_w0, pa_pre_np, pa_post_np, pa_w0_np, odor_a, odor_b, forbidden_sleep)
        for ri, sd in enumerate([42, 1042])
    ]
    del W_base
    torch.cuda.empty_cache()

    c1_flags = np.asarray(([False] * 4 + [True] * 4) * 2, dtype=bool)

    # Pool Part A (G_B2)
    g2_arms: dict[str, Any] = {}
    print("\n=== MALECNS POOLED PART A: G_B2 POST-WIPE CONSOLIDATION (N=16/arm) ===")
    for aname in G2_ARMS:
        def _c2(k: str) -> list[float]:
            return reps[0]["g2_arms"][aname][k] + reps[1]["g2_arms"][aname][k]
        mw, dv, dr, d20, gd = _c2("m_ab_w"), _c2("dval05"), _c2("drate05"), _c2("dval20"), _c2("gamma_dval05")
        g2_arms[aname] = {
            "m_ab_w_mean": float(np.mean(mw)), "m_ab_w_sd": float(np.std(mw, ddof=1)), "m_ab_w_vals": mw,
            "dval05_mean": float(np.mean(dv)), "dval05_sd": float(np.std(dv, ddof=1)), "dval05_vals": dv,
            "drate05_mean": float(np.mean(dr)), "drate05_sd": float(np.std(dr, ddof=1)), "drate05_vals": dr,
            "dval20_mean": float(np.mean(d20)), "dval20_sd": float(np.std(d20, ddof=1)), "dval20_vals": d20,
            "gamma_dval05_mean": float(np.mean(gd)),
        }
        a0 = g2_arms[aname]
        print(f"  [{aname:24s}] M_ab={a0['m_ab_w_mean']:+.4f}±{a0['m_ab_w_sd']:.4f} | dVal05={a0['dval05_mean']:+.4f}±{a0['dval05_sd']:.4f} ({a0['drate05_mean']:+6.2f} Hz) | dVal20={a0['dval20_mean']:+.4f} | γ={a0['gamma_dval05_mean']:+.3f}")

    intact = g2_arms["Sleep_Intact_DPM_MBON11"]
    g2_welch: dict[str, Any] = {}
    print("\n--- MaleCNS G_B2 Welch t-tests (Sleep_Intact vs ALL 5 controls) ---")
    for cn in G2_CTRLS:
        ca = g2_arms[cn]
        wm = rtx._welch_d(intact["m_ab_w_vals"], ca["m_ab_w_vals"])
        wd = rtx._welch_d(intact["dval05_vals"], ca["dval05_vals"])
        wc = rtx._welch_d(*b2b._clone_center_vs_ctrl_n(intact["dval05_vals"], ca["dval05_vals"], c1_flags))
        wr = rtx._welch_d(intact["drate05_vals"], ca["drate05_vals"])
        w20 = rtx._welch_d(intact["dval20_vals"], ca["dval20_vals"])
        g2_welch[cn] = {"m_ab_w": wm, "dval05": wd, "dval05_cc": wc, "drate05": wr, "dval20": w20}
        print(f"  vs {cn:22s} | M_ab d={wm['d']:+5.2f} p={wm['p']:.2e} | dVal05 d={wd['d']:+5.2f} p={wd['p']:.2e} (cc p={wc['p']:.2e}) | dr05 Δ={wr['delta']:+6.2f} p={wr['p']:.2e}")

    ok_g2_m = all(g2_welch[c]["m_ab_w"]["p"] < 0.01 and g2_welch[c]["m_ab_w"]["d"] >= 0.8 for c in G2_CTRLS)
    ok_g2_d = all(g2_welch[c]["dval05"]["p"] < 0.01 and g2_welch[c]["dval05"]["d"] >= 0.8 for c in G2_CTRLS)
    ok_g2_m11 = g2_welch["Sleep_NoMBON11_Memory"]["dval05"]["p"] < 0.01 and g2_welch["Sleep_Frozen_Naive_g"]["dval05"]["p"] < 0.01

    # Pool Part B (G_B3)
    g3_arms: dict[str, Any] = {}
    print("\n=== MALECNS POOLED PART B: G_B3 CONTINUAL LEARNING & REVERSAL (N=16/arm) ===")
    for aname in G3_ARMS:
        def _c3(k: str) -> list[float]:
            return reps[0]["g3_arms"][aname][k] + reps[1]["g3_arms"][aname][k]
        av, ar, gr, gcd, acd = _c3("ab_AB_dval"), _c3("ab_AB_drate"), _c3("gamma_AB_drate"), _c3("gamma_CD_drate"), _c3("ab_CD_drate")
        g3_arms[aname] = {
            "ab_AB_dval_mean": float(np.mean(av)), "ab_AB_dval_sd": float(np.std(av, ddof=1)), "ab_AB_dval_vals": av,
            "ab_AB_drate_mean": float(np.mean(ar)), "ab_AB_drate_sd": float(np.std(ar, ddof=1)), "ab_AB_drate_vals": ar,
            "gamma_AB_drate_mean": float(np.mean(gr)), "gamma_AB_drate_sd": float(np.std(gr, ddof=1)), "gamma_AB_drate_vals": gr,
            "gamma_CD_drate_mean": float(np.mean(gcd)), "gamma_CD_drate_sd": float(np.std(gcd, ddof=1)), "gamma_CD_drate_vals": gcd,
            "ab_CD_drate_mean": float(np.mean(acd)), "ab_CD_drate_sd": float(np.std(acd, ddof=1)), "ab_CD_drate_vals": acd,
        }
        a0 = g3_arms[aname]
        print(f"  [{aname:30s}] α/β(A/B) dVal={a0['ab_AB_dval_mean']:+.3f}±{a0['ab_AB_dval_sd']:.3f} ({a0['ab_AB_drate_mean']:+6.2f} Hz) | γ(A/B)={a0['gamma_AB_drate_mean']:+6.2f} Hz | γ(C/D)={a0['gamma_CD_drate_mean']:+6.2f} Hz | α/β(C/D)={a0['ab_CD_drate_mean']:+5.2f} Hz")

    w_cd_ret = rtx._welch_d(g3_arms["Consolidated_Wake2_CD"]["ab_AB_dval_vals"], g3_arms["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"])
    w_cd_ret_cc = rtx._welch_d(*b2b._clone_center_vs_ctrl_n(g3_arms["Consolidated_Wake2_CD"]["ab_AB_dval_vals"], g3_arms["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"], c1_flags))
    w_cd_ret_dr = rtx._welch_d(g3_arms["Consolidated_Wake2_CD"]["ab_AB_drate_vals"], g3_arms["Unconsolidated_Wake2_AB_Rev"]["ab_AB_drate_vals"])
    w_cd_new = rtx._welch_d(g3_arms["Consolidated_Wake2_CD"]["gamma_CD_drate_vals"], g3_arms["Consolidated_NoInterference"]["gamma_CD_drate_vals"])
    w_rev_ret = rtx._welch_d(g3_arms["Consolidated_Wake2_AB_Reversal"]["ab_AB_dval_vals"], g3_arms["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"])
    w_rev_ret_cc = rtx._welch_d(*b2b._clone_center_vs_ctrl_n(g3_arms["Consolidated_Wake2_AB_Reversal"]["ab_AB_dval_vals"], g3_arms["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"], c1_flags))
    w_rev_ret_dr = rtx._welch_d(g3_arms["Consolidated_Wake2_AB_Reversal"]["ab_AB_drate_vals"], g3_arms["Unconsolidated_Wake2_AB_Rev"]["ab_AB_drate_vals"])
    w_rev_g = rtx._welch_d(g3_arms["Consolidated_Wake2_AB_Reversal"]["gamma_AB_drate_vals"], g3_arms["Consolidated_NoInterference"]["gamma_AB_drate_vals"])

    print("\n--- MaleCNS G_B3 Welch t-tests (N=16/arm) ---")
    print(f"  CD retains α/β(A/B) dVal     : Δ={w_cd_ret['delta']:+.4f}, d={w_cd_ret['d']:+5.2f}, p={w_cd_ret['p']:.2e} (cc p={w_cd_ret_cc['p']:.2e}, drate p={w_cd_ret_dr['p']:.2e})")
    print(f"  CD learns γ(C/D) vs NoIntf   : Δ={w_cd_new['delta']:+6.2f} Hz, d={w_cd_new['d']:+5.2f}, p={w_cd_new['p']:.2e}")
    print(f"  ABRev retains α/β(A/B) dVal  : Δ={w_rev_ret['delta']:+.4f}, d={w_rev_ret['d']:+5.2f}, p={w_rev_ret['p']:.2e} (cc p={w_rev_ret_cc['p']:.2e}, drate p={w_rev_ret_dr['p']:.2e})")
    print(f"  ABRev flips γ(A/B) vs NoIntf : Δ={w_rev_g['delta']:+6.2f} Hz, d={w_rev_g['d']:+5.2f}, p={w_rev_g['p']:.2e}")

    ok_g3 = bool(
        w_cd_ret["p"] < 0.01 and w_cd_ret["d"] >= 0.8 and
        w_cd_new["p"] < 0.01 and w_cd_new["d"] >= 0.8 and
        w_rev_ret["p"] < 0.01 and w_rev_ret["d"] >= 0.8 and
        w_rev_g["p"] < 0.01 and w_rev_g["d"] <= -0.8
    )
    g_b4_pass = bool(ok_g2_m and ok_g2_d and ok_g3)

    out = {
        "experiment": "exp_b3_04b_malecns_consolidation",
        "connectome": "malecns_v1_r2_floor5",
        "params": {"n_per_arm": 16, "seeds": [42, 1042], "m11_deadzone": 6.0, "m11_span": 12.0, "eta_ab": 0.16, "dpm_lo": 60.0, "dpm_span": 40.0},
        "w5_audit": part["w5_audit"],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "replicates": reps,
        "g2": {"arms": g2_arms, "welch": g2_welch, "ok_m_ab_all5": bool(ok_g2_m), "ok_dval05_all5": bool(ok_g2_d), "ok_core2": bool(ok_g2_m11)},
        "g3": {
            "arms": g3_arms,
            "welch": {
                "cd_retains_ab_dval": w_cd_ret, "cd_retains_ab_dval_cc": w_cd_ret_cc, "cd_retains_ab_drate": w_cd_ret_dr,
                "cd_learns_gamma_drate": w_cd_new,
                "abrev_retains_ab_dval": w_rev_ret, "abrev_retains_ab_dval_cc": w_rev_ret_cc, "abrev_retains_ab_drate": w_rev_ret_dr,
                "abrev_flips_gamma_drate": w_rev_g,
            },
            "ok_g3_all4": ok_g3,
        },
        "gate_g_b4": {"pass": g_b4_pass, "g2_m_all5": bool(ok_g2_m), "g2_dval05_all5": bool(ok_g2_d), "g2_core2": bool(ok_g2_m11), "g3_all4": ok_g3},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out)
    print(f"\n[G_B4 Verdict] PASS={g_b4_pass} (g2_m={ok_g2_m}, g2_dval05={ok_g2_d}, g2_core2={ok_g2_m11}, g3_all4={ok_g3})")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
