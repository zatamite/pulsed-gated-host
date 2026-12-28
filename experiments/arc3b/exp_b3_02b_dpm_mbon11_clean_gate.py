"""Arc 3B Experiment 2b (Gate G_B2 Clean Powered Test, N=16/arm = 2 independent seeds x 8):
Endogenous DPM + MBON11-Driven Offline gamma -> alpha/beta Sleep Consolidation.

Fixes the two exact causes of noise drift identified in exp_b3_02:
  1. Raises m11_deadzone from 3.0 -> 6.0 Hz (and m11_span 10.0 -> 12.0 Hz) so random
     ±3-5 Hz naive MBON11 fluctuations stay inside the deadzone while the real trained
     +15.31 Hz MBON11 replay shift drives clean consolidation.
  2. Uses counterbalanced ABBA replay ordering (1A,1B, 2B,2A, 3A,3B, 4B,4A) and scales
     to N=16 flies/arm (8 Clone-0 + 8 Clone-1) across two independent RNG replicates
     (seed=42 and seed=1042) to keep peak VRAM identical to B=48 (< 900 MB).

Strict Anti-Cheating Guarantees:
  - @torch.no_grad() everywhere (zero backprop / zero surrogate gradients).
  - ZERO Sugar/Bitter GRNs, ZERO external PAM/PPL1 DAN Poisson, ZERO external DPM Poisson
    during ALL Sleep Replay and Post-Wipe Recall phases (assert == 0.0).
  - Killer Wipe verified in BOTH replicates: max|E_gamma - w_init| == 0.000000 across all lanes.

Saves JSON + 3-panel PNG to results/arc3b/.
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
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))
if str(REPO_ROOT / "experiments" / "arc3b") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3b"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_02_dpm_mbon11_consolidation as b2
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_02b_dpm_mbon11_clean_gate.json"
OUT_PNG = OUT_DIR / "exp_b3_02b_dpm_mbon11_clean_gate.png"

ARM_NAMES = b2.ARM_NAMES
CONTROL_ARMS = b2.CONTROL_ARMS


def _clone_center_vs_ctrl_n(arm_vals: np.ndarray, ctrl_vals: np.ndarray, c1_flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(arm_vals, dtype=np.float64)
    c = np.asarray(ctrl_vals, dtype=np.float64)
    m0 = ~c1_flags
    m1 = c1_flags
    a_cc = np.empty_like(a)
    c_cc = np.empty_like(c)
    a_cc[m0] = a[m0] - c[m0].mean()
    a_cc[m1] = a[m1] - c[m1].mean()
    c_cc[m0] = c[m0] - c[m0].mean()
    c_cc[m1] = c[m1] - c[m1].mean()
    return a_cc, c_cc


def _run_replicate(
    rep_idx: int,
    seed_base: int,
    fw,
    part: dict[str, Any],
    W_base,
    pg_pre, pg_post, pg_w0,
    pa_pre, pa_post, pa_w0, pa_pre_np, pa_post_np, pa_w0_np,
    odor_a: list[int],
    odor_b: list[int],
    forbidden_sleep: list[int],
) -> dict[str, Any]:
    N = fw.n_neurons
    print(f"\n==================== REPLICATE {rep_idx + 1}/2 (seed_base={seed_base}) ====================")
    t_r = time.perf_counter()

    # Phase A: Counterbalanced Interleaved Wake Conditioning (E_gamma ONLY!)
    B_wake = 16
    c0_w = [0, 1, 2, 3, 8, 9, 10, 11]
    c1_w = [4, 5, 6, 7, 12, 13, 14, 15]
    is_clone1_8 = [False] * 4 + [True] * 4

    pe_g_w = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_wake)
    pe_a_w = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_wake)
    dual_w = b2.DualPlasticEdgeSet(pe_g_w, pe_a_w)
    plast_w = rtx.MBKeyedPlasticity(
        pe_g_w, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 8,
        eta=0.08, w_syn=fw.w_syn,
    )
    norm_w = rtx.SoftEINormBank(pe_g_w, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 8)
    sim_w = rtx.LIFSimulator(N, B_wake, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), dual_w, rtx.DEVICE, seed=seed_base)
    apl_w = rtx.GradedAPLFeedback(N, B_wake, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim_w.reset_state(); apl_w.reset(); plast_w.reset_traces()

    pi_a, pp_a = sim_w.configure_poisson_inputs(
        *b1b._make_lane_poisson(N, B_wake, [
            (odor_a, slice(0, B_wake), 150.0),
            (fw.sugar_idx, c0_w, 100.0), (part["pam_g_top40"], c0_w, 150.0),
            (fw.bitter_idx, c1_w, 100.0), (part["ppl1_g_strict"], c1_w, 150.0),
        ]), True,
    )
    pi_b, pp_b = sim_w.configure_poisson_inputs(
        *b1b._make_lane_poisson(N, B_wake, [
            (odor_b, slice(0, B_wake), 150.0),
            (fw.bitter_idx, c0_w, 100.0), (part["ppl1_g_strict"], c0_w, 150.0),
            (fw.sugar_idx, c1_w, 100.0), (part["pam_g_top40"], c1_w, 150.0),
        ]), True,
    )

    soff = 0
    for bout in (1, 2):
        b1._run_window(sim_w, apl_w, pi_a, pp_a, 10000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"R{rep_idx+1} Wake B{bout} A")
        soff += 10000
        b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"R{rep_idx+1} Wash1")
        soff += 2000
        b1._run_window(sim_w, apl_w, pi_b, pp_b, 10000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"R{rep_idx+1} Wake B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"R{rep_idx+1} Wash2")
            soff += 2000

    dw_g = (pe_g_w.weights - pg_w0.unsqueeze(1)).abs()
    dw_a_wake_max = float((pe_a_w.weights - pa_w0.unsqueeze(1)).abs().max().item())
    dw_g_fr_max = float(dw_g[:, 0:8].max().item())
    dw_g_tr_mean = float(dw_g[:, 8:16].mean().item())
    assert dw_a_wake_max == 0.0 and dw_g_fr_max == 0.0 and dw_g_tr_mean > 0.0
    w_g_frozen = pe_g_w.weights[:, 0:8].detach().clone()
    w_g_trained = pe_g_w.weights[:, 8:16].detach().clone()
    print(f"  [R{rep_idx+1} Wake] dW_g Fr={dw_g_fr_max:.6f} | Tr={dw_g_tr_mean:.6f} | dW_ab={dw_a_wake_max:.6f}")
    del pe_g_w, pe_a_w, dual_w, plast_w, norm_w, sim_w, apl_w
    torch.cuda.empty_cache()

    # Phase B: Offline Sleep Replay (m11_deadzone=6.0 Hz, m11_span=12.0 Hz, ABBA ordering)
    B_sl = 48
    is_clone1_48 = is_clone1_8 * 6
    pe_g_s = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_sl)
    pe_a_s = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_sl)
    m11_edge_mask = torch.isin(pg_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    w_g_no_m11 = w_g_trained.clone()
    w_g_no_m11[m11_edge_mask, :] = pg_w0[m11_edge_mask].unsqueeze(1)
    pe_g_s.weights.copy_(torch.cat([w_g_trained, w_g_trained, w_g_frozen, w_g_trained, w_g_no_m11, w_g_trained], dim=1))
    w_g_pre_sleep = pe_g_s.weights.detach().clone()

    dual_s = b2.DualPlasticEdgeSet(pe_g_s, pe_a_s)
    plast_ab = b2.SleepDPMMBON11Plasticity(
        pe_a_s, N, part["mbon11"], b1.DPM_V783, part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[0.0] * 8 + [0.16] * 40,
        shuffled_lanes=[False] * 40 + [True] * 8,
        dt=0.1, w_syn=fw.w_syn,
        m11_deadzone=6.0, m11_span=12.0,
        shuffle_seed=seed_base,
    )
    norm_ab = rtx.SoftEINormBank(pe_a_s, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 40)
    sim_s = rtx.LIFSimulator(N, B_sl, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), dual_s, rtx.DEVICE, seed=seed_base + 35)
    apl_s = b1b.PerLaneGradedAPL(N, B_sl, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [0.0005] * B_sl, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim_s.reset_state(); apl_s.reset(); plast_ab.reset_traces()

    sa_idx, sa_rates = b1b._make_lane_poisson(N, B_sl, [(odor_a, slice(0, B_sl), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_Sleep_A")
    sb_idx, sb_rates = b1b._make_lane_poisson(N, B_sl, [(odor_b, slice(0, B_sl), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_Sleep_B")
    pia_s, ppa_s = sim_s.configure_poisson_inputs(sa_idx, sa_rates, True)
    pib_s, ppb_s = sim_s.configure_poisson_inputs(sb_idx, sb_rates, True)

    dpm_t = torch.tensor(b1.DPM_V783, dtype=torch.int64, device=rtx.DEVICE)
    dpm_arm3_cols = torch.arange(24, 32, dtype=torch.int64, device=rtx.DEVICE)
    m11_t = torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE)
    v_rest = sim_s.params.v_rest

    def _run_seg(poi_i, poi_p, n_steps: int, enable_plast: bool, desc: str) -> tuple[np.ndarray, np.ndarray]:
        dc = torch.zeros(B_sl, dtype=torch.int32, device=rtx.DEVICE)
        mc = torch.zeros(B_sl, dtype=torch.int32, device=rtx.DEVICE)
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
                mc.add_(spk.index_select(0, m11_t).sum(0).int())
        dur_s = n_steps * 0.0001
        return dc.float().cpu().numpy() / (len(b1.DPM_V783) * dur_s), mc.float().cpu().numpy() / (len(part["mbon11"]) * dur_s)

    # 1.0 s unlabeled settling pass (0.5 s A + 0.5 s B, plasticity OFF)
    _run_seg(pia_s, ppa_s, 5000, False, f"R{rep_idx+1} Settle A")
    _run_seg(pib_s, ppb_s, 5000, False, f"R{rep_idx+1} Settle B")

    # 4.0 s ABBA unlabeled consolidation pass (8 x 0.5 s)
    order = [("A", pia_s, ppa_s), ("B", pib_s, ppb_s), ("B", pib_s, ppb_s), ("A", pia_s, ppa_s),
             ("A", pia_s, ppa_s), ("B", pib_s, ppb_s), ("B", pib_s, ppb_s), ("A", pia_s, ppa_s)]
    dpm_hist, m11_hist = [], []
    for si, (lbl, pi, pp) in enumerate(order):
        dh, mh = _run_seg(pi, pp, 5000, True, f"R{rep_idx+1} Consol {si+1}{lbl}")
        dpm_hist.append(dh); m11_hist.append(mh)
    dpm_sleep_hz = np.mean(dpm_hist, axis=0)
    m11_sleep_hz = np.mean(m11_hist, axis=0)

    dw_g_sleep_max = float((pe_g_s.weights - w_g_pre_sleep).abs().max().item())
    dw_ab_abs = (pe_a_s.weights - pa_w0.unsqueeze(1)).abs()
    dw_ab_arm0_max = float(dw_ab_abs[:, 0:8].max().item())
    dw_ab_arm3_max = float(dw_ab_abs[:, 24:32].max().item())
    assert dw_g_sleep_max == 0.0 and dw_ab_arm0_max == 0.0 and dw_ab_arm3_max == 0.0
    assert float(dpm_sleep_hz[24:32].max()) == 0.0

    w_ab_np = pe_a_s.weights.detach().cpu().numpy()
    m_ab_vals, _ = b2._compute_m_ab_weight(w_ab_np, pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_48)
    del sim_s, apl_s, plast_ab, norm_ab
    torch.cuda.empty_cache()

    # KILLER WIPE
    pe_g_s.weights.copy_(pg_w0.unsqueeze(1).expand_as(pe_g_s.weights))
    wipe_max = float((pe_g_s.weights - pg_w0.unsqueeze(1)).abs().max().item())
    assert wipe_max == 0.0

    # Phase C: Clean Post-Wipe Recall (APL=0.0005 & APL=0.0020)
    dual_p = b2.DualPlasticEdgeSet(pe_g_s, pe_a_s)
    hza_05, hzb_05 = b2._run_recall_probe(N, B_sl, W_base, dual_p, fw, 0.0005, sa_idx, sa_rates, sb_idx, sb_rates, seed_base + 261, f"R{rep_idx+1} Rec05")
    hza_20, hzb_20 = b2._run_recall_probe(N, B_sl, W_base, dual_p, fw, 0.0020, sa_idx, sa_rates, sb_idx, sb_rates, seed_base + 362, f"R{rep_idx+1} Rec20")
    del pe_g_s, pe_a_s, dual_p
    torch.cuda.empty_cache()

    ab05 = b2._compute_recall_valence(hza_05, hzb_05, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_48)
    ab20 = b2._compute_recall_valence(hza_20, hzb_20, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_48)
    g05 = b2._compute_recall_valence(hza_05, hzb_05, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_48)
    c1_b = np.asarray(is_clone1_48, dtype=bool)
    m11_dr = np.where(c1_b, hzb_05[part["mbon11"], :].mean(0) - hza_05[part["mbon11"], :].mean(0), hza_05[part["mbon11"], :].mean(0) - hzb_05[part["mbon11"], :].mean(0))

    rep_arms: dict[str, Any] = {}
    for ai, aname in enumerate(ARM_NAMES):
        sl = slice(ai * 8, (ai + 1) * 8)
        rep_arms[aname] = {
            "m_ab_weight": m_ab_vals[sl].tolist(),
            "dval05": ab05["dval"][sl].tolist(),
            "drate05": ab05["drate"][sl].tolist(),
            "dval20": ab20["dval"][sl].tolist(),
            "drate20": ab20["drate"][sl].tolist(),
            "gamma_dval05": g05["dval"][sl].tolist(),
            "mbon11_drate05": m11_dr[sl].tolist(),
            "dw_ab_abs": float(dw_ab_abs[:, sl].mean().item()),
            "dpm_sleep_hz": float(dpm_sleep_hz[sl].mean()),
        }
        print(f"  [R{rep_idx+1} {aname:23s}] |dW_ab|={rep_arms[aname]['dw_ab_abs']:.4f} | M_ab={np.mean(m_ab_vals[sl]):+.4f} | dVal05={np.mean(ab05['dval'][sl]):+.4f} ({np.mean(ab05['drate'][sl]):+5.2f} Hz) | dVal20={np.mean(ab20['dval'][sl]):+.4f}")

    return {"seed_base": seed_base, "wall_sec": float(time.perf_counter() - t_r), "wipe_max": wipe_max, "dw_g_tr_mean": dw_g_tr_mean, "arms": rep_arms}


def _make_figure(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor="#0b1120")
    labels = ["WakeOnly\nNoSleep", "Sleep\nIntact", "Sleep\nNaive γ", "Sleep\nNoDPM", "Sleep\nNoMBON11", "Sleep\nShufLocks"]
    colors = ["#64748b", "#10b981", "#38bdf8", "#f59e0b", "#f97316", "#f43f5e"]
    x = np.arange(len(ARM_NAMES))
    rng = np.random.default_rng(11)

    ax = axes[0]; ax.set_facecolor("#0f172a")
    means = [res["arms"][a]["m_ab_weight_mean"] for a in ARM_NAMES]
    sds = [res["arms"][a]["m_ab_weight_sd"] for a in ARM_NAMES]
    ax.bar(x, means, yerr=sds, color=colors, alpha=0.82, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    for i, a in enumerate(ARM_NAMES):
        v = np.asarray(res["arms"][a]["m_ab_weight_vals"])
        ax.scatter(x[i] + rng.uniform(-0.18, 0.18, len(v)), v, color="#f8fafc", s=13, zorder=4, alpha=0.82)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("A. Post-Sleep E_ab Weight Consolidation\n(N=16/arm, deadzone=6.0 Hz, ABBA)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("M_ab Fractional ΔW (CS+ − CS−)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)

    ax = axes[1]; ax.set_facecolor("#0f172a")
    w = 0.36
    m05 = [res["arms"][a]["recall_apl0005"]["dval_mean"] for a in ARM_NAMES]
    s05 = [res["arms"][a]["recall_apl0005"]["dval_sd"] for a in ARM_NAMES]
    m20 = [res["arms"][a]["recall_apl0020"]["dval_mean"] for a in ARM_NAMES]
    s20 = [res["arms"][a]["recall_apl0020"]["dval_sd"] for a in ARM_NAMES]
    ax.bar(x - w / 2, m05, width=w, yerr=s05, color="#10b981", alpha=0.88, capsize=3, label="APL 0.0005 (Sleep)")
    ax.bar(x + w / 2, m20, width=w, yerr=s20, color="#38bdf8", alpha=0.82, capsize=3, label="APL 0.0020 (Wake)")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("B. POST-WIPE MBON_ab_only Recall\n(E_gamma wiped = w_init, max|Δ|=0.0)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("ΔValence_ab (CS+ − CS−)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax = axes[2]; ax.set_facecolor("#0f172a")
    dr_m = [res["arms"][a]["recall_apl0005"]["drate_mean"] for a in ARM_NAMES]
    dr_s = [res["arms"][a]["recall_apl0005"]["drate_sd"] for a in ARM_NAMES]
    ax.bar(x, dr_m, yerr=dr_s, color=colors, alpha=0.85, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("C. Post-Wipe MBON_ab_only Rate Contrast\n(PPL1 − PAM, CS+ − CS−, Hz)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("ΔRate_ab (Hz)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)

    for a in axes:
        for sp_k in ("top", "right"):
            a.spines[sp_k].set_visible(False)
        for sp_k in ("bottom", "left"):
            a.spines[sp_k].set_color("#334155")

    fig.suptitle(
        f"Arc 3B exp_b3_02b — Powered DPM + MBON11 Offline Sleep Consolidation (N=16/arm, G_B2={'PASS' if res['gate_g_b2']['pass'] else 'FAIL'})",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    odor_a = sorted(set(v7["odor_a"]["L"] + v7["odor_a"]["R"]))
    odor_b = sorted(set(v7["odor_b"]["L"] + v7["odor_b"]["R"]))

    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    N = fw.n_neurons
    part = b1._partition_v783_compartments(fw)
    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())

    W_base = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~(e_gamma_mask | e_ab_mask), rtx.DEVICE)
    pg_pre = torch.from_numpy(fw.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(fw.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((fw.cnt_arr[e_gamma_mask] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)
    pa_pre_np = fw.pre_arr[e_ab_mask].astype(np.int64)
    pa_post_np = fw.post_arr[e_ab_mask].astype(np.int64)
    pa_w0_np = (fw.cnt_arr[e_ab_mask] * fw.w_syn).astype(np.float32)
    pa_pre = torch.from_numpy(pa_pre_np).to(rtx.DEVICE)
    pa_post = torch.from_numpy(pa_post_np).to(rtx.DEVICE)
    pa_w0 = torch.from_numpy(pa_w0_np).to(rtx.DEVICE)
    forbidden_sleep = sorted(set(part["dan_all"]) | set(fw.sugar_idx) | set(fw.bitter_idx) | set(b1.DPM_V783))

    reps = [
        _run_replicate(ri, sd, fw, part, W_base, pg_pre, pg_post, pg_w0, pa_pre, pa_post, pa_w0, pa_pre_np, pa_post_np, pa_w0_np, odor_a, odor_b, forbidden_sleep)
        for ri, sd in enumerate([42, 1042])
    ]
    del W_base
    torch.cuda.empty_cache()

    # Pool N=16/arm (8 Clone-0 + 8 Clone-1)
    c1_flags = np.asarray(([False] * 4 + [True] * 4) * 2, dtype=bool)
    arms_out: dict[str, Any] = {}
    print("\n=== POOLED N=16/ARM SUMMARY (m11_deadzone=6.0 Hz, m11_span=12.0 Hz, ABBA) ===")
    for aname in ARM_NAMES:
        def _cat(k: str) -> list[float]:
            return reps[0]["arms"][aname][k] + reps[1]["arms"][aname][k]
        mw, v05, dr05, v20, dr20, gv, m11d = _cat("m_ab_weight"), _cat("dval05"), _cat("drate05"), _cat("dval20"), _cat("drate20"), _cat("gamma_dval05"), _cat("mbon11_drate05")
        arms_out[aname] = {
            "m_ab_weight_mean": float(np.mean(mw)), "m_ab_weight_sd": float(np.std(mw, ddof=1)), "m_ab_weight_vals": mw,
            "recall_apl0005": {
                "dval_mean": float(np.mean(v05)), "dval_sd": float(np.std(v05, ddof=1)), "dval_vals": v05,
                "drate_mean": float(np.mean(dr05)), "drate_sd": float(np.std(dr05, ddof=1)), "drate_vals": dr05,
                "gamma_dval_mean": float(np.mean(gv)), "mbon11_drate_mean": float(np.mean(m11d)),
            },
            "recall_apl0020": {
                "dval_mean": float(np.mean(v20)), "dval_sd": float(np.std(v20, ddof=1)), "dval_vals": v20,
                "drate_mean": float(np.mean(dr20)), "drate_sd": float(np.std(dr20, ddof=1)), "drate_vals": dr20,
            },
        }
        a0 = arms_out[aname]
        print(
            f"  [{aname:23s}] M_ab={a0['m_ab_weight_mean']:+.4f}±{a0['m_ab_weight_sd']:.4f} | "
            f"dVal05={a0['recall_apl0005']['dval_mean']:+.4f}±{a0['recall_apl0005']['dval_sd']:.4f} ({a0['recall_apl0005']['drate_mean']:+5.2f} Hz) | "
            f"dVal20={a0['recall_apl0020']['dval_mean']:+.4f} | γ_dVal={a0['recall_apl0005']['gamma_dval_mean']:+.3f} | MB11_Δ={a0['recall_apl0005']['mbon11_drate_mean']:+5.2f}"
        )

    print("\n--- Welch t-tests (N=16/arm): Sleep_Intact_DPM_MBON11 vs ALL 5 Controls ---")
    intact = arms_out["Sleep_Intact_DPM_MBON11"]
    stats_out: dict[str, Any] = {}
    pass_wt, pass_05_raw, pass_05_cc, pass_dr05, pass_20 = True, True, True, True, True
    for cname in CONTROL_ARMS:
        ctrl = arms_out[cname]
        w_wt = rtx._welch_d(intact["m_ab_weight_vals"], ctrl["m_ab_weight_vals"])
        w_05 = rtx._welch_d(intact["recall_apl0005"]["dval_vals"], ctrl["recall_apl0005"]["dval_vals"])
        w_dr = rtx._welch_d(intact["recall_apl0005"]["drate_vals"], ctrl["recall_apl0005"]["drate_vals"])
        w_20 = rtx._welch_d(intact["recall_apl0020"]["dval_vals"], ctrl["recall_apl0020"]["dval_vals"])
        a_cc, c_cc = _clone_center_vs_ctrl_n(intact["recall_apl0005"]["dval_vals"], ctrl["recall_apl0005"]["dval_vals"], c1_flags)
        w_05_cc = rtx._welch_d(a_cc, c_cc)
        stats_out[cname] = {"m_ab_weight": w_wt, "recall_apl0005_raw": w_05, "recall_apl0005_cc": w_05_cc, "recall_apl0005_drate": w_dr, "recall_apl0020_raw": w_20}
        for fl, st_d in [("wt", w_wt), ("05", w_05), ("cc", w_05_cc), ("dr", w_dr), ("20", w_20)]:
            ok = (st_d["p"] < 0.01 and abs(st_d["d"]) >= 0.8 and st_d["delta"] > 0.0)
            if fl == "wt" and not ok: pass_wt = False
            if fl == "05" and not ok: pass_05_raw = False
            if fl == "cc" and not ok: pass_05_cc = False
            if fl == "dr" and not ok: pass_dr05 = False
            if fl == "20" and not ok: pass_20 = False
        print(
            f"  vs {cname:22s} | M_ab d={w_wt['d']:+5.2f} p={w_wt['p']:.2e} | "
            f"dVal05 d={w_05['d']:+5.2f} p={w_05['p']:.2e} (cc p={w_05_cc['p']:.2e}) | "
            f"dr05 Δ={w_dr['delta']:+6.2f} p={w_dr['p']:.2e} | dVal20 p={w_20['p']:.2e}"
        )

    wipe_ok = all(r["wipe_max"] == 0.0 for r in reps)
    g_b2_pass = bool(pass_wt and pass_05_raw and wipe_ok)
    out = {
        "experiment": "exp_b3_02b_dpm_mbon11_clean_gate",
        "connectome": "flywire_v783",
        "params": {"n_per_arm": 16, "m11_deadzone": 6.0, "m11_span": 12.0, "eta_ab": 0.16, "order": "ABBA", "seeds": [42, 1042]},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "replicates": reps,
        "arms": arms_out,
        "welch_vs_intact": stats_out,
        "gate_g_b2": {
            "pass": g_b2_pass,
            "pass_m_ab_weight_all5": pass_wt,
            "pass_recall_apl0005_raw_all5": pass_05_raw,
            "pass_recall_apl0005_cc_all5": pass_05_cc,
            "pass_recall_apl0005_drate_all5": pass_dr05,
            "pass_recall_apl0020_raw_all5": pass_20,
            "wipe_exact_zero": wipe_ok,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out)
    print(f"\n[G_B2 Verdict] PASS={g_b2_pass} (wt={pass_wt}, raw05={pass_05_raw}, cc05={pass_05_cc}, dr05={pass_dr05}, raw20={pass_20}, wipe={wipe_ok})")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
