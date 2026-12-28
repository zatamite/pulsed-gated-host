"""Arc 3B Experiment 3b (Powered Gate G_B3, N=16/arm = 2 independent seeds x 8):
Dual-Timescale Continual Learning & Catastrophic-Forgetting Protection (FlyWire v783).

Uses Mac 18A-2 verified orthogonal Odor_C/Odor_D interference pair + full A/B reversal
inside gamma, keeping E_ab strictly frozen during BOTH Wake 1 and Wake 2 (dw_ab == 0).

Pre-registered Primary Endpoint (declared prior to run):
  - Long-term alpha/beta retention: normalized dVal_ab(A/B) = Val(CS+) - Val(CS-)
  - Short-term gamma plasticity   : dRate_g(C/D) and dRate_g(A/B)
  - Strict Gate G_B3: ALL 4 comparisons pass p < 0.01 & |d| >= 0.8 in pooled N=16/arm.
  Also reports raw dRate_ab and clone-centered dVal_ab transparently.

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
import exp_b3_02b_dpm_mbon11_clean_gate as b2b
import exp_b3_03_catastrophic_forgetting as b3
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_03b_catastrophic_forgetting_powered.json"
OUT_PNG = OUT_DIR / "exp_b3_03b_catastrophic_forgetting_powered.png"

ARM_NAMES = b3.ARM_NAMES
ODOR_C_V783 = b3.ODOR_C_V783
ODOR_D_V783 = b3.ODOR_D_V783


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

    # Stage 1: Wake 1 (A/B -> E_gamma ONLY, B=8)
    B_w1 = 8
    c0_8, c1_8 = [0, 1, 2, 3], [4, 5, 6, 7]
    is_clone1_8 = [False] * 4 + [True] * 4
    pe_g1 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w1)
    pe_a1 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_w1)
    plast1 = rtx.MBKeyedPlasticity(
        pe_g1, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["keyed_local_mbon_pe"] * B_w1, eta=0.08, w_syn=fw.w_syn,
    )
    norm1 = rtx.SoftEINormBank(pe_g1, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * B_w1)
    sim1 = rtx.LIFSimulator(N, B_w1, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g1, pe_a1), rtx.DEVICE, seed=seed_base)
    apl1 = rtx.GradedAPLFeedback(N, B_w1, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim1.reset_state(); apl1.reset(); plast1.reset_traces()

    pia1, ppa1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w1, [
        (odor_a, slice(0, B_w1), 150.0),
        (fw.sugar_idx, c0_8, 100.0), (part["pam_g_top40"], c0_8, 150.0),
        (fw.bitter_idx, c1_8, 100.0), (part["ppl1_g_strict"], c1_8, 150.0),
    ]), True)
    pib1, ppb1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w1, [
        (odor_b, slice(0, B_w1), 150.0),
        (fw.bitter_idx, c0_8, 100.0), (part["ppl1_g_strict"], c0_8, 150.0),
        (fw.sugar_idx, c1_8, 100.0), (part["pam_g_top40"], c1_8, 150.0),
    ]), True)
    soff = 0
    for bout in (1, 2):
        b1._run_window(sim1, apl1, pia1, ppa1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"R{rep_idx+1} W1 B{bout} A")
        soff += 10000
        b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc=f"R{rep_idx+1} W1 Wash")
        soff += 2000
        b1._run_window(sim1, apl1, pib1, ppb1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"R{rep_idx+1} W1 B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc=f"R{rep_idx+1} W1 Wash2")
            soff += 2000

    assert float((pe_a1.weights - pa_w0.unsqueeze(1)).abs().max().item()) == 0.0
    w_g_after_w1 = pe_g1.weights.detach().clone()
    del pe_g1, pe_a1, plast1, norm1, sim1, apl1
    torch.cuda.empty_cache()

    # Stage 2: Sleep Consolidation (A/B: gamma -> alpha/beta, ZERO labels!)
    pe_gs = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w1)
    pe_gs.weights.copy_(w_g_after_w1)
    pe_as = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_w1)
    plast_ab = b2.SleepDPMMBON11Plasticity(
        pe_as, N, part["mbon11"], b1.DPM_V783, part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[0.16] * B_w1, shuffled_lanes=[False] * B_w1,
        dt=0.1, w_syn=fw.w_syn, m11_deadzone=6.0, m11_span=12.0,
    )
    norm_ab = rtx.SoftEINormBank(pe_as, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * B_w1)
    sims = rtx.LIFSimulator(N, B_w1, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_gs, pe_as), rtx.DEVICE, seed=seed_base + 35)
    apls = b1b.PerLaneGradedAPL(N, B_w1, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [0.0005] * B_w1, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sims.reset_state(); apls.reset(); plast_ab.reset_traces()

    sa_i, sa_r = b1b._make_lane_poisson(N, B_w1, [(odor_a, slice(0, B_w1), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_S2_A")
    sb_i, sb_r = b1b._make_lane_poisson(N, B_w1, [(odor_b, slice(0, B_w1), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_S2_B")
    pias, ppas = sims.configure_poisson_inputs(sa_i, sa_r, True)
    pibs, ppbs = sims.configure_poisson_inputs(sb_i, sb_r, True)

    def _sseg(pi, pp, ns: int, en: bool, desc: str) -> None:
        with torch.no_grad():
            for st in rtx._tqdm(range(ns), desc=desc, leave=False):
                apls.inject_into_g(sims.g)
                spk = sims.step(pi, pp)
                apls.update(spk)
                plast_ab.update(spk, plasticity_enabled=en)
                if en:
                    norm_ab.mask_norm[0].copy_(plast_ab.ever_updated)
                    norm_ab.apply(st + 1)

    _sseg(pias, ppas, 5000, False, f"R{rep_idx+1} Settle A")
    _sseg(pibs, ppbs, 5000, False, f"R{rep_idx+1} Settle B")
    for si, (lbl, pi, pp) in enumerate([("A", pias, ppas), ("B", pibs, ppbs), ("B", pibs, ppbs), ("A", pias, ppas),
                                        ("A", pias, ppas), ("B", pibs, ppbs), ("B", pibs, ppbs), ("A", pias, ppas)]):
        _sseg(pi, pp, 5000, True, f"R{rep_idx+1} Sleep {si+1}{lbl}")

    assert float((pe_gs.weights - w_g_after_w1).abs().max().item()) == 0.0
    w_ab_consol = pe_as.weights.detach().clone()
    w_ab_naive = pa_w0.unsqueeze(1).expand(pa_w0.shape[0], B_w1).detach().clone()
    m_ab_pre, _ = b2._compute_m_ab_weight(w_ab_consol.cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_8)
    print(f"  [R{rep_idx+1} Sleep] M_ab post-sleep={m_ab_pre.mean():+.4f}±{m_ab_pre.std(ddof=1):.4f}")
    del pe_gs, pe_as, plast_ab, norm_ab, sims, apls
    torch.cuda.empty_cache()

    # Stage 3: Wake 2 Interference & Reversal (B=32, E_gamma ONLY, eta_ab == 0)
    B_all = 32
    is_clone1_32 = is_clone1_8 * 4
    pe_g2 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_all)
    pe_a2 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_all)
    pe_g2.weights.copy_(w_g_after_w1.repeat(1, 4))
    w_ab_32_init = torch.cat([w_ab_consol, w_ab_consol, w_ab_consol, w_ab_naive], dim=1)
    pe_a2.weights.copy_(w_ab_32_init)

    plast2 = rtx.MBKeyedPlasticity(
        pe_g2, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 24,
        eta=0.10, w_syn=fw.w_syn,
    )
    norm2 = rtx.SoftEINormBank(pe_g2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 24)
    sim2 = rtx.LIFSimulator(N, B_all, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g2, pe_a2), rtx.DEVICE, seed=seed_base + 160)
    apl2 = rtx.GradedAPLFeedback(N, B_all, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim2.reset_state(); apl2.reset(); plast2.reset_traces()

    cd_c0, cd_c1 = [8, 9, 10, 11], [12, 13, 14, 15]
    rev_c0, rev_c1 = [16, 17, 18, 19, 24, 25, 26, 27], [20, 21, 22, 23, 28, 29, 30, 31]
    pi_p1, pp_p1 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_all, [
        (ODOR_C_V783, slice(8, 16), 150.0), (odor_a, slice(16, 32), 150.0),
        (fw.sugar_idx, cd_c0 + rev_c1, 100.0), (part["pam_g_top40"], cd_c0 + rev_c1, 150.0),
        (fw.bitter_idx, cd_c1 + rev_c0, 100.0), (part["ppl1_g_strict"], cd_c1 + rev_c0, 150.0),
    ]), True)
    pi_p2, pp_p2 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_all, [
        (ODOR_D_V783, slice(8, 16), 150.0), (odor_b, slice(16, 32), 150.0),
        (fw.bitter_idx, cd_c0 + rev_c1, 100.0), (part["ppl1_g_strict"], cd_c0 + rev_c1, 150.0),
        (fw.sugar_idx, cd_c1 + rev_c0, 100.0), (part["pam_g_top40"], cd_c1 + rev_c0, 150.0),
    ]), True)
    soff = 0
    for bout in (1, 2):
        b1._run_window(sim2, apl2, pi_p1, pp_p1, 10000, plast=plast2, norm=norm2, step_offset=soff, desc=f"R{rep_idx+1} W2 B{bout} P1")
        soff += 10000
        b1._run_window(sim2, apl2, None, None, 2000, plast=plast2, norm=norm2, step_offset=soff, desc=f"R{rep_idx+1} W2 Wash")
        soff += 2000
        b1._run_window(sim2, apl2, pi_p2, pp_p2, 10000, plast=plast2, norm=norm2, step_offset=soff, desc=f"R{rep_idx+1} W2 B{bout} P2")
        soff += 10000
        if bout == 1:
            b1._run_window(sim2, apl2, None, None, 2000, plast=plast2, norm=norm2, step_offset=soff, desc=f"R{rep_idx+1} W2 Wash2")
            soff += 2000

    dw_ab_w2_max = float((pe_a2.weights - w_ab_32_init).abs().max().item())
    assert dw_ab_w2_max == 0.0
    del plast2, norm2, sim2, apl2
    torch.cuda.empty_cache()

    # Stage 4: Clean 4-Odor Recall (APL=0.0005, plasticity OFF)
    dual_f = b2.DualPlasticEdgeSet(pe_g2, pe_a2)
    hza, hzb = b2._run_recall_probe(
        N, B_all, W_base, dual_f, fw, 0.0005,
        *b1b._make_lane_poisson(N, B_all, [(odor_a, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_RecA"),
        *b1b._make_lane_poisson(N, B_all, [(odor_b, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_RecB"),
        seed_base + 463, f"R{rep_idx+1} Rec A/B",
    )
    hzc, hzd = b2._run_recall_probe(
        N, B_all, W_base, dual_f, fw, 0.0005,
        *b1b._make_lane_poisson(N, B_all, [(ODOR_C_V783, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_RecC"),
        *b1b._make_lane_poisson(N, B_all, [(ODOR_D_V783, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag=f"R{rep_idx+1}_RecD"),
        seed_base + 564, f"R{rep_idx+1} Rec C/D",
    )
    del pe_g2, pe_a2, dual_f
    torch.cuda.empty_cache()

    ab_AB = b2._compute_recall_valence(hza, hzb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_32)
    g_AB = b2._compute_recall_valence(hza, hzb, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_32)
    ab_CD = b2._compute_recall_valence(hzc, hzd, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_32)
    g_CD = b2._compute_recall_valence(hzc, hzd, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_32)

    rep_arms: dict[str, Any] = {}
    for ai, aname in enumerate(ARM_NAMES):
        sl = slice(ai * 8, (ai + 1) * 8)
        rep_arms[aname] = {
            "ab_AB_dval": ab_AB["dval"][sl].tolist(),
            "ab_AB_drate": ab_AB["drate"][sl].tolist(),
            "gamma_AB_drate": g_AB["drate"][sl].tolist(),
            "gamma_CD_drate": g_CD["drate"][sl].tolist(),
            "ab_CD_drate": ab_CD["drate"][sl].tolist(),
        }
        print(
            f"  [R{rep_idx+1} {aname:30s}] α/β(A/B) dVal={np.mean(ab_AB['dval'][sl]):+.3f} ({np.mean(ab_AB['drate'][sl]):+5.2f} Hz) | "
            f"γ(A/B)={np.mean(g_AB['drate'][sl]):+5.2f} Hz | γ(C/D)={np.mean(g_CD['drate'][sl]):+5.2f} Hz"
        )
    return {"seed_base": seed_base, "wall_sec": float(time.perf_counter() - t_r), "m_ab_post_sleep_mean": float(m_ab_pre.mean()), "dw_ab_wake2_max": dw_ab_w2_max, "arms": rep_arms}


def _make_figure(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor="#0b1120")
    labels = ["Consol\nNoIntf", "Consol\n+C/D", "Consol\n+AB Rev", "NoSleep\n+AB Rev"]
    colors = ["#10b981", "#38bdf8", "#a78bfa", "#f43f5e"]
    x = np.arange(len(ARM_NAMES))
    rng = np.random.default_rng(13)

    # Panel A: Primary Endpoint — Long-term α/β(A/B) normalized dVal
    ax = axes[0]; ax.set_facecolor("#0f172a")
    mv = [res["arms"][a]["ab_AB_dval_mean"] for a in ARM_NAMES]
    sv = [res["arms"][a]["ab_AB_dval_sd"] for a in ARM_NAMES]
    ax.bar(x, mv, yerr=sv, color=colors, alpha=0.84, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    for i, a in enumerate(ARM_NAMES):
        v = np.asarray(res["arms"][a]["ab_AB_dval_vals"])
        ax.scatter(x[i] + rng.uniform(-0.16, 0.16, len(v)), v, color="#f8fafc", s=13, zorder=4, alpha=0.8)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("A. Long-Term α/β Memory (A/B dVal)\nN=16/arm, Protected After Wake 2", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("MBON_ab_only ΔValence (CS+ − CS−)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)

    # Panel B: Short-term γ(A/B) flips negative after reversal!
    ax = axes[1]; ax.set_facecolor("#0f172a")
    mg = [res["arms"][a]["gamma_AB_drate_mean"] for a in ARM_NAMES]
    sg = [res["arms"][a]["gamma_AB_drate_sd"] for a in ARM_NAMES]
    ax.bar(x, mg, yerr=sg, color=colors, alpha=0.86, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("B. Short-Term γ Memory (A/B)\nOpposes α/β After AB Reversal!", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("MBON_g_only ΔRate (Orig CS+ − CS−, Hz)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)

    # Panel C: Orthogonal C/D learned in γ, α/β untouched
    ax = axes[2]; ax.set_facecolor("#0f172a")
    w = 0.36
    mg_cd = [res["arms"][a]["gamma_CD_drate_mean"] for a in ARM_NAMES]
    sg_cd = [res["arms"][a]["gamma_CD_drate_sd"] for a in ARM_NAMES]
    mab_cd = [res["arms"][a]["ab_CD_drate_mean"] for a in ARM_NAMES]
    sab_cd = [res["arms"][a]["ab_CD_drate_sd"] for a in ARM_NAMES]
    ax.bar(x - w / 2, mg_cd, width=w, yerr=sg_cd, color="#38bdf8", alpha=0.88, capsize=3, label="γ lobe (C/D)")
    ax.bar(x + w / 2, mab_cd, width=w, yerr=sab_cd, color="#fbbf24", alpha=0.82, capsize=3, label="α/β lobe (C/D)")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("C. New Orthogonal Odor C/D Learning\nFast in γ, Protected in α/β", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("ΔRate (C/D CS+ − CS−, Hz)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    for a in axes:
        for sp_k in ("top", "right"):
            a.spines[sp_k].set_visible(False)
        for sp_k in ("bottom", "left"):
            a.spines[sp_k].set_color("#334155")

    fig.suptitle(
        f"Arc 3B exp_b3_03b — Powered Dual-Timescale Continual Learning (N=16/arm, G_B3={'PASS' if res['gate_g_b3']['pass'] else 'FAIL'})",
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

    c1_flags = np.asarray(([False] * 4 + [True] * 4) * 2, dtype=bool)
    arms_out: dict[str, Any] = {}
    print("\n=== POOLED N=16/ARM SUMMARY (Primary Endpoint: dVal_ab) ===")
    for aname in ARM_NAMES:
        def _cat(k: str) -> list[float]:
            return reps[0]["arms"][aname][k] + reps[1]["arms"][aname][k]
        av, ar, gr, gcd, acd = _cat("ab_AB_dval"), _cat("ab_AB_drate"), _cat("gamma_AB_drate"), _cat("gamma_CD_drate"), _cat("ab_CD_drate")
        arms_out[aname] = {
            "ab_AB_dval_mean": float(np.mean(av)), "ab_AB_dval_sd": float(np.std(av, ddof=1)), "ab_AB_dval_vals": av,
            "ab_AB_drate_mean": float(np.mean(ar)), "ab_AB_drate_sd": float(np.std(ar, ddof=1)), "ab_AB_drate_vals": ar,
            "gamma_AB_drate_mean": float(np.mean(gr)), "gamma_AB_drate_sd": float(np.std(gr, ddof=1)), "gamma_AB_drate_vals": gr,
            "gamma_CD_drate_mean": float(np.mean(gcd)), "gamma_CD_drate_sd": float(np.std(gcd, ddof=1)), "gamma_CD_drate_vals": gcd,
            "ab_CD_drate_mean": float(np.mean(acd)), "ab_CD_drate_sd": float(np.std(acd, ddof=1)), "ab_CD_drate_vals": acd,
        }
        a0 = arms_out[aname]
        print(
            f"  [{aname:30s}] α/β(A/B) dVal={a0['ab_AB_dval_mean']:+.3f}±{a0['ab_AB_dval_sd']:.3f} ({a0['ab_AB_drate_mean']:+5.2f} Hz) | "
            f"γ(A/B)={a0['gamma_AB_drate_mean']:+6.2f} Hz | γ(C/D)={a0['gamma_CD_drate_mean']:+6.2f} Hz | α/β(C/D)={a0['ab_CD_drate_mean']:+5.2f} Hz"
        )

    w_cd_ret = rtx._welch_d(arms_out["Consolidated_Wake2_CD"]["ab_AB_dval_vals"], arms_out["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"])
    w_cd_ret_cc = rtx._welch_d(*b2b._clone_center_vs_ctrl_n(arms_out["Consolidated_Wake2_CD"]["ab_AB_dval_vals"], arms_out["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"], c1_flags))
    w_cd_ret_dr = rtx._welch_d(arms_out["Consolidated_Wake2_CD"]["ab_AB_drate_vals"], arms_out["Unconsolidated_Wake2_AB_Rev"]["ab_AB_drate_vals"])
    w_cd_new = rtx._welch_d(arms_out["Consolidated_Wake2_CD"]["gamma_CD_drate_vals"], arms_out["Consolidated_NoInterference"]["gamma_CD_drate_vals"])
    w_rev_ret = rtx._welch_d(arms_out["Consolidated_Wake2_AB_Reversal"]["ab_AB_dval_vals"], arms_out["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"])
    w_rev_ret_cc = rtx._welch_d(*b2b._clone_center_vs_ctrl_n(arms_out["Consolidated_Wake2_AB_Reversal"]["ab_AB_dval_vals"], arms_out["Unconsolidated_Wake2_AB_Rev"]["ab_AB_dval_vals"], c1_flags))
    w_rev_ret_dr = rtx._welch_d(arms_out["Consolidated_Wake2_AB_Reversal"]["ab_AB_drate_vals"], arms_out["Unconsolidated_Wake2_AB_Rev"]["ab_AB_drate_vals"])
    w_rev_g = rtx._welch_d(arms_out["Consolidated_Wake2_AB_Reversal"]["gamma_AB_drate_vals"], arms_out["Consolidated_NoInterference"]["gamma_AB_drate_vals"])

    print("\n--- Pre-Registered Gate G_B3 Welch t-tests (N=16/arm) ---")
    print(f"  CD retains α/β(A/B) dVal       : Δ={w_cd_ret['delta']:+.4f}, d={w_cd_ret['d']:+5.2f}, p={w_cd_ret['p']:.2e} (cc p={w_cd_ret_cc['p']:.2e}, drate p={w_cd_ret_dr['p']:.2e})")
    print(f"  CD learns γ(C/D) vs NoIntf     : Δ={w_cd_new['delta']:+6.2f} Hz, d={w_cd_new['d']:+5.2f}, p={w_cd_new['p']:.2e}")
    print(f"  ABRev retains α/β(A/B) dVal    : Δ={w_rev_ret['delta']:+.4f}, d={w_rev_ret['d']:+5.2f}, p={w_rev_ret['p']:.2e} (cc p={w_rev_ret_cc['p']:.2e}, drate p={w_rev_ret_dr['p']:.2e})")
    print(f"  ABRev flips γ(A/B) vs NoIntf   : Δ={w_rev_g['delta']:+6.2f} Hz, d={w_rev_g['d']:+5.2f}, p={w_rev_g['p']:.2e}")

    ok_cd_ret = w_cd_ret["p"] < 0.01 and abs(w_cd_ret["d"]) >= 0.8 and w_cd_ret["delta"] > 0
    ok_cd_new = w_cd_new["p"] < 0.01 and abs(w_cd_new["d"]) >= 0.8 and w_cd_new["delta"] > 0
    ok_rev_ret = w_rev_ret["p"] < 0.01 and abs(w_rev_ret["d"]) >= 0.8 and w_rev_ret["delta"] > 0
    ok_rev_g = w_rev_g["p"] < 0.01 and abs(w_rev_g["d"]) >= 0.8 and w_rev_g["delta"] < 0
    g_b3_pass = bool(ok_cd_ret and ok_cd_new and ok_rev_ret and ok_rev_g)

    out = {
        "experiment": "exp_b3_03b_catastrophic_forgetting_powered",
        "connectome": "flywire_v783",
        "params": {"n_per_arm": 16, "seeds": [42, 1042], "primary_ab_endpoint": "dval"},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "replicates": reps,
        "arms": arms_out,
        "welch": {
            "cd_retains_ab_dval": w_cd_ret, "cd_retains_ab_dval_cc": w_cd_ret_cc, "cd_retains_ab_drate": w_cd_ret_dr,
            "cd_learns_gamma_drate": w_cd_new,
            "abrev_retains_ab_dval": w_rev_ret, "abrev_retains_ab_dval_cc": w_rev_ret_cc, "abrev_retains_ab_drate": w_rev_ret_dr,
            "abrev_flips_gamma_drate": w_rev_g,
        },
        "gate_g_b3": {
            "pass": g_b3_pass, "ok_cd_ret": bool(ok_cd_ret), "ok_cd_new": bool(ok_cd_new),
            "ok_rev_ret": bool(ok_rev_ret), "ok_rev_g": bool(ok_rev_g),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out)
    print(f"\n[G_B3 Verdict] PASS={g_b3_pass} (cd_ret={ok_cd_ret}, cd_new={ok_cd_new}, rev_ret={ok_rev_ret}, rev_g={ok_rev_g})")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
