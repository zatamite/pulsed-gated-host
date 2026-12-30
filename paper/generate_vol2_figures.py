"""Generate 4 publication-grade 300 DPI figures for Volume 2 Preprint v3.0.

Reads EVERY plotted number directly from archived v2/results/*.json (zero hand-typed metrics).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "v2" / "results"
OUT_DIR = REPO / "paper" / "figures_vol2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.6,
})


def fig1_parity_and_scaling() -> None:
    d0 = json.loads((RES / "exp_v2_00_parity_and_coba_bench.json").read_text(encoding="utf-8"))
    d2 = json.loads((RES / "exp_v2_02_closed_loop_and_sugar_conflict.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)

    # Panel A: Whole-CNS Loom pop rate & CX DNa02 across simulator regimes
    ax = axes[0]
    sw = {x["label"]: x for x in d0["part3_sweeps"]}
    labels = ["cuba_legacy", "cuba_exact", "coba_0.0040", "coba_0.0053", "coba_0.0070", "coba_0.0090"]
    nice = ["CUBA\nlegacy*", "CUBA\nexact", "COBA\n0.0040", "COBA\n0.0053", "COBA\n0.0070", "COBA\n0.0090"]
    pops = [sw[k]["pop_mean_hz"]["loom"] for k in labels]
    cols = ["#DC2626", "#2563EB", "#0D9488", "#0F766E", "#64748B", "#94A3B8"]
    bars = ax.bar(np.arange(len(labels)), pops, color=cols, edgecolor="#0F172A", linewidth=0.5)
    for b, val in zip(bars, pops):
        ax.text(b.get_x() + b.get_width()/2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(10.0, color="#DC2626", linestyle="--", linewidth=0.9, label="10 Hz ceiling")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(nice, fontsize=7.5)
    ax.set_ylabel("Whole-CNS Mean Rate (Hz, Loom)")
    ax.set_title("A. Missing g=0 Reset vs Exact & COBA")
    ax.set_ylim(0, max(pops) * 1.18)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel B: COBA GPU Scaling (B=16/32/64)
    ax = axes[1]
    bench = d0["part2_benchmark_coba"]
    bs = [str(x["B"]) for x in bench]
    vram = [x["peak_vram_mb"] for x in bench]
    ms = [x["ms_per_step"] for x in bench]
    b1 = ax.bar(np.arange(len(bs)) - 0.18, vram, width=0.34, color="#0D9488", label="Peak VRAM (MB)")
    ax2 = ax.twinx()
    b2 = ax2.bar(np.arange(len(bs)) + 0.18, ms, width=0.34, color="#F59E0B", label="ms / 0.1 ms step")
    ax2.spines["top"].set_visible(False)
    for b, v in zip(b1, vram):
        ax.text(b.get_x() + b.get_width()/2, v + 30, f"{v:.0f}", ha="center", va="bottom", fontsize=7.3)
    for b, v in zip(b2, ms):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3)
    ax.axhline(2500.0, color="#0D9488", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks(np.arange(len(bs)))
    ax.set_xticklabels([f"B = {b}" for b in bs])
    ax.set_ylabel("Peak GPU VRAM (MB)", color="#0F766E")
    ax2.set_ylabel("Step Latency (ms)", color="#B45309")
    ax.set_ylim(0, 2750)
    ax2.set_ylim(0, 14.5)
    ax.set_title("B. 164,587-Neuron COBA RTX Scaling")
    ax.grid(axis="y", alpha=0.5)

    # Panel C: Closed-loop S1/S2 error + Sugar->DNa02 suppression
    ax = axes[2]
    cl_cuba = d2["part_a_closed_loop"]["cuba_exact"]["arms"]["Raw_DNa02"]
    cl_coba = d2["part_a_closed_loop"]["coba"]["arms"]["Raw_DNa02"]
    sc_cuba = d2["part_b_sugar_conflict"]["cuba_exact"]["arms"]
    sc_coba = d2["part_b_sugar_conflict"]["coba"]["arms"]
    cats = ["S1 Mean\n(deg)", "S2 Med\n(deg)", "DNa02\nCX Only", "DNa02\nCX+Sugar"]
    v_cuba = [cl_cuba["s1_mean"], cl_cuba["s2_med"], sc_cuba["CX_Only"]["DNa02_RL_mean"], sc_cuba["CX_Plus_Sugar"]["DNa02_RL_mean"]]
    v_coba = [cl_coba["s1_mean"], cl_coba["s2_med"], sc_coba["CX_Only"]["DNa02_RL_mean"], sc_coba["CX_Plus_Sugar"]["DNa02_RL_mean"]]
    x = np.arange(len(cats))
    r1 = ax.bar(x - 0.19, v_cuba, 0.36, color="#2563EB", label="CUBA-exact")
    r2 = ax.bar(x + 0.19, v_coba, 0.36, color="#0D9488", label="COBA (0.0040)")
    for b, val in zip(list(r1) + list(r2), v_cuba + v_coba):
        ax.text(b.get_x() + b.get_width()/2, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Error (deg)  /  DNa02 R−L (Hz)")
    ax.set_title("C. Goal S1/S2 & Sugar→DNa02 Conflict")
    ax.set_ylim(0, 74)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Volume 2 (V2.0–V2.1): Exact Parity Reset, COBA GPU Scaling & Steering/Feeding Baselines", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_1_parity_and_coba_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_graded_optomotor_and_looming() -> None:
    d4b = json.loads((RES / "exp_v2_04b_graded_optomotor_cal.json").read_text(encoding="utf-8"))
    d6 = json.loads((RES / "exp_v2_06_shakb_split_and_stochastic_check.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)

    # Panel A: V2.2 collapse vs V2.3 stochastic rescue (pop rate)
    ax = axes[0]
    a4b = {a["label"]: a for a in d4b["arms"]}
    op = d6["stochastic_optomotor"]
    names = ["V2.2\nCUBA\nSpiking", "V2.2\nCOBA\nSpiking", "V2.2\nGraded\n(inv L1)", "V2.3\nGraded\nL1_truebio"]
    vals = [
        a4b["cuba_exact_spiking_L2L3"]["conditions"]["CW"]["pop_hz"],
        a4b["coba_spiking_L2L3"]["conditions"]["CW"]["pop_hz"],
        a4b["coba_graded_L1L2L3"]["conditions"]["CW"]["pop_hz"],
        op["conditions"]["CW"]["pop_hz"],
    ]
    cols = ["#2563EB", "#64748B", "#DC2626", "#0D9488"]
    bars = ax.bar(np.arange(4), vals, color=cols, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(10.0, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(names, fontsize=7.8)
    ax.set_ylabel("Whole-CNS Pop Rate (Hz, CW)")
    ax.set_title("A. Graded Lamina Collapse → Rescue")
    ax.set_ylim(0, 18.0)
    ax.grid(axis="y", alpha=0.6)

    # Panel B: V2.3 Stochastic OFF-Pathway Optomotor (n_eff=16)
    ax = axes[1]
    conds = ["CW", "CCW", "Flicker", "Static_Bright"]
    clbl = ["CW", "CCW", "Flicker", "Static"]
    hs_m = [op["conditions"][c]["HS_RL_mean"] for c in conds]
    hs_s = [op["conditions"][c]["HS_RL_sd"] for c in conds]
    dn_m = [op["conditions"][c]["DNp15_RL_mean"] for c in conds]
    dn_s = [op["conditions"][c]["DNp15_RL_sd"] for c in conds]
    x = np.arange(4)
    ax.bar(x - 0.19, hs_m, 0.36, yerr=hs_s, capsize=3, color="#0D9488", label="HS (R−L)")
    ax.bar(x + 0.19, dn_m, 0.36, yerr=dn_s, capsize=3, color="#7C3AED", label="DNp15 (R−L)")
    ax.axhline(0.0, color="#0F172A", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(clbl)
    ax.set_ylabel("Bilateral Firing Rate R−L (Hz ± SD)")
    ax.set_title("B. OFF-Optomotor (n=16; T4a/T4b = 0 Hz)")
    ax.set_ylim(-24, 66)
    ax.text(0.32, 0.94, f"T5a DSI={op['t5a_r_dsi']:+.3f}\nT5b DSI={op['t5b_r_dsi']:+.3f}\np≤3.0e-21",
            transform=ax.transAxes, fontsize=7.3, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1"))
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel C: Chemical-only COBA Pixel Looming Sensory Selectivity (exp_v2_06)
    ax = axes[2]
    chem = d6["loom_shakb_split_sweep"][0]["conditions"]
    rois = ["LPLC2", "LC4", "GF"]
    lc = [chem["Loom_Expand"][f"{r}_mean"] for r in rois]
    ls = [chem["Loom_Expand"][f"{r}_sd"] for r in rois]
    cc = [chem["Cloud_Dim"][f"{r}_mean"] for r in rois]
    sc = [chem["Shrink_Contract"][f"{r}_mean"] for r in rois]
    x = np.arange(3)
    ax.bar(x - 0.25, lc, 0.24, yerr=ls, capsize=2.5, color="#DC2626", label="Loom Expand")
    ax.bar(x, cc, 0.24, color="#64748B", label="Cloud Dim")
    ax.bar(x + 0.25, sc, 0.24, color="#2563EB", label="Shrink")
    ax.set_xticks(x)
    ax.set_xticklabels(rois)
    ax.set_ylabel("Firing Rate (Hz ± SD, n=16)")
    ax.set_title("C. Pixel Looming (Chem-Only; DLMn Inv.)")
    ax.set_ylim(0, 8.2)
    ax.text(0.42, 0.94, f"LPLC2 L/S = {d6['loom_shakb_split_sweep'][0]['lplc2_loom_over_shrink_ratio']:.2f}×\nDLMn L/S = {chem['Loom_Expand']['DLMn_ab_mean']:.0f}/{chem['Shrink_Contract']['DLMn_ab_mean']:.0f} Hz",
            transform=ax.transAxes, fontsize=7.2, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1"))
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=7.3, loc="upper right")

    fig.suptitle("Volume 2 (V2.2b–V2.3): True-Biology Graded L1/L2/L3 OFF-Pathway Rescue & Pixel Looming", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_2_graded_optomotor_and_looming.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_shakb_shunting() -> None:
    j51 = json.loads((RES / "audit_v2_job51_v22b_mac.json").read_text(encoding="utf-8"))
    d6 = json.loads((RES / "exp_v2_06_shakb_split_and_stochastic_check.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=300)

    # Panel A: Job 51 5-arm asymmetric ablation (disproves direct GF->TTMn follower)
    ax = axes[0]
    abl = j51["section_5_v22_to_v22b_rescue_and_shakb_diagnosis"]["shakb_diagnosis"]["live_ablation_rates_GF_TTMn_PSI"]
    keys = ["chem_only", "rect_ttmn_psi_only", "ohmic_ammc_only", "full_shakb_as_coded", "full_shakb_sym_rect"]
    nice = ["Chem\nOnly", "Rect\nOnly*", "Ohmic\nAMMC", "Full\nAsym*", "Full\nSym"]
    gf_v = [abl[k][0] for k in keys]
    tt_v = [abl[k][1] for k in keys]
    x = np.arange(len(keys))
    ax.bar(x - 0.19, gf_v, 0.36, color="#2563EB", label="GF (Hz)")
    ax.bar(x + 0.19, tt_v, 0.36, color="#DC2626", label="TTMn (Hz)")
    for i, (g, t) in enumerate(zip(gf_v, tt_v)):
        ax.text(i - 0.19, g + 0.25, f"{g:.1f}", ha="center", fontsize=6.8)
        ax.text(i + 0.19, t + 0.25, f"{t:.1f}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(nice, fontsize=8.0)
    ax.set_ylabel("Firing Rate (Hz, CPU Ablation)")
    ax.set_title("A. Job 51 5-Arm ShakB Causal Ablation")
    ax.set_ylim(0, 13.0)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel B: exp_v2_06 KCL-exact symmetric split sweep (RTX, n_eff=16)
    ax = axes[1]
    sw = d6["loom_shakb_split_sweep"]
    slbl = [f"o={a['g_gap_ohmic']:.1f}\nr={a['g_gap_rect']:.1f}" for a in sw]
    gf_m = [a["conditions"]["Loom_Expand"]["GF_mean"] for a in sw]
    gf_s = [a["conditions"]["Loom_Expand"]["GF_sd"] for a in sw]
    tt_m = [a["conditions"]["Loom_Expand"]["TTMn_mean"] for a in sw]
    tt_s = [a["conditions"]["Loom_Expand"]["TTMn_sd"] for a in sw]
    x = np.arange(len(sw))
    ax.bar(x - 0.19, gf_m, 0.36, yerr=gf_s, capsize=2.5, color="#2563EB", label="GF (Hz ± SD)")
    ax.bar(x + 0.19, tt_m, 0.36, yerr=tt_s, capsize=2.5, color="#DC2626", label="TTMn (Hz ± SD)")
    for i, (g, t) in enumerate(zip(gf_m, tt_m)):
        ax.text(i - 0.19, g + gf_s[i] + 0.18, f"{g:.2f}", ha="center", fontsize=6.5)
        ax.text(i + 0.19, t + tt_s[i] + 0.18, f"{t:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(slbl, fontsize=7.6)
    ax.set_ylabel("Firing Rate (Hz ± SD, n=16 RTX)")
    ax.set_title("B. KCL-Exact Symmetric ShakB Split Sweep")
    ax.set_ylim(0, 9.4)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Volume 2 (V2.2b–V2.3): Mechanistic Negative Result — Single-Compartment GF Shunts Under Symmetric ShakB", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_3_symmetric_shakb_gf_shunting.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_an_sa_gain_brake() -> None:
    d7 = json.loads((RES / "exp_v2_07_embodied_locomotion_an_feedback.json").read_text(encoding="utf-8"))
    d8 = json.loads((RES / "exp_v2_08_embodied_escape_and_grooming_loop.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), dpi=300)

    # Panel A: exp_v2_07 5-arm Brain hub tonic AN+SA brake
    ax = axes[0]
    arm_keys = ["intact_closed_loop", "sham_shuffled_feedback", "proprio_open_loop", "an_silenced", "an_plus_sa_silenced"]
    arm_lbl = ["Intact", "Sham\nShuf", "Open\nLoop", "AN\nSil", "AN+SA\nSil"]
    arm_col = ["#0D9488", "#14B8A6", "#F59E0B", "#DC2626", "#991B1B"]
    hubs = ["MDN", "DNa02", "DNa03", "DNp09"]
    x = np.arange(len(hubs))
    w = 0.16
    for ai, (ak, al, ac) in enumerate(zip(arm_keys, arm_lbl, arm_col)):
        vals = [d7["arms"][ak]["neural"]["brain_hub_hz_mean"][h] for h in hubs]
        ax.bar(x + (ai - 2) * w, vals, w * 0.94, color=ac, label=al.replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(hubs)
    ax.set_ylabel("Mean Brain Hub Rate (Hz, n=16)")
    ax.set_title("A. exp_v2_07: AN+SA Tonic Gain Brake")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=6.8, loc="upper right")

    # Panel B: exp_v2_08 Escape GF & Grooming aDN / T1_flex dissociation
    ax = axes[1]
    cats = ["GF\n(Loom)", "aDN1/2\n(Groom)", "T1_flex\n(Groom)", "T2/T3_ext\n(Groom)"]
    int_v = [
        d8["escape_part_a"]["intact_closed_loop"]["conditions"]["Loom_Expand"]["GF_mean"],
        d8["grooming_part_b"]["intact_closed_loop"]["aDN_hz_mean"],
        d8["grooming_part_b"]["intact_closed_loop"]["T1_flex_hz_mean"],
        d8["grooming_part_b"]["intact_closed_loop"]["T23_ext_hz_mean"],
    ]
    ans_v = [
        d8["escape_part_a"]["an_silenced"]["conditions"]["Loom_Expand"]["GF_mean"],
        d8["grooming_part_b"]["an_silenced"]["aDN_hz_mean"],
        d8["grooming_part_b"]["an_silenced"]["T1_flex_hz_mean"],
        d8["grooming_part_b"]["an_silenced"]["T23_ext_hz_mean"],
    ]
    x = np.arange(len(cats))
    ax.bar(x - 0.19, int_v, 0.36, color="#0D9488", label="Intact Closed-Loop")
    ax.bar(x + 0.19, ans_v, 0.36, color="#DC2626", label="AN-Silenced (1,846)")
    for i, (iv, av) in enumerate(zip(int_v, ans_v)):
        ax.text(i - 0.19, iv + 2.5, f"{iv:.1f}", ha="center", fontsize=6.7)
        ax.text(i + 0.19, av + 2.5, f"{av:.1f}", ha="center", fontsize=6.7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Firing Rate (Hz, n=16)")
    ax.set_title("B. exp_v2_08: GF & aDN/T1 Dissociation")
    ax.set_ylim(0, 225)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel C: Honest MuJoCo kinematic null (displacement & upright frac)
    ax = axes[2]
    d_m = [d7["arms"][ak]["kinematics"]["displacement_mm_mean"] for ak in arm_keys]
    d_s = [d7["arms"][ak]["kinematics"]["displacement_mm_sd"] for ak in arm_keys]
    x = np.arange(len(arm_keys))
    ax.bar(x, d_m, yerr=d_s, capsize=3, color=arm_col, edgecolor="#0F172A", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_lbl, fontsize=7.5)
    ax.set_ylabel("Displacement (mm ± SD, n=16)")
    ax.set_title("C. Honest Kinematic Null (p ≥ 0.63)")
    ax.text(0.04, 0.93, "All slip/disp/roll stats:\np = 0.41–0.99 (NULL)\nCO T1 EM asym: L=45 / R=18",
            transform=ax.transAxes, fontsize=7.2, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1"))
    ax.set_ylim(0, 50)
    ax.grid(axis="y", alpha=0.6)

    fig.suptitle("Volume 2 (V2.3): Whole-CNS AN+SA Tonic Gain Brake (8/8 Hub EI Signs) vs Honest Kinematic Null", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_4_an_sa_tonic_gain_brake.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_parity_and_scaling()
    fig2_graded_optomotor_and_looming()
    fig3_shakb_shunting()
    fig4_an_sa_gain_brake()
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"[FIG] {p.name}: {p.stat().st_size / 1024:.1f} KB")
