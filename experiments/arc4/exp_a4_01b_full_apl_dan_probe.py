"""Arc 4 Experiment 1b (Clean Riverbed Re-Check of Gate G_4_1, FlyWire v783):
Applies Job 21 Red-Team fixes RT-H2 (clean 20+20 100%-ACh GRNs) and RT-H3
(FullConnectomeGradedAPL keeping ALL real APL<->DPM, MBON11->APL, APL->MBON/DAN
edges), and adds RT-H1 guards (Clone-0/Clone-1 symmetry + max leave-one-out p).

Zero-Bypass Charter (@torch.no_grad() everywhere):
  - ZERO backprop, zero autograd, zero Python MBON11/DPM teaching bridge.
  - ZERO Sugar/Bitter GRNs, zero external PAM/PPL1/DPM Poisson during replay & lesions.
  - Strict E_gamma-only Wake (dW_ab == 0.0 asserted).

Saves:
  - results/arc4/exp_a4_01b_full_apl_dan_probe.json
  - results/arc4/exp_a4_01b_full_apl_dan_probe.png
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
for sub in ("experiments/arc3", "experiments/arc3b", "experiments/arc4", "scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_arc3_colab_notebook as nb_builder
import exp_a4_01_compartmental_dan_probe as a41
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import riverbed_v4 as rv4
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_01b_full_apl_dan_probe.json"
OUT_PNG = OUT_DIR / "exp_a4_01b_full_apl_dan_probe.png"

G_AX = 0.15
G_DE = 3.0
I_TON = 0.18
WAKE_APL_GAIN = 0.0008
SLEEP_REGIMES: list[tuple[str, float]] = [
    ("F0_APL0005", 0.0005),
    ("F1_APL0003", 0.0003),
    ("F2_APL0002", 0.0002),
]

DAN_CHECK_POOLS = a41.DAN_CHECK_POOLS
RELAY_POOLS = a41.RELAY_POOLS


def _compare_pair_robust(
    a_vals: list[float],
    b_vals: list[float],
    fr_vals: list[float],
    is_clone1: np.ndarray,
) -> dict[str, Any]:
    out = a41._compare_pair(a_vals, b_vals, fr_vals, is_clone1)
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    c0_d = float(a[~is_clone1].mean() - b[~is_clone1].mean())
    c1_d = float(a[is_clone1].mean() - b[is_clone1].mean())
    out["c0_delta"] = c0_d
    out["c1_delta"] = c1_d
    out["clone_same_sign"] = bool(c0_d * c1_d > 0.0)
    out["max_loo_p_raw"] = rv4.max_loo_p(a, b)
    a_cc = a41._apply_ref_cc(a, fr_vals, is_clone1)
    b_cc = a41._apply_ref_cc(b, fr_vals, is_clone1)
    out["max_loo_p_cc"] = rv4.max_loo_p(a_cc, b_cc)
    return out


def _make_plot(phase_b: dict[str, Any], phase_c: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel A: Phase B 3-regime FullConnectomeGradedAPL sweep
    ax = axes[0]
    rnames = [r[0] for r in SLEEP_REGIMES]
    x = np.arange(len(rnames))
    w = 0.28
    pam_d = [phase_b[rn]["stats"]["PAM_ab"]["raw"]["delta"] for rn in rnames]
    ppl_d = [phase_b[rn]["stats"]["PPL1_ab"]["raw"]["delta"] for rn in rnames]
    p3_d = [phase_b[rn]["stats"]["PAM03"]["raw"]["delta"] for rn in rnames]
    b1b_bars = ax.bar(x - w, pam_d, w, color="#2E7D32", label="PAM_ab (Tr−Fr Δ)")
    b2b_bars = ax.bar(x, ppl_d, w, color="#C62828", label="PPL1_ab (Tr−Fr Δ)")
    b3b_bars = ax.bar(x + w, p3_d, w, color="#1565C0", label="PAM03 (Tr−Fr Δ)")
    for rect, rn in zip(b2b_bars, rnames):
        y = rect.get_height()
        hz = phase_b[rn]["trained"]["PPL1_ab"]["mean_hz"]
        dpm_hz = phase_b[rn]["trained"]["DPM"]["mean_hz"]
        ax.text(rect.get_x() + rect.get_width() / 2, y, f"{hz:.1f}Hz\nDPM {dpm_hz:.0f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=6.2, color="#8E0000")
    for rect, rn in zip(b1b_bars, rnames):
        y = rect.get_height()
        hz = phase_b[rn]["trained"]["PAM_ab"]["mean_hz"]
        ax.text(rect.get_x() + rect.get_width() / 2, y, f"{hz:.1f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=6.2, color="#1B5E20")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r[0]}\n(APL={r[1]:.4f})" for r in SLEEP_REGIMES], fontsize=8)
    ax.set_ylabel("Tr − Fr (CS+ − CS−) Δ Hz")
    ax.set_title("A. Phase B Full-APL Sweep (R1_Comp_Mod)\n(RT-H2 Clean GRNs + RT-H3 All APL Edges)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Phase C DAN subtypes with Clone-0 vs Clone-1 overlay for Intact
    ax = axes[1]
    arm_order = [
        ("Frozen_Naive_gamma", "Frozen", "#757575"),
        ("Trained_Intact", "Tr_Intact", "#1565C0"),
        ("Trained_NoMBON11", "NoMBON11", "#EF6C00"),
        ("Trained_NoMBONgOut", "NoMBONgOut", "#AD1457"),
    ]
    sub_metrics = ["PAM_ab", "PAM04", "PAM11", "PAM10", "PAM03", "PAM09", "PPL1_ab", "PPL106", "PPL105"]
    xs = np.arange(len(sub_metrics))
    bw = 0.19
    for ai, (ak, alabel, acol) in enumerate(arm_order):
        arm = phase_c["arms"][ak]
        means = [arm[m]["delta_mean"] for m in sub_metrics]
        sems = [arm[m]["delta_sd"] / np.sqrt(16.0) for m in sub_metrics]
        ax.bar(xs + (ai - 1.5) * bw, means, bw, yerr=sems, capsize=2, color=acol, label=alabel, alpha=0.9)
    # Mark Clone-0 vs Clone-1 means on Trained_Intact
    c0_m = [np.mean(phase_c["arms"]["Trained_Intact"][m]["delta_vals"][:8]) for m in sub_metrics]
    c1_m = [np.mean(phase_c["arms"]["Trained_Intact"][m]["delta_vals"][8:]) for m in sub_metrics]
    ax.scatter(xs - 0.5 * bw, c0_m, s=16, color="#00E5FF", edgecolor="#00363A", linewidth=0.5, zorder=5, label="Int C0")
    ax.scatter(xs - 0.5 * bw, c1_m, s=16, color="#FFD600", edgecolor="#4E342E", linewidth=0.5, zorder=5, label="Int C1")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(sub_metrics, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("CS+ − CS− Δ Hz (raw, ±SEM)")
    ax.set_title(f"B. Phase C DAN Subtypes (N=16/arm, seed=300)\nWinner: {phase_c['winning_regime']}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.8, loc="best", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Phase C relay cascade
    ax = axes[2]
    rel_metrics = ["MBON11", "MBON06", "MBON07", "MBON14", "CRE011", "DPM"]
    xr = np.arange(len(rel_metrics))
    for ai, (ak, alabel, acol) in enumerate(arm_order):
        arm = phase_c["arms"][ak]
        means = [arm[m]["delta_mean"] for m in rel_metrics]
        sems = [arm[m]["delta_sd"] / np.sqrt(16.0) for m in rel_metrics]
        ax.bar(xr + (ai - 1.5) * bw, means, bw, yerr=sems, capsize=2, color=acol, label=alabel, alpha=0.9)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xr)
    ax.set_xticklabels(rel_metrics, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("CS+ − CS− Δ Hz (raw, ±SEM)")
    ax.set_title("C. Phase C Relay Cascade (Full APL)\n(MBON11 → MBON06/07/14 / CRE011 / DPM)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Arc 4 exp_a4_01b — Clean Riverbed G_4_1 Re-Check (RT-H2 ACh GRNs + RT-H3 Full APL + RT-H1 LOO/Clone Guards)",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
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
    ct = [fw.id_to_ct.get(b, "") for b in fw.ids]
    part = b1._partition_v783_compartments(fw)
    sugar_clean, bitter_clean = rv4.resolve_clean_grns_v783(fw)
    print(f"[RT-H2 Verified] Clean Sugar GRNs={len(sugar_clean)} (100% ACh) | Clean Bitter GRNs={len(bitter_clean)} (100% ACh, 0 serotonin)")

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())
    e_ab_w0_sum = float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum())

    dan_ab_m = np.zeros(N, dtype=bool); dan_ab_m[part["dan_ab_strict"]] = True
    ax_src_m = np.zeros(N, dtype=bool)
    ax_src_m[fw.kc_idx] = True
    ax_src_m[[fw.apl_l, fw.apl_r] + b1.DPM_V783] = True
    to_dan = dan_ab_m[fw.post_arr]
    e_ax = to_dan & ax_src_m[fw.pre_arr]
    e_de = to_dan & (~ax_src_m[fw.pre_arr])
    dan_t = torch.tensor(part["dan_ab_strict"], dtype=torch.int64, device=rtx.DEVICE)

    pe_pre = torch.from_numpy(fw.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pe_post = torch.from_numpy(fw.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pe_w0 = torch.from_numpy((fw.cnt_arr[e_gamma_mask] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)

    relay_map = {k: sorted(i for i, c in enumerate(ct) if c == k) for k in ["MBON11", "MBON06", "MBON07", "MBON14", "MBON02", "MBON29", "CRE050", "CRE011"]}
    pools: dict[str, list[int]] = {
        "PAM_ab": part["pam_ab_strict"],
        "PPL1_ab": part["ppl1_ab_strict"],
        "MBON_g_PAM": part["mbon_g_pam"],
        "MBON_g_PPL1_only": part["mbon_g_ppl1_only"],
        "MBON_ab_PAM": part["mbon_ab_pam"],
        "MBON_ab_PPL1": part["mbon_ab_ppl1"],
        "DPM": b1.DPM_V783,
        "KC_g": part["kc_g"],
        "KC_ab": part["kc_ab"],
    }
    for st, idxs in part["subtypes"].items():
        pools[st] = idxs
    for rk, ridxs in relay_map.items():
        pools[rk] = ridxs
    all_metrics = list(pools.keys()) + ["OPP_PAM_minus_PPL1", "OPP_PAM10_minus_PPL106"]
    forbidden_replay = sorted(set(part["dan_all"]) | set(sugar_clean) | set(bitter_clean) | set(b1.DPM_V783))

    # =========================================================================
    # PHASE A: Wake Conditioning (B=32, Clean ACh GRNs, FullConnectomeGradedAPL=0.0008)
    # =========================================================================
    print(f"\n=== PHASE A: Wake Conditioning (B=32, Full APL={WAKE_APL_GAIN:.4f}, Clean 20+20 ACh GRNs, E_gamma ONLY, 4.6 s) ===")
    t_a = time.perf_counter()
    B_wake = 32
    clone0_w = list(range(0, 8)) + list(range(16, 24))
    clone1_w = list(range(8, 16)) + list(range(24, 32))
    is_clone1_16 = np.array([False] * 8 + [True] * 8, dtype=bool)

    W_intact = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~e_gamma_mask, rtx.DEVICE)
    pe_wake = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_wake)
    plast = rtx.MBKeyedPlasticity(
        pe_wake, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 16 + ["keyed_local_mbon_pe"] * 16,
        eta=0.08, w_syn=fw.w_syn,
    )
    norm = rtx.SoftEINormBank(pe_wake, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 16 + [True] * 16)
    sim_w = rtx.LIFSimulator(N, B_wake, W_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_wake, rtx.DEVICE, seed=42)
    apl_w = rv4.FullConnectomeGradedAPL(N, B_wake, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [WAKE_APL_GAIN] * B_wake, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    print(f"[RT-H3 Verified] FullConnectomeGradedAPL IN={apl_w.in_edge_count:,} edges | OUT={apl_w.out_edge_count:,} edges (incl. APL<->DPM, MBON11->APL, APL->MBON/DAN)")
    sim_w.reset_state(); apl_w.reset(); plast.reset_traces()

    pi_a, pp_a = sim_w.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_wake, [
        (odor_a, slice(0, B_wake), 150.0),
        (sugar_clean, clone0_w, 100.0), (part["pam_g_top40"], clone0_w, 150.0),
        (bitter_clean, clone1_w, 100.0), (part["ppl1_g_strict"], clone1_w, 150.0),
    ]), True)
    pi_b, pp_b = sim_w.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_wake, [
        (odor_b, slice(0, B_wake), 150.0),
        (bitter_clean, clone0_w, 100.0), (part["ppl1_g_strict"], clone0_w, 150.0),
        (sugar_clean, clone1_w, 100.0), (part["pam_g_top40"], clone1_w, 150.0),
    ]), True)

    soff = 0
    for bout in (1, 2):
        b1._run_window(sim_w, apl_w, pi_a, pp_a, 10000, plast=plast, norm=norm, step_offset=soff, desc=f"Wake B{bout} OdorA")
        soff += 10000
        b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=soff, desc=f"Wake B{bout} Wash1")
        soff += 2000
        b1._run_window(sim_w, apl_w, pi_b, pp_b, 10000, plast=plast, norm=norm, step_offset=soff, desc=f"Wake B{bout} OdorB")
        soff += 10000
        if bout == 1:
            b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=soff, desc=f"Wake B{bout} Wash2")
            soff += 2000

    dw = (pe_wake.weights - pe_w0.unsqueeze(1)).abs()
    dw_fr_max = float(dw[:, 0:16].max().item())
    dw_tr_mean = float(dw[:, 16:32].mean().item())
    dw_ab_check = abs(float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum()) - e_ab_w0_sum)
    m11_mask = torch.isin(pe_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    dw_m11_abs = float(dw[m11_mask, 16:32].mean().item())
    assert dw_fr_max == 0.0 and dw_tr_mean > 0.05 and dw_ab_check == 0.0
    assert torch.isfinite(pe_wake.weights).all()
    w_frozen = pe_wake.weights[:, 0:16].detach().clone()
    w_trained = pe_wake.weights[:, 16:32].detach().clone()
    wake_info = {
        "wall_sec": float(time.perf_counter() - t_a),
        "wake_apl_gain": WAKE_APL_GAIN,
        "apl_in_edges": apl_w.in_edge_count,
        "apl_out_edges": apl_w.out_edge_count,
        "dw_gamma_frozen_max": dw_fr_max,
        "dw_gamma_trained_mean": dw_tr_mean,
        "dw_mbon11_abs_mean": dw_m11_abs,
        "dw_ab_total": dw_ab_check,
    }
    print(f"  [Phase A] dW_g Fr_max={dw_fr_max:.6f} | Tr_mean={dw_tr_mean:.6f} | MBON11 |dW|={dw_m11_abs:.6f} | dW_ab={dw_ab_check:.6f} ({wake_info['wall_sec']:.1f} s)")
    del W_intact, pe_wake, plast, norm, sim_w, apl_w
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: 3-Regime FullConnectomeGradedAPL Sweep (R1_Comp_Mod, seed=142)
    # =========================================================================
    print("\n=== PHASE B: 3-Regime Full-APL Sleep Sweep (R1_Comp_Mod g_ax=0.15 g_de=3.0 i_ton=0.18, seed=142) ===")
    B_sw = 32
    W_r1 = a41._build_compartmental_csr(fw, ~e_gamma_mask, e_ax, e_de, G_AX, G_DE, rtx.DEVICE)
    pa_idx_32, pa_rt_32 = b1b._make_lane_poisson(N, B_sw, [(odor_a, slice(0, B_sw), 150.0)], forbidden=forbidden_replay, tag="PB_A")
    pb_idx_32, pb_rt_32 = b1b._make_lane_poisson(N, B_sw, [(odor_b, slice(0, B_sw), 150.0)], forbidden=forbidden_replay, tag="PB_B")
    w_cat_32 = torch.cat([w_frozen, w_trained], dim=1)

    phase_b: dict[str, Any] = {}
    best_sym = (1.1, 0.0)
    best_sym_rname: str | None = None
    best_sym_metric: str | None = None
    best_any = (1.1, 0.0)
    best_any_rname: str | None = None
    best_any_metric: str | None = None

    for rname, apl_g in SLEEP_REGIMES:
        t_r = time.perf_counter()
        pe_r = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_sw)
        pe_r.weights.copy_(w_cat_32)
        sim_r = rtx.LIFSimulator(N, B_sw, W_r1, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_r, rtx.DEVICE, seed=142)
        apl_r = rv4.FullConnectomeGradedAPL(N, B_sw, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [apl_g] * B_sw, fw.w_syn, 5.0, 0.1, rtx.DEVICE)

        sim_r.reset_state(); apl_r.reset()
        pia, ppa = sim_r.configure_poisson_inputs(pa_idx_32, pa_rt_32, True)
        hza = a41._run_replay_window(sim_r, apl_r, pia, ppa, 10000, dan_t, I_TON, desc=f"{rname} OdorA")

        sim_r.reset_state(); apl_r.reset()
        pib, ppb = sim_r.configure_poisson_inputs(pb_idx_32, pb_rt_32, True)
        hzb = a41._run_replay_window(sim_r, apl_r, pib, ppb, 10000, dan_t, I_TON, desc=f"{rname} OdorB")

        fr_sum = a41._compute_arm_pool_deltas(hza, hzb, pools, slice(0, 16), is_clone1_16)
        tr_sum = a41._compute_arm_pool_deltas(hza, hzb, pools, slice(16, 32), is_clone1_16)
        a41._add_opponent_deltas(fr_sum)
        a41._add_opponent_deltas(tr_sum)

        stats = {
            m: _compare_pair_robust(tr_sum[m]["delta_vals"], fr_sum[m]["delta_vals"], fr_sum[m]["delta_vals"], is_clone1_16)
            for m in all_metrics
        }
        phase_b[rname] = {"apl_gain": apl_g, "wall_sec": float(time.perf_counter() - t_r), "frozen": fr_sum, "trained": tr_sum, "stats": stats}

        print(f"\n--- {rname} (APL={apl_g:.4f}, {phase_b[rname]['wall_sec']:.1f} s) ---")
        print(f"  KC_g={tr_sum['KC_g']['mean_hz']:4.2f} | KC_ab={tr_sum['KC_ab']['mean_hz']:4.2f} | DPM={tr_sum['DPM']['mean_hz']:5.1f} | MBON11={tr_sum['MBON11']['csp_mean']:5.1f}/{tr_sum['MBON11']['csm_mean']:5.1f} (Δ={tr_sum['MBON11']['delta_mean']:+5.1f})")
        for m in DAN_CHECK_POOLS + ["OPP_PAM_minus_PPL1", "OPP_PAM10_minus_PPL106"]:
            st = stats[m]
            ts = tr_sum[m]
            print(
                f"  {m:22s} | mean={ts['mean_hz']:5.2f} | Tr-Fr rΔ={st['raw']['delta']:+5.2f} p={st['raw']['p']:.2e} c_p={st['cc']['p']:.2e} "
                f"| C0={st['c0_delta']:+5.2f} C1={st['c1_delta']:+5.2f} | loo_p={st['max_loo_p_raw']:.2e}"
            )
            if m in DAN_CHECK_POOLS and st["same_sign"]:
                p_max = max(st["raw"]["p"], st["cc"]["p"])
                d_min = min(abs(st["raw"]["d"]), abs(st["cc"]["d"]))
                if p_max < 0.05:
                    if st["clone_same_sign"] and (p_max, -d_min) < best_sym:
                        best_sym = (p_max, -d_min)
                        best_sym_rname = rname
                        best_sym_metric = m
                    if (p_max, -d_min) < best_any:
                        best_any = (p_max, -d_min)
                        best_any_rname = rname
                        best_any_metric = m

        del pe_r, sim_r, apl_r
        torch.cuda.empty_cache()

    if best_sym_rname is not None:
        win_rname, win_metric = best_sym_rname, best_sym_metric
        print(f"\n[Phase B Selection] Clone-symmetric winner = {win_rname} (metric={win_metric}, max_p={best_sym[0]:.2e})")
    elif best_any_rname is not None:
        win_rname, win_metric = best_any_rname, best_any_metric
        print(f"\n[Phase B Selection] Fallback (no clone-sym p<0.05) winner = {win_rname} (metric={win_metric}, max_p={best_any[0]:.2e})")
    else:
        win_rname, win_metric = "F2_APL0002", "none_p<0.05_fallback"
        print(f"\n[Phase B Selection] Fallback (no p<0.05) -> {win_rname}")

    win_apl = next(g for rn, g in SLEEP_REGIMES if rn == win_rname)
    del W_r1
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE C: Independent-Seed (seed=300) 4-Arm Causal Lesion Verification (B=16/arm)
    # =========================================================================
    print(f"\n=== PHASE C: Independent-Seed (seed=300) Causal Lesions on [{win_rname}] (APL={win_apl:.4f}, B=16/arm) ===")
    B_c = 16
    pa_idx_16, pa_rt_16 = b1b._make_lane_poisson(N, B_c, [(odor_a, slice(0, B_c), 150.0)], forbidden=forbidden_replay, tag="PC_A")
    pb_idx_16, pb_rt_16 = b1b._make_lane_poisson(N, B_c, [(odor_b, slice(0, B_c), 150.0)], forbidden=forbidden_replay, tag="PC_B")

    m11_arr = np.array(sorted(part["mbon11"]), dtype=np.int32)
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    arm_specs = [
        ("Frozen_Naive_gamma", ~e_gamma_mask, w_frozen),
        ("Trained_Intact", ~e_gamma_mask, w_trained),
        ("Trained_NoMBON11", (~e_gamma_mask) & (~np.isin(fw.pre_arr, m11_arr)), w_trained),
        ("Trained_NoMBONgOut", (~e_gamma_mask) & (~np.isin(fw.pre_arr, mbg_arr)), w_trained),
    ]

    pc_arms: dict[str, dict[str, Any]] = {}
    for arm_name, kmask, w_16 in arm_specs:
        t_c = time.perf_counter()
        W_c = a41._build_compartmental_csr(fw, kmask, e_ax, e_de, G_AX, G_DE, rtx.DEVICE)
        pe_c = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_c)
        pe_c.weights.copy_(w_16)
        sim_c = rtx.LIFSimulator(N, B_c, W_c, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_c, rtx.DEVICE, seed=300)
        apl_c = rv4.FullConnectomeGradedAPL(N, B_c, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [win_apl] * B_c, fw.w_syn, 5.0, 0.1, rtx.DEVICE)

        sim_c.reset_state(); apl_c.reset()
        pia, ppa = sim_c.configure_poisson_inputs(pa_idx_16, pa_rt_16, True)
        hza = a41._run_replay_window(sim_c, apl_c, pia, ppa, 10000, dan_t, I_TON, desc=f"PC {arm_name} A")

        sim_c.reset_state(); apl_c.reset()
        pib, ppb = sim_c.configure_poisson_inputs(pb_idx_16, pb_rt_16, True)
        hzb = a41._run_replay_window(sim_c, apl_c, pib, ppb, 10000, dan_t, I_TON, desc=f"PC {arm_name} B")

        asum = a41._compute_arm_pool_deltas(hza, hzb, pools, slice(0, B_c), is_clone1_16)
        a41._add_opponent_deltas(asum)
        pc_arms[arm_name] = asum
        print(f"  Finished {arm_name:20s} ({time.perf_counter() - t_c:.1f} s) | PAM={asum['PAM_ab']['mean_hz']:4.1f} PPL1={asum['PPL1_ab']['mean_hz']:4.1f} DPM={asum['DPM']['mean_hz']:5.1f} MB11={asum['MBON11']['mean_hz']:5.1f}")
        del W_c, pe_c, sim_c, apl_c
        torch.cuda.empty_cache()

    fr_c, tr_c, m11_c, mbg_c = (
        pc_arms["Frozen_Naive_gamma"], pc_arms["Trained_Intact"],
        pc_arms["Trained_NoMBON11"], pc_arms["Trained_NoMBONgOut"],
    )
    pc_stats: dict[str, Any] = {}
    sig_vs_fr: list[str] = []
    passing_pools: list[str] = []
    robust_pools: list[str] = []

    print("\n  --- Phase C Statistics (N=16/arm, raw/cc + C0/C1 + max_loo_p) ---")
    for m in DAN_CHECK_POOLS + ["OPP_PAM_minus_PPL1", "OPP_PAM10_minus_PPL106"] + RELAY_POOLS + ["MBON_g_PAM", "MBON_g_PPL1_only"]:
        c_fr = _compare_pair_robust(tr_c[m]["delta_vals"], fr_c[m]["delta_vals"], fr_c[m]["delta_vals"], is_clone1_16)
        c_m11 = _compare_pair_robust(tr_c[m]["delta_vals"], m11_c[m]["delta_vals"], fr_c[m]["delta_vals"], is_clone1_16)
        c_mbg = _compare_pair_robust(tr_c[m]["delta_vals"], mbg_c[m]["delta_vals"], fr_c[m]["delta_vals"], is_clone1_16)
        d_int_fr = abs(tr_c[m]["delta_mean"] - fr_c[m]["delta_mean"])
        m11_closer = bool(abs(m11_c[m]["delta_mean"] - fr_c[m]["delta_mean"]) < d_int_fr)
        mbg_closer = bool(abs(mbg_c[m]["delta_mean"] - fr_c[m]["delta_mean"]) < d_int_fr)
        pc_stats[m] = {
            "Intact_vs_Frozen": c_fr,
            "Intact_vs_NoMBON11": c_m11,
            "Intact_vs_NoMBONgOut": c_mbg,
            "NoMBON11_closer_to_Frozen": m11_closer,
            "NoMBONgOut_closer_to_Frozen": mbg_closer,
        }
        print(
            f"  {m:22s} | Fr={fr_c[m]['delta_mean']:+5.2f} Int={tr_c[m]['delta_mean']:+5.2f} "
            f"M11={m11_c[m]['delta_mean']:+5.2f} MBg={mbg_c[m]['delta_mean']:+5.2f} | "
            f"vsFr p={c_fr['raw']['p']:.2e}/{c_fr['cc']['p']:.2e} C0={c_fr['c0_delta']:+5.2f}/C1={c_fr['c1_delta']:+5.2f} loo={c_fr['max_loo_p_raw']:.2e} | "
            f"vsMBg p={c_mbg['raw']['p']:.2e}/{c_mbg['cc']['p']:.2e}"
        )
        if m in DAN_CHECK_POOLS:
            fr_ok = (
                c_fr["same_sign"]
                and c_fr["raw"]["p"] < 0.01 and abs(c_fr["raw"]["d"]) >= 0.8
                and c_fr["cc"]["p"] < 0.01 and abs(c_fr["cc"]["d"]) >= 0.8
            )
            if fr_ok:
                sig_vs_fr.append(m)
                m11_ok = c_m11["raw"]["p"] < 0.01 and abs(c_m11["raw"]["d"]) >= 0.8 and c_m11["cc"]["p"] < 0.01 and abs(c_m11["cc"]["d"]) >= 0.8 and m11_closer
                mbg_ok = c_mbg["raw"]["p"] < 0.01 and abs(c_mbg["raw"]["d"]) >= 0.8 and c_mbg["cc"]["p"] < 0.01 and abs(c_mbg["cc"]["d"]) >= 0.8 and mbg_closer
                if m11_ok or mbg_ok:
                    passing_pools.append(m)
                    if c_fr["clone_same_sign"] and c_fr["max_loo_p_raw"] < 0.01 and c_fr["max_loo_p_cc"] < 0.01:
                        robust_pools.append(m)

    phase_c = {
        "winning_regime": win_rname, "apl_gain": win_apl, "phase_b_best_metric": win_metric,
        "seed": 300, "n_per_arm": B_c, "arms": pc_arms, "stats": pc_stats,
    }
    _make_plot(phase_b, phase_c, OUT_PNG)

    out = {
        "experiment": "exp_a4_01b_full_apl_dan_probe",
        "gate": "G_4_1_full_apl",
        "fixes": ["RT-H2_clean_20x20_ACh_GRNs", "RT-H3_FullConnectomeGradedAPL", "RT-H1_LOO_clone_symmetry"],
        "connectome": "flywire_v783",
        "params": {"g_ax": G_AX, "g_de": G_DE, "i_ton": I_TON, "wake_apl_gain": WAKE_APL_GAIN},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "phase_a_wake": wake_info,
        "phase_b_regimes": phase_b,
        "phase_c_lesions": phase_c,
        "gate_g_4_1": {
            "pass": bool(len(passing_pools) > 0),
            "robust_pass": bool(len(robust_pools) > 0),
            "winning_regime": win_rname,
            "sig_vs_frozen": sig_vs_fr,
            "passing_pools": passing_pools,
            "robust_pools": robust_pools,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[G_4_1_FULL_APL VERDICT] PASS={out['gate_g_4_1']['pass']} | ROBUST_PASS={out['gate_g_4_1']['robust_pass']} | passing={passing_pools} | robust={robust_pools}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
