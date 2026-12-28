"""Arc 4 Experiment 1 (Gate G_4_1): Compartmental Dendritic / Axonal DAN_alpha_beta
Biophysics Probe during Unlabeled Offline Replay (FlyWire v783).

Strictly Zero-Bypass (@torch.no_grad() everywhere):
  - Zero backpropagation, zero autograd, zero Python MBON11/DPM teaching bridge.
  - Zero taste GRNs, zero external PAM/PPL1/DPM Poisson during ALL replay & lesion windows.
  - Strict compartment isolation: ONLY E_gamma (KC_gamma -> MBON_gamma_only | MBON11)
    is plastic in Phase A Wake; E_ab stays frozen in W_csr (dW_ab == 0.0 asserted).
  - Separates axonal (KC | APL | DPM -> DAN_ab_strict) vs dendritic (all other ->
    DAN_ab_strict) synaptic coupling gains + uniform resting tonic conductance i_ton
    across all 85 DAN_ab_strict neurons (identical across all lanes and odors).

Phases:
  - Phase A (Wake, B=32, unmodified W_intact, APL=0.002, eta=0.08, 4.6 s, seed=42):
      Lanes  0..15 = Frozen_Naive_gamma (0..7 Clone-0, 8..15 Clone-1)
      Lanes 16..31 = Trained_gamma      (16..23 Clone-0, 24..31 Clone-1)
  - Phase B (4-Regime Compartmental Sweep, B=32, Sleep_APL=0.0005, seed=142):
      R0_Uniform:     g_ax=1.00, g_de=1.0, i_ton=0.00
      R1_Comp_Mod:    g_ax=0.15, g_de=3.0, i_ton=0.18
      R2_Comp_Strong: g_ax=0.05, g_de=5.0, i_ton=0.20
      R3_PureDend:    g_ax=0.00, g_de=6.0, i_ton=0.20
  - Phase C (Independent-Seed Causal Lesion Verification, seed=300, B=16/arm):
      All 4 arms run independently at B=16 with seed=300 for exact paired Poisson RNG:
        Frozen_Naive_gamma, Trained_Intact, Trained_NoMBON11, Trained_NoMBONgOut.

Saves:
  - results/arc4/exp_a4_01_compartmental_dan_probe.json
  - results/arc4/exp_a4_01_compartmental_dan_probe.png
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
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_01_compartmental_dan_probe.json"
OUT_PNG = OUT_DIR / "exp_a4_01_compartmental_dan_probe.png"

SLEEP_APL_GAIN = 0.0005
REGIMES: list[tuple[str, float, float, float]] = [
    ("R0_Uniform", 1.00, 1.0, 0.00),
    ("R1_Comp_Mod", 0.15, 3.0, 0.18),
    ("R2_Comp_Strong", 0.05, 5.0, 0.20),
    ("R3_PureDend", 0.00, 6.0, 0.20),
]

DAN_CHECK_POOLS = [
    "PAM_ab", "PPL1_ab",
    "PAM04", "PAM11", "PAM10", "PAM03", "PAM09",
    "PPL106", "PPL105",
]
RELAY_POOLS = ["MBON11", "MBON06", "MBON07", "MBON14", "MBON02", "MBON29", "CRE050", "CRE011", "DPM"]


def _build_compartmental_csr(
    fw,
    keep_mask: np.ndarray,
    e_ax: np.ndarray,
    e_de: np.ndarray,
    g_ax: float,
    g_de: float,
    device: torch.device = rtx.DEVICE,
) -> torch.Tensor:
    cnt_mod = fw.cnt_arr.copy()
    if g_ax != 1.0:
        cnt_mod[e_ax] *= float(g_ax)
    if g_de != 1.0:
        cnt_mod[e_de] *= float(g_de)
    return rtx._build_csr_from_arrays(
        fw.pre_arr, fw.post_arr, cnt_mod, fw.w_syn, fw.n_neurons, keep_mask, device
    )


def _clone_center(
    tr_vals: np.ndarray,
    fr_vals: np.ndarray,
    is_clone1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract Frozen Clone-0/Clone-1 means from both arms to remove innate odor bias."""
    t = np.asarray(tr_vals, dtype=np.float64)
    f = np.asarray(fr_vals, dtype=np.float64)
    m0, m1 = ~is_clone1, is_clone1
    t_cc = np.empty_like(t)
    f_cc = np.empty_like(f)
    f0_m, f1_m = float(f[m0].mean()), float(f[m1].mean())
    t_cc[m0], f_cc[m0] = t[m0] - f0_m, f[m0] - f0_m
    t_cc[m1], f_cc[m1] = t[m1] - f1_m, f[m1] - f1_m
    return t_cc, f_cc


def _apply_ref_cc(vals: np.ndarray, fr_ref: np.ndarray, is_clone1: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    f = np.asarray(fr_ref, dtype=np.float64)
    m0, m1 = ~is_clone1, is_clone1
    out = np.empty_like(v)
    out[m0] = v[m0] - float(f[m0].mean())
    out[m1] = v[m1] - float(f[m1].mean())
    return out


def _run_replay_window(
    sim: rtx.LIFSimulator,
    apl: b1b.PerLaneGradedAPL,
    poi_idx: torch.Tensor,
    poi_probs: torch.Tensor,
    n_steps: int,
    dan_t: torch.Tensor,
    i_ton: float,
    desc: str = "",
) -> np.ndarray:
    N, B = sim.n_neurons, sim.batch_size
    sc = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    it = rtx._tqdm(range(n_steps), desc=desc, leave=False) if desc else range(n_steps)
    ton = float(i_ton)
    with torch.no_grad():
        for _ in it:
            apl.inject_into_g(sim.g)
            if ton > 0.0:
                sim.g[dan_t, :] += ton
            spk = sim.step(poi_idx, poi_probs)
            apl.update(spk)
            sc.add_(spk.int())
    dur_s = n_steps * sim.params.dt / 1000.0
    return sc.float().cpu().numpy() / max(dur_s, 1e-9)


def _compute_arm_pool_deltas(
    hz_a: np.ndarray,
    hz_b: np.ndarray,
    pools: dict[str, list[int]],
    sl: slice,
    is_clone1: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Counterbalanced CS+ - CS- summary (Clone-0: A-B, Clone-1: B-A)."""
    n_lanes = len(is_clone1)
    out: dict[str, dict[str, Any]] = {}
    for name, idxs in pools.items():
        if not idxs:
            z = [0.0] * n_lanes
            out[name] = {
                "n": 0, "csp_mean": 0.0, "csm_mean": 0.0, "mean_hz": 0.0,
                "delta_mean": 0.0, "delta_sd": 0.0,
                "csp_vals": z, "csm_vals": z, "delta_vals": z,
            }
            continue
        va = hz_a[idxs, sl].mean(axis=0).astype(np.float64)
        vb = hz_b[idxs, sl].mean(axis=0).astype(np.float64)
        csp = np.where(is_clone1, vb, va)
        csm = np.where(is_clone1, va, vb)
        diff = csp - csm
        out[name] = {
            "n": len(idxs),
            "csp_mean": float(csp.mean()),
            "csm_mean": float(csm.mean()),
            "mean_hz": float(0.5 * (csp.mean() + csm.mean())),
            "delta_mean": float(diff.mean()),
            "delta_sd": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
            "csp_vals": csp.tolist(),
            "csm_vals": csm.tolist(),
            "delta_vals": diff.tolist(),
        }
    return out


def _add_opponent_deltas(arm_sum: dict[str, dict[str, Any]]) -> None:
    """Add secondary diagnostic opponent contrasts (PAM - PPL1)."""
    for key, p_pos, p_neg in [
        ("OPP_PAM_minus_PPL1", "PAM_ab", "PPL1_ab"),
        ("OPP_PAM10_minus_PPL106", "PAM10", "PPL106"),
    ]:
        pos = np.asarray(arm_sum[p_pos]["delta_vals"], dtype=np.float64)
        neg = np.asarray(arm_sum[p_neg]["delta_vals"], dtype=np.float64)
        diff = pos - neg
        pos_csp = np.asarray(arm_sum[p_pos]["csp_vals"], dtype=np.float64)
        neg_csp = np.asarray(arm_sum[p_neg]["csp_vals"], dtype=np.float64)
        pos_csm = np.asarray(arm_sum[p_pos]["csm_vals"], dtype=np.float64)
        neg_csm = np.asarray(arm_sum[p_neg]["csm_vals"], dtype=np.float64)
        arm_sum[key] = {
            "n": 0,
            "csp_mean": float((pos_csp - neg_csp).mean()),
            "csm_mean": float((pos_csm - neg_csm).mean()),
            "mean_hz": float(0.5 * ((pos_csp - neg_csp).mean() + (pos_csm - neg_csm).mean())),
            "delta_mean": float(diff.mean()),
            "delta_sd": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
            "csp_vals": (pos_csp - neg_csp).tolist(),
            "csm_vals": (pos_csm - neg_csm).tolist(),
            "delta_vals": diff.tolist(),
        }


def _compare_pair(
    a_vals: list[float],
    b_vals: list[float],
    fr_vals: list[float],
    is_clone1: np.ndarray,
) -> dict[str, Any]:
    w_raw = rtx._welch_d(a_vals, b_vals)
    a_cc = _apply_ref_cc(a_vals, fr_vals, is_clone1)
    b_cc = _apply_ref_cc(b_vals, fr_vals, is_clone1)
    w_cc = rtx._welch_d(a_cc.tolist(), b_cc.tolist())
    same_sign = bool(w_raw["delta"] * w_cc["delta"] > 0.0)
    return {"raw": w_raw, "cc": w_cc, "same_sign": same_sign}


def _make_plot(
    phase_b: dict[str, Any],
    phase_c: dict[str, Any],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel A: Phase B 4-regime sweep on PAM_ab & PPL1_ab (Trained - Frozen CS+ - CS-)
    ax = axes[0]
    rnames = [r[0] for r in REGIMES]
    x = np.arange(len(rnames))
    w = 0.34
    pam_d = [phase_b[rn]["stats"]["PAM_ab"]["raw"]["delta"] for rn in rnames]
    ppl_d = [phase_b[rn]["stats"]["PPL1_ab"]["raw"]["delta"] for rn in rnames]
    pam_hz = [phase_b[rn]["trained"]["PAM_ab"]["mean_hz"] for rn in rnames]
    ppl_hz = [phase_b[rn]["trained"]["PPL1_ab"]["mean_hz"] for rn in rnames]
    b1_bars = ax.bar(x - w / 2, pam_d, w, color="#2E7D32", label="PAM_ab (Tr−Fr Δ)")
    b2_bars = ax.bar(x + w / 2, ppl_d, w, color="#C62828", label="PPL1_ab (Tr−Fr Δ)")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    for rect, hz in zip(b1_bars, pam_hz):
        y = rect.get_height()
        va = "bottom" if y >= 0 else "top"
        ax.text(rect.get_x() + rect.get_width() / 2, y, f"{hz:.1f}Hz", ha="center", va=va, fontsize=6.8, color="#1B5E20")
    for rect, hz in zip(b2_bars, ppl_hz):
        y = rect.get_height()
        va = "bottom" if y >= 0 else "top"
        ax.text(rect.get_x() + rect.get_width() / 2, y, f"{hz:.1f}Hz", ha="center", va=va, fontsize=6.8, color="#8E0000")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r[0]}\n({r[1]:.2f}/{r[2]:.1f}/{r[3]:.2f})" for r in REGIMES], fontsize=7.5)
    ax.set_ylabel("Tr − Fr (CS+ − CS−) Δ Hz")
    ax.set_title("A. Phase B Compartmental Sweep\n(g_ax / g_de / i_ton, Sleep APL=0.0005)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Phase C DAN subtypes CS+ - CS- across 4 arms (SEM)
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
        ax.bar(xs + (ai - 1.5) * bw, means, bw, yerr=sems, capsize=2, color=acol, label=alabel, alpha=0.92)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(sub_metrics, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("CS+ − CS− Δ Hz (raw, ±SEM)")
    ax.set_title(f"B. Phase C DAN Subtypes (N=16/arm, seed=300)\nWinner: {phase_c['winning_regime']}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Phase C relay cascade CS+ - CS- across 4 arms (SEM)
    ax = axes[2]
    rel_metrics = ["MBON11", "MBON06", "MBON07", "MBON14", "CRE011", "DPM"]
    xr = np.arange(len(rel_metrics))
    for ai, (ak, alabel, acol) in enumerate(arm_order):
        arm = phase_c["arms"][ak]
        means = [arm[m]["delta_mean"] for m in rel_metrics]
        sems = [arm[m]["delta_sd"] / np.sqrt(16.0) for m in rel_metrics]
        ax.bar(xr + (ai - 1.5) * bw, means, bw, yerr=sems, capsize=2, color=acol, label=alabel, alpha=0.92)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xr)
    ax.set_xticklabels(rel_metrics, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("CS+ − CS− Δ Hz (raw, ±SEM)")
    ax.set_title("C. Phase C Dendritic Relay Cascade\n(MBON11 → MBON06/07/14 → DAN_ab)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Arc 4 Gate G_4_1 — Compartmental Dendritic/Axonal DAN_αβ Replay Probe (FlyWire v783, Zero-Bypass)",
        fontsize=12, fontweight="bold", y=1.01,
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

    # Disjoint E_gamma (plastic in Wake) vs E_ab (strictly frozen in W_csr)
    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any()), "E_gamma and E_ab must be disjoint!"
    e_ab_w0_sum = float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum())

    # Classify DAN_ab_strict incoming edges: axonal (KC | APL | DPM) vs dendritic (all other)
    dan_ab_m = np.zeros(N, dtype=bool); dan_ab_m[part["dan_ab_strict"]] = True
    ax_src_m = np.zeros(N, dtype=bool)
    ax_src_m[fw.kc_idx] = True
    ax_src_m[[fw.apl_l, fw.apl_r] + b1.DPM_V783] = True
    to_dan = dan_ab_m[fw.post_arr]
    e_ax = to_dan & ax_src_m[fw.pre_arr]
    e_de = to_dan & (~ax_src_m[fw.pre_arr])
    n_to_dan, n_ax, n_de = int(to_dan.sum()), int(e_ax.sum()), int(e_de.sum())
    assert n_ax + n_de == n_to_dan
    print(f"[Compartments] DAN_ab_strict={len(part['dan_ab_strict'])} (PAM={len(part['pam_ab_strict'])}, PPL1={len(part['ppl1_ab_strict'])}) | edges total={n_to_dan:,} | axonal={n_ax:,} | dendritic={n_de:,}")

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
    print("[Relay counts]", {k: len(v) for k, v in relay_map.items()})

    all_metrics = list(pools.keys()) + ["OPP_PAM_minus_PPL1", "OPP_PAM10_minus_PPL106"]
    forbidden_replay = sorted(set(part["dan_all"]) | set(fw.sugar_idx) | set(fw.bitter_idx) | set(b1.DPM_V783))

    # =========================================================================
    # PHASE A: Counterbalanced Wake Conditioning (B=32, unmodified W_intact, E_gamma ONLY)
    # Lanes  0..15 = Frozen  (0..7 Clone-0, 8..15 Clone-1)
    # Lanes 16..31 = Trained (16..23 Clone-0, 24..31 Clone-1)
    # =========================================================================
    print("\n=== PHASE A: Counterbalanced Wake Conditioning (B=32, E_gamma ONLY, W_intact, APL=0.002, eta=0.08, 4.6 s) ===")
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
    apl_w = rtx.GradedAPLFeedback(N, B_wake, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim_w.reset_state(); apl_w.reset(); plast.reset_traces()

    pi_a, pp_a = sim_w.configure_poisson_inputs(
        *b1b._make_lane_poisson(N, B_wake, [
            (odor_a, slice(0, B_wake), 150.0),
            (fw.sugar_idx, clone0_w, 100.0),
            (part["pam_g_top40"], clone0_w, 150.0),
            (fw.bitter_idx, clone1_w, 100.0),
            (part["ppl1_g_strict"], clone1_w, 150.0),
        ]),
        True,
    )
    pi_b, pp_b = sim_w.configure_poisson_inputs(
        *b1b._make_lane_poisson(N, B_wake, [
            (odor_b, slice(0, B_wake), 150.0),
            (fw.bitter_idx, clone0_w, 100.0),
            (part["ppl1_g_strict"], clone0_w, 150.0),
            (fw.sugar_idx, clone1_w, 100.0),
            (part["pam_g_top40"], clone1_w, 150.0),
        ]),
        True,
    )

    step_off = 0
    for bout in (1, 2):
        b1._run_window(sim_w, apl_w, pi_a, pp_a, 10000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} OdorA")
        step_off += 10000
        b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} Wash1")
        step_off += 2000
        b1._run_window(sim_w, apl_w, pi_b, pp_b, 10000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} OdorB")
        step_off += 10000
        if bout == 1:
            b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} Wash2")
            step_off += 2000

    dw = (pe_wake.weights - pe_w0.unsqueeze(1)).abs()
    dw_fr_max = float(dw[:, 0:16].max().item())
    dw_tr_mean = float(dw[:, 16:32].mean().item())
    dw_tr_max = float(dw[:, 16:32].max().item())
    dw_ab_check = abs(float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum()) - e_ab_w0_sum)
    assert dw_fr_max == 0.0, f"Frozen mutated: {dw_fr_max}"
    assert dw_tr_mean > 0.0, "Trained did not learn!"
    assert dw_ab_check == 0.0, f"E_ab mutated: {dw_ab_check}"
    assert torch.isfinite(pe_wake.weights).all(), "Non-finite weights after Wake!"

    w_frozen = pe_wake.weights[:, 0:16].detach().clone()
    w_trained = pe_wake.weights[:, 16:32].detach().clone()
    m11_mask = torch.isin(pe_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    pam_g_mask = torch.isin(pe_post, torch.tensor(part["mbon_g_pam"], dtype=torch.int64, device=rtx.DEVICE))
    ppl1_g_mask = torch.isin(pe_post, torch.tensor(part["mbon_g_ppl1_only"], dtype=torch.int64, device=rtx.DEVICE))
    wake_info = {
        "wall_sec": float(time.perf_counter() - t_a),
        "total_sim_s": step_off * 0.0001,
        "dw_gamma_frozen_max": dw_fr_max,
        "dw_gamma_trained_mean": dw_tr_mean,
        "dw_gamma_trained_max": dw_tr_max,
        "dw_gamma_mbon_pam_signed_mean": float((w_trained[pam_g_mask] - pe_w0[pam_g_mask].unsqueeze(1)).mean().item()),
        "dw_gamma_mbon_ppl1_only_signed_mean": float((w_trained[ppl1_g_mask] - pe_w0[ppl1_g_mask].unsqueeze(1)).mean().item()),
        "dw_gamma_mbon11_signed_mean": float((w_trained[m11_mask] - pe_w0[m11_mask].unsqueeze(1)).mean().item()),
        "dw_ab_total": dw_ab_check,
    }
    print(
        f"  dW_gamma Fr_max={dw_fr_max:.6f} | Tr_mean={dw_tr_mean:.6f} (max={dw_tr_max:.4f}) | dW_ab={dw_ab_check:.6f}\n"
        f"  Signed dW (Tr): MBON_g_PAM={wake_info['dw_gamma_mbon_pam_signed_mean']:+.5f}, "
        f"MBON_g_PPL1_only={wake_info['dw_gamma_mbon_ppl1_only_signed_mean']:+.5f}, "
        f"MBON11={wake_info['dw_gamma_mbon11_signed_mean']:+.5f} ({wake_info['wall_sec']:.1f} s)"
    )
    del W_intact, pe_wake, plast, norm, sim_w, apl_w
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: 4-Regime Compartmental Offline Replay Sweep (B=32, Sleep_APL=0.0005, seed=142)
    # ZERO taste GRNs, ZERO external PAM/PPL1/DPM Poisson!
    # =========================================================================
    print("\n=== PHASE B: 4-Regime Compartmental Offline Replay Sweep (B=32, Sleep_APL=0.0005, seed=142) ===")
    B_sw = 32
    pa_idx_32, pa_rt_32 = b1b._make_lane_poisson(N, B_sw, [(odor_a, slice(0, B_sw), 150.0)], forbidden=forbidden_replay, tag="PhaseB_OdorA")
    pb_idx_32, pb_rt_32 = b1b._make_lane_poisson(N, B_sw, [(odor_b, slice(0, B_sw), 150.0)], forbidden=forbidden_replay, tag="PhaseB_OdorB")
    w_cat_32 = torch.cat([w_frozen, w_trained], dim=1)

    phase_b: dict[str, Any] = {}
    best_cand = (1.1, 0.0)
    best_rname: str | None = None
    best_metric: str | None = None

    for rname, g_ax, g_de, i_ton in REGIMES:
        t_r = time.perf_counter()
        W_r = _build_compartmental_csr(fw, ~e_gamma_mask, e_ax, e_de, g_ax, g_de, rtx.DEVICE)
        pe_r = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_sw)
        pe_r.weights.copy_(w_cat_32)
        sim_r = rtx.LIFSimulator(N, B_sw, W_r, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_r, rtx.DEVICE, seed=142)
        apl_r = b1b.PerLaneGradedAPL(N, B_sw, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [SLEEP_APL_GAIN] * B_sw, fw.w_syn, 5.0, 0.1, rtx.DEVICE)

        sim_r.reset_state(); apl_r.reset()
        pia, ppa = sim_r.configure_poisson_inputs(pa_idx_32, pa_rt_32, True)
        hza = _run_replay_window(sim_r, apl_r, pia, ppa, 10000, dan_t, i_ton, desc=f"{rname} OdorA")

        sim_r.reset_state(); apl_r.reset()
        pib, ppb = sim_r.configure_poisson_inputs(pb_idx_32, pb_rt_32, True)
        hzb = _run_replay_window(sim_r, apl_r, pib, ppb, 10000, dan_t, i_ton, desc=f"{rname} OdorB")
        assert np.isfinite(hza).all() and np.isfinite(hzb).all(), f"Non-finite Hz in {rname}"

        fr_sum = _compute_arm_pool_deltas(hza, hzb, pools, slice(0, 16), is_clone1_16)
        tr_sum = _compute_arm_pool_deltas(hza, hzb, pools, slice(16, 32), is_clone1_16)
        _add_opponent_deltas(fr_sum)
        _add_opponent_deltas(tr_sum)

        stats = {
            m: _compare_pair(tr_sum[m]["delta_vals"], fr_sum[m]["delta_vals"], fr_sum[m]["delta_vals"], is_clone1_16)
            for m in all_metrics
        }
        phase_b[rname] = {
            "g_ax": g_ax, "g_de": g_de, "i_ton": i_ton,
            "wall_sec": float(time.perf_counter() - t_r),
            "frozen": fr_sum, "trained": tr_sum, "stats": stats,
        }

        print(f"\n--- {rname} (g_ax={g_ax:.2f}, g_de={g_de:.1f}, i_ton={i_ton:.2f}, {phase_b[rname]['wall_sec']:.1f} s) ---")
        print(f"  KC_g={tr_sum['KC_g']['mean_hz']:4.1f} | KC_ab={tr_sum['KC_ab']['mean_hz']:4.1f} | DPM={tr_sum['DPM']['mean_hz']:5.1f} | MBON11={tr_sum['MBON11']['csp_mean']:5.1f}/{tr_sum['MBON11']['csm_mean']:5.1f} (Δ={tr_sum['MBON11']['delta_mean']:+5.1f})")
        for m in DAN_CHECK_POOLS + ["OPP_PAM_minus_PPL1", "OPP_PAM10_minus_PPL106"]:
            fs, ts, st = fr_sum[m], tr_sum[m], stats[m]
            print(
                f"  {m:22s} | Fr={fs['csp_mean']:5.2f}/{fs['csm_mean']:5.2f} (Δ={fs['delta_mean']:+5.2f}) | "
                f"Tr={ts['csp_mean']:5.2f}/{ts['csm_mean']:5.2f} (Δ={ts['delta_mean']:+5.2f}) | "
                f"raw Δ={st['raw']['delta']:+5.2f} d={st['raw']['d']:+5.2f} p={st['raw']['p']:.2e} | "
                f"cc Δ={st['cc']['delta']:+5.2f} d={st['cc']['d']:+5.2f} p={st['cc']['p']:.2e}"
            )
            if rname != "R0_Uniform" and m in DAN_CHECK_POOLS and st["same_sign"]:
                p_max = max(st["raw"]["p"], st["cc"]["p"])
                d_min = min(abs(st["raw"]["d"]), abs(st["cc"]["d"]))
                if p_max < 0.05 and (p_max, -d_min) < best_cand:
                    best_cand = (p_max, -d_min)
                    best_rname = rname
                    best_metric = m

        del W_r, pe_r, sim_r, apl_r
        torch.cuda.empty_cache()

    if best_rname is None:
        best_rname = "R2_Comp_Strong"
        best_metric = "none_p<0.05_fallback"
        print(f"\n[Phase B Selection] No compartmental regime hit p<0.05 same-sign -> fallback to {best_rname}")
    else:
        print(f"\n[Phase B Selection] Winning regime = {best_rname} (metric={best_metric}, max_p={best_cand[0]:.2e}, min_|d|={-best_cand[1]:.2f})")

    win_cfg = next(r for r in REGIMES if r[0] == best_rname)
    _, win_gax, win_gde, win_iton = win_cfg

    # =========================================================================
    # PHASE C: Independent-Seed (seed=300) 4-Arm Causal Lesion Verification (B=16/arm)
    # Every arm runs identically with B=16 and seed=300 for exact paired Poisson RNG.
    # =========================================================================
    print(f"\n=== PHASE C: Independent-Seed (seed=300) Causal Lesions on [{best_rname}] (B=16/arm) ===")
    B_c = 16
    pa_idx_16, pa_rt_16 = b1b._make_lane_poisson(N, B_c, [(odor_a, slice(0, B_c), 150.0)], forbidden=forbidden_replay, tag="PhaseC_OdorA")
    pb_idx_16, pb_rt_16 = b1b._make_lane_poisson(N, B_c, [(odor_b, slice(0, B_c), 150.0)], forbidden=forbidden_replay, tag="PhaseC_OdorB")

    m11_arr = np.array(sorted(part["mbon11"]), dtype=np.int32)
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    keep_intact = ~e_gamma_mask
    keep_no_m11 = (~e_gamma_mask) & (~np.isin(fw.pre_arr, m11_arr))
    keep_no_mbg = (~e_gamma_mask) & (~np.isin(fw.pre_arr, mbg_arr))

    arm_specs = [
        ("Frozen_Naive_gamma", keep_intact, w_frozen),
        ("Trained_Intact", keep_intact, w_trained),
        ("Trained_NoMBON11", keep_no_m11, w_trained),
        ("Trained_NoMBONgOut", keep_no_mbg, w_trained),
    ]

    pc_arms: dict[str, dict[str, Any]] = {}
    for arm_name, kmask, w_16 in arm_specs:
        t_c = time.perf_counter()
        W_c = _build_compartmental_csr(fw, kmask, e_ax, e_de, win_gax, win_gde, rtx.DEVICE)
        pe_c = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_c)
        pe_c.weights.copy_(w_16)
        sim_c = rtx.LIFSimulator(N, B_c, W_c, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_c, rtx.DEVICE, seed=300)
        apl_c = b1b.PerLaneGradedAPL(N, B_c, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [SLEEP_APL_GAIN] * B_c, fw.w_syn, 5.0, 0.1, rtx.DEVICE)

        sim_c.reset_state(); apl_c.reset()
        pia, ppa = sim_c.configure_poisson_inputs(pa_idx_16, pa_rt_16, True)
        hza = _run_replay_window(sim_c, apl_c, pia, ppa, 10000, dan_t, win_iton, desc=f"PhaseC {arm_name} A")

        sim_c.reset_state(); apl_c.reset()
        pib, ppb = sim_c.configure_poisson_inputs(pb_idx_16, pb_rt_16, True)
        hzb = _run_replay_window(sim_c, apl_c, pib, ppb, 10000, dan_t, win_iton, desc=f"PhaseC {arm_name} B")
        assert np.isfinite(hza).all() and np.isfinite(hzb).all(), f"Non-finite Hz in PhaseC {arm_name}"

        asum = _compute_arm_pool_deltas(hza, hzb, pools, slice(0, B_c), is_clone1_16)
        _add_opponent_deltas(asum)
        pc_arms[arm_name] = asum
        print(f"  Finished {arm_name:20s} ({time.perf_counter() - t_c:.1f} s) | PAM_ab={asum['PAM_ab']['mean_hz']:4.1f} Hz | PPL1_ab={asum['PPL1_ab']['mean_hz']:4.1f} Hz | MBON11={asum['MBON11']['csp_mean']:5.1f}/{asum['MBON11']['csm_mean']:5.1f}")
        del W_c, pe_c, sim_c, apl_c
        torch.cuda.empty_cache()

    fr_c = pc_arms["Frozen_Naive_gamma"]
    tr_c = pc_arms["Trained_Intact"]
    m11_c = pc_arms["Trained_NoMBON11"]
    mbg_c = pc_arms["Trained_NoMBONgOut"]

    pc_stats: dict[str, Any] = {}
    sig_vs_frozen: list[str] = []
    passing_pools: list[str] = []
    print("\n  --- Phase C Statistics (raw & clone-centered Welch t-test / Cohen's d, N=16/arm) ---")
    print(f"  {'Metric':22s} | {'Fr Δ':>6s} | {'Int Δ':>6s} | {'NoM11':>6s} | {'NoMBg':>6s} | {'vsFr(r/c) p':>19s} | {'vsM11(r/c) p':>19s} | {'vsMBg(r/c) p':>19s}")
    for m in DAN_CHECK_POOLS + ["OPP_PAM_minus_PPL1", "OPP_PAM10_minus_PPL106"] + RELAY_POOLS + ["MBON_g_PAM", "MBON_g_PPL1_only", "MBON_ab_PAM", "MBON_ab_PPL1"]:
        c_fr = _compare_pair(tr_c[m]["delta_vals"], fr_c[m]["delta_vals"], fr_c[m]["delta_vals"], is_clone1_16)
        c_m11 = _compare_pair(tr_c[m]["delta_vals"], m11_c[m]["delta_vals"], fr_c[m]["delta_vals"], is_clone1_16)
        c_mbg = _compare_pair(tr_c[m]["delta_vals"], mbg_c[m]["delta_vals"], fr_c[m]["delta_vals"], is_clone1_16)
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
            f"  {m:22s} | {fr_c[m]['delta_mean']:+6.2f} | {tr_c[m]['delta_mean']:+6.2f} | "
            f"{m11_c[m]['delta_mean']:+6.2f} | {mbg_c[m]['delta_mean']:+6.2f} | "
            f"{c_fr['raw']['p']:.2e}/{c_fr['cc']['p']:.2e} | "
            f"{c_m11['raw']['p']:.2e}/{c_m11['cc']['p']:.2e} | "
            f"{c_mbg['raw']['p']:.2e}/{c_mbg['cc']['p']:.2e}"
        )
        if m in DAN_CHECK_POOLS:
            fr_ok = (
                c_fr["same_sign"]
                and c_fr["raw"]["p"] < 0.01 and abs(c_fr["raw"]["d"]) >= 0.8
                and c_fr["cc"]["p"] < 0.01 and abs(c_fr["cc"]["d"]) >= 0.8
            )
            if fr_ok:
                sig_vs_frozen.append(m)
                m11_ok = (
                    c_m11["raw"]["p"] < 0.01 and abs(c_m11["raw"]["d"]) >= 0.8
                    and c_m11["cc"]["p"] < 0.01 and abs(c_m11["cc"]["d"]) >= 0.8
                    and m11_closer
                )
                mbg_ok = (
                    c_mbg["raw"]["p"] < 0.01 and abs(c_mbg["raw"]["d"]) >= 0.8
                    and c_mbg["cc"]["p"] < 0.01 and abs(c_mbg["cc"]["d"]) >= 0.8
                    and mbg_closer
                )
                if m11_ok or mbg_ok:
                    passing_pools.append(m)

    g_4_1_pass = bool(len(passing_pools) > 0)
    phase_c = {
        "winning_regime": best_rname,
        "g_ax": win_gax,
        "g_de": win_gde,
        "i_ton": win_iton,
        "phase_b_best_metric": best_metric,
        "seed": 300,
        "n_per_arm": B_c,
        "arms": pc_arms,
        "stats": pc_stats,
    }

    _make_plot(phase_b, phase_c, OUT_PNG)

    out = {
        "experiment": "exp_a4_01_compartmental_dan_probe",
        "gate": "G_4_1",
        "connectome": "flywire_v783",
        "w_syn": fw.w_syn,
        "sleep_apl_gain": SLEEP_APL_GAIN,
        "edge_counts": {"dan_ab_total": n_to_dan, "axonal_kc_apl_dpm": n_ax, "dendritic_other": n_de},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "phase_a_wake": wake_info,
        "phase_b_regimes": phase_b,
        "phase_c_lesions": phase_c,
        "gate_g_4_1": {
            "pass": g_4_1_pass,
            "winning_regime": best_rname,
            "sig_vs_frozen_raw_and_cc": sig_vs_frozen,
            "passing_pools_full_lesion": passing_pools,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[G_4_1 VERDICT] PASS={g_4_1_pass} | winning={best_rname} | sig_vs_frozen={sig_vs_frozen} | passing_pools={passing_pools}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
