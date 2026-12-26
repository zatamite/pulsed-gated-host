"""Phase 2.1 (v2.1): Modular Plugin Refactor + Surprise-Gate Rescue Shootout.

Single batched 4x4 parallel shootout (batch_size=16) on the exact verified
FlyWire v630 connectome and exact 200,000-edge deterministic 2-hop BFS
PlasticEdgeSet from v1.0 / v2.0.

Fixed Homeostatic Bank across all 16 lanes (v2.0 best clean setting):
    mode="both", r_cap=200.0 Hz, alpha_norm=0.5, gamma_scale=0.002, interval=10 ms

Grid Layout (batch_size = 16):
  - Lanes  0..3 : continuous (AlwaysOnGate + additive STDP)  [regression ctrl]
  - Lanes  4..7 : soft_bound (AlwaysOnGate + soft_bound STDP)
  - Lanes  8..11: pe_gate    (SplitPEGate + additive STDP)
  - Lanes 12..15: pe_pulsed  (PulsedOscillatoryPEGate + soft_bound STDP)
  - Etas per policy: [0.0, 1e-4, 1e-3, 1e-2]

Stage B (5,000 ms, ZERO Bitter):
  - B1 (0 - 2,000 ms): All 21 Sugar GRNs at 100 Hz
  - B2 (2,000 - 3,000 ms): Spatial surprise (first 10 GRNs 0 Hz, last 11 GRNs 200 Hz)
  - B3 (3,000 - 5,000 ms): All 21 Sugar GRNs return to 100 Hz

Stage C (2 x 1,000 ms frozen probes):
  - Probe 1: Sugar 100 Hz -> MN9_L / MN9_R
  - Probe 2: Sugar 100 Hz + Bitter 100 Hz -> MN9_L / MN9_R + % Bitter Suppression
"""

from __future__ import annotations

import argparse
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
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import (
    load_flywire_connectome,
    select_recurrent_plastic_mask,
    split_connectome,
    verify_split_equivalence,
)
from src.gating import BatchedGateBank, GateParams
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.neurons import LIFParams, LIFSimulator
from src.plasticity import STDPParams, UngatedThreeFactorSTDP

POLICIES = ["continuous", "soft_bound", "pe_gate", "pe_pulsed"]
ETAS = [0.0, 1e-4, 1e-3, 1e-2]
POLICY_TO_GATE = {
    "continuous": "always_on",
    "soft_bound": "always_on",
    "pe_gate": "pe_gate",
    "pe_pulsed": "pe_pulsed",
}
POLICY_TO_STDP = {
    "continuous": "additive",
    "soft_bound": "soft_bound",
    "pe_gate": "additive",
    "pe_pulsed": "soft_bound",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 2.1 (v2.1): Surprise-Gate Rescue 4x4 Shootout")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device")
    ap.add_argument("--w-syn", type=float, default=0.275, help="Unit synaptic weight in mV")
    ap.add_argument("--t-delay", type=float, default=1.8, help="Synaptic delay in ms")
    ap.add_argument("--sugar-hz", type=float, default=100.0, help="Steady Sugar GRN rate (Hz)")
    ap.add_argument("--bitter-hz", type=float, default=100.0, help="Probe Bitter GRN rate (Hz)")
    ap.add_argument("--max-edges", type=int, default=200_000, help="Max plastic edges (matches v1.0/v2.0)")
    ap.add_argument("--max-hops", type=int, default=2, help="BFS hops (matches v1.0/v2.0)")
    ap.add_argument("--warmup-ms", type=float, default=500.0, help="Stage A warmup (ms)")
    ap.add_argument("--sim-ms", type=float, default=5000.0, help="Stage B duration (ms)")
    ap.add_argument("--probe-ms", type=float, default=1000.0, help="Stage C probe duration each (ms)")
    ap.add_argument("--window-ms", type=float, default=50.0, help="Logging window (ms)")
    ap.add_argument("--r-cap", type=float, default=200.0, help="Fixed homeo r_cap (Hz)")
    ap.add_argument("--alpha-norm", type=float, default=0.5, help="Fixed homeo alpha_norm")
    ap.add_argument("--gamma-scale", type=float, default=0.002, help="Fixed homeo gamma_scale")
    ap.add_argument("--bound-mult", type=float, default=2.5, help="Soft-bound w_max multiplier")
    ap.add_argument("--tau-fast", type=float, default=50.0, help="SplitPEGate tau_fast (ms)")
    ap.add_argument("--tau-pred", type=float, default=400.0, help="SplitPEGate tau_pred (ms)")
    ap.add_argument("--r-eps", type=float, default=2.0, help="SplitPEGate denominator floor (Hz)")
    ap.add_argument("--pe-thresh", type=float, default=0.35, help="SplitPEGate surprise threshold")
    ap.add_argument("--k-pe", type=float, default=6.0, help="SplitPEGate sigmoid sharpness")
    ap.add_argument("--theta-hz", type=float, default=6.0, help="Pulsed theta frequency (Hz)")
    ap.add_argument("--gamma-hz", type=float, default=40.0, help="Pulsed gamma frequency (Hz)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--tag", type=str, default="", help="Optional output suffix tag")
    return ap.parse_args()


@torch.no_grad()
def _compute_cosine_distance(weights: torch.Tensor, w_init: torch.Tensor) -> list[float]:
    wi = w_init.unsqueeze(1)
    num = (weights * wi).sum(dim=0)
    denom = torch.linalg.vector_norm(weights, dim=0) * torch.linalg.vector_norm(w_init).clamp(min=1e-12)
    cos_sim = torch.where(denom > 1e-12, num / denom.clamp(min=1e-12), torch.zeros_like(num))
    return [float(x) for x in (1.0 - cos_sim).clamp(min=0.0).cpu().tolist()]


def make_plot(
    history: dict[str, Any],
    lane_summaries: list[dict[str, Any]],
    out_path: Path,
    pe_thresh: float,
    k_pe: float,
) -> None:
    t_ms = np.array(history["t_ms"])
    sub_hz = np.array(history["subcircuit_rate_hz"])   # [T, 16]
    drift = np.array(history["rel_l2_drift"])          # [T, 16]
    gate_open = np.array(history["gate_open_mean"])    # [T, 16]

    colors = {
        "continuous": "#dc2626",
        "soft_bound": "#d97706",
        "pe_gate": "#2563eb",
        "pe_pulsed": "#059669",
    }
    labels = {
        "continuous": "continuous (ctrl)",
        "soft_bound": "soft_bound",
        "pe_gate": "pe_gate (SplitPE)",
        "pe_pulsed": "pe_pulsed (PE+osc+SB)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=140)
    fig.suptitle(
        f"Phase 2.1 (v2.1): Surprise-Gate Rescue Shootout "
        f"(pe_thresh={pe_thresh}, k_pe={k_pe}, homeo=both/r_cap=200/alpha=0.5)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Gate-open trace across B1 / B2 / B3
    ax = axes[0, 0]
    ax.axvspan(2000, 3000, color="#fef3c7", alpha=0.65, label="B2 Spatial Surprise (10/11 split)")
    for pi, pol in enumerate(POLICIES):
        b = pi * 4 + 3  # eta=1e-2
        ax.plot(t_ms, gate_open[:, b], color=colors[pol], lw=1.9, label=f"{labels[pol]}")
    ax.axhline(0.25, color="#111827", ls="--", lw=1.0, alpha=0.7, label="0.25 B1-late gate ceiling")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Mean G_post (active core, r_base > 0.5 Hz)")
    ax.set_title("Postsynaptic Gate Trace Across B1 / B2 / B3 (@ eta=1e-2)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)

    # Panel B: Sub-circuit Hz @ eta=1e-2
    ax = axes[0, 1]
    ax.axvspan(2000, 3000, color="#fef3c7", alpha=0.55)
    for pi, pol in enumerate(POLICIES):
        b = pi * 4 + 3
        ax.plot(t_ms, sub_hz[:, b], color=colors[pol], lw=1.9, label=f"{labels[pol]}")
    ax.axhline(15.0, color="#111827", ls="--", lw=1.0, alpha=0.7, label="15 Hz Stability Gate")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Sub-Circuit Mean Rate (Hz)")
    ax.set_title("Sub-Circuit Firing Rate @ eta=1e-2 (50 ms bins)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Relative L2 Weight Drift (solid: 1e-2, dashed: 1e-3)
    ax = axes[1, 0]
    ax.axvspan(2000, 3000, color="#fef3c7", alpha=0.55)
    for pi, pol in enumerate(POLICIES):
        b2 = pi * 4 + 3
        b1 = pi * 4 + 2
        ax.semilogy(t_ms, np.maximum(drift[:, b2], 1e-5), color=colors[pol], lw=1.9, label=f"{labels[pol]} (1e-2)")
        ax.semilogy(t_ms, np.maximum(drift[:, b1], 1e-5), color=colors[pol], lw=1.1, ls="--", alpha=0.65)
    ax.axhline(0.02, color="#111827", ls=":", lw=1.1, alpha=0.8, label="0.02 Anti-Freeze Floor")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("||w(t) - w_init|| / ||w_init|| (log)")
    ax.set_title("Relative L2 Drift (solid: 1e-2, dashed: 1e-3)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3, which="both")

    # Panel D: Stage C Bitter Suppression (%) @ eta=1e-3 and eta=1e-2
    ax = axes[1, 1]
    x = np.arange(len(POLICIES))
    w = 0.35
    supp_1e3 = [lane_summaries[pi * 4 + 2]["probe_bitter_suppression_pct"] for pi in range(len(POLICIES))]
    supp_1e2 = [lane_summaries[pi * 4 + 3]["probe_bitter_suppression_pct"] for pi in range(len(POLICIES))]
    ax.bar(x - w / 2, supp_1e3, width=w, color="#60a5fa", label="eta = 1e-3")
    ax.bar(x + w / 2, supp_1e2, width=w, color="#1d4ed8", label="eta = 1e-2")
    ax.axhline(70.0, color="#059669", ls="--", lw=1.2, label="70% Reflex Pass Gate")
    ax.axhline(35.0, color="#dc2626", ls=":", lw=1.1, label="35% Regression Breakdown")
    for i, (s3, s2) in enumerate(zip(supp_1e3, supp_1e2)):
        ax.text(i - w / 2, max(s3, 0) + 1.5, f"{s3:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax.text(i + w / 2, max(s2, 0) + 1.5, f"{s2:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[p] for p in POLICIES], fontsize=8.5, rotation=10)
    ax.set_ylabel("Bitter Suppression of MN9_L (%)")
    ax.set_ylim(min(-5, min(supp_1e3 + supp_1e2) - 5), 112)
    ax.set_title("Stage C Post-Plasticity Bitter Suppression (frozen probe)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    batch_size = len(POLICIES) * len(ETAS)  # 16
    lane_policies = [pol for pol in POLICIES for _ in ETAS]
    lane_etas = [e for _ in POLICIES for e in ETAS]
    lane_gates = [POLICY_TO_GATE[pol] for pol in lane_policies]
    lane_stdp_modes = [POLICY_TO_STDP[pol] for pol in lane_policies]

    print("=" * 80)
    print("PHASE 2.1 (v2.1): SURPRISE-GATE RESCUE SHOOTOUT [4x4 MATRIX, B=16]")
    print("=" * 80)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | torch: {torch.__version__}")
    print(f"PE params: tau_fast={args.tau_fast}, tau_pred={args.tau_pred}, r_eps={args.r_eps}, "
          f"pe_thresh={args.pe_thresh}, k_pe={args.k_pe} | theta/gamma={args.theta_hz}/{args.gamma_hz} Hz")
    print(f"Fixed homeo: mode=both, r_cap={args.r_cap}, alpha_norm={args.alpha_norm}, gamma_scale={args.gamma_scale} | "
          f"soft_bound mult={args.bound_mult}")

    verified_path = REPO_ROOT / "data" / "flywire" / "verified_ids.json"
    conn = load_flywire_connectome(verified_path, w_syn=args.w_syn, device=device)
    g = conn.metadata["groups"]
    sugar_idx = list(g["sugar_grn_right"]["indices"])
    bitter_idx = list(g["bitter_grn"]["indices"])
    mn9_l_idx = g["mn9_left"]["indices"][0]
    mn9_r_idx = g["mn9_right"]["indices"][0]

    plastic_mask, sel_info = select_recurrent_plastic_mask(
        conn,
        seed_neuron_indices=sugar_idx,
        max_edges=args.max_edges,
        exclude_neuron_indices=sugar_idx + bitter_idx,
        max_hops=args.max_hops,
        min_abs_count=1.0,
    )
    W_frozen_csr, plastic_edges = split_connectome(conn, plastic_mask, batch_size=batch_size, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, plastic_edges, conn.n_neurons, batch_size=batch_size, device=device)
    print(f"PlasticEdgeSet: {sel_info['n_selected_edges']:,} edges | Split max_abs_diff={max_diff:.3e} mV")
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lif_params = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    sim = LIFSimulator(
        n_neurons=conn.n_neurons,
        batch_size=batch_size,
        W_csr=W_frozen_csr,
        params=lif_params,
        plastic_edges=plastic_edges,
        device=device,
        seed=args.seed,
    )
    stdp_params = STDPParams(
        dt=lif_params.dt,
        tau_plus=20.0,
        tau_minus=20.0,
        tau_e=500.0,
        a_plus=1.0,
        a_minus=1.0,
        enforce_dales_sign=True,
        bound_mult=args.bound_mult,
        w_syn=args.w_syn,
    )
    stdp = UngatedThreeFactorSTDP(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        etas=lane_etas,
        params=stdp_params,
        lane_modes=lane_stdp_modes,
    )
    homeo = HomeostaticBank(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        lane_modes=["both"] * batch_size,
        params=HomeostasisParams(
            dt=lif_params.dt,
            tau_rate=250.0,
            r_cap=args.r_cap,
            homeo_interval_ms=10.0,
            gamma_scale=args.gamma_scale,
            alpha_norm=args.alpha_norm,
        ),
    )
    gates = BatchedGateBank(
        n_neurons=conn.n_neurons,
        lane_policies=lane_gates,
        params=GateParams(
            dt=lif_params.dt,
            tau_fast=args.tau_fast,
            tau_pred=args.tau_pred,
            r_eps=args.r_eps,
            pe_thresh=args.pe_thresh,
            k_pe=args.k_pe,
            theta_hz=args.theta_hz,
            gamma_hz=args.gamma_hz,
        ),
        device=device,
    )

    sub_neurons = torch.unique(torch.cat([plastic_edges.pre_idx, plastic_edges.post_idx]))
    n_sub = int(sub_neurons.numel())

    # Poisson schedules for B1/B3 (all 21 Sugar at 100 Hz) and B2 (10 @ 0 Hz, 11 @ 200 Hz)
    sugar_rates_steady = torch.full((len(sugar_idx), batch_size), args.sugar_hz, dtype=torch.float32, device=device)
    sugar_rates_b2 = torch.zeros((len(sugar_idx), batch_size), dtype=torch.float32, device=device)
    sugar_rates_b2[10:, :] = 2.0 * args.sugar_hz

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_total0 = time.perf_counter()

    # =========================================================================
    # STAGE A — Warmup Calibration (500 ms, Frozen)
    # =========================================================================
    poi_idx_s, poi_probs_steady = sim.configure_poisson_inputs(sugar_idx, sugar_rates_steady, zero_refractory_on_active=True)
    warmup_steps = int(round(args.warmup_ms / lif_params.dt))
    warmup_counts = torch.zeros((conn.n_neurons, batch_size), dtype=torch.float32, device=device)
    for _ in tqdm(range(warmup_steps), desc="Stage A Warmup", unit="step", leave=False):
        spk = sim.step(poi_idx_s, poi_probs_steady)
        warmup_counts.add_(spk.to(torch.float32))
    r_base = warmup_counts.mean(dim=1) / (args.warmup_ms / 1000.0)
    warmup_mn9_l = float(r_base[mn9_l_idx].item())
    warmup_mn9_r = float(r_base[mn9_r_idx].item())

    # Active core neurons for measuring gate-open traces (r_base > 0.5 Hz inside PlasticEdgeSet)
    sub_mask = torch.zeros(conn.n_neurons, dtype=torch.bool, device=device)
    sub_mask[sub_neurons] = True
    active_core_idx = torch.nonzero(sub_mask & (r_base > 0.5), as_tuple=False).squeeze(1)
    print(f"\nStage A Warmup: MN9_L={warmup_mn9_l:.1f} Hz | MN9_R={warmup_mn9_r:.1f} Hz | "
          f"active_core_neurons(r_base>0.5)={int(active_core_idx.numel())}")

    # =========================================================================
    # STAGE B — 3-Block Stress + Spatial Surprise Protocol (5,000 ms)
    # =========================================================================
    sim.reset_state()
    sim.rng.manual_seed(args.seed)
    poi_idx_s, poi_probs_steady = sim.configure_poisson_inputs(sugar_idx, sugar_rates_steady, zero_refractory_on_active=True)
    _, poi_probs_b2 = sim.configure_poisson_inputs(sugar_idx, sugar_rates_b2, zero_refractory_on_active=True)
    homeo.set_baseline_rates(r_base)
    gates.set_baseline_rates(r_base)

    n_steps = int(round(args.sim_ms / lif_params.dt))
    win_steps = int(round(args.window_ms / lif_params.dt))
    win_sec = args.window_ms / 1000.0
    b2_start_step = int(round(2000.0 / lif_params.dt))
    b2_end_step = int(round(3000.0 / lif_params.dt))

    win_all_spk = torch.zeros(batch_size, dtype=torch.float32, device=device)
    win_sub_spk = torch.zeros(batch_size, dtype=torch.float32, device=device)
    win_gate_sum = torch.zeros(batch_size, dtype=torch.float32, device=device)
    total_gate_sum = torch.zeros(batch_size, dtype=torch.float32, device=device)

    # Exact block gate-open accumulators
    blk_sums = {k: torch.zeros(batch_size, dtype=torch.float32, device=device) for k in ("b1_onset", "b1_late", "b2_onset", "b3_late")}
    blk_cnts = {k: 0 for k in blk_sums}
    w_b2_start: torch.Tensor | None = None
    delta_w_b2: list[float] = [0.0] * batch_size
    w_init_norm = float(torch.linalg.vector_norm(plastic_edges.w_init).clamp(min=1e-12).item())

    history: dict[str, list[Any]] = {
        "t_ms": [],
        "whole_brain_rate_hz": [],
        "subcircuit_rate_hz": [],
        "gate_open_mean": [],
        "rel_l2_drift": [],
        "cos_dist": [],
        "max_abs_w": [],
    }

    t_b0 = time.perf_counter()
    for step in tqdm(range(n_steps), desc="Stage B (B=16)", unit="step", leave=False):
        t_ms = (step + 1) * lif_params.dt
        if step == b2_start_step:
            w_b2_start = plastic_edges.weights.clone()
        elif step == b2_end_step and w_b2_start is not None:
            dw = torch.linalg.vector_norm(plastic_edges.weights - w_b2_start, dim=0) / w_init_norm
            delta_w_b2 = [float(x) for x in dw.cpu().tolist()]
            w_b2_start = None

        probs_cur = poi_probs_b2 if (b2_start_step <= step < b2_end_step) else poi_probs_steady
        spk = sim.step(poi_idx_s, probs_cur)
        g_post = gates.step(spk, t_ms=t_ms)
        stdp.update(spk, mod_signal=1.0, t_ms=t_ms, gate_post=g_post)
        homeo.update_rates(spk)
        homeo.apply(step + 1, diverged_lanes=stdp._diverged)

        g_core = g_post.index_select(0, active_core_idx).mean(dim=0)
        win_gate_sum.add_(g_core)
        total_gate_sum.add_(g_core)
        win_all_spk.add_(spk.sum(dim=0).to(torch.float32))
        win_sub_spk.add_(spk.index_select(0, sub_neurons).sum(dim=0).to(torch.float32))

        if 0.0 < t_ms <= 300.0:
            blk_sums["b1_onset"].add_(g_core); blk_cnts["b1_onset"] += 1
        elif 1200.0 < t_ms <= 2000.0:
            blk_sums["b1_late"].add_(g_core); blk_cnts["b1_late"] += 1
        elif 2000.0 < t_ms <= 2400.0:
            blk_sums["b2_onset"].add_(g_core); blk_cnts["b2_onset"] += 1
        elif 4200.0 < t_ms <= 5000.0:
            blk_sums["b3_late"].add_(g_core); blk_cnts["b3_late"] += 1

        if (step + 1) % win_steps == 0:
            ws = stdp.weight_stats()
            cd = _compute_cosine_distance(plastic_edges.weights, plastic_edges.w_init)
            history["t_ms"].append(float(t_ms))
            history["whole_brain_rate_hz"].append((win_all_spk / (conn.n_neurons * win_sec)).cpu().tolist())
            history["subcircuit_rate_hz"].append((win_sub_spk / (n_sub * win_sec)).cpu().tolist())
            history["gate_open_mean"].append((win_gate_sum / win_steps).cpu().tolist())
            history["rel_l2_drift"].append(ws["rel_l2_drift"])
            history["cos_dist"].append(cd)
            history["max_abs_w"].append(ws["max_abs_w"])
            win_all_spk.zero_()
            win_sub_spk.zero_()
            win_gate_sum.zero_()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stage_b_sec = time.perf_counter() - t_b0
    final_ws = stdp.weight_stats()
    final_cd = _compute_cosine_distance(plastic_edges.weights, plastic_edges.w_init)
    blk_means = {k: (blk_sums[k] / max(blk_cnts[k], 1)).cpu().tolist() for k in blk_sums}
    mean_gate_total_all = (total_gate_sum / max(n_steps, 1)).cpu().tolist()

    # =========================================================================
    # STAGE C — Frozen Post-Plasticity Reflex Preservation Probes (2 x 1000 ms)
    # =========================================================================
    probe_steps = int(round(args.probe_ms / lif_params.dt))
    probe_sec = args.probe_ms / 1000.0

    # Probe 1: Sugar 100 Hz
    sim.reset_state()
    sim.rng.manual_seed(args.seed + 100)
    p1_idx, p1_probs = sim.configure_poisson_inputs(sugar_idx, sugar_rates_steady, zero_refractory_on_active=True)
    p1_l = torch.zeros(batch_size, dtype=torch.float32, device=device)
    p1_r = torch.zeros(batch_size, dtype=torch.float32, device=device)
    for _ in tqdm(range(probe_steps), desc="Stage C Probe 1 (Sugar)", unit="step", leave=False):
        spk = sim.step(p1_idx, p1_probs)
        p1_l.add_(spk[mn9_l_idx].to(torch.float32))
        p1_r.add_(spk[mn9_r_idx].to(torch.float32))
    probe_sugar_l = (p1_l / probe_sec).cpu().tolist()
    probe_sugar_r = (p1_r / probe_sec).cpu().tolist()

    # Probe 2: Sugar 100 Hz + Bitter 100 Hz
    sim.reset_state()
    sim.rng.manual_seed(args.seed + 200)
    sb_idx = sugar_idx + bitter_idx
    sb_rates = torch.zeros((len(sb_idx), batch_size), dtype=torch.float32, device=device)
    sb_rates[: len(sugar_idx), :] = args.sugar_hz
    sb_rates[len(sugar_idx) :, :] = args.bitter_hz
    p2_idx, p2_probs = sim.configure_poisson_inputs(sb_idx, sb_rates, zero_refractory_on_active=True)
    p2_l = torch.zeros(batch_size, dtype=torch.float32, device=device)
    p2_r = torch.zeros(batch_size, dtype=torch.float32, device=device)
    for _ in tqdm(range(probe_steps), desc="Stage C Probe 2 (Sugar+Bitter)", unit="step", leave=False):
        spk = sim.step(p2_idx, p2_probs)
        p2_l.add_(spk[mn9_l_idx].to(torch.float32))
        p2_r.add_(spk[mn9_r_idx].to(torch.float32))
    probe_both_l = (p2_l / probe_sec).cpu().tolist()
    probe_both_r = (p2_r / probe_sec).cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall_sec = time.perf_counter() - t_total0
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

    sub_arr = np.array(history["subcircuit_rate_hz"])
    pop_arr = np.array(history["whole_brain_rate_hz"])
    lane_summaries: list[dict[str, Any]] = []

    print(f"\n--- Stage B + C Summary (B=16, Stage B={stage_b_sec:.1f}s "
          f"[{args.sim_ms/max(stage_b_sec,1e-9):.1f} sim_ms/s], "
          f"Total={total_wall_sec:.1f}s, Peak VRAM={peak_bytes/(1024**2):.1f} MB) ---")
    print(f"{'Ln':>2} {'Policy':>10} {'Eta':>7} | {'SubPk':>5} {'PopPk':>5} | {'Drift':>6} {'CosD':>7} {'Max|w|':>6} {'dW_B2':>6} | "
          f"{'G_Tot':>5} {'G_B1l':>5} {'G_B2o':>5} {'Ratio':>5} | {'MN9_S':>5} {'SB':>5} {'Supp%':>6}")
    print("-" * 130)

    for b in range(batch_size):
        pol = lane_policies[b]
        eta = lane_etas[b]
        sl, bl = float(probe_sugar_l[b]), float(probe_both_l[b])
        supp = float(100.0 * (sl - bl) / sl) if sl > 0.0 else 0.0
        g_tot = float(mean_gate_total_all[b])
        g_b1o = float(blk_means["b1_onset"][b])
        g_b1l = float(blk_means["b1_late"][b])
        g_b2o = float(blk_means["b2_onset"][b])
        g_b3l = float(blk_means["b3_late"][b])
        g_ratio = g_b2o / max(g_b1l, 1e-6)

        rec = {
            "lane": b,
            "policy": pol,
            "gate_type": lane_gates[b],
            "stdp_mode": lane_stdp_modes[b],
            "eta": float(eta),
            "subcircuit_end_hz": float(sub_arr[-10:, b].mean()),
            "subcircuit_peak_hz": float(sub_arr[:, b].max()),
            "whole_brain_peak_hz": float(pop_arr[:, b].max()),
            "rel_l2_drift_end": float(final_ws["rel_l2_drift"][b]),
            "cos_dist_end": float(final_cd[b]),
            "mean_abs_w_end": float(final_ws["mean_abs_w"][b]),
            "max_abs_w_end": float(final_ws["max_abs_w"][b]),
            "zeroed_frac_end": float(final_ws["zeroed_frac"][b]),
            "delta_w_b2": float(delta_w_b2[b]),
            "mean_gate_total": g_tot,
            "gate_open_b1_onset": g_b1o,
            "gate_open_b1_late": g_b1l,
            "gate_open_b2_onset": g_b2o,
            "gate_open_b3_late": g_b3l,
            "gate_reopen_ratio": float(g_ratio),
            "probe_mn9_left_sugar_hz": sl,
            "probe_mn9_right_sugar_hz": float(probe_sugar_r[b]),
            "probe_mn9_left_both_hz": bl,
            "probe_mn9_right_both_hz": float(probe_both_r[b]),
            "probe_bitter_suppression_pct": supp,
        }
        lane_summaries.append(rec)
        print(
            f"{b:2d} {pol:>10s} {eta:7.1e} | {rec['subcircuit_peak_hz']:5.2f} {rec['whole_brain_peak_hz']:5.2f} | "
            f"{rec['rel_l2_drift_end']:6.3f} {rec['cos_dist_end']:7.4f} {rec['max_abs_w_end']:6.1f} {rec['delta_w_b2']:6.4f} | "
            f"{g_tot:5.3f} {g_b1l:5.3f} {g_b2o:5.3f} {g_ratio:5.2f} | {sl:5.1f} {bl:5.1f} {supp:6.1f}"
        )

    # Matched-drift anti-cheat check: compare gated lanes vs closest-drift continuous/soft_bound lanes
    ref_lanes = [r for r in lane_summaries if r["policy"] in ("continuous", "soft_bound") and r["eta"] > 0.0]
    matched_drift_comparisons: list[dict[str, Any]] = []
    print("\n--- Matched-Drift Anti-Cheat Comparison (gated vs closest-L2Drift ungated lane) ---")
    for r in lane_summaries:
        if r["policy"] not in ("pe_gate", "pe_pulsed") or r["eta"] == 0.0:
            continue
        nearest = min(ref_lanes, key=lambda ref: abs(ref["rel_l2_drift_end"] - r["rel_l2_drift_end"]))
        supp_gain = r["probe_bitter_suppression_pct"] - nearest["probe_bitter_suppression_pct"]
        comp = {
            "gated_lane": r["lane"],
            "gated_policy": r["policy"],
            "gated_eta": r["eta"],
            "gated_drift": r["rel_l2_drift_end"],
            "gated_mean_gate_total": r["mean_gate_total"],
            "gated_supp_pct": r["probe_bitter_suppression_pct"],
            "ref_lane": nearest["lane"],
            "ref_policy": nearest["policy"],
            "ref_eta": nearest["eta"],
            "ref_drift": nearest["rel_l2_drift_end"],
            "ref_supp_pct": nearest["probe_bitter_suppression_pct"],
            "supp_advantage_pct": supp_gain,
        }
        matched_drift_comparisons.append(comp)
        print(
            f"  {r['policy']:>9s} (eta={r['eta']:g}, G_tot={r['mean_gate_total']:.3f}, d={r['rel_l2_drift_end']:.3f}, "
            f"Supp={r['probe_bitter_suppression_pct']:5.1f}%) vs "
            f"{nearest['policy']:>10s} (eta={nearest['eta']:g}, d={nearest['rel_l2_drift_end']:.3f}, "
            f"Supp={nearest['probe_bitter_suppression_pct']:5.1f}%) -> delta Supp = {supp_gain:+5.1f} pp"
        )

    # =========================================================================
    # AUTOMATIC 6-GATE EVALUATION
    # =========================================================================
    c_1e3, c_1e2 = lane_summaries[2], lane_summaries[3]
    g1_reg = bool(c_1e3["probe_bitter_suppression_pct"] < 35.0 or c_1e2["probe_bitter_suppression_pct"] < 35.0)
    print("\n--- Phase 2.1 Pass Gates (6 Mandatory Checks) ---")
    print(f"  [1] In-Run Regression (continuous Supp < 35% at 1e-3 or 1e-2): "
          f"1e-3={c_1e3['probe_bitter_suppression_pct']:.1f}%, 1e-2={c_1e2['probe_bitter_suppression_pct']:.1f}% -> "
          f"{'PASS' if g1_reg else 'FAIL'}")

    policy_gates: dict[str, dict[str, Any]] = {}
    any_pass = False
    for pi, pol in enumerate(POLICIES):
        if pol == "continuous":
            continue
        l0, l2, l3 = lane_summaries[pi * 4 + 0], lane_summaries[pi * 4 + 2], lane_summaries[pi * 4 + 3]
        g2_ctrl = bool(l0["rel_l2_drift_end"] < 0.015 and l0["probe_bitter_suppression_pct"] >= 85.0)
        g3_stab = bool(l3["subcircuit_peak_hz"] <= 15.0 and l3["whole_brain_peak_hz"] <= 1.0 and l3["max_abs_w_end"] < 500.0)
        g4_carve = bool(l3["rel_l2_drift_end"] >= 0.02 and l3["cos_dist_end"] >= 0.0005)
        if pol in ("pe_gate", "pe_pulsed"):
            g5_reopen = bool(
                l3["gate_open_b1_late"] < 0.25
                and l3["gate_open_b2_onset"] >= 2.0 * l3["gate_open_b1_late"]
                and l3["delta_w_b2"] > 0.0
            )
        else:
            g5_reopen = True  # N/A for AlwaysOn soft_bound
        g6_reflex = bool(
            (l2["probe_mn9_left_sugar_hz"] >= 30.0 and l2["probe_bitter_suppression_pct"] >= 70.0)
            and (l3["probe_mn9_left_sugar_hz"] >= 30.0 and l3["probe_bitter_suppression_pct"] >= 70.0)
        )
        pol_pass = bool(g1_reg and g2_ctrl and g3_stab and g4_carve and g5_reopen and g6_reflex)
        if pol_pass:
            any_pass = True

        policy_gates[pol] = {
            "in_run_regression": g1_reg,
            "control_integrity": g2_ctrl,
            "stability": g3_stab,
            "anti_freeze_carving": g4_carve,
            "surprise_reopening": g5_reopen if pol in ("pe_gate", "pe_pulsed") else None,
            "reflex_preservation": g6_reflex,
            "pass_all": pol_pass,
        }
        print(f"\n  Policy = '{pol}' -> {'PASS' if pol_pass else 'FAIL'}")
        print(f"    [2] Control Integrity (eta=0): d={l0['rel_l2_drift_end']:.5f}<0.015, Supp={l0['probe_bitter_suppression_pct']:.1f}%>=85% -> {'PASS' if g2_ctrl else 'FAIL'}")
        print(f"    [3] Stability (eta=1e-2): SubPk={l3['subcircuit_peak_hz']:.2f}<=15, PopPk={l3['whole_brain_peak_hz']:.2f}<=1.0, Max|w|={l3['max_abs_w_end']:.1f}<500 -> {'PASS' if g3_stab else 'FAIL'}")
        print(f"    [4] Anti-Freeze Carving (1e-2): d={l3['rel_l2_drift_end']:.4f}>=0.02, c={l3['cos_dist_end']:.5f}>=0.0005 -> {'PASS' if g4_carve else 'FAIL'}")
        if pol in ("pe_gate", "pe_pulsed"):
            print(f"    [5] Surprise Reopening (1e-2): B1l={l3['gate_open_b1_late']:.3f}<0.25, B2o={l3['gate_open_b2_onset']:.3f}>=2*B1l ({l3['gate_reopen_ratio']:.2f}x), dW_B2={l3['delta_w_b2']:.4f}>0 -> {'PASS' if g5_reopen else 'FAIL'}")
        else:
            print("    [5] Surprise Reopening: N/A (AlwaysOn soft_bound)")
        print(f"    [6] Reflex Preservation: 1e-3(MN9={l2['probe_mn9_left_sugar_hz']:.1f}, Supp={l2['probe_bitter_suppression_pct']:.1f}%), "
              f"1e-2(MN9={l3['probe_mn9_left_sugar_hz']:.1f}, Supp={l3['probe_bitter_suppression_pct']:.1f}%) -> {'PASS' if g6_reflex else 'FAIL'}")

    print(f"\n>>> OVERALL PHASE 2.1 VERDICT: {'PASS' if any_pass else 'FAIL'}")

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    metrics_path = results_dir / f"exp02b_metrics{suffix}.json"
    plot_path = results_dir / f"exp02b_surprise_rescue{suffix}.png"

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": conn.version,
        "n_neurons": conn.n_neurons,
        "n_subcircuit_neurons": n_sub,
        "n_active_core_gate_neurons": int(active_core_idx.numel()),
        "split_max_abs_diff_mV": max_diff,
        "plastic_selection": sel_info,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "seed": args.seed,
        "grid": {"policies": POLICIES, "etas": ETAS, "batch_size": batch_size},
        "params": vars(args),
        "warmup": {"mn9_left_hz": warmup_mn9_l, "mn9_right_hz": warmup_mn9_r},
        "timing": {
            "stage_b_wall_sec": float(stage_b_sec),
            "stage_b_throughput_sim_ms_per_sec": float(args.sim_ms / max(stage_b_sec, 1e-9)),
            "total_wall_sec": float(total_wall_sec),
            "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
            "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        },
        "gates": {"in_run_regression": g1_reg, "by_policy": policy_gates},
        "matched_drift_comparisons": matched_drift_comparisons,
        "pass_gate": any_pass,
        "lane_summaries": lane_summaries,
        "history": history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(history, lane_summaries, plot_path, args.pe_thresh, args.k_pe)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
