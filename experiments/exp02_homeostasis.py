"""Phase 2 (v2.0): Homeostatic Banks & Reflex Preservation — 4x4 Batched Ablation.

Reuses the exact verified FlyWire v630 connectome and exact deterministic 200,000-edge
PlasticEdgeSet from Phase 1 (exp01_erosion.py).

Single batched matrix (batch_size=16) on CUDA:
  - 4 modes: ["none", "scale", "norm", "both"]
  - 4 learning rates: [0.0, 1e-4, 1e-3, 1e-2]
  - Lane index: b = mode_idx * 4 + eta_idx

Stages:
  - Stage A (500 ms, frozen): Calibrate per-neuron baseline firing rate r_base under
    100 Hz Sugar GRN drive (r_target = clamp(r_base, max=r_cap)).
  - Stage B (5,000 ms, live STDP + homeostasis): Identical Phase 1 parameters
    (M(t)=1.0, 100 Hz Sugar GRN drive, seed=42).
  - Stage C (2 x 1,000 ms, frozen post-plasticity reflex probes):
      Probe 1: Sugar 100 Hz -> post-plasticity MN9_L / MN9_R
      Probe 2: Sugar 100 Hz + Bitter 100 Hz -> post-plasticity MN9_L / MN9_R + % suppression

Evaluates all 5 Phase 2 Pass Gates honestly per homeostatic mode.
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
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.neurons import LIFParams, LIFSimulator
from src.plasticity import STDPParams, UngatedThreeFactorSTDP

MODES = ["none", "scale", "norm", "both"]
ETAS = [0.0, 1e-4, 1e-3, 1e-2]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 2 (v2.0): Homeostatic Banks 4x4 ablation")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device")
    ap.add_argument("--w-syn", type=float, default=0.275, help="Unit synaptic weight in mV")
    ap.add_argument("--t-delay", type=float, default=1.8, help="Synaptic delay in ms")
    ap.add_argument("--sugar-hz", type=float, default=100.0, help="Sugar GRN Poisson drive (Hz)")
    ap.add_argument("--bitter-hz", type=float, default=100.0, help="Bitter GRN Poisson drive (Hz)")
    ap.add_argument("--max-edges", type=int, default=200_000, help="Max plastic recurrent edges (matches v1.0)")
    ap.add_argument("--max-hops", type=int, default=2, help="BFS hops from Sugar GRNs (matches v1.0)")
    ap.add_argument("--warmup-ms", type=float, default=500.0, help="Stage A frozen warmup duration (ms)")
    ap.add_argument("--sim-ms", type=float, default=5000.0, help="Stage B live plasticity duration (ms)")
    ap.add_argument("--probe-ms", type=float, default=1000.0, help="Stage C probe duration each (ms)")
    ap.add_argument("--window-ms", type=float, default=50.0, help="Logging window during Stage B (ms)")
    ap.add_argument("--tau-rate", type=float, default=250.0, help="EMA firing-rate time constant (ms)")
    ap.add_argument("--r-cap", type=float, default=25.0, help="Ceiling on target rate r_target (Hz)")
    ap.add_argument("--homeo-interval-ms", type=float, default=10.0, help="Homeostasis update interval (ms)")
    ap.add_argument("--gamma-scale", type=float, default=0.002, help="Multiplicative scaling gain per update")
    ap.add_argument("--alpha-norm", type=float, default=0.15, help="Soft E/I normalization alpha per update")
    ap.add_argument("--mod-signal", type=float, default=1.0, help="Constant chemical wash M(t)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--tag", type=str, default="", help="Optional suffix tag for outputs")
    return ap.parse_args()


def _check_upstream_gates() -> None:
    for fname, label in [("exp00_metrics.json", "Phase 0"), ("exp01_metrics.json", "Phase 1")]:
        p = REPO_ROOT / "results" / fname
        if not p.is_file():
            raise RuntimeError(f"{label} metrics missing at {p}.")
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d.get("pass_gate", False):
            raise RuntimeError(f"{label} pass_gate is False. Refusing to run Phase 2.")


@torch.no_grad()
def _compute_cosine_distance(weights: torch.Tensor, w_init: torch.Tensor) -> list[float]:
    wi = w_init.unsqueeze(1)
    num = (weights * wi).sum(dim=0)
    denom = torch.linalg.vector_norm(weights, dim=0) * torch.linalg.vector_norm(w_init).clamp(min=1e-12)
    cos_sim = torch.where(denom > 1e-12, num / denom.clamp(min=1e-12), torch.zeros_like(num))
    cos_dist = (1.0 - cos_sim).clamp(min=0.0)
    return [float(x) for x in cos_dist.cpu().tolist()]


def make_plot(
    history: dict[str, Any],
    lane_summaries: list[dict[str, Any]],
    warmup_mn9_l: float,
    out_path: Path,
    gamma_scale: float,
    alpha_norm: float,
    r_cap: float,
) -> None:
    t_ms = np.array(history["t_ms"])
    sub_hz = np.array(history["subcircuit_rate_hz"])     # [T, 16]
    drift = np.array(history["rel_l2_drift"])            # [T, 16]
    max_w = np.array(history["max_abs_w"])               # [T, 16]

    mode_colors = {"none": "#dc2626", "scale": "#2563eb", "norm": "#059669", "both": "#7c3aed"}
    mode_labels = {"none": "none (v1.0 ctrl)", "scale": "scale", "norm": "norm", "both": "both"}

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=140)
    fig.suptitle(
        f"Phase 2 (v2.0): Homeostatic Banks 4x4 Ablation "
        f"(gamma={gamma_scale}, alpha={alpha_norm}, r_cap={r_cap} Hz)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Sub-circuit Hz at eta=1e-2 across all 4 modes
    ax = axes[0, 0]
    for mi, m in enumerate(MODES):
        b = mi * 4 + 3  # eta = 1e-2
        ax.plot(t_ms, sub_hz[:, b], color=mode_colors[m], lw=1.9, label=f"{mode_labels[m]} (eta=1e-2)")
    ax.axhline(15.0, color="#111827", ls="--", lw=1.0, alpha=0.7, label="15 Hz Stability Gate")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Sub-Circuit Mean Rate (Hz)")
    ax.set_title("Sub-Circuit Firing Rate @ eta=1e-2 (50 ms bins)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Relative L2 Weight Drift (eta=1e-2 solid, eta=1e-3 dashed)
    ax = axes[0, 1]
    for mi, m in enumerate(MODES):
        b2 = mi * 4 + 3  # eta = 1e-2
        b1 = mi * 4 + 2  # eta = 1e-3
        ax.semilogy(t_ms, np.maximum(drift[:, b2], 1e-6), color=mode_colors[m], lw=1.9, label=f"{mode_labels[m]} (1e-2)")
        ax.semilogy(t_ms, np.maximum(drift[:, b1], 1e-6), color=mode_colors[m], lw=1.1, ls="--", alpha=0.65)
    ax.axhline(0.02, color="#111827", ls=":", lw=1.1, alpha=0.8, label="0.02 Anti-Freeze Floor")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("||w(t) - w_init|| / ||w_init|| (log)")
    ax.set_title("Weight Relative L2 Drift (solid: 1e-2, dashed: 1e-3)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # Panel C: max |w| (mV, log scale) at eta=1e-2
    ax = axes[1, 0]
    for mi, m in enumerate(MODES):
        b = mi * 4 + 3
        ax.semilogy(t_ms, np.maximum(max_w[:, b], 1e-3), color=mode_colors[m], lw=1.9, label=f"{mode_labels[m]} (eta=1e-2)")
    ax.axhline(500.0, color="#111827", ls="--", lw=1.0, alpha=0.7, label="500 mV Weight Gate")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("max |w| (mV, log)")
    ax.set_title("Maximum Plastic Weight Magnitude @ eta=1e-2")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # Panel D: Stage C Reflex Preservation @ eta=1e-2
    ax = axes[1, 1]
    x = np.arange(len(MODES))
    w = 0.35
    sugar_vals = [lane_summaries[mi * 4 + 3]["probe_mn9_left_sugar_hz"] for mi in range(len(MODES))]
    both_vals = [lane_summaries[mi * 4 + 3]["probe_mn9_left_both_hz"] for mi in range(len(MODES))]
    supps = [lane_summaries[mi * 4 + 3]["probe_bitter_suppression_pct"] for mi in range(len(MODES))]
    ax.bar(x - w / 2, sugar_vals, width=w, color="#2563eb", label="Sugar (100 Hz)")
    ax.bar(x + w / 2, both_vals, width=w, color="#7c3aed", label="Sugar + Bitter (100 Hz)")
    ax.axhline(warmup_mn9_l, color="#059669", ls=":", lw=1.2, label=f"Warmup MN9_L ({warmup_mn9_l:.1f} Hz)")
    ax.axhline(15.0, color="#111827", ls="--", lw=1.0, alpha=0.7, label="15 Hz Anti-Lobotomy Floor")
    for i, (sv, bv, sp) in enumerate(zip(sugar_vals, both_vals, supps)):
        ax.text(i - w / 2, sv + 1.5, f"{sv:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.text(i + w / 2, bv + 1.5, f"{bv:.1f}\n({sp:.0f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([mode_labels[m] for m in MODES], fontsize=9)
    ax.set_ylabel("MN9_L Firing Rate (Hz)")
    ax.set_title("Stage C Reflex Preservation @ eta=1e-2 (frozen probe)")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    _check_upstream_gates()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    batch_size = len(MODES) * len(ETAS)  # 16
    lane_modes = [m for m in MODES for _ in ETAS]
    lane_etas = [e for _ in MODES for e in ETAS]

    print("=" * 78)
    print("PHASE 2 (v2.0): HOMEOSTATIC BANKS & REFLEX PRESERVATION [4x4 MATRIX, B=16]")
    print("=" * 78)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | torch: {torch.__version__}")
    print(f"Hyperparams: gamma_scale={args.gamma_scale}, alpha_norm={args.alpha_norm}, "
          f"r_cap={args.r_cap} Hz, tau_rate={args.tau_rate} ms, interval={args.homeo_interval_ms} ms")

    verified_path = REPO_ROOT / "data" / "flywire" / "verified_ids.json"
    conn = load_flywire_connectome(verified_path, w_syn=args.w_syn, device=device)
    g = conn.metadata["groups"]
    sugar_idx = g["sugar_grn_right"]["indices"]
    bitter_idx = g["bitter_grn"]["indices"]
    mn9_l_idx = g["mn9_left"]["indices"][0]
    mn9_r_idx = g["mn9_right"]["indices"][0]

    # Exact same PlasticEdgeSet selection rule as Phase 1 (exp01_erosion.py)
    plastic_mask, sel_info = select_recurrent_plastic_mask(
        conn,
        seed_neuron_indices=list(sugar_idx),
        max_edges=args.max_edges,
        exclude_neuron_indices=list(sugar_idx) + list(bitter_idx),
        max_hops=args.max_hops,
        min_abs_count=1.0,
    )
    print(f"PlasticEdgeSet (matching v1.0): {sel_info['n_selected_edges']:,} edges "
          f"(exc={sel_info['n_excitatory']:,}, inh={sel_info['n_inhibitory']:,}, core={sel_info['n_core_neurons']:,})")

    W_frozen_csr, plastic_edges = split_connectome(conn, plastic_mask, batch_size=batch_size, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, plastic_edges, conn.n_neurons, batch_size=batch_size, device=device)
    print(f"Split equivalence check PASSED: max_abs_diff = {max_diff:.3e} mV")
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
    )
    stdp = UngatedThreeFactorSTDP(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        etas=lane_etas,
        params=stdp_params,
    )
    homeo_params = HomeostasisParams(
        dt=lif_params.dt,
        tau_rate=args.tau_rate,
        r_cap=args.r_cap,
        homeo_interval_ms=args.homeo_interval_ms,
        gamma_scale=args.gamma_scale,
        alpha_norm=args.alpha_norm,
    )
    homeo = HomeostaticBank(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        lane_modes=lane_modes,
        params=homeo_params,
    )
    print(f"STDP est. VRAM: {stdp.est_vram_mb:.1f} MB | Grid: {MODES} x {ETAS}")

    sub_neurons = torch.unique(torch.cat([plastic_edges.pre_idx, plastic_edges.post_idx]))
    n_sub = int(sub_neurons.numel())

    sugar_rates = torch.full((len(sugar_idx), batch_size), args.sugar_hz, dtype=torch.float32, device=device)
    sugar_poi_idx, sugar_poi_probs = sim.configure_poisson_inputs(sugar_idx, sugar_rates, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_total0 = time.perf_counter()

    # =========================================================================
    # STAGE A — Warmup Calibration (500 ms, Frozen)
    # =========================================================================
    warmup_steps = int(round(args.warmup_ms / lif_params.dt))
    warmup_sec = args.warmup_ms / 1000.0
    warmup_counts = torch.zeros((conn.n_neurons, batch_size), dtype=torch.float32, device=device)
    for _ in tqdm(range(warmup_steps), desc="Stage A Warmup", unit="step", leave=False):
        spk = sim.step(sugar_poi_idx, sugar_poi_probs)
        warmup_counts.add_(spk.to(torch.float32))

    # Mean baseline rate per neuron averaged across all 16 identical frozen warmup lanes
    r_base = warmup_counts.mean(dim=1) / warmup_sec
    warmup_mn9_l = float(r_base[mn9_l_idx].item())
    warmup_mn9_r = float(r_base[mn9_r_idx].item())
    warmup_active = int((r_base > 0.0).sum().item())
    warmup_above_cap = int((r_base > args.r_cap).sum().item())
    print(f"\nStage A Warmup ({args.warmup_ms:.0f} ms): MN9_L={warmup_mn9_l:.1f} Hz | MN9_R={warmup_mn9_r:.1f} Hz | "
          f"active={warmup_active} | neurons > r_cap ({args.r_cap} Hz)={warmup_above_cap}")

    # =========================================================================
    # STAGE B — Sustained Plasticity Stress Test (5,000 ms, Live STDP + Homeo)
    # =========================================================================
    sim.reset_state()
    sim.rng.manual_seed(args.seed)
    sugar_poi_idx, sugar_poi_probs = sim.configure_poisson_inputs(sugar_idx, sugar_rates, zero_refractory_on_active=True)
    homeo.set_baseline_rates(r_base)

    n_steps = int(round(args.sim_ms / lif_params.dt))
    win_steps = int(round(args.window_ms / lif_params.dt))
    win_sec = args.window_ms / 1000.0

    win_all_spk = torch.zeros(batch_size, dtype=torch.float32, device=device)
    win_sub_spk = torch.zeros(batch_size, dtype=torch.float32, device=device)
    win_mn9_spk = torch.zeros(batch_size, dtype=torch.float32, device=device)

    history: dict[str, list[Any]] = {
        "t_ms": [],
        "whole_brain_rate_hz": [],
        "subcircuit_rate_hz": [],
        "mn9_left_rate_hz": [],
        "mean_abs_w": [],
        "max_abs_w": [],
        "rel_l2_drift": [],
        "cos_dist": [],
        "zeroed_frac": [],
        "gt_10x_mean_init_frac": [],
    }

    t_b0 = time.perf_counter()
    for step in tqdm(range(n_steps), desc="Stage B (B=16)", unit="step", leave=False):
        t_ms = (step + 1) * lif_params.dt
        spk = sim.step(sugar_poi_idx, sugar_poi_probs)
        stdp.update(spk, mod_signal=args.mod_signal, t_ms=t_ms)
        homeo.update_rates(spk)
        homeo.apply(step + 1, diverged_lanes=stdp._diverged)

        win_all_spk.add_(spk.sum(dim=0).to(torch.float32))
        win_sub_spk.add_(spk.index_select(0, sub_neurons).sum(dim=0).to(torch.float32))
        win_mn9_spk.add_(spk[mn9_l_idx].to(torch.float32))

        if (step + 1) % win_steps == 0:
            ws = stdp.weight_stats()
            cd = _compute_cosine_distance(plastic_edges.weights, plastic_edges.w_init)
            history["t_ms"].append(float(t_ms))
            history["whole_brain_rate_hz"].append((win_all_spk / (conn.n_neurons * win_sec)).cpu().tolist())
            history["subcircuit_rate_hz"].append((win_sub_spk / (n_sub * win_sec)).cpu().tolist())
            history["mn9_left_rate_hz"].append((win_mn9_spk / win_sec).cpu().tolist())
            history["mean_abs_w"].append(ws["mean_abs_w"])
            history["max_abs_w"].append(ws["max_abs_w"])
            history["rel_l2_drift"].append(ws["rel_l2_drift"])
            history["cos_dist"].append(cd)
            history["zeroed_frac"].append(ws["zeroed_frac"])
            history["gt_10x_mean_init_frac"].append(ws["gt_10x_mean_init_frac"])
            win_all_spk.zero_()
            win_sub_spk.zero_()
            win_mn9_spk.zero_()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stage_b_sec = time.perf_counter() - t_b0
    final_ws = stdp.weight_stats()
    final_cd = _compute_cosine_distance(plastic_edges.weights, plastic_edges.w_init)

    # =========================================================================
    # STAGE C — Post-Plasticity Biological Reflex Preservation Probes (Frozen)
    # =========================================================================
    probe_steps = int(round(args.probe_ms / lif_params.dt))
    probe_sec = args.probe_ms / 1000.0

    # Probe 1: Sugar 100 Hz (frozen modified weights)
    sim.reset_state()
    sim.rng.manual_seed(args.seed + 100)
    p1_idx, p1_probs = sim.configure_poisson_inputs(sugar_idx, sugar_rates, zero_refractory_on_active=True)
    p1_mn9_l = torch.zeros(batch_size, dtype=torch.float32, device=device)
    p1_mn9_r = torch.zeros(batch_size, dtype=torch.float32, device=device)
    for _ in tqdm(range(probe_steps), desc="Stage C Probe 1 (Sugar)", unit="step", leave=False):
        spk = sim.step(p1_idx, p1_probs)
        p1_mn9_l.add_(spk[mn9_l_idx].to(torch.float32))
        p1_mn9_r.add_(spk[mn9_r_idx].to(torch.float32))
    probe_sugar_l = (p1_mn9_l / probe_sec).cpu().tolist()
    probe_sugar_r = (p1_mn9_r / probe_sec).cpu().tolist()

    # Probe 2: Sugar 100 Hz + Bitter 100 Hz (frozen modified weights)
    sim.reset_state()
    sim.rng.manual_seed(args.seed + 200)
    sb_idx = list(sugar_idx) + list(bitter_idx)
    sb_rates = torch.zeros((len(sb_idx), batch_size), dtype=torch.float32, device=device)
    sb_rates[: len(sugar_idx), :] = args.sugar_hz
    sb_rates[len(sugar_idx) :, :] = args.bitter_hz
    p2_idx, p2_probs = sim.configure_poisson_inputs(sb_idx, sb_rates, zero_refractory_on_active=True)
    p2_mn9_l = torch.zeros(batch_size, dtype=torch.float32, device=device)
    p2_mn9_r = torch.zeros(batch_size, dtype=torch.float32, device=device)
    for _ in tqdm(range(probe_steps), desc="Stage C Probe 2 (Sugar+Bitter)", unit="step", leave=False):
        spk = sim.step(p2_idx, p2_probs)
        p2_mn9_l.add_(spk[mn9_l_idx].to(torch.float32))
        p2_mn9_r.add_(spk[mn9_r_idx].to(torch.float32))
    probe_both_l = (p2_mn9_l / probe_sec).cpu().tolist()
    probe_both_r = (p2_mn9_r / probe_sec).cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall_sec = time.perf_counter() - t_total0
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

    # Build 16-lane summary table
    sub_arr = np.array(history["subcircuit_rate_hz"])
    pop_arr = np.array(history["whole_brain_rate_hz"])
    lane_summaries: list[dict[str, Any]] = []

    print(f"\n--- Stage B + C Summary (B=16, Stage B={stage_b_sec:.1f}s "
          f"[{args.sim_ms/max(stage_b_sec,1e-9):.1f} sim_ms/s], "
          f"Total={total_wall_sec:.1f}s, Peak VRAM={peak_bytes/(1024**2):.1f} MB) ---")
    print(f"{'Lane':>4} {'Mode':>5} {'Eta':>7} | {'SubEnd':>6} {'SubPk':>6} {'PopPk':>6} | "
          f"{'L2Drift':>7} {'CosDist':>8} {'Max|w|':>8} {'Zero%':>5} | {'MN9_S':>5} {'MN9_SB':>6} {'Supp%':>6}")
    print("-" * 112)

    for b in range(batch_size):
        m = lane_modes[b]
        eta = lane_etas[b]
        sub_end = float(sub_arr[-10:, b].mean())
        sub_peak = float(sub_arr[:, b].max())
        pop_end = float(pop_arr[-10:, b].mean())
        pop_peak = float(pop_arr[:, b].max())
        sl = float(probe_sugar_l[b])
        bl = float(probe_both_l[b])
        sr = float(probe_sugar_r[b])
        br = float(probe_both_r[b])
        supp = float(100.0 * (sl - bl) / sl) if sl > 0.0 else 0.0

        rec = {
            "lane": b,
            "mode": m,
            "eta": float(eta),
            "subcircuit_end_hz": sub_end,
            "subcircuit_peak_hz": sub_peak,
            "whole_brain_end_hz": pop_end,
            "whole_brain_peak_hz": pop_peak,
            "rel_l2_drift_end": float(final_ws["rel_l2_drift"][b]),
            "cos_dist_end": float(final_cd[b]),
            "mean_abs_w_end": float(final_ws["mean_abs_w"][b]),
            "max_abs_w_end": float(final_ws["max_abs_w"][b]),
            "zeroed_frac_end": float(final_ws["zeroed_frac"][b]),
            "gt_10x_mean_init_frac_end": float(final_ws["gt_10x_mean_init_frac"][b]),
            "diverged": bool(final_ws["diverged"][b]),
            "t_blowup_ms": final_ws["t_blowup_ms"][b],
            "probe_mn9_left_sugar_hz": sl,
            "probe_mn9_right_sugar_hz": sr,
            "probe_mn9_left_both_hz": bl,
            "probe_mn9_right_both_hz": br,
            "probe_bitter_suppression_pct": supp,
        }
        lane_summaries.append(rec)
        print(
            f"{b:4d} {m:>5s} {eta:7.1e} | {sub_end:6.2f} {sub_peak:6.2f} {pop_peak:6.2f} | "
            f"{rec['rel_l2_drift_end']:7.3f} {rec['cos_dist_end']:8.5f} {rec['max_abs_w_end']:8.1f} "
            f"{rec['zeroed_frac_end']*100:5.1f} | {sl:5.1f} {bl:6.1f} {supp:6.1f}"
        )

    # =========================================================================
    # AUTOMATIC 5-GATE EVALUATION
    # =========================================================================
    gate_regression = bool(lane_summaries[3]["subcircuit_peak_hz"] >= 40.0)
    print("\n--- Phase 2 Pass Gates (5 Mandatory Checks) ---")
    print(f"  [1] In-Run Regression (none, eta=1e-2, sub_peak >= 40 Hz): "
          f"{lane_summaries[3]['subcircuit_peak_hz']:.2f} Hz -> {'PASS' if gate_regression else 'FAIL'}")

    mode_gates: dict[str, dict[str, Any]] = {}
    any_mode_pass = False
    for mi, m in enumerate(MODES):
        if m == "none":
            continue
        l0 = lane_summaries[mi * 4 + 0]  # eta=0.0
        l2 = lane_summaries[mi * 4 + 2]  # eta=1e-3
        l3 = lane_summaries[mi * 4 + 3]  # eta=1e-2

        g2_ctrl = bool(l0["rel_l2_drift_end"] < 0.01)
        g3_tamed = bool(
            (l3["subcircuit_peak_hz"] <= 15.0)
            and (l3["whole_brain_peak_hz"] <= 1.0)
            and (l3["max_abs_w_end"] < 500.0)
        )
        g4_antifreeze = bool(
            (l2["rel_l2_drift_end"] >= 0.02 and l2["cos_dist_end"] >= 0.0005)
            and (l3["rel_l2_drift_end"] >= 0.02 and l3["cos_dist_end"] >= 0.0005)
        )
        g5_antilobotomy = bool(
            (l3["probe_mn9_left_sugar_hz"] >= 15.0)
            and (l3["probe_bitter_suppression_pct"] >= 60.0)
        )
        mode_pass = bool(gate_regression and g2_ctrl and g3_tamed and g4_antifreeze and g5_antilobotomy)
        if mode_pass:
            any_mode_pass = True

        mode_gates[m] = {
            "in_run_regression": gate_regression,
            "control_integrity": g2_ctrl,
            "erosion_tamed": g3_tamed,
            "anti_freeze": g4_antifreeze,
            "anti_lobotomy": g5_antilobotomy,
            "pass_all": mode_pass,
        }
        print(f"\n  Mode = '{m}' -> {'PASS' if mode_pass else 'FAIL'}")
        print(f"    [2] Control Integrity (eta=0 drift < 0.01):        {l0['rel_l2_drift_end']:.5f} -> {'PASS' if g2_ctrl else 'FAIL'}")
        print(f"    [3] Erosion Tamed (eta=1e-2): sub_pk={l3['subcircuit_peak_hz']:.2f}<=15, "
              f"pop_pk={l3['whole_brain_peak_hz']:.2f}<=1.0, max|w|={l3['max_abs_w_end']:.1f}<500 -> {'PASS' if g3_tamed else 'FAIL'}")
        print(f"    [4] Anti-Freeze: 1e-3(d={l2['rel_l2_drift_end']:.4f}, c={l2['cos_dist_end']:.5f}), "
              f"1e-2(d={l3['rel_l2_drift_end']:.4f}, c={l3['cos_dist_end']:.5f}) -> {'PASS' if g4_antifreeze else 'FAIL'}")
        print(f"    [5] Anti-Lobotomy (eta=1e-2): MN9_S={l3['probe_mn9_left_sugar_hz']:.1f}>=15, "
              f"Supp={l3['probe_bitter_suppression_pct']:.1f}%>=60% -> {'PASS' if g5_antilobotomy else 'FAIL'}")

    print(f"\n>>> OVERALL PHASE 2 VERDICT: {'PASS' if any_mode_pass else 'FAIL'}")

    # Save metrics & plot
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    metrics_path = results_dir / f"exp02_metrics{suffix}.json"
    plot_path = results_dir / f"exp02_homeostasis{suffix}.png"

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": conn.version,
        "n_neurons": conn.n_neurons,
        "n_subcircuit_neurons": n_sub,
        "split_max_abs_diff_mV": max_diff,
        "plastic_selection": sel_info,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "seed": args.seed,
        "grid": {"modes": MODES, "etas": ETAS, "batch_size": batch_size},
        "params": {
            "w_syn_mV": args.w_syn,
            "t_delay_ms": args.t_delay,
            "sugar_hz": args.sugar_hz,
            "bitter_hz": args.bitter_hz,
            "mod_signal": args.mod_signal,
            "warmup_ms": args.warmup_ms,
            "sim_ms": args.sim_ms,
            "probe_ms": args.probe_ms,
            "window_ms": args.window_ms,
            "tau_rate_ms": args.tau_rate,
            "r_cap_hz": args.r_cap,
            "r_base_upscale_min_hz": homeo_params.r_base_upscale_min,
            "homeo_interval_ms": args.homeo_interval_ms,
            "gamma_scale": args.gamma_scale,
            "inh_scale_ratio": homeo_params.inh_scale_ratio,
            "alpha_norm": args.alpha_norm,
            "tau_plus_ms": stdp_params.tau_plus,
            "tau_minus_ms": stdp_params.tau_minus,
            "tau_e_ms": stdp_params.tau_e,
        },
        "warmup": {
            "mn9_left_hz": warmup_mn9_l,
            "mn9_right_hz": warmup_mn9_r,
            "active_neurons": warmup_active,
            "neurons_above_r_cap": warmup_above_cap,
        },
        "timing": {
            "stage_b_wall_sec": float(stage_b_sec),
            "stage_b_throughput_sim_ms_per_sec": float(args.sim_ms / max(stage_b_sec, 1e-9)),
            "total_wall_sec": float(total_wall_sec),
            "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
            "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        },
        "gates": {
            "in_run_regression": gate_regression,
            "by_mode": mode_gates,
        },
        "pass_gate": any_mode_pass,
        "lane_summaries": lane_summaries,
        "history": history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(history, lane_summaries, warmup_mn9_l, plot_path, args.gamma_scale, args.alpha_norm, args.r_cap)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
