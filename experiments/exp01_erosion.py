"""Phase 1: Controlled Erosion — Raw Ungated 3-Factor STDP Destabilization Test.

Gate Check: Requires Phase 0 (results/exp00_metrics.json) pass_gate == True.

Unfreezes a targeted recurrent PlasticEdgeSet starting from the verified FlyWire
connectome under sustained Poisson sensory stimulation (5000 ms, constant chemical
wash M(t) = 1.0, NO homeostasis, NO PE+/PE- gating, NO upper weight clipping).
Runs batch_size=4 in parallel across 4 learning rates (default: [0.0, 1e-4, 1e-3, 1e-2]).

Pass Gate (Controlled Failure):
  - eta = 0.0 frozen control remains stable throughout 5000 ms (zero weight drift).
  - At least one non-zero eta destabilizes the recurrent circuit (epileptic firing
    saturation >3x control, or catastrophic weight blowup/collapse).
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
from src.neurons import LIFParams, LIFSimulator
from src.plasticity import STDPParams, UngatedThreeFactorSTDP


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 1: Controlled Erosion (ungated 3-factor STDP)")
    ap.add_argument("--w-syn", type=float, default=0.275, help="Unit synaptic weight in mV")
    ap.add_argument("--t-delay", type=float, default=1.8, help="Synaptic delay in ms")
    ap.add_argument("--sim-ms", type=float, default=5000.0, help="Total simulation duration in ms")
    ap.add_argument("--window-ms", type=float, default=50.0, help="Logging window in ms")
    ap.add_argument("--sugar-hz", type=float, default=100.0, help="Sustained Sugar GRN Poisson drive (Hz)")
    ap.add_argument("--bitter-hz", type=float, default=0.0, help="Optional Bitter GRN Poisson drive (Hz)")
    ap.add_argument("--max-edges", type=int, default=200_000, help="Max plastic recurrent edges")
    ap.add_argument("--max-hops", type=int, default=2, help="BFS hops from sensory seeds for core selection")
    ap.add_argument(
        "--etas",
        type=float,
        nargs=4,
        default=[0.0, 1e-4, 1e-3, 1e-2],
        help="Exactly 4 learning rates for parallel batch_size=4 sweep",
    )
    ap.add_argument("--mod-signal", type=float, default=1.0, help="Constant chemical wash M(t)")
    ap.add_argument("--a-plus", type=float, default=1.0, help="STDP LTP amplitude")
    ap.add_argument("--a-minus", type=float, default=1.0, help="STDP LTD amplitude")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--tag", type=str, default="", help="Optional output filename suffix tag")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device")
    return ap.parse_args()


def _check_phase0_gate() -> None:
    p0_path = REPO_ROOT / "results" / "exp00_metrics.json"
    if not p0_path.is_file():
        raise RuntimeError(
            "Phase 0 metrics not found at results/exp00_metrics.json. "
            "Run experiments/exp00_dry_riverbed.py first."
        )
    p0 = json.loads(p0_path.read_text(encoding="utf-8"))
    if not p0.get("pass_gate", False):
        raise RuntimeError("Phase 0 Pass Gate is FAIL. Phase 1 cannot run until Phase 0 passes.")


def make_plot(history: dict[str, Any], etas: list[float], final_w: np.ndarray, w_init: np.ndarray, out_path: Path) -> None:
    t_ms = np.array(history["t_ms"])
    sub_hz = np.array(history["subcircuit_rate_hz"])     # [T, 4]
    pop_hz = np.array(history["whole_brain_rate_hz"])    # [T, 4]
    drift = np.array(history["rel_l2_drift"])            # [T, 4]
    mean_w = np.array(history["mean_abs_w"])             # [T, 4]

    colors = ["#111827", "#2563eb", "#d97706", "#dc2626"]
    labels = [f"eta={e:g} (control)" if e == 0.0 else f"eta={e:g}" for e in etas]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    fig.suptitle(
        "Phase 1: Controlled Erosion — Ungated 3-Factor STDP (M(t)=1.0, No Homeostasis, No Upper Clip)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Plastic Sub-circuit Population Firing Rate
    ax = axes[0, 0]
    for b in range(4):
        ax.plot(t_ms, sub_hz[:, b], color=colors[b], lw=1.8, label=labels[b])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Mean Firing Rate (Hz)")
    ax.set_title("Plastic Sub-Circuit Firing Rate (50 ms bins)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Whole-Brain Population Firing Rate
    ax = axes[0, 1]
    for b in range(4):
        ax.plot(t_ms, pop_hz[:, b], color=colors[b], lw=1.8, label=labels[b])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Mean Firing Rate (Hz)")
    ax.set_title("Whole-Brain Population Firing Rate (50 ms bins)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Relative L2 Weight Drift (log scale)
    ax = axes[1, 0]
    for b in range(4):
        vals = np.maximum(drift[:, b], 1e-8)
        ax.semilogy(t_ms, vals, color=colors[b], lw=1.8, label=labels[b])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("||w(t) - w_init|| / ||w_init|| (log)")
    ax.set_title("Plastic Weight Relative L2 Drift")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # Panel D: Final |w| Distribution (log10)
    ax = axes[1, 1]
    bins = np.linspace(-4, 4, 80)
    init_log = np.log10(np.maximum(np.abs(w_init), 1e-4))
    ax.hist(init_log, bins=bins, density=True, histtype="step", lw=2.0, color="#6b7280", ls="--", label="w_init")
    for b in range(1, 4):
        fl = np.log10(np.maximum(np.abs(final_w[:, b]), 1e-4))
        ax.hist(fl, bins=bins, density=True, histtype="step", lw=1.7, color=colors[b], label=labels[b])
    ax.set_xlabel("log10(|w| mV)")
    ax.set_ylabel("Density")
    ax.set_title("Final Plastic Weight Magnitude Distribution (End of Run)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    _check_phase0_gate()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    print("=" * 72)
    print("PHASE 1: CONTROLLED EROSION [REAL FLYWIRE, UNGATED 3-FACTOR STDP]")
    print("=" * 72)

    verified_path = REPO_ROOT / "data" / "flywire" / "verified_ids.json"
    conn = load_flywire_connectome(verified_path, w_syn=args.w_syn, device=device)
    g = conn.metadata["groups"]
    sugar_idx = g["sugar_grn_right"]["indices"]
    bitter_idx = g["bitter_grn"]["indices"]
    mn9_l_idx = g["mn9_left"]["indices"][0]

    seed_indices = list(sugar_idx) + (list(bitter_idx) if args.bitter_hz > 0 else [])
    exclude_indices = list(sugar_idx) + list(bitter_idx)
    plastic_mask, sel_info = select_recurrent_plastic_mask(
        conn,
        seed_neuron_indices=seed_indices,
        max_edges=args.max_edges,
        exclude_neuron_indices=exclude_indices,
        max_hops=args.max_hops,
        min_abs_count=1.0,
    )
    print(f"Selected PlasticEdgeSet: {sel_info['n_selected_edges']:,} edges "
          f"(exc={sel_info['n_excitatory']:,}, inh={sel_info['n_inhibitory']:,}, "
          f"candidates={sel_info['n_candidate_edges']:,}, core_neurons={sel_info['n_core_neurons']:,})")

    W_frozen_csr, plastic_edges = split_connectome(conn, plastic_mask, batch_size=4, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, plastic_edges, conn.n_neurons, batch_size=4, device=device)
    print(f"Split equivalence check PASSED: max_abs_diff = {max_diff:.3e} mV")

    # Release unsplit CSR matrix to save VRAM
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lif_params = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    sim = LIFSimulator(
        n_neurons=conn.n_neurons,
        batch_size=4,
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
        a_plus=args.a_plus,
        a_minus=args.a_minus,
        enforce_dales_sign=True,
    )
    stdp = UngatedThreeFactorSTDP(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        etas=args.etas,
        params=stdp_params,
    )
    print(f"STDP VRAM estimate: {stdp.est_vram_mb:.1f} MB | etas={args.etas} | M(t)={args.mod_signal}")

    # Identical sustained sensory drive across all 4 batch lanes
    all_poi = list(sugar_idx) + (list(bitter_idx) if args.bitter_hz > 0 else [])
    rates = torch.zeros((len(all_poi), 4), dtype=torch.float32, device=device)
    rates[: len(sugar_idx), :] = args.sugar_hz
    if args.bitter_hz > 0:
        rates[len(sugar_idx) :, :] = args.bitter_hz
    poi_idx, poi_probs = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)

    # Sub-circuit neuron index mask (unique pre U post in PlasticEdgeSet)
    sub_neurons = torch.unique(torch.cat([plastic_edges.pre_idx, plastic_edges.post_idx]))
    n_sub = int(sub_neurons.numel())

    n_steps = int(round(args.sim_ms / lif_params.dt))
    win_steps = int(round(args.window_ms / lif_params.dt))
    win_sec = args.window_ms / 1000.0

    win_all_spk = torch.zeros(4, dtype=torch.float32, device=device)
    win_sub_spk = torch.zeros(4, dtype=torch.float32, device=device)
    win_mn9_spk = torch.zeros(4, dtype=torch.float32, device=device)

    history: dict[str, list[Any]] = {
        "t_ms": [],
        "whole_brain_rate_hz": [],
        "subcircuit_rate_hz": [],
        "mn9_left_rate_hz": [],
        "mean_abs_w": [],
        "max_abs_w": [],
        "rel_l2_drift": [],
        "zeroed_frac": [],
        "gt_10x_mean_init_frac": [],
    }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for step in tqdm(range(n_steps), desc="Phase 1 (B=4)", unit="step", leave=False):
        t_ms = (step + 1) * lif_params.dt
        spk = sim.step(poi_idx, poi_probs)
        stdp.update(spk, mod_signal=args.mod_signal, t_ms=t_ms)

        win_all_spk.add_(spk.sum(dim=0).to(torch.float32))
        win_sub_spk.add_(spk.index_select(0, sub_neurons).sum(dim=0).to(torch.float32))
        win_mn9_spk.add_(spk[mn9_l_idx].to(torch.float32))

        if (step + 1) % win_steps == 0:
            ws = stdp.weight_stats()
            history["t_ms"].append(float(t_ms))
            history["whole_brain_rate_hz"].append((win_all_spk / (conn.n_neurons * win_sec)).cpu().tolist())
            history["subcircuit_rate_hz"].append((win_sub_spk / (n_sub * win_sec)).cpu().tolist())
            history["mn9_left_rate_hz"].append((win_mn9_spk / win_sec).cpu().tolist())
            history["mean_abs_w"].append(ws["mean_abs_w"])
            history["max_abs_w"].append(ws["max_abs_w"])
            history["rel_l2_drift"].append(ws["rel_l2_drift"])
            history["zeroed_frac"].append(ws["zeroed_frac"])
            history["gt_10x_mean_init_frac"].append(ws["gt_10x_mean_init_frac"])
            win_all_spk.zero_()
            win_sub_spk.zero_()
            win_mn9_spk.zero_()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    final_ws = stdp.weight_stats()

    sub_arr = np.array(history["subcircuit_rate_hz"])
    pop_arr = np.array(history["whole_brain_rate_hz"])
    drift_arr = np.array(history["rel_l2_drift"])

    # Summarize per-lane outcome
    ctrl_sub_mean = float(sub_arr[:, 0].mean())
    ctrl_pop_mean = float(pop_arr[:, 0].mean())
    ctrl_drift_max = float(drift_arr[:, 0].max())

    lane_summaries = []
    any_destabilized = False
    print(f"\n--- Phase 1 Results (sim={args.sim_ms:.0f} ms, wall={wall_sec:.2f} s, "
          f"tput={args.sim_ms/max(wall_sec,1e-9):.1f} sim_ms/s, "
          f"peak_VRAM={peak_bytes/(1024**2):.1f} MB) ---")
    for b, eta in enumerate(args.etas):
        sub_end = float(sub_arr[-10:, b].mean())
        sub_peak = float(sub_arr[:, b].max())
        pop_end = float(pop_arr[-10:, b].mean())
        pop_peak = float(pop_arr[:, b].max())
        ratio_pop = pop_peak / max(ctrl_pop_mean, 1e-6)
        ratio_sub = sub_peak / max(ctrl_sub_mean, 1e-6)
        rel_drift_end = float(final_ws["rel_l2_drift"][b])
        diverged = bool(final_ws["diverged"][b])
        zeroed = float(final_ws["zeroed_frac"][b])

        epileptic = (ratio_pop >= 3.0) or (ratio_sub >= 3.0)
        collapsed = (b > 0) and (sub_end <= 0.1 * ctrl_sub_mean) and (rel_drift_end >= 0.5)
        weight_blowup = (rel_drift_end >= 5.0) or diverged
        destabilized = (b > 0) and (epileptic or collapsed or weight_blowup)
        if destabilized:
            any_destabilized = True

        status = "CONTROL" if b == 0 else ("DESTABILIZED" if destabilized else "STABLE")
        print(
            f"  Lane {b} [eta={eta:<8g}] {status:12s} | "
            f"sub_end={sub_end:5.2f} Hz (peak {sub_peak:5.2f}, {ratio_sub:4.1f}x) | "
            f"pop_peak={pop_peak:5.2f} Hz ({ratio_pop:4.1f}x) | "
            f"drift={rel_drift_end:8.3f} | max|w|={final_ws['max_abs_w'][b]:9.2f} | "
            f"zeroed={zeroed*100:4.1f}% | div={diverged} (t={final_ws['t_blowup_ms'][b]})"
        )
        lane_summaries.append({
            "lane": b,
            "eta": float(eta),
            "subcircuit_end_hz": sub_end,
            "subcircuit_peak_hz": sub_peak,
            "subcircuit_peak_vs_ctrl": ratio_sub,
            "whole_brain_end_hz": pop_end,
            "whole_brain_peak_hz": pop_peak,
            "whole_brain_peak_vs_ctrl": ratio_pop,
            "mean_abs_w_end": final_ws["mean_abs_w"][b],
            "max_abs_w_end": final_ws["max_abs_w"][b],
            "rel_l2_drift_end": rel_drift_end,
            "zeroed_frac_end": zeroed,
            "gt_10x_mean_init_frac_end": final_ws["gt_10x_mean_init_frac"][b],
            "diverged": diverged,
            "t_blowup_ms": final_ws["t_blowup_ms"][b],
            "epileptic_saturation": bool(epileptic),
            "network_collapse": bool(collapsed),
            "weight_blowup": bool(weight_blowup),
            "destabilized": bool(destabilized),
        })

    control_stable = bool(ctrl_drift_max == 0.0 and not final_ws["diverged"][0] and np.isfinite(ctrl_pop_mean))
    pass_gate = bool(control_stable and any_destabilized)
    print("\n--- Phase 1 Pass Gate (Controlled Failure) ---")
    print(f"  [1] Frozen control (eta=0.0) stable (drift={ctrl_drift_max:.1e}): {'PASS' if control_stable else 'FAIL'}")
    print(f"  [2] Ungated STDP destabilizes circuit (>=1 lane):              {'PASS' if any_destabilized else 'FAIL'}")
    print(f"  >>> OVERALL PHASE 1 VERDICT: {'PASS' if pass_gate else 'FAIL'}")

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    metrics_path = results_dir / f"exp01_metrics{suffix}.json"
    plot_path = results_dir / f"exp01_erosion{suffix}.png"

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
        "sim_ms": float(args.sim_ms),
        "window_ms": float(args.window_ms),
        "wall_sec": float(wall_sec),
        "throughput_sim_ms_per_sec": float(args.sim_ms / max(wall_sec, 1e-9)),
        "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
        "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        "params": {
            "w_syn_mV": args.w_syn,
            "t_delay_ms": args.t_delay,
            "sugar_hz": args.sugar_hz,
            "bitter_hz": args.bitter_hz,
            "mod_signal": args.mod_signal,
            "etas": args.etas,
            "tau_plus_ms": stdp_params.tau_plus,
            "tau_minus_ms": stdp_params.tau_minus,
            "tau_e_ms": stdp_params.tau_e,
            "a_plus": stdp_params.a_plus,
            "a_minus": stdp_params.a_minus,
            "enforce_dales_sign": stdp_params.enforce_dales_sign,
            "update_rule": "w += sign * (eta * M(t) * dt) * e_trace; Dale sign floor only; NO homeostasis; NO upper clip; NO PE gating",
        },
        "control_stable": control_stable,
        "any_destabilized": any_destabilized,
        "pass_gate": pass_gate,
        "lane_summaries": lane_summaries,
        "history": history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    final_w_np = plastic_edges.weights.detach().cpu().numpy()
    w_init_np = plastic_edges.w_init.detach().cpu().numpy()
    make_plot(history, args.etas, final_w_np, w_init_np, plot_path)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
