"""Phase 0: The Dry Riverbed — Static FlyWire LIF Connectome Validation.

Runs batch_size=4 simultaneously on CUDA for 1000 ms (10,000 steps at dt=0.1 ms):
  - Batch 0: Spontaneous baseline (0 Hz input)
  - Batch 1: Sugar GRNs stimulated at 100 Hz
  - Batch 2: Bitter GRNs stimulated at 100 Hz
  - Batch 3: Sugar GRNs (100 Hz) + Bitter GRNs (100 Hz)

Also benchmarks batch scaling (B=1, 4, 8, 16) for 200 ms to record throughput
(sim_ms / wall_sec) and peak CUDA VRAM.

Pass Gate:
  1. MN9 fires strongly in Batch 1 (Sugar 100 Hz) and is sharply suppressed in
     Batch 3 (Sugar + Bitter 100 Hz).
  2. Peak VRAM stays well under 12 GB (target < 2.0 GB for B=16).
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

from src.connectome import build_synthetic_connectome, load_flywire_connectome
from src.neurons import LIFParams, LIFSimulator


CONDITION_NAMES = [
    "Baseline (0 Hz)",
    "Sugar (100 Hz)",
    "Bitter (100 Hz)",
    "Sugar + Bitter (100 Hz)",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 0: The Dry Riverbed (FlyWire LIF validation)")
    ap.add_argument("--w-syn", type=float, default=0.275, help="Unit synaptic weight in mV (Shiu et al.: 0.275)")
    ap.add_argument("--t-delay", type=float, default=1.8, help="Synaptic delay in ms (Shiu et al.: 1.8)")
    ap.add_argument("--sim-ms", type=float, default=1000.0, help="Main experiment duration in ms")
    ap.add_argument("--sugar-hz", type=float, default=100.0, help="Sugar GRN Poisson firing rate (Hz)")
    ap.add_argument("--bitter-hz", type=float, default=100.0, help="Bitter GRN Poisson firing rate (Hz)")
    ap.add_argument("--bench-ms", type=float, default=200.0, help="Duration for B=1,4,8,16 scaling benchmark (ms)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for Poisson inputs")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    ap.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Run tensor-shape smoke test on a SYNTHETIC graph (never logged as FlyWire).",
    )
    return ap.parse_args()


def _build_poisson_schedule(
    sugar_idx: list[int],
    bitter_idx: list[int],
    sugar_hz: float,
    bitter_hz: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_idx = sugar_idx + bitter_idx
    n_s = len(sugar_idx)
    n_b = len(bitter_idx)
    rates = torch.zeros((len(all_idx), 4), dtype=torch.float32, device=device)
    # Batch 0: Baseline (0 Hz)
    # Batch 1: Sugar
    rates[:n_s, 1] = sugar_hz
    # Batch 2: Bitter
    rates[n_s : n_s + n_b, 2] = bitter_hz
    # Batch 3: Sugar + Bitter
    rates[:n_s, 3] = sugar_hz
    rates[n_s : n_s + n_b, 3] = bitter_hz
    return torch.tensor(all_idx, dtype=torch.int64, device=device), rates


@torch.no_grad()
def run_main_experiment(
    W_csr: torch.Tensor,
    n_neurons: int,
    sugar_idx: list[int],
    bitter_idx: list[int],
    mn9_left_idx: list[int],
    mn9_right_idx: list[int],
    params: LIFParams,
    sim_ms: float,
    sugar_hz: float,
    bitter_hz: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    sim = LIFSimulator(n_neurons=n_neurons, batch_size=4, W_csr=W_csr, params=params, device=device, seed=seed)
    poi_idx, poi_rates = _build_poisson_schedule(sugar_idx, bitter_idx, sugar_hz, bitter_hz, device)
    poi_idx, poi_probs = sim.configure_poisson_inputs(poi_idx, poi_rates, zero_refractory_on_active=True)

    n_steps = int(round(sim_ms / params.dt))
    bin_ms = 10.0
    bin_steps = int(round(bin_ms / params.dt))
    n_bins = n_steps // bin_steps

    # Accumulators
    spike_counts = torch.zeros((n_neurons, 4), dtype=torch.int32, device=device)
    pop_binned = np.zeros((n_bins, 4), dtype=np.int64)
    mn9_l_t: list[list[float]] = [[] for _ in range(4)]
    mn9_r_t: list[list[float]] = [[] for _ in range(4)]

    # Track spike times for a small set of monitored neurons (MN9 + Sugar + Bitter)
    mn9_l_i = mn9_left_idx[0]
    mn9_r_i = mn9_right_idx[0] if mn9_right_idx else None
    mon_idx = list(dict.fromkeys(mn9_left_idx + mn9_right_idx + sugar_idx + bitter_idx))
    mon_idx_t = torch.tensor(mon_idx, dtype=torch.int64, device=device)
    mon_pos = {idx: pos for pos, idx in enumerate(mon_idx)}
    mon_events_t: list[list[float]] = [[] for _ in range(4)]
    mon_events_row: list[list[int]] = [[] for _ in range(4)]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for step in tqdm(range(n_steps), desc="Phase 0 (B=4)", unit="step", leave=False):
        spk = sim.step(poi_idx, poi_probs)
        spike_counts.add_(spk.to(torch.int32))
        b_idx = step // bin_steps
        if b_idx < n_bins:
            pop_binned[b_idx] += spk.sum(dim=0).cpu().numpy()

        # Sparse check on monitored neurons
        mon_spk = spk.index_select(0, mon_idx_t)
        if mon_spk.any():
            nz = torch.nonzero(mon_spk, as_tuple=False).cpu().numpy()
            t_ms = (step + 1) * params.dt
            for row, lane in nz:
                row_i, lane_i = int(row), int(lane)
                mon_events_t[lane_i].append(t_ms)
                mon_events_row[lane_i].append(row_i)
                orig_idx = mon_idx[row_i]
                if orig_idx == mn9_l_i:
                    mn9_l_t[lane_i].append(t_ms)
                elif mn9_r_i is not None and orig_idx == mn9_r_i:
                    mn9_r_t[lane_i].append(t_ms)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

    t_sec = sim_ms / 1000.0
    sc_cpu = spike_counts.cpu().numpy()
    mn9_l_hz = [float(len(mn9_l_t[b]) / t_sec) for b in range(4)]
    mn9_r_hz = [float(len(mn9_r_t[b]) / t_sec) for b in range(4)]
    sugar_mean_hz = [float(sc_cpu[sugar_idx, b].mean() / t_sec) for b in range(4)]
    bitter_mean_hz = [float(sc_cpu[bitter_idx, b].mean() / t_sec) for b in range(4)]
    pop_mean_hz = [float(sc_cpu[:, b].sum() / (n_neurons * t_sec)) for b in range(4)]
    active_neurons = [int((sc_cpu[:, b] > 0).sum()) for b in range(4)]
    total_spikes = [int(sc_cpu[:, b].sum()) for b in range(4)]

    # Identify top active non-sensory interneurons in Sugar condition (Batch 1)
    sensory_set = set(sugar_idx + bitter_idx)
    order_b1 = np.argsort(-sc_cpu[:, 1])
    top_b1 = []
    for idx in order_b1[:40]:
        if int(idx) in sensory_set:
            continue
        top_b1.append({"idx": int(idx), "sugar_hz": float(sc_cpu[idx, 1] / t_sec), "sugar_bitter_hz": float(sc_cpu[idx, 3] / t_sec)})
        if len(top_b1) >= 15:
            break

    suppression_pct = (
        float(100.0 * (mn9_l_hz[1] - mn9_l_hz[3]) / mn9_l_hz[1]) if mn9_l_hz[1] > 0 else 0.0
    )
    suppression_right_pct = (
        float(100.0 * (mn9_r_hz[1] - mn9_r_hz[3]) / mn9_r_hz[1]) if mn9_r_hz[1] > 0 else 0.0
    )

    return {
        "sim_ms": float(sim_ms),
        "n_steps": n_steps,
        "wall_sec": float(wall_sec),
        "throughput_sim_ms_per_sec": float(sim_ms / max(wall_sec, 1e-9)),
        "realtime_factor": float((sim_ms / 1000.0) / max(wall_sec, 1e-9)),
        "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
        "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        "conditions": CONDITION_NAMES,
        "mn9_left_hz": mn9_l_hz,
        "mn9_right_hz": mn9_r_hz,
        "sugar_suppression_pct_left": suppression_pct,
        "sugar_suppression_pct_right": suppression_right_pct,
        "sugar_grn_mean_hz": sugar_mean_hz,
        "bitter_grn_mean_hz": bitter_mean_hz,
        "population_mean_hz": pop_mean_hz,
        "active_neuron_count": active_neurons,
        "total_spikes": total_spikes,
        "top_sugar_interneurons": top_b1,
        "bin_ms": bin_ms,
        "pop_binned": pop_binned,
        "mn9_left_spike_times": mn9_l_t,
        "mn9_right_spike_times": mn9_r_t,
        "mon_events_t": mon_events_t,
        "mon_events_row": mon_events_row,
        "mon_n_mn9": len(mn9_left_idx) + len(mn9_right_idx),
        "mon_n_sugar": len(sugar_idx),
        "mon_n_bitter": len(bitter_idx),
        "mon_pos_mn9_l": mon_pos[mn9_l_i],
    }


def make_plot(res: dict[str, Any], bench: list[dict[str, Any]], out_path: Path, synthetic: bool) -> None:
    fig = plt.figure(figsize=(14, 9), dpi=140)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.25)

    title_prefix = "[SYNTHETIC SMOKE TEST] " if synthetic else ""
    fig.suptitle(
        f"{title_prefix}Phase 0: The Dry Riverbed — Static FlyWire LIF (B=4, {res['sim_ms']:.0f} ms)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: MN9 Firing Rates
    ax_bar = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    w = 0.36
    ax_bar.bar(x - w / 2, res["mn9_left_hz"], width=w, color="#2563eb", label="MN9 Left (720575940660219265)")
    ax_bar.bar(x + w / 2, res["mn9_right_hz"], width=w, color="#60a5fa", label="MN9 Right (720575940645521262)")
    for i, val in enumerate(res["mn9_left_hz"]):
        ax_bar.text(i - w / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for i, val in enumerate(res["mn9_right_hz"]):
        ax_bar.text(i + w / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["Baseline\n(0 Hz)", "Sugar\n(100 Hz)", "Bitter\n(100 Hz)", "Sugar+Bitter\n(100 Hz)"], fontsize=9)
    ax_bar.set_ylabel("Firing Rate (Hz)")
    ax_bar.set_title(f"MN9 Proboscis Motor Neuron (Suppression: {res['sugar_suppression_pct_left']:.1f}%)")
    ax_bar.legend(fontsize=8, loc="upper right")
    ax_bar.grid(axis="y", alpha=0.3)

    # Panel B: Batch Scaling (Throughput & Peak VRAM)
    ax_scale = fig.add_subplot(gs[0, 1])
    bs = [b["batch_size"] for b in bench]
    tputs = [b["throughput_sim_ms_per_sec"] for b in bench]
    vrams = [b["peak_vram_gb"] for b in bench]
    l1 = ax_scale.plot(bs, tputs, "o-", color="#059669", lw=2, label="Throughput (sim ms / s)")
    ax_scale.set_xlabel("Batch Size (B)")
    ax_scale.set_ylabel("Throughput (sim ms / wall s)", color="#059669")
    ax_scale.tick_params(axis="y", labelcolor="#059669")
    ax_scale.set_xticks(bs)
    ax_scale.grid(alpha=0.3)
    ax_scale2 = ax_scale.twinx()
    l2 = ax_scale2.plot(bs, vrams, "s--", color="#dc2626", lw=2, label="Peak VRAM (GB)")
    ax_scale2.axhline(2.0, color="#dc2626", linestyle=":", alpha=0.5, label="2.0 GB Target")
    ax_scale2.set_ylabel("Peak CUDA VRAM (GB)", color="#dc2626")
    ax_scale2.tick_params(axis="y", labelcolor="#dc2626")
    ax_scale2.set_ylim(0, max(2.4, max(vrams) * 1.25))
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_scale.legend(lines, labels, fontsize=8, loc="center right")
    ax_scale.set_title("CUDA SpMM Batch Scaling (200 ms benchmark)")

    # Panel C: Monitored Neuron Spike Raster across all 4 conditions
    ax_ras = fig.add_subplot(gs[1, :])
    n_mon = res["mon_n_mn9"] + res["mon_n_sugar"] + res["mon_n_bitter"]
    colors = ["#111827", "#2563eb", "#dc2626", "#7c3aed"]
    stride = n_mon + 6
    yticks, ylabels = [], []
    for b in range(4):
        offset = (3 - b) * stride
        ts = res["mon_events_t"][b]
        rs = res["mon_events_row"][b]
        if ts:
            ax_ras.scatter(ts, [offset + r for r in rs], s=1.8, color=colors[b], alpha=0.75, linewidths=0)
        # Highlight MN9 Left ticks boldly
        mn9_ts = res["mn9_left_spike_times"][b]
        if mn9_ts:
            ax_ras.scatter(
                mn9_ts,
                [offset + res["mon_pos_mn9_l"]] * len(mn9_ts),
                s=14,
                marker="|",
                color="#f59e0b",
                linewidths=1.4,
            )
        yticks.append(offset + n_mon / 2)
        ylabels.append(f"{CONDITION_NAMES[b]}\nMN9_L={res['mn9_left_hz'][b]:.1f} Hz | Active={res['active_neuron_count'][b]}")
        if b > 0:
            ax_ras.axhline(offset - 3, color="#9ca3af", lw=0.8, ls="--")
    ax_ras.set_yticks(yticks)
    ax_ras.set_yticklabels(ylabels, fontsize=8.5)
    ax_ras.set_xlabel("Time (ms)")
    ax_ras.set_xlim(0, res["sim_ms"])
    ax_ras.set_title("Spike Raster: MN9 (amber ticks), Sugar GRNs, and Bitter GRNs across 4 Parallel Batch Lanes")
    ax_ras.grid(axis="x", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    print("=" * 72)
    print(f"PHASE 0: THE DRY RIVERBED {'[SYNTHETIC SMOKE TEST]' if args.synthetic_smoke_test else '[REAL FLYWIRE]'}")
    print("=" * 72)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name}) | torch: {torch.__version__}")

    if args.synthetic_smoke_test:
        conn, groups = build_synthetic_connectome(w_syn=args.w_syn, device=device, seed=args.seed)
        sugar_idx = groups["sugar_grn_right"]
        bitter_idx = groups["bitter_grn"]
        mn9_left_idx = groups["mn9_left"]
        mn9_right_idx = groups["mn9_right"]
    else:
        verified_path = REPO_ROOT / "data" / "flywire" / "verified_ids.json"
        conn = load_flywire_connectome(verified_path, w_syn=args.w_syn, device=device)
        g = conn.metadata["groups"]
        sugar_idx = g["sugar_grn_right"]["indices"]
        bitter_idx = g["bitter_grn"]["indices"]
        mn9_left_idx = g["mn9_left"]["indices"]
        mn9_right_idx = g["mn9_right"]["indices"]

    print(
        f"Connectome: {conn.version} (synthetic={conn.synthetic}) | "
        f"N={conn.n_neurons:,} | CSR edges={conn.n_edges_csr:,} | w_syn={conn.w_syn} mV"
    )
    print(
        f"Groups: Sugar={len(sugar_idx)}, Bitter={len(bitter_idx)}, "
        f"MN9_L={mn9_left_idx}, MN9_R={mn9_right_idx}"
    )

    params = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    res = run_main_experiment(
        W_csr=conn.W_csr,
        n_neurons=conn.n_neurons,
        sugar_idx=sugar_idx,
        bitter_idx=bitter_idx,
        mn9_left_idx=mn9_left_idx,
        mn9_right_idx=mn9_right_idx,
        params=params,
        sim_ms=args.sim_ms,
        sugar_hz=args.sugar_hz,
        bitter_hz=args.bitter_hz,
        seed=args.seed,
        device=device,
    )

    print("\n--- Main Run (B=4, {:.0f} ms) ---".format(args.sim_ms))
    for b in range(4):
        print(
            f"  Batch {b} [{CONDITION_NAMES[b]:24s}]: "
            f"MN9_L={res['mn9_left_hz'][b]:6.1f} Hz | MN9_R={res['mn9_right_hz'][b]:6.1f} Hz | "
            f"Sugar={res['sugar_grn_mean_hz'][b]:5.1f} Hz | Bitter={res['bitter_grn_mean_hz'][b]:5.1f} Hz | "
            f"Active={res['active_neuron_count'][b]:5d} | Spikes={res['total_spikes'][b]:7d}"
        )
    print(f"  Throughput: {res['throughput_sim_ms_per_sec']:.1f} sim_ms/s | Wall: {res['wall_sec']:.2f} s | Peak VRAM: {res['peak_vram_mb']:.1f} MB ({res['peak_vram_gb']:.3f} GB)")

    # Batch-scaling benchmark: B=1, 4, 8, 16
    bench_results: list[dict[str, Any]] = []
    print(f"\n--- Batch Scaling Benchmark ({args.bench_ms:.0f} ms, Sugar={args.sugar_hz:.0f} Hz) ---")
    for B in [1, 4, 8, 16]:
        sim_b = LIFSimulator(n_neurons=conn.n_neurons, batch_size=B, W_csr=conn.W_csr, params=params, device=device, seed=args.seed)
        rates_b = torch.full((len(sugar_idx), B), args.sugar_hz, dtype=torch.float32, device=device)
        p_idx, p_probs = sim_b.configure_poisson_inputs(sugar_idx, rates_b, zero_refractory_on_active=True)
        bstat = sim_b.benchmark(sim_ms=args.bench_ms, poi_idx=p_idx, poi_probs=p_probs)
        bench_results.append(bstat)
        print(
            f"  B={B:2d}: {bstat['throughput_sim_ms_per_sec']:6.1f} sim_ms/s | "
            f"wall={bstat['wall_sec']:.2f} s | peak_VRAM={bstat['peak_vram_mb']:.1f} MB ({bstat['peak_vram_gb']:.3f} GB)"
        )
        del sim_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Pass Gate evaluation
    mn9_sugar = res["mn9_left_hz"][1]
    mn9_both = res["mn9_left_hz"][3]
    supp_pct = res["sugar_suppression_pct_left"]
    b16_vram_gb = next(b["peak_vram_gb"] for b in bench_results if b["batch_size"] == 16)

    gate_mn9_fires = mn9_sugar >= 10.0
    gate_bitter_suppresses = supp_pct >= 50.0 and mn9_both < mn9_sugar
    gate_vram = b16_vram_gb < 2.0
    pass_gate = bool(gate_mn9_fires and gate_bitter_suppresses and gate_vram)

    print("\n--- Phase 0 Pass Gate ---")
    print(f"  [1a] MN9_L fires on Sugar 100 Hz (>=10 Hz): {mn9_sugar:.1f} Hz -> {'PASS' if gate_mn9_fires else 'FAIL'}")
    print(f"  [1b] Bitter suppresses MN9_L (>=50%):       {supp_pct:.1f}% ({mn9_sugar:.1f} -> {mn9_both:.1f} Hz) -> {'PASS' if gate_bitter_suppresses else 'FAIL'}")
    print(f"  [2]  Peak VRAM at B=16 (<2.0 GB target):    {b16_vram_gb:.3f} GB -> {'PASS' if gate_vram else 'FAIL'}")
    print(f"  >>> OVERALL PHASE 0 VERDICT: {'PASS' if pass_gate else 'FAIL'}")

    # Save metrics & plot
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_synthetic_smoke" if args.synthetic_smoke_test else ""
    metrics_path = results_dir / f"exp00_metrics{suffix}.json"
    plot_path = results_dir / f"exp00_dry_riverbed{suffix}.png"

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": bool(conn.synthetic),
        "connectome_version": conn.version,
        "n_neurons": conn.n_neurons,
        "n_edges_raw": conn.n_edges_raw,
        "n_edges_csr": conn.n_edges_csr,
        "device": gpu_name,
        "torch_version": torch.__version__,
        "seed": args.seed,
        "params": {
            "dt_ms": params.dt,
            "v_rest_mV": params.v_rest,
            "v_reset_mV": params.v_reset,
            "v_thresh_mV": params.v_thresh,
            "tau_m_ms": params.tau_m,
            "tau_syn_ms": params.tau_syn,
            "t_ref_ms": params.t_ref,
            "t_delay_ms": params.t_delay,
            "w_syn_mV": params.w_syn,
            "f_poi": params.f_poi,
            "sugar_hz": args.sugar_hz,
            "bitter_hz": args.bitter_hz,
            "sim_ms": args.sim_ms,
        },
        "main_run": {
            k: v for k, v in res.items()
            if k not in {"pop_binned", "mn9_left_spike_times", "mn9_right_spike_times", "mon_events_t", "mon_events_row"}
        },
        "batch_scaling_benchmark": bench_results,
        "gates": {
            "mn9_fires_sugar": gate_mn9_fires,
            "bitter_suppresses_mn9": gate_bitter_suppresses,
            "vram_b16_under_2gb": gate_vram,
        },
        "pass_gate": pass_gate,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(res, bench_results, plot_path, synthetic=conn.synthetic)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
