"""Volume 2 V2.0 (exp_v2_00): CUBA-exact Parity Check, COBA RTX Benchmark & Global g_unit Calibration.

Part 1: Exact numerical parity test of V2BiophysicalSimulator(mode='cuba_exact') vs frozen
        src/neurons.py::LIFSimulator.step() on identical seed & MaleCNS W_signed (gate: <1e-5 Hz).
Part 2: RTX 5070 Ti throughput (ms/step) & peak VRAM (MB) benchmark for COBA at B=16, 32, 64
        (gate: peak VRAM < 2500 MB at B=64).
Part 3: Core 4-circuit MaleCNS v1.0 min_w=1 NT_HYGIENE baseline sweep (B=64 packed:
        16 CX goal_0 h=90°, 16 LB3bc 150 Hz, 16 LPLC2+LC4 150 Hz, 16 P1_strict 100 Hz; 1.0 s)
        across CUBA-legacy, CUBA-exact, and COBA global g_unit_e in {0.0040, 0.0053, 0.0070, 0.0090}
        (inh_ratio=2.0). Picks ONE locked global (g_unit_e, g_unit_i) cleanly without per-edge edits.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, von_mises_rates
from src.neurons import LIFParams, LIFSimulator
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_00_parity_and_coba_bench.json"


@torch.no_grad()
def _run_parity(n: int, W_signed: torch.Tensor, poi_idx: np.ndarray, dev: torch.device) -> dict[str, Any]:
    B = 8
    steps = 1000  # 100 ms
    rates = torch.full((len(poi_idx), B), 150.0, dtype=torch.float32, device=dev)

    sim_ref = LIFSimulator(n, B, W_signed, params=LIFParams(), device=dev, seed=4242)
    pi_r, pp_r = sim_ref.configure_poisson_inputs(poi_idx, rates, zero_refractory_on_active=True)

    sim_v2 = V2BiophysicalSimulator(
        n, B, V2Params(mode="cuba_exact", delta_sfa_mv=0.0, zero_ref_on_poi=True),
        W_signed=W_signed, device=dev, seed=4242,
    )
    pi_2, pp_2 = sim_v2.configure_poisson_inputs(poi_idx, rates, zero_refractory_on_active=True)

    c_ref = torch.zeros(n, dtype=torch.float32, device=dev)
    c_v2 = torch.zeros(n, dtype=torch.float32, device=dev)
    exact_step_mismatches = 0
    for _ in range(steps):
        sr = sim_ref.step(pi_r, pp_r)
        s2 = sim_v2.step(pi_2, pp_2)
        if not torch.equal(sr, s2):
            exact_step_mismatches += 1
        c_ref.add_(sr.to(torch.float32).mean(1))
        c_v2.add_(s2.to(torch.float32).mean(1))

    dur_s = steps * 0.1 * 1e-3
    r_ref = c_ref / dur_s
    r_v2 = c_v2 / dur_s
    max_abs_diff = float((r_ref - r_v2).abs().max().item())
    mean_v2_hz = float(r_v2.mean().item())
    return {
        "steps": steps,
        "batch_size": B,
        "exact_step_mismatches": exact_step_mismatches,
        "max_abs_rate_diff_hz": max_abs_diff,
        "mean_pop_rate_hz": mean_v2_hz,
        "pass_lt_1e5": bool(max_abs_diff < 1e-5),
    }


@torch.no_grad()
def _bench_coba(n: int, W_exc: torch.Tensor, W_inh: torch.Tensor, poi_idx: np.ndarray, dev: torch.device) -> list[dict[str, Any]]:
    rows = []
    for B in (16, 32, 64):
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        sim = V2BiophysicalSimulator(n, B, V2Params(mode="coba"), W_exc=W_exc, W_inh=W_inh, device=dev, seed=101)
        rates = torch.full((len(poi_idx), B), 150.0, dtype=torch.float32, device=dev)
        pi, pp = sim.configure_poisson_inputs(poi_idx, rates)
        for _ in range(30):
            sim.step(pi, pp)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        n_st = 200
        for _ in range(n_st):
            sim.step(pi, pp)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ms_per_step = (time.perf_counter() - t_s) * 1000.0 / n_st
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
        rows.append({"B": B, "ms_per_step": ms_per_step, "peak_vram_mb": peak_mb})
        print(f"  [BENCH COBA] B={B:2d}: {ms_per_step:.3f} ms/step | peak VRAM = {peak_mb:.1f} MB", flush=True)
        del sim
    return rows


@torch.no_grad()
def _run_4probe_sweep(
    label: str,
    params: V2Params,
    n: int,
    csrs: dict[str, Any],
    ro: dict[str, torch.Tensor],
    poi_all: torch.Tensor,
    rates: torch.Tensor,
    n_arm: int,
    dev: torch.device,
) -> dict[str, Any]:
    B = 4 * n_arm
    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        device=dev, seed=2001,
    )
    pi, pp = sim.configure_poisson_inputs(poi_all, rates)
    n_steps = 10000  # 1.0 s
    s_start = 1500   # 0.15 s
    dur_s = (n_steps - s_start) * params.dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    tot_spks = torch.zeros(B, dtype=torch.float32, device=dev)
    for step in range(n_steps):
        spk = sim.step(pi, pp)
        if step >= s_start:
            sf = spk.to(torch.float32)
            tot_spks.add_(sf.mean(0))
            for k, t in ro.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}
    pop_hz = (tot_spks / dur_s).cpu().numpy()
    # Arm 0: CX goal_0 h=90 | Arm 1: LB3bc 150 | Arm 2: Loom 150 | Arm 3: P1 100
    a0, a1, a2, a3 = slice(0, n_arm), slice(n_arm, 2 * n_arm), slice(2 * n_arm, 3 * n_arm), slice(3 * n_arm, 4 * n_arm)
    res = {
        "label": label,
        "mode": params.mode,
        "g_unit_e": params.g_unit_e,
        "g_unit_i": params.g_unit_i,
        "pop_mean_hz": {
            "cx": float(pop_hz[a0].mean()),
            "sugar": float(pop_hz[a1].mean()),
            "loom": float(pop_hz[a2].mean()),
            "p1": float(pop_hz[a3].mean()),
        },
        "cx_pfl3_rl_hz": float((cpu["PFL3_R"][a0] - cpu["PFL3_L"][a0]).mean()),
        "cx_dna02_rl_hz": float((cpu["DNa02_R"][a0] - cpu["DNa02_L"][a0]).mean()),
        "sugar_mn9_hz": float(cpu["MN9"][a1].mean()),
        "sugar_fdg_hz": float(cpu["Fdg"][a1].mean()),
        "loom_gf_hz": float(cpu["GF"][a2].mean()),
        "loom_ttmn_hz": float(cpu["TTMn"][a2].mean()),
        "p1_pip10_hz": float(cpu["pIP10"][a3].mean()),
        "p1_dpr1_hz": float(cpu["dPR1"][a3].mean()),
        "p1_vms_hz": float(cpu["vMS"][a3].mean()),
        "p1_wsteer_hz": float(cpu["wSteer"][a3].mean()),
    }
    print(
        f"  {label:14s} | CX PFL3={res['cx_pfl3_rl_hz']:+6.2f} DNa02={res['cx_dna02_rl_hz']:+6.2f} "
        f"| Sug MN9={res['sugar_mn9_hz']:6.2f} Fdg={res['sugar_fdg_hz']:5.2f} "
        f"| Loom GF={res['loom_gf_hz']:6.1f} TTMn={res['loom_ttmn_hz']:5.1f} "
        f"| P1 pIP10={res['p1_pip10_hz']:5.1f} dPR1={res['p1_dpr1_hz']:5.1f} wSt={res['p1_wsteer_hz']:5.1f} "
        f"| pop={res['pop_mean_hz']['loom']:.2f} Hz",
        flush=True,
    )
    del sim
    return res


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-arm", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V2.0] Loading MaleCNS v1.0 min_w=1 (NT_HYGIENE)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s3 = bp["section_3_8b_brain_vnc_mn_and_minw_bottlenecks"]["rosters_8b"]
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)

    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    print(f"[V2.0] CSRs ready: exc={csrs['meta']['n_exc_main_edges']:,} inh={csrs['meta']['n_inh_edges']:,} cons_diff={csrs['meta']['exc_conservation_diff_syn']}", flush=True)

    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    loom = np.sort(np.concatenate([
        mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
        mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
    ]))
    p1_strict = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")
    fdg = mcl.extract_by_type_mask(raw, lambda a: a["flywireType"].fillna("").astype(str).isin(["CB0038"]) | a["type"].fillna("").astype(str).isin(["GNG588"]))

    ro = {
        "PFL3_L": torch.tensor(cx_ang["pfl3_L_idx"], dtype=torch.int64, device=dev),
        "PFL3_R": torch.tensor(cx_ang["pfl3_R_idx"], dtype=torch.int64, device=dev),
        "DNa02_L": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "MN9": torch.tensor(mn9, dtype=torch.int64, device=dev),
        "Fdg": torch.tensor(fdg, dtype=torch.int64, device=dev),
        "GF": torch.tensor(mcl.ids_from_records(s3["escape"]["DNp01_GF"], id_to_idx), dtype=torch.int64, device=dev),
        "TTMn": torch.tensor(mcl.ids_from_records(s3["escape"]["TTMn"], id_to_idx), dtype=torch.int64, device=dev),
        "pIP10": torch.tensor(mcl.ids_from_records(s4["pIP10"], id_to_idx), dtype=torch.int64, device=dev),
        "dPR1": torch.tensor(mcl.ids_from_records(s4["dPR1"], id_to_idx), dtype=torch.int64, device=dev),
        "vMS": torch.tensor(mcl.ids_from_records(s4["vMS11_16"], id_to_idx), dtype=torch.int64, device=dev),
        "wSteer": torch.tensor(mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx), dtype=torch.int64, device=dev),
    }

    print("[V2.0] Part 1: CUBA-exact parity check vs frozen LIFSimulator...", flush=True)
    parity = _run_parity(n, csrs["W_signed"], loom, dev)
    print(f"  PARITY: mismatches={parity['exact_step_mismatches']} | max_abs_diff={parity['max_abs_rate_diff_hz']:.6g} Hz | PASS={parity['pass_lt_1e5']}", flush=True)

    print("[V2.0] Part 2: COBA RTX throughput & VRAM benchmark...", flush=True)
    bench = _bench_coba(n, csrs["W_exc"], csrs["W_inh"], loom, dev)
    vram_b64_ok = bool(bench[-1]["peak_vram_mb"] < 2500.0)

    print("[V2.0] Part 3: Core 4-circuit sweep (CUBA-legacy vs CUBA-exact vs COBA global g_unit_e)...", flush=True)
    n_arm = int(args.n_per_arm)
    B = 4 * n_arm
    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    sug_t = torch.tensor(sugar, dtype=torch.int64, device=dev)
    loom_t = torch.tensor(loom, dtype=torch.int64, device=dev)
    p1_t = torch.tensor(p1_strict, dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t, sug_t, loom_t, p1_t], dim=0)
    o1 = len(epg_t)
    o2 = o1 + len(fc2_t)
    o3 = o2 + len(sug_t)
    o4 = o3 + len(loom_t)

    epg_r = von_mises_rates(np.deg2rad(cx_ang["epg_theta_deg"]), math.radians(90.0), 80.0, kappa=3.0).astype(np.float32)
    fc2_r = von_mises_rates(np.deg2rad(cx_ang["fc2_theta_deg"]), math.radians(0.0), 220.0, kappa=3.0).astype(np.float32)
    r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
    r_mat[:o1, 0:n_arm] = epg_r[:, None]
    r_mat[o1:o2, 0:n_arm] = fc2_r[:, None]
    r_mat[o2:o3, n_arm : 2 * n_arm] = 150.0
    r_mat[o3:o4, 2 * n_arm : 3 * n_arm] = 150.0
    r_mat[o4:, 3 * n_arm : 4 * n_arm] = 100.0
    rates = torch.from_numpy(r_mat).to(dev)

    sweeps = []
    sweeps.append(_run_4probe_sweep("cuba_legacy", V2Params(mode="cuba_legacy"), n, csrs, ro, poi_all, rates, n_arm, dev))
    sweeps.append(_run_4probe_sweep("cuba_exact", V2Params(mode="cuba_exact"), n, csrs, ro, poi_all, rates, n_arm, dev))
    coba_sweeps = []
    for ge in (0.0040, 0.0053, 0.0070, 0.0090):
        gi = ge * 2.0
        row = _run_4probe_sweep(f"coba_{ge:.4f}", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi), n, csrs, ro, poi_all, rates, n_arm, dev)
        sweeps.append(row)
        coba_sweeps.append(row)

    # Programmatically pick ONE global (g_unit_e, g_unit_i) preserving all 4 circuits without seizure (pop < 2.0 Hz)
    def _score(r: dict[str, Any]) -> tuple[int, float]:
        non_seiz = max(r["pop_mean_hz"].values()) < 2.0
        ok = (
            int(non_seiz)
            + int(r["loom_gf_hz"] > 100.0 and r["loom_ttmn_hz"] > 20.0)
            + int(r["p1_pip10_hz"] > 10.0 and r["p1_wsteer_hz"] > 5.0)
            + int(r["cx_dna02_rl_hz"] > 3.0)
            + int(r["sugar_fdg_hz"] > 1.0 or r["sugar_mn9_hz"] > 1.0)
        )
        # Tie-break by combined balanced activation without runaway pop rate
        bal = min(r["loom_ttmn_hz"] / 80.0, 1.5) + min(r["p1_wsteer_hz"] / 30.0, 1.5) + min(max(r["cx_dna02_rl_hz"], 0.0) / 10.0, 1.5)
        return (ok, bal)

    best_coba = max(coba_sweeps, key=_score)
    print(f"[V2.0] LOCKED global COBA: g_unit_e={best_coba['g_unit_e']:.4f}, g_unit_i={best_coba['g_unit_i']:.4f} (score={_score(best_coba)})", flush=True)

    out = {
        "schema_version": "exp_v2_00_v1",
        "dataset": "malecns_v1.0_traced_only",
        "csr_meta": csrs["meta"],
        "part1_parity": parity,
        "part2_benchmark_coba": bench,
        "vram_b64_under_2500mb": vram_b64_ok,
        "part3_sweeps": sweeps,
        "locked_coba_params": {
            "g_unit_e": best_coba["g_unit_e"],
            "g_unit_i": best_coba["g_unit_i"],
            "inh_ratio": 2.0,
            "E_e": 0.0,
            "E_i": -70.0,
            "v_rest": -52.0,
        },
        "gate_v2_0_pass": bool(parity["pass_lt_1e5"] and vram_b64_ok and csrs["meta"]["exc_conservation_diff_syn"] == 0.0),
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.0] GATE_PASS={out['gate_v2_0_pass']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
