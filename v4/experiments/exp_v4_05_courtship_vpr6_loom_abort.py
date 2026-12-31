"""Volume 4 Track 3 (V4.1c): Courtship Pulse Song (vPR6) + Dynamic Predator Loom Abort.

Confirmed n_reps=16 whole-CNS `MaleCNS v1.0` (strict `NT_HYGIENE min_w=1`, zero weight/sign edits).

Part A — Static Super-Linearity & Loom Abort (8 arms × 16 = 128 brains, 1 batch, 800 ms):
  1. baseline
  2. DNge035_solo                      (250 Hz)
  3. DNpe050_solo                      (250 Hz)
  4. DNge035_plus_DNpe050              (250 Hz each)
  5. DNge035_DNpe050_plus_LPLC2_loom   (250 Hz each)
  6. DNge035_DNpe050_plus_LC4_loom     (250 Hz each)
  7. P1_strict_250_plus_DNpe050        (250 Hz each — confirms high-rate P1 shunt!)
  8. DNge035_DNpe050_plus_P1_50Hz      (250/250/50 Hz — tests gentle physiological P1 gating!)

Part B — Dynamic Mid-Song Loom Abort Time-Course (4 arms × 16 = 64 brains, 1 batch, 1,600 ms):
  0..800 ms: DNge035 + DNpe050 (250 Hz each) on ALL 4 arms.
  800..1600 ms:
    1. song_sustained_ctrl   (DNge035+DNpe050 stay ON)
    2. song_then_LPLC2_loom  (DNge035+DNpe050 stay ON + LPLC2=250 Hz ON)
    3. song_then_LC4_loom    (DNge035+DNpe050 stay ON + LC4=250 Hz ON)
    4. song_off_decay_ctrl   (DNge035+DNpe050 turn OFF)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v4_00_471dn_nonlinear_atlas import (
    ALPHA_RIN,
    DELTA_G_SFA,
    GE,
    GI,
    _build_rosters,
    _scale_csr_rows_by_motor_rin,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_05_courtship_vpr6_loom_abort.json"
N_REPS = 16
READOUTS = ("vPR6", "dPR1", "vMS11", "pIP10", "wing_steering_MNs", "wing_power_MNs", "GF", "TTMn", "MN9")


def _pack_multi_poi(arm_specs: list[dict[str, float]], roster: dict[str, np.ndarray], n_reps: int):
    keys = sorted({k for sp in arm_specs for k in sp})
    idx_map: dict[int, int] = {}
    idx_list: list[int] = []
    for k in keys:
        for ix in roster[k]:
            ii = int(ix)
            if ii not in idx_map:
                idx_map[ii] = len(idx_list)
                idx_list.append(ii)
    B = len(arm_specs) * n_reps
    rates = np.zeros((len(idx_list), B), dtype=np.float32)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * n_reps, (ai + 1) * n_reps
        for k, hz in sp.items():
            for ix in roster[k]:
                rates[idx_map[int(ix)], b0:b1] = np.maximum(rates[idx_map[int(ix)], b0:b1], float(hz))
    return np.asarray(idx_list, dtype=np.int64), rates


def _compute_abort_latency_ms(vpr6_trace: np.ndarray, pre_mean: float, switch_bin: int = 80, bin_ms: float = 10.0) -> float | None:
    if pre_mean <= 0.1:
        return None
    thresh = 0.10 * pre_mean
    for bi in range(switch_bin, len(vpr6_trace)):
        # Below 10% and stays low for remaining window (or at least 3 consecutive bins)
        tail = vpr6_trace[bi:min(bi + 5, len(vpr6_trace))]
        if np.all(tail <= thresh):
            return float((bi - switch_bin) * bin_ms)
    return None


@torch.no_grad()
def _run_part_a(
    n: int,
    csrs: dict[str, torch.Tensor],
    sfa_idx: np.ndarray,
    roster: dict[str, np.ndarray],
    ro_t: dict[str, torch.Tensor],
    vpr6_t: torch.Tensor,
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    arm_defs = [
        ("baseline", {}),
        ("DNge035_solo", {"DNge035": 250.0}),
        ("DNpe050_solo", {"DNpe050": 250.0}),
        ("DNge035_plus_DNpe050", {"DNge035": 250.0, "DNpe050": 250.0}),
        ("DNge035_DNpe050_plus_LPLC2_loom", {"DNge035": 250.0, "DNpe050": 250.0, "LPLC2": 250.0}),
        ("DNge035_DNpe050_plus_LC4_loom", {"DNge035": 250.0, "DNpe050": 250.0, "LC4": 250.0}),
        ("P1_strict_250_plus_DNpe050", {"P1_strict": 250.0, "DNpe050": 250.0}),
        ("DNge035_DNpe050_plus_P1_50Hz", {"DNge035": 250.0, "DNpe050": 250.0, "P1_strict": 50.0}),
    ]
    B = len(arm_defs) * N_REPS  # 128
    poi_np, rates_np = _pack_multi_poi([d for _, d in arm_defs], roster, N_REPS)
    poi_t = torch.from_numpy(poi_np).to(dev)
    rates_t = torch.from_numpy(rates_np).to(dev)

    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], sfa_idx=sfa_idx, device=dev, seed=14501)
    pi, pp = sim.configure_poisson_inputs(poi_t, rates_t, zero_refractory_on_active=True)

    ns = int(round(800.0 / params.dt))
    st0 = int(round(200.0 / params.dt))
    n_win = ns - st0
    dur_s = n_win * params.dt * 1e-3

    acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in READOUTS}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    vm_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(ns):
        spk = sim.step(pi, pp)
        if st >= st0:
            sf = spk.to(torch.float32)
            pop_acc.add_(sf.mean(0))
            vm_acc.add_(sim.v.index_select(0, vpr6_t).mean(0))
            for k, t in ro_t.items():
                acc[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in acc.items()}
    cpu["pop_hz"] = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    cpu["vPR6_vm_mv"] = (vm_acc / n_win).cpu().numpy().astype(np.float64)

    arms_out: dict[str, Any] = {}
    print("\n[V4.05 Part A] Static Super-Linearity & Loom Abort (B=128, n_reps=16, 800 ms, win=200..800 ms)", flush=True)
    for ai, (name, drv) in enumerate(arm_defs):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        rec: dict[str, Any] = {"arm": name, "drives": drv, "n_reps": N_REPS}
        for mk, arr in cpu.items():
            sub = arr[b0:b1]
            rec[f"{mk}_mean"] = float(sub.mean())
            rec[f"{mk}_sd"] = float(sub.std(ddof=1))
            rec[f"{mk}_trials"] = [float(x) for x in sub]
        arms_out[name] = rec
        print(
            f"  [A {name:32s}] vPR6={rec['vPR6_mean']:5.2f}±{rec['vPR6_sd']:4.2f}Hz (vm={rec['vPR6_vm_mv_mean']:6.2f}mV) "
            f"dPR1={rec['dPR1_mean']:5.1f} vMS11={rec['vMS11_mean']:5.1f} wSt={rec['wing_steering_MNs_mean']:4.1f} "
            f"GF={rec['GF_mean']:5.1f} TTMn={rec['TTMn_mean']:4.1f} pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )

    pr = arms_out["DNge035_plus_DNpe050"]
    sa = arms_out["DNge035_solo"]
    sb = arms_out["DNpe050_solo"]
    bs = arms_out["baseline"]
    lp = arms_out["DNge035_DNpe050_plus_LPLC2_loom"]
    lc = arms_out["DNge035_DNpe050_plus_LC4_loom"]
    p1h = arms_out["P1_strict_250_plus_DNpe050"]
    p1l = arms_out["DNge035_DNpe050_plus_P1_50Hz"]

    lin_sum_vpr6 = [a + b - c for a, b, c in zip(sa["vPR6_trials"], sb["vPR6_trials"], bs["vPR6_trials"])]
    lin_sum_dpr1 = [a + b - c for a, b, c in zip(sa["dPR1_trials"], sb["dPR1_trials"], bs["dPR1_trials"])]

    stats_a = {
        "pair_vs_baseline_vPR6": welch_or_exact(pr["vPR6_trials"], bs["vPR6_trials"]),
        "pair_vs_DNge035_vPR6": welch_or_exact(pr["vPR6_trials"], sa["vPR6_trials"]),
        "pair_vs_DNpe050_vPR6": welch_or_exact(pr["vPR6_trials"], sb["vPR6_trials"]),
        "pair_superlinear_vPR6_vs_sum": welch_or_exact(pr["vPR6_trials"], lin_sum_vpr6),
        "pair_superlinear_dPR1_vs_sum": welch_or_exact(pr["dPR1_trials"], lin_sum_dpr1),
        "LPLC2_abort_vs_pair_vPR6": welch_or_exact(lp["vPR6_trials"], pr["vPR6_trials"]),
        "LC4_abort_vs_pair_vPR6": welch_or_exact(lc["vPR6_trials"], pr["vPR6_trials"]),
        "P1_250_shunt_vs_DNpe050_vPR6": welch_or_exact(p1h["vPR6_trials"], sb["vPR6_trials"]),
        "P1_50_gate_vs_pair_vPR6": welch_or_exact(p1l["vPR6_trials"], pr["vPR6_trials"]),
    }
    print(
        f"  -> Part A done in {time.perf_counter()-t0:.1f}s | peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB | "
        f"superlinear vPR6 diff={stats_a['pair_superlinear_vPR6_vs_sum']['diff']:+.2f} Hz (p={stats_a['pair_superlinear_vPR6_vs_sum']['p']:.2e})",
        flush=True,
    )
    del sim
    return {"elapsed_sec": round(time.perf_counter() - t0, 2), "arms": arms_out, "stats": stats_a}


@torch.no_grad()
def _run_part_b(
    n: int,
    csrs: dict[str, torch.Tensor],
    sfa_idx: np.ndarray,
    roster: dict[str, np.ndarray],
    ro_t: dict[str, torch.Tensor],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # 0..800 ms: all 4 arms get DNge035+DNpe050 250 Hz
    # 800..1600 ms: sustained / +LPLC2 / +LC4 / off decay
    arm_defs = [
        ("song_sustained_ctrl", {"DNge035": 250.0, "DNpe050": 250.0}),
        ("song_then_LPLC2_loom", {"DNge035": 250.0, "DNpe050": 250.0, "LPLC2": 250.0}),
        ("song_then_LC4_loom", {"DNge035": 250.0, "DNpe050": 250.0, "LC4": 250.0}),
        ("song_off_decay_ctrl", {}),
    ]
    B = len(arm_defs) * N_REPS  # 64
    p1_specs = [{"DNge035": 250.0, "DNpe050": 250.0} for _ in arm_defs]
    p2_specs = [d for _, d in arm_defs]
    all_keys = sorted({k for sp in (p1_specs + p2_specs) for k in sp})
    idx_map: dict[int, int] = {}
    idx_list: list[int] = []
    for k in all_keys:
        for ix in roster[k]:
            ii = int(ix)
            if ii not in idx_map:
                idx_map[ii] = len(idx_list)
                idx_list.append(ii)
    poi_t = torch.tensor(idx_list, dtype=torch.int64, device=dev)

    def _fill(specs: list[dict[str, float]]) -> torch.Tensor:
        r = np.zeros((len(idx_list), B), dtype=np.float32)
        for ai, sp in enumerate(specs):
            b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
            for k, hz in sp.items():
                for ix in roster[k]:
                    r[idx_map[int(ix)], b0:b1] = np.maximum(r[idx_map[int(ix)], b0:b1], float(hz))
        return torch.from_numpy(r).to(dev)

    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], sfa_idx=sfa_idx, device=dev, seed=14502)
    pi1, pp1 = sim.configure_poisson_inputs(poi_t, _fill(p1_specs), zero_refractory_on_active=True)
    pi2, pp2 = sim.configure_poisson_inputs(poi_t, _fill(p2_specs), zero_refractory_on_active=True)

    trace_keys = ("vPR6", "dPR1", "vMS11", "wing_steering_MNs", "GF", "TTMn")
    bin_steps = int(round(10.0 / params.dt))  # 100 steps = 10 ms
    n_bins = 160
    sw_step = int(round(800.0 / params.dt))
    bin_s = 0.010

    traces = {k: np.zeros((n_bins, B), dtype=np.float32) for k in trace_keys + ("pop_hz",)}
    b_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in trace_keys + ("pop_hz",)}

    for bi in range(n_bins):
        for k in b_acc:
            b_acc[k].zero_()
        for sub in range(bin_steps):
            st = bi * bin_steps + sub
            spk = sim.step(pi1, pp1) if st < sw_step else sim.step(pi2, pp2)
            sf = spk.to(torch.float32)
            b_acc["pop_hz"].add_(sf.mean(0))
            for k in trace_keys:
                b_acc[k].add_(sf.index_select(0, ro_t[k]).mean(0))
        for k in b_acc:
            traces[k][bi] = (b_acc[k] / bin_s).cpu().numpy()

    arms_out: dict[str, Any] = {}
    print("\n[V4.05 Part B] Dynamic Mid-Song Loom Abort (B=64, n_reps=16, 1,600 ms, loom @ 800 ms)", flush=True)
    for ai, (name, drv2) in enumerate(arm_defs):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        pre_trials = traces["vPR6"][30:80, b0:b1].mean(axis=0)
        post_trials = traces["vPR6"][85:155, b0:b1].mean(axis=0)
        mean_vpr6_trace = traces["vPR6"][:, b0:b1].mean(axis=1)
        lat_ms = _compute_abort_latency_ms(mean_vpr6_trace, float(pre_trials.mean()), switch_bin=80, bin_ms=10.0)
        post_gf = float(traces["GF"][85:155, b0:b1].mean())
        post_dpr1 = float(traces["dPR1"][85:155, b0:b1].mean())
        rec = {
            "arm": name,
            "phase2_drives": drv2,
            "n_reps": N_REPS,
            "vPR6_pre_300_800_mean": float(pre_trials.mean()),
            "vPR6_post_850_1550_mean": float(post_trials.mean()),
            "vPR6_post_850_1550_sd": float(post_trials.std(ddof=1)),
            "vPR6_post_trials": [float(x) for x in post_trials],
            "vPR6_drop_pct": float(100.0 * (1.0 - post_trials.mean() / max(1e-6, pre_trials.mean()))),
            "abort_latency_ms": lat_ms,
            "dPR1_post_mean": post_dpr1,
            "GF_post_mean": post_gf,
            "traces_10ms_mean": {k: np.round(traces[k][:, b0:b1].mean(axis=1), 3).tolist() for k in trace_keys + ("pop_hz",)},
        }
        arms_out[name] = rec
        print(
            f"  [B {name:24s}] vPR6 pre={rec['vPR6_pre_300_800_mean']:5.2f} -> post={rec['vPR6_post_850_1550_mean']:5.2f}Hz "
            f"(drop={rec['vPR6_drop_pct']:5.1f}%, lat={lat_ms}ms) | dPR1_post={post_dpr1:5.1f} GF_post={post_gf:5.1f}",
            flush=True,
        )

    sust = arms_out["song_sustained_ctrl"]
    stats_b = {
        "LPLC2_post_vs_sustained_vPR6": welch_or_exact(arms_out["song_then_LPLC2_loom"]["vPR6_post_trials"], sust["vPR6_post_trials"]),
        "LC4_post_vs_sustained_vPR6": welch_or_exact(arms_out["song_then_LC4_loom"]["vPR6_post_trials"], sust["vPR6_post_trials"]),
        "off_decay_post_vs_sustained_vPR6": welch_or_exact(arms_out["song_off_decay_ctrl"]["vPR6_post_trials"], sust["vPR6_post_trials"]),
    }
    print(f"  -> Part B done in {time.perf_counter()-t0:.1f}s", flush=True)
    del sim
    return {"elapsed_sec": round(time.perf_counter() - t0, 2), "arms": arms_out, "stats": stats_b}


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.05 Track 3] Loading MaleCNS v1.0 min_w=1 + courtship/loom rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, rate_pools, vm_pools = _build_rosters(raw, ro_v3)
    roster = {
        "DNge035": bilat_dn["DNge035"],
        "DNpe050": bilat_dn["DNpe050"],
        "LPLC2": core_mods["LPLC2"],
        "LC4": core_mods["LC4"],
        "P1_strict": core_mods["P1_strict"],
    }
    ro_t = {k: torch.tensor(rate_pools[k], dtype=torch.int64, device=dev) for k in READOUTS}
    vpr6_t = torch.tensor(vm_pools["vPR6_vm_mv"], dtype=torch.int64, device=dev)
    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    n = int(raw["n_neurons"])
    sfa_idx = ro_v3["vnc_sfa_idx"]

    part_a = _run_part_a(n, csrs, sfa_idx, roster, ro_t, vpr6_t, dev)
    part_b = _run_part_b(n, csrs, sfa_idx, roster, ro_t, dev)

    sa_stat = part_a["stats"]["pair_superlinear_vPR6_vs_sum"]
    lp_stat = part_b["stats"]["LPLC2_post_vs_sustained_vPR6"]
    lc_stat = part_b["stats"]["LC4_post_vs_sustained_vPR6"]
    verdict = {
        "PAIR_WAKES_VPR6_P001": bool(part_a["stats"]["pair_vs_baseline_vPR6"]["diff"] > 5.0 and part_a["stats"]["pair_vs_baseline_vPR6"]["p"] < 0.001),
        "SUPERLINEAR_VPR6_P05": bool(sa_stat["diff"] > 0.0 and sa_stat["p"] < 0.05),
        "LPLC2_DYNAMIC_ABORT_P001": bool(lp_stat["diff"] < 0.0 and lp_stat["p"] < 0.001),
        "LC4_DYNAMIC_ABORT_P001": bool(lc_stat["diff"] < 0.0 and lc_stat["p"] < 0.001),
    }

    out = {
        "schema_version": "exp_v4_05_courtship_vpr6_loom_abort_v1",
        "dataset": "malecns_v1.0_traced_only",
        "params": {"ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "n_reps": N_REPS, "rin_meta": rin_meta},
        "roster_counts": {k: int(len(v)) for k, v in roster.items()},
        "part_a_static": part_a,
        "part_b_dynamic_abort": part_b,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.05] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
