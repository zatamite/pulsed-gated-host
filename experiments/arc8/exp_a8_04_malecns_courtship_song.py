"""Arc 8D (G_8D): MaleCNS v1.0 Sex-Specific Male Courtship / Wing-Song Circuit (Batch-Packed).

Packs intact conditions into ONE SpMM pass per min_w arm (~5x faster!).
Zero weight edits, zero manual CPGs, @torch.no_grad().
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from src.neurons import LIFSimulator

OUT_JSON = mcl.RESULTS_ARC8 / "exp_a8_04_malecns_courtship_song.json"


@torch.no_grad()
def _run_packed(
    sim: LIFSimulator,
    conds: list[tuple[str, list[tuple[np.ndarray, float]]]],
    n_reps: int,
    readouts: dict[str, torch.Tensor],
    seed: int,
    silence_idx: np.ndarray | None = None,
    dur_ms: float = 1000.0,
    readout_start_ms: float = 150.0,
) -> dict[str, dict[str, np.ndarray]]:
    B = len(conds) * n_reps
    assert B == sim.batch_size
    dt = sim.params.dt
    ns = int(round(dur_ms / dt))
    start_st = int(round(readout_start_ms / dt))

    all_idx = sorted(set(int(i) for _, sl in conds for arr, hz in sl if hz > 0.0 for i in arr))
    if all_idx:
        idx_pos = {i: p for p, i in enumerate(all_idx)}
        r_mat = np.zeros((len(all_idx), B), dtype=np.float32)
        for ci, (_, sl) in enumerate(conds):
            b0, b1 = ci * n_reps, (ci + 1) * n_reps
            for arr, hz in sl:
                if hz > 0.0:
                    for i in arr:
                        r_mat[idx_pos[int(i)], b0:b1] = float(hz)
        poi_t = torch.tensor(all_idx, dtype=torch.int64, device=sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_t, torch.from_numpy(r_mat).to(sim.device), zero_refractory_on_active=True)
    else:
        pi, pp = None, None

    sil_t = torch.tensor(silence_idx, dtype=torch.int64, device=sim.device) if (silence_idx is not None and len(silence_idx) > 0) else None
    sim.reset_state()
    sim.rng.manual_seed(seed)
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=sim.device) for k in readouts}
    for st in range(ns):
        if sil_t is not None:
            sim.delay_buf[sim.delay_ptr, sil_t, :] = False
        spk = sim.step(pi, pp)
        if sil_t is not None:
            spk[sil_t, :] = False
            sim.v[sil_t, :] = sim.params.v_rest
            sim.g[sil_t, :] = 0.0
            sim.delay_buf[(sim.delay_ptr - 1) % sim.params.delay_steps, sil_t, :] = False
        if st >= start_st:
            sf = spk.to(torch.float32)
            for k, t in readouts.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))
    dur_s = (dur_ms - readout_start_ms) * 1e-3
    cpu = {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}
    return {name: {k: cpu[k][ci * n_reps : (ci + 1) * n_reps] for k in cpu} for ci, (name, _) in enumerate(conds)}


def _build_rosters(raw: dict[str, Any], bp: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    id_to_idx = raw["id_to_idx"]
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s3 = bp["section_3_8b_brain_vnc_mn_and_minw_bottlenecks"]["rosters_8b"]
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]

    p1_strict = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    pIP10 = mcl.ids_from_records(s4["pIP10"], id_to_idx)
    pMP2 = mcl.ids_from_records(s4["pMP2"], id_to_idx)
    vPR6 = mcl.ids_from_records(s4["vPR6"], id_to_idx)
    dPR1 = mcl.ids_from_records(s4["dPR1"], id_to_idx)
    vMS = mcl.ids_from_records(s4["vMS11_16"], id_to_idx)
    wing_steer = mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx)
    lc10a = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "LC10a")
    loom = np.sort(np.concatenate([
        mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
        mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
    ]))
    stims = {"P1_strict": p1_strict, "LC10a": lc10a, "Loom": loom, "pIP10_pMP2": np.sort(np.concatenate([pIP10, pMP2]))}
    ro_np = {
        "P1_strict": p1_strict, "pIP10": pIP10, "pMP2": pMP2, "vPR6": vPR6, "dPR1": dPR1,
        "vMS11_16": vMS, "wing_steering_MNs": wing_steer,
        "DLMn_ab": mcl.ids_from_records(s3["escape"]["DLMn_ab"], id_to_idx),
        "DLMn_cf": mcl.ids_from_records(s3["escape"]["DLMn_cf"], id_to_idx),
        "DVMn": mcl.ids_from_records(s3["escape"]["DVMn"], id_to_idx),
        "DNp01_GF": mcl.ids_from_records(s3["escape"]["DNp01_GF"], id_to_idx),
        "DNp04": mcl.ids_from_records(s3["escape"]["DNp04"], id_to_idx),
        "TTMn": mcl.ids_from_records(s3["escape"]["TTMn"], id_to_idx),
    }
    for mtype in ("b1 MN", "b2 MN", "i1 MN", "i2 MN", "hg1 MN", "hg2 MN", "hg3 MN", "hg4 MN", "tp1 MN"):
        arr = mcl.extract_by_type_mask(raw, lambda a, mt=mtype: a["type"].fillna("").astype(str) == mt)
        if len(arr) > 0:
            ro_np[f"mn_{mtype.replace(' ', '_')}"] = arr
    return stims, ro_np


def _pack(res: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: {"mean_hz": float(v.mean()), "sd_hz": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "trials": [float(x) for x in v]} for k, v in res.items()}


def _run_suite(min_w: int, n_reps: int, dev: torch.device, intact_names: list[str], seed: int) -> dict[str, Any]:
    raw = mcl.load_malecns_raw(min_w=min_w)
    bp = mcl.load_job42_blueprint()
    stims, ro_np = _build_rosters(raw, bp)
    all_intact = [
        ("baseline", []),
        ("P1_100Hz", [(stims["P1_strict"], 100.0)]),
        ("P1_150Hz", [(stims["P1_strict"], 150.0)]),
        ("LC10a_120Hz", [(stims["LC10a"], 120.0)]),
        ("LC10a_plus_P1_100Hz", [(stims["LC10a"], 120.0), (stims["P1_strict"], 100.0)]),
        ("P1_100Hz_plus_loom_150", [(stims["P1_strict"], 100.0), (stims["Loom"], 150.0)]),
    ]
    intact = [c for c in all_intact if c[0] in intact_names]
    sil_cond = [("P1_100Hz_pIP10_pMP2_silenced", [(stims["P1_strict"], 100.0)])]

    W_main, _, csr_meta = mcl.build_csr_from_raw(raw, w_syn=0.275, device=dev)
    ro = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in ro_np.items() if len(v) > 0}

    sim_i = LIFSimulator(int(raw["n_neurons"]), len(intact) * n_reps, W_main, device=dev, seed=42)
    print(f"  [mw={min_w}] Packed {len(intact)} intact conds x {n_reps} (B={sim_i.batch_size})...", flush=True)
    rraw = _run_packed(sim_i, intact, n_reps, ro, seed=seed)
    del sim_i

    sim_s = LIFSimulator(int(raw["n_neurons"]), n_reps, W_main, device=dev, seed=42)
    print(f"  [mw={min_w}] Silenced pIP10+pMP2 cond (B={sim_s.batch_size})...", flush=True)
    rraw.update(_run_packed(sim_s, sil_cond, n_reps, ro, seed=seed + 50, silence_idx=stims["pIP10_pMP2"]))
    del sim_s, W_main
    torch.cuda.empty_cache()

    for cname, res in rraw.items():
        print(
            f"  [mw={min_w}] {cname:29s} | pIP10={res['pIP10'].mean():5.1f} dPR1={res['dPR1'].mean():5.1f} "
            f"vPR6={res['vPR6'].mean():4.1f} vMS={res['vMS11_16'].mean():4.1f} "
            f"| wSteer={res['wing_steering_MNs'].mean():5.2f} | GF={res['DNp01_GF'].mean():5.1f} TTMn={res['TTMn'].mean():5.1f}",
            flush=True,
        )
    return {
        "csr_meta": csr_meta,
        "roster_counts": {k: int(len(v)) for k, v in {**stims, **ro_np}.items()},
        "raw": rraw,
        "conditions": {k: _pack(v) for k, v in rraw.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[8D] Running primary MaleCNS v1.0 min_w=1 courtship song suite (reps={args.reps})...", flush=True)
    mw1 = _run_suite(
        1, args.reps, dev,
        ["baseline", "P1_100Hz", "P1_150Hz", "LC10a_120Hz", "LC10a_plus_P1_100Hz", "P1_100Hz_plus_loom_150"],
        seed=8400,
    )
    print(f"[8D] Running matched min_w=5 comparison suite (reps={args.reps})...", flush=True)
    mw5 = _run_suite(5, args.reps, dev, ["baseline", "P1_100Hz", "P1_100Hz_plus_loom_150"], seed=9400)

    r1, r5 = mw1["raw"], mw5["raw"]
    stats_out = {
        "P1_100_vs_base_pIP10": welch_or_exact(r1["P1_100Hz"]["pIP10"], r1["baseline"]["pIP10"]),
        "P1_100_vs_base_dPR1": welch_or_exact(r1["P1_100Hz"]["dPR1"], r1["baseline"]["dPR1"]),
        "P1_100_vs_base_vPR6": welch_or_exact(r1["P1_100Hz"]["vPR6"], r1["baseline"]["vPR6"]),
        "P1_100_vs_base_wing_steer": welch_or_exact(r1["P1_100Hz"]["wing_steering_MNs"], r1["baseline"]["wing_steering_MNs"]),
        "P1_150_vs_base_wing_steer": welch_or_exact(r1["P1_150Hz"]["wing_steering_MNs"], r1["baseline"]["wing_steering_MNs"]),
        "silence_pIP10_pMP2_dPR1": welch_or_exact(r1["P1_100Hz_pIP10_pMP2_silenced"]["dPR1"], r1["P1_100Hz"]["dPR1"]),
        "silence_pIP10_pMP2_vPR6": welch_or_exact(r1["P1_100Hz_pIP10_pMP2_silenced"]["vPR6"], r1["P1_100Hz"]["vPR6"]),
        "silence_pIP10_pMP2_vMS": welch_or_exact(r1["P1_100Hz_pIP10_pMP2_silenced"]["vMS11_16"], r1["P1_100Hz"]["vMS11_16"]),
        "silence_pIP10_pMP2_wing_steer": welch_or_exact(r1["P1_100Hz_pIP10_pMP2_silenced"]["wing_steering_MNs"], r1["P1_100Hz"]["wing_steering_MNs"]),
        "loom_interrupt_pIP10": welch_or_exact(r1["P1_100Hz_plus_loom_150"]["pIP10"], r1["P1_100Hz"]["pIP10"]),
        "loom_interrupt_dPR1": welch_or_exact(r1["P1_100Hz_plus_loom_150"]["dPR1"], r1["P1_100Hz"]["dPR1"]),
        "loom_interrupt_vMS": welch_or_exact(r1["P1_100Hz_plus_loom_150"]["vMS11_16"], r1["P1_100Hz"]["vMS11_16"]),
        "loom_interrupt_wing_steer": welch_or_exact(r1["P1_100Hz_plus_loom_150"]["wing_steering_MNs"], r1["P1_100Hz"]["wing_steering_MNs"]),
        "mw1_vs_mw5_P1_100_pIP10": welch_or_exact(r1["P1_100Hz"]["pIP10"], r5["P1_100Hz"]["pIP10"]),
        "mw1_vs_mw5_P1_100_dPR1": welch_or_exact(r1["P1_100Hz"]["dPR1"], r5["P1_100Hz"]["dPR1"]),
        "mw1_vs_mw5_P1_100_wing_steer": welch_or_exact(r1["P1_100Hz"]["wing_steering_MNs"], r5["P1_100Hz"]["wing_steering_MNs"]),
    }

    checks = {
        "p1_drives_pip10_and_dpr1_p_lt_0_001": bool(stats_out["P1_100_vs_base_pIP10"]["p"] < 0.001 and stats_out["P1_100_vs_base_dPR1"]["p"] < 0.001),
        "p1_recruits_wing_steer_mns_p_lt_0_001": bool(stats_out["P1_100_vs_base_wing_steer"]["diff"] > 0.5 and stats_out["P1_100_vs_base_wing_steer"]["p"] < 0.001),
        "causal_pip10_pmp2_silencing_suppresses_song_p_lt_0_001": bool(stats_out["silence_pIP10_pMP2_dPR1"]["diff"] < -1.0 and stats_out["silence_pIP10_pMP2_dPR1"]["p"] < 0.001),
        "loom_interrupts_courtship_p_lt_0_001": bool(
            r1["P1_100Hz_plus_loom_150"]["DNp01_GF"].mean() > 50.0
            and (stats_out["loom_interrupt_dPR1"]["p"] < 0.001 or stats_out["loom_interrupt_vMS"]["p"] < 0.001 or stats_out["loom_interrupt_wing_steer"]["p"] < 0.001)
        ),
        "mw5_retains_pip10_gt_50pct": bool(r5["P1_100Hz"]["pIP10"].mean() >= 0.5 * max(1e-6, r1["P1_100Hz"]["pIP10"].mean())),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")

    out = {
        "schema_version": "exp_a8_04_v1",
        "dataset": "malecns_v1.0_traced_only",
        "reps_per_cond": args.reps,
        "mw1_primary": {"csr_meta": mw1["csr_meta"], "roster_counts": mw1["roster_counts"], "conditions": mw1["conditions"]},
        "mw5_comparison": {"csr_meta": mw5["csr_meta"], "conditions": mw5["conditions"]},
        "stats": stats_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[8D] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
