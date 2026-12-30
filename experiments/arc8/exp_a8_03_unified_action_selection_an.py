"""Arc 8C (G_8C): Unified Multi-Behavior Action Selection & Ascending Proprioceptive Feedback (Batch-Packed).

Single unified 164,587-neuron MaleCNS v1.0 Brain+VNC network (NT_HYGIENE, min_w=1,
zero weight edits, zero if/else arbiters, zero manual CPGs, @torch.no_grad()).
Packs Part 1 (13 conflicts x 8 reps = B=104), Part 2a intact (3 x 16 = B=48),
and Part 2b AN-silenced (3 x 16 = B=48) into just THREE SpMM passes!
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

OUT_JSON = mcl.RESULTS_ARC8 / "exp_a8_03_unified_action_selection_an.json"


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


def _find_top_vnc_sens_to_an_types(raw: dict[str, Any], an_types: list[str], top_k: int = 80) -> np.ndarray:
    sc = raw["node_superclass"]
    ct = raw["node_type"]
    tgt_mask = np.isin(ct, np.asarray(an_types, dtype=object)) & (sc == "ascending_neuron")
    pre, post = raw["pre"], raw["post"]
    w = np.abs(raw["signed_cnt"])
    m = (sc[pre] == "vnc_sensory") & tgt_mask[post]
    if not np.any(m):
        return np.zeros(0, dtype=np.int64)
    scores: dict[int, float] = {}
    for pi, ww in zip(pre[m], w[m]):
        scores[int(pi)] = scores.get(int(pi), 0.0) + float(ww)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
    return np.asarray(sorted(k for k, _ in ranked), dtype=np.int64)


def _pack(res: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: {"mean_hz": float(v.mean()), "sd_hz": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "trials": [float(x) for x in v]} for k, v in res.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-p1", type=int, default=8)
    ap.add_argument("--reps-p2", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[8C] Loading unified MaleCNS v1.0 Brain+VNC (min_w=1, NT_HYGIENE)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    id_to_idx = raw["id_to_idx"]
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s3 = bp["section_3_8b_brain_vnc_mn_and_minw_bottlenecks"]["rosters_8b"]
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]
    legs = mcl.extract_8b_leg_mn_groups(raw)

    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    bitter = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB1a", "LB1d"]))
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")
    bm_inom = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.contains("BM_InOm", regex=False))
    jo_all = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.match(r"^JO[-_A-Z]", na=False))
    loom = np.sort(np.concatenate([
        mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
        mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
    ]))
    p1_strict = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    odn1 = mcl.ids_from_records(s3["locomotion"]["oDN1_DNg97"], id_to_idx)
    dna02 = mcl.ids_from_records(s3["locomotion"]["DNa02"], id_to_idx)
    mdn = mcl.ids_from_records(s3["locomotion"]["MDN"], id_to_idx)
    dnp09 = mcl.ids_from_records(s3["escape"]["DNp09"], id_to_idx)
    all_an = np.where(raw["node_superclass"] == "ascending_neuron")[0].astype(np.int64)
    sens_an12 = _find_top_vnc_sens_to_an_types(raw, ["AN12B001"], top_k=80)
    sens_an05 = _find_top_vnc_sens_to_an_types(raw, ["AN05B102a", "AN05B102c"], top_k=80)
    sens_an_hub = np.sort(np.unique(np.concatenate([sens_an12, sens_an05])))
    an12 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "AN12B001")
    an05 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["AN05B102a", "AN05B102c"]))

    W_main, _, csr_meta = mcl.build_csr_from_raw(raw, w_syn=0.275, device=dev)
    ro_np = {
        "MN9": mn9,
        "DNp01_GF": mcl.ids_from_records(s3["escape"]["DNp01_GF"], id_to_idx),
        "DNp04": mcl.ids_from_records(s3["escape"]["DNp04"], id_to_idx),
        "TTMn": mcl.ids_from_records(s3["escape"]["TTMn"], id_to_idx),
        "DLMn_ab": mcl.ids_from_records(s3["escape"]["DLMn_ab"], id_to_idx),
        "DVMn": mcl.ids_from_records(s3["escape"]["DVMn"], id_to_idx),
        "aDN1": mcl.ids_from_records(s3["grooming"]["aDN1_DNg62"], id_to_idx),
        "DNg11": mcl.ids_from_records(s3["grooming"]["DNg11"], id_to_idx),
        "T1_leg": legs["T1_leg"], "T2_leg": legs["T2_leg"], "T3_leg": legs["T3_leg"],
        "T1_flex": legs["T1_flex"], "T1_ext": legs["T1_ext"],
        "pIP10": mcl.ids_from_records(s4["pIP10"], id_to_idx),
        "dPR1": mcl.ids_from_records(s4["dPR1"], id_to_idx),
        "wing_steering_MNs": mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx),
        "AN12B001": an12, "AN05B102": an05,
    }
    ro = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in ro_np.items() if len(v) > 0}
    walk_src = np.sort(np.concatenate([odn1, dna02]))

    p1_conds = [
        ("sugar_150", [(sugar, 150.0)]),
        ("sugar_plus_bitter_200", [(sugar, 150.0), (bitter, 200.0)]),
        ("sugar_plus_loom_150", [(sugar, 150.0), (loom, 150.0)]),
        ("eye_120", [(bm_inom, 120.0)]),
        ("ant_120", [(jo_all, 120.0)]),
        ("eye_plus_ant_120", [(bm_inom, 120.0), (jo_all, 120.0)]),
        ("eye_plus_loom_150", [(bm_inom, 120.0), (loom, 150.0)]),
        ("courtship_100", [(p1_strict, 100.0)]),
        ("courtship_plus_loom_150", [(p1_strict, 100.0), (loom, 150.0)]),
        ("courtship_plus_sugar_150", [(p1_strict, 100.0), (sugar, 150.0)]),
        ("walk_150", [(walk_src, 150.0)]),
        ("walk_plus_mdn_150", [(walk_src, 150.0), (mdn, 150.0)]),
        ("walk_plus_dnp09_150", [(walk_src, 150.0), (dnp09, 150.0)]),
    ]
    sim1 = LIFSimulator(int(raw["n_neurons"]), len(p1_conds) * args.reps_p1, W_main, device=dev, seed=42)
    print(f"[8C Part 1] Packed 13 conflict conds x {args.reps_p1} (B={sim1.batch_size})...", flush=True)
    rraw = _run_packed(sim1, p1_conds, args.reps_p1, ro, seed=8500)
    del sim1

    p2_intact = [
        ("loom100_plus_sensAN12_120_intact", [(loom, 100.0), (sens_an12, 120.0)]),
        ("eye120_plus_sensANhub_120_intact", [(bm_inom, 120.0), (sens_an_hub, 120.0)]),
        ("court100_plus_sensANhub_120_intact", [(p1_strict, 100.0), (sens_an_hub, 120.0)]),
    ]
    p2_noan = [
        ("loom100_plus_sensAN12_120_noAN", [(loom, 100.0), (sens_an12, 120.0)]),
        ("eye120_plus_sensANhub_120_noAN", [(bm_inom, 120.0), (sens_an_hub, 120.0)]),
        ("court100_plus_sensANhub_120_noAN", [(p1_strict, 100.0), (sens_an_hub, 120.0)]),
    ]
    sim2 = LIFSimulator(int(raw["n_neurons"]), len(p2_intact) * args.reps_p2, W_main, device=dev, seed=42)
    print(f"[8C Part 2a] AN intact (B={sim2.batch_size})...", flush=True)
    rraw.update(_run_packed(sim2, p2_intact, args.reps_p2, ro, seed=8600))
    print(f"[8C Part 2b] AN silenced (B={sim2.batch_size})...", flush=True)
    rraw.update(_run_packed(sim2, p2_noan, args.reps_p2, ro, seed=8600, silence_idx=all_an))
    del sim2, W_main
    torch.cuda.empty_cache()

    for cname, res in rraw.items():
        print(
            f"  {cname:35s} | MN9={res['MN9'].mean():5.1f} GF={res['DNp01_GF'].mean():5.1f} TTMn={res['TTMn'].mean():5.1f} "
            f"| aDN1={res['aDN1'].mean():5.1f} T1={res['T1_leg'].mean():5.2f} | pIP10={res['pIP10'].mean():4.1f} wSt={res['wing_steering_MNs'].mean():4.1f}",
            flush=True,
        )

    stats_out = {
        "sugar_vs_bitter_MN9": welch_or_exact(rraw["sugar_plus_bitter_200"]["MN9"], rraw["sugar_150"]["MN9"]),
        "sugar_vs_loom_MN9": welch_or_exact(rraw["sugar_plus_loom_150"]["MN9"], rraw["sugar_150"]["MN9"]),
        "sugar_vs_loom_TTMn": welch_or_exact(rraw["sugar_plus_loom_150"]["TTMn"], rraw["sugar_150"]["TTMn"]),
        "eye_vs_loom_aDN1": welch_or_exact(rraw["eye_plus_loom_150"]["aDN1"], rraw["eye_120"]["aDN1"]),
        "eye_vs_loom_T1": welch_or_exact(rraw["eye_plus_loom_150"]["T1_leg"], rraw["eye_120"]["T1_leg"]),
        "court_vs_loom_pIP10": welch_or_exact(rraw["courtship_plus_loom_150"]["pIP10"], rraw["courtship_100"]["pIP10"]),
        "court_vs_loom_wing_steer": welch_or_exact(rraw["courtship_plus_loom_150"]["wing_steering_MNs"], rraw["courtship_100"]["wing_steering_MNs"]),
        "court_vs_sugar_MN9": welch_or_exact(rraw["courtship_plus_sugar_150"]["MN9"], rraw["sugar_150"]["MN9"]),
        "walk_vs_mdn_T1flex": welch_or_exact(rraw["walk_plus_mdn_150"]["T1_flex"], rraw["walk_150"]["T1_flex"]),
        "walk_vs_dnp09_T1leg": welch_or_exact(rraw["walk_plus_dnp09_150"]["T1_leg"], rraw["walk_150"]["T1_leg"]),
        "an12_mod_loom_DNp01": welch_or_exact(rraw["loom100_plus_sensAN12_120_intact"]["DNp01_GF"], rraw["loom100_plus_sensAN12_120_noAN"]["DNp01_GF"]),
        "an12_mod_loom_TTMn": welch_or_exact(rraw["loom100_plus_sensAN12_120_intact"]["TTMn"], rraw["loom100_plus_sensAN12_120_noAN"]["TTMn"]),
        "anhub_mod_eye_aDN1": welch_or_exact(rraw["eye120_plus_sensANhub_120_intact"]["aDN1"], rraw["eye120_plus_sensANhub_120_noAN"]["aDN1"]),
        "anhub_mod_eye_T1": welch_or_exact(rraw["eye120_plus_sensANhub_120_intact"]["T1_leg"], rraw["eye120_plus_sensANhub_120_noAN"]["T1_leg"]),
        "anhub_mod_court_pIP10": welch_or_exact(rraw["court100_plus_sensANhub_120_intact"]["pIP10"], rraw["court100_plus_sensANhub_120_noAN"]["pIP10"]),
        "anhub_mod_court_wing": welch_or_exact(rraw["court100_plus_sensANhub_120_intact"]["wing_steering_MNs"], rraw["court100_plus_sensANhub_120_noAN"]["wing_steering_MNs"]),
    }

    checks = {
        "sugar_bitter_cutoff_MN9_p_lt_0_001": bool(stats_out["sugar_vs_bitter_MN9"]["diff"] < -10.0 and stats_out["sugar_vs_bitter_MN9"]["p"] < 0.001),
        "loom_aborts_feeding_MN9_p_lt_0_001": bool(stats_out["sugar_vs_loom_MN9"]["diff"] < -10.0 and stats_out["sugar_vs_loom_MN9"]["p"] < 0.001),
        "loom_interrupts_eye_groom_p_lt_0_001": bool(stats_out["eye_vs_loom_aDN1"]["diff"] < -1.0 and stats_out["eye_vs_loom_aDN1"]["p"] < 0.001),
        "loom_interrupts_courtship_p_lt_0_001": bool(stats_out["court_vs_loom_wing_steer"]["p"] < 0.001 or stats_out["court_vs_loom_pIP10"]["p"] < 0.001),
        "an_feedback_modulates_brain_p_lt_0_01": bool(any(
            stats_out[k]["p"] < 0.01 and abs(stats_out[k]["diff"]) > 0.5
            for k in ("an12_mod_loom_DNp01", "an12_mod_loom_TTMn", "anhub_mod_eye_aDN1", "anhub_mod_eye_T1", "anhub_mod_court_pIP10", "anhub_mod_court_wing")
        )),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")

    out = {
        "schema_version": "exp_a8_03_v1",
        "dataset": "malecns_v1.0_traced_only",
        "reps_p1": args.reps_p1,
        "reps_p2": args.reps_p2,
        "csr_meta": csr_meta,
        "roster_counts": {
            "sugar_LB3bc": int(len(sugar)), "bitter_LB1ad": int(len(bitter)), "MN9": int(len(mn9)),
            "BM_InOm": int(len(bm_inom)), "JO": int(len(jo_all)), "Loom": int(len(loom)),
            "P1_strict": int(len(p1_strict)), "all_AN": int(len(all_an)),
            "sens_AN12": int(len(sens_an12)), "sens_AN05": int(len(sens_an05)),
        },
        "conditions": {k: _pack(v) for k, v in rraw.items()},
        "stats": stats_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[8C] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
