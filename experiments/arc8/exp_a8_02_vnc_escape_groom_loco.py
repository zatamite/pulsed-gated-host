"""Arc 8B (G_8B): MaleCNS v1.0 Brain -> VNC -> Real Motor Neurons (Batch-Packed).

Packs ALL conditions x n_reps into a single SpMM pass per min_w arm (~6x faster!).
Tests: Escape (TTMn/DLMn/DVMn, ShakB caveat), Grooming (T1 vs T2/T3 selectivity),
and Locomotion state separation (oDN1, BDN1+2, DNa02 L/R, MDN, DNp09).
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

OUT_JSON = mcl.RESULTS_ARC8 / "exp_a8_02_vnc_escape_groom_loco.json"


@torch.no_grad()
def _run_packed(
    sim: LIFSimulator,
    conds: list[tuple[str, list[tuple[np.ndarray, float]]]],
    n_reps: int,
    readouts: dict[str, torch.Tensor],
    seed: int,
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

    sim.reset_state()
    sim.rng.manual_seed(seed)
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=sim.device) for k in readouts}
    for st in range(ns):
        spk = sim.step(pi, pp)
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
    legs = mcl.extract_8b_leg_mn_groups(raw)

    bm_inom = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.contains("BM_InOm", regex=False))
    jo_all = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.match(r"^JO[-_A-Z]", na=False))

    stims = {
        "LPLC2_LC4": np.sort(np.concatenate([
            mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
            mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
        ])),
        "BM_InOm": bm_inom,
        "JO": jo_all,
        "oDN1_DNg97": mcl.ids_from_records(s3["locomotion"]["oDN1_DNg97"], id_to_idx),
        "BDN1_BDN2": np.sort(np.concatenate([
            mcl.ids_from_records(s3["locomotion"]["BDN1_DNge053"], id_to_idx),
            mcl.ids_from_records(s3["locomotion"]["BDN2_DNg100"], id_to_idx),
        ])),
        "DNa02_L": mcl.side_ids_from_records(s3["locomotion"]["DNa02"], id_to_idx, "L"),
        "DNa02_R": mcl.side_ids_from_records(s3["locomotion"]["DNa02"], id_to_idx, "R"),
        "MDN": mcl.ids_from_records(s3["locomotion"]["MDN"], id_to_idx),
        "DNp09": mcl.ids_from_records(s3["escape"]["DNp09"], id_to_idx),
    }
    ro_np = {
        "DNp01_GF": mcl.ids_from_records(s3["escape"]["DNp01_GF"], id_to_idx),
        "DNp04": mcl.ids_from_records(s3["escape"]["DNp04"], id_to_idx),
        "DNp09": mcl.ids_from_records(s3["escape"]["DNp09"], id_to_idx),
        "TTMn": mcl.ids_from_records(s3["escape"]["TTMn"], id_to_idx),
        "DLMn_ab": mcl.ids_from_records(s3["escape"]["DLMn_ab"], id_to_idx),
        "DLMn_cf": mcl.ids_from_records(s3["escape"]["DLMn_cf"], id_to_idx),
        "DVMn": mcl.ids_from_records(s3["escape"]["DVMn"], id_to_idx),
        "STTMm": mcl.ids_from_records(s3["escape"]["STTMm"], id_to_idx),
        "aDN1": mcl.ids_from_records(s3["grooming"]["aDN1_DNg62"], id_to_idx),
        "aDN2": mcl.ids_from_records(s3["grooming"]["aDN2_DNge078"], id_to_idx),
        "DNg11": mcl.ids_from_records(s3["grooming"]["DNg11"], id_to_idx),
        "DNg12_all": mcl.ids_from_records(s3["grooming"]["DNg12_all"], id_to_idx),
        "T1_leg": legs["T1_leg"], "T2_leg": legs["T2_leg"], "T3_leg": legs["T3_leg"],
        "T1_flex": legs["T1_flex"], "T1_ext": legs["T1_ext"],
        "T2_flex": legs["T2_flex"], "T2_ext": legs["T2_ext"],
        "T3_flex": legs["T3_flex"], "T3_ext": legs["T3_ext"],
    }
    nside = raw["node_side"]
    for seg in ("T1", "T2", "T3"):
        arr = legs[f"{seg}_leg"]
        ro_np[f"{seg}_leg_L"] = arr[nside[arr] == "L"]
        ro_np[f"{seg}_leg_R"] = arr[nside[arr] == "R"]
    return stims, ro_np


def _pack_cond(res: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: {"mean_hz": float(v.mean()), "sd_hz": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "trials": [float(x) for x in v]} for k, v in res.items()}


def _run_suite(min_w: int, n_reps: int, dev: torch.device, subset: list[str] | None, seed: int) -> dict[str, Any]:
    raw = mcl.load_malecns_raw(min_w=min_w)
    bp = mcl.load_job42_blueprint()
    stims, ro_np = _build_rosters(raw, bp)
    conds = [
        ("baseline", []),
        ("escape_loom_150", [(stims["LPLC2_LC4"], 150.0)]),
        ("groom_eye_120", [(stims["BM_InOm"], 120.0)]),
        ("groom_ant_120", [(stims["JO"], 120.0)]),
        ("groom_eye_plus_ant_120", [(stims["BM_InOm"], 120.0), (stims["JO"], 120.0)]),
        ("loco_oDN1_150", [(stims["oDN1_DNg97"], 150.0)]),
        ("loco_BDN12_150", [(stims["BDN1_BDN2"], 150.0)]),
        ("loco_DNa02_L_150", [(stims["DNa02_L"], 150.0)]),
        ("loco_DNa02_R_150", [(stims["DNa02_R"], 150.0)]),
        ("loco_MDN_150", [(stims["MDN"], 150.0)]),
        ("loco_DNp09_150", [(stims["DNp09"], 150.0)]),
    ]
    if subset is not None:
        conds = [c for c in conds if c[0] in subset]

    W_main, _, csr_meta = mcl.build_csr_from_raw(raw, w_syn=0.275, device=dev)
    sim = LIFSimulator(int(raw["n_neurons"]), len(conds) * n_reps, W_main, device=dev, seed=42)
    ro = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in ro_np.items() if len(v) > 0}
    print(f"  [mw={min_w}] Packed {len(conds)} conds x {n_reps} reps (B={sim.batch_size})...", flush=True)
    results_raw = _run_packed(sim, conds, n_reps, ro, seed=seed)
    results_pack = {nm: _pack_cond(res) for nm, res in results_raw.items()}
    for nm, _ in conds:
        res = results_raw[nm]
        print(
            f"  [mw={min_w}] {nm:24s} | GF={res['DNp01_GF'].mean():5.1f} TTMn={res['TTMn'].mean():5.1f} "
            f"DLMab={res['DLMn_ab'].mean():5.1f} | aDN1={res['aDN1'].mean():5.1f} DNg11={res['DNg11'].mean():4.1f} "
            f"| T1/T2/T3={res['T1_leg'].mean():.2f}/{res['T2_leg'].mean():.2f}/{res['T3_leg'].mean():.2f}",
            flush=True,
        )
    del sim, W_main
    torch.cuda.empty_cache()
    return {"csr_meta": csr_meta, "roster_counts": {k: int(len(v)) for k, v in {**stims, **ro_np}.items()}, "raw": results_raw, "conditions": results_pack}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[8B] Running primary MaleCNS v1.0 min_w=1 suite (reps={args.reps})...", flush=True)
    mw1 = _run_suite(1, args.reps, dev, None, seed=8300)

    print(f"[8B] Running matched min_w=5 comparison suite (reps={args.reps})...", flush=True)
    mw5 = _run_suite(5, args.reps, dev, ["baseline", "escape_loom_150", "groom_eye_120", "groom_ant_120", "loco_oDN1_150", "loco_MDN_150"], seed=9300)

    r1, r5 = mw1["raw"], mw5["raw"]
    t1_sel_eye = float(r1["groom_eye_120"]["T1_leg"].mean() / max(1e-6, 0.5 * (r1["groom_eye_120"]["T2_leg"].mean() + r1["groom_eye_120"]["T3_leg"].mean())))
    t1_sel_ant = float(r1["groom_ant_120"]["T1_leg"].mean() / max(1e-6, 0.5 * (r1["groom_ant_120"]["T2_leg"].mean() + r1["groom_ant_120"]["T3_leg"].mean())))

    vec_keys = ["T1_flex", "T1_ext", "T2_flex", "T2_ext", "T3_flex", "T3_ext"]
    loco_names = ["loco_oDN1_150", "loco_BDN12_150", "loco_MDN_150", "loco_DNp09_150"]
    loco_vecs = {nm: np.asarray([float(r1[nm][k].mean()) for k in vec_keys], dtype=np.float64) for nm in loco_names}
    loco_cos: dict[str, dict[str, float | None]] = {}
    for a in loco_names:
        loco_cos[a] = {}
        for b in loco_names:
            na, nb = np.linalg.norm(loco_vecs[a]), np.linalg.norm(loco_vecs[b])
            loco_cos[a][b] = float(np.dot(loco_vecs[a], loco_vecs[b]) / (na * nb)) if (na > 1e-9 and nb > 1e-9) else None

    stats_out = {
        "escape_TTMn_vs_base": welch_or_exact(r1["escape_loom_150"]["TTMn"], r1["baseline"]["TTMn"]),
        "escape_DLMn_ab_vs_base": welch_or_exact(r1["escape_loom_150"]["DLMn_ab"], r1["baseline"]["DLMn_ab"]),
        "escape_DLMn_cf_vs_base": welch_or_exact(r1["escape_loom_150"]["DLMn_cf"], r1["baseline"]["DLMn_cf"]),
        "escape_DVMn_vs_base": welch_or_exact(r1["escape_loom_150"]["DVMn"], r1["baseline"]["DVMn"]),
        "groom_eye_T1_vs_T23": welch_or_exact(r1["groom_eye_120"]["T1_leg"], 0.5 * (r1["groom_eye_120"]["T2_leg"] + r1["groom_eye_120"]["T3_leg"])),
        "groom_ant_T1_vs_T23": welch_or_exact(r1["groom_ant_120"]["T1_leg"], 0.5 * (r1["groom_ant_120"]["T2_leg"] + r1["groom_ant_120"]["T3_leg"])),
        "groom_eye_aDN1_vs_base": welch_or_exact(r1["groom_eye_120"]["aDN1"], r1["baseline"]["aDN1"]),
        "groom_ant_DNg11_vs_base": welch_or_exact(r1["groom_ant_120"]["DNg11"], r1["baseline"]["DNg11"]),
        "loco_DNa02_L_vs_R_on_T1_diff": welch_or_exact(
            r1["loco_DNa02_L_150"]["T1_leg_L"] - r1["loco_DNa02_L_150"]["T1_leg_R"],
            r1["loco_DNa02_R_150"]["T1_leg_L"] - r1["loco_DNa02_R_150"]["T1_leg_R"],
        ),
        "mw1_vs_mw5_escape_TTMn": welch_or_exact(r1["escape_loom_150"]["TTMn"], r5["escape_loom_150"]["TTMn"]),
        "mw1_vs_mw5_groom_eye_T1": welch_or_exact(r1["groom_eye_120"]["T1_leg"], r5["groom_eye_120"]["T1_leg"]),
        "mw1_vs_mw5_groom_ant_T1": welch_or_exact(r1["groom_ant_120"]["T1_leg"], r5["groom_ant_120"]["T1_leg"]),
        "mw1_vs_mw5_loco_MDN_T1flex": welch_or_exact(r1["loco_MDN_150"]["T1_flex"], r5["loco_MDN_150"]["T1_flex"]),
    }

    checks = {
        "escape_dnp01_gt_50hz": bool(r1["escape_loom_150"]["DNp01_GF"].mean() > 50.0),
        "escape_ttmn_chem_recruited_p_lt_0_001": bool(stats_out["escape_TTMn_vs_base"]["diff"] > 1.0 and stats_out["escape_TTMn_vs_base"]["p"] < 0.001),
        "groom_eye_T1_selective_p_lt_0_001": bool(t1_sel_eye > 1.5 and stats_out["groom_eye_T1_vs_T23"]["p"] < 0.001),
        "groom_ant_T1_selective_p_lt_0_001": bool(t1_sel_ant > 1.5 and stats_out["groom_ant_T1_vs_T23"]["p"] < 0.001),
        "loco_mdn_vs_odn1_distinct_mns": bool(
            (loco_cos["loco_oDN1_150"]["loco_MDN_150"] is not None and loco_cos["loco_oDN1_150"]["loco_MDN_150"] < 0.90)
            or (abs(r1["loco_MDN_150"]["T1_flex"].mean() - r1["loco_oDN1_150"]["T1_flex"].mean()) > 1.0)
        ),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")

    out = {
        "schema_version": "exp_a8_02_v1",
        "dataset": "malecns_v1.0_traced_only",
        "reps_per_cond": args.reps,
        "shakb_electrical_caveat": "GF(DNp01)->TTMn has 90 chemical synapses (2 edges) in MaleCNS v1.0; in vivo fast jump relies heavily on ShakB electrical gap junctions omitted from chemical-only LIF.",
        "mw1_primary": {"csr_meta": mw1["csr_meta"], "roster_counts": mw1["roster_counts"], "conditions": mw1["conditions"]},
        "mw5_comparison": {"csr_meta": mw5["csr_meta"], "conditions": mw5["conditions"]},
        "t1_selectivity_ratios_mw1": {"eye_bm_inom": t1_sel_eye, "ant_jo": t1_sel_ant},
        "locomotion_mn_vectors_mw1": {k: [float(x) for x in v] for k, v in loco_vecs.items()},
        "locomotion_mn_vector_keys": vec_keys,
        "locomotion_cosine_sim_mw1": loco_cos,
        "stats": stats_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[8B] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
