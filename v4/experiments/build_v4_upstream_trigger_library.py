"""Volume 4 Companion Library #1: Upstream Trigger Library (World & Memory -> 532 DNs/Modules).

Pure CPU read-only analysis (`MaleCNS v1.0 min_w=1 NT_HYGIENE`, zero GPU usage):
  - Maps exact 1-hop AND 2-hop signed incoming drive from 23 natural sensory & internal-state
    sources onto ALL 471 bilateral DNs + 61 canonical core modules (532 targets).
  - Also correlates the linear 2-hop Smart Matrix (`v3_smart_capability_matrix.json`) against
    actual live nonlinear COBA outputs (`exp_v4_00_local_fast_atlas.json`).
  - Saves strict RFC-8259 finite JSON to `v4/results/v4_upstream_trigger_library.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from exp_v4_00_471dn_nonlinear_atlas import _build_rosters
from v2.engine.job52_rosters import LEGS
from v3.engine.job55_rosters import load_v32b_embodied_rosters

OUT_JSON = REPO_ROOT / "v4" / "results" / "v4_upstream_trigger_library.json"
V3_MAT_JSON = REPO_ROOT / "v3" / "results" / "v3_smart_capability_matrix.json"
V4_ATLAS_PUB_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_471dn_atlas.json"
V4_ATLAS_JSON = V4_ATLAS_PUB_JSON if V4_ATLAS_PUB_JSON.exists() else (REPO_ROOT / "v4" / "results" / "exp_v4_00_local_fast_atlas.json")


def _build_23_sources(raw: dict[str, Any], ro_v3: dict[str, Any], core_mods: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    nt = raw["node_type"].astype(str)
    id_to_idx = raw["id_to_idx"]
    a61 = json.loads((REPO_ROOT / "v3/results/audit_v3_61_directional_proprio_and_unification.json").read_text(encoding="utf-8"))
    co_r = a61["part_a_directional_proprio"]["CO"]["directional_bodyId_rosters"]

    def by_types(ts: list[str]) -> np.ndarray:
        return np.where(np.isin(nt, ts))[0].astype(np.int64)

    def by_bids(bids: list[int]) -> np.ndarray:
        return np.array(sorted({id_to_idx[int(b)] for b in bids if int(b) in id_to_idx}), dtype=np.int64)

    tactile_all = np.unique(np.concatenate([ro_v3["sensory"]["leg_tactile_bristles"][l] for l in LEGS])).astype(np.int64)
    lh_all = np.array([i for i, t in enumerate(nt) if t.startswith("LH")], dtype=np.int64)

    sources = {
        "L1_ON": core_mods["L1"],
        "L2_OFF": core_mods["L2"],
        "L3_OFF": core_mods["L3"],
        "LPLC2_loom": core_mods["LPLC2"],
        "LC4_loom": core_mods["LC4"],
        "LC10a_courtship_vis": core_mods["LC10a"],
        "T4a_b": np.unique(np.concatenate([core_mods["T4a"], core_mods["T4b"]])),
        "T5a_b": np.unique(np.concatenate([core_mods["T5a"], core_mods["T5b"]])),
        "LB3bc_sugar": core_mods["LB3bc_sugar"],
        "LB1ad_bitter": core_mods["LB1ad_bitter"],
        "ppk23_pheromone": by_types(["LgLG1a", "WG4", "LgLG7", "LgLG6"]),
        "LH_innate_odor": lh_all,
        "BM_InOm_eye_dust": ro_v3["BM_InOm_all"],
        "JO_antenna": ro_v3["JO"],
        "CO_stance": by_bids([b for l in LEGS for b in co_r[l]["stance_biased"]]),
        "CO_swing": by_bids([b for l in LEGS for b in co_r[l]["swing_biased"]]),
        "HP_leg": np.unique(np.concatenate([ro_v3["sensory"]["HP"][l] for l in LEGS])).astype(np.int64),
        "tactile_leg": tactile_all,
        "MBON_approach": core_mods["MBON_approach"],
        "MBON_avoid": core_mods["MBON_avoid"],
        "PFL3_compass": core_mods["PFL3"],
        "AN_ascending": ro_v3["an_idx"],
        "P1_courtship_state": core_mods["P1_strict"],
    }
    return {k: v for k, v in sources.items() if len(v) > 0}


def _linear_vs_nonlinear_check() -> dict[str, Any]:
    if not (V3_MAT_JSON.exists() and V4_ATLAS_JSON.exists()):
        return {"available": False}
    vm = json.loads(V3_MAT_JSON.read_text(encoding="utf-8"))
    va = json.loads(V4_ATLAS_JSON.read_text(encoding="utf-8"))
    mnames = vm["module_names"]
    c2_pp = np.asarray(vm["coupling_2hop_signed_per_post"], dtype=np.float64)
    conds = va["conditions"]
    name_idx = {nm: i for i, nm in enumerate(mnames)}

    checks: dict[str, Any] = {}
    for dst_nm, atlas_key in (
        ("ThC_ret", "walk_stance_hz"),
        ("ThC_pro", "walk_swing_hz"),
        ("wing_steering_MNs", "wing_steering_MNs"),
        ("GF", "GF"),
        ("MN9", "MN9"),
        ("MDN", "MDN"),
    ):
        if dst_nm not in name_idx:
            continue
        ri = name_idx[dst_nm]
        xs, ys = [], []
        for ci, src_nm in enumerate(mnames):
            ak = f"MOD::{src_nm}"
            if src_nm == dst_nm or ak not in conds:
                continue
            xs.append(float(c2_pp[ri, ci]))
            ys.append(float(conds[ak]["means"][atlas_key]))
        if len(xs) >= 10:
            x = np.asarray(xs, dtype=np.float64)
            y = np.asarray(ys, dtype=np.float64)
            pr = stats.pearsonr(x, y)
            sr = stats.spearmanr(x, y)
            checks[f"{dst_nm}_vs_{atlas_key}"] = {
                "n_modules": int(len(xs)),
                "pearson_r": round(float(pr.statistic), 4) if np.isfinite(pr.statistic) else 0.0,
                "pearson_p": float(pr.pvalue) if np.isfinite(pr.pvalue) else 1.0,
                "spearman_rho": round(float(sr.statistic), 4) if np.isfinite(sr.statistic) else 0.0,
                "spearman_p": float(sr.pvalue) if np.isfinite(sr.pvalue) else 1.0,
            }
    return {"available": True, "comparisons": checks}


def main() -> None:
    t0 = time.perf_counter()
    print("[UpstreamLib] Loading MaleCNS v1.0 min_w=1 + 532 target rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, _, _ = _build_rosters(raw, ro_v3)
    sources = _build_23_sources(raw, ro_v3, core_mods)
    src_names = list(sources.keys())
    n = int(raw["n_neurons"])

    targets: list[tuple[str, np.ndarray]] = []
    for ty, arr in sorted(bilat_dn.items()):
        targets.append((f"DN::{ty}", arr))
    for nm, arr in sorted(core_mods.items()):
        if len(arr) > 0:
            targets.append((f"MOD::{nm}", arr))
    tgt_names = [t[0] for t in targets]

    print(f"[UpstreamLib] Building CSR & computing 1-hop + 2-hop ({len(sources)} sources -> {len(targets)} targets)...", flush=True)
    A_syn = sp.csr_matrix(
        (raw["signed_cnt"].astype(np.float64), (raw["post"], raw["pre"])),
        shape=(n, n), dtype=np.float64,
    )
    A_syn.sum_duplicates()

    r_s, c_s, v_s = [], [], []
    for si, sn in enumerate(src_names):
        for ni in sources[sn]:
            r_s.append(int(ni)); c_s.append(si); v_s.append(1.0)
    S_mat = sp.csr_matrix((v_s, (r_s, c_s)), shape=(n, len(src_names)), dtype=np.float64)

    r_t, c_t, v_t = [], [], []
    t_counts = np.zeros(len(targets), dtype=np.float64)
    for ti, (_, arr) in enumerate(targets):
        t_counts[ti] = max(1, len(arr))
        for ni in arr:
            r_t.append(ti); c_t.append(int(ni)); v_t.append(1.0)
    T_mat = sp.csr_matrix((v_t, (r_t, c_t)), shape=(len(targets), n), dtype=np.float64)

    AS = (A_syn @ S_mat).tocsr()          # (N, 23)
    H1_raw = (T_mat @ AS).toarray()       # (532, 23)
    H2_raw = ((T_mat @ A_syn) @ AS).toarray()  # (532, 23)
    H1_pp = H1_raw / t_counts[:, None]
    H2_pp = H2_raw / t_counts[:, None]

    # Build per-target readable lookup cards
    cards: dict[str, Any] = {}
    for ti, (tk, arr) in enumerate(targets):
        # Combined normalized ranking (use 2-hop per-post; break ties with 1-hop)
        exc_list = []
        inh_list = []
        for si, sn in enumerate(src_names):
            v1 = float(H1_pp[ti, si])
            v2 = float(H2_pp[ti, si])
            score = v2 + 10.0 * v1
            rec = {"source": sn, "hop1_per_neuron": round(v1, 2), "hop2_per_neuron": round(v2, 1), "hop1_raw": round(float(H1_raw[ti, si]), 1), "hop2_raw": round(float(H2_raw[ti, si]), 1), "score": round(score, 1)}
            if score > 0:
                exc_list.append(rec)
            elif score < 0:
                inh_list.append(rec)
        exc_list.sort(key=lambda x: -x["score"])
        inh_list.sort(key=lambda x: x["score"])
        cards[tk] = {
            "n_target_neurons": int(len(arr)),
            "dominant_trigger": exc_list[0]["source"] if exc_list else "<none>",
            "dominant_suppressor": inh_list[0]["source"] if inh_list else "<none>",
            "top_5_exc_triggers": exc_list[:5],
            "top_3_inh_suppressors": inh_list[:3],
        }

    lin_vs_nl = _linear_vs_nonlinear_check()
    out = {
        "schema_version": "v4_upstream_trigger_library_v1",
        "dataset": "malecns_v1.0_traced_only",
        "n_sources": len(src_names),
        "n_targets": len(tgt_names),
        "source_names": src_names,
        "source_counts": {k: int(len(v)) for k, v in sources.items()},
        "linear_vs_nonlinear_validation": lin_vs_nl,
        "targets": cards,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[UpstreamLib] Saved -> {OUT_JSON} ({out['elapsed_sec']:.2f}s)")
    print("  === Natural Triggers of Brand-New task-8701 Winners ===")
    for k in ("DN::DNge035", "DN::DNpe050", "DN::DNge037", "DN::DNge178", "DN::DNge024", "DN::DNge080", "DN::DNp06", "DN::DNp70"):
        if k in cards:
            c = cards[k]
            print(f"    {k:12s} | TOP_EXC: {[(x['source'], x['hop1_per_neuron'], x['hop2_per_neuron']) for x in c['top_5_exc_triggers'][:3]]} | TOP_INH: {[(x['source'], x['hop2_per_neuron']) for x in c['top_3_inh_suppressors'][:2]]}")
    print("  === Linear 2-Hop vs Live Nonlinear COBA Check ===")
    if lin_vs_nl.get("available"):
        for k, v in lin_vs_nl["comparisons"].items():
            print(f"    {k:36s}: rho={v['spearman_rho']:+.3f} (p={v['spearman_p']:.3g}), r={v['pearson_r']:+.3f}")


if __name__ == "__main__":
    main()
