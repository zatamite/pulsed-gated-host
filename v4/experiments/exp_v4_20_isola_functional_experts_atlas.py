"""Volume 4 Track 2a (V4.9a): Isola 'Neural Thickets' & Functional Experts Atlas.

Pure CPU mathematical analysis of our A100 n=8 533-node atlas + n=4 30x30 (435-pair) matrix.
Zero GPU needed, zero edits to frozen Volumes 1-3.

Measures:
  1. Effective Dimensionality / Participation Ratio (k_eff) & SVD spectrum of 533 x 12 DN space
  2. Functional Expert Clusters (Ward hierarchical clustering across significant active nodes)
  3. Nonlinear Synergy & Winner-Take-All Suppression Map across all 435 pairs
  4. Bio-RandOpt / Neural Thicket Reachability (5,000 random 2-node coalitions)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from cx_utils import save_json_finite

ATLAS_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_471dn_atlas.json"
PAIRS_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_30x30_pairs.json"
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_20_isola_functional_experts_atlas.json"

CORE_METRICS = [
    "walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "GF", "TTMn",
    "MN9", "DNa02_RL", "LR_leg_turn_hz", "wing_steering_MNs", "vPR6", "dPR1", "MDN",
]


def _single_mean(atlas_conds: dict[str, Any], name: str, metric: str, base_means: dict[str, Any]) -> float:
    for key in (f"MOD::{name}", f"DN::{name}", name):
        if key in atlas_conds:
            return float(atlas_conds[key]["means"].get(metric, 0.0))
    return float(base_means.get(metric, 0.0))


def main() -> None:
    t0 = time.perf_counter()
    atlas = json.loads(ATLAS_JSON.read_text(encoding="utf-8"))
    pairs_doc = json.loads(PAIRS_JSON.read_text(encoding="utf-8"))
    conds = atlas["conditions"]
    base = atlas["baseline_means"]

    names = sorted(conds.keys())
    X_raw = np.zeros((len(names), len(CORE_METRICS)), dtype=np.float64)
    active_mask = np.zeros(len(names), dtype=bool)
    min_p_arr = np.ones(len(names), dtype=np.float64)

    for i, nm in enumerate(names):
        m = conds[nm]["means"]
        w = conds[nm].get("welch_vs_baseline", {})
        best_p = 1.0
        for j, mk in enumerate(CORE_METRICS):
            X_raw[i, j] = float(m.get(mk, 0.0)) - float(base.get(mk, 0.0))
            pk = float(w.get(mk, {}).get("p", 1.0)) if isinstance(w.get(mk), dict) else 1.0
            if pk < best_p:
                best_p = pk
        min_p_arr[i] = best_p
        if best_p < 0.01 and np.linalg.norm(X_raw[i]) > 1e-6:
            active_mask[i] = True

    # Standardized delta matrix (zero-mean/unit-std columns using active nodes)
    col_sd = np.maximum(X_raw.std(axis=0), 1e-6)
    Z = X_raw / col_sd
    Z_act = Z[active_mask]
    act_names = [names[i] for i in range(len(names)) if active_mask[i]]

    # 1. SVD Spectrum & Participation Ratio (Effective Dimensionality)
    U, S, Vt = np.linalg.svd(Z_act, full_matrices=False)
    var = S * S
    var_frac = var / max(var.sum(), 1e-12)
    cum_var = np.cumsum(var_frac)
    k_eff = float((var.sum() ** 2) / max((var ** 2).sum(), 1e-12))

    # Top PC loadings (interpretable behavioral axes!)
    pcs = []
    for k in range(min(6, len(S))):
        load = [(CORE_METRICS[j], round(float(Vt[k, j]), 3)) for j in range(len(CORE_METRICS))]
        load.sort(key=lambda kv: -abs(kv[1]))
        pcs.append({
            "pc": k + 1,
            "var_pct": round(float(var_frac[k] * 100.0), 2),
            "cum_pct": round(float(cum_var[k] * 100.0), 2),
            "top_loadings": load[:4],
        })

    # 2. Functional Expert Clustering (Ward clustering on unit-normalized Z_act -> k=8 experts)
    norms = np.maximum(np.linalg.norm(Z_act, axis=1, keepdims=True), 1e-9)
    Z_unit = Z_act / norms
    n_clusters = 8
    link = linkage(pdist(Z_unit, metric="euclidean"), method="ward")
    labels = fcluster(link, t=n_clusters, criterion="maxclust")

    experts = []
    for cid in range(1, n_clusters + 1):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        centroid = Z_act[idx].mean(axis=0)
        dom_order = np.argsort(-np.abs(centroid))
        top_feats = [(CORE_METRICS[j], round(float(centroid[j]), 2)) for j in dom_order[:3]]
        # Rank exemplars by magnitude along dominant cluster direction
        c_unit = centroid / max(np.linalg.norm(centroid), 1e-9)
        scores = Z_act[idx] @ c_unit
        ord_e = idx[np.argsort(-scores)]
        ex_list = [
            {"node": act_names[i], "score": round(float(Z_act[i] @ c_unit), 2)}
            for i in ord_e[:6]
        ]
        # Clean human-readable label from strongest positive feature
        best_feat, best_val = top_feats[0]
        label = f"{best_feat}_{'UP' if best_val >= 0 else 'DOWN'}"
        experts.append({
            "cluster_id": int(cid),
            "label": label,
            "n_nodes": int(len(idx)),
            "top_features_z": top_feats,
            "exemplars": ex_list,
        })
    experts.sort(key=lambda e: -e["n_nodes"])

    # 3. Nonlinear Synergy & Conflict Map across all 435 pairs
    pair_dict = pairs_doc["pairs"]
    synergies = []
    conflicts = []
    dominant_single_expert = 0
    silent_cancel = 0
    mixed_blend = 0
    key_beh_metrics = ("GF", "TTMn", "MN9", "vPR6", "MDN", "T1_groom_ratio", "walk_stance_hz")

    for pkey, pdata in pair_dict.items():
        if "+" not in pkey:
            continue
        a, b = pkey.split("+", 1)
        # Measure largest positive synergy (pair - (A+B)) and largest suppression (pair - max(A,B))
        best_syn = None
        best_conf = None
        max_z = 0.0
        n_active_m = 0
        for mk in key_beh_metrics:
            if mk not in pdata:
                continue
            pv = float(pdata[mk]["pair"]) if isinstance(pdata[mk], dict) else float(pdata[mk])
            av = float(pdata[mk]["a"]) if isinstance(pdata[mk], dict) else _single_mean(conds, a, mk, base)
            bv = float(pdata[mk]["b"]) if isinstance(pdata[mk], dict) else _single_mean(conds, b, mk, base)
            base_m = float(base.get(mk, 0.0))
            da, db, dp = av - base_m, bv - base_m, pv - base_m
            syn_diff = dp - (da + db)
            conf_diff = dp - max(da, db)
            scale = max(1.0, abs(col_sd[CORE_METRICS.index(mk)]))
            z_syn = syn_diff / scale
            z_conf = conf_diff / scale
            if (dp / scale) > 1.0:
                n_active_m += 1
                max_z = max(max_z, dp / scale)
            if best_syn is None or z_syn > best_syn[0]:
                best_syn = (z_syn, mk, pv, av, bv, syn_diff)
            if best_conf is None or z_conf < best_conf[0]:
                best_conf = (z_conf, mk, pv, av, bv, conf_diff)

        if best_syn and best_syn[0] > 0.5:
            z, mk, pv, av, bv, sd = best_syn
            synergies.append({"pair": pkey, "metric": mk, "pair_val": round(pv, 2), "a": round(av, 2), "b": round(bv, 2), "synergy": round(sd, 2), "z": round(z, 3)})
        if best_conf and best_conf[0] < -0.5 and max(best_conf[3], best_conf[4]) > 2.0:
            z, mk, pv, av, bv, cd = best_conf
            conflicts.append({"pair": pkey, "metric": mk, "pair_val": round(pv, 2), "a": round(av, 2), "b": round(bv, 2), "suppression": round(cd, 2), "z": round(z, 3)})

        if max_z < 1.0:
            silent_cancel += 1
        elif n_active_m == 1:
            dominant_single_expert += 1
        else:
            mixed_blend += 1

    synergies.sort(key=lambda r: -r["z"])
    conflicts.sort(key=lambda r: r["z"])

    # 4. Bio-RandOpt / Neural Thicket Reachability (5,000 random pair draws over 435 pairs)
    rng = np.random.default_rng(42020)
    pair_keys = list(pair_dict.keys())
    draws = rng.integers(0, len(pair_keys), size=5000)
    # Count how often random pair reaches each of 7 core outputs strongly (> 1 std)
    reach = {mk: 0 for mk in key_beh_metrics}
    any_active = 0
    for di in draws:
        pd_i = pair_dict[pair_keys[int(di)]]
        hit = False
        for mk in key_beh_metrics:
            if mk not in pd_i:
                continue
            pv = float(pd_i[mk]["pair"]) if isinstance(pd_i[mk], dict) else float(pd_i[mk])
            dp = pv - float(base.get(mk, 0.0))
            if dp > max(1.0, col_sd[CORE_METRICS.index(mk)]):
                reach[mk] += 1
                hit = True
        if hit:
            any_active += 1

    out = {
        "experiment": "exp_v4_20_isola_functional_experts_atlas",
        "milestone": "V4.9a",
        "source_atlas": ATLAS_JSON.name,
        "source_pairs": PAIRS_JSON.name,
        "n_total_nodes": int(len(names)),
        "n_sig_active_nodes_p01": int(active_mask.sum()),
        "metrics_12": CORE_METRICS,
        "dimensionality": {
            "effective_rank_k_eff": round(k_eff, 3),
            "n_pcs_for_80pct": int(np.searchsorted(cum_var, 0.80) + 1),
            "n_pcs_for_90pct": int(np.searchsorted(cum_var, 0.90) + 1),
            "pcs": pcs,
        },
        "functional_experts": experts,
        "pairwise_nonlinear_summary": {
            "n_pairs": int(len(pair_dict)),
            "n_dominant_single_expert": int(dominant_single_expert),
            "n_mixed_blend": int(mixed_blend),
            "n_silent_or_weak": int(silent_cancel),
            "top_15_synergies": synergies[:15],
            "top_15_conflicts": conflicts[:15],
        },
        "bio_randopt_reachability_5000": {
            "pct_reaching_any_strong_behavior": round(100.0 * any_active / 5000.0, 2),
            "per_behavior_pct": {k: round(100.0 * v / 5000.0, 2) for k, v in reach.items()},
        },
        "wall_sec": round(time.perf_counter() - t0, 3),
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V4.20] Active nodes: {active_mask.sum()}/{len(names)} | k_eff={k_eff:.2f} / 12 | 80% var={out['dimensionality']['n_pcs_for_80pct']} PCs")
    print(f"[V4.20] Pair outcomes: single={dominant_single_expert}, mixed={mixed_blend}, silent/weak={silent_cancel}")
    print("[V4.20] Top experts:", [(e["label"], e["n_nodes"], e["exemplars"][0]["node"]) for e in experts[:6]])
    print(f"[V4.20] Top synergy: {synergies[0] if synergies else None}")
    print(f"[V4.20] Top conflict: {conflicts[0] if conflicts else None}")
    print(f"Saved {OUT_JSON} in {out['wall_sec']}s")


if __name__ == "__main__":
    main()
