"""Build verified FlyWire v630 Mushroom Body (MB) sub-circuit map for Phase 3.

Uses real downloaded annotations from Schlegel et al. (2024):
    data/flywire/Supplemental_file1_neuron_annotations.tsv
cross-referenced verbatim against:
    data/flywire/2023_03_23_completeness_630_final.csv
    data/flywire/2023_03_23_connectivity_630_final.parquet

Outputs:
    data/flywire/mb_circuit_v630.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _col_str(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].fillna("").astype(str) if col in df.columns else pd.Series("", index=df.index, dtype="object")


def _extract_edge_stats(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    cnt_arr: np.ndarray,
    src_indices: set[int],
    dst_indices: set[int],
    pre_in_src: np.ndarray,
    post_in_dst: np.ndarray,
) -> dict[str, Any]:
    mask = pre_in_src & post_in_dst
    sel_pre = pre_arr[mask]
    sel_post = post_arr[mask]
    sel_cnt = cnt_arr[mask]
    return {
        "n_edges": int(mask.sum()),
        "n_excitatory": int((sel_cnt > 0).sum()),
        "n_inhibitory": int((sel_cnt < 0).sum()),
        "total_abs_synapses": float(np.abs(sel_cnt).sum()) if sel_cnt.size else 0.0,
        "mean_abs_synapses": float(np.abs(sel_cnt).mean()) if sel_cnt.size else 0.0,
        "max_abs_synapses": float(np.abs(sel_cnt).max()) if sel_cnt.size else 0.0,
        "n_unique_pre": int(np.unique(sel_pre).size) if sel_pre.size else 0,
        "n_unique_post": int(np.unique(sel_post).size) if sel_post.size else 0,
        "n_src_pool": len(src_indices),
        "n_dst_pool": len(dst_indices),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data" / "flywire"
    tsv_path = data_dir / "Supplemental_file1_neuron_annotations.tsv"
    comp_path = data_dir / "2023_03_23_completeness_630_final.csv"
    con_path = data_dir / "2023_03_23_connectivity_630_final.parquet"

    for p in (tsv_path, comp_path, con_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    print("[INFO] Loading FlyWire annotations and v630 tables ...")
    df_ann = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    df_comp = pd.read_csv(comp_path, index_col=0)
    df_con = pd.read_parquet(con_path)

    comp_ids = df_comp.index.astype(np.int64).to_numpy()
    n_neurons = len(comp_ids)
    id2idx = {int(r): i for i, r in enumerate(comp_ids)}

    sc = _col_str(df_ann, "super_class")
    cc = _col_str(df_ann, "cell_class")
    ct = _col_str(df_ann, "cell_type")
    ht = _col_str(df_ann, "hemibrain_type")

    is_dan = cc == "DAN"
    group_masks: dict[str, pd.Series] = {
        "pam_dan": is_dan & (ct.str.startswith("PAM") | ht.str.startswith("PAM")),
        "ppl1_dan": is_dan & (ct.str.startswith("PPL1") | ht.str.startswith("PPL1")),
        "other_mb_dan": is_dan & ~(ct.str.startswith(("PAM", "PPL1")) | ht.str.startswith(("PAM", "PPL1"))),
        "kenyon_cell": cc == "Kenyon_Cell",
        "mbon": cc == "MBON",
        "olfactory_pn": cc == "ALPN",
        "olfactory_orn": (sc == "sensory") & (cc == "olfactory"),
        "visual_projection": sc == "visual_projection",
    }

    groups_out: dict[str, dict[str, Any]] = {}
    node_masks: dict[str, np.ndarray] = {}
    node_sets: dict[str, set[int]] = {}

    print("\n=== Verified FlyWire v630 Mushroom Body & Sensory Groups ===")
    for gname, mask in group_masks.items():
        rids = df_ann.loc[mask, "root_id"].dropna().astype(np.int64).unique().tolist()
        matched_rids = [int(r) for r in rids if int(r) in id2idx]
        matched_idxs = sorted(id2idx[r] for r in matched_rids)
        pct = 100.0 * len(matched_rids) / len(rids) if rids else 0.0
        print(f"  - {gname:18s}: {len(matched_idxs):5,} / {len(rids):5,} ({pct:5.1f}%)")

        # Breakdown by top cell_type for PAM/PPL1/MBON/KC sanity inspection
        sub_types = (
            df_ann.loc[mask & df_ann["root_id"].isin(matched_rids), "cell_type"]
            .fillna("(unlabeled)")
            .value_counts()
            .head(15)
            .to_dict()
        )
        groups_out[gname] = {
            "total_annotated_v783": len(rids),
            "matched_v630": len(matched_idxs),
            "match_pct": float(pct),
            "top_cell_types": {str(k): int(v) for k, v in sub_types.items()},
            "root_ids": matched_rids,
            "indices": matched_idxs,
        }
        arr_m = np.zeros(n_neurons, dtype=bool)
        if matched_idxs:
            arr_m[np.array(matched_idxs, dtype=np.int32)] = True
        node_masks[gname] = arr_m
        node_sets[gname] = set(matched_idxs)

    # Extract directed edge statistics from real v630 connectivity
    pre_arr = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_arr = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_arr = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    pathway_specs = [
        ("kc_to_mbon", "kenyon_cell", "mbon"),
        ("alpn_to_kc", "olfactory_pn", "kenyon_cell"),
        ("vpn_to_kc", "visual_projection", "kenyon_cell"),
        ("orn_to_alpn", "olfactory_orn", "olfactory_pn"),
        ("pam_to_kc", "pam_dan", "kenyon_cell"),
        ("pam_to_mbon", "pam_dan", "mbon"),
        ("ppl1_to_kc", "ppl1_dan", "kenyon_cell"),
        ("ppl1_to_mbon", "ppl1_dan", "mbon"),
    ]

    pathways_out: dict[str, dict[str, Any]] = {}
    print("\n=== Verified FlyWire v630 Mushroom Body Directed Pathways ===")
    for pname, src, dst in pathway_specs:
        st = _extract_edge_stats(
            pre_arr,
            post_arr,
            cnt_arr,
            node_sets[src],
            node_sets[dst],
            node_masks[src][pre_arr],
            node_masks[dst][post_arr],
        )
        pathways_out[pname] = st
        print(
            f"  - {pname:14s}: {st['n_edges']:7,} edges "
            f"(exc={st['n_excitatory']:6,}, inh={st['n_inhibitory']:6,}, "
            f"sum|syn|={st['total_abs_synapses']:10,.0f}, "
            f"pre={st['n_unique_pre']:4,}, post={st['n_unique_post']:4,})"
        )

    out_path = data_dir / "mb_circuit_v630.json"
    payload = {
        "materialization": "v630",
        "synthetic": False,
        "annotation_source": str(tsv_path.name),
        "completeness_source": str(comp_path.name),
        "connectivity_source": str(con_path.name),
        "n_neurons_v630": int(n_neurons),
        "groups": groups_out,
        "pathways": pathways_out,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved verified MB circuit map: {out_path}")


if __name__ == "__main__":
    main()
