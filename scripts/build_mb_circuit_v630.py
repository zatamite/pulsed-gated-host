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

import argparse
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


def _build_ranked_afferents(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    cnt_arr: np.ndarray,
    src_mask: np.ndarray,
    kc_mask: np.ndarray,
    comp_ids: np.ndarray,
    ann_by_rid: dict[int, dict[str, str]],
) -> dict[str, Any]:
    mask = src_mask[pre_arr] & kc_mask[post_arr]
    sel_pre = pre_arr[mask]
    sel_cnt = np.abs(cnt_arr[mask])
    df_tmp = pd.DataFrame({"idx": sel_pre, "abs_syn": sel_cnt})
    agg = (
        df_tmp.groupby("idx", as_index=False)
        .agg(kc_edges=("abs_syn", "count"), kc_syn_sum=("abs_syn", "sum"))
        .sort_values(["kc_syn_sum", "kc_edges", "idx"], ascending=[False, False, True])
    )
    ranked: list[dict[str, Any]] = []
    for row in agg.itertuples(index=False):
        idx = int(row.idx)
        rid = int(comp_ids[idx])
        meta = ann_by_rid.get(rid, {})
        ranked.append({
            "idx": idx,
            "root_id": rid,
            "cell_type": meta.get("cell_type", ""),
            "hemibrain_type": meta.get("hemibrain_type", ""),
            "side": meta.get("side", ""),
            "kc_edges": int(row.kc_edges),
            "kc_syn_sum": float(row.kc_syn_sum),
        })
    return {
        "n_presynaptic": len(ranked),
        "indices": [r["idx"] for r in ranked],
        "ranked": ranked,
    }


def _build_mbon_compartment_lock(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    cnt_arr: np.ndarray,
    mbon_indices: list[int],
    pam_mask: np.ndarray,
    ppl1_mask: np.ndarray,
    comp_ids: np.ndarray,
    ann_by_rid: dict[int, dict[str, str]],
    dom_thresh: float = 0.70,
) -> dict[str, Any]:
    mbon_set = set(mbon_indices)
    mbon_mask = np.zeros(len(comp_ids), dtype=bool)
    mbon_mask[np.array(mbon_indices, dtype=np.int32)] = True

    pam_in = np.zeros(len(comp_ids), dtype=np.float64)
    ppl1_in = np.zeros(len(comp_ids), dtype=np.float64)

    pm = pam_mask[pre_arr] & mbon_mask[post_arr]
    if pm.any():
        np.add.at(pam_in, post_arr[pm], np.abs(cnt_arr[pm]))
    lm = ppl1_mask[pre_arr] & mbon_mask[post_arr]
    if lm.any():
        np.add.at(ppl1_in, post_arr[lm], np.abs(cnt_arr[lm]))

    buckets: dict[str, list[int]] = {
        "pam_dominant": [],
        "ppl1_dominant": [],
        "balanced_dual": [],
        "unmod": [],
    }
    records: list[dict[str, Any]] = []
    for idx in sorted(mbon_set):
        rid = int(comp_ids[idx])
        meta = ann_by_rid.get(rid, {})
        ps = float(pam_in[idx])
        ls = float(ppl1_in[idx])
        tot = ps + ls
        if tot <= 0.0:
            cls = "unmod"
            pam_frac = 0.0
        else:
            pam_frac = ps / tot
            if pam_frac >= dom_thresh:
                cls = "pam_dominant"
            elif pam_frac <= (1.0 - dom_thresh):
                cls = "ppl1_dominant"
            else:
                cls = "balanced_dual"
        dom_ratio = (ps + 1.0) / (ls + 1.0)
        buckets[cls].append(idx)
        records.append({
            "idx": idx,
            "root_id": rid,
            "cell_type": meta.get("cell_type", ""),
            "hemibrain_type": meta.get("hemibrain_type", ""),
            "side": meta.get("side", ""),
            "top_nt": meta.get("top_nt", ""),
            "pam_syn": ps,
            "ppl1_syn": ls,
            "total_dan_syn": tot,
            "pam_fraction": float(pam_frac),
            "dominance_ratio_pam_over_ppl1": float(dom_ratio),
            "compartment_class": cls,
        })

    return {
        "classification_rule": (
            f"unmod: pam+ppl1==0; pam_dominant: pam/(pam+ppl1) >= {dom_thresh:.2f}; "
            f"ppl1_dominant: pam/(pam+ppl1) <= {1.0 - dom_thresh:.2f}; balanced_dual: otherwise"
        ),
        "counts": {k: len(v) for k, v in buckets.items()},
        "indices_by_class": buckets,
        "mbons": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified FlyWire Mushroom Body circuit map")
    ap.add_argument("--version", type=str, default="630", choices=["630", "783", "v630", "v783"], help="FlyWire materialization")
    args = ap.parse_args()
    ver = args.version.lstrip("v")

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data" / "flywire"
    tsv_path = data_dir / "Supplemental_file1_neuron_annotations.tsv"
    if ver == "630":
        comp_path = data_dir / "2023_03_23_completeness_630_final.csv"
        con_path = data_dir / "2023_03_23_connectivity_630_final.parquet"
    else:
        comp_path = data_dir / "Completeness_783.csv"
        con_path = data_dir / "Connectivity_783.parquet"

    for p in (tsv_path, comp_path, con_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    print(f"[INFO] Loading FlyWire annotations and v{ver} tables ...")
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
    is_apl = (ct.str.upper() == "APL") | (ht.str.upper() == "APL")
    group_masks: dict[str, pd.Series] = {
        "pam_dan": is_dan & (ct.str.startswith("PAM") | ht.str.startswith("PAM")),
        "ppl1_dan": is_dan & (ct.str.startswith("PPL1") | ht.str.startswith("PPL1")),
        "other_mb_dan": is_dan & ~(ct.str.startswith(("PAM", "PPL1")) | ht.str.startswith(("PAM", "PPL1"))),
        "kenyon_cell": cc == "Kenyon_Cell",
        "mbon": cc == "MBON",
        "olfactory_pn": cc == "ALPN",
        "olfactory_orn": (sc == "sensory") & (cc == "olfactory"),
        "visual_projection": sc == "visual_projection",
        "apl": is_apl,
    }

    groups_out: dict[str, dict[str, Any]] = {}
    node_masks: dict[str, np.ndarray] = {}
    node_sets: dict[str, set[int]] = {}

    print(f"\n=== Verified FlyWire v{ver} Mushroom Body & Sensory Groups ===")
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
        ("kc_to_apl", "kenyon_cell", "apl"),
        ("apl_to_kc", "apl", "kenyon_cell"),
        ("kc_to_kc", "kenyon_cell", "kenyon_cell"),
        ("alpn_to_kc", "olfactory_pn", "kenyon_cell"),
        ("vpn_to_kc", "visual_projection", "kenyon_cell"),
        ("orn_to_alpn", "olfactory_orn", "olfactory_pn"),
        ("pam_to_kc", "pam_dan", "kenyon_cell"),
        ("pam_to_mbon", "pam_dan", "mbon"),
        ("ppl1_to_kc", "ppl1_dan", "kenyon_cell"),
        ("ppl1_to_mbon", "ppl1_dan", "mbon"),
    ]

    pathways_out: dict[str, dict[str, Any]] = {}
    print(f"\n=== Verified FlyWire v{ver} Mushroom Body Directed Pathways ===")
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

    # Build annotation lookup table by root_id for enrichment
    ann_by_rid: dict[int, dict[str, str]] = {}
    for row in df_ann.itertuples(index=False):
        rid = getattr(row, "root_id", None)
        if pd.isna(rid):
            continue
        ann_by_rid[int(rid)] = {
            "cell_type": "" if pd.isna(getattr(row, "cell_type", None)) else str(getattr(row, "cell_type", "")),
            "hemibrain_type": "" if pd.isna(getattr(row, "hemibrain_type", None)) else str(getattr(row, "hemibrain_type", "")),
            "side": "" if pd.isna(getattr(row, "side", None)) else str(getattr(row, "side", "")),
            "top_nt": "" if pd.isna(getattr(row, "top_nt", None)) else str(getattr(row, "top_nt", "")),
        }

    # Ranked presynaptic MB afferents (visual & olfactory -> Kenyon Cells)
    vpn_to_kc_aff = _build_ranked_afferents(
        pre_arr, post_arr, cnt_arr,
        node_masks["visual_projection"], node_masks["kenyon_cell"],
        comp_ids, ann_by_rid,
    )
    alpn_to_kc_aff = _build_ranked_afferents(
        pre_arr, post_arr, cnt_arr,
        node_masks["olfactory_pn"], node_masks["kenyon_cell"],
        comp_ids, ann_by_rid,
    )

    # MBON compartment receptor-lock map (PAM vs PPL1 incoming synapses)
    mbon_lock = _build_mbon_compartment_lock(
        pre_arr, post_arr, cnt_arr,
        groups_out["mbon"]["indices"],
        node_masks["pam_dan"], node_masks["ppl1_dan"],
        comp_ids, ann_by_rid,
        dom_thresh=0.70,
    )

    print("\n=== Ranked MB Afferents (Direct -> Kenyon Cells) ===")
    print(f"  - vpn_to_kc presynaptic : {vpn_to_kc_aff['n_presynaptic']} neurons "
          f"(top={vpn_to_kc_aff['ranked'][0]['cell_type'] or vpn_to_kc_aff['ranked'][0]['root_id']}, "
          f"{vpn_to_kc_aff['ranked'][0]['kc_syn_sum']:.0f} syn)")
    print(f"  - alpn_to_kc presynaptic: {alpn_to_kc_aff['n_presynaptic']} neurons "
          f"(top={alpn_to_kc_aff['ranked'][0]['cell_type'] or alpn_to_kc_aff['ranked'][0]['root_id']}, "
          f"{alpn_to_kc_aff['ranked'][0]['kc_syn_sum']:.0f} syn)")

    # Explicit APL_L / APL_R side-tagged entries
    apl_by_side: dict[str, dict[str, Any]] = {}
    for idx in groups_out["apl"]["indices"]:
        rid = int(comp_ids[idx])
        meta = ann_by_rid.get(rid, {})
        side = meta.get("side", "unknown").lower() or "unknown"
        apl_by_side[f"apl_{side}"] = {
            "idx": int(idx),
            "root_id": rid,
            "side": side,
            "top_nt": meta.get("top_nt", ""),
        }
    print(f"\n=== Explicit APL Neurons (v{ver}) ===")
    print(f"  {apl_by_side}")

    print(f"\n=== MBON Compartment Receptor-Lock Map (PAM vs PPL1, {len(groups_out['mbon']['indices'])} MBONs) ===")
    for cls, cnt in mbon_lock["counts"].items():
        print(f"  - {cls:15s}: {cnt:2d} MBONs")
    top_pam = sorted(
        [m for m in mbon_lock["mbons"] if m["compartment_class"] == "pam_dominant"],
        key=lambda x: -x["pam_syn"],
    )[:8]
    top_ppl1 = sorted(
        [m for m in mbon_lock["mbons"] if m["compartment_class"] == "ppl1_dominant"],
        key=lambda x: -x["ppl1_syn"],
    )[:8]
    print("  Top PAM-dominant MBONs :", [(m["cell_type"] or m["hemibrain_type"] or str(m["idx"]), m["side"], int(m["pam_syn"]), int(m["ppl1_syn"])) for m in top_pam])
    print("  Top PPL1-dominant MBONs:", [(m["cell_type"] or m["hemibrain_type"] or str(m["idx"]), m["side"], int(m["pam_syn"]), int(m["ppl1_syn"])) for m in top_ppl1])

    # Static bimodal anatomy counts (zero simulation time, for v3.1 prep)
    alpn_kc_mask = node_masks["olfactory_pn"][pre_arr] & node_masks["kenyon_cell"][post_arr]
    vpn_kc_mask = node_masks["visual_projection"][pre_arr] & node_masks["kenyon_cell"][post_arr]
    kcs_from_alpn = set(int(x) for x in np.unique(post_arr[alpn_kc_mask]).tolist())
    kcs_from_vpn = set(int(x) for x in np.unique(post_arr[vpn_kc_mask]).tolist())
    kcs_both = sorted(kcs_from_alpn & kcs_from_vpn)

    kc_olf_mask = np.zeros(n_neurons, dtype=bool)
    kc_vis_mask = np.zeros(n_neurons, dtype=bool)
    if kcs_from_alpn:
        kc_olf_mask[np.array(sorted(kcs_from_alpn), dtype=np.int32)] = True
    if kcs_from_vpn:
        kc_vis_mask[np.array(sorted(kcs_from_vpn), dtype=np.int32)] = True

    mbons_from_olf_kc = set(int(x) for x in np.unique(post_arr[kc_olf_mask[pre_arr] & node_masks["mbon"][post_arr]]).tolist())
    mbons_from_vis_kc = set(int(x) for x in np.unique(post_arr[kc_vis_mask[pre_arr] & node_masks["mbon"][post_arr]]).tolist())
    mbons_both = sorted(mbons_from_olf_kc & mbons_from_vis_kc)
    mbons_both_set = set(mbons_both)
    mbons_both_by_class = {
        cls: sum(1 for i in idxs if i in mbons_both_set)
        for cls, idxs in mbon_lock["indices_by_class"].items()
    }
    static_bimodal_anatomy = {
        "n_kcs_total": len(groups_out["kenyon_cell"]["indices"]),
        "n_kcs_from_alpn": len(kcs_from_alpn),
        "n_kcs_from_vpn": len(kcs_from_vpn),
        "n_kcs_from_both_alpn_and_vpn": len(kcs_both),
        "kcs_from_both_indices": kcs_both,
        "n_mbons_total": len(groups_out["mbon"]["indices"]),
        "n_mbons_from_olf_kcs": len(mbons_from_olf_kc),
        "n_mbons_from_vis_kcs": len(mbons_from_vis_kc),
        "n_mbons_from_both_olf_and_vis_kcs": len(mbons_both),
        "mbons_from_both_by_compartment": mbons_both_by_class,
        "mbons_from_both_indices": mbons_both,
    }
    print(f"\n=== Static Bimodal Anatomy (v{ver}, for v3.1 prep) ===")
    print(f"  - KCs from ALPN={len(kcs_from_alpn):,}, VPN={len(kcs_from_vpn):,}, BOTH={len(kcs_both):,} / {len(groups_out['kenyon_cell']['indices']):,}")
    print(f"  - MBONs from olf-KCs={len(mbons_from_olf_kc)}, vis-KCs={len(mbons_from_vis_kc)}, BOTH={len(mbons_both)} / {len(groups_out['mbon']['indices'])} "
          f"(by lock: {mbons_both_by_class})")

    out_path = data_dir / f"mb_circuit_v{ver}.json"
    payload = {
        "materialization": f"v{ver}",
        "synthetic": False,
        "annotation_source": str(tsv_path.name),
        "completeness_source": str(comp_path.name),
        "connectivity_source": str(con_path.name),
        f"n_neurons_v{ver}": int(n_neurons),
        "n_neurons": int(n_neurons),
        "apl_by_side": apl_by_side,
        "groups": groups_out,
        "pathways": pathways_out,
        "mb_afferents": {
            "vpn_to_kc": vpn_to_kc_aff,
            "alpn_to_kc": alpn_to_kc_aff,
        },
        "mbon_compartment_lock": mbon_lock,
        "static_bimodal_anatomy": static_bimodal_anatomy,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved verified MB circuit map: {out_path}")


if __name__ == "__main__":
    main()
