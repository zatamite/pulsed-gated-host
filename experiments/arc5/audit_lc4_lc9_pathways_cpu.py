"""Arc 5 Pure-CPU Pathway Trace: Why LC4 Fires Strongly While LC9/LC31a->DNp09 Stays Quiet.

Runs 100% locally on PC CPU (zero GPU VRAM usage) while RTX executes Stage 3b.
Traces:
  1. Top presynaptic cell types (signed, with NT label) into left-eye LPLC2, LC4, LC6, LC9, LC31a.
  2. 2-hop excitatory paths from left-eye L2/L3 -> intermediate cell types -> {LPLC2, LC4, LC6, LC9, LC31a}.
  3. Direct synapse counts onto left DNp01 (GF) and DNp09 (Freeze) from each VPN.

Saves:
  - results/arc5/audit_lc4_lc9_pathways_cpu.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "flywire"
AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"
OUT_JSON = REPO_ROOT / "results" / "arc5" / "audit_lc4_lc9_pathways_cpu.json"

VPNS = ["LPLC2", "LC4", "LC6", "LC9", "LC31a"]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Arc 5 Pure-CPU Pathway Trace: L2/L3 -> {LPLC2, LC4, LC6, LC9, LC31a} ===")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    inv = audit["v783_inventory"]

    df_comp = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(
        DATA_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "side", "top_nt"],
        low_memory=False,
    )
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    con = pd.read_parquet(DATA_DIR / "Connectivity_783.parquet")
    pre = con["Presynaptic_Index"].to_numpy(np.int32)
    post = con["Postsynaptic_Index"].to_numpy(np.int32)
    raw_cnt = con["Excitatory x Connectivity"].to_numpy(np.float32)
    ent = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre], dtype=object)
    signed_cnt = np.where(((ent == "gaba") | (ent == "glutamate") | (ent == "histamine")) & (raw_cnt > 0), -np.abs(raw_cnt), raw_cnt)

    # 1. Direct signed inputs into each left-eye VPN
    vpn_inputs: dict[str, Any] = {}
    vpn_sets: dict[str, list[int]] = {}
    for vn in VPNS:
        v_idx = list(inv[vn]["left_idx"])
        vpn_sets[vn] = v_idx
        m = np.isin(post, np.array(v_idx, dtype=np.int32))
        df_v = pd.DataFrame({
            "pre_ct": [id_to_ct.get(idx_to_rid[int(i)], "?") for i in pre[m]],
            "pre_nt": ent[m],
            "syn_signed": signed_cnt[m],
        })
        agg = df_v.groupby(["pre_ct", "pre_nt"]).agg(
            edges=("syn_signed", "count"),
            total_signed=("syn_signed", "sum"),
        ).reset_index()
        agg["syn_per_vpn"] = agg["total_signed"] / max(len(v_idx), 1)
        agg = agg.reindex(agg["total_signed"].abs().sort_values(ascending=False).index)
        top12 = agg.head(12).to_dict(orient="records")
        vpn_inputs[vn] = {"n_left_cells": len(v_idx), "top_12_inputs": top12}
        top_str = ", ".join(f"{r['pre_ct']}({r['syn_per_vpn']:+.1f})" for r in top12[:6])
        print(f"  {vn:6s} (n={len(v_idx):3d}) <- {top_str}")

    # 2. Excitatory 2-hop pathways: L2/L3 (left) -> intermediate X (ACh) -> VPN (left)
    l2_set = np.array([i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r) == "L2" and id_to_side.get(r) == "left"], dtype=np.int32)
    l3_set = np.array([i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r) == "L3" and id_to_side.get(r) == "left"], dtype=np.int32)

    m_l2 = np.isin(pre, l2_set) & (signed_cnt > 0)
    m_l3 = np.isin(pre, l3_set) & (signed_cnt > 0)
    df_l2 = pd.DataFrame({"mid_idx": post[m_l2], "w_l2": signed_cnt[m_l2]}).groupby("mid_idx")["w_l2"].sum()
    df_l3 = pd.DataFrame({"mid_idx": post[m_l3], "w_l3": signed_cnt[m_l3]}).groupby("mid_idx")["w_l3"].sum()
    l2_map = df_l2.to_dict()
    l3_map = df_l3.to_dict()

    two_hop: dict[str, Any] = {}
    print("\n  [2-Hop Excitatory L2/L3 -> X -> VPN_L (per VPN cell)]")
    for vn in VPNS:
        v_idx = np.array(vpn_sets[vn], dtype=np.int32)
        m = np.isin(post, v_idx) & (signed_cnt > 0)
        # Keep intermediates that receive direct L2 or L3 excitatory input
        rows = []
        for pr, po, w in zip(pre[m], post[m], signed_cnt[m]):
            pr_i = int(pr)
            wl2 = l2_map.get(pr_i, 0.0)
            wl3 = l3_map.get(pr_i, 0.0)
            if wl2 > 0.0 or wl3 > 0.0:
                rows.append((id_to_ct.get(idx_to_rid[pr_i], "?"), float(w), float(wl2), float(wl3)))
        if not rows:
            two_hop[vn] = {"total_2hop_exc_syn_per_vpn": 0.0, "top_intermediates": []}
            print(f"    {vn:6s}: 0 direct L2/L3->X->VPN_L excitatory synapses")
            continue
        df_2 = pd.DataFrame(rows, columns=["mid_ct", "w_mid_to_vpn", "l2_to_mid", "l3_to_mid"])
        df_2["from_l2_share"] = df_2["l2_to_mid"] / (df_2["l2_to_mid"] + df_2["l3_to_mid"])
        agg2 = df_2.groupby("mid_ct").agg(
            w_mid_to_vpn=("w_mid_to_vpn", "sum"),
            mean_l2_share=("from_l2_share", "mean"),
        ).reset_index()
        agg2["syn_per_vpn"] = agg2["w_mid_to_vpn"] / max(len(v_idx), 1)
        agg2 = agg2.sort_values("syn_per_vpn", ascending=False)
        tot_per_vpn = float(agg2["syn_per_vpn"].sum())
        top8 = agg2.head(8).to_dict(orient="records")
        two_hop[vn] = {"total_2hop_exc_syn_per_vpn": tot_per_vpn, "top_intermediates": top8}
        t_str = ", ".join(f"{r['mid_ct']}({r['syn_per_vpn']:.1f}, L2={100*r['mean_l2_share']:.0f}%)" for r in top8[:5])
        print(f"    {vn:6s}: total={tot_per_vpn:6.1f} syn/cell | {t_str}")

    out = {
        "experiment": "audit_lc4_lc9_pathways_cpu",
        "connectome": "flywire_v783_minw1",
        "device": "cpu_local_only",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "direct_inputs_per_vpn_left": vpn_inputs,
        "two_hop_exc_l2_l3_to_vpn_left": two_hop,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} in {out['wall_sec']:.1f} s")


if __name__ == "__main__":
    main()
