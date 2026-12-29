"""Arc 5 Stage 0 (Gate G_5_0, CPU-only): Optic-Lobe Foundation Audit & Retinotopic Column Map.

Audits FlyWire v783 (primary, min_w=1 intact) and MaleCNS v1.0 (optic coverage + assignedOlHex1/2):
  1. Exact neuron counts, sides, and top_nt for R/L/Mi/Tm/CT1/T4/T5/VPN/DN looming circuits.
  2. `< 5` synapse ("tiny hairs") edge & synapse fraction across optic-lobe pathways.
  3. Direct chemical input atlas onto DNp01 (GF), DNp09 (Freeze), DNp06, DNp04, DNp02, DNp11, DNa02.
  4. Left-eye 2D PCA retinotopic coordinates (u, v) normalized to [-1, +1] for L2, L3, and T5a-d
     from real 3D EM pos_x/y/z, verifying spatial alignment between T5(u,v) and mean presynaptic
     L2/L3 -> Tm -> T5 input column (u,v), and computing each T5 subtype's anatomical
     preferred-direction vector directly from (Tm1/2/4_COM - Tm9_COM) and (CT1_COM) offsets.

Saves: results/arc5/audit_optic_lobe_foundation.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FW_DIR = REPO_ROOT / "data" / "flywire"
MC_DIR = REPO_ROOT / "data" / "malecns_v1"
OUT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"

OPTIC_TYPES = [
    "R1-6", "R7", "R8", "L1", "L2", "L3",
    "Mi1", "Mi4", "Mi9", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "CT1",
    "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
    "LPLC2", "LC4", "LC6", "LC9", "LC16", "LC31a", "LC31b",
    "DNp01", "DNp02", "DNp04", "DNp06", "DNp09", "DNp11", "DNa02", "MDN",
]


def _pca_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (center, components[2,3], projected[M,2])."""
    c = pts.mean(axis=0)
    xc = pts - c
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    comps = vt[:2]
    return c, comps, xc @ comps.T


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    print("[1/3] Loading FlyWire v783 annotations & connectivity ...")
    ann = pd.read_csv(
        FW_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "super_class", "side", "top_nt", "pos_x", "pos_y", "pos_z"],
        low_memory=False,
    )
    comp = pd.read_csv(FW_DIR / "Completeness_783.csv", index_col=0)
    idx_to_rid = comp.index.astype(str).tolist()
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
    N = len(idx_to_rid)

    ann["rid"] = ann["root_id"].astype(str)
    ann = ann[ann["rid"].isin(rid_to_idx)].copy()
    ann["idx"] = ann["rid"].map(rid_to_idx).astype(np.int32)
    idx_to_ct = dict(zip(ann["idx"], ann["cell_type"].fillna("").astype(str)))
    idx_to_side = dict(zip(ann["idx"], ann["side"].fillna("").astype(str)))
    idx_to_nt = dict(zip(ann["idx"], ann["top_nt"].fillna("").astype(str).str.lower()))

    pos_xyz = np.zeros((N, 3), dtype=np.float64)
    has_pos = np.zeros(N, dtype=bool)
    for idx, px, py, pz in zip(ann["idx"], ann["pos_x"], ann["pos_y"], ann["pos_z"]):
        if np.isfinite(px) and np.isfinite(py) and np.isfinite(pz):
            pos_xyz[int(idx)] = (float(px), float(py), float(pz))
            has_pos[int(idx)] = True

    con = pd.read_parquet(FW_DIR / "Connectivity_783.parquet")
    pre = con["Presynaptic_Index"].to_numpy(np.int32)
    post = con["Postsynaptic_Index"].to_numpy(np.int32)
    cnt = con["Excitatory x Connectivity"].to_numpy(np.float32)
    abs_w = np.abs(cnt)
    ent = np.array([idx_to_nt.get(int(i), "") for i in pre], dtype=object)
    cnt_s = np.where(((ent == "gaba") | (ent == "glutamate") | (ent == "histamine")) & (cnt > 0), -np.abs(cnt), cnt)

    def _idxs(ct_name: str, side: str | None = None) -> list[int]:
        return sorted(int(i) for i, c in idx_to_ct.items() if c == ct_name and (side is None or idx_to_side.get(i) == side))

    # 1. v783 inventory
    v783_inv: dict[str, Any] = {}
    for t in OPTIC_TYPES:
        all_i = _idxs(t)
        l_i = _idxs(t, "left")
        r_i = _idxs(t, "right")
        nts = Counter(idx_to_nt.get(i, "") for i in all_i)
        v783_inv[t] = {
            "total": len(all_i), "left": len(l_i), "right": len(r_i),
            "top_nt": dict(nts.most_common(3)),
            "left_idx": l_i if len(l_i) <= 120 else None,
            "right_idx": r_i if len(r_i) <= 120 else None,
        }

    # 2. Pathway <5 ("tiny hairs") table
    def _set_mask(names: list[str]) -> np.ndarray:
        m = np.zeros(N, dtype=bool)
        for nm in names:
            for i in _idxs(nm):
                m[i] = True
        return m

    pathway_pairs = [
        (["R1-6"], ["L1"]), (["R1-6"], ["L2"]), (["R1-6"], ["L3"]),
        (["L2"], ["Tm1", "Tm2", "Tm4"]), (["L3"], ["Tm9"]), (["L2"], ["Tm9"]),
        (["L1"], ["Mi1", "Tm3"]), (["L3"], ["Mi9"]),
        (["Tm1", "Tm2", "Tm4"], ["T5a", "T5b", "T5c", "T5d"]),
        (["Tm9"], ["T5a", "T5b", "T5c", "T5d"]),
        (["CT1"], ["T5a", "T5b", "T5c", "T5d"]),
        (["Mi1", "Tm3"], ["T4a", "T4b", "T4c", "T4d"]),
        (["CT1"], ["T4a", "T4b", "T4c", "T4d"]),
        (["T5a", "T5b", "T5c", "T5d"], ["LPLC2"]),
        (["T4a", "T4b", "T4c", "T4d"], ["LPLC2"]),
        (["LPLC2"], ["DNp01"]), (["LC4"], ["DNp01"]),
        (["LC9"], ["DNp09"]), (["LC31a"], ["DNp09"]), (["LPLC2"], ["DNp09"]),
        (["LPLC2"], ["DNp04"]), (["LC4"], ["DNp04"]),
        (["LPLC2"], ["DNp06"]), (["LC4"], ["DNp02"]), (["LC4"], ["DNp11"]),
    ]
    hair_table = []
    for src_ns, dst_ns in pathway_pairs:
        ma, mb = _set_mask(src_ns), _set_mask(dst_ns)
        m = ma[pre] & mb[post]
        n_e = int(m.sum())
        if n_e == 0:
            hair_table.append({"src": "+".join(src_ns), "dst": "+".join(dst_ns), "edges": 0, "syn": 0})
            continue
        w = abs_w[m]
        hair_table.append({
            "src": "+".join(src_ns), "dst": "+".join(dst_ns),
            "edges": n_e, "syn": int(round(float(w.sum()))),
            "net_signed_syn": int(round(float(cnt_s[m].sum()))),
            "median_w": round(float(np.median(w)), 1),
            "lt5_edge_pct": round(float((w < 5).mean() * 100.0), 1),
            "lt5_syn_pct": round(float(w[w < 5].sum() / max(w.sum(), 1.0) * 100.0), 1),
        })

    # 3. Direct chemical input atlas to key DNs
    dn_atlas = {}
    for dn in ["DNp01", "DNp09", "DNp06", "DNp04", "DNp02", "DNp11", "DNa02", "MDN"]:
        dn_i = _idxs(dn)
        md = np.isin(post, dn_i)
        c_s = Counter()
        for u, w in zip(pre[md], cnt_s[md]):
            c_s[idx_to_ct.get(int(u), "?") or "?"] += float(w)
        dn_atlas[dn] = {
            "total_in_edges": int(md.sum()),
            "top_10_presyn_types": [(k, round(v, 1)) for k, v in sorted(c_s.items(), key=lambda kv: -abs(kv[1]))[:10]],
        }

    # 4. Left-eye 2D PCA retinotopic coordinates (L2, L3, Tm1/2/4/9, T5a-d)
    print("[2/3] Building Left-Eye 2D PCA Retinotopic Map & T5 Anatomical Offset Axes ...")
    l2_l = [i for i in _idxs("L2", "left") if has_pos[i]]
    l3_l = [i for i in _idxs("L3", "left") if has_pos[i]]
    tm1_l = [i for i in _idxs("Tm1", "left") if has_pos[i]]
    tm2_l = [i for i in _idxs("Tm2", "left") if has_pos[i]]
    tm4_l = [i for i in _idxs("Tm4", "left") if has_pos[i]]
    tm9_l = [i for i in _idxs("Tm9", "left") if has_pos[i]]
    t5_l = {st: [i for i in _idxs(st, "left") if has_pos[i]] for st in ("T5a", "T5b", "T5c", "T5d")}

    # Fit shared PCA plane on Left L2+L3 lamina/medulla array
    ref_ids = np.array(l2_l + l3_l, dtype=np.int32)
    pca_center, pca_comps, ref_uv = _pca_2d(pos_xyz[ref_ids])
    scale_u = float(np.percentile(np.abs(ref_uv[:, 0]), 98))
    scale_v = float(np.percentile(np.abs(ref_uv[:, 1]), 98))
    # Orient +u = posterior-to-anterior or left-to-right deterministically by pos_x
    if pca_comps[0, 0] < 0:
        pca_comps[0] = -pca_comps[0]
    if pca_comps[1, 1] < 0:
        pca_comps[1] = -pca_comps[1]

    def _proj(indices: list[int]) -> np.ndarray:
        uv = (pos_xyz[np.array(indices, dtype=np.int32)] - pca_center) @ pca_comps.T
        uv[:, 0] /= max(scale_u, 1e-6)
        uv[:, 1] /= max(scale_v, 1e-6)
        return np.clip(uv, -1.35, 1.35)

    # IMPORTANT: T5 somas sit in the lobula plate cortex, so for each cell compute its retinotopic
    # column coordinate strictly by propagating L2/L3 coordinates forward through real synapses!
    l2_uv = _proj(l2_l)
    l3_uv = _proj(l3_l)
    col_u = np.zeros(N, dtype=np.float64)
    col_v = np.zeros(N, dtype=np.float64)
    col_ok = np.zeros(N, dtype=bool)
    for i, (u, v) in zip(l2_l, l2_uv):
        col_u[i], col_v[i], col_ok[i] = u, v, True
    for i, (u, v) in zip(l3_l, l3_uv):
        col_u[i], col_v[i], col_ok[i] = u, v, True

    def _propagate_uv(src_mask: np.ndarray, dst_list: list[int]) -> int:
        dst_mask = np.zeros(N, dtype=bool); dst_mask[dst_list] = True
        m = src_mask[pre] & dst_mask[post] & col_ok[pre]
        ws = np.zeros(N, dtype=np.float64)
        su = np.zeros(N, dtype=np.float64)
        sv = np.zeros(N, dtype=np.float64)
        np.add.at(ws, post[m], abs_w[m])
        np.add.at(su, post[m], abs_w[m] * col_u[pre[m]])
        np.add.at(sv, post[m], abs_w[m] * col_v[pre[m]])
        assigned = 0
        for d in dst_list:
            if ws[d] > 0:
                col_u[d] = su[d] / ws[d]
                col_v[d] = sv[d] / ws[d]
                col_ok[d] = True
                assigned += 1
        return assigned

    l23_mask = np.zeros(N, dtype=bool); l23_mask[l2_l + l3_l] = True
    n_tm1 = _propagate_uv(l23_mask, tm1_l)
    n_tm2 = _propagate_uv(l23_mask, tm2_l)
    n_tm4 = _propagate_uv(l23_mask, tm4_l)
    n_tm9 = _propagate_uv(l23_mask, tm9_l)

    tm_fast_set = set(tm1_l + tm2_l + tm4_l)
    tm9_set = set(tm9_l)
    tm_all_mask = np.zeros(N, dtype=bool); tm_all_mask[tm1_l + tm2_l + tm4_l + tm9_l] = True

    # Propagate to T5a-d AND compute spatial correlation + anatomical Tm_fast - Tm9 offset vectors!
    t5_all_l = [i for st in ("T5a", "T5b", "T5c", "T5d") for i in t5_l[st]]
    t5_ret_summary: dict[str, Any] = {}
    t5_uv_tables: dict[str, list[list[float]]] = {}
    for st in ("T5a", "T5b", "T5c", "T5d"):
        st_list = t5_l[st]
        st_mask = np.zeros(N, dtype=bool); st_mask[st_list] = True
        m_all = tm_all_mask[pre] & st_mask[post] & col_ok[pre]
        # Build fast vs slow COM per T5 neuron
        wf = np.zeros(N); uf = np.zeros(N); vf = np.zeros(N)
        ws = np.zeros(N); us = np.zeros(N); vs = np.zeros(N)
        for p_i, q_i, ww in zip(pre[m_all], post[m_all], abs_w[m_all]):
            pi, qi = int(p_i), int(q_i)
            if pi in tm_fast_set:
                wf[qi] += ww; uf[qi] += ww * col_u[pi]; vf[qi] += ww * col_v[pi]
            elif pi in tm9_set:
                ws[qi] += ww; us[qi] += ww * col_u[pi]; vs[qi] += ww * col_v[pi]

        # Also compare propagated column (u,v) vs T5 soma PCA (u,v)
        soma_uv = _proj(st_list)
        prop_u, prop_v, sm_u, sm_v = [], [], [], []
        du_list, dv_list = [], []
        rows = []
        for idx_i, suv in zip(st_list, soma_uv):
            wtot = wf[idx_i] + ws[idx_i]
            if wtot > 0:
                pu = (uf[idx_i] + us[idx_i]) / wtot
                pv = (vf[idx_i] + vs[idx_i]) / wtot
                prop_u.append(pu); prop_v.append(pv)
                sm_u.append(float(suv[0])); sm_v.append(float(suv[1]))
                rows.append([int(idx_i), round(float(pu), 4), round(float(pv), 4)])
            if wf[idx_i] > 0 and ws[idx_i] > 0:
                # Preferred motion travels from Tm9 (slow) toward Tm_fast (fast)?
                # Actually slow channel Tm9 sits on leading edge so fast+slow coincide when moving Tm9 -> Tm_fast.
                du_list.append(uf[idx_i] / wf[idx_i] - us[idx_i] / ws[idx_i])
                dv_list.append(vf[idx_i] / wf[idx_i] - vs[idx_i] / ws[idx_i])

        r_u = float(np.corrcoef(prop_u, sm_u)[0, 1]) if len(prop_u) > 5 else 0.0
        r_v = float(np.corrcoef(prop_v, sm_v)[0, 1]) if len(prop_v) > 5 else 0.0
        t5_ret_summary[st] = {
            "n_total": len(st_list),
            "n_mapped_from_l23_tm": len(rows),
            "n_with_both_fast_and_tm9": len(du_list),
            "corr_prop_vs_soma_u": round(r_u, 4),
            "corr_prop_vs_soma_v": round(r_v, 4),
            "mean_offset_fast_minus_tm9_u": round(float(np.mean(du_list)), 5) if du_list else 0.0,
            "mean_offset_fast_minus_tm9_v": round(float(np.mean(dv_list)), 5) if dv_list else 0.0,
            "offset_norm": round(float(np.hypot(np.mean(du_list), np.mean(dv_list))), 5) if du_list else 0.0,
        }
        t5_uv_tables[st] = rows

    # 5. MaleCNS v1.0 optic coverage & hex-coord check
    print("[3/3] Checking MaleCNS v1.0 optic-lobe coverage ...")
    dm = pd.read_feather(MC_DIR / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    mct = dm["type"].fillna(""); mfw = dm["flywireType"].fillna("")
    mc_inv = {}
    for t in ["L1", "L2", "L3", "Mi1", "Tm9", "CT1", "T4a", "T5a", "LPLC2", "LC4", "LC6", "LC9", "LC16", "LC31a", "DNp01", "DNp09", "DNa02"]:
        sub = dm[(mct == t) | (mfw == t)]
        has_hex = int(sub["assignedOlHex1"].notna().sum())
        mc_inv[t] = {"total": len(sub), "sides": sub["somaSide"].value_counts().to_dict(), "with_hex_coords": has_hex}

    out = {
        "experiment": "audit_optic_lobe_foundation",
        "gate": "G_5_0",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "v783_inventory": v783_inv,
        "v783_tiny_hairs_table": hair_table,
        "v783_dn_chemical_input_atlas": dn_atlas,
        "v783_left_eye_retinotopy": {
            "pca_center": [round(float(x), 2) for x in pca_center],
            "pca_components": [[round(float(v), 5) for v in row] for row in pca_comps],
            "scale_u": round(scale_u, 2),
            "scale_v": round(scale_v, 2),
            "n_tm_mapped": {"Tm1": n_tm1, "Tm2": n_tm2, "Tm4": n_tm4, "Tm9": n_tm9},
            "t5_subtype_summary": t5_ret_summary,
            "l2_left_uv": [[int(i), round(float(uv[0]), 4), round(float(uv[1]), 4)] for i, uv in zip(l2_l, l2_uv)],
            "l3_left_uv": [[int(i), round(float(uv[0]), 4), round(float(uv[1]), 4)] for i, uv in zip(l3_l, l3_uv)],
            "t5_left_uv": t5_uv_tables,
        },
        "malecns_optic_coverage": mc_inv,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== T5a-d Retinotopic & Anatomical Offset Summary (Left Eye v783) ===")
    for st, info in t5_ret_summary.items():
        print(
            f"  {st}: mapped={info['n_mapped_from_l23_tm']:3d}/{info['n_total']} | both={info['n_with_both_fast_and_tm9']:3d} | "
            f"corr(prop,soma)=({info['corr_prop_vs_soma_u']:+.3f}, {info['corr_prop_vs_soma_v']:+.3f}) | "
            f"fast-Tm9=({info['mean_offset_fast_minus_tm9_u']:+.5f}, {info['mean_offset_fast_minus_tm9_v']:+.5f}) | norm={info['offset_norm']:.5f}"
        )
    print(f"\n[DONE] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
