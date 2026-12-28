"""Export unified Arc 4 Zero-Bypass FlyWire v783 sub-connectome (FLYSUB03)
for 'Window Into the Mind' v4.0 browser engine (CPU-only, zero GPU needed).

Preserves every neuron & edge from v3.0 (FLYSUB02) and adds real Arc 4 mechanics:
  1. RT-H2 clean 20+20 100%-ACh Sugar/Bitter GRNs (zero 5-HT!).
  2. RT-H3 FullConnectomeGradedAPL edges (all real signed incoming + negative GABAergic
     outgoing APL edges filtered to the sub-connectome, incl. DPM/MBON/DAN feedback).
  3. Splits ALL 839 real excitatory hDelta_ab -> FC2AB plastic synapses OUT of static CSR
     into dedicated cx_pl_* arrays for real zero-bridge spatial goal learning & 180° reversal.
  4. Tags every static edge entering DAN_ab_strict with st_dan_role (uint8):
       0 = normal, 1 = axonal (KC|APL|DPM -> DAN_ab), 2 = dendritic (other -> DAN_ab).
  5. Exports pam_ab_strict (81), ppl1_ab_strict (4), dan_ab_strict (85) groups for real
     zero-bypass gamma -> alpha/beta offline sleep consolidation.

Outputs:
  - demo/assets/v783_subconnectome_v4.bin (magic: FLYSUB03)
  - demo/assets/v783_subconnectome_v4_meta.json
Does NOT overwrite v783_subconnectome.bin or v783_subconnectome_v3.bin.
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("scripts", "experiments/arc3", "experiments/arc3b", "experiments/arc4", "demo/scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_arc3_colab_notebook as nb_builder
import exp_b3_01_sleep_replay_dan_probe as b1
import export_v783_subconnectome as v2_exp
import export_v783_subconnectome_v3 as v3_exp
import riverbed_v4 as rv4
import run_phase3_rtx as rtx

FW_DIR = REPO_ROOT / "data" / "flywire"
V2_SUB_BIN = REPO_ROOT / "demo" / "assets" / "v783_subconnectome.bin"
SRC_BIN = REPO_ROOT / "demo" / "assets" / "v783_connectome.bin"
OUT_BIN = REPO_ROOT / "demo" / "assets" / "v783_subconnectome_v4.bin"
OUT_META = REPO_ROOT / "demo" / "assets" / "v783_subconnectome_v4_meta.json"


def main() -> None:
    t0 = time.perf_counter()
    print("=== Exporting Unified Arc 4 Sub-Connectome (FLYSUB03, CPU-only) ===")
    d = v2_exp.load_full_v783(SRC_BIN)
    fw = rtx.load_flywire_v783(FW_DIR, w_syn=0.275)
    part = b1._partition_v783_compartments(fw)
    sugar_clean, bitter_clean = rv4.resolve_clean_grns_v783(fw)

    N, n_pl = d["N"], d["n_pl"]
    assert fw.n_neurons == N, f"Neuron count mismatch: {fw.n_neurons} vs {N}"
    w_syn, f_poi = d["w_syn"], d["f_poi"]
    G_v2 = d["groups"]

    # Reuse exact v3 metadata groups + add clean GRNs & DAN_ab_strict pools
    df_comp = pd.read_csv(FW_DIR / "Completeness_783.csv", index_col=0)
    tsv = pd.read_csv(
        FW_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "side"],
        low_memory=False,
    )
    ids = df_comp.index.astype(str).tolist()
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    cts = [id_to_ct.get(r, "") for r in ids]
    sides = [id_to_side.get(r, "") for r in ids]

    v7 = nb_builder._load_embedded_packs()["v783"]
    m10b, m10c = v7["m10b"], v7["m10c"]

    fc2ab_cols = {
        int(c): sorted(i for i in v if id_to_ct.get(ids[i], "") in ("FC2A", "FC2B"))
        for c, v in v7["fc2_cols"].items()
    }
    hdab_cols = {int(k): [int(x) for x in v] for k, v in v7["hdelta"]["hDelta_ab_pool_cols"].items()}
    all_hd = sorted(set(i for v in hdab_cols.values() for i in v))
    all_fc = sorted(set(i for v in fc2ab_cols.values() for i in v))

    groups_full: dict[str, list[int]] = {nm: [int(x) for x in G_v2[nm]] for nm in v2_exp.GROUP_NAMES}
    # RT-H2 fix: replace legacy GRNs with verified clean 20+20 100%-ACh GRNs
    groups_full["sugar_grn"] = sugar_clean
    groups_full["bitter_grn"] = bitter_clean

    for c in range(8):
        groups_full[f"epg_c{c}"] = [int(x) for x in v7["epg_cols"][str(c)]]
        groups_full[f"fc2ab_c{c}"] = [int(x) for x in fc2ab_cols[c]]
        groups_full[f"pfl3_l_c{c}"] = [int(x) for x in v7["pfl3_l_cols"][str(c)]]
        groups_full[f"pfl3_r_c{c}"] = [int(x) for x in v7["pfl3_r_cols"][str(c)]]
        groups_full[f"hdeltab_c{c}"] = [int(x) for x in m10c["hdeltab_cols"][str(c)]]
        groups_full[f"hdab_c{c}"] = hdab_cols[c]
        groups_full[f"pfnd_c{c}"] = [int(x) for x in m10c["pfnd_cols_pb"][str(c)]]

    groups_full.update({
        "fb1h": m10c["fb1h"]["L"] + m10c["fb1h"]["R"],
        "fb4o": [int(x) for x in v7["fb4o_idx"]],
        "fb4x": [int(x) for x in v7["fb4x_idx"]],
        "fb4m": m10c["fb4m"]["L"] + m10c["fb4m"]["R"],
        "fb1c": m10c["fb1c"]["L"] + m10c["fb1c"]["R"],
        "fb5h": m10c["fb5h"]["L"] + m10c["fb5h"]["R"],
        "dna03_l": [int(x) for x in v7["dna03_l"]],
        "dna03_r": [int(x) for x in v7["dna03_r"]],
        "delta7": sorted(i for i, c in enumerate(cts) if c == "Delta7"),
        "pfl2": sorted(i for i, c in enumerate(cts) if c == "PFL2"),
        "ib_spsp_l": sorted(i for i, c in enumerate(cts) if c == "IbSpsP" and sides[i] == "left"),
        "ib_spsp_r": sorted(i for i, c in enumerate(cts) if c == "IbSpsP" and sides[i] == "right"),
        "spsp_l": sorted(i for i, c in enumerate(cts) if c == "SpsP" and sides[i] == "left"),
        "spsp_r": sorted(i for i, c in enumerate(cts) if c == "SpsP" and sides[i] == "right"),
        "er2": v3_exp._flat_dict({"v": m10b["er2"]}) if isinstance(m10b["er2"], dict) else [int(x) for x in m10b["er2"]],
        "er4d": v3_exp._flat_dict({"v": m10b["er4d"]}) if isinstance(m10b["er4d"], dict) else [int(x) for x in m10b["er4d"]],
        "er4m": v3_exp._flat_dict({"v": m10b["er4m"]}) if isinstance(m10b["er4m"], dict) else [int(x) for x in m10b["er4m"]],
        "exr2": v3_exp._flat_dict({"v": m10b["exr2"]}) if isinstance(m10b["exr2"], dict) else [int(x) for x in m10b["exr2"]],
        "pen_a": v3_exp._flat_dict({"v": m10b["pen_a"]}) if isinstance(m10b["pen_a"], dict) else [int(x) for x in m10b["pen_a"]],
        "pen_b": v3_exp._flat_dict({"v": m10b["pen_b"]}) if isinstance(m10b["pen_b"], dict) else [int(x) for x in m10b["pen_b"]],
        "vis_l": [int(x) for x in v7["vis_l"]],
        "vis_r": [int(x) for x in v7["vis_r"]],
        "odor_a_l": [int(x) for x in v7["odor_a"]["L"]],
        "odor_a_r": [int(x) for x in v7["odor_a"]["R"]],
        "odor_b_l": [int(x) for x in v7["odor_b"]["L"]],
        "odor_b_r": [int(x) for x in v7["odor_b"]["R"]],
        "odor_c": v3_exp.ODOR_C_V783,
        "odor_d": v3_exp.ODOR_D_V783,
        "fb6a_dfb": v3_exp.FB6A_DFB_V783,
        "er5": v3_exp.ER5_V783,
        "exr1": v3_exp.EXR1_V783,
        "dpm": v3_exp.DPM_V783,
        "mbon11": v3_exp.MBON11_V783,
        "kc_gamma": sorted(int(x) for x in part["kc_g"]),
        "kc_ab": sorted(int(x) for x in part["kc_ab"]),
        "mbon_g_only": sorted(int(x) for x in part["mbon_g_only"]),
        "mbon_g_pam": sorted(int(x) for x in part["mbon_g_pam"]),
        "mbon_g_ppl1": sorted(int(x) for x in part["mbon_g_ppl1"]),
        "mbon_ab_only": sorted(int(x) for x in part["mbon_ab_only"]),
        "mbon_ab_pam": sorted(int(x) for x in part["mbon_ab_pam"]),
        "mbon_ab_ppl1": sorted(int(x) for x in part["mbon_ab_ppl1"]),
        "pam_ab_strict": sorted(int(x) for x in part["pam_ab_strict"]),
        "ppl1_ab_strict": sorted(int(x) for x in part["ppl1_ab_strict"]),
        "dan_ab_strict": sorted(int(x) for x in part["dan_ab_strict"]),
        "hdab_all": all_hd,
        "fc2ab_all": all_fc,
    })

    # Active neuron union (every v2.2 neuron + all v3/v4 groups + APL + plastic endpoints)
    keep = np.zeros(N, dtype=bool)
    v2_full = v3_exp._read_v2_sub_full_indices(V2_SUB_BIN)
    keep[v2_full] = True
    for g_list in groups_full.values():
        if g_list:
            keep[np.array(g_list, dtype=np.int32)] = True
    keep[fw.apl_l] = True
    keep[fw.apl_r] = True
    keep[d["pl_pre"]] = True
    keep[d["pl_post"]] = True
    for s in range(2):
        keep[d["apl_in"][s]] = True
        keep[d["apl_out"][s]] = True

    sub_to_full = np.flatnonzero(keep).astype(np.int32)
    N_sub = int(sub_to_full.size)
    assert N_sub < 65536, f"N_sub={N_sub} exceeds uint16 max!"
    full_to_sub = np.full(N, -1, dtype=np.int32)
    full_to_sub[sub_to_full] = np.arange(N_sub, dtype=np.int32)

    # Identify exact 839 excitatory hDelta_ab -> FC2AB plastic synapses
    hd_m = np.zeros(N, dtype=bool); hd_m[all_hd] = True
    fc_m = np.zeros(N, dtype=bool); fc_m[all_fc] = True
    pm_hd = hd_m[fw.pre_arr] & fc_m[fw.post_arr]
    E_cx_pl = int(pm_hd.sum())
    assert E_cx_pl == 839, f"Expected 839 hDelta_ab->FC2AB edges, got {E_cx_pl}"
    cx_w_init_raw = (fw.cnt_arr[pm_hd] * fw.w_syn).astype(np.float32)
    assert float(cx_w_init_raw.min()) >= 0.0, "Expected all excitatory hDelta_ab->FC2AB edges!"

    # Static edges come from fw.pre_arr/post_arr/cnt_arr (exact Arc 4 graph, excl. MB plastic & CX plastic)
    kc_g_s, kc_ab_s = set(part["kc_g"]), set(part["kc_ab"])
    mbon_all = sorted(set(int(x) for x in G_v2["mbon_pam"]) | set(int(x) for x in G_v2["mbon_ppl1"]))
    mb_all_m = np.zeros(N, dtype=bool); mb_all_m[mbon_all] = True
    kc_all_m = np.zeros(N, dtype=bool); kc_all_m[fw.kc_idx] = True
    pm_mb = kc_all_m[fw.pre_arr] & mb_all_m[fw.post_arr]

    st_mask = (~pm_mb) & (~pm_hd) & keep[fw.pre_arr] & keep[fw.post_arr]
    pre_s_full = fw.pre_arr[st_mask]
    post_s_full = fw.post_arr[st_mask]
    cnt_s_full = fw.cnt_arr[st_mask]

    # Compartmental DAN_ab role tag for exact Arc 4 Sleep replay (g_ax=0.15, g_de=3.0)
    dan_ab_m = np.zeros(N, dtype=bool); dan_ab_m[part["dan_ab_strict"]] = True
    ax_src_m = np.zeros(N, dtype=bool)
    ax_src_m[fw.kc_idx] = True
    ax_src_m[[fw.apl_l, fw.apl_r] + v3_exp.DPM_V783] = True
    to_dan = dan_ab_m[post_s_full]
    dan_role_unsorted = np.zeros(pre_s_full.shape[0], dtype=np.uint8)
    dan_role_unsorted[to_dan & ax_src_m[pre_s_full]] = 1
    dan_role_unsorted[to_dan & (~ax_src_m[pre_s_full])] = 2

    st_pre_sub = full_to_sub[pre_s_full]
    st_post_sub = full_to_sub[post_s_full].astype(np.uint16)
    st_cnt_sub = np.rint(cnt_s_full).astype(np.int16)
    ord_st = np.argsort(st_pre_sub, kind="mergesort")
    st_pre_sub = st_pre_sub[ord_st]
    st_post_sub = st_post_sub[ord_st]
    st_cnt_sub = st_cnt_sub[ord_st]
    st_dan_role_sub = dan_role_unsorted[ord_st]
    pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(pre_indptr_sub[1:], st_pre_sub, 1)
    np.cumsum(pre_indptr_sub, out=pre_indptr_sub)
    E_st_sub = int(st_post_sub.size)

    # MB plastic edges (all 62,261 KC->MBON, lobe-tagged 1=gamma, 2=ab, 0=other)
    m_g_t = set(part["mbon_g_plastic_targets"])
    m_ab_o = set(part["mbon_ab_only"])
    pl_lobe = np.zeros(n_pl, dtype=np.uint8)
    for e_i, (u, v) in enumerate(zip(d["pl_pre"], d["pl_post"])):
        ui, vi = int(u), int(v)
        if ui in kc_g_s and vi in m_g_t:
            pl_lobe[e_i] = 1
        elif ui in kc_ab_s and vi in m_ab_o:
            pl_lobe[e_i] = 2

    pl_pre_sub = full_to_sub[d["pl_pre"]].astype(np.int32)
    pl_post_sub = full_to_sub[d["pl_post"]].astype(np.uint16)
    ord_pl = np.argsort(pl_pre_sub, kind="mergesort")
    pl_pre_u16 = pl_pre_sub[ord_pl].astype(np.uint16)
    pl_post_sub = pl_post_sub[ord_pl]
    pl_w_sub = d["pl_w_init"][ord_pl].astype(np.float32)
    pl_lock_sub = d["pl_lock"][ord_pl].astype(np.uint8)
    pl_lobe_sub = pl_lobe[ord_pl].astype(np.uint8)
    pl_pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(pl_pre_indptr_sub[1:], pl_pre_sub[ord_pl], 1)
    np.cumsum(pl_pre_indptr_sub, out=pl_pre_indptr_sub)

    lobe_counts = {
        "e_gamma": int((pl_lobe_sub == 1).sum()),
        "e_ab": int((pl_lobe_sub == 2).sum()),
        "e_other": int((pl_lobe_sub == 0).sum()),
    }

    # CX plastic edges (839 excitatory hDelta_ab -> FC2AB)
    cx_pre_sub = full_to_sub[fw.pre_arr[pm_hd]].astype(np.int32)
    cx_post_sub = full_to_sub[fw.post_arr[pm_hd]].astype(np.uint16)
    ord_cx = np.argsort(cx_pre_sub, kind="mergesort")
    cx_pre_u16 = cx_pre_sub[ord_cx].astype(np.uint16)
    cx_post_u16 = cx_post_sub[ord_cx]
    cx_w_sub = cx_w_init_raw[ord_cx]
    cx_pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(cx_pre_indptr_sub[1:], cx_pre_sub[ord_cx], 1)
    np.cumsum(cx_pre_indptr_sub, out=cx_pre_indptr_sub)

    # RT-H3 fix: FullConnectomeGradedAPL edges from fw.pre_raw/post_raw/cnt_raw filtered to keep
    apl_in_sub, apl_in_w, apl_out_sub, apl_out_w = [], [], [], []
    apl_edge_counts = {}
    for s_idx, (lbl, aidx) in enumerate([("L", fw.apl_l), ("R", fw.apl_r)]):
        mi = (fw.post_raw == aidx) & keep[fw.pre_raw]
        mo = (fw.pre_raw == aidx) & keep[fw.post_raw]
        in_nodes = full_to_sub[fw.pre_raw[mi]].astype(np.uint16)
        in_wt = (fw.cnt_raw[mi] * float(w_syn)).astype(np.float32)
        out_nodes = full_to_sub[fw.post_raw[mo]].astype(np.uint16)
        out_wt = (-np.abs(fw.cnt_raw[mo]) * float(w_syn)).astype(np.float32)
        apl_in_sub.append(in_nodes)
        apl_in_w.append(in_wt)
        apl_out_sub.append(out_nodes)
        apl_out_w.append(out_wt)
        apl_edge_counts[f"in_{lbl}"] = int(in_nodes.size)
        apl_edge_counts[f"out_{lbl}"] = int(out_nodes.size)

    # Verify DPM->APL and APL->DPM inside FullConnectomeGradedAPL
    dpm_sub_set = {int(full_to_sub[i]) for i in v3_exp.DPM_V783}
    apl_out_dpm = sum(float(w) for s in range(2) for u, w in zip(apl_out_sub[s], apl_out_w[s]) if int(u) in dpm_sub_set)
    apl_in_dpm = sum(float(w) for s in range(2) for u, w in zip(apl_in_sub[s], apl_in_w[s]) if int(u) in dpm_sub_set)

    groups_sub = {nm: [int(full_to_sub[i]) for i in lst] for nm, lst in groups_full.items()}
    meta = {
        "version": 3,
        "format": "FLYSUB03",
        "connectome": "flywire_v783",
        "apl_mode": "full_connectome",
        "n_neurons": N_sub,
        "n_static": E_st_sub,
        "n_plastic": n_pl,
        "n_cx_plastic": E_cx_pl,
        "w_syn": float(w_syn),
        "f_poi": float(f_poi),
        "apl_l": int(full_to_sub[fw.apl_l]),
        "apl_r": int(full_to_sub[fw.apl_r]),
        "plastic_lobe_counts": lobe_counts,
        "dan_role_counts": {
            "axonal": int((st_dan_role_sub == 1).sum()),
            "dendritic": int((st_dan_role_sub == 2).sum()),
        },
        "groups": groups_sub,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(meta_bytes)) % 4
    meta_padded = meta_bytes + (b"\x00" * pad_len)

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BIN.open("wb") as f:
        f.write(b"FLYSUB03")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_padded)
        f.write(sub_to_full.tobytes())
        f.write(pre_indptr_sub.tobytes())
        f.write(st_post_sub.tobytes())
        f.write(st_cnt_sub.tobytes())
        f.write(st_dan_role_sub.tobytes())
        f.write(pl_pre_indptr_sub.tobytes())
        f.write(pl_pre_u16.tobytes())
        f.write(pl_post_sub.tobytes())
        f.write(pl_w_sub.tobytes())
        f.write(pl_lock_sub.tobytes())
        f.write(pl_lobe_sub.tobytes())
        f.write(cx_pre_indptr_sub.tobytes())
        f.write(cx_pre_u16.tobytes())
        f.write(cx_post_u16.tobytes())
        f.write(cx_w_sub.tobytes())
        for s in range(2):
            f.write(struct.pack("<II", int(apl_in_sub[s].size), int(apl_out_sub[s].size)))
            f.write(apl_in_sub[s].tobytes())
            f.write(apl_in_w[s].tobytes())
            f.write(apl_out_sub[s].tobytes())
            f.write(apl_out_w[s].tobytes())

    size_mb = OUT_BIN.stat().st_size / (1024 * 1024)
    summary = {
        "format": "FLYSUB03",
        "n_neurons": N_sub,
        "n_static_edges": E_st_sub,
        "n_plastic_edges": n_pl,
        "n_cx_plastic_edges": E_cx_pl,
        "plastic_lobe_counts": lobe_counts,
        "dan_role_counts": meta["dan_role_counts"],
        "apl_edge_counts": apl_edge_counts,
        "apl_out_to_dpm_w": round(apl_out_dpm, 2),
        "apl_in_from_dpm_w": round(apl_in_dpm, 2),
        "clean_sugar_grns": len(sugar_clean),
        "clean_bitter_grns": len(bitter_clean),
        "size_mb": round(size_mb, 3),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_META.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {OUT_BIN} ({size_mb:.3f} MB) in {summary['wall_sec']:.1f} s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
