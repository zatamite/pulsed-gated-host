"""Export unified Arc 1–7 Zero-Bypass FlyWire v783 sub-connectome (FLYSUB03 schema, v5.0)
for 'Window Into the Mind' v5.0 browser engine (CPU-only, zero GPU needed).

Preserves 100% of v4.0 (FLYSUB03) neurons, plastic splits (62,261 KC->MBON + 839 hDelta_ab->FC2AB),
FullConnectomeGradedAPL, and DAN_ab_strict sleep parity, while adding ONLY verified GO Arc 5 + Arc 7A/7B circuits:
  1. NT_HYGIENE on static edges:
     - Flips mislabeled positive GABA/Glut edges to negative (-1).
     - Mutes spurious fast +1 DA/OA/5HT edges EXCEPT Arc 4 sleep-parity carriers (DPM, PAM, PPL1, FC2A/B/C)
       — explicitly documented so Arc 4 zero-bypass DAN_ab sleep stays 100% verified!
  2. Arc 7A GO Feeding: Clean LB3bc (n=57) Sugar GRNs, LB1ad (n=42) Bitter GRNs, MN9_R (138332),
     Fdg (CB0038), plus legacy sugar_grn/bitter_grn mapped to clean LB3bc/LB1ad.
  3. Arc 5 + 7A GO Looming & 3-Hop Feeding Abort: LPLC2_L, LC4_L, DNp01_L, DNp04_L, DNp09_L,
     plus top real 3-hop relay neurons from LPLC2/LC4 -> MN9 (DNp35, DNp11, DNg108, DNg74_a + top bridge interneurons).
  4. Arc 7B GO Grooming & Cross-Inhibition: Top 150 highest-drive JO_antennal_groom_core +
     top 150 highest-drive BM_InOm eye bristles, aDN1 (DNg62), aDN2 (DNge078), DNg11, DNg12_all,
     putative_aBN top 5, all 18 real cross-inhibitory interneurons, and top loom->groom inhibitory bridges.

NO-GO circuits excluded from autopilot: ISN/Hugin satiety, OdorPrime, CX DNa02 autopilot, Optomotor DNp15/CL autopilot.
Outputs:
  - demo/assets/v783_subconnectome_v5.bin
  - demo/assets/v783_subconnectome_v5_meta.json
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
OUT_BIN = REPO_ROOT / "demo" / "assets" / "v783_subconnectome_v5.bin"
OUT_META = REPO_ROOT / "demo" / "assets" / "v783_subconnectome_v5_meta.json"
BP38_JSON = REPO_ROOT / "results" / "arc7" / "audit_arc7_7a_7b_7c_blueprint_mac.json"
OPTIC_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"


def _ridx(rosters: dict, key: str) -> list[int]:
    return [int(r["idx"]) for r in rosters[key]["neurons"]]


def _top_k_bridge_nodes(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    abs_w: np.ndarray,
    src_set: list[int],
    dst_set: list[int],
    k: int,
) -> list[int]:
    """Return top-k intermediate neurons carrying the largest 2-hop src->X->dst weight product."""
    n_max = int(max(pre_arr.max(), post_arr.max())) + 1
    src_m = np.zeros(n_max, dtype=bool); src_m[src_set] = True
    dst_m = np.zeros(n_max, dtype=bool); dst_m[dst_set] = True
    m1 = src_m[pre_arr]
    m2 = dst_m[post_arr]
    s_in = np.bincount(post_arr[m1], weights=abs_w[m1], minlength=n_max)
    s_out = np.bincount(pre_arr[m2], weights=abs_w[m2], minlength=n_max)
    score = s_in * s_out
    order = np.argsort(-score)
    out = [int(i) for i in order[:k] if score[i] > 0.0]
    return out


def _top_k_sources(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    abs_w: np.ndarray,
    cand_list: list[int],
    k: int,
) -> list[int]:
    """Keep top-k highest total outgoing synapse count cells among candidates."""
    n_max = int(max(pre_arr.max(), post_arr.max())) + 1
    cm = np.zeros(n_max, dtype=bool); cm[cand_list] = True
    m = cm[pre_arr]
    out_w = np.bincount(pre_arr[m], weights=abs_w[m], minlength=n_max)
    ranked = sorted(cand_list, key=lambda i: -float(out_w[i]))
    return [int(i) for i in ranked[:k]]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Exporting Unified Arc 1–7 Sub-Connectome v5.0 (FLYSUB03 schema, CPU-only) ===")
    d = v2_exp.load_full_v783(SRC_BIN)
    fw = rtx.load_flywire_v783(FW_DIR, w_syn=0.275)
    part = b1._partition_v783_compartments(fw)
    sugar_v4, bitter_v4 = rv4.resolve_clean_grns_v783(fw)

    N, n_pl = d["N"], d["n_pl"]
    assert fw.n_neurons == N, f"Neuron count mismatch: {fw.n_neurons} vs {N}"
    w_syn, f_poi = d["w_syn"], d["f_poi"]
    G_v2 = d["groups"]

    df_comp = pd.read_csv(FW_DIR / "Completeness_783.csv", index_col=0)
    tsv = pd.read_csv(
        FW_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "side", "top_nt"],
        low_memory=False,
    )
    ids = df_comp.index.astype(str).tolist()
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))
    cts = [id_to_ct.get(r, "") for r in ids]
    sides = [id_to_side.get(r, "") for r in ids]
    node_nt = np.array([id_to_nt.get(r, "") for r in ids], dtype=object)

    bp38 = json.loads(BP38_JSON.read_text(encoding="utf-8"))
    opt = json.loads(OPTIC_JSON.read_text(encoding="utf-8"))
    inv = opt["v783_inventory"]
    r7a = bp38["section_7a_feeding_satiety_odor"]["v783"]["rosters"]
    r7b = bp38["section_7b_grooming_hierarchy_looming"]["v783"]["rosters"]
    rec7b = bp38["go_nogo_per_subsystem"]["7B_grooming_hierarchy_looming"]["recommended_readouts_v783"]

    # Verified Arc 7A clean GRNs + MN9 + Fdg
    sugar_lb3bc = sorted(set(_ridx(r7a, "sugar_grn_LB3bc_L") + _ridx(r7a, "sugar_grn_LB3bc_R")))
    bitter_lb1ad = sorted(set(_ridx(r7a, "bitter_grn_LB1ad_L") + _ridx(r7a, "bitter_grn_LB1ad_R")))
    mn9_L = _ridx(r7a, "MN9_L")
    mn9_R = _ridx(r7a, "MN9_R")
    fdg_idx = _ridx(r7a, "Fdg")

    # Verified Arc 5 + 7A Looming
    lplc2_l = sorted(int(x) for x in inv["LPLC2"]["left_idx"])
    lc4_l = sorted(int(x) for x in inv["LC4"]["left_idx"])
    dnp01_l = sorted(int(x) for x in inv["DNp01"]["left_idx"])
    dnp04_l = sorted(int(x) for x in inv["DNp04"]["left_idx"])
    dnp09_l = sorted(int(x) for x in inv["DNp09"]["left_idx"])
    loom_src = sorted(set(lplc2_l + lc4_l))

    # Verified Arc 7B Grooming (keep top 150 JO + top 150 BM_InOm + all core DNs & 18 cross-inh)
    abs_w_all = np.abs(fw.cnt_arr).astype(np.float32)
    jo_full = _ridx(r7b, "JO_antennal_groom_core")
    bm_eye_full = _ridx(r7b, "BM_InOm")
    jo_top = sorted(_top_k_sources(fw.pre_arr, fw.post_arr, abs_w_all, jo_full, 180))
    bm_eye_top = sorted(_top_k_sources(fw.pre_arr, fw.post_arr, abs_w_all, bm_eye_full, 180))
    adn1 = _ridx(r7b, "aDN1_DNg62")
    adn2 = _ridx(r7b, "aDN2_DNge078")
    dng11 = _ridx(r7b, "DNg11")
    dng12 = _ridx(r7b, "DNg12_all")
    put_abn = [int(x) for x in rec7b["putative_aBN_top5"]]
    cross_inh = sorted(set(list(rec7b["top_cross_inh_ant_to_eye"]) + list(rec7b["top_cross_inh_eye_to_ant"])))
    loom_inh = sorted(set(list(rec7b["top_loom_to_groom_inh"])))

    # Real 3-hop looming -> MN9 relay neurons identified by Mac Job 40 (DNp04, DNp35, DNp11 -> DNg108, DNg74_a -> MN9)
    relay_cts = ("DNp35", "DNp11", "DNg108", "DNg74_a")
    loom_mn9_relays_named = sorted(i for i, c in enumerate(cts) if c in relay_cts)
    loom_to_escape_bridges = _top_k_bridge_nodes(fw.pre_arr, fw.post_arr, abs_w_all, loom_src, dnp01_l + dnp04_l + dnp09_l + loom_mn9_relays_named, 60)
    loom_to_mn9_bridges = _top_k_bridge_nodes(fw.pre_arr, fw.post_arr, abs_w_all, dnp04_l + loom_mn9_relays_named, mn9_L + mn9_R + fdg_idx, 40)
    groom_ant_bridges = _top_k_bridge_nodes(fw.pre_arr, fw.post_arr, abs_w_all, jo_top, dng11 + adn1 + adn2, 40)
    groom_eye_bridges = _top_k_bridge_nodes(fw.pre_arr, fw.post_arr, abs_w_all, bm_eye_top, adn1 + adn2 + dng12, 40)
    taste_mn9_bridges = _top_k_bridge_nodes(fw.pre_arr, fw.post_arr, abs_w_all, sugar_lb3bc + bitter_lb1ad, mn9_L + mn9_R + fdg_idx, 60)

    # Reuse exact v4 CX / MB groups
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
    # Preserve v4 sugar/bitter clean sets AND export Arc 7A LB3bc/LB1ad + MN9_R + Fdg
    groups_full["sugar_grn"] = sugar_lb3bc
    groups_full["bitter_grn"] = bitter_lb1ad
    groups_full["sugar_grn_v4"] = sugar_v4
    groups_full["bitter_grn_v4"] = bitter_v4
    groups_full["mn9_r"] = mn9_R
    groups_full["fdg"] = fdg_idx
    groups_full["lplc2_l"] = lplc2_l
    groups_full["lc4_l"] = lc4_l
    groups_full["dnp01_l"] = dnp01_l
    groups_full["dnp04_l"] = dnp04_l
    groups_full["dnp09_l"] = dnp09_l
    groups_full["jo_groom_top"] = jo_top
    groups_full["bm_eye_top"] = bm_eye_top
    groups_full["adn1"] = adn1
    groups_full["adn2"] = adn2
    groups_full["dng11"] = dng11
    groups_full["dng12_all"] = dng12
    groups_full["put_abn"] = put_abn
    groups_full["groom_cross_inh"] = cross_inh
    groups_full["groom_loom_inh"] = loom_inh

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

    # Active neuron union
    keep = np.zeros(N, dtype=bool)
    v2_full = v3_exp._read_v2_sub_full_indices(V2_SUB_BIN)
    keep[v2_full] = True
    for g_list in groups_full.values():
        if g_list:
            keep[np.array(g_list, dtype=np.int32)] = True
    for extra in (loom_mn9_relays_named, loom_to_escape_bridges, loom_to_mn9_bridges, groom_ant_bridges, groom_eye_bridges, taste_mn9_bridges):
        if extra:
            keep[np.array(extra, dtype=np.int32)] = True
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

    # Static edges (excl. MB plastic & CX plastic) WITH NT_HYGIENE (preserving Arc 4 DPM/PAM/PPL1/FC2 parity!)
    kc_g_s, kc_ab_s = set(part["kc_g"]), set(part["kc_ab"])
    mbon_all = sorted(set(int(x) for x in G_v2["mbon_pam"]) | set(int(x) for x in G_v2["mbon_ppl1"]))
    mb_all_m = np.zeros(N, dtype=bool); mb_all_m[mbon_all] = True
    kc_all_m = np.zeros(N, dtype=bool); kc_all_m[fw.kc_idx] = True
    pm_mb = kc_all_m[fw.pre_arr] & mb_all_m[fw.post_arr]

    st_mask = (~pm_mb) & (~pm_hd) & keep[fw.pre_arr] & keep[fw.post_arr]
    pre_s_full = fw.pre_arr[st_mask]
    post_s_full = fw.post_arr[st_mask]
    cnt_s_full = fw.cnt_arr[st_mask].astype(np.float32).copy()

    # NT_HYGIENE on static edges
    ent = node_nt[pre_s_full]
    ect_arr = np.array([cts[int(i)] for i in pre_s_full], dtype=object)
    # Preserve Arc 4 sleep/learning parity carriers (DPM, PAM, PPL1, FC2A/B/C)
    parity_keep = np.zeros(N, dtype=bool)
    for lst in (v3_exp.DPM_V783, list(part["pam_ab_strict"]), list(part["ppl1_ab_strict"]), [int(x) for x in G_v2["pam_dan"]], [int(x) for x in G_v2["ppl1_dan"]]):
        if lst:
            parity_keep[np.array(lst, dtype=np.int32)] = True
    inh_bug = ((ent == "gaba") | (ent == "glutamate")) & (cnt_s_full > 0)
    cnt_s_full[inh_bug] = -np.abs(cnt_s_full[inh_bug])
    is_mod = (ent == "dopamine") | (ent == "octopamine") | (ent == "serotonin")
    is_fc2 = (ect_arr == "FC2A") | (ect_arr == "FC2B") | (ect_arr == "FC2C")
    mute_mask = is_mod & (~is_fc2) & (~parity_keep[pre_s_full])
    cnt_s_full[mute_mask] = 0.0

    # Drop exact 0-muted edges for smaller, faster browser .bin
    nz_m = cnt_s_full != 0.0
    pre_s_full = pre_s_full[nz_m]
    post_s_full = post_s_full[nz_m]
    cnt_s_full = cnt_s_full[nz_m]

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

    # MB plastic edges (62,261 KC->MBON, lobe-tagged)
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

    # FullConnectomeGradedAPL edges filtered to keep
    apl_in_sub, apl_in_w, apl_out_sub, apl_out_w = [], [], [], []
    apl_edge_counts = {}
    for lbl, aidx in [("L", fw.apl_l), ("R", fw.apl_r)]:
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

    groups_sub = {nm: [int(full_to_sub[i]) for i in lst] for nm, lst in groups_full.items()}
    meta = {
        "version": 4,
        "release": "v5.0",
        "format": "FLYSUB03",
        "connectome": "flywire_v783",
        "nt_hygiene": True,
        "nt_hygiene_note": "Flips GABA/Glut +1->-1, mutes DA/OA/5HT except Arc 4 sleep-parity carriers (DPM/PAM/PPL1/FC2)",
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
        "release": "v5.0",
        "format": "FLYSUB03",
        "n_neurons": N_sub,
        "n_static_edges": E_st_sub,
        "n_plastic_edges": n_pl,
        "n_cx_plastic_edges": E_cx_pl,
        "nt_hygiene_inh_flipped": int(inh_bug.sum()),
        "nt_hygiene_mod_muted": int(mute_mask.sum()),
        "plastic_lobe_counts": lobe_counts,
        "dan_role_counts": meta["dan_role_counts"],
        "apl_edge_counts": apl_edge_counts,
        "new_go_groups": {
            "sugar_LB3bc": len(sugar_lb3bc),
            "bitter_LB1ad": len(bitter_lb1ad),
            "lplc2_l": len(lplc2_l),
            "lc4_l": len(lc4_l),
            "dnp01_l": len(dnp01_l),
            "dnp04_l": len(dnp04_l),
            "jo_groom_top": len(jo_top),
            "bm_eye_top": len(bm_eye_top),
            "adn1": len(adn1),
            "adn2": len(adn2),
            "dng11": len(dng11),
            "dng12_all": len(dng12),
            "groom_cross_inh": len(cross_inh),
            "loom_mn9_relays_named": len(loom_mn9_relays_named),
        },
        "size_mb": round(size_mb, 3),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_META.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {OUT_BIN} ({size_mb:.3f} MB) in {summary['wall_sec']:.1f} s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
