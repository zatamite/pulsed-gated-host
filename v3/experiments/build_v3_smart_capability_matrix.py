"""Volume 3 Smart Capability & Bottleneck Matrix (Local CPU, Read-Only).

Builds a unified, machine-readable diagnostic atlas across ~48 canonical MaleCNS v1.0 functional
modules spanning 5 behavioral domains:
  1. Optic & Loom Escape
  2. CX Navigation
  3. MB Memory & Taste
  4. Grooming, Walking & Proprioception
  5. Courtship

For every module computes:
  - Bilateral counts & L/R count/in-synapse asymmetry
  - Median incoming degree & ratio vs global median (`737.0`)
  - Exact COBA `E/I`, `V_inf_hi` at `gi=0.0068 / 0.0080`, `choke_margin_mv = V_inf_hi - (-45.0)`
  - Glutamate fraction of inhibition & `delta_vinf_all_glu_exc_mv` (automatic Glu-sign trap detector)
  - Empirical Volume 1-3 status (`GO`, `CONDITIONAL_GO`, `PARTIAL`, `FAIL`, `UNTESTED`)
  - Full `M x M` 2-hop signed coupling matrix (`T_mod @ A_syn @ A_syn[:, src_mod]`, raw AND per-post-neuron)
  - Automated `top_discovery_flags` ranking choked nodes, Glu-sign traps, L/R asymmetries, and
    strongest cross-domain 2-hop couplings to guide future experiments faster.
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
for sub in ("", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from v2.engine.job52_rosters import LEGS
from v3.engine.job55_rosters import load_v32b_embodied_rosters

AUDIT61_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
JOB59_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job59_walk_phase_and_vpr6_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "v3_smart_capability_matrix.json"

E_I = -70.0
V_TH = -45.0
G_E = 0.0053
GLOBAL_DEG_MED = 737.0

EMPIRICAL_STATUS = {
    # Optic & Loom
    "L1": "PARTIAL", "L2": "GO", "L3": "GO", "Mi1": "FAIL", "Tm3": "FAIL",
    "T4a": "FAIL", "T4b": "FAIL", "T5a": "GO", "T5b": "GO", "HS": "GO", "DNp15": "GO",
    "LPLC2": "GO", "LC4": "GO", "GF": "CONDITIONAL_GO", "TTMn": "CONDITIONAL_GO", "PSI": "CONDITIONAL_GO", "DLMn_ab": "FAIL",
    # CX Navigation
    "EPG": "FAIL", "Delta7": "FAIL", "PEN_a": "PARTIAL", "PEN_b": "PARTIAL",
    "PFL3": "CONDITIONAL_GO", "R_ring_ER": "FAIL", "DNa02": "CONDITIONAL_GO", "DNa01": "UNTESTED", "DNa03": "UNTESTED",
    # MB Memory & Taste
    "KC_gamma": "UNTESTED", "KC_ab": "UNTESTED", "MBON_approach": "UNTESTED", "MBON_avoid": "UNTESTED",
    "APL": "UNTESTED", "LB3bc_sugar": "PARTIAL", "LB1ad_bitter": "UNTESTED", "MN9": "PARTIAL",
    # Grooming, Walking & Proprio
    "BM_InOm": "GO", "aDN": "GO", "oDN1_DNg97": "CONDITIONAL_GO", "BDN2_DNg100": "CONDITIONAL_GO",
    "DNg52": "CONDITIONAL_GO", "DNg16": "CONDITIONAL_GO", "DNg12_all": "GO", "MDN": "CONDITIONAL_GO",
    "CO_stance": "UNTESTED", "CO_swing": "UNTESTED", "HP_leg": "UNTESTED", "AN_all": "GO",
    "ThC_pro": "CONDITIONAL_GO", "ThC_ret": "CONDITIONAL_GO", "FTi_flex": "CONDITIONAL_GO", "FTi_ext": "CONDITIONAL_GO",
    # Courtship
    "LC10a": "UNTESTED", "P1_strict": "GO", "pIP10": "GO", "dPR1": "GO",
    "vPR6": "FAIL", "vMS11": "PARTIAL", "DNp36": "FAIL", "wing_steering_MNs": "GO",
}


def _v_inf_hi(we: float, wi: float, gi: float) -> float:
    den = G_E * we + gi * wi
    return float((gi * wi * E_I) / den) if den > 0.0 else -52.0


def main() -> None:
    t0 = time.perf_counter()
    print("[SmartMatrix] Loading MaleCNS v1.0 min_w=1 + Job 55/59/61 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    j59 = json.loads(JOB59_JSON.read_text(encoding="utf-8"))

    id_to_idx = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    nc = raw["node_class"].astype(str)
    ns = raw["node_side"].astype(str)
    node_nt = raw["node_nt"].astype(str)
    n = int(raw["n_neurons"])

    def by_type(t: str) -> np.ndarray:
        return np.where(nt == t)[0].astype(np.int64)

    def by_bids(bids: list[int]) -> np.ndarray:
        return np.array(sorted({id_to_idx[int(b)] for b in bids if int(b) in id_to_idx}), dtype=np.int64)

    def pool_mn(suf: str) -> np.ndarray:
        parts = [arr for _, s, arr in ro["mn36_order"] if s == suf]
        return np.unique(np.concatenate(parts)).astype(np.int64)

    j55_r = j55["on_pathway_and_epg_rosters"]["rosters"]
    mb_r = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]
    co_r = a61["part_a_directional_proprio"]["CO"]["directional_bodyId_rosters"]
    p1_bids = j59["part2_stage0_courtship_vpr6_blueprint"]["rosters"]["P1_strict"]["bodyIds"]
    bp42 = mcl.load_job42_blueprint()
    wsteer_idx = mcl.ids_from_records(bp42["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]["wing_steering_MNs"], id_to_idx)

    # Ordered (name, domain, idx_array)
    modules: list[tuple[str, str, np.ndarray]] = [
        # Optic & Loom
        ("L1", "optic_loom", by_type("L1")),
        ("L2", "optic_loom", by_type("L2")),
        ("L3", "optic_loom", by_type("L3")),
        ("Mi1", "optic_loom", by_type("Mi1")),
        ("Tm3", "optic_loom", by_type("Tm3")),
        ("T4a", "optic_loom", by_type("T4a")),
        ("T4b", "optic_loom", by_type("T4b")),
        ("T5a", "optic_loom", by_type("T5a")),
        ("T5b", "optic_loom", by_type("T5b")),
        ("HS", "optic_loom", by_bids(j55_r["HS"]["L"] + j55_r["HS"]["R"] + j55_r["HS"]["other"])),
        ("DNp15", "optic_loom", by_type("DNp15")),
        ("LPLC2", "optic_loom", by_type("LPLC2")),
        ("LC4", "optic_loom", by_type("LC4")),
        ("GF", "optic_loom", by_type("DNp01")),
        ("TTMn", "optic_loom", by_type("TTMn")),
        ("PSI", "optic_loom", np.unique(np.concatenate([ro["PSI_L"], ro["PSI_R"]]))),
        ("DLMn_ab", "optic_loom", ro["DLMn_ab"]),
        # CX Navigation
        ("EPG", "cx_nav", by_type("EPG")),
        ("Delta7", "cx_nav", by_type("Delta7")),
        ("PEN_a", "cx_nav", by_type("PEN_a(PEN1)")),
        ("PEN_b", "cx_nav", by_type("PEN_b(PEN2)")),
        ("PFL3", "cx_nav", by_type("PFL3")),
        ("R_ring_ER", "cx_nav", by_bids(j55_r["R_ring_ER"]["L"] + j55_r["R_ring_ER"]["R"] + j55_r["R_ring_ER"]["other"])),
        ("DNa02", "cx_nav", by_type("DNa02")),
        ("DNa01", "cx_nav", by_type("DNa01")),
        ("DNa03", "cx_nav", by_type("DNa03")),
        # MB Memory & Taste
        ("KC_gamma", "mb_taste", by_bids(mb_r["KC_gamma"]["bodyIds"])),
        ("KC_ab", "mb_taste", by_bids(mb_r["KC_ab"]["bodyIds"])),
        ("MBON_approach", "mb_taste", by_bids(mb_r["MBON_approach"]["bodyIds"])),
        ("MBON_avoid", "mb_taste", by_bids(mb_r["MBON_avoid"]["bodyIds"])),
        ("APL", "mb_taste", by_type("APL")),
        ("LB3bc_sugar", "mb_taste", by_bids(mb_r["LB3bc_sugar"]["bodyIds"])),
        ("LB1ad_bitter", "mb_taste", by_bids(mb_r["LB1ad_bitter"]["bodyIds"])),
        ("MN9", "mb_taste", by_type("MN9")),
        # Grooming, Walking & Proprio
        ("BM_InOm", "walk_groom_proprio", ro["BM_InOm_all"]),
        ("aDN", "walk_groom_proprio", ro["aDN"]),
        ("oDN1_DNg97", "walk_groom_proprio", ro["dn"]["oDN1"]),
        ("BDN2_DNg100", "walk_groom_proprio", ro["dn"]["BDN2"]),
        ("DNg52", "walk_groom_proprio", ro["extra_dns"]["DNg52"]),
        ("DNg16", "walk_groom_proprio", ro["extra_dns"]["DNg16"]),
        ("DNg12_all", "walk_groom_proprio", ro["extra_dns"]["DNg12_all"]),
        ("MDN", "walk_groom_proprio", ro["dn"]["MDN"]),
        ("CO_stance", "walk_groom_proprio", by_bids([b for l in LEGS for b in co_r[l]["stance_biased"]])),
        ("CO_swing", "walk_groom_proprio", by_bids([b for l in LEGS for b in co_r[l]["swing_biased"]])),
        ("HP_leg", "walk_groom_proprio", np.unique(np.concatenate([ro["sensory"]["HP"][l] for l in LEGS]))),
        ("AN_all", "walk_groom_proprio", ro["an_idx"]),
        ("ThC_pro", "walk_groom_proprio", pool_mn("ThC_pro")),
        ("ThC_ret", "walk_groom_proprio", pool_mn("ThC_ret")),
        ("FTi_flex", "walk_groom_proprio", pool_mn("FTi_flex")),
        ("FTi_ext", "walk_groom_proprio", pool_mn("FTi_ext")),
        # Courtship
        ("LC10a", "courtship", by_type("LC10a")),
        ("P1_strict", "courtship", by_bids(p1_bids)),
        ("pIP10", "courtship", by_type("pIP10")),
        ("dPR1", "courtship", by_type("dPR1")),
        ("vPR6", "courtship", by_type("vPR6")),
        ("vMS11", "courtship", by_type("vMS11")),
        ("DNp36", "courtship", by_type("DNp36")),
        ("wing_steering_MNs", "courtship", wsteer_idx),
    ]

    # Per-neuron E, I, Glu-in-I incoming sums (vectorized over nonzero NT_HYGIENE edges)
    pre = raw["pre"]
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    abs_sc = np.abs(sc)
    w_e_node = np.zeros(n, dtype=np.float64)
    w_i_node = np.zeros(n, dtype=np.float64)
    w_glu_node = np.zeros(n, dtype=np.float64)
    pos_m = sc > 0.0
    neg_m = sc < 0.0
    glu_m = neg_m & (node_nt[pre] == "glutamate")
    np.add.at(w_e_node, post[pos_m], abs_sc[pos_m])
    np.add.at(w_i_node, post[neg_m], abs_sc[neg_m])
    np.add.at(w_glu_node, post[glu_m], abs_sc[glu_m])
    deg_in_node = w_e_node + w_i_node

    nodes_out: list[dict[str, Any]] = []
    for name, dom, idx in modules:
        cnt = int(len(idx))
        if cnt == 0:
            nodes_out.append({"name": name, "domain": dom, "n_neurons": 0, "status": EMPIRICAL_STATUS.get(name, "UNTESTED")})
            continue
        nl = int((ns[idx] == "L").sum())
        nr = int((ns[idx] == "R").sum())
        lr_c = abs(nl - nr) / max(1, nl + nr) if (nl + nr) > 0 else 0.0
        l_in = float(deg_in_node[idx[ns[idx] == "L"]].sum()) if nl > 0 else 0.0
        r_in = float(deg_in_node[idx[ns[idx] == "R"]].sum()) if nr > 0 else 0.0
        lr_s = abs(l_in - r_in) / max(1.0, l_in + r_in) if (l_in + r_in) > 0 else 0.0

        we = float(w_e_node[idx].sum())
        wi = float(w_i_node[idx].sum())
        wg = float(w_glu_node[idx].sum())
        ei = (we / wi) if wi > 0 else None
        v68 = _v_inf_hi(we, wi, 0.0068)
        v80 = _v_inf_hi(we, wi, 0.0080)
        v80_glu_exc = _v_inf_hi(we + wg, max(0.0, wi - wg), 0.0080)
        d_glu = v80_glu_exc - v80
        med_deg = float(np.median(deg_in_node[idx]))

        nodes_out.append({
            "name": name,
            "domain": dom,
            "status": EMPIRICAL_STATUS.get(name, "UNTESTED"),
            "n_neurons": cnt,
            "n_L": nl,
            "n_R": nr,
            "lr_count_asym": round(float(lr_c), 4),
            "lr_in_syn_asym": round(float(lr_s), 4),
            "median_in_deg": round(med_deg, 1),
            "deg_ratio_vs_global": round(med_deg / GLOBAL_DEG_MED, 3),
            "W_E_total": round(we, 1),
            "W_I_total": round(wi, 1),
            "W_Glu_in_I_total": round(wg, 1),
            "E_over_I": round(float(ei), 4) if ei is not None else None,
            "V_inf_hi_gi0068_mv": round(v68, 2),
            "V_inf_hi_gi0080_mv": round(v80, 2),
            "choke_margin_mv": round(v80 - V_TH, 2),
            "glu_frac_of_inh": round(float(wg / wi), 4) if wi > 0 else 0.0,
            "delta_vinf_all_glu_exc_mv": round(d_glu, 2),
        })

    # Exact M x M 2-hop signed coupling matrix: (T_mod @ A_syn) @ (A_syn @ S_mod)
    print("[SmartMatrix] Computing M x M 2-hop signed coupling matrix...", flush=True)
    M = len(modules)
    A_syn = sp.csr_matrix((sc, (post, pre)), shape=(n, n), dtype=np.float64)
    A_syn.sum_duplicates()

    r_t, c_t, v_t = [], [], []
    r_s, c_s, v_s = [], [], []
    for mi, (_, _, idx) in enumerate(modules):
        for ni in idx:
            r_t.append(mi); c_t.append(int(ni)); v_t.append(1.0)
            r_s.append(int(ni)); c_s.append(mi); v_s.append(1.0)
    T_mod = sp.csr_matrix((v_t, (r_t, c_t)), shape=(M, n), dtype=np.float64)
    S_mod = sp.csr_matrix((v_s, (r_s, c_s)), shape=(n, M), dtype=np.float64)

    H1_mat = (T_mod @ A_syn).tocsr()          # (M, N)
    AS_mat = (A_syn @ S_mod).tocsr()          # (N, M)
    C2_raw = (H1_mat @ AS_mat).toarray()      # (M, M): post (row) x pre (col)
    post_counts = np.array([max(1, len(idx)) for _, _, idx in modules], dtype=np.float64)
    C2_per_post = C2_raw / post_counts[:, None]

    # Automated discovery flags
    choked = sorted([x for x in nodes_out if x.get("n_neurons", 0) > 0 and x["V_inf_hi_gi0080_mv"] < V_TH], key=lambda x: x["V_inf_hi_gi0080_mv"])
    glu_traps = sorted([x for x in nodes_out if x.get("n_neurons", 0) > 0 and x["delta_vinf_all_glu_exc_mv"] >= 3.0 and x["V_inf_hi_gi0080_mv"] < -43.0], key=lambda x: -x["delta_vinf_all_glu_exc_mv"])
    lr_traps = sorted([x for x in nodes_out if x.get("n_neurons", 0) > 0 and (x["lr_count_asym"] >= 0.20 or x["lr_in_syn_asym"] >= 0.25)], key=lambda x: -max(x["lr_count_asym"], x["lr_in_syn_asym"]))

    cross_pairs = []
    for ri, (rn, rdom, ridx) in enumerate(modules):
        for ci, (cn, cdom, cidx) in enumerate(modules):
            if rdom == cdom or len(ridx) == 0 or len(cidx) == 0:
                continue
            val_pp = float(C2_per_post[ri, ci])
            if abs(val_pp) < 1.0:
                continue
            cross_pairs.append({
                "src": cn, "src_domain": cdom,
                "dst": rn, "dst_domain": rdom,
                "dst_status": EMPIRICAL_STATUS.get(rn, "UNTESTED"),
                "signed_2hop_raw": round(float(C2_raw[ri, ci]), 1),
                "signed_2hop_per_post": round(val_pp, 2),
                "abs_per_post": abs(val_pp),
            })
    cross_pairs.sort(key=lambda x: -x["abs_per_post"])

    # Suggested high-leverage untested/failing interventions
    suggestions = []
    for x in glu_traps[:8]:
        suggestions.append({
            "node": x["name"], "status": x["status"], "type": "glu_sign_probe",
            "reason": f"V_inf_hi={x['V_inf_hi_gi0080_mv']} mV, flipping Glu lifts by +{x['delta_vinf_all_glu_exc_mv']} mV",
        })
    for x in choked[:8]:
        if all(s["node"] != x["name"] for s in suggestions):
            suggestions.append({
                "node": x["name"], "status": x["status"], "type": "tonic_or_disinhibition_probe",
                "reason": f"V_inf_hi={x['V_inf_hi_gi0080_mv']} mV (E/I={x['E_over_I']}, margin={x['choke_margin_mv']} mV)",
            })
    for x in lr_traps[:5]:
        suggestions.append({
            "node": x["name"], "status": x["status"], "type": "lr_asymmetry_check",
            "reason": f"L/R count={x['n_L']}/{x['n_R']} (asym={x['lr_count_asym']}), in_syn_asym={x['lr_in_syn_asym']}",
        })

    # ------------------------------------------------------------------
    # Pattern Discovery (empirical GO vs FAIL + unbiased DN hunter + hubs)
    # ------------------------------------------------------------------
    go_nodes = [x for x in nodes_out if x.get("n_neurons", 0) > 0 and x["status"] in ("GO", "CONDITIONAL_GO")]
    fail_nodes = [x for x in nodes_out if x.get("n_neurons", 0) > 0 and x["status"] == "FAIL"]
    feat_keys = ("V_inf_hi_gi0080_mv", "E_over_I", "glu_frac_of_inh", "delta_vinf_all_glu_exc_mv", "deg_ratio_vs_global", "lr_in_syn_asym")
    feature_sep: dict[str, Any] = {}
    for fk in feat_keys:
        gv = np.array([float(x[fk]) for x in go_nodes if x.get(fk) is not None], dtype=np.float64)
        fv = np.array([float(x[fk]) for x in fail_nodes if x.get(fk) is not None], dtype=np.float64)
        if len(gv) >= 2 and len(fv) >= 2:
            mw = stats.mannwhitneyu(gv, fv, alternative="two-sided")
            auroc = float(mw.statistic / (len(gv) * len(fv)))
            feature_sep[fk] = {
                "n_go_cond": int(len(gv)), "n_fail": int(len(fv)),
                "median_go_cond": round(float(np.median(gv)), 4),
                "median_fail": round(float(np.median(fv)), 4),
                "auroc_go_gt_fail": round(auroc, 4),
                "abs_sep_from_0.5": round(abs(auroc - 0.5), 4),
                "mannwhitney_p": float(mw.pvalue),
            }
    feature_sep_ranked = dict(sorted(feature_sep.items(), key=lambda kv: -kv[1]["abs_sep_from_0.5"]))

    # Unbiased DN sweet-spot hunter across ALL bilateral descending_neuron types in MaleCNS
    tested_dn_types = {
        "DNg97", "DNg100", "DNg52", "DNg16", "DNb08", "DNbe003", "DNg96", "DNpe002", "DNge079",
        "DNg11", "DNg12", "DNg12_a", "DNg12_b", "DNg12_c", "DNg12_d", "DNg12_e", "DNg38",
        "DNge011", "MDN", "DNp09", "DNp01", "DNp03", "DNp04", "DNp15", "DNp36", "DNa02",
        "DNa01", "DNa03", "pIP10", "pMP2", "aDN1", "aDN2", "DNge078", "DNg62",
    }
    dn_all_mask = raw["node_superclass"] == "descending_neuron"
    dn_types_map: dict[str, list[int]] = {}
    for i in np.where(dn_all_mask)[0]:
        ty = str(nt[int(i)])
        if ty and ty != "<untyped>":
            dn_types_map.setdefault(ty, []).append(int(i))

    # Build motor pool matrix (7 targets: ThC_pro, ThC_ret, CTr_lev, CTr_dep, FTi_flex, FTi_ext, wing_steer)
    m_targets = [
        ("ThC_pro", pool_mn("ThC_pro")),
        ("ThC_ret", pool_mn("ThC_ret")),
        ("CTr_lev", pool_mn("CTr_lev")),
        ("CTr_dep", pool_mn("CTr_dep_full")),
        ("FTi_flex", pool_mn("FTi_flex")),
        ("FTi_ext", pool_mn("FTi_ext")),
        ("wing_steer", wsteer_idx),
    ]
    rm_i, cm_i, vm_i = [], [], []
    for k, (_, arr) in enumerate(m_targets):
        for ni in arr:
            rm_i.append(k); cm_i.append(int(ni)); vm_i.append(1.0)
    M_hunt = sp.csr_matrix((vm_i, (rm_i, cm_i)), shape=(len(m_targets), n), dtype=np.float64)
    MH1 = (M_hunt @ A_syn).tocsr()
    MH2 = (MH1 @ A_syn).tocsr()

    bilat_dn_indices = []
    bilat_dn_meta = []
    for ty, idxs in dn_types_map.items():
        if len(idxs) < 2:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        nl = int((ns[arr] == "L").sum())
        nr = int((ns[arr] == "R").sum())
        if nl < 1 or nr < 1:
            continue
        l_in = float(deg_in_node[arr[ns[arr] == "L"]].sum())
        r_in = float(deg_in_node[arr[ns[arr] == "R"]].sum())
        lr_s = abs(l_in - r_in) / max(1.0, l_in + r_in)
        we = float(w_e_node[arr].sum())
        wi = float(w_i_node[arr].sum())
        v80 = _v_inf_hi(we, wi, 0.0080)
        med_d = float(np.median(deg_in_node[arr]))
        is_tested = (ty in tested_dn_types) or ty.startswith("DNg12")
        bilat_dn_indices.append(arr)
        bilat_dn_meta.append((ty, len(arr), nl, nr, lr_s, v80, med_d, is_tested))

    untested_candidates = []
    all_bilat_count = len(bilat_dn_meta)
    for arr, (ty, cnt, nl, nr, lr_s, v80, med_d, is_tested) in zip(bilat_dn_indices, bilat_dn_meta):
        if is_tested or v80 <= -42.0 or lr_s >= 0.20:
            continue
        h1_v = np.asarray(MH1[:, arr].sum(axis=1)).ravel() / max(1, cnt)
        h2_v = np.asarray(MH2[:, arr].sum(axis=1)).ravel() / max(1, cnt)
        leg_h2 = h2_v[:6]
        leg_abs = float(np.abs(leg_h2).sum())
        w_abs = float(abs(h2_v[6]))
        # Propulsion score: ThC_ret + CTr_dep + FTi_flex net vs antagonists, or strong unilateral wing steering
        pro_ret_net = float(leg_h2[1] - leg_h2[0])
        flx_ext_net = float(leg_h2[4] - leg_h2[5])
        dom_idx = int(np.argmax(np.abs(h2_v)))
        dom_target = m_targets[dom_idx][0]
        score = float(leg_abs + 0.5 * w_abs)
        untested_candidates.append({
            "type": ty, "n": cnt, "n_L": nl, "n_R": nr,
            "lr_in_syn_asym": round(lr_s, 4),
            "V_inf_hi_gi0080_mv": round(v80, 2),
            "median_in_deg": round(med_d, 1),
            "dom_2hop_target": dom_target,
            "dom_2hop_sign": "+" if h2_v[dom_idx] >= 0 else "-",
            "leg_2hop_abs_per_dn": round(leg_abs, 1),
            "wing_2hop_per_dn": round(float(h2_v[6]), 1),
            "h1_sum_abs_per_dn": round(float(np.abs(h1_v).sum()), 1),
            "h2_by_target_per_dn": {m_targets[k][0]: round(float(h2_v[k]), 1) for k in range(7)},
            "pro_ret_diff_per_dn": round(pro_ret_net, 1),
            "flx_ext_diff_per_dn": round(flx_ext_net, 1),
            "sweet_spot_score": round(score, 1),
        })
    untested_candidates.sort(key=lambda x: -x["sweet_spot_score"])
    top12_untested_dns = untested_candidates[:12]

    # Cross-domain conflict hubs (|2-hop per post| > 500 into >= 2 distinct other domains)
    hub_hits = []
    for ci, (cn, cdom, cidx) in enumerate(modules):
        if len(cidx) == 0:
            continue
        dom_best: dict[str, dict[str, Any]] = {}
        for ri, (rn, rdom, ridx) in enumerate(modules):
            if rdom == cdom or len(ridx) == 0:
                continue
            vpp = float(C2_per_post[ri, ci])
            if abs(vpp) > 500.0:
                if rdom not in dom_best or abs(vpp) > abs(dom_best[rdom]["signed_2hop_per_post"]):
                    dom_best[rdom] = {"dst": rn, "domain": rdom, "signed_2hop_per_post": round(vpp, 1)}
        if len(dom_best) >= 2:
            tot_abs = sum(abs(v["signed_2hop_per_post"]) for v in dom_best.values())
            hub_hits.append({
                "hub": cn, "home_domain": cdom, "status": EMPIRICAL_STATUS.get(cn, "UNTESTED"),
                "n_other_domains_gt500": len(dom_best),
                "sum_peak_abs_per_post": round(tot_abs, 1),
                "strongest_targets_by_domain": list(dom_best.values()),
            })
    hub_hits.sort(key=lambda x: (-x["n_other_domains_gt500"], -x["sum_peak_abs_per_post"]))

    out = {
        "schema_version": "v3_smart_capability_matrix_v2",
        "dataset": "malecns_v1.0_traced_only",
        "n_modules": M,
        "coba_ref": {"g_e": G_E, "gi_sweep": [0.0068, 0.0080], "E_i": E_I, "V_th": V_TH, "global_deg_med": GLOBAL_DEG_MED},
        "module_names": [m[0] for m in modules],
        "nodes": nodes_out,
        "coupling_2hop_signed_raw": [[round(float(v), 1) for v in row] for row in C2_raw],
        "coupling_2hop_signed_per_post": [[round(float(v), 2) for v in row] for row in C2_per_post],
        "top_discovery_flags": {
            "choked_nodes": [{"name": x["name"], "domain": x["domain"], "status": x["status"], "E_over_I": x["E_over_I"], "V_inf_hi_gi0080_mv": x["V_inf_hi_gi0080_mv"], "margin_mv": x["choke_margin_mv"]} for x in choked],
            "glu_sign_traps": [{"name": x["name"], "domain": x["domain"], "status": x["status"], "V_inf_hi_gi0080_mv": x["V_inf_hi_gi0080_mv"], "delta_vinf_all_glu_exc_mv": x["delta_vinf_all_glu_exc_mv"], "glu_frac_of_inh": x["glu_frac_of_inh"]} for x in glu_traps],
            "lr_asymmetry_traps": [{"name": x["name"], "domain": x["domain"], "n_L": x["n_L"], "n_R": x["n_R"], "lr_count_asym": x["lr_count_asym"], "lr_in_syn_asym": x["lr_in_syn_asym"]} for x in lr_traps],
            "strongest_cross_domain_couplings": [{k: v for k, v in x.items() if k != "abs_per_post"} for x in cross_pairs[:20]],
            "ranked_next_probes": suggestions,
        },
        "pattern_discovery": {
            "go_vs_fail_feature_separation": feature_sep_ranked,
            "unbiased_dn_sweet_spot_hunter": {
                "n_bilateral_dn_types_scanned": all_bilat_count,
                "n_untested_sweet_spot_dns": len(untested_candidates),
                "criteria": "n>=2, n_L>=1, n_R>=1, V_inf_hi_gi0080 > -42.0 mV, lr_in_syn_asym < 0.20, untested",
                "top_12_untested_dns": top12_untested_dns,
            },
            "cross_domain_conflict_hubs": hub_hits[:15],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[SmartMatrix] Saved -> {OUT_JSON} (M={M}, elapsed={out['elapsed_sec']:.2f}s)")
    print(f"  choked={len(choked)}, glu_traps={len(glu_traps)}, lr_traps={len(lr_traps)}, bilat_dns={all_bilat_count}, sweet_untested={len(untested_candidates)}")
    print("  GO/COND vs FAIL feature separation (ranked by |AUROC-0.5|):")
    for fk, fv in feature_sep_ranked.items():
        print(f"    {fk:26s}: med_GO={fv['median_go_cond']:+7.3f} vs med_FAIL={fv['median_fail']:+7.3f} | AUROC={fv['auroc_go_gt_fail']:.3f} p={fv['mannwhitney_p']:.4g}")
    print("  Top 8 UNTESTED sweet-spot bilateral DNs:")
    for d in top12_untested_dns[:8]:
        print(f"    {d['type']:10s} (n={d['n']:2d}, Vhi={d['V_inf_hi_gi0080_mv']:+5.1f}mV, asym={d['lr_in_syn_asym']:.3f}) -> {d['dom_2hop_sign']}{d['dom_2hop_target']:10s} (leg={d['leg_2hop_abs_per_dn']:.0f}, wing={d['wing_2hop_per_dn']:+.0f})")
    print(f"  Top 5 Cross-domain conflict hubs (n={len(hub_hits)}):")
    for h in hub_hits[:5]:
        print(f"    {h['hub']:14s} ({h['home_domain']:18s}) -> {h['n_other_domains_gt500']} domains, sum={h['sum_peak_abs_per_post']:.0f}")


if __name__ == "__main__":
    main()
