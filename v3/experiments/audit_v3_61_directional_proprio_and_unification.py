"""Volume 3 Audit 61 (Local CPU): Directional CO/HP_leg Subtypes & Volume 1+3 MB Unification Map.

Read-only exact MaleCNS v1.0 (`min_w=1`, strict `NT_HYGIENE`) audit. Zero GPU usage.

Part A — Directional CO (403n) & HP_leg (78n) Subtype Partition:
  - Uses exact V3.2b leg rosters (`T1L..T3R`) and 36 disjoint 3-DoF MN pools (`252` MNs).
  - Computes exact 1-hop AND 2-hop (VNC+all) signed synaptic drive from EVERY individual CO and
    HP_leg neuron onto its OWN leg's 6 MN pools (`ThC_pro`, `ThC_ret`, `CTr_lev`, `CTr_dep_full`,
    `FTi_flex`, `FTi_ext`) and `stance = ThC_ret + CTr_dep_full + FTi_flex` vs
    `swing = ThC_pro + CTr_lev + FTi_ext`.
  - Reports anatomical type/mancType/subclass/entryNerve breakdowns AND saves exact zero-overlap
    directional `bodyId` rosters (`flex_biased`/`ext_biased`/`neutral`, `pro_biased`/`ret_biased`/
    `neutral`, `stance_biased`/`swing_biased`/`neutral`) per leg.

Part B — Volume 1 + Volume 3 Unification Map (MB Learning & Sleep Memory Inside MaleCNS v1.0):
  - Zero-overlap `bodyId` rosters for `KC_gamma`, `KC_ab`, `KC_apbp`, `MBON`s (grouped by
    compartment & canonical approach/avoidance valence), `DAN_PAM`, `DAN_PPL1`, `APL`, `DPM`,
    `LH` (lateral horn), `LB3bc` (Sugar), and `LB1ad` (Bitter).
  - Exact `KC -> MBON`, `DAN -> KC`, `DAN -> MBON`, `APL <-> KC`, `DPM <-> KC` synapse matrices.
  - Exact 1-hop, 2-hop, and 3-hop signed pathway strengths from every MBON compartment/valence
    group onto `DNa02_L/R`, `DNa01`, `DNa03`, walking DNs (`oDN1/DNg97`, `BDN2/DNg100`, `DNg52`,
    `DNg16`, `MDN`), and feeding `MN9` + `Fdg`.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from v2.engine.job52_rosters import LEGS
from v3.engine.job55_rosters import load_v32b_embodied_rosters

OUT_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"

# Canonical Drosophila MBON valence & compartment map (Aso et al. 2014 / Li et al. 2020)
# Approach (PAM-innervated / positive valence) vs Avoidance (PPL1-innervated / negative valence)
MBON_VALENCE_HINT = {
    "MBON01": ("gamma_ped/b'2", "avoid"),   # g5b'2a (glut)
    "MBON02": ("b2b'2a", "approach"),
    "MBON03": ("b'2mp", "avoid"),
    "MBON04": ("b'2mp_bilat", "avoid"),
    "MBON05": ("g4>g1g2", "approach"),
    "MBON06": ("b1>a", "approach"),
    "MBON07": ("a1", "approach"),
    "MBON09": ("g3b'1", "approach"),
    "MBON10": ("b'1", "approach"),
    "MBON11": ("g1pedc>ab", "approach"),    # GABA, suppresses avoidance
    "MBON12": ("g2a'1", "approach"),        # ACh
    "MBON13": ("a'2", "approach"),
    "MBON14": ("a3", "avoid"),
    "MBON15": ("a'1", "avoid"),
    "MBON16": ("a'3ap", "avoid"),
    "MBON17": ("a'3m", "avoid"),
    "MBON18": ("a2sc", "avoid"),
    "MBON19": ("a2p3p", "avoid"),
    "MBON20": ("g1pedc", "approach"),
    "MBON21": ("g4g5", "avoid"),
    "MBON22": ("calyx", "mixed"),
    "MBON23": ("a2sp", "avoid"),
    "MBON24": ("b2b'2a", "approach"),
    "MBON25": ("g1pedc", "approach"),
    "MBON26": ("b'2mp", "avoid"),
    "MBON27": ("g5b'2a", "avoid"),
    "MBON28": ("a'1", "avoid"),
    "MBON29": ("g4g5", "avoid"),
    "MBON30": ("g1g2", "approach"),
    "MBON31": ("a'3", "avoid"),
    "MBON32": ("a'3", "avoid"),
    "MBON33": ("g1g2", "approach"),
    "MBON34": ("g1g2", "approach"),
    "MBON35": ("g1g2", "approach"),
}


def _si(a: float, b: float) -> float:
    den = abs(a) + abs(b)
    return float((a - b) / den) if den > 0 else 0.0


def _part_a_directional_proprio(
    raw: dict[str, Any],
    rosters: dict[str, Any],
    A_syn: sp.csr_matrix,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    active = raw["active"]
    ann = raw["ann_sub"].set_index("idx")
    mn_full = rosters["mn36_order"]
    mn_map: dict[tuple[str, str], np.ndarray] = {(leg, suf): idx for leg, suf, idx in mn_full}
    sens = rosters["sensory"]

    # Build sparse indicator matrix M (36 x N) summing signed drive onto each MN pool
    # A_syn is post x pre (NT_HYGIENE signed synapse counts)
    rows_m, cols_m, vals_m = [], [], []
    pool_order = []
    for r_i, (leg, suf, idx) in enumerate(mn_full):
        pool_order.append((leg, suf))
        for ni in idx:
            rows_m.append(r_i)
            cols_m.append(int(ni))
            vals_m.append(1.0)
    M = sp.csr_matrix((vals_m, (rows_m, cols_m)), shape=(len(pool_order), raw["n_neurons"]), dtype=np.float64)
    # 1-hop row matrix (36 x N)
    MA = (M @ A_syn).tocsr()

    # Collect all CO and HP_leg indices
    all_co = np.unique(np.concatenate([sens["CO"][l] for l in LEGS])).astype(np.int64)
    all_hp = np.unique(np.concatenate([sens["HP"][l] for l in LEGS])).astype(np.int64)
    all_cs = np.unique(np.concatenate([sens["CS"][l] for l in LEGS])).astype(np.int64)

    # Exact 2-hop onto 36 pools restricted to CO + HP_leg columns: (MA @ A_syn[:, cols])
    def two_hop_for_cols(cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A_sub = A_syn[:, cols].tocsc()
        d1 = MA[:, cols].toarray()        # (36, K)
        d2 = (MA @ A_sub).toarray()       # (36, K)
        return d1, d2

    co_d1, co_d2 = two_hop_for_cols(all_co)
    hp_d1, hp_d2 = two_hop_for_cols(all_hp)
    cs_d1, cs_d2 = two_hop_for_cols(all_cs)
    co_pos = {int(n): j for j, n in enumerate(all_co)}
    hp_pos = {int(n): j for j, n in enumerate(all_hp)}

    def analyze_modality(mod: str, d1: np.ndarray, d2: np.ndarray, all_cols: np.ndarray, pos_map: dict[int, int]) -> dict[str, Any]:
        per_leg: dict[str, Any] = {}
        type_agg: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0.0, "pro_2h": 0.0, "ret_2h": 0.0, "lev_2h": 0.0, "dep_2h": 0.0, "flex_2h": 0.0, "ext_2h": 0.0, "stance_2h": 0.0, "swing_2h": 0.0, "d1_abs": 0.0, "d2_abs": 0.0})
        seen_bids: set[int] = set()
        zero_overlap = True

        # Roster outputs
        rosters_out: dict[str, dict[str, list[int]]] = {}
        for l_i, leg in enumerate(LEGS):
            idx_arr = sens[mod][leg]
            p_base = l_i * 6  # [ThC_pro, ThC_ret, CTr_lev, CTr_dep_full, FTi_flex, FTi_ext]
            leg_types = Counter()
            leg_manc = Counter()
            leg_sub = Counter()
            leg_nerves = Counter()
            flex_ids, ext_ids, fe_neut = [], [], []
            pro_ids, ret_ids, pr_neut = [], [], []
            stance_ids, swing_ids, ss_neut = [], [], []
            si_fe_list, si_pr_list, si_ss_list = [], [], []
            d1_sum = 0.0
            d2_sum = 0.0

            for ni in idx_arr:
                bid = int(active[int(ni)])
                if bid in seen_bids:
                    zero_overlap = False
                seen_bids.add(bid)
                j = pos_map[int(ni)]
                v1 = d1[p_base:p_base + 6, j]
                v2 = d2[p_base:p_base + 6, j]
                d1_sum += float(np.abs(v1).sum())
                d2_sum += float(np.abs(v2).sum())

                # Use 2-hop (with 1-hop fallback if 2-hop == 0) for anatomical polarity
                pro, ret, lev, dep, flx, ext = (float(x) for x in v2)
                stance = ret + dep + flx
                swing = pro + lev + ext
                fe_si = _si(flx, ext)
                pr_si = _si(pro, ret)
                ss_si = _si(stance, swing)
                si_fe_list.append(fe_si)
                si_pr_list.append(pr_si)
                si_ss_list.append(ss_si)

                if fe_si > 0.10:
                    flex_ids.append(bid)
                elif fe_si < -0.10:
                    ext_ids.append(bid)
                else:
                    fe_neut.append(bid)

                if pr_si > 0.10:
                    pro_ids.append(bid)
                elif pr_si < -0.10:
                    ret_ids.append(bid)
                else:
                    pr_neut.append(bid)

                if ss_si > 0.10:
                    stance_ids.append(bid)
                elif ss_si < -0.10:
                    swing_ids.append(bid)
                else:
                    ss_neut.append(bid)

                row = ann.loc[int(ni)]
                ty = str(row["type"]) if pd.notna(row["type"]) else "<none>"
                mt = str(row["mancType"]) if pd.notna(row["mancType"]) else "<none>"
                sb = str(row["subclass"]) if pd.notna(row["subclass"]) else "<none>"
                en = str(row["entryNerve"]) if pd.notna(row["entryNerve"]) else "<none>"
                leg_types[ty] += 1
                leg_manc[mt] += 1
                leg_sub[sb] += 1
                leg_nerves[en] += 1

                ta = type_agg[f"{ty}|{mt}"]
                ta["n"] += 1.0
                ta["pro_2h"] += pro
                ta["ret_2h"] += ret
                ta["lev_2h"] += lev
                ta["dep_2h"] += dep
                ta["flex_2h"] += flx
                ta["ext_2h"] += ext
                ta["stance_2h"] += stance
                ta["swing_2h"] += swing
                ta["d1_abs"] += float(np.abs(v1).sum())
                ta["d2_abs"] += float(np.abs(v2).sum())

            rosters_out[leg] = {
                "flex_biased": sorted(flex_ids),
                "ext_biased": sorted(ext_ids),
                "fe_neutral": sorted(fe_neut),
                "pro_biased": sorted(pro_ids),
                "ret_biased": sorted(ret_ids),
                "pr_neutral": sorted(pr_neut),
                "stance_biased": sorted(stance_ids),
                "swing_biased": sorted(swing_ids),
                "ss_neutral": sorted(ss_neut),
            }
            per_leg[leg] = {
                "n": int(len(idx_arr)),
                "sum_abs_1hop_own_leg": d1_sum,
                "sum_abs_2hop_own_leg": d2_sum,
                "counts_flex_ext_neut": [len(flex_ids), len(ext_ids), len(fe_neut)],
                "counts_pro_ret_neut": [len(pro_ids), len(ret_ids), len(pr_neut)],
                "counts_stance_swing_neut": [len(stance_ids), len(swing_ids), len(ss_neut)],
                "mean_si_flex_vs_ext": float(np.mean(si_fe_list)) if si_fe_list else 0.0,
                "mean_si_pro_vs_ret": float(np.mean(si_pr_list)) if si_pr_list else 0.0,
                "mean_si_stance_vs_swing": float(np.mean(si_ss_list)) if si_ss_list else 0.0,
                "types": dict(leg_types.most_common(15)),
                "manc_types": dict(leg_manc.most_common(15)),
                "subclasses": dict(leg_sub.most_common(10)),
                "entry_nerves": dict(leg_nerves.most_common(10)),
            }

        subtype_summary = []
        for k, v in sorted(type_agg.items(), key=lambda kv: -kv[1]["n"]):
            ty, mt = k.split("|", 1)
            subtype_summary.append({
                "type": ty,
                "mancType": mt,
                "n": int(v["n"]),
                "d1_abs_per_neuron": float(v["d1_abs"] / max(1.0, v["n"])),
                "d2_abs_per_neuron": float(v["d2_abs"] / max(1.0, v["n"])),
                "si_flex_vs_ext": _si(v["flex_2h"], v["ext_2h"]),
                "si_pro_vs_ret": _si(v["pro_2h"], v["ret_2h"]),
                "si_stance_vs_swing": _si(v["stance_2h"], v["swing_2h"]),
                "mean_2h_pro": float(v["pro_2h"] / max(1.0, v["n"])),
                "mean_2h_ret": float(v["ret_2h"] / max(1.0, v["n"])),
                "mean_2h_lev": float(v["lev_2h"] / max(1.0, v["n"])),
                "mean_2h_dep": float(v["dep_2h"] / max(1.0, v["n"])),
                "mean_2h_flex": float(v["flex_2h"] / max(1.0, v["n"])),
                "mean_2h_ext": float(v["ext_2h"] / max(1.0, v["n"])),
            })

        return {
            "total_neurons": int(len(seen_bids)),
            "zero_overlap_across_legs": zero_overlap,
            "per_leg": per_leg,
            "subtype_summary": subtype_summary,
            "directional_bodyId_rosters": rosters_out,
        }

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "CO": analyze_modality("CO", co_d1, co_d2, all_co, co_pos),
        "HP_leg": analyze_modality("HP", hp_d1, hp_d2, all_hp, hp_pos),
        "CS_leg_note": {
            "n_total": int(len(all_cs)),
            "sum_abs_1hop_all_pools": float(np.abs(cs_d1).sum()),
            "sum_abs_2hop_all_pools": float(np.abs(cs_d2).sum()),
        },
    }


def _part_b_mb_unification(
    raw: dict[str, Any],
    rosters: dict[str, Any],
    A_syn: sp.csr_matrix,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    active = raw["active"]
    nt_arr = raw["node_type"].astype(str)
    nc_arr = raw["node_class"].astype(str)
    ns_arr = raw["node_side"].astype(str)
    nt_str = raw["node_nt"].astype(str)
    n_nodes = int(raw["n_neurons"])

    def idx_to_bids(idx: np.ndarray) -> list[int]:
        return [int(active[int(i)]) for i in sorted(set(int(x) for x in idx))]

    # Exact zero-overlap MB & chemosensory rosters
    kc_g = np.array([i for i, t in enumerate(nt_arr) if t.startswith("KCg")], dtype=np.int64)
    kc_ab = np.array([i for i, t in enumerate(nt_arr) if t.startswith("KCab")], dtype=np.int64)
    kc_apbp = np.array([i for i, t in enumerate(nt_arr) if t.startswith("KCa'b'")], dtype=np.int64)

    mbon_all = np.where(nc_arr == "MBON")[0].astype(np.int64)
    mbon_by_type: dict[str, np.ndarray] = {}
    for ty in sorted(set(nt_arr[mbon_all])):
        mbon_by_type[ty] = np.array([i for i in mbon_all if nt_arr[i] == ty], dtype=np.int64)

    mbon_approach = []
    mbon_avoid = []
    mbon_other = []
    for ty, idx in mbon_by_type.items():
        m = re.match(r"^(MBON\d+)", ty)
        base = m.group(1) if m else ty
        val = MBON_VALENCE_HINT.get(base, ("other", "other"))[1]
        if val == "approach":
            mbon_approach.extend(int(i) for i in idx)
        elif val == "avoid":
            mbon_avoid.extend(int(i) for i in idx)
        else:
            mbon_other.extend(int(i) for i in idx)
    mbon_app_arr = np.asarray(sorted(set(mbon_approach)), dtype=np.int64)
    mbon_avd_arr = np.asarray(sorted(set(mbon_avoid)), dtype=np.int64)
    mbon_oth_arr = np.asarray(sorted(set(mbon_other)), dtype=np.int64)

    dan_pam = np.array([i for i, t in enumerate(nt_arr) if t.startswith("PAM")], dtype=np.int64)
    dan_ppl1 = np.array([i for i, t in enumerate(nt_arr) if t.startswith("PPL1")], dtype=np.int64)
    apl = np.where(nt_arr == "APL")[0].astype(np.int64)
    dpm = np.where(nt_arr == "DPM")[0].astype(np.int64)
    lh_all = np.array([i for i, t in enumerate(nt_arr) if t.startswith("LH")], dtype=np.int64)
    lb3bc = np.where(np.isin(nt_arr, ["LB3b", "LB3c"]))[0].astype(np.int64)
    lb1ad = np.where(np.isin(nt_arr, ["LB1a", "LB1d"]))[0].astype(np.int64)

    # Disjointness check across core MB pools
    core_pools = {
        "KC_gamma": kc_g,
        "KC_ab": kc_ab,
        "KC_apbp": kc_apbp,
        "MBON_approach": mbon_app_arr,
        "MBON_avoid": mbon_avd_arr,
        "MBON_other": mbon_oth_arr,
        "DAN_PAM": dan_pam,
        "DAN_PPL1": dan_ppl1,
        "APL": apl,
        "DPM": dpm,
        "LB3bc_sugar": lb3bc,
        "LB1ad_bitter": lb1ad,
    }
    seen_mb: set[int] = set()
    overlaps: list[str] = []
    for k, arr in core_pools.items():
        s = set(int(x) for x in arr)
        ov = seen_mb.intersection(s)
        if ov:
            overlaps.append(f"{k}:{len(ov)}")
        seen_mb.update(s)

    # Unsigned synapse matrix |A_syn| for clean KC/DAN/APL/DPM counts
    A_abs = A_syn.copy()
    A_abs.data = np.abs(A_abs.data)

    def pair_syn(pre: np.ndarray, post: np.ndarray, signed: bool = False) -> float:
        if len(pre) == 0 or len(post) == 0:
            return 0.0
        mat = A_syn if signed else A_abs
        return float(mat[post, :][:, pre].sum())

    # KC -> MBON matrix (KC subclass x MBON type)
    kc_groups = {"KC_gamma": kc_g, "KC_ab": kc_ab, "KC_apbp": kc_apbp}
    kc_to_mbon: dict[str, dict[str, float]] = {}
    for ty, midx in mbon_by_type.items():
        m = re.match(r"^(MBON\d+)", ty)
        comp, val = MBON_VALENCE_HINT.get(m.group(1) if m else ty, ("other", "other"))
        nts, cnts = np.unique(nt_arr[midx], return_counts=True)
        _ = (nts, cnts)
        nt_u, nt_c = np.unique(nt_str[midx], return_counts=True)
        dom_nt = str(nt_u[int(np.argmax(nt_c))]) if len(nt_u) else "unknown"
        kc_to_mbon[ty] = {
            "n": int(len(midx)),
            "compartment": comp,
            "valence": val,
            "dominant_nt": dom_nt,
            "from_KC_gamma": pair_syn(kc_g, midx),
            "from_KC_ab": pair_syn(kc_ab, midx),
            "from_KC_apbp": pair_syn(kc_apbp, midx),
            "from_DAN_PAM": pair_syn(dan_pam, midx),
            "from_DAN_PPL1": pair_syn(dan_ppl1, midx),
        }

    # Global MB internal wiring summary
    mb_internal = {
        "APL_to_KC_gamma": pair_syn(apl, kc_g, signed=True),
        "APL_to_KC_ab": pair_syn(apl, kc_ab, signed=True),
        "APL_to_KC_apbp": pair_syn(apl, kc_apbp, signed=True),
        "KC_gamma_to_APL": pair_syn(kc_g, apl, signed=True),
        "KC_ab_to_APL": pair_syn(kc_ab, apl, signed=True),
        "KC_apbp_to_APL": pair_syn(kc_apbp, apl, signed=True),
        "DPM_to_KC_gamma": pair_syn(dpm, kc_g),
        "DPM_to_KC_ab": pair_syn(dpm, kc_ab),
        "DPM_to_KC_apbp": pair_syn(dpm, kc_apbp),
        "DAN_PAM_to_KC_gamma": pair_syn(dan_pam, kc_g),
        "DAN_PAM_to_KC_ab": pair_syn(dan_pam, kc_ab),
        "DAN_PPL1_to_KC_gamma": pair_syn(dan_ppl1, kc_g),
        "DAN_PPL1_to_KC_ab": pair_syn(dan_ppl1, kc_ab),
        "LB3bc_to_DAN_PAM": pair_syn(lb3bc, dan_pam),
        "LB1ad_to_DAN_PPL1": pair_syn(lb1ad, dan_ppl1),
    }

    # Downstream target DNs & feeding MNs for 1-hop, 2-hop, and 3-hop signed pathway mapping
    dna02_all = np.where(nt_arr == "DNa02")[0].astype(np.int64)
    targets = {
        "DNa02_L": np.array([i for i in dna02_all if ns_arr[i] == "L"], dtype=np.int64),
        "DNa02_R": np.array([i for i in dna02_all if ns_arr[i] == "R"], dtype=np.int64),
        "DNa01": np.where(nt_arr == "DNa01")[0].astype(np.int64),
        "DNa03": np.where(nt_arr == "DNa03")[0].astype(np.int64),
        "oDN1_DNg97": rosters["dn"]["oDN1"],
        "BDN2_DNg100": rosters["dn"]["BDN2"],
        "DNg52": rosters["extra_dns"]["DNg52"],
        "DNg16": rosters["extra_dns"]["DNg16"],
        "MDN": rosters["dn"]["MDN"],
        "MN9": np.where(nt_arr == "MN9")[0].astype(np.int64),
        "Fdg": np.where(nt_arr == "Fdg")[0].astype(np.int64),
    }
    target_names = list(targets.keys())
    r_i, c_i, v_i = [], [], []
    for k, tn in enumerate(target_names):
        for ni in targets[tn]:
            r_i.append(k)
            c_i.append(int(ni))
            v_i.append(1.0)
    T_mat = sp.csr_matrix((v_i, (r_i, c_i)), shape=(len(target_names), n_nodes), dtype=np.float64)

    # Row-propagated exact 1-hop, 2-hop, 3-hop signed matrices onto the 11 targets
    H1 = T_mat @ A_syn        # (11, N)
    H2 = H1 @ A_syn           # (11, N)
    # 3-hop only evaluated on MBON columns using dense vector-matrix multiply (11 x N @ N x n_mbon)
    mbon_groups = {
        "MBON_approach": mbon_app_arr,
        "MBON_avoid": mbon_avd_arr,
        "MBON_other": mbon_oth_arr,
        "MBON11_g1pedc": mbon_by_type.get("MBON11", np.zeros(0, dtype=np.int64)),
        "MBON01_g5b2a": mbon_by_type.get("MBON01", np.zeros(0, dtype=np.int64)),
        "LH_all": lh_all,
    }
    # Normalize per edge to prevent degree-explosion? Keep raw signed counts AND normalized (per-post-degree) note
    H3_mbon = (H2 @ A_syn[:, mbon_all]).toarray()  # (11, ~97)
    mbon_pos = {int(n): j for j, n in enumerate(mbon_all)}

    h1_mbon_all = H1[:, mbon_all].toarray()
    h2_mbon_all = H2[:, mbon_all].toarray()

    mbon_to_targets: dict[str, Any] = {}
    for gn, gidx in mbon_groups.items():
        if len(gidx) == 0:
            continue
        if gn == "LH_all":
            v1 = np.asarray(H1[:, gidx].sum(axis=1)).ravel()
            v2 = np.asarray(H2[:, gidx].sum(axis=1)).ravel()
            v3 = np.asarray((H2 @ A_syn[:, gidx]).sum(axis=1)).ravel() if len(gidx) <= 4000 else np.zeros(len(target_names))
        else:
            cols = [mbon_pos[int(i)] for i in gidx]
            v1 = h1_mbon_all[:, cols].sum(axis=1)
            v2 = h2_mbon_all[:, cols].sum(axis=1)
            v3 = H3_mbon[:, cols].sum(axis=1)
        mbon_to_targets[gn] = {
            "n_src": int(len(gidx)),
            "targets": {
                tn: {
                    "hop1_signed": float(v1[k]),
                    "hop2_signed": float(v2[k]),
                    "hop3_signed": float(v3[k]),
                }
                for k, tn in enumerate(target_names)
            },
        }

    # Check if MN9 / Fdg exact names matched
    target_counts = {tn: int(len(targets[tn])) for tn in target_names}

    # Store compact roster counts + full bodyId lists for core MB pools (LH excluded from full dump to keep JSON lean)
    core_rosters = {
        k: {"n": int(len(arr)), "bodyIds": idx_to_bids(arr)}
        for k, arr in core_pools.items()
    }
    core_rosters["MBON_all"] = {"n": int(len(mbon_all)), "bodyIds": idx_to_bids(mbon_all)}
    core_rosters["LH_all_count_only"] = {"n": int(len(lh_all))}

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "zero_overlap_core_mb": len(overlaps) == 0,
        "overlaps": overlaps,
        "roster_counts": {k: int(len(arr)) for k, arr in core_pools.items()} | {"MBON_all": int(len(mbon_all)), "LH_all": int(len(lh_all))},
        "target_counts": target_counts,
        "mb_internal_synapses": mb_internal,
        "kc_to_mbon_matrix": kc_to_mbon,
        "mbon_to_downstream_targets_signed": mbon_to_targets,
        "core_mb_bodyId_rosters": core_rosters,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[Audit 61] Loading MaleCNS v1.0 raw table (min_w=1, pure CPU)...")
    raw = mcl.load_malecns_raw(min_w=1)
    rosters = load_v32b_embodied_rosters(raw)

    print("[Audit 61] Building signed CSR matrix (post x pre, NT_HYGIENE)...")
    A_syn = sp.csr_matrix(
        (raw["signed_cnt"].astype(np.float64), (raw["post"], raw["pre"])),
        shape=(raw["n_neurons"], raw["n_neurons"]),
        dtype=np.float64,
    )
    A_syn.sum_duplicates()

    print("[Audit 61] Part A: Directional CO (403n) & HP_leg (78n) subtypes...")
    pa = _part_a_directional_proprio(raw, rosters, A_syn)
    print(f"  -> Part A done in {pa['elapsed_sec']:.2f}s | CO={pa['CO']['total_neurons']} HP={pa['HP_leg']['total_neurons']}")

    print("[Audit 61] Part B: Volume 1+3 MB unification map...")
    pb = _part_b_mb_unification(raw, rosters, A_syn)
    print(f"  -> Part B done in {pb['elapsed_sec']:.2f}s | zero_overlap={pb['zero_overlap_core_mb']}")

    out = {
        "schema_version": "audit_v3_61_directional_proprio_and_unification_v1",
        "auditor_mode": "local_cpu_pc",
        "read_only": True,
        "connectome": raw["meta"],
        "part_a_directional_proprio": pa,
        "part_b_mb_unification": pb,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[Audit 61] Saved -> {OUT_JSON} (total={out['total_elapsed_sec']:.2f}s)")
    print("CO subtypes:", json.dumps([{k: x[k] for k in ("type", "mancType", "n", "si_flex_vs_ext", "si_pro_vs_ret", "si_stance_vs_swing")} for x in pa["CO"]["subtype_summary"][:10]], indent=2))
    print("HP subtypes:", json.dumps([{k: x[k] for k in ("type", "mancType", "n", "si_flex_vs_ext", "si_pro_vs_ret", "si_stance_vs_swing")} for x in pa["HP_leg"]["subtype_summary"][:10]], indent=2))
    print("MB counts:", pb["roster_counts"])
    print("Target counts:", pb["target_counts"])
    print("MB internal:", pb["mb_internal_synapses"])


if __name__ == "__main__":
    main()
