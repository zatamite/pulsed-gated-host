"""Volume 4 CPU Deep-Dive Audit: Mechanism of Top V4.0 Winners & IN19A016 Brake.

Read-only pure CPU audit (`MaleCNS v1.0 min_w=1 NT_HYGIENE`, zero GPU usage):
  A. `DNpe050` & `DNge035` -> `vPR6` exact 1-hop & 2-hop mechanism
  B. `DNge178` & `DNge024` -> `T1L` vs `T1R` vs `T2/T3` upright grooming safety map
  C. `DNge037` (#1 walking DN) & `IN19A016` (12n #1 walking brake: upstream + downstream)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from v2.engine.job52_rosters import LEGS
from v3.engine.job55_rosters import load_v32b_embodied_rosters

V4_ATLAS_PUB_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_471dn_atlas.json"
V4_ATLAS_JSON = V4_ATLAS_PUB_JSON if V4_ATLAS_PUB_JSON.exists() else (REPO_ROOT / "v4" / "results" / "exp_v4_00_local_fast_atlas.json")
OUT_JSON = REPO_ROOT / "v4" / "results" / "v4_winner_deep_dive.json"


def _v_inf_hi(we: float, wi: float, gi: float = 0.0080, ge: float = 0.0053) -> float:
    den = ge * we + gi * wi
    return float((gi * wi * -70.0) / den) if den > 0 else -52.0


def main() -> None:
    t0 = time.perf_counter()
    print("[WinnerDeepDive] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    atlas = json.loads(V4_ATLAS_JSON.read_text(encoding="utf-8"))["conditions"]

    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    ns = raw["node_side"].astype(str)
    node_nt = raw["node_nt"].astype(str)
    active = raw["active"]
    pre, post, sc = raw["pre"], raw["post"], raw["signed_cnt"].astype(np.float64)

    A_syn = sp.csr_matrix((sc, (post, pre)), shape=(n, n), dtype=np.float64)
    A_syn.sum_duplicates()

    w_e_node = np.zeros(n, dtype=np.float64)
    w_i_node = np.zeros(n, dtype=np.float64)
    np.add.at(w_e_node, post[sc > 0], sc[sc > 0])
    np.add.at(w_i_node, post[sc < 0], -sc[sc < 0])

    def by_type(t: str) -> np.ndarray:
        return np.where(nt == t)[0].astype(np.int64)

    def pair_12h(src: np.ndarray, dst: np.ndarray) -> dict[str, float]:
        if len(src) == 0 or len(dst) == 0:
            return {"hop1": 0.0, "hop2": 0.0}
        v_src = np.zeros(n, dtype=np.float64)
        v_src[src] = 1.0
        h1_vec = A_syn @ v_src
        h2_vec = A_syn @ h1_vec
        return {"hop1": round(float(h1_vec[dst].sum()), 1), "hop2": round(float(h2_vec[dst].sum()), 1)}

    def node_stats(tname: str) -> dict[str, Any]:
        idx = by_type(tname)
        we, wi = float(w_e_node[idx].sum()), float(w_i_node[idx].sum())
        return {
            "type": tname,
            "n": int(len(idx)),
            "n_L": int((ns[idx] == "L").sum()),
            "n_R": int((ns[idx] == "R").sum()),
            "nt": sorted(set(node_nt[idx].tolist())),
            "bodyIds_L": [int(active[i]) for i in idx if ns[i] == "L"],
            "bodyIds_R": [int(active[i]) for i in idx if ns[i] == "R"],
            "E_over_I": round(we / wi, 4) if wi > 0 else None,
            "V_inf_hi_gi0080_mv": round(_v_inf_hi(we, wi, 0.0080), 2),
        }

    def top_pre_types(dst_idx: np.ndarray, k: int = 12) -> list[dict[str, Any]]:
        dm = np.zeros(n, dtype=bool); dm[dst_idx] = True
        m = dm[post]
        by_t: dict[tuple[str, str], float] = defaultdict(float)
        for pi, wi in zip(pre[m], sc[m]):
            by_t[(nt[int(pi)] or "<untyped>", node_nt[int(pi)] or "unk")] += float(wi)
        return [
            {"type": ty, "nt": nts, "signed_syn": round(val, 1)}
            for (ty, nts), val in sorted(by_t.items(), key=lambda kv: -abs(kv[1]))[:k]
        ]

    def top_post_types(src_idx: np.ndarray, k: int = 12) -> list[dict[str, Any]]:
        sm = np.zeros(n, dtype=bool); sm[src_idx] = True
        m = sm[pre]
        by_t: dict[tuple[str, str], float] = defaultdict(float)
        for qi, wi in zip(post[m], sc[m]):
            by_t[(nt[int(qi)] or "<untyped>", node_nt[int(qi)] or "unk")] += float(wi)
        return [
            {"type": ty, "nt": nts, "signed_syn": round(val, 1)}
            for (ty, nts), val in sorted(by_t.items(), key=lambda kv: -abs(kv[1]))[:k]
        ]

    # ---- A. DNpe050 & DNge035 -> vPR6 mechanism ----
    bp42 = mcl.load_job42_blueprint()
    wsteer = mcl.ids_from_records(bp42["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]["wing_steering_MNs"], raw["id_to_idx"])
    court_targets = {
        "vPR6": by_type("vPR6"), "IN17A094": by_type("IN17A094"), "TN1c_a": by_type("TN1c_a"),
        "vMS11": by_type("vMS11"), "DNp36": by_type("DNp36"),
        "IN05B037": by_type("IN05B037"), "IN06B059": by_type("IN06B059"), "IN05B057": by_type("IN05B057"), "IN00A032": by_type("IN00A032"),
        "dPR1": by_type("dPR1"), "pIP10": by_type("pIP10"), "wing_steering_MNs": wsteer,
    }
    part_a = {}
    for dn in ("DNpe050", "DNge035"):
        didx = by_type(dn)
        part_a[dn] = {
            "stats": node_stats(dn),
            "downstream_12h": {tn: pair_12h(didx, tidx) for tn, tidx in court_targets.items()},
            "top_1hop_post_types": top_post_types(didx, 12),
            "top_1hop_pre_types": top_pre_types(didx, 10),
            "atlas_outputs": atlas[f"DN::{dn}"]["means"] if f"DN::{dn}" in atlas else {},
        }

    # ---- B. DNge178 & DNge024 -> T1 grooming safety map ----
    mn_full = {(leg, suf): idx for leg, suf, idx in ro["mn36_order"]}
    part_b = {}
    bm_L = ro["BM_InOm_L"]
    for dn in ("DNge178", "DNge024", "DNg12_e"):
        didx = by_type(dn)
        d_L = np.array([i for i in didx if ns[i] == "L"], dtype=np.int64)
        d_R = np.array([i for i in didx if ns[i] == "R"], dtype=np.int64)
        t_targets = {
            "T1L_ThC_pro": mn_full[("T1L", "ThC_pro")],
            "T1L_CTr_lev": mn_full[("T1L", "CTr_lev")],
            "T1L_Ti_flx_5": ro["ti_flx_only"]["T1L"],
            "T1L_Acc_ti_flx_10": ro["acc_ti_flx_only"]["T1L"],
            "T1L_FTi_ext": mn_full[("T1L", "FTi_ext")],
            "T1R_ThC_pro": mn_full[("T1R", "ThC_pro")],
            "T1R_CTr_lev": mn_full[("T1R", "CTr_lev")],
            "T2_CTr_dep_full": np.unique(np.concatenate([mn_full[("T2L", "CTr_dep_full")], mn_full[("T2R", "CTr_dep_full")]])),
            "T3_CTr_dep_full": np.unique(np.concatenate([mn_full[("T3L", "CTr_dep_full")], mn_full[("T3R", "CTr_dep_full")]])),
        }
        part_b[dn] = {
            "stats": node_stats(dn),
            "BM_InOm_L_to_L": pair_12h(bm_L, d_L),
            "BM_InOm_L_to_R": pair_12h(bm_L, d_R),
            "L_only_to_legs_12h": {tn: pair_12h(d_L, tidx) for tn, tidx in t_targets.items()},
            "bilat_to_legs_12h": {tn: pair_12h(didx, tidx) for tn, tidx in t_targets.items()},
            "atlas_T1_groom_ratio": atlas[f"DN::{dn}"]["means"]["T1_groom_ratio"] if f"DN::{dn}" in atlas else None,
        }

    # ---- C. DNge037 (#1 walk DN) & IN19A016 (12n walking brake) ----
    dn37 = by_type("DNge037")
    in19 = by_type("IN19A016")
    part_c = {
        "DNge037": {
            "stats": node_stats("DNge037"),
            "mn36_12h": {f"{l}_{s}": pair_12h(dn37, idx) for l, s, idx in ro["mn36_order"]},
            "top_1hop_post_types": top_post_types(dn37, 12),
            "atlas_walk_stance_hz": atlas["DN::DNge037"]["means"]["walk_stance_hz"],
            "atlas_walk_swing_hz": atlas["DN::DNge037"]["means"]["walk_swing_hz"],
            "atlas_pop_hz": atlas["DN::DNge037"]["means"]["pop_hz"],
        },
        "IN19A016": {
            "stats": node_stats("IN19A016"),
            "top_12_upstream_pre_types": top_pre_types(in19, 12),
            "top_12_downstream_post_types": top_post_types(in19, 12),
            "mn36_12h": {f"{l}_{s}": pair_12h(in19, idx) for l, s, idx in ro["mn36_order"]},
        },
    }

    out = {
        "schema_version": "v4_winner_deep_dive_v1",
        "dataset": "malecns_v1.0_traced_only",
        "part_a_vpr6_drivers": part_a,
        "part_b_grooming_drivers": part_b,
        "part_c_walk_and_brake": part_c,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[WinnerDeepDive] Saved -> {OUT_JSON} ({out['elapsed_sec']:.2f}s)")
    print("  A) DNpe050 -> court_targets (h1, h2):", {k: (v['hop1'], v['hop2']) for k, v in part_a['DNpe050']['downstream_12h'].items() if abs(v['hop1']) > 0 or abs(v['hop2']) > 50})
    print("  A) DNge035 -> court_targets (h1, h2):", {k: (v['hop1'], v['hop2']) for k, v in part_a['DNge035']['downstream_12h'].items() if abs(v['hop1']) > 0 or abs(v['hop2']) > 50})
    print("  B) DNge178 stats:", {k: part_b['DNge178']['stats'][k] for k in ('n_L','n_R','V_inf_hi_gi0080_mv')}, "BM_L->L/R:", part_b['DNge178']['BM_InOm_L_to_L'], part_b['DNge178']['BM_InOm_L_to_R'])
    print("  B) DNge178_L -> legs (h1/h2):", {k: (v['hop1'], v['hop2']) for k, v in part_b['DNge178']['L_only_to_legs_12h'].items()})
    print("  B) DNge024_L -> legs (h1/h2):", {k: (v['hop1'], v['hop2']) for k, v in part_b['DNge024']['L_only_to_legs_12h'].items()})
    print("  C) IN19A016 top 6 UPSTREAM:", part_c['IN19A016']['top_12_upstream_pre_types'][:6])
    print("  C) IN19A016 top 6 DOWNSTREAM:", part_c['IN19A016']['top_12_downstream_post_types'][:6])


if __name__ == "__main__":
    main()
