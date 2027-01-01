"""Volume 4 CPU Audit: Mushroom Body Memory-to-Body & Taste-to-Dopamine Bridge (V4.3 Prep).

Read-only pure CPU audit (`MaleCNS v1.0 min_w=1 NT_HYGIENE`, zero GPU usage):
  1. Compares live nonlinear COBA outputs (`exp_v4_00_local_fast_atlas.json`) for
     `MBON_approach` vs `MBON_avoid` and `LB3bc_sugar` vs `LB1ad_bitter`.
  2. Traces exact 2-hop `LB3bc_sugar -> INs -> DAN_PAM` and `LB1ad_bitter -> INs -> DAN_PPL1`
     relay pathways (verifying zero-bypass natural taste-to-dopamine teaching for V4.3).
  3. Verifies raw unsigned `KC_gamma/ab -> MBON` & `PAM/PPL1 -> KC_gamma/ab` counts and ranks
     strongest compartment pairs (`MBON11`, `MBON01`, etc.) for embodied learning.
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

V4_ATLAS_PUB_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_471dn_atlas.json"
V4_ATLAS_JSON = V4_ATLAS_PUB_JSON if V4_ATLAS_PUB_JSON.exists() else (REPO_ROOT / "v4" / "results" / "exp_v4_00_local_fast_atlas.json")
AUDIT61_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
OUT_JSON = REPO_ROOT / "v4" / "results" / "v4_mb_bridge_audit.json"


def main() -> None:
    t0 = time.perf_counter()
    print("[MBBridge] Loading MaleCNS v1.0 + Audit 61 MB rosters + V4.0 nonlinear outputs...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    atlas = json.loads(V4_ATLAS_JSON.read_text(encoding="utf-8"))["conditions"]

    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    node_nt = raw["node_nt"].astype(str)
    id_to_idx = raw["id_to_idx"]
    mb_r = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]

    def bids(k: str) -> np.ndarray:
        return np.array(sorted({id_to_idx[int(b)] for b in mb_r[k]["bodyIds"] if int(b) in id_to_idx}), dtype=np.int64)

    lb3 = bids("LB3bc_sugar")
    lb1 = bids("LB1ad_bitter")
    pam = bids("DAN_PAM")
    ppl1 = bids("DAN_PPL1")
    kc_g = bids("KC_gamma")
    kc_ab = bids("KC_ab")
    wt = raw["wt_df"]
    active = raw["active"]

    # 1. Live nonlinear COBA comparison
    cmp_keys = ("walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "DNa02_RL", "MN9", "MDN", "wing_steering_MNs", "dPR1", "vPR6_vm_mv", "GF", "pop_hz")
    nonlinear_cmp = {}
    for mod in ("MOD::MBON_approach", "MOD::MBON_avoid", "MOD::LB3bc_sugar", "MOD::LB1ad_bitter"):
        m = atlas[mod]["means"]
        nonlinear_cmp[mod] = {k: round(float(m[k]), 3) for k in cmp_keys if k in m}

    # 2. Exact 2-hop taste -> relay IN -> DAN_PAM / DAN_PPL1 (using signed A_syn!)
    pre, post, sc = raw["pre"], raw["post"], raw["signed_cnt"].astype(np.float64)
    A_syn = sp.csr_matrix((sc, (post, pre)), shape=(n, n), dtype=np.float64)
    A_syn.sum_duplicates()

    def trace_2hop_relays(src: np.ndarray, dst: np.ndarray, top_k: int = 10) -> dict[str, Any]:
        # Compute h1_out[x] = sum_{s in src} A[x, s], and h1_in[x] = sum_{d in dst} A[d, x] (raw unsigned for DA targets if needed!)
        v_src = np.zeros(n, dtype=np.float64); v_src[src] = 1.0
        out_s = A_syn @ v_src                  # (N,) signed src -> x
        v_dst = np.zeros(n, dtype=np.float64); v_dst[dst] = 1.0
        in_d = A_syn.T @ v_dst                 # (N,) signed x -> dst
        prod = out_s * in_d                    # 2-hop signed contribution via neuron x
        by_type_val: dict[tuple[str, str], float] = defaultdict(float)
        by_type_cnt: dict[tuple[str, str], int] = defaultdict(int)
        nz = np.where(prod != 0.0)[0]
        for xi in nz:
            k = (nt[int(xi)] or "<untyped>", node_nt[int(xi)] or "unk")
            by_type_val[k] += float(prod[int(xi)])
            by_type_cnt[k] += 1
        pos = [{"type": t, "nt": nts, "n_relays": by_type_cnt[(t, nts)], "signed_2hop": round(v, 1)}
               for (t, nts), v in sorted(by_type_val.items(), key=lambda kv: -kv[1])[:top_k] if v > 0]
        neg = [{"type": t, "nt": nts, "n_relays": by_type_cnt[(t, nts)], "signed_2hop": round(v, 1)}
               for (t, nts), v in sorted(by_type_val.items(), key=lambda kv: kv[1])[:top_k] if v < 0]
        return {
            "total_signed_2hop": round(float(prod.sum()), 1),
            "n_relay_neurons": int(len(nz)),
            "top_pos_relays": pos,
            "top_neg_relays": neg,
        }

    sugar_to_pam = trace_2hop_relays(lb3, pam)
    sugar_to_ppl1 = trace_2hop_relays(lb3, ppl1)
    bitter_to_pam = trace_2hop_relays(lb1, pam)
    bitter_to_ppl1 = trace_2hop_relays(lb1, ppl1)

    # 3. Raw unsigned KC <-> DAN & top MBON compartment strengths
    kc_g_bids = set(int(active[i]) for i in kc_g)
    kc_ab_bids = set(int(active[i]) for i in kc_ab)
    pam_bids = set(int(active[i]) for i in pam)
    ppl1_bids = set(int(active[i]) for i in ppl1)
    bp = wt["body_pre"].to_numpy(dtype=np.int64)
    bq = wt["body_post"].to_numpy(dtype=np.int64)
    bw = wt["weight"].to_numpy(dtype=np.float64)

    def raw_sum(ps: set[int], qs: set[int]) -> float:
        m = np.isin(bp, list(ps)) & np.isin(bq, list(qs))
        return float(bw[m].sum())

    raw_da_kc = {
        "PAM_to_KC_gamma": raw_sum(pam_bids, kc_g_bids),
        "PAM_to_KC_ab": raw_sum(pam_bids, kc_ab_bids),
        "PPL1_to_KC_gamma": raw_sum(ppl1_bids, kc_g_bids),
        "PPL1_to_KC_ab": raw_sum(ppl1_bids, kc_ab_bids),
    }

    kc_mbon = a61["part_b_mb_unification"]["kc_to_mbon_matrix"]
    top_mbons = sorted(
        [
            {
                "type": ty, "n": d["n"], "valence": d["valence"], "nt": d["dominant_nt"],
                "from_KC_gamma": d["from_KC_gamma"], "from_KC_ab": d["from_KC_ab"],
                "total_KC": d["from_KC_gamma"] + d["from_KC_ab"] + d["from_KC_apbp"],
            }
            for ty, d in kc_mbon.items()
        ],
        key=lambda x: -x["total_KC"],
    )[:12]

    out = {
        "schema_version": "v4_mb_bridge_audit_v1",
        "dataset": "malecns_v1.0_traced_only",
        "nonlinear_outputs_comparison": nonlinear_cmp,
        "taste_to_dan_2hop_relays": {
            "LB3bc_sugar_to_PAM": sugar_to_pam,
            "LB3bc_sugar_to_PPL1": sugar_to_ppl1,
            "LB1ad_bitter_to_PAM": bitter_to_pam,
            "LB1ad_bitter_to_PPL1": bitter_to_ppl1,
        },
        "raw_unsigned_dan_to_kc": raw_da_kc,
        "top_12_mbon_compartments_by_kc_syn": top_mbons,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[MBBridge] Saved -> {OUT_JSON} ({out['elapsed_sec']:.2f}s)")
    print("  NONLINEAR:", json.dumps(nonlinear_cmp, indent=2))
    print("  2-HOP TOTALS:", {k: v["total_signed_2hop"] for k, v in out["taste_to_dan_2hop_relays"].items()})
    print("  TOP Sugar->PAM relays:", [(x["type"], x["signed_2hop"]) for x in sugar_to_pam["top_pos_relays"][:4]])
    print("  TOP Bitter->PPL1 relays:", [(x["type"], x["signed_2hop"]) for x in bitter_to_ppl1["top_pos_relays"][:4]])
    print("  RAW DA->KC:", raw_da_kc)


if __name__ == "__main__":
    main()
