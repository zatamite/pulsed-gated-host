"""Pure-CPU Tune-Up Audit: `DNa02 -> MN36` Optomotor Steering vs `(oDN1+BDN2+DNg16)` Walk Leverage.

Zero GPU, zero CUDA, zero weight edits. Quantifies in `MaleCNS v1.0 min_w=1` why a razor-clean
`DNa02_RL = +11.00 Hz (p = 5.42e-8)` steering signal in `exp_v4_18` still produced only
`+9.40° ± 51.14° (p = 0.307)` 3D yaw:
  - Compares exact 1-hop & 2-hop signed weights from symmetric walking drive `(oDN1+BDN2+DNg16)`
    vs differential steering drive `(DNa02_R - DNa02_L)` onto all 36 leg motor pools (`MN36`).
  - Reports per-leg L/R balance, joint-type balance, and the exact VNC steering-to-walking leverage ratio!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from v3.engine.job55_rosters import load_v32b_embodied_rosters

OUT_JSON = REPO_ROOT / "v4" / "results" / "audit_optomotor_steering_bottleneck.json"
LEG_PAIRS = [("T1L", "T1R"), ("T2L", "T2R"), ("T3L", "T3R")]
JOINTS = ["ThC_pro", "ThC_ret", "CTr_lev", "CTr_dep_full", "FTi_flex", "FTi_ext"]


def main() -> None:
    t0 = time.perf_counter()
    print("[CPU Audit] Loading MaleCNS v1.0 min_w=1 + V3.2b MN36 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    n = int(raw["n_neurons"])
    pre, post, sc = raw["pre"], raw["post"], raw["signed_cnt"].astype(np.float64)
    A = sp.csr_matrix((sc, (post, pre)), shape=(n, n), dtype=np.float64)
    A.sum_duplicates()

    # Exact DN groups
    dna2_all = np.asarray(ro["dn"]["DNa02"], dtype=np.int64)
    hemi = raw["node_hemi"].astype(str) if "node_hemi" in raw else np.array([""] * n)
    # Match exact L/R split via side or node_hemi / soma_side
    dna2_l = np.asarray([int(i) for i in dna2_all if str(hemi[i]).upper().startswith("L")], dtype=np.int64)
    dna2_r = np.asarray([int(i) for i in dna2_all if str(hemi[i]).upper().startswith("R")], dtype=np.int64)
    if len(dna2_l) == 0 or len(dna2_r) == 0:
        # Fallback: split using ann/root/side in ro if available
        import pandas as pd
        ann = pd.read_feather(REPO_ROOT / "data" / "malecns_v1" / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
        id2i = raw["id_to_idx"]
        ann = ann[ann["bodyId"].isin(id2i)].drop_duplicates("bodyId", keep="first")
        s_map = {id2i[int(b)]: str(sd).upper() for b, sd in zip(ann["bodyId"], ann["somaSide"].fillna(""))}
        dna2_l = np.asarray([int(i) for i in dna2_all if s_map.get(int(i), "").startswith("L")], dtype=np.int64)
        dna2_r = np.asarray([int(i) for i in dna2_all if s_map.get(int(i), "").startswith("R")], dtype=np.int64)

    walk_dns = {
        "oDN1": np.asarray(ro["dn"]["oDN1"], dtype=np.int64),
        "BDN2": np.asarray(ro["dn"]["BDN2"], dtype=np.int64),
        "DNg16": np.asarray(ro["extra_dns"]["DNg16"], dtype=np.int64),
    }
    walk_all = np.unique(np.concatenate(list(walk_dns.values())))
    print(f"  DNa02_L={len(dna2_l)}, DNa02_R={len(dna2_r)}, walk_DNs={ {k: len(v) for k, v in walk_dns.items()} }", flush=True)

    def prop_12(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h1 = A @ vec
        h2 = A @ h1
        return h1, h2

    v_walk = np.zeros(n); v_walk[walk_all] = 1.0
    v_dna_diff = np.zeros(n)
    if len(dna2_r) > 0:
        v_dna_diff[dna2_r] = +1.0 / len(dna2_r)
    if len(dna2_l) > 0:
        v_dna_diff[dna2_l] = -1.0 / len(dna2_l)
    v_dna_sum = np.zeros(n)
    v_dna_sum[dna2_all] = 1.0 / max(1, len(dna2_all))

    w_h1, w_h2 = prop_12(v_walk)
    d_h1, d_h2 = prop_12(v_dna_diff)
    s_h1, s_h2 = prop_12(v_dna_sum)

    mn_map: dict[tuple[str, str], np.ndarray] = {}
    for leg, jn, arr in ro["mn36_order"]:
        mn_map[(str(leg), str(jn))] = np.asarray(arr, dtype=np.int64)

    def pool_sum(vec: np.ndarray, leg: str, jn: str) -> float:
        arr = mn_map.get((leg, jn))
        return float(vec[arr].sum()) if arr is not None and len(arr) > 0 else 0.0

    # Per-leg R - L asymmetry & leverage ratio
    leg_summary: dict[str, Any] = {}
    total_walk_bias_h2 = 0.0
    total_dna_steer_h2 = 0.0
    for leg_l, leg_r in LEG_PAIRS:
        wl1 = sum(pool_sum(w_h1, leg_l, j) for j in JOINTS)
        wr1 = sum(pool_sum(w_h1, leg_r, j) for j in JOINTS)
        wl2 = sum(pool_sum(w_h2, leg_l, j) for j in JOINTS)
        wr2 = sum(pool_sum(w_h2, leg_r, j) for j in JOINTS)
        dl2 = sum(pool_sum(d_h2, leg_l, j) for j in JOINTS)
        dr2 = sum(pool_sum(d_h2, leg_r, j) for j in JOINTS)
        sl2 = sum(abs(pool_sum(s_h2, leg_l, j)) + abs(pool_sum(s_h2, leg_r, j)) for j in JOINTS)
        w_mag = 0.5 * (abs(wl2) + abs(wr2))
        w_asym = wr2 - wl2
        d_asym = dr2 - dl2
        total_walk_bias_h2 += abs(w_asym)
        total_dna_steer_h2 += abs(d_asym)
        leg_summary[f"{leg_l}_{leg_r}"] = {
            "walk_h1_L": round(wl1, 1), "walk_h1_R": round(wr1, 1),
            "walk_h2_L": round(wl2, 1), "walk_h2_R": round(wr2, 1),
            "walk_h2_R_minus_L": round(w_asym, 1),
            "dna02_diff_h2_L": round(dl2, 1), "dna02_diff_h2_R": round(dr2, 1),
            "dna02_diff_h2_R_minus_L": round(d_asym, 1),
            "dna02_total_abs_h2": round(sl2, 1),
            "walk_abs_mean_h2": round(w_mag, 1),
            "steer_to_walk_ratio_11hz_vs_127hz": round(abs(d_asym * 11.0) / max(1.0, w_mag * 127.0), 4),
        }

    # Joint-level R - L breakdown across all 3 legs
    joint_summary: dict[str, Any] = {}
    for j in JOINTS:
        w_rl = sum(pool_sum(w_h2, lr, j) - pool_sum(w_h2, ll, j) for ll, lr in LEG_PAIRS)
        d_rl = sum(pool_sum(d_h2, lr, j) - pool_sum(d_h2, ll, j) for ll, lr in LEG_PAIRS)
        w_mag = sum(0.5 * (abs(pool_sum(w_h2, ll, j)) + abs(pool_sum(w_h2, lr, j))) for ll, lr in LEG_PAIRS)
        joint_summary[j] = {
            "walk_h2_R_minus_L": round(w_rl, 1),
            "dna02_diff_h2_R_minus_L": round(d_rl, 1),
            "walk_abs_mean_h2": round(w_mag, 1),
        }

    # Realistic rate-weighted leverage ratio using exp_v4_18 rates:
    # walk DNs avg ~127 Hz (160/100/120), DNa02_RL diff = 11.0 Hz
    weighted_walk_bias = total_walk_bias_h2 * 127.0
    weighted_dna_steer = total_dna_steer_h2 * 11.0
    leverage_ratio = round(float(weighted_dna_steer / max(1.0, weighted_walk_bias)), 4)

    print("\n  [Per-Leg 2-Hop Leverage: Walk(oDN1+BDN2+DNg16) vs DNa02(R-L)]:", flush=True)
    for k, d in leg_summary.items():
        print(
            f"    {k:8s} | walk_R-L={d['walk_h2_R_minus_L']:+9.1f} (mag={d['walk_abs_mean_h2']:8.1f}) "
            f"| DNa02_R-L={d['dna02_diff_h2_R_minus_L']:+8.1f} | 11Hz/127Hz ratio={d['steer_to_walk_ratio_11hz_vs_127hz']:.4f}",
            flush=True,
        )
    print(f"  [Overall rate-weighted DNa02_11Hz / Walk_127Hz bias ratio] = {leverage_ratio:.4f}", flush=True)

    save_json_finite({
        "audit": "audit_optomotor_steering_bottleneck",
        "dataset": "malecns_v1.0_traced_only",
        "counts": {"DNa02_L": int(len(dna2_l)), "DNa02_R": int(len(dna2_r)), "walk_DNs": {k: int(len(v)) for k, v in walk_dns.items()}},
        "rate_assumptions_from_exp_v4_18": {"walk_dn_mean_hz": 127.0, "dna02_rl_diff_hz": 11.0},
        "per_leg_leverage": leg_summary,
        "per_joint_leverage": joint_summary,
        "weighted_dna02_to_walk_bias_ratio": leverage_ratio,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"Saved {OUT_JSON} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
