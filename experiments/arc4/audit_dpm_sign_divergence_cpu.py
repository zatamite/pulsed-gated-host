"""Arc 4.5 Step 1 (CPU-only): Structural Root-Cause Audit of v783 vs MaleCNS DPM=-1 Divergence.

Compares exact signed connectivity around DPM neurons in:
  - FlyWire v783 (DPM_V783 = [46609, 73972])
  - MaleCNS v1.0 r2_floor5 W5_mod (DPM_MC = [1618, 2403])

Measures:
  1. Direct incoming drive to DPM (exc vs inh synapses by presynaptic class).
  2. Direct outgoing synapses from DPM onto key MB / modulatory pools.
  3. 2-hop signed feedback loops DPM -> X -> DPM (explaining DPM=108-146 Hz under DPM=-1 in v783).
  4. 2-hop signed pathways DPM -> X -> {MBON11, MBON_g_PAM, PPL1_ab, PAM_ab} under DPM=+1 vs DPM=-1.

Saves: results/arc4/audit_dpm_sign_divergence.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("experiments/arc3", "experiments/arc3b", "experiments/arc4", "scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_04a_malecns_sleep_probe as b3_04a
import riverbed_v4_malecns as rvm
import run_phase3_rtx as rtx

OUT_JSON = REPO_ROOT / "results" / "arc4" / "audit_dpm_sign_divergence.json"


def _class_bucket(ct: str, idx: int, pools: dict[str, set[int]]) -> str:
    if idx in pools["DPM"]:
        return "DPM"
    if idx in pools["APL"]:
        return "APL"
    if idx in pools["MBON11"]:
        return "MBON11"
    if idx in pools["MBON_g_PAM"]:
        return "MBON_g_PAM"
    if idx in pools["MBON_g_PPL1_only"]:
        return "MBON_g_PPL1_only"
    if idx in pools["MBON_ab_PAM"]:
        return "MBON_ab_PAM"
    if idx in pools["MBON_ab_PPL1"]:
        return "MBON_ab_PPL1"
    if idx in pools["KC_g"]:
        return "KC_g"
    if idx in pools["KC_ab"]:
        return "KC_ab"
    if idx in pools["KC_apbp"]:
        return "KC_apbp"
    if idx in pools["PAM_ab"]:
        return "PAM_ab"
    if idx in pools["PPL1_ab"]:
        return "PPL1_ab"
    if ct.startswith("PAM"):
        return "PAM_other"
    if ct.startswith("PPL1"):
        return "PPL1_other"
    if ct.startswith("MBON"):
        return "MBON_other"
    if ct.startswith("KC"):
        return "KC_other"
    return "other"


def _audit_one(name: str, bundle, dpm_idx: list[int], part: dict[str, Any], is_v783: bool) -> dict[str, Any]:
    N = bundle.n_neurons
    pre = bundle.pre_raw
    post = bundle.post_raw
    cnt = bundle.cnt_raw
    cts = [bundle.id_to_ct.get(b, "") for b in bundle.ids]

    kc_apbp = sorted(i for i, c in enumerate(cts) if c.startswith("KCapbp") or c.startswith("KCp") or c.startswith("KCa'"))
    if is_v783:
        mbon11 = list(part["mbon11"])
        mbon_g_ppl1_only = list(part["mbon_g_ppl1_only"])
        apl_list = [int(bundle.apl_l), int(bundle.apl_r)]
    else:
        mbon11 = sorted(i for i, c in enumerate(cts) if c == "MBON11")
        mbon_g_ppl1_only = sorted(set(part["mbon_g_ppl1"]) - set(mbon11))
        apl_list = [int(bundle.apl_l), int(bundle.apl_r)]

    pools: dict[str, set[int]] = {
        "DPM": set(int(i) for i in dpm_idx),
        "APL": set(apl_list),
        "KC_g": set(part["kc_g"]),
        "KC_ab": set(part["kc_ab"]),
        "KC_apbp": set(kc_apbp),
        "MBON11": set(mbon11),
        "MBON_g_PAM": set(part["mbon_g_pam"]),
        "MBON_g_PPL1_only": set(mbon_g_ppl1_only),
        "MBON_g_PPL1": set(part["mbon_g_ppl1"]),
        "MBON_ab_PAM": set(part["mbon_ab_pam"]),
        "MBON_ab_PPL1": set(part["mbon_ab_ppl1"]),
        "PAM_ab": set(part["pam_ab_strict"]),
        "PPL1_ab": set(part["ppl1_ab_strict"]),
    }

    dpm_set = pools["DPM"]
    n_dpm = len(dpm_idx)

    # 1. Incoming edges to DPM
    m_in = np.isin(post, np.array(dpm_idx, dtype=np.int32))
    in_exc: dict[str, float] = Counter()
    in_inh: dict[str, float] = Counter()
    in_edges_cnt: dict[str, int] = Counter()
    in_top_neurons: dict[str, float] = Counter()
    for u, w in zip(pre[m_in], cnt[m_in]):
        ui = int(u)
        wf = float(w)
        bk = _class_bucket(cts[ui], ui, pools)
        in_edges_cnt[bk] += 1
        if wf > 0:
            in_exc[bk] += wf
        elif wf < 0:
            in_inh[bk] += wf
        in_top_neurons[f"{ui}:{cts[ui] or '?'}"] += wf

    # 2. Direct outgoing edges from DPM (stored at DPM=+1)
    m_out = np.isin(pre, np.array(dpm_idx, dtype=np.int32))
    out_by_pool: dict[str, dict[str, float]] = {}
    out_bucket_sum: dict[str, float] = Counter()
    out_bucket_edges: dict[str, int] = Counter()
    dpm_out_w: dict[int, float] = defaultdict(float)  # target -> signed w (under DPM=+1)
    dpm_out_abs_top: dict[str, float] = Counter()
    for v, w in zip(post[m_out], cnt[m_out]):
        vi = int(v)
        wf = float(w)
        dpm_out_w[vi] += wf
        bk = _class_bucket(cts[vi], vi, pools)
        out_bucket_sum[bk] += wf
        out_bucket_edges[bk] += 1
        dpm_out_abs_top[f"{vi}:{cts[vi] or '?'}"] += abs(wf)

    for pname in ["KC_g", "KC_ab", "KC_apbp", "APL", "MBON11", "MBON_g_PAM", "MBON_g_PPL1", "MBON_ab_PAM", "MBON_ab_PPL1", "PAM_ab", "PPL1_ab", "DPM"]:
        pset = pools[pname]
        total_plus = sum(dpm_out_w[t] for t in pset if t in dpm_out_w)
        n_tgt = sum(1 for t in pset if t in dpm_out_w)
        out_by_pool[pname] = {
            "pool_size": len(pset),
            "targets_hit": n_tgt,
            "sum_w_dpm_plus1": round(total_plus, 1),
            "sum_w_dpm_minus1": round(-total_plus, 1),
            "per_dpm_plus1": round(total_plus / max(n_dpm, 1), 1),
        }

    # 3. 2-hop signed loops DPM -> X -> target (normalize relay weight fraction proxy using raw sign * sqrt or exact product)
    # Use raw product sum(w_dpm_x * w_x_tgt) and also relay-normalized sum(w_dpm_x * sign(w_x_tgt) * |w_x_tgt| / total_out_abs_x)
    # Build outgoing adjacency ONLY for nodes X directly hit by DPM
    dpm_targets = set(dpm_out_w.keys())
    x_arr = np.array(sorted(dpm_targets), dtype=np.int32)
    m_x = np.isin(pre, x_arr)
    x_pre = pre[m_x]
    x_post = post[m_x]
    x_cnt = cnt[m_x]

    x_out_abs = np.zeros(N, dtype=np.float64)
    np.add.at(x_out_abs, x_pre, np.abs(x_cnt))

    target_pools_2hop = {
        "DPM": pools["DPM"],
        "APL": pools["APL"],
        "MBON11": pools["MBON11"],
        "MBON_g_PAM": pools["MBON_g_PAM"],
        "MBON_g_PPL1": pools["MBON_g_PPL1"],
        "PAM_ab": pools["PAM_ab"],
        "PPL1_ab": pools["PPL1_ab"],
    }

    twohop_raw: dict[str, dict[str, float]] = {k: defaultdict(float) for k in target_pools_2hop}
    twohop_norm: dict[str, dict[str, float]] = {k: defaultdict(float) for k in target_pools_2hop}
    dpm_to_dpm_top_relays: dict[str, float] = defaultdict(float)
    dpm_to_dpm_top_relays_norm: dict[str, float] = defaultdict(float)

    for u, v, w2 in zip(x_pre, x_post, x_cnt):
        ui, vi = int(u), int(v)
        w1 = dpm_out_w[ui]
        w2f = float(w2)
        prod = w1 * w2f
        nprod = w1 * (w2f / max(x_out_abs[ui], 1.0))
        bk_x = _class_bucket(cts[ui], ui, pools)
        for tname, tset in target_pools_2hop.items():
            if vi in tset:
                twohop_raw[tname][bk_x] += prod
                twohop_norm[tname][bk_x] += nprod
                if tname == "DPM":
                    dpm_to_dpm_top_relays[f"{ui}:{cts[ui] or '?'}"] += prod
                    dpm_to_dpm_top_relays_norm[f"{ui}:{cts[ui] or '?'}"] += nprod

    twohop_summary: dict[str, Any] = {}
    for tname in target_pools_2hop:
        tot_raw = sum(twohop_raw[tname].values())
        tot_norm = sum(twohop_norm[tname].values())
        top_bk_raw = sorted(twohop_raw[tname].items(), key=lambda kv: -abs(kv[1]))[:8]
        top_bk_norm = sorted(twohop_norm[tname].items(), key=lambda kv: -abs(kv[1]))[:8]
        twohop_summary[tname] = {
            "total_raw_dpm_plus1": round(tot_raw, 1),
            "total_raw_dpm_minus1": round(-tot_raw, 1),
            "total_norm_dpm_plus1": round(tot_norm, 2),
            "total_norm_dpm_minus1": round(-tot_norm, 2),
            "by_relay_bucket_raw_plus1": {k: round(v, 1) for k, v in top_bk_raw},
            "by_relay_bucket_norm_plus1": {k: round(v, 2) for k, v in top_bk_norm},
        }

    # Summarize incoming buckets
    all_in_bks = sorted(set(in_exc.keys()) | set(in_inh.keys()), key=lambda k: -(abs(in_exc[k]) + abs(in_inh[k])))
    in_summary = {
        bk: {
            "edges": int(in_edges_cnt[bk]),
            "exc_syn": round(in_exc[bk], 1),
            "inh_syn": round(in_inh[bk], 1),
            "net_syn": round(in_exc[bk] + in_inh[bk], 1),
        }
        for bk in all_in_bks
    }

    return {
        "specimen": name,
        "n_neurons": N,
        "dpm_idx": [int(i) for i in dpm_idx],
        "dpm_ids": [bundle.ids[int(i)] for i in dpm_idx],
        "dpm_raw_out_edge_count": int(m_out.sum()),
        "dpm_raw_in_edge_count": int(m_in.sum()),
        "total_in_exc_syn": round(sum(in_exc.values()), 1),
        "total_in_inh_syn": round(sum(in_inh.values()), 1),
        "total_in_net_syn": round(sum(in_exc.values()) + sum(in_inh.values()), 1),
        "total_out_syn_plus1": round(sum(out_bucket_sum.values()), 1),
        "incoming_by_bucket": in_summary,
        "incoming_top_12_neurons": [(k, round(v, 1)) for k, v in sorted(in_top_neurons.items(), key=lambda kv: -abs(kv[1]))[:12]],
        "outgoing_by_pool": out_by_pool,
        "outgoing_by_bucket_plus1": {k: round(v, 1) for k, v in sorted(out_bucket_sum.items(), key=lambda kv: -abs(kv[1]))[:15]},
        "outgoing_top_12_neurons_abs": [(k, round(v, 1)) for k, v in sorted(dpm_out_abs_top.items(), key=lambda kv: -kv[1])[:12]],
        "twohop_from_dpm": twohop_summary,
        "dpm_self_loop_top10_relays_raw_plus1": [(k, round(v, 1)) for k, v in sorted(dpm_to_dpm_top_relays.items(), key=lambda kv: -abs(kv[1]))[:10]],
        "dpm_self_loop_top10_relays_norm_plus1": [(k, round(v, 2)) for k, v in sorted(dpm_to_dpm_top_relays_norm.items(), key=lambda kv: -abs(kv[1]))[:10]],
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    print("[1/2] Loading FlyWire v783 ...")
    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    part_fw = b1._partition_v783_compartments(fw)
    res_fw = _audit_one("flywire_v783", fw, b1.DPM_V783, part_fw, is_v783=True)

    print("[2/2] Loading MaleCNS v1.0 r2_floor5 W5_mod ...")
    mc = rvm.load_malecns_v1_w5mod(rtx.MC_DIR, w_syn=0.320, min_weight=5.0, dpm_sign=1.0)
    part_mc = b3_04a.partition_malecns_compartments(mc)
    res_mc = _audit_one("malecns_v1_w5mod", mc, rvm.DPM_MC, part_mc, is_v783=False)

    out = {
        "experiment": "audit_dpm_sign_divergence_cpu",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "note": "All counts reflect signed cnt_raw at dpm_sign=+1.0; flipping dpm_sign=-1.0 negates every direct & 2-hop outgoing DPM term.",
        "flywire_v783": res_fw,
        "malecns_v1_w5mod": res_mc,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for r in (res_fw, res_mc):
        print(f"\n=== {r['specimen']} (DPM={r['dpm_idx']}, out_edges={r['dpm_raw_out_edge_count']}, in_edges={r['dpm_raw_in_edge_count']}) ===")
        print(f"  IN  totals: exc={r['total_in_exc_syn']:+,.1f} | inh={r['total_in_inh_syn']:+,.1f} | net={r['total_in_net_syn']:+,.1f}")
        print(f"  OUT total (DPM=+1): {r['total_out_syn_plus1']:+,.1f}")
        print("  Direct OUT by pool (DPM=+1 -> flip sign for DPM=-1):")
        for k, v in r["outgoing_by_pool"].items():
            if v["targets_hit"] > 0:
                print(f"    {k:14s}: sum={v['sum_w_dpm_plus1']:+10.1f} (hits={v['targets_hit']:4d}/{v['pool_size']})")
        print("  2-hop FROM DPM (norm_plus1 -> negate for DPM=-1):")
        for tname in ["DPM", "APL", "MBON11", "MBON_g_PAM", "MBON_g_PPL1", "PAM_ab", "PPL1_ab"]:
            th = r["twohop_from_dpm"][tname]
            print(f"    DPM->X->{tname:11s}: raw={th['total_raw_dpm_plus1']:+14,.1f} | norm={th['total_norm_dpm_plus1']:+10.2f} | top={list(th['by_relay_bucket_norm_plus1'].items())[:4]}")
        print(f"  Top DPM->X->DPM norm relays (plus1): {r['dpm_self_loop_top10_relays_norm_plus1'][:5]}")

    print(f"\n[DONE] Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
