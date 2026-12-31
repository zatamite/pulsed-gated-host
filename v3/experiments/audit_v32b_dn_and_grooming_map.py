"""Stage 1 (0 RTX): MaleCNS v1.0 Full DN Walking, Grooming & Proprioceptive Reflex Audit.

Scores ALL 1,314 `descending_neuron`s (1-hop & 2-hop signed weights, NT_HYGIENE min_w=1) onto
per-segment 3-DoF MN pools (with FULL `CTr_dep_full = CTr_ext + sternotrochanter + tergotrochanter`
and separate `Ti_flex` [5 MNs] vs `Acc_ti_flex` [10 MNs] vs `Ti_ext` [2 MNs]), plus
`BM_InOm_L`, `JO_L`, `aDN1/2`, `DNg11`, `DNg12_a..h` grooming pathways and per-leg
`CO`, `CS`, `HP` proprioceptive reflex signs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from v2.engine.job52_rosters import load_job52_embodied_rosters

JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "audit_v32b_dn_and_grooming_map.json"
LEGS = ("T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R")


def _to_idx(bids: list[int], id2i: dict[int, int]) -> np.ndarray:
    return np.array(sorted({id2i[int(b)] for b in bids if int(b) in id2i}), dtype=np.int64)


def main() -> None:
    t0 = time.perf_counter()
    raw = mcl.load_malecns_raw(min_w=1)
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    id2i = raw["id_to_idx"]
    j52 = load_job52_embodied_rosters(id2i)
    n = int(raw["n_neurons"])
    pre, post, scnt = raw["pre"], raw["post"], raw["signed_cnt"]
    nt = raw["node_type"].astype(str)
    nsc = raw["node_superclass"].astype(str)
    nsd = raw["node_side"].astype(str)
    fp = j55["full_3dof_leg_mn_rosters"]["flat_pools"]

    # Build target MN pools across all 6 legs
    leg_pools: dict[str, dict[str, np.ndarray]] = {}
    agg_pools: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ThC_pro", "ThC_ret", "CTr_flx", "CTr_dep_full", "Ti_flx", "Acc_ti_flx", "FTi_ext")
    }
    for leg in LEGS:
        fti_all = _to_idx(fp[f"{leg}_FTi_flexor"]["bodyIds"], id2i)
        ti_flx = np.array([i for i in fti_all if nt[i] == "Ti flexor MN"], dtype=np.int64)
        acc_flx = np.array([i for i in fti_all if nt[i] == "Acc. ti flexor MN"], dtype=np.int64)
        ctr_dep = np.unique(np.concatenate([
            _to_idx(fp[f"{leg}_CTr_extensor"]["bodyIds"], id2i),
            _to_idx(fp[f"{leg}_CTr_sternotrochanter_aux"]["bodyIds"], id2i),
            _to_idx(fp[f"{leg}_CTr_tergotrochanter_aux"]["bodyIds"], id2i),
        ]))
        d = {
            "ThC_pro": _to_idx(fp[f"{leg}_ThC_flexor_protract"]["bodyIds"], id2i),
            "ThC_ret": _to_idx(fp[f"{leg}_ThC_extensor_retract"]["bodyIds"], id2i),
            "CTr_flx": _to_idx(fp[f"{leg}_CTr_flexor"]["bodyIds"], id2i),
            "CTr_dep_full": ctr_dep,
            "Ti_flx": ti_flx,
            "Acc_ti_flx": acc_flx,
            "FTi_ext": _to_idx(fp[f"{leg}_FTi_extensor"]["bodyIds"], id2i),
        }
        leg_pools[leg] = d
        for k, arr in d.items():
            agg_pools[k].append(arr)
    agg = {k: np.unique(np.concatenate(v)) for k, v in agg_pools.items()}

    # Precompute 1-hop & 2-hop vectors w1[src] and w2[src] for each agg pool (over DNs)
    dn_mask = (nsc == "descending_neuron")
    dn_idx = np.where(dn_mask)[0]
    dn_types = sorted({nt[i] for i in dn_idx})

    # For fast scoring, map each aggregated pool -> dict(dn_type -> signed path weight)
    def _score_sources(target_idx: np.ndarray, src_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w1 = np.zeros(n, dtype=np.float64)
        m1 = np.isin(post, target_idx)
        np.add.at(w1, pre[m1], scnt[m1])
        mid = np.where(w1 != 0.0)[0]
        m2 = np.isin(post, mid) & src_mask[pre]
        w2 = np.zeros(n, dtype=np.float64)
        np.add.at(w2, pre[m2], scnt[m2].astype(np.float64) * w1[post[m2]])
        return w1, w2

    # 1. Score ALL 1,314 DNs onto aggregated 3-DoF MN pools (require bilateral L & R representation!)
    dn_1h: dict[str, dict[str, float]] = {t: {} for t in dn_types}
    dn_2h: dict[str, dict[str, float]] = {t: {} for t in dn_types}
    dn_lr_counts: dict[str, dict[str, int]] = {}
    for t in dn_types:
        idx_t = dn_idx[nt[dn_idx] == t]
        dn_lr_counts[t] = {"L": int((nsd[idx_t] == "L").sum()), "R": int((nsd[idx_t] == "R").sum()), "n": int(len(idx_t))}

    for pname, pidx in agg.items():
        w1, w2 = _score_sources(pidx, dn_mask)
        for i in dn_idx:
            t = nt[i]
            if w1[i] != 0.0:
                dn_1h[t][pname] = dn_1h[t].get(pname, 0.0) + float(w1[i])
            if w2[i] != 0.0:
                dn_2h[t][pname] = dn_2h[t].get(pname, 0.0) + float(w2[i])

    # Rank bilateral forward-walking DN candidates:
    # Favor positive CTr_dep_full (anti-gravity!), positive ThC_ret + ThC_pro (alternation substrate!),
    # positive FTi_ext/Ti_flx, and L==R>=1
    bilat_scores = []
    for t in dn_types:
        cnt = dn_lr_counts[t]
        if cnt["L"] < 1 or cnt["R"] < 1 or cnt["n"] > 10:
            continue
        p2 = dn_2h[t]
        p1 = dn_1h[t]
        c_dep = p2.get("CTr_dep_full", 0.0)
        c_flx = p2.get("CTr_flx", 0.0)
        t_ret = p2.get("ThC_ret", 0.0)
        t_pro = p2.get("ThC_pro", 0.0)
        f_ext = p2.get("FTi_ext", 0.0)
        f_ti = p2.get("Ti_flx", 0.0)
        # Forward-walking stability score: strongly rewards anti-gravity CTr_dep_full > CTr_flx,
        # balanced ThC_ret + ThC_pro, and positive leg drive
        walk_score = (c_dep - 0.5 * max(0.0, c_flx - c_dep)) + 0.6 * t_ret + 0.4 * max(0.0, t_pro) + 0.4 * f_ext + 0.3 * f_ti
        bilat_scores.append({
            "type": t,
            "counts": cnt,
            "bodyIds": [int(raw["active"][i]) for i in dn_idx[nt[dn_idx] == t]],
            "walk_score_k": round(walk_score / 1000.0, 2),
            "h1": {k: round(v, 1) for k, v in p1.items()},
            "h2_k": {k: round(v / 1000.0, 2) for k, v in p2.items()},
        })
    bilat_scores.sort(key=lambda x: -x["walk_score_k"])

    # Also pull canonical named walking DNs explicitly
    named_walk_dns = {}
    for t in ("DNg97", "DNg100", "DNp09", "DNa02", "DNa01", "DNa03", "MDN", "DNg16", "DNge079", "DNg105", "DNge038", "DNg12_e", "DNg62", "DNge078", "DNg11"):
        if t in dn_2h:
            named_walk_dns[t] = {
                "counts": dn_lr_counts.get(t, {}),
                "bodyIds": [int(raw["active"][i]) for i in dn_idx[nt[dn_idx] == t]],
                "h1": {k: round(v, 1) for k, v in dn_1h[t].items()},
                "h2_k": {k: round(v / 1000.0, 2) for k, v in dn_2h[t].items()},
            }

    # 2. T1_L grooming audit: BM_InOm_L, JO_L, aDN1/2, DNg11, DNg12_a..h -> T1_L pools (separate Ti_flx vs Acc_ti_flx vs Ti_ext)
    t1l_targets = leg_pools["T1_L"]
    groom_sources: dict[str, np.ndarray] = {
        "BM_InOm_L": np.where((np.char.find(nt, "BM_InOm") >= 0) & (nsd == "L"))[0],
        "JO_L": np.array([i for i in range(n) if nt[i].startswith(("JO-", "JO_", "JOA", "JOB", "JOC", "JOD", "JOE")) and nsd[i] == "L"], dtype=np.int64),
        "aDN1_DNg62": j52["hubs"].get("aDN1_DNg62", np.zeros(0, dtype=np.int64)),
        "aDN2_DNge078": j52["hubs"].get("aDN2_DNge078", np.zeros(0, dtype=np.int64)),
        "DNg11": dn_idx[nt[dn_idx] == "DNg11"],
        "DNg12_e": dn_idx[nt[dn_idx] == "DNg12_e"],
        "DNg12_all": dn_idx[np.char.startswith(nt[dn_idx], "DNg12")],
        "DNg16_L": dn_idx[(nt[dn_idx] == "DNg16") & (nsd[dn_idx] == "L")],
        "DNge079_L": dn_idx[(nt[dn_idx] == "DNge079") & (nsd[dn_idx] == "L")],
    }
    groom_audit: dict[str, Any] = {}
    t1l_w1: dict[str, np.ndarray] = {}
    for pk, pidx in t1l_targets.items():
        w1 = np.zeros(n, dtype=np.float64)
        m1 = np.isin(post, pidx)
        np.add.at(w1, pre[m1], scnt[m1])
        t1l_w1[pk] = w1

    # Also build 2-hop back-projection for each T1_L pool (for fast 3-hop from sensory)
    for sk, sidx in groom_sources.items():
        if len(sidx) == 0:
            continue
        # 1-hop & 2-hop forward from sensory/DN
        m_s1 = np.isin(pre, sidx)
        f1 = np.zeros(n, dtype=np.float64)
        np.add.at(f1, post[m_s1], scnt[m_s1])
        nz1 = np.where(f1 != 0.0)[0]
        m_s2 = np.isin(pre, nz1)
        f2 = np.zeros(n, dtype=np.float64)
        np.add.at(f2, post[m_s2], f1[pre[m_s2]] * scnt[m_s2].astype(np.float64))
        row: dict[str, Any] = {"n": int(len(sidx))}
        for pk, pidx in t1l_targets.items():
            h1_v = float(f1[pidx].sum())
            h2_v = float(f2[pidx].sum())
            # 3-hop dot: sum_m f2[m] * w1[m]
            h3_v = float(np.dot(f2, t1l_w1[pk]))
            row[pk] = {"h1": round(h1_v, 1), "h2_k": round(h2_v / 1000.0, 2), "h3_m": round(h3_v / 1e6, 2)}
        groom_audit[sk] = row

    # Rank bilateral/left DNs specifically for T1_L Ti_flx & CTr_flx & ThC_pro (grooming flexors > Ti_ext!)
    t1l_groom_dns = []
    w2_t1l_ti = _score_sources(t1l_targets["Ti_flx"], dn_mask)[1]
    w2_t1l_acc = _score_sources(t1l_targets["Acc_ti_flx"], dn_mask)[1]
    w2_t1l_ext = _score_sources(t1l_targets["FTi_ext"], dn_mask)[1]
    w2_t1l_lev = _score_sources(t1l_targets["CTr_flx"], dn_mask)[1]
    w2_t1l_pro = _score_sources(t1l_targets["ThC_pro"], dn_mask)[1]
    for i in dn_idx:
        g_score = 1.5 * w2_t1l_ti[i] + 0.5 * w2_t1l_acc[i] + 0.8 * w2_t1l_lev[i] + 0.6 * w2_t1l_pro[i] - 0.5 * max(0.0, w2_t1l_ext[i])
        if g_score > 15000.0:
            t1l_groom_dns.append({
                "bodyId": int(raw["active"][i]),
                "type": nt[i],
                "side": nsd[i],
                "score_k": round(g_score / 1000.0, 1),
                "Ti_flx_k": round(w2_t1l_ti[i] / 1000.0, 1),
                "Acc_ti_flx_k": round(w2_t1l_acc[i] / 1000.0, 1),
                "FTi_ext_k": round(w2_t1l_ext[i] / 1000.0, 1),
                "CTr_lev_k": round(w2_t1l_lev[i] / 1000.0, 1),
                "ThC_pro_k": round(w2_t1l_pro[i] / 1000.0, 1),
            })
    t1l_groom_dns.sort(key=lambda x: -x["score_k"])

    # 3. Proprioceptive reflex audit (1-hop & 2-hop CO/CS/HP -> same-leg 3-DoF MN pools)
    reflex_audit: dict[str, Any] = {}
    for mod in ("CO", "CS", "HP"):
        mod_out: dict[str, Any] = {}
        for leg, jleg in zip(("T1L", "T2L", "T3L"), ("T1_L", "T2_L", "T3_L")):
            sidx = j52["sensory"][mod][leg]
            if len(sidx) == 0:
                continue
            m_s1 = np.isin(pre, sidx)
            f1 = np.zeros(n, dtype=np.float64)
            np.add.at(f1, post[m_s1], scnt[m_s1])
            nz1 = np.where(f1 != 0.0)[0]
            m_s2 = np.isin(pre, nz1)
            f2 = np.zeros(n, dtype=np.float64)
            np.add.at(f2, post[m_s2], f1[pre[m_s2]] * scnt[m_s2].astype(np.float64))
            row = {"n_sens": int(len(sidx))}
            for pk, pidx in leg_pools[jleg].items():
                row[pk] = {"h1": round(float(f1[pidx].sum()), 1), "h2_k": round(float(f2[pidx].sum()) / 1000.0, 2)}
            mod_out[leg] = row
        reflex_audit[mod] = mod_out

    out = {
        "schema_version": "audit_v32b_dn_and_grooming_map_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "top_20_bilateral_walking_dns": bilat_scores[:20],
        "named_walking_and_grooming_dns": named_walk_dns,
        "grooming_sensory_and_dn_to_T1L": groom_audit,
        "top_20_T1L_flex_grooming_dns": t1l_groom_dns[:20],
        "proprioceptive_same_leg_reflexes": reflex_audit,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[AUDIT] Done in {out['elapsed_sec']:.1f}s -> {OUT_JSON}")
    print("\n=== TOP 12 BILATERAL WALKING DNs (by CTr_dep_full + ThC_ret/pro + FTi) ===")
    for r in bilat_scores[:12]:
        print(f"  {r['type']:12s} n={r['counts']['n']} score={r['walk_score_k']:+7.1f}k | h2_k={r['h2_k']}")
    print("\n=== NAMED WALKING DNs (h2_k) ===")
    for k in ("DNg97", "DNg100", "DNp09", "DNa02", "MDN", "DNg16", "DNge079", "DNg12_e", "DNg62"):
        if k in named_walk_dns:
            print(f"  {k:10s}: {named_walk_dns[k]['h2_k']}")
    print("\n=== TOP 10 T1_L GROOMING FLEXOR DNs (Ti_flx + CTr_lev + ThC_pro - FTi_ext) ===")
    for r in t1l_groom_dns[:10]:
        print(f"  {r['type']:10s}_{r['side']} id={r['bodyId']} score={r['score_k']:+6.1f}k | Ti={r['Ti_flx_k']:+5.1f} Acc={r['Acc_ti_flx_k']:+5.1f} Ext={r['FTi_ext_k']:+5.1f} Lev={r['CTr_lev_k']:+5.1f} Pro={r['ThC_pro_k']:+5.1f}")
    print("\n=== GROOMING SENSORY/DN -> T1_L POOLS ===")
    for sk, row in groom_audit.items():
        print(f"  {sk:14s} (n={row['n']:3d}): Ti_flx={row['Ti_flx']['h3_m']:+.2f}M Acc={row['Acc_ti_flx']['h3_m']:+.2f}M Ext={row['FTi_ext']['h3_m']:+.2f}M Lev={row['CTr_flx']['h3_m']:+.2f}M Pro={row['ThC_pro']['h3_m']:+.2f}M")


if __name__ == "__main__":
    main()
