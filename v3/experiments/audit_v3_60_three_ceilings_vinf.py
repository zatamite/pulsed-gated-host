"""Volume 3 Audit 60 (Local CPU): Three-Ceilings COBA V_inf & Glutamate Sign Autopsy.

Read-only exact analytical audit on MaleCNS v1.0 traced-only (`min_w=1` primary + `min_w=5` check),
strict `NT_HYGIENE`, zero weight edits, zero GPU usage.

Under V3 COBA (`E_e=0.0, E_i=-70.0, E_L=-52.0, V_th=-45.0 mV, g_L=1.0`,
`g_e=0.0053`, `g_i in {0.0068, 0.0080, 0.0106}`):
  V_inf(r_E, r_I) = (g_L*E_L + g_e*W_E*r_E*E_e + g_i*W_I*r_I*E_i) / (g_L + g_e*W_E*r_E + g_i*W_I*r_I)
  V_inf_hi(r_E/r_I) = (g_i*W_I*E_i) / (g_e*W_E*(r_E/r_I) + g_i*W_I)
  min(r_E/r_I) for V_inf_hi > -45 mV = (g_i*W_I*25) / (g_e*W_E*45)

Three Walls Audited:
  1. Dark EPG Ring Attractor: Delta7, EPG, PEN_a(PEN1), PEN_b(PEN2), PFL3, ER/ExR ring neurons.
  2. Silent ON T4a/T4b vs Working OFF T5a/T5b:
     - Audits BOTH L1 -> Mi1/Tm3/Mi4/Mi9/C2/C3/CT1 (sign-inverting GluCl hop in vivo!)
     - AND Mi1/Tm3/Mi4/Mi9/C2/C3/CT1 -> T4a/T4b vs L2/L3/Tm1/Tm2/Tm4/Tm9/CT1 -> T5a/T5b.
  3. Courtship vPR6 (8n) Counterfactual Matrix:
     - Baseline NT_HYGIENE, vMS11 Glu->+1, DNp36 Glu->+1, both Glu->+1, all Glu->+1 bound,
       and top 4 GABAergic INs (IN05B037, IN06B059, IN05B057, IN00A032) silenced,
       plus 2-hop P1 -> X -> vPR6 signed gain under each counterfactual.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl

JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
JOB59_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job59_walk_phase_and_vpr6_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_60_three_ceilings_vinf.json"

E_E = 0.0
E_I = -70.0
E_L = -52.0
V_TH = -45.0
G_L = 1.0
G_E = 0.0053
GI_SWEEP = (0.0068, 0.0080, 0.0106)
TOP4_GABA_INS = ("IN05B037", "IN06B059", "IN05B057", "IN00A032")


def _v_inf(w_e: float, w_i: float, g_e: float, g_i: float, r_e: float, r_i: float, e_l: float = E_L, g_tonic_e: float = 0.0) -> float:
    ge_tot = g_e * w_e * r_e + g_tonic_e
    gi_tot = g_i * w_i * r_i
    return float((G_L * e_l + ge_tot * E_E + gi_tot * E_I) / (G_L + ge_tot + gi_tot))


def _v_inf_hi(w_e: float, w_i: float, g_e: float, g_i: float, ratio_ei: float = 1.0) -> float:
    num = g_i * w_i * E_I
    den = g_e * w_e * ratio_ei + g_i * w_i
    return float(num / den) if den > 0.0 else float(E_L)


def _min_rE_over_rI(w_e: float, w_i: float, g_e: float, g_i: float) -> float | None:
    if w_e <= 0.0 or g_e <= 0.0:
        return None
    if w_i <= 0.0:
        return 0.0
    # Solve (g_i * w_i * (-70)) / (g_e * w_e * ratio + g_i * w_i) = -45
    return float((g_i * w_i * 25.0) / (g_e * w_e * 45.0))


def _min_e_l_for_thresh(w_e: float, w_i: float, g_e: float, g_i: float, r_hz: float = 10.0) -> float:
    # Solve (G_L * E_L + gi*WI*r*(-70)) / (G_L + ge*WE*r + gi*WI*r) = -45
    ge_tot = g_e * w_e * r_hz
    gi_tot = g_i * w_i * r_hz
    return float((V_TH * (G_L + ge_tot + gi_tot) - gi_tot * E_I) / G_L)


def _min_g_tonic_e_for_thresh(w_e: float, w_i: float, g_e: float, g_i: float, r_hz: float = 10.0) -> float:
    # Solve (G_L*E_L + g_tonic*0 + gi*WI*r*(-70)) / (G_L + ge*WE*r + g_tonic + gi*WI*r) = -45
    ge_tot = g_e * w_e * r_hz
    gi_tot = g_i * w_i * r_hz
    val = (G_L * (E_L - V_TH) + gi_tot * (E_I - V_TH) - ge_tot * V_TH) / V_TH
    return float(max(0.0, val))


def _coba_metrics(w_e: float, w_i: float, w_glu: float = 0.0, n_post: int = 1) -> dict[str, Any]:
    we_p = w_e / max(1, n_post)
    wi_p = w_i / max(1, n_post)
    wg_p = w_glu / max(1, n_post)
    out: dict[str, Any] = {
        "n_post": int(n_post),
        "W_E_total": float(w_e),
        "W_I_total": float(w_i),
        "W_Glu_in_I_total": float(w_glu),
        "W_E_per_neuron": float(we_p),
        "W_I_per_neuron": float(wi_p),
        "W_Glu_per_neuron": float(wg_p),
        "E_over_I": float(w_e / w_i) if w_i > 0.0 else None,
        "E_over_I_if_all_glu_exc": float((w_e + w_glu) / (w_i - w_glu)) if (w_i - w_glu) > 0.0 else None,
        "gi_sweep": {},
    }
    for gi in GI_SWEEP:
        k = f"gi_{gi:.4f}"
        out["gi_sweep"][k] = {
            "v_inf_r10_mv": _v_inf(we_p, wi_p, G_E, gi, 10.0, 10.0),
            "v_inf_r20_mv": _v_inf(we_p, wi_p, G_E, gi, 20.0, 20.0),
            "v_inf_hi_mv": _v_inf_hi(we_p, wi_p, G_E, gi, 1.0),
            "v_inf_hi_if_all_glu_exc_mv": _v_inf_hi(we_p + wg_p, max(0.0, wi_p - wg_p), G_E, gi, 1.0),
            "min_rE_over_rI_for_spike": _min_rE_over_rI(we_p, wi_p, G_E, gi),
            "min_rE_over_rI_if_all_glu_exc": _min_rE_over_rI(we_p + wg_p, max(0.0, wi_p - wg_p), G_E, gi),
            "min_E_L_mv_at_r10": _min_e_l_for_thresh(we_p, wi_p, G_E, gi, 10.0),
            "min_g_tonic_e_at_r10": _min_g_tonic_e_for_thresh(we_p, wi_p, G_E, gi, 10.0),
        }
    return out


def _audit_edge_table(
    pre_idx: np.ndarray,
    post_idx: np.ndarray,
    raw_w: np.ndarray,
    node_nt: np.ndarray,
    node_type: np.ndarray,
    node_class: np.ndarray,
    min_w: int,
) -> dict[str, np.ndarray]:
    keep = (pre_idx != post_idx) & (raw_w >= float(min_w))
    p = pre_idx[keep]
    q = post_idx[keep]
    w = raw_w[keep]
    nt = node_nt[p]
    is_kc = node_class == "Kenyon_Cell"
    is_kckc = is_kc[p] & is_kc[q]
    sgn = np.zeros_like(w, dtype=np.float32)
    sgn[nt == "acetylcholine"] = 1.0
    sgn[(nt == "gaba") | (nt == "glutamate") | (nt == "histamine")] = -1.0
    sgn[is_kckc] = 1.0
    return {"pre": p, "post": q, "w": w, "nt": nt, "sgn": sgn}


def _pool_incoming_report(
    name: str,
    target_idx: np.ndarray,
    edges: dict[str, np.ndarray],
    node_type: np.ndarray,
    node_nt: np.ndarray,
    top_k: int = 15,
    exclude_self_pool: bool = False,
) -> dict[str, Any]:
    n_t = int(len(target_idx))
    if n_t == 0:
        return {"name": name, "n_post": 0, "error": "empty_pool"}
    tset = set(int(i) for i in target_idx)
    tmask = np.zeros(len(node_type), dtype=bool)
    tmask[target_idx] = True
    m = tmask[edges["post"]]
    if exclude_self_pool:
        m = m & (~tmask[edges["pre"]])
    p = edges["pre"][m]
    w = edges["w"][m].astype(np.float64)
    nt = edges["nt"][m]
    sgn = edges["sgn"][m]

    by_nt: dict[str, float] = defaultdict(float)
    w_e = 0.0
    w_i = 0.0
    w_glu = 0.0
    w_muted = 0.0
    by_type: dict[tuple[str, str], float] = defaultdict(float)
    for pi, wi, nti, si in zip(p, w, nt, sgn):
        nt_s = str(nti) if str(nti) else "unknown"
        by_nt[nt_s] += float(wi)
        if si > 0:
            w_e += float(wi)
        elif si < 0:
            w_i += float(wi)
            if nt_s == "glutamate":
                w_glu += float(wi)
        else:
            w_muted += float(wi)
        ty = str(node_type[int(pi)]) if str(node_type[int(pi)]) else "<untyped>"
        by_type[(ty, nt_s)] += float(wi)

    tot_nz = w_e + w_i
    top_partners = [
        {
            "type": ty,
            "nt": nts,
            "syn": float(syn),
            "frac_of_nonmuted": float(syn / tot_nz) if tot_nz > 0 else 0.0,
            "nt_hygiene_sign": 1.0 if nts == "acetylcholine" else (-1.0 if nts in ("gaba", "glutamate", "histamine") else 0.0),
        }
        for (ty, nts), syn in sorted(by_type.items(), key=lambda kv: -kv[1])[:top_k]
    ]
    return {
        "name": name,
        "exclude_self_pool": exclude_self_pool,
        "nt_syn_breakdown": {k: float(v) for k, v in sorted(by_nt.items(), key=lambda kv: -kv[1])},
        "w_muted_total": float(w_muted),
        "coba": _coba_metrics(w_e, w_i, w_glu, n_t),
        "top_presynaptic_types": top_partners,
    }


def _pairwise_type_matrix(
    pre_pools: dict[str, np.ndarray],
    post_pools: dict[str, np.ndarray],
    edges: dict[str, np.ndarray],
) -> dict[str, Any]:
    n_tot = len(edges["sgn"])
    _ = n_tot
    n_nodes = max(int(edges["pre"].max()), int(edges["post"].max())) + 1
    out: dict[str, Any] = {}
    for pn, pidx in pre_pools.items():
        if len(pidx) == 0:
            continue
        pm = np.zeros(n_nodes, dtype=bool)
        pm[pidx] = True
        m_pre = pm[edges["pre"]]
        pe = edges["post"][m_pre]
        we = edges["w"][m_pre].astype(np.float64)
        se = edges["sgn"][m_pre].astype(np.float64)
        nte = edges["nt"][m_pre]
        row: dict[str, Any] = {}
        for qn, qidx in post_pools.items():
            if len(qidx) == 0:
                continue
            qm = np.zeros(n_nodes, dtype=bool)
            qm[qidx] = True
            mq = qm[pe]
            if not np.any(mq):
                row[qn] = {"syn_total": 0.0, "signed_total": 0.0, "per_post": 0.0}
                continue
            wtot = float(we[mq].sum())
            stot = float((we[mq] * se[mq]).sum())
            nts, cnts = np.unique(nte[mq].astype(str), return_counts=True)
            dom_nt = str(nts[int(np.argmax(cnts))]) if len(nts) else "unknown"
            row[qn] = {
                "syn_total": wtot,
                "signed_total": stot,
                "per_post": float(wtot / max(1, len(qidx))),
                "signed_per_post": float(stot / max(1, len(qidx))),
                "dominant_nt": dom_nt,
            }
        out[pn] = row
    return out


def _run_for_min_w(raw: dict[str, Any], j55_rosters: dict[str, Any], p1_bids: list[int], min_w: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    wt = raw["wt_df"]
    active = raw["active"]
    id_to_idx = raw["id_to_idx"]
    b_pre = wt["body_pre"].to_numpy(dtype=np.int64)
    b_post = wt["body_post"].to_numpy(dtype=np.int64)
    raw_w = wt["weight"].to_numpy(dtype=np.float32)
    pre_all = np.searchsorted(active, b_pre).astype(np.int32)
    post_all = np.searchsorted(active, b_post).astype(np.int32)
    edges = _audit_edge_table(pre_all, post_all, raw_w, raw["node_nt"], raw["node_type"], raw["node_class"], min_w)

    nt_arr = raw["node_type"].astype(str)
    nt_str = raw["node_nt"].astype(str)
    n_nodes = int(raw["n_neurons"])

    def by_type(tname: str) -> np.ndarray:
        return np.where(nt_arr == tname)[0].astype(np.int64)

    def by_j55(key: str) -> np.ndarray:
        r = j55_rosters[key]
        bids = r.get("L", []) + r.get("R", []) + r.get("other", [])
        return np.array(sorted({id_to_idx[int(b)] for b in bids if int(b) in id_to_idx}), dtype=np.int64)

    # ---- WALL 1: Dark EPG Ring Attractor ----
    cx_pools = {
        "Delta7": by_type("Delta7"),
        "EPG": by_type("EPG"),
        "PEN_a": by_type("PEN_a(PEN1)"),
        "PEN_b": by_type("PEN_b(PEN2)"),
        "PFL3": by_type("PFL3"),
        "R_ring_ER": by_j55("R_ring_ER"),
        "R_ring_ExR": by_j55("R_ring_ExR"),
    }
    wall1_pools = {k: _pool_incoming_report(k, idx, edges, nt_arr, nt_str, top_k=15, exclude_self_pool=False) for k, idx in cx_pools.items()}
    wall1_excl_self = {k: _pool_incoming_report(f"{k}_no_self", idx, edges, nt_arr, nt_str, top_k=10, exclude_self_pool=True) for k, idx in cx_pools.items() if k in ("Delta7", "EPG", "PEN_a", "PEN_b")}
    # Check Delta7 Glu->+1 counterfactual (since Delta7 is Glu in Drosophila and inhibits EPG/PEN via GluCl in vivo,
    # whereas EPG->Delta7 is ACh, wait: check if ANY Glu->Delta7 exists!)
    wall1_matrix = _pairwise_type_matrix(cx_pools, cx_pools, edges)

    # ---- WALL 2: Silent ON T4a/T4b vs Working OFF T5a/T5b ----
    t_pools = {k: by_type(k) for k in ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")}
    on_pre = {k: by_type(k) for k in ("L1", "Mi1", "Tm3", "Mi4", "Mi9", "C2", "C3", "CT1")}
    off_pre = {k: by_type(k) for k in ("L2", "L3", "Tm1", "Tm2", "Tm4", "Tm9", "CT1")}
    wall2_t_reports = {k: _pool_incoming_report(k, idx, edges, nt_arr, nt_str, top_k=15) for k, idx in t_pools.items()}
    wall2_mid_reports = {k: _pool_incoming_report(k, idx, edges, nt_arr, nt_str, top_k=12) for k, idx in {**on_pre, **off_pre}.items() if k != "CT1"}
    wall2_on_to_t4 = _pairwise_type_matrix(on_pre, {k: t_pools[k] for k in ("T4a", "T4b", "T4c", "T4d")}, edges)
    wall2_off_to_t5 = _pairwise_type_matrix(off_pre, {k: t_pools[k] for k in ("T5a", "T5b", "T5c", "T5d")}, edges)
    wall2_l1_to_mid = _pairwise_type_matrix({"L1": on_pre["L1"], "L2": off_pre["L2"], "L3": off_pre["L3"]}, {k: on_pre[k] for k in ("Mi1", "Tm3", "Mi4", "Mi9", "C2", "C3", "CT1")} | {k: off_pre[k] for k in ("Tm1", "Tm2", "Tm4", "Tm9")}, edges)

    # Specific counterfactual on T4a/T4b: Mi9 (Glu) -> +1 vs baseline (-1), and L1 (Glu) -> +1 on Mi1/Tm3
    mi9_set = set(int(i) for i in on_pre["Mi9"])
    l1_set = set(int(i) for i in on_pre["L1"])
    t4_cf: dict[str, Any] = {}
    for tk in ("T4a", "T4b"):
        tidx = t_pools[tk]
        tm = np.zeros(n_nodes, dtype=bool)
        tm[tidx] = True
        m = tm[edges["post"]]
        p = edges["pre"][m]
        w = edges["w"][m].astype(np.float64)
        s = edges["sgn"][m].astype(np.float64)
        is_mi9 = np.isin(p, list(mi9_set))
        is_l1 = np.isin(p, list(l1_set))
        we0 = float(w[s > 0].sum())
        wi0 = float(w[s < 0].sum())
        w_mi9_neg = float(w[is_mi9 & (s < 0)].sum())
        w_l1_neg = float(w[is_l1 & (s < 0)].sum())
        n_t = max(1, len(tidx))
        t4_cf[tk] = {
            "baseline": _coba_metrics(we0, wi0, 0.0, n_t),
            "mi9_glu_to_exc": _coba_metrics(we0 + w_mi9_neg, wi0 - w_mi9_neg, 0.0, n_t),
            "l1_glu_to_exc": _coba_metrics(we0 + w_l1_neg, wi0 - w_l1_neg, 0.0, n_t),
            "mi9_direct_syn": float(w[is_mi9].sum()),
            "l1_direct_syn": float(w[is_l1].sum()),
        }

    # ---- WALL 3: Courtship vPR6 (8n) Counterfactual Matrix ----
    vpr6_idx = by_type("vPR6")
    vms11_idx = by_type("vMS11")
    dnp36_idx = by_type("DNp36")
    p1_idx = np.array(sorted({id_to_idx[int(b)] for b in p1_bids if int(b) in id_to_idx}), dtype=np.int64)
    gaba4_idx = np.unique(np.concatenate([by_type(t) for t in TOP4_GABA_INS]))

    vpr6_mask = np.zeros(n_nodes, dtype=bool)
    vpr6_mask[vpr6_idx] = True
    mv = vpr6_mask[edges["post"]]
    vp_pre = edges["pre"][mv]
    vp_w = edges["w"][mv].astype(np.float64)
    vp_nt = edges["nt"][mv]
    vp_sgn = edges["sgn"][mv].astype(np.float64)
    vp_type = nt_arr[vp_pre]

    # Exact P1 -> X edge map (1-hop) for 2-hop P1 -> X -> vPR6 signed gain under each sign rule
    p1_mask = np.zeros(n_nodes, dtype=bool)
    p1_mask[p1_idx] = True
    mp1 = p1_mask[edges["pre"]]
    p1_out_w = np.zeros(n_nodes, dtype=np.float64)
    # P1 is cholinergic (+1.0)
    np.add.at(p1_out_w, edges["post"][mp1], edges["w"][mp1].astype(np.float64) * edges["sgn"][mp1].astype(np.float64))

    def eval_vpr6_cf(label: str, flip_glu_types: set[str] | None, all_glu_exc: bool, sil_types: set[str], excl_self: bool) -> dict[str, Any]:
        sgn_cf = vp_sgn.copy()
        w_cf = vp_w.copy()
        keep = np.ones(len(w_cf), dtype=bool)
        if excl_self:
            keep &= ~vpr6_mask[vp_pre]
        if sil_types:
            sm = np.isin(vp_type, list(sil_types))
            keep &= ~sm
        if all_glu_exc:
            sgn_cf[vp_nt == "glutamate"] = 1.0
        elif flip_glu_types:
            fm = np.isin(vp_type, list(flip_glu_types)) & (vp_nt == "glutamate")
            sgn_cf[fm] = 1.0
        we = float(w_cf[keep & (sgn_cf > 0)].sum())
        wi = float(w_cf[keep & (sgn_cf < 0)].sum())
        wglu = float(w_cf[keep & (sgn_cf < 0) & (vp_nt == "glutamate")].sum())
        # 2-hop P1 -> X -> vPR6 signed sum
        p1_x = p1_out_w[vp_pre[keep]]
        two_hop_signed = float(np.sum(p1_x * (w_cf[keep] * sgn_cf[keep])))
        # Breakdown of DNp36 and vMS11 2-hop
        dnp36_2h = float(np.sum(p1_out_w[vp_pre[keep & (vp_type == "DNp36")]] * (w_cf[keep & (vp_type == "DNp36")] * sgn_cf[keep & (vp_type == "DNp36")])))
        vms11_2h = float(np.sum(p1_out_w[vp_pre[keep & (vp_type == "vMS11")]] * (w_cf[keep & (vp_type == "vMS11")] * sgn_cf[keep & (vp_type == "vMS11")])))
        return {
            "label": label,
            "coba": _coba_metrics(we, wi, wglu, len(vpr6_idx)),
            "p1_2hop_to_vpr6_signed_total": two_hop_signed,
            "p1_2hop_via_DNp36": dnp36_2h,
            "p1_2hop_via_vMS11": vms11_2h,
        }

    wall3_cfs = [
        eval_vpr6_cf("baseline_incl_self", None, False, set(), False),
        eval_vpr6_cf("baseline_excl_self", None, False, set(), True),
        eval_vpr6_cf("vMS11_glu_exc_incl_self", {"vMS11"}, False, set(), False),
        eval_vpr6_cf("DNp36_glu_exc_incl_self", {"DNp36"}, False, set(), False),
        eval_vpr6_cf("vMS11_plus_DNp36_glu_exc_incl_self", {"vMS11", "DNp36"}, False, set(), False),
        eval_vpr6_cf("vMS11_plus_DNp36_glu_exc_excl_self", {"vMS11", "DNp36"}, False, set(), True),
        eval_vpr6_cf("all_glu_exc_bound_incl_self", None, True, set(), False),
        eval_vpr6_cf("top4_gaba_silenced_incl_self", None, False, set(TOP4_GABA_INS), False),
        eval_vpr6_cf("top4_gaba_silenced_plus_vMS11_DNp36_glu_exc", {"vMS11", "DNp36"}, False, set(TOP4_GABA_INS), False),
    ]

    # Top P1 -> X -> vPR6 2-hop contributors (baseline)
    p1_2h_by_type: dict[tuple[str, str], float] = defaultdict(float)
    for pi, wi, nti, si in zip(vp_pre, vp_w, vp_nt, vp_sgn):
        if p1_out_w[int(pi)] != 0.0 and si != 0.0:
            p1_2h_by_type[(str(nt_arr[int(pi)]), str(nti))] += float(p1_out_w[int(pi)] * wi * si)
    top_p1_2h_pos = [
        {"type": k[0], "nt": k[1], "signed_2hop": float(v)}
        for k, v in sorted(p1_2h_by_type.items(), key=lambda kv: -kv[1])[:10]
    ]
    top_p1_2h_neg = [
        {"type": k[0], "nt": k[1], "signed_2hop": float(v)}
        for k, v in sorted(p1_2h_by_type.items(), key=lambda kv: kv[1])[:10]
    ]

    return {
        "min_w": int(min_w),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "wall1_dark_epg_ring": {
            "pool_reports_incl_self": wall1_pools,
            "pool_reports_excl_self": wall1_excl_self,
            "pairwise_cx_matrix": wall1_matrix,
        },
        "wall2_on_t4_vs_off_t5": {
            "t_pools": wall2_t_reports,
            "interneuron_pools": wall2_mid_reports,
            "on_to_t4_matrix": wall2_on_to_t4,
            "off_to_t5_matrix": wall2_off_to_t5,
            "l1_l2_l3_to_interneurons": wall2_l1_to_mid,
            "t4_glu_counterfactuals": t4_cf,
        },
        "wall3_courtship_vpr6": {
            "roster_counts": {
                "vPR6": int(len(vpr6_idx)),
                "vMS11": int(len(vms11_idx)),
                "DNp36": int(len(dnp36_idx)),
                "P1_strict": int(len(p1_idx)),
                "top4_gaba_ins": int(len(gaba4_idx)),
            },
            "vpr6_incoming_incl_self": _pool_incoming_report("vPR6", vpr6_idx, edges, nt_arr, nt_str, top_k=15, exclude_self_pool=False),
            "vpr6_incoming_excl_self": _pool_incoming_report("vPR6_no_self", vpr6_idx, edges, nt_arr, nt_str, top_k=15, exclude_self_pool=True),
            "counterfactual_matrix": wall3_cfs,
            "top_p1_2hop_positive": top_p1_2h_pos,
            "top_p1_2hop_negative": top_p1_2h_neg,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[Audit 60] Loading MaleCNS v1.0 raw table (min_w=1, pure CPU)...")
    raw = mcl.load_malecns_raw(min_w=1)
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    j59 = json.loads(JOB59_JSON.read_text(encoding="utf-8"))
    j55_rosters = j55["on_pathway_and_epg_rosters"]["rosters"]
    p1_bids = j59["part2_stage0_courtship_vpr6_blueprint"]["rosters"]["P1_strict"]["bodyIds"]

    print("[Audit 60] Running min_w=1 primary...")
    r1 = _run_for_min_w(raw, j55_rosters, p1_bids, min_w=1)
    print(f"  -> min_w=1 done in {r1['elapsed_sec']:.2f}s")
    print("[Audit 60] Running min_w=5 cross-check...")
    r5 = _run_for_min_w(raw, j55_rosters, p1_bids, min_w=5)
    print(f"  -> min_w=5 done in {r5['elapsed_sec']:.2f}s")

    # Compact executive summary
    w1p = r1["wall1_dark_epg_ring"]["pool_reports_incl_self"]
    w2t = r1["wall2_on_t4_vs_off_t5"]["t_pools"]
    w3cf = {x["label"]: x for x in r1["wall3_courtship_vpr6"]["counterfactual_matrix"]}

    out = {
        "schema_version": "audit_v3_60_three_ceilings_vinf_v1",
        "auditor_mode": "local_cpu_pc",
        "read_only": True,
        "connectome": raw["meta"],
        "coba_ref": {"E_e": E_E, "E_i": E_I, "E_L": E_L, "V_th": V_TH, "g_L": G_L, "g_e": G_E, "gi_sweep": list(GI_SWEEP)},
        "summary_min_w_1_gi_0080": {
            "wall1_dark_epg": {
                k: {
                    "E_over_I": w1p[k]["coba"]["E_over_I"],
                    "v_inf_hi_mv": w1p[k]["coba"]["gi_sweep"]["gi_0.0080"]["v_inf_hi_mv"],
                    "min_rE_over_rI": w1p[k]["coba"]["gi_sweep"]["gi_0.0080"]["min_rE_over_rI_for_spike"],
                }
                for k in ("Delta7", "EPG", "PEN_a", "PEN_b", "PFL3", "R_ring_ER")
            },
            "wall2_t4_vs_t5": {
                k: {
                    "E_over_I": w2t[k]["coba"]["E_over_I"],
                    "v_inf_hi_mv": w2t[k]["coba"]["gi_sweep"]["gi_0.0080"]["v_inf_hi_mv"],
                    "min_rE_over_rI": w2t[k]["coba"]["gi_sweep"]["gi_0.0080"]["min_rE_over_rI_for_spike"],
                }
                for k in ("T4a", "T4b", "T5a", "T5b")
            },
            "wall3_vpr6": {
                lbl: {
                    "E_over_I": w3cf[lbl]["coba"]["E_over_I"],
                    "v_inf_hi_mv": w3cf[lbl]["coba"]["gi_sweep"]["gi_0.0080"]["v_inf_hi_mv"],
                    "p1_2hop_signed": w3cf[lbl]["p1_2hop_to_vpr6_signed_total"],
                }
                for lbl in w3cf
            },
        },
        "min_w_1": r1,
        "min_w_5": r5,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[Audit 60] Saved -> {OUT_JSON} (total={out['total_elapsed_sec']:.2f}s)")
    print(json.dumps(out["summary_min_w_1_gi_0080"], indent=2))


if __name__ == "__main__":
    main()
