"""Export compact real MaleCNS v1.0 COBA sub-connectome (COBASUB01, v7.0)
for 'Window Into the Mind v7.0' 3rd browser tab (`coba.html`, CPU-only).

Strictly exports ONLY Mac Job 53 GO & explicitly caveated CONDITIONAL_GO circuits
at min_w=1, NT_HYGIENE (zero per-edge edits, zero backprop, zero DC subtraction):
  - GO #1: Real CSR split into W_exc / W_inh supporting live COBA <-> CUBA-exact toggle
  - GO #2: Graded OFF-pathway optomotor: real L2/L3 (with true 2D (u,v) eye coords,
           marked graded non-spiking) -> top Tm relays -> T5a/T5b -> HS / DNp15
  - GO #6: AN+SA tonic gain-control brake: top Job 52 vnc_sensory (rootSide) ->
           top ANs & SAs -> top brain relays -> MDN, DNa01/02/03, oDN1, DNp09, aDN1/2, T1_flex
  - CONDITIONAL_GO #4: Chemical-only pixel-looming sensory: LPLC2, LC4, DNp01_GF
  - CONDITIONAL_GO #10: Sugar LB3b/c -> MN9 + open-loop CX S1 probe (EPG/FC2/PFL3/DNa02)

Explicitly EXCLUDED (NO_GO): T4 ON-pathway (0 Hz), symmetric ShakB escape jump,
MuJoCo body autopilot, Dark EPG persistence, S2 180-deg swap, vPR6 wing song.
"""

from __future__ import annotations

import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from v2.engine.job52_rosters import LEGS, load_job52_embodied_rosters
from v2.engine.optic_eye_map import build_malecns_2d_eye_map

OUT_BIN = REPO_ROOT / "demo" / "assets" / "coba_subconnectome_v7.bin"
OUT_WEB_BIN = REPO_ROOT / "demo" / "web" / "public" / "assets" / "coba_subconnectome_v7.bin"
OUT_META = REPO_ROOT / "demo" / "assets" / "coba_subconnectome_v7_meta.json"


def _top_k_bridge(pre: np.ndarray, post: np.ndarray, abs_w: np.ndarray, n: int, src: np.ndarray, dst: np.ndarray, k: int) -> list[int]:
    if len(src) == 0 or len(dst) == 0 or k <= 0:
        return []
    sm = np.zeros(n, dtype=bool); sm[src] = True
    dm = np.zeros(n, dtype=bool); dm[dst] = True
    s_in = np.bincount(post[sm[pre]], weights=abs_w[sm[pre]], minlength=n)
    s_out = np.bincount(pre[dm[post]], weights=abs_w[dm[post]], minlength=n)
    score = s_in * s_out
    order = np.argsort(-score)
    return [int(i) for i in order[:k] if score[i] > 0.0]


def _top_k_out(pre: np.ndarray, abs_w: np.ndarray, n: int, cands: np.ndarray, k: int) -> list[int]:
    if len(cands) <= k:
        return sorted(int(i) for i in cands)
    cm = np.zeros(n, dtype=bool); cm[cands] = True
    ow = np.bincount(pre[cm[pre]], weights=abs_w[cm[pre]], minlength=n)
    return sorted(int(i) for i in sorted(cands, key=lambda x: -float(ow[x]))[:k])


def _sample_eye_subset(idx: np.ndarray, u: np.ndarray, v: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically stride-sample k cells evenly across the 2D eye u coordinate."""
    if len(idx) <= k:
        return idx, u, v
    order = np.lexsort((v, u))
    pick = order[np.linspace(0, len(order) - 1, k).round().astype(np.int64)]
    return idx[pick], u[pick], v[pick]


def main() -> None:
    t0 = time.perf_counter()
    print("[COBASUB01] Loading MaleCNS v1.0 min_w=1 (NT_HYGIENE)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    scnt = raw["signed_cnt"]
    abs_w = np.abs(scnt).astype(np.float64)
    nt = raw["node_type"].astype(str)
    sc = raw["node_superclass"].astype(str)
    side = raw["node_side"].astype(str)

    eye = build_malecns_2d_eye_map(raw)
    j52 = load_job52_embodied_rosters(id_to_idx)
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)

    # --- 1. GO #2: FULL real graded OFF-pathway optomotor (zero spatial loss!) ---
    l2L, u2L, v2L = eye["l2_L"]
    l2R, u2R, v2R = eye["l2_R"]
    l3L, u3L, v3L = eye["l3_L"]
    l3R, u3R, v3R = eye["l3_R"]

    t5a_L = np.array(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_L"] if int(b) in id_to_idx), dtype=np.int64)
    t5a_R = np.array(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=np.int64)
    t5b_L = np.array(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_L"] if int(b) in id_to_idx), dtype=np.int64)
    t5b_R = np.array(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=np.int64)
    t5_all = np.unique(np.concatenate([t5a_L, t5a_R, t5b_L, t5b_R]))
    lam_all = np.unique(np.concatenate([l2L, l2R, l3L, l3R]))

    # Keep ALL canonical Tm1/Tm2/Tm4/Tm9/CT1 OFF-pathway + core inhibitory surround (Mi4/Mi9/C2/C3/L4/L5/Dm/TmY)
    tm_off_mask = np.isin(nt, ["Tm1", "Tm2", "Tm4", "Tm9", "CT1", "C2", "C3", "Mi4", "Mi9", "L4", "L5", "Dm12", "Dm15"])
    tm_off_all = np.where(tm_off_mask)[0].astype(np.int64)
    # Also include top inhibitory partners of HS/DNp15/T5 to restore real E/I balance!
    inh_m = scnt < 0
    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]
    hs_L = np.array(mcl.side_ids_from_records(hs_recs, id_to_idx, "L"), dtype=np.int64)
    hs_R = np.array(mcl.side_ids_from_records(hs_recs, id_to_idx, "R"), dtype=np.int64)
    dn15_L = np.array(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "L"), dtype=np.int64)
    dn15_R = np.array(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "R"), dtype=np.int64)
    opto_dst = np.zeros(n, dtype=bool); opto_dst[np.concatenate([hs_L, hs_R, dn15_L, dn15_R])] = True
    inh_to_hs = np.bincount(pre[inh_m & opto_dst[post]], weights=abs_w[inh_m & opto_dst[post]], minlength=n)
    top_inh_hs = np.argsort(-inh_to_hs)[:160]
    top_inh_hs = top_inh_hs[inh_to_hs[top_inh_hs] > 0]

    t5a_L_keep, t5a_R_keep, t5b_L_keep, t5b_R_keep = t5a_L, t5a_R, t5b_L, t5b_R
    tm_relays_L = tm_off_all
    tm_relays_R = top_inh_hs
    opto_relays = np.array(_top_k_bridge(pre, post, abs_w, n, t5_all, np.concatenate([hs_L, hs_R, dn15_L, dn15_R]), 240), dtype=np.int64)

    # --- 2. GO #6: AN+SA tonic gain-control brake ---
    co_all = np.unique(np.concatenate([j52["sensory"]["CO"][lg] for lg in LEGS]))
    cs_all = np.unique(np.concatenate([j52["sensory"]["CS"][lg] for lg in LEGS]))
    hp_all = np.unique(np.concatenate([j52["sensory"]["HP"][lg] for lg in LEGS]))
    halt_all = np.unique(np.concatenate([j52["sensory"]["haltere"]["L"], j52["sensory"]["haltere"]["R"]]))
    sens_keep = np.unique(np.concatenate([
        _top_k_out(pre, abs_w, n, co_all, 140),
        _top_k_out(pre, abs_w, n, cs_all, 60),
        _top_k_out(pre, abs_w, n, hp_all, 40),
        _top_k_out(pre, abs_w, n, halt_all, 40),
    ])).astype(np.int64)

    hubs = j52["hubs"]
    mdn = hubs["MDN"]
    dna01 = hubs["DNa01"]
    dna02 = hubs["DNa02"]
    dna03 = hubs["DNa03"]
    odn1 = hubs["oDN1_DNg97"]
    dnp09 = hubs["DNp09"]
    adn1 = hubs["aDN1_DNg62"]
    adn2 = hubs["aDN2_DNge078"]
    adn_all = np.unique(np.concatenate([adn1, adn2]))
    gf = hubs["DNp01_GF"]
    t1_flex = np.unique(np.concatenate([j52["mn"]["T1L_flex"], j52["mn"]["T1R_flex"]]))
    brain_hubs_all = np.unique(np.concatenate([mdn, dna01, dna02, dna03, odn1, dnp09, adn_all, gf]))

    # Top ANs bridging sens_keep -> brain_hubs_all (plus top sensory-driven ANs overall!)
    an_full = j52["an_idx"]
    sa_full = j52["sa_idx"]
    an_mask = np.zeros(n, dtype=bool); an_mask[an_full] = True
    sa_mask = np.zeros(n, dtype=bool); sa_mask[sa_full] = True

    s_mask = np.zeros(n, dtype=bool); s_mask[sens_keep] = True
    w_from_s = np.bincount(post[s_mask[pre]], weights=abs_w[s_mask[pre]], minlength=n)
    an_score = w_from_s * an_mask
    sa_score = w_from_s * sa_mask
    an_keep = np.argsort(-an_score)[:280]
    an_keep = an_keep[an_score[an_keep] > 0]
    sa_keep = np.argsort(-sa_score)[:90]
    sa_keep = sa_keep[sa_score[sa_keep] > 0]

    # Top 2-hop / 3-hop central brain interneurons bridging AN+SA -> MDN/DNa02/DNa03/DNp09/aDN/GF
    asc_keep = np.unique(np.concatenate([an_keep, sa_keep]))
    # Dedicated MDN & DNa02/03 & MN9 2-hop relays so AN silencing + Sugar->MN9 replicate cleanly!
    mdn_relays = np.array(_top_k_bridge(pre, post, abs_w, n, np.concatenate([odn1, asc_keep]), mdn, 160), dtype=np.int64)
    br_relays = np.unique(np.concatenate([
        np.array(_top_k_bridge(pre, post, abs_w, n, asc_keep, brain_hubs_all, 360), dtype=np.int64),
        mdn_relays,
    ]))
    # 2nd ring of brain relays onto MDN/DNa02/DNp09 (captures 3-hop EI balance!)
    br_relays2 = np.array(_top_k_bridge(pre, post, abs_w, n, br_relays, brain_hubs_all, 260), dtype=np.int64)
    # Direct top upstream drivers of MDN (so oDN1/PFL/AN balance drives real MDN spikes!)
    mdn_m = np.zeros(n, dtype=bool); mdn_m[mdn] = True
    w_to_mdn = np.bincount(pre[mdn_m[post]], weights=abs_w[mdn_m[post]], minlength=n)
    mdn_up = np.argsort(-w_to_mdn)[:80]
    br_relays2 = np.unique(np.concatenate([br_relays2, mdn_up[w_to_mdn[mdn_up] > 0]]))
    # Also include top 1-hop VNC->aDN/T1_flex for local context
    adn_t1_relays = np.array(_top_k_bridge(pre, post, abs_w, n, np.concatenate([adn_all, sens_keep]), t1_flex, 80), dtype=np.int64)

    # --- 3. CONDITIONAL_GO #4: Pixel-looming sensory (LC4 / LPLC2 / GF, chem-only) ---
    lplc2 = np.array(mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx), dtype=np.int64)
    lc4 = np.array(mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx), dtype=np.int64)
    loom_bridge = np.array(_top_k_bridge(pre, post, abs_w, n, np.concatenate([l2L, l2R, l3L, l3R, t5_all]), np.concatenate([lplc2, lc4]), 120), dtype=np.int64)

    # --- 4. CONDITIONAL_GO #10: Sugar LB3bc -> MN9 + Open-loop CX S1 Probe ---
    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")
    sug_relays = np.array(_top_k_bridge(pre, post, abs_w, n, sugar, mn9, 140), dtype=np.int64)
    epg = cx_ang["epg_idx"]
    fc2 = cx_ang["fc2_idx"]
    d7 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "Delta7")
    pfl3_l = cx_ang["pfl3_L_idx"]
    pfl3_r = cx_ang["pfl3_R_idx"]
    dna02_l = np.array(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=np.int64)
    dna02_r = np.array(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=np.int64)

    # Combine all unique nodes
    all_sets = [
        lam_all, np.array(tm_relays_L, np.int64), np.array(tm_relays_R, np.int64),
        t5a_L_keep, t5a_R_keep, t5b_L_keep, t5b_R_keep, opto_relays,
        hs_L, hs_R, dn15_L, dn15_R,
        sens_keep, an_keep, sa_keep, br_relays, br_relays2, adn_t1_relays,
        brain_hubs_all, t1_flex,
        lplc2, lc4, loom_bridge,
        sugar, mn9, sug_relays,
        epg, fc2, d7, pfl3_l, pfl3_r, dna02_l, dna02_r,
    ]
    sub_to_full = np.unique(np.concatenate([a for a in all_sets if len(a) > 0])).astype(np.int32)
    n_sub = int(len(sub_to_full))
    full_to_sub = np.full(n, -1, dtype=np.int32)
    full_to_sub[sub_to_full] = np.arange(n_sub, dtype=np.int32)

    sub_pre_f = full_to_sub[pre]
    sub_post_f = full_to_sub[post]
    keep = (sub_pre_f >= 0) & (sub_post_f >= 0)
    sp_pre = sub_pre_f[keep].astype(np.int32)
    sp_post = sub_post_f[keep].astype(np.int32)
    sp_cnt = np.rint(scnt[keep]).astype(np.int32)
    # Clip extreme edge counts strictly for int16 storage (preserve sign!)
    sp_cnt = np.clip(sp_cnt, -32767, 32767).astype(np.int16)
    nz = sp_cnt != 0
    sp_pre, sp_post, sp_cnt = sp_pre[nz], sp_post[nz], sp_cnt[nz]

    # Sort by pre index for fast event-driven CSR outgoing lookup
    order = np.lexsort((sp_post, sp_pre))
    sp_pre, sp_post, sp_cnt = sp_pre[order], sp_post[order], sp_cnt[order]
    n_edges = int(len(sp_cnt))
    indptr = np.zeros(n_sub + 1, dtype=np.uint32)
    np.cumsum(np.bincount(sp_pre, minlength=n_sub), out=indptr[1:])

    def _m(arr: np.ndarray) -> list[int]:
        return [int(full_to_sub[int(i)]) for i in arr if full_to_sub[int(i)] >= 0]

    # Graded flag & eye (u,v) arrays
    is_graded = np.zeros(n_sub, dtype=np.uint8)
    for fi in lam_all:
        si = int(full_to_sub[int(fi)])
        if si >= 0:
            is_graded[si] = 1

    # Store eye lists with sub-indices + exact (u,v) coords for live grating synthesis in JS!
    def _eye_pack(idx_a, u_a, v_a):
        out_i, out_u, out_v = [], [], []
        for fi, uu, vv in zip(idx_a, u_a, v_a):
            si = int(full_to_sub[int(fi)])
            if si >= 0:
                out_i.append(si)
                out_u.append(round(float(uu), 4))
                out_v.append(round(float(vv), 4))
        return {"idx": out_i, "u": out_u, "v": out_v}

    # 3D layout coordinates (role: 0=brain/CX/hubs, 1=optic/graded/T5, 2=AN/SA/neck, 3=VNC sensory/T1)
    rng = np.random.default_rng(70)
    pos3d = np.zeros((n_sub, 3), dtype=np.float32)
    role_tag = np.zeros(n_sub, dtype=np.uint8)
    an_s = set(int(x) for x in _m(an_keep))
    sa_s = set(int(x) for x in _m(sa_keep))
    sens_s = set(int(x) for x in _m(sens_keep))
    for si, fi in enumerate(sub_to_full):
        s_str = str(sc[fi])
        sx = -1.0 if side[fi] == "L" else (1.0 if side[fi] == "R" else 0.0)
        if si in an_s or si in sa_s or s_str == "descending_neuron":
            pos3d[si] = [sx * rng.uniform(0.10, 0.55), -0.10 + rng.normal(0, 0.22), rng.normal(0, 0.22)]
            role_tag[si] = 2
        elif si in sens_s or s_str in ("vnc_intrinsic", "vnc_motor", "vnc_sensory", "vnc_efferent"):
            pos3d[si] = [sx * rng.uniform(0.12, 0.72), -1.25 + rng.normal(0, 0.45), rng.normal(0, 0.28)]
            role_tag[si] = 3
        elif s_str in ("ol_intrinsic", "ol_sensory", "visual_projection") or is_graded[si]:
            pos3d[si] = [sx * (1.15 + rng.uniform(0.0, 0.65)), 0.95 + rng.normal(0, 0.30), rng.normal(0, 0.32)]
            role_tag[si] = 1
        else:
            pos3d[si] = [sx * rng.uniform(0.06, 0.85), 1.00 + rng.normal(0, 0.35), rng.normal(0, 0.30)]
            role_tag[si] = 0

    groups = {
        "t5a_l": _m(t5a_L_keep), "t5a_r": _m(t5a_R_keep),
        "t5b_l": _m(t5b_L_keep), "t5b_r": _m(t5b_R_keep),
        "hs_l": _m(hs_L), "hs_r": _m(hs_R),
        "dnp15_l": _m(dn15_L), "dnp15_r": _m(dn15_R),
        "vnc_sens": _m(sens_keep),
        "an": _m(an_keep), "sa": _m(sa_keep),
        "mdn": _m(mdn),
        "dna01": _m(dna01), "dna02_l": _m(dna02_l), "dna02_r": _m(dna02_r), "dna03": _m(dna03),
        "odn1": _m(odn1), "dnp09": _m(dnp09), "adn": _m(adn_all), "t1_flex": _m(t1_flex),
        "lplc2": _m(lplc2), "lc4": _m(lc4), "gf": _m(gf),
        "sugar_lb3bc": _m(sugar), "mn9": _m(mn9),
        "epg": _m(epg), "fc2": _m(fc2),
        "pfl3_l": _m(pfl3_l), "pfl3_r": _m(pfl3_r),
    }

    epg_deg = [float(d) for i, d in zip(epg, cx_ang["epg_theta_deg"]) if full_to_sub[int(i)] >= 0]
    fc2_deg = [float(d) for i, d in zip(fc2, cx_ang["fc2_theta_deg"]) if full_to_sub[int(i)] >= 0]

    meta = {
        "schema": "COBASUB01",
        "dataset": "malecns_v1.0_traced_only",
        "min_w": 1,
        "nt_hygiene": True,
        "n_neurons": n_sub,
        "n_edges": n_edges,
        "n_exc_edges": int((sp_cnt > 0).sum()),
        "n_inh_edges": int((sp_cnt < 0).sum()),
        "n_graded": int(is_graded.sum()),
        "w_syn": 0.275,
        "f_poi": 250.0,
        "g_unit_e": 0.0053,
        "g_unit_i": 0.0080,
        "graded_gain_hz": 1000.0,
        "tau_m_graded_ms": 3.0,
        "graded_ext_g": 20.0,
        "graded_noise_mv_std": 0.35,
        "epg_theta_deg": epg_deg,
        "fc2_theta_deg": fc2_deg,
        "eye": {
            "l2_l": _eye_pack(l2L, u2L, v2L),
            "l2_r": _eye_pack(l2R, u2R, v2R),
            "l3_l": _eye_pack(l3L, u3L, v3L),
            "l3_r": _eye_pack(l3R, u3R, v3R),
        },
        "groups": groups,
        "job53_go_circuits": [
            "Core COBA + CUBA-exact engine (GO)",
            "Graded OFF-pathway L2/L3 -> T5a/T5b -> HS / DNp15 (GO)",
            "AN+SA tonic gain-control brake & 3-hop brain EI signs (GO)",
        ],
        "job53_conditional_go": [
            "COBA pixel-looming sensory LC4 / LPLC2 / GF chem-only (CONDITIONAL_GO)",
            "Sugar LB3bc -> MN9 & open-loop CX S1 goal probe (CONDITIONAL_GO)",
        ],
        "job53_excluded_no_go": [
            "T4a/T4b ON-pathway motion (0.00 Hz)",
            "Symmetric ShakB GF->TTMn/PSI escape jump (GF shunts 2.05->0.00 Hz)",
            "MuJoCo 4.2 walking/escape/grooming body autopilot",
            "Dark EPG persistence (0/32 lanes), S2 180-deg swap, vPR6 wing song",
        ],
    }

    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad_len = (4 - (len(meta_bytes) % 4)) % 4
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_WEB_BIN.parent.mkdir(parents=True, exist_ok=True)
    blob = (
        b"COBASUB1"
        + struct.pack("<I", len(meta_bytes))
        + meta_bytes
        + (b"\x00" * pad_len)
        + sub_to_full.astype(np.int32).tobytes()
        + indptr.astype(np.uint32).tobytes()
        + sp_post.astype(np.uint16).tobytes()
        + sp_cnt.astype(np.int16).tobytes()
        + pos3d.astype(np.float32).tobytes()
        + role_tag.astype(np.uint8).tobytes()
        + is_graded.astype(np.uint8).tobytes()
    )
    OUT_BIN.write_bytes(blob)
    OUT_WEB_BIN.write_bytes(blob)
    meta_out = {k: v for k, v in meta.items() if k != "eye"}
    meta_out["eye_counts"] = {k: len(v["idx"]) for k, v in meta["eye"].items()}
    meta_out["group_counts"] = {k: len(v) for k, v in groups.items()}
    meta_out["bytes"] = len(blob)
    meta_out["export_sec"] = round(time.perf_counter() - t0, 2)
    OUT_META.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[COBASUB01] Exported {OUT_BIN.name}: {len(blob)/1e6:.3f} MB | N={n_sub:,} | E={n_edges:,} (exc={meta['n_exc_edges']:,}, inh={meta['n_inh_edges']:,}) | graded={meta['n_graded']} | {time.perf_counter()-t0:.1f}s")
    print("Group counts:", meta_out["group_counts"])


if __name__ == "__main__":
    main()
