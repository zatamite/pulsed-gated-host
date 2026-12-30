"""Export compact real MaleCNS v1.0 Brain+VNC sub-connectome (MCSUB01, v6.0)
for 'Window Into the Mind v6.0' separate MaleCNS Brain+VNC browser tab (CPU-only).

Strictly wires ONLY Arc 8 GO / CONDITIONAL_GO (open-loop probe) pathways at min_w=1, NT_HYGIENE:
  1. Escape (GO, ShakB caveat labeled): LPLC2+LC4 -> DNp01_GF / DNp04 -> TTMn / DLMn_ab / DLMn_cf / DVMn
  2. Grooming (GO, min_w=1): top BM_InOm & top JO -> aDN1/aDN2/DNg11/DNg12 -> T1_leg vs T2/T3_leg MNs
  3. Male Courtship / Wing-Song (GO): P1_strict (47n) + top LC10a -> pIP10/pMP2 -> dPR1/vPR6/vMS11_16 -> wing_steering_MNs (18n) + Looming interrupt
  4. Feeding (CONDITIONAL_GO): LB3bc (34n) Sugar & LB1ad (16n) Bitter -> MN9 (2n) + Looming abort
  5. CX Goal Probe (CONDITIONAL_GO, open-loop probe ONLY, NOT silent autopilot): EPG (46n), Delta7 (42n), FC2 (92n), PFL2 (12n), PFL3 (24n), DNa02 (2n)

Explicitly EXCLUDED (NO_GO): Optomotor DNp15 autopilot, Locomotion CPG autopilot, AN proprioceptive autopilot.
Uses exact real MaleCNS v1.0 min_w=1 NT_HYGIENE edges with top-k 2-hop relay pruning to stay compact (< 5 MB).
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl

OUT_BIN = REPO_ROOT / "demo" / "assets" / "malecns_subconnectome_v6.bin"
OUT_META = REPO_ROOT / "demo" / "assets" / "malecns_subconnectome_v6_meta.json"


def _top_k_bridge(pre: np.ndarray, post: np.ndarray, abs_w: np.ndarray, n: int, src: np.ndarray, dst: np.ndarray, k: int) -> list[int]:
    if len(src) == 0 or len(dst) == 0 or k <= 0:
        return []
    sm = np.zeros(n, dtype=bool); sm[src] = True
    dm = np.zeros(n, dtype=bool); dm[dst] = True
    m1 = sm[pre]
    m2 = dm[post]
    s_in = np.bincount(post[m1], weights=abs_w[m1], minlength=n)
    s_out = np.bincount(pre[m2], weights=abs_w[m2], minlength=n)
    score = s_in * s_out
    order = np.argsort(-score)
    return [int(i) for i in order[:k] if score[i] > 0.0]


def _top_k_out(pre: np.ndarray, abs_w: np.ndarray, n: int, cands: np.ndarray, k: int) -> list[int]:
    if len(cands) <= k:
        return sorted(int(i) for i in cands)
    cm = np.zeros(n, dtype=bool); cm[cands] = True
    m = cm[pre]
    ow = np.bincount(pre[m], weights=abs_w[m], minlength=n)
    return sorted(int(i) for i in sorted(cands, key=lambda x: -float(ow[x]))[:k])


def _top_k_dst_from_src(pre: np.ndarray, post: np.ndarray, abs_w: np.ndarray, n: int, src: np.ndarray, cand_mask: np.ndarray, k: int) -> list[int]:
    sm = np.zeros(n, dtype=bool); sm[src] = True
    m = sm[pre] & cand_mask[post]
    w_in = np.bincount(post[m], weights=abs_w[m], minlength=n)
    order = np.argsort(-w_in)
    return [int(i) for i in order[:k] if w_in[i] > 0.0]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Exporting MaleCNS v1.0 Brain+VNC Sub-Connectome v6.0 (MCSUB01, min_w=1, NT_HYGIENE) ===")
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    pre, post = raw["pre"], raw["post"]
    scnt = raw["signed_cnt"]
    abs_w = np.abs(scnt).astype(np.float32)

    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s3 = bp["section_3_8b_brain_vnc_mn_and_minw_bottlenecks"]["rosters_8b"]
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]
    legs = mcl.extract_8b_leg_mn_groups(raw)
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)

    # Core verified populations
    lplc2 = mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx)
    lc4 = mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx)
    dnp01 = mcl.ids_from_records(s3["escape"]["DNp01_GF"], id_to_idx)
    dnp04 = mcl.ids_from_records(s3["escape"]["DNp04"], id_to_idx)
    ttmn = mcl.ids_from_records(s3["escape"]["TTMn"], id_to_idx)
    dlmn_ab = mcl.ids_from_records(s3["escape"]["DLMn_ab"], id_to_idx)
    dlmn_cf = mcl.ids_from_records(s3["escape"]["DLMn_cf"], id_to_idx)
    dvmn = mcl.ids_from_records(s3["escape"]["DVMn"], id_to_idx)

    bm_all = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.contains("BM_InOm", regex=False))
    jo_all = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.match(r"^JO[-_A-Z]", na=False))
    bm_top = np.asarray(_top_k_out(pre, abs_w, n, bm_all, 160), dtype=np.int64)
    jo_top = np.asarray(_top_k_out(pre, abs_w, n, jo_all, 160), dtype=np.int64)
    adn1 = mcl.ids_from_records(s3["grooming"]["aDN1_DNg62"], id_to_idx)
    adn2 = mcl.ids_from_records(s3["grooming"]["aDN2_DNge078"], id_to_idx)
    dng11 = mcl.ids_from_records(s3["grooming"]["DNg11"], id_to_idx)
    dng12 = mcl.ids_from_records(s3["grooming"]["DNg12_all"], id_to_idx)
    t1_leg = legs["T1_leg"]
    t2_leg = legs["T2_leg"]
    t3_leg = legs["T3_leg"]

    p1 = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    lc10a_all = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "LC10a")
    lc10a = np.asarray(_top_k_out(pre, abs_w, n, lc10a_all, 100), dtype=np.int64)
    pip10 = mcl.ids_from_records(s4["pIP10"], id_to_idx)
    pmp2 = mcl.ids_from_records(s4["pMP2"], id_to_idx)
    vpr6 = mcl.ids_from_records(s4["vPR6"], id_to_idx)
    dpr1 = mcl.ids_from_records(s4["dPR1"], id_to_idx)
    vms = mcl.ids_from_records(s4["vMS11_16"], id_to_idx)
    wing_steer = mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx)

    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    bitter = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB1a", "LB1d"]))
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")

    # CX Goal Probe (CONDITIONAL_GO, open-loop probe)
    epg = cx_ang["epg_idx"]
    fc2 = cx_ang["fc2_idx"]
    pfl3_l = cx_ang["pfl3_L_idx"]
    pfl3_r = cx_ang["pfl3_R_idx"]
    pfl2 = mcl.ids_from_records(s2["PFL2"]["neurons"], id_to_idx)
    d7 = mcl.ids_from_records(s2["Delta7"]["neurons"], id_to_idx)
    dna02_l = mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L")
    dna02_r = mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R")

    # Real 2-hop relays keeping full biological pathways intact (compact!)
    all_nodes_set: set[int] = set()
    for arr in (
        lplc2, lc4, dnp01, dnp04, ttmn, dlmn_ab, dlmn_cf, dvmn,
        bm_top, jo_top, adn1, adn2, dng11, dng12, t1_leg, t2_leg, t3_leg,
        p1, lc10a, pip10, pmp2, vpr6, dpr1, vms, wing_steer,
        sugar, bitter, mn9,
        epg, fc2, pfl3_l, pfl3_r, pfl2, d7, dna02_l, dna02_r,
    ):
        all_nodes_set.update(int(i) for i in arr)

    loom_src = np.concatenate([lplc2, lc4])
    esc_mns = np.concatenate([ttmn, dlmn_ab, dlmn_cf, dvmn])
    groom_dns = np.concatenate([adn1, adn2, dng11, dng12])
    leg_mns = np.concatenate([t1_leg, t2_leg, t3_leg])
    song_dns = np.concatenate([pip10, pmp2])
    song_pre = np.concatenate([dpr1, vpr6, vms])
    all_cx_target = np.concatenate([pfl3_l, pfl3_r, dna02_l, dna02_r])

    bridges = (
        _top_k_bridge(pre, post, abs_w, n, loom_src, np.concatenate([dnp01, dnp04]), 120)
        + _top_k_bridge(pre, post, abs_w, n, np.concatenate([dnp01, dnp04]), esc_mns, 200)
        + _top_k_bridge(pre, post, abs_w, n, np.concatenate([bm_top, jo_top]), groom_dns, 250)
        + _top_k_bridge(pre, post, abs_w, n, groom_dns, leg_mns, 350)
        + _top_k_bridge(pre, post, abs_w, n, np.concatenate([p1, lc10a]), song_dns, 180)
        + _top_k_bridge(pre, post, abs_w, n, song_dns, song_pre, 160)
        + _top_k_bridge(pre, post, abs_w, n, song_pre, wing_steer, 260)
        + _top_k_bridge(pre, post, abs_w, n, loom_src, np.concatenate([song_dns, song_pre, mn9, groom_dns]), 260)
        + sorted({int(p_i) for p_i in pre[np.isin(post, pip10) & (scnt < 0)]})[:220]
        + _top_k_bridge(pre, post, abs_w, n, loom_src, np.array(sorted({int(p_i) for p_i in pre[np.isin(post, pip10) & (scnt < 0)]})), 160)
        + _top_k_bridge(pre, post, abs_w, n, np.concatenate([sugar, bitter]), mn9, 240)
        + _top_k_bridge(pre, post, abs_w, n, np.concatenate([epg, fc2, d7]), all_cx_target, 160)
        + _top_k_bridge(pre, post, abs_w, n, np.concatenate([pfl3_l, pfl3_r]), np.concatenate([dna02_l, dna02_r]), 60)
    )
    all_nodes_set.update(bridges)

    sub_to_full = np.asarray(sorted(all_nodes_set), dtype=np.int32)
    n_sub = int(len(sub_to_full))
    full_to_sub = np.full(n, -1, dtype=np.int32)
    full_to_sub[sub_to_full] = np.arange(n_sub, dtype=np.int32)

    # Extract all real NT_HYGIENE min_w=1 edges inside the subconnectome!
    keep_e = (full_to_sub[pre] >= 0) & (full_to_sub[post] >= 0)
    sub_pre = full_to_sub[pre[keep_e]].astype(np.int32)
    sub_post = full_to_sub[post[keep_e]].astype(np.uint16)
    sub_cnt = np.rint(scnt[keep_e]).astype(np.int16)
    # Clip extreme counts to int16 safely
    sub_cnt = np.clip(scnt[keep_e], -32767, 32767).astype(np.int16)
    nz = sub_cnt != 0
    sub_pre, sub_post, sub_cnt = sub_pre[nz], sub_post[nz], sub_cnt[nz]

    # Sort by presynaptic index for CSR
    order = np.lexsort((sub_post, sub_pre))
    sub_pre, sub_post, sub_cnt = sub_pre[order], sub_post[order], sub_cnt[order]
    n_edges = int(len(sub_cnt))
    indptr = np.zeros(n_sub + 1, dtype=np.uint32)
    counts_pre = np.bincount(sub_pre, minlength=n_sub)
    np.cumsum(counts_pre, out=indptr[1:])

    def _map(arr: np.ndarray) -> list[int]:
        return [int(full_to_sub[int(i)]) for i in arr if full_to_sub[int(i)] >= 0]

    # Map EPG / FC2 ring angles onto subconnectome indices for CX goal probe
    epg_map_idx = _map(epg)
    epg_map_deg = [float(d) for i, d in zip(epg, cx_ang["epg_theta_deg"]) if full_to_sub[int(i)] >= 0]
    fc2_map_idx = _map(fc2)
    fc2_map_deg = [float(d) for i, d in zip(fc2, cx_ang["fc2_theta_deg"]) if full_to_sub[int(i)] >= 0]

    # Approximate 3D positions (Brain top, Neck middle, VNC bottom) so 3D hologram looks crisp!
    sc = raw["node_superclass"]
    rng = np.random.default_rng(42)
    pos3d = np.zeros((n_sub, 3), dtype=np.float32)
    role_tag = np.zeros(n_sub, dtype=np.uint8)
    for si, fi in enumerate(sub_to_full):
        s_str = str(sc[fi])
        side_x = -1.0 if raw["node_side"][fi] == "L" else (1.0 if raw["node_side"][fi] == "R" else 0.0)
        if s_str in ("ol_intrinsic", "ol_sensory", "visual_projection"):
            pos3d[si] = [side_x * (1.2 + rng.uniform(0.0, 0.7)), 1.0 + rng.normal(0, 0.25), rng.normal(0, 0.35)]
            role_tag[si] = 1
        elif s_str in ("vnc_intrinsic", "vnc_motor", "vnc_sensory", "vnc_efferent"):
            pos3d[si] = [side_x * rng.uniform(0.05, 0.65), -1.3 + rng.normal(0, 0.55), rng.normal(0, 0.32)]
            role_tag[si] = 3
        elif s_str == "descending_neuron":
            pos3d[si] = [side_x * rng.uniform(0.08, 0.45), -0.15 + rng.normal(0, 0.16), rng.normal(0, 0.2)]
            role_tag[si] = 2
        else:
            pos3d[si] = [side_x * rng.uniform(0.05, 0.9), 1.0 + rng.normal(0, 0.38), rng.normal(0, 0.35)]
            role_tag[si] = 0

    groups = {
        "lplc2": _map(lplc2), "lc4": _map(lc4),
        "dnp01_gf": _map(dnp01), "dnp04": _map(dnp04),
        "ttmn": _map(ttmn), "dlmn_ab": _map(dlmn_ab), "dlmn_cf": _map(dlmn_cf), "dvmn": _map(dvmn),
        "bm_inom": _map(bm_top), "jo_groom": _map(jo_top),
        "adn1": _map(adn1), "adn2": _map(adn2), "dng11": _map(dng11), "dng12": _map(dng12),
        "t1_leg": _map(t1_leg), "t2_leg": _map(t2_leg), "t3_leg": _map(t3_leg),
        "p1_strict": _map(p1), "lc10a": _map(lc10a),
        "pip10": _map(pip10), "pmp2": _map(pmp2), "dpr1": _map(dpr1), "vpr6": _map(vpr6), "vms11_16": _map(vms),
        "wing_steer": _map(wing_steer),
        "sugar_lb3bc": _map(sugar), "bitter_lb1ad": _map(bitter), "mn9": _map(mn9),
        "epg": epg_map_idx, "fc2": fc2_map_idx, "delta7": _map(d7), "pfl2": _map(pfl2),
        "pfl3_l": _map(pfl3_l), "pfl3_r": _map(pfl3_r),
        "dna02_l": _map(dna02_l), "dna02_r": _map(dna02_r),
    }

    meta = {
        "schema": "MCSUB01",
        "dataset": "malecns_v1.0_traced_only",
        "min_w": 1,
        "nt_hygiene": True,
        "n_neurons": n_sub,
        "n_edges": n_edges,
        "w_syn": 0.275,
        "f_poi": 250.0 / 0.275,
        "epg_theta_deg": epg_map_deg,
        "fc2_theta_deg": fc2_map_deg,
        "groups": groups,
        "excluded_no_go": [
            "Optomotor_DNp15_Autopilot (T5a L/R asymmetry)",
            "Locomotion_CPG_Autopilot (no VNC CPG oscillators)",
            "AN_Proprioceptive_Autopilot (no embodied leg feedback)",
        ],
        "caveats": [
            "GF->TTMn is chemical-only (90 syn); ShakB electrical gap junctions omitted.",
            "CX PFL3->DNa02 is exposed as an open-loop goal probe (CONDITIONAL_GO), not silent autopilot.",
        ],
    }

    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad_len = (4 - (len(meta_bytes) % 4)) % 4
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BIN.open("wb") as f:
        f.write(b"MCSUB01\x00")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(b"\x00" * pad_len)
        f.write(sub_to_full.astype(np.int32).tobytes())
        f.write(indptr.astype(np.uint32).tobytes())
        f.write(sub_post.astype(np.uint16).tobytes())
        f.write(sub_cnt.astype(np.int16).tobytes())
        f.write(pos3d.astype(np.float32).tobytes())
        f.write(role_tag.astype(np.uint8).tobytes())

    OUT_META.write_text(json.dumps({**meta, "bytes": OUT_BIN.stat().st_size, "export_sec": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"Exported {OUT_BIN.name}: {OUT_BIN.stat().st_size / 1e6:.3f} MB | N={n_sub:,} | E={n_edges:,} | {time.perf_counter() - t0:.1f}s")
    print("Group sizes:", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
