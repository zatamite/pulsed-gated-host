"""Phase 1: Lossless binary connectome exporter for the native C++17 event-driven
FlyWire v783 whole-brain engine ('Window Into the Mind').

Exports two compact binary files into demo/assets/:
  1. v783_connectome.bin : Exact repaired FlyWire v783 graph (138,639 neurons,
     zeroed APL outgoing spiking edges, AL NT-sign repair, 62,261 plastic
     KC->MBON edges separated, hemispheric APL_L/R tables, and named neuron sets).
     Verifies lossless round-trip error == 0.0 on every single static edge!
  2. v783_brain_3d.bin   : All 138,639 normalized 3D coordinates + circuit group IDs
     for real-time WebGL/Three.js connectome rendering.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version

DATA_DIR = REPO_ROOT / "data" / "flywire"
OUT_DIR = REPO_ROOT / "demo" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_SYN = 0.275
DNA02_L, DNA02_R = 92992, 904
SPEED_DN_IDX = [124296, 97095, 60956, 85349, 5648, 84651]

ODOR_DEFS = {
    "lh1": ["DP1m", "DM4"],
    "lh2": ["DP1l", "DL2v", "VA2"],
    "blended_dist": ["VA5", "VC2", "VC4", "DM5"],
}


def select_balanced_alpns(
    alpn_ranked: list[int],
    idx_to_rid: list[str],
    id_to_ct: dict[str, str],
    id_to_side: dict[str, str],
    gloms: list[str],
    max_per_side: int = 5,
) -> tuple[list[int], list[int]]:
    ls: list[int] = []
    rs: list[int] = []
    for idx in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[idx], "")
        base = ct.split("_")[0] if "_" in ct else ct
        if base not in gloms:
            continue
        sd = id_to_side.get(idx_to_rid[idx], "")
        if sd == "left":
            ls.append(int(idx))
        elif sd == "right":
            rs.append(int(idx))
    k = min(len(ls), len(rs), max_per_side)
    return ls[:k], rs[:k]


def write_u32_vec(f, arr: list[int] | np.ndarray) -> None:
    a = np.asarray(arr, dtype=np.int32)
    f.write(struct.pack("<I", int(a.size)))
    if a.size > 0:
        f.write(a.tobytes())


def main() -> None:
    print("=== Phase 1: Exporting Lossless FlyWire v783 Binary Assets ===")
    mb = json.loads((DATA_DIR / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    vid = json.loads((DATA_DIR / "verified_ids.json").read_text(encoding="utf-8"))

    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])
    kc_idx = sorted(int(i) for i in mb["groups"]["kenyon_cell"]["indices"])
    mbon_all_idx = sorted(int(i) for i in mb["groups"]["mbon"]["indices"])
    mbon_pam_idx = sorted(int(i) for i in mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"])
    mbon_ppl1_idx = sorted(int(i) for i in mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"])
    pam_dan_idx = sorted(int(i) for i in mb["groups"]["pam_dan"]["indices"])
    ppl1_dan_idx = sorted(int(i) for i in mb["groups"]["ppl1_dan"]["indices"])
    alpn_ranked = [int(i) for i in mb["mb_afferents"]["alpn_to_kc"]["indices"]]

    # Map verified_ids.json (v630 root_ids) strictly onto v783 Completeness_783.csv indices!
    comp = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    rid_to_idx = {str(r): i for i, r in enumerate(comp.index)}
    sugar_grn_idx = sorted(rid_to_idx[str(r)] for r in vid["groups"]["sugar_grn_right"]["root_ids"] if str(r) in rid_to_idx)
    bitter_grn_idx = sorted(rid_to_idx[str(r)] for r in vid["groups"]["bitter_grn"]["root_ids"] if str(r) in rid_to_idx)
    mn9_l_list = [rid_to_idx[str(r)] for r in vid["groups"]["mn9_left"]["root_ids"] if str(r) in rid_to_idx]
    assert len(mn9_l_list) == 1, f"Expected 1 MN9_L in v783, got {mn9_l_list}"
    MN9_L = mn9_l_list[0]
    print(f"  Mapped v630 root_ids -> v783: MN9_L={MN9_L}, Sugar_R={len(sugar_grn_idx)}, Bitter={len(bitter_grn_idx)}")

    print(f"Loading repaired FlyWire v783 (APL L={apl_l}, R={apl_r} zeroed in CSR)...")
    conn = load_flywire_version(
        DATA_DIR,
        version="783",
        w_syn=W_SYN,
        device="cpu",
        zero_out_pre_indices=[apl_l, apl_r],
        repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    print(f"  Loaded N={N:,} | E_csr={conn.n_edges_csr:,} | NT repair={conn.metadata['nt_sign_repair']}")

    # Separate plastic KC->MBON edges (matching Phase 3/4/Arc 2 verbatim)
    kc_mask = np.zeros(N, dtype=bool)
    kc_mask[np.array(kc_idx, dtype=np.int32)] = True
    mbon_mask = np.zeros(N, dtype=bool)
    mbon_mask[np.array(mbon_all_idx, dtype=np.int32)] = True

    is_plastic = kc_mask[conn.csr_pre] & mbon_mask[conn.csr_post]
    n_plastic = int(is_plastic.sum())
    print(f"  Plastic KC->MBON edges: {n_plastic:,}")

    # Static outgoing adjacency (sorted by pre, excluding plastic edges)
    st_pre = conn.csr_pre[~is_plastic]
    st_post = conn.csr_post[~is_plastic]
    st_cnt = conn.csr_counts[~is_plastic]

    cmin, cmax = float(st_cnt.min()), float(st_cnt.max())
    print(f"  Static signed synapse count range: [{cmin:.1f}, {cmax:.1f}]")
    if not (np.all(st_cnt == np.round(st_cnt)) and cmin >= -32768.0 and cmax <= 32767.0):
        raise ValueError(f"Static counts do not fit losslessly in int16: [{cmin}, {cmax}]")

    st_cnt_i16 = np.round(st_cnt).astype(np.int16)
    roundtrip_err = float(np.max(np.abs(st_cnt_i16.astype(np.float32) - st_cnt)))
    assert roundtrip_err == 0.0, f"Lossless check failed: err={roundtrip_err}"
    print(f"  [GATE 1] Lossless int16 round-trip max_abs_err = {roundtrip_err:.6f} (PASS)")

    order_st = np.argsort(st_pre, kind="mergesort")
    st_pre = st_pre[order_st]
    st_post = st_post[order_st].astype(np.int32)
    st_cnt_i16 = st_cnt_i16[order_st]

    pre_indptr = np.zeros(N + 1, dtype=np.uint32)
    np.add.at(pre_indptr[1:], st_pre, 1)
    np.cumsum(pre_indptr, out=pre_indptr)
    assert int(pre_indptr[-1]) == int(st_post.size)

    # Plastic edge arrays sorted by pre_idx
    pl_pre = conn.csr_pre[is_plastic].astype(np.int32)
    pl_post = conn.csr_post[is_plastic].astype(np.int32)
    pl_w = (conn.csr_counts[is_plastic] * W_SYN).astype(np.float32)
    order_pl = np.argsort(pl_pre, kind="mergesort")
    pl_pre = pl_pre[order_pl]
    pl_post = pl_post[order_pl]
    pl_w = pl_w[order_pl]

    pl_pre_indptr = np.zeros(N + 1, dtype=np.uint32)
    np.add.at(pl_pre_indptr[1:], pl_pre, 1)
    np.cumsum(pl_pre_indptr, out=pl_pre_indptr)

    node_lock = np.zeros(N, dtype=np.uint8)
    node_lock[np.array(mbon_pam_idx, dtype=np.int32)] = 1
    node_lock[np.array(mbon_ppl1_idx, dtype=np.int32)] = 2
    pl_lock = node_lock[pl_post].astype(np.uint8)

    # Hemispheric APL tables (from RAW unzeroed v783 to get APL_L/R->KC weights!)
    print("  Loading raw APL_L/R -> KC & KC -> APL_L/R weights...")
    conn_raw = load_flywire_version(
        DATA_DIR,
        version="783",
        w_syn=W_SYN,
        device="cpu",
        zero_out_pre_indices=None,
        repair_al_nt_signs=True,
    )
    apl_in_idx, apl_in_w = [], []
    apl_out_idx, apl_out_w = [], []
    for aidx in (apl_l, apl_r):
        m_in = (conn_raw.csr_post == aidx) & kc_mask[conn_raw.csr_pre]
        m_out = (conn_raw.csr_pre == aidx) & kc_mask[conn_raw.csr_post]
        apl_in_idx.append(conn_raw.csr_pre[m_in].astype(np.int32))
        apl_in_w.append(np.abs(conn_raw.csr_counts[m_in]).astype(np.float32))
        apl_out_idx.append(conn_raw.csr_post[m_out].astype(np.int32))
        apl_out_w.append((conn_raw.csr_counts[m_out] * W_SYN).astype(np.float32))
        print(f"    APL {aidx}: in={m_in.sum():,} (sum={apl_in_w[-1].sum():.0f}) | out={m_out.sum():,} (sum={np.abs(apl_out_w[-1]).sum():.1f} mV)")

    # Annotations for odor selection & 3D coordinates
    ann = pd.read_csv(
        DATA_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "pos_x", "pos_y", "pos_z", "cell_type", "side"],
        low_memory=False,
    )
    ann_idx = ann.drop_duplicates("root_id").set_index("root_id")
    idx_to_rid = comp.index.astype(str).tolist()
    id_to_ct = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(ann["root_id"].astype(str), ann["side"].fillna("").astype(str).str.lower()))

    lh1_l, lh1_r = select_balanced_alpns(alpn_ranked, idx_to_rid, id_to_ct, id_to_side, ODOR_DEFS["lh1"], max_per_side=5)
    lh2_l, lh2_r = select_balanced_alpns(alpn_ranked, idx_to_rid, id_to_ct, id_to_side, ODOR_DEFS["lh2"], max_per_side=5)
    bd_l, bd_r = select_balanced_alpns(alpn_ranked, idx_to_rid, id_to_ct, id_to_side, ODOR_DEFS["blended_dist"], max_per_side=6)
    blended_dist_idx = sorted(set(bd_l + bd_r))
    print(f"  Odors: LH1={len(lh1_l)}L/{len(lh1_r)}R | LH2={len(lh2_l)}L/{len(lh2_r)}R | BlendedDist={len(blended_dist_idx)} | Sugar={len(sugar_grn_idx)} | Bitter={len(bitter_grn_idx)}")

    # Real FlyWire v783 ethology circuits (grooming, moonwalker, giant fiber, forward walk)
    ct_series = comp.join(ann_idx[["cell_type"]], how="left")["cell_type"].fillna("").reset_index(drop=True)
    jo_c_all = ct_series.index[ct_series.str.startswith("JO-C")].tolist()
    jo_e_all = ct_series.index[ct_series.str.startswith("JO-E")].tolist()
    jo_ce_idx = sorted(jo_c_all[:30] + jo_e_all[:30])
    groom_dn_idx = sorted(ct_series.index[ct_series.isin(["DNx01", "DNx02"])].tolist())
    mdn_idx = sorted(ct_series.index[ct_series == "MDN"].tolist())
    gf_idx = sorted(ct_series.index[ct_series == "DNp01"].tolist())
    p9_idx = sorted(ct_series.index[ct_series == "DNp09"].tolist())
    print(f"  Ethology circuits: JO-C/E={len(jo_ce_idx)} | DNx01/02={groom_dn_idx} | MDN={mdn_idx} | GF(DNp01)={gf_idx} | P9(DNp09)={p9_idx}")

    # Write v783_connectome.bin (v2 schema: FLYV7832 with ethology circuits)
    bin_path = OUT_DIR / "v783_connectome.bin"
    with bin_path.open("wb") as f:
        f.write(b"FLYV7832")  # 8-byte magic (v2 with ethology circuits)
        f.write(struct.pack("<IIIffII", N, int(st_post.size), n_plastic, W_SYN, 250.0, apl_l, apl_r))
        # Static outgoing CSR
        f.write(pre_indptr.tobytes())
        f.write(st_post.tobytes())
        f.write(st_cnt_i16.tobytes())
        # Plastic KC->MBON edges
        f.write(pl_pre_indptr.tobytes())
        f.write(pl_pre.tobytes())
        f.write(pl_post.tobytes())
        f.write(pl_w.tobytes())
        f.write(pl_lock.tobytes())
        # APL_L and APL_R tables
        for side_i in (0, 1):
            f.write(struct.pack("<II", int(apl_in_idx[side_i].size), int(apl_out_idx[side_i].size)))
            f.write(apl_in_idx[side_i].tobytes())
            f.write(apl_in_w[side_i].tobytes())
            f.write(apl_out_idx[side_i].tobytes())
            f.write(apl_out_w[side_i].tobytes())
        # Named neuron sets (exact fixed order matching C++ loader)
        write_u32_vec(f, kc_idx)
        write_u32_vec(f, mbon_pam_idx)
        write_u32_vec(f, mbon_ppl1_idx)
        write_u32_vec(f, pam_dan_idx)
        write_u32_vec(f, ppl1_dan_idx)
        write_u32_vec(f, sugar_grn_idx)
        write_u32_vec(f, bitter_grn_idx)
        write_u32_vec(f, lh1_l)
        write_u32_vec(f, lh1_r)
        write_u32_vec(f, lh2_l)
        write_u32_vec(f, lh2_r)
        write_u32_vec(f, blended_dist_idx)
        write_u32_vec(f, [DNA02_L, DNA02_R])
        write_u32_vec(f, [MN9_L])
        write_u32_vec(f, SPEED_DN_IDX)
        # v2 ethology circuits
        write_u32_vec(f, jo_ce_idx)
        write_u32_vec(f, groom_dn_idx)
        write_u32_vec(f, mdn_idx)
        write_u32_vec(f, gf_idx)
        write_u32_vec(f, p9_idx)

    print(f"  [OK] Wrote {bin_path} ({bin_path.stat().st_size / (1024*1024):.2f} MB)")

    # Write v783_brain_3d.bin (normalized [-1, 1] coords + circuit group IDs)
    m_pos = comp.join(ann_idx[["pos_x", "pos_y", "pos_z", "cell_type"]], how="left")
    xyz = np.zeros((N, 3), dtype=np.float32)
    valid = m_pos["pos_x"].notna().to_numpy()
    raw_x = m_pos["pos_x"].fillna(0).to_numpy(dtype=np.float64) * 0.004
    raw_y = m_pos["pos_y"].fillna(0).to_numpy(dtype=np.float64) * 0.004
    raw_z = m_pos["pos_z"].fillna(0).to_numpy(dtype=np.float64) * 0.040
    cx = np.median(raw_x[valid])
    cy = np.median(raw_y[valid])
    cz = np.median(raw_z[valid])
    span = max(
        float(np.percentile(raw_x[valid], 99.5) - np.percentile(raw_x[valid], 0.5)),
        float(np.percentile(raw_y[valid], 99.5) - np.percentile(raw_y[valid], 0.5)),
        float(np.percentile(raw_z[valid], 99.5) - np.percentile(raw_z[valid], 0.5)),
    )
    scale = 2.0 / span
    # Three.js convention: +X right, +Y dorsal (up), +Z anterior (front)
    xyz[:, 0] = (raw_x - cx) * scale
    xyz[:, 1] = -(raw_y - cy) * scale
    xyz[:, 2] = -(raw_z - cz) * scale
    xyz[~valid] = 0.0

    group = np.zeros(N, dtype=np.uint8)
    group[~valid] = 255
    for idx in alpn_ranked:
        group[idx] = 1
    for idx in kc_idx:
        group[idx] = 2
    for idx in (apl_l, apl_r):
        group[idx] = 3
    for idx in mbon_pam_idx:
        group[idx] = 4
    for idx in mbon_ppl1_idx:
        group[idx] = 5
    for idx in pam_dan_idx:
        group[idx] = 6
    for idx in ppl1_dan_idx:
        group[idx] = 7
    ct_arr = m_pos["cell_type"].fillna("").to_numpy()
    for i in np.flatnonzero(np.isin(ct_arr, ["FB4O", "FB4X", "PFL3"])):
        group[i] = 8
    for i in np.flatnonzero(ct_arr == "LHPV10b1"):
        group[i] = 9
    group[DNA02_L] = 10
    group[DNA02_R] = 10
    group[MN9_L] = 11
    for i in groom_dn_idx:
        group[i] = 12  # DNx01/02 antennal grooming command (turquoise)
    for i in mdn_idx:
        group[i] = 13  # MDN Moonwalker backward walk (magenta)
    for i in gf_idx:
        group[i] = 14  # DNp01 Giant Fiber takeoff (electric yellow)

    b3d_path = OUT_DIR / "v783_brain_3d.bin"
    with b3d_path.open("wb") as f:
        f.write(b"FLY3D001")  # 8-byte magic
        f.write(struct.pack("<I", N))
        f.write(xyz.tobytes())
        f.write(group.tobytes())

    # Summary JSON for quick reference
    meta_out = {
        "n_neurons": N,
        "n_static_edges": int(st_post.size),
        "n_plastic_edges": n_plastic,
        "connectome_mb": round(bin_path.stat().st_size / (1024 * 1024), 2),
        "brain_3d_mb": round(b3d_path.stat().st_size / (1024 * 1024), 2),
        "roundtrip_max_err": roundtrip_err,
        "lh1_l": lh1_l, "lh1_r": lh1_r,
        "lh2_l": lh2_l, "lh2_r": lh2_r,
        "blended_dist": blended_dist_idx,
        "dna02": [DNA02_L, DNA02_R],
        "mn9_l": MN9_L,
        "jo_ce_count": len(jo_ce_idx),
        "groom_dn": groom_dn_idx,
        "mdn": mdn_idx,
        "gf": gf_idx,
        "p9": p9_idx,
        "valid_3d_coords": int(valid.sum()),
    }
    (OUT_DIR / "v783_export_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"  [OK] Wrote {b3d_path} ({b3d_path.stat().st_size / (1024*1024):.2f} MB)")
    print("[DONE] Phase 1 lossless binary export complete.")


if __name__ == "__main__":
    main()
