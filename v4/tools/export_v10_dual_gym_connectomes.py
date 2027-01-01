"""Export Dual-Brain Live Sub-Connectomes for Living Dual-Fly Gym v10.0 (`DUALB01`).

CPU-only exporter (~30-60s). Writes directly into `demo/web/public/assets/`:
  1. `female_v783_gym_v10.bin` — Real untouched FlyWire v783 social + survival sub-connectome
  2. `male_mcns_gym_v10.bin`   — Real untouched MaleCNS v1.0 social + survival sub-connectome
  3. `dual_gym_calibration_v10.json` — Compact honest Stage 1 calibration summary for gym & scholarship.html

Preserves exact signed EM synapse weights (zero edits, zero backprop, zero synthetic wiring) and
normalized real 3D soma/root coordinates for live holographic dual-brain visualization.
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from exp_v4_00_471dn_nonlinear_atlas import ALPHA_RIN, DELTA_G_SFA, GE, GI, _build_rosters
from v3.engine.job55_rosters import load_v32b_embodied_rosters

OUT_DIR = REPO_ROOT / "demo" / "web" / "public" / "assets"
OUT_FEMALE = OUT_DIR / "female_v783_gym_v10.bin"
OUT_MALE = OUT_DIR / "male_mcns_gym_v10.bin"
OUT_CAL = OUT_DIR / "dual_gym_calibration_v10.json"
CAL_SRC = REPO_ROOT / "v4" / "results" / "exp_v4_17_dual_brain_social_calibration.json"
BP38_JSON = REPO_ROOT / "results" / "arc7" / "audit_arc7_7a_7b_7c_blueprint_mac.json"


def _top_k_bridge(
    pre: np.ndarray, post: np.ndarray, abs_w: np.ndarray, n: int,
    src: np.ndarray, dst: np.ndarray, k: int
) -> list[int]:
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


def _normalize_pos3d(xyz: np.ndarray, fallback_seed: int = 42) -> np.ndarray:
    """Normalize valid 3D soma coordinates to [-1, 1] cube; fill missing with jittered mean."""
    out = np.array(xyz, dtype=np.float32)
    valid = np.isfinite(out).all(axis=1)
    if valid.sum() >= 10:
        med = np.median(out[valid], axis=0)
        lo = np.percentile(out[valid], 2, axis=0)
        hi = np.percentile(out[valid], 98, axis=0)
        span = np.maximum(hi - lo, 1.0)
        max_span = float(span.max())
        norm = (out - med) / (0.52 * max_span)
        norm = np.clip(norm, -1.15, 1.15)
        rng = np.random.default_rng(fallback_seed)
        if (~valid).any():
            norm[~valid] = rng.normal(0.0, 0.28, size=(int((~valid).sum()), 3)).astype(np.float32)
        return norm.astype(np.float32)
    rng = np.random.default_rng(fallback_seed)
    return rng.normal(0.0, 0.35, size=(len(out), 3)).astype(np.float32)


def _write_dualb01(
    path: Path,
    meta: dict[str, Any],
    sub_to_full: np.ndarray,
    pre_indptr: np.ndarray,
    st_post: np.ndarray,
    st_cnt: np.ndarray,
    pos3d: np.ndarray,
    role_tag: np.ndarray,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_bytes = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    pad_len = (4 - (len(meta_bytes) % 4)) % 4
    with open(path, "wb") as f:
        f.write(b"DUALB01\x00")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        if pad_len:
            f.write(b"\x00" * pad_len)
        f.write(sub_to_full.astype(np.int32).tobytes())
        f.write(pre_indptr.astype(np.uint32).tobytes())
        f.write(st_post.astype(np.uint16).tobytes())
        f.write(st_cnt.astype(np.int16).tobytes())
        f.write(pos3d.astype(np.float32).tobytes())
        f.write(role_tag.astype(np.uint8).tobytes())
    return path.stat().st_size


def _pack_subconnectome(
    keep_sorted: list[int],
    groups_full: dict[str, np.ndarray],
    role_map: dict[str, int],
    pre: np.ndarray,
    post: np.ndarray,
    scnt: np.ndarray,
    n_full: int,
    xyz_full: np.ndarray,
    meta_extra: dict[str, Any],
    out_path: Path,
    seed: int,
) -> dict[str, Any]:
    sub_to_full = np.asarray(keep_sorted, dtype=np.int32)
    n_sub = int(len(sub_to_full))
    assert n_sub < 65535, f"DUALB01 uint16 index overflow: {n_sub}"
    full_to_sub = np.full(n_full, -1, dtype=np.int32)
    full_to_sub[sub_to_full] = np.arange(n_sub, dtype=np.int32)

    s_pre = full_to_sub[pre]
    s_post = full_to_sub[post]
    mask = (s_pre >= 0) & (s_post >= 0) & (s_pre != s_post)
    sp_pre = s_pre[mask].astype(np.int32)
    sp_post = s_post[mask].astype(np.int32)
    sp_cnt = np.clip(np.rint(scnt[mask]), -32000, 32000).astype(np.int16)

    # Deduplicate (pre, post) and sort by pre for CSR-by-pre layout
    key = sp_pre.astype(np.int64) * n_sub + sp_post.astype(np.int64)
    order = np.argsort(key, kind="mergesort")
    key_s = key[order]
    cnt_s = sp_cnt[order].astype(np.int32)
    uniq_mask = np.empty(len(key_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = key_s[1:] != key_s[:-1]
    uniq_starts = np.nonzero(uniq_mask)[0]
    u_key = key_s[uniq_starts]
    u_cnt = np.clip(np.add.reduceat(cnt_s, uniq_starts), -32000, 32000).astype(np.int16)
    nz = u_cnt != 0
    u_key = u_key[nz]
    u_cnt = u_cnt[nz]
    u_pre = (u_key // n_sub).astype(np.int32)
    u_post = (u_key % n_sub).astype(np.uint16)

    pre_counts = np.bincount(u_pre, minlength=n_sub)
    pre_indptr = np.zeros(n_sub + 1, dtype=np.uint32)
    pre_indptr[1:] = np.cumsum(pre_counts, dtype=np.uint32)

    groups_sub: dict[str, list[int]] = {}
    role_tag = np.zeros(n_sub, dtype=np.uint8)
    for gname, arr in groups_full.items():
        mapped = sorted({int(full_to_sub[int(i)]) for i in arr if 0 <= int(i) < n_full and full_to_sub[int(i)] >= 0})
        groups_sub[gname] = mapped
        if gname in role_map:
            rt = int(role_map[gname])
            for li in mapped:
                role_tag[li] = rt

    pos3d = _normalize_pos3d(xyz_full[sub_to_full], fallback_seed=seed)

    meta = dict(meta_extra)
    meta.update({
        "n_neurons": n_sub,
        "n_edges": int(len(u_cnt)),
        "groups": groups_sub,
        "tracked": sorted(groups_sub.keys()),
    })
    sz = _write_dualb01(out_path, meta, sub_to_full, pre_indptr, u_post, u_cnt, pos3d, role_tag)
    print(f"  Exported {out_path.name}: {n_sub:,} neurons, {len(u_cnt):,} edges, {sz / 1e6:.2f} MB")
    return {"n_neurons": n_sub, "n_edges": int(len(u_cnt)), "size_bytes": sz}


def export_female_v783() -> dict[str, Any]:
    print("\n=== Exporting Female FlyWire v783 Live Gym Connectome ===")
    fw_dir = REPO_ROOT / "data" / "flywire"
    comp = pd.read_csv(fw_dir / "Completeness_783.csv", index_col=0)
    con = pd.read_parquet(fw_dir / "Connectivity_783.parquet")
    ann = pd.read_csv(fw_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)

    comp_ids = comp.index.to_numpy(dtype=np.int64)
    n = int(len(comp_ids))
    id_to_idx = {int(rid): i for i, rid in enumerate(comp_ids)}
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    sw = con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    abs_w = np.abs(sw)

    ann["root_id"] = ann["root_id"].astype(np.int64)
    ann = ann[ann["root_id"].isin(id_to_idx)].drop_duplicates("root_id", keep="first").copy()
    ann["idx"] = ann["root_id"].map(id_to_idx).astype(np.int64)

    xyz_full = np.full((n, 3), np.nan, dtype=np.float32)
    # Exact FAFB FlyWire v783 physical voxel sizes (4 x 4 x 40 nm) so Z-depth is true 3D volume (not 10x flat!)
    vox_nm = (4.0, -4.0, 40.0)
    for col_i, pair in enumerate((("soma_x", "pos_x"), ("soma_y", "pos_y"), ("soma_z", "pos_z"))):
        vals = ann[pair[0]].fillna(ann[pair[1]]).to_numpy(dtype=np.float32) * vox_nm[col_i]
        xyz_full[ann["idx"].to_numpy(dtype=np.int64), col_i] = vals

    def idx_col(col: str, fn) -> np.ndarray:
        vals = ann[col].fillna("").astype(str)
        return np.asarray(sorted(set(ann.loc[fn(vals), "idx"].astype(int).tolist())), dtype=np.int64)

    bp38 = json.loads(BP38_JSON.read_text(encoding="utf-8"))
    r7a = bp38["section_7a_feeding_satiety_odor"]["v783"]["rosters"]
    r7b = bp38["section_7b_grooming_hierarchy_looming"]["v783"]["rosters"]

    def bp_idx(tbl: dict, key: str) -> np.ndarray:
        return np.asarray(sorted({id_to_idx[int(r["root_id"])] for r in tbl[key]["neurons"] if int(r["root_id"]) in id_to_idx}), dtype=np.int64)

    g: dict[str, np.ndarray] = {
        "SAG": idx_col("hemibrain_type", lambda s: s == "SAG"),
        "pC1a": idx_col("cell_type", lambda s: s == "pC1a"),
        "pC1d_e": idx_col("cell_type", lambda s: s.isin(["pC1d", "pC1e"])),
        "vpoEN": idx_col("cell_type", lambda s: s == "vpoEN"),
        "vpoDN": idx_col("hemibrain_type", lambda s: s == "vpoDN"),
        "DNp13": idx_col("cell_type", lambda s: s == "DNp13"),
        "aIPg": idx_col("hemibrain_type", lambda s: s.isin(["aIPg1", "aIPg2", "aIPg3", "aIPg4"])),
        "oviDN": idx_col("cell_type", lambda s: s.str.startswith("oviDN")),
        "JO_B": np.asarray(_top_k_out(pre, abs_w, n, idx_col("cell_type", lambda s: s.str.startswith("JO-B")), 140), dtype=np.int64),
        "DA1_lPN": idx_col("cell_type", lambda s: s == "DA1_lPN"),
        "LC10a": np.asarray(_top_k_out(pre, abs_w, n, idx_col("cell_type", lambda s: s == "LC10a"), 110), dtype=np.int64),
        "LPLC2": np.asarray(_top_k_out(pre, abs_w, n, idx_col("cell_type", lambda s: s == "LPLC2"), 120), dtype=np.int64),
        "GF": idx_col("cell_type", lambda s: s == "DNp01"),
        "MDN": idx_col("cell_type", lambda s: s == "MDN"),
        "DNa02": idx_col("cell_type", lambda s: s == "DNa02"),
        "mAL": np.asarray(_top_k_out(pre, abs_w, n, idx_col("cell_type", lambda s: s.str.startswith("mAL")), 70), dtype=np.int64),
        "sugar_GRN": np.unique(np.concatenate([bp_idx(r7a, "sugar_grn_LB3bc_L"), bp_idx(r7a, "sugar_grn_LB3bc_R")])),
        "bitter_GRN": np.unique(np.concatenate([bp_idx(r7a, "bitter_grn_LB1ad_L"), bp_idx(r7a, "bitter_grn_LB1ad_R")])),
        "MN9": np.unique(np.concatenate([bp_idx(r7a, "MN9_L"), bp_idx(r7a, "MN9_R")])),
        "aDN": np.unique(np.concatenate([bp_idx(r7b, "aDN1_DNg62"), bp_idx(r7b, "aDN2_DNge078")])),
        "BM_InOm": np.asarray(_top_k_out(pre, abs_w, n, bp_idx(r7b, "BM_InOm"), 110), dtype=np.int64),
    }

    keep: set[int] = set()
    for arr in g.values():
        keep.update(int(x) for x in arr)

    # Top-k real 2-hop relay bridges along EVERY female social + survival pathway
    bridges = [
        (g["SAG"], np.unique(np.concatenate([g["pC1a"], g["vpoDN"], g["oviDN"]])), 120),
        (g["JO_B"], np.unique(np.concatenate([g["vpoEN"], g["vpoDN"], g["DNp13"]])), 220),
        (g["pC1a"], np.unique(np.concatenate([g["vpoDN"], g["vpoEN"], g["DNp13"], g["oviDN"]])), 160),
        (g["pC1d_e"], np.unique(np.concatenate([g["aIPg"], g["MDN"], g["DNa02"]])), 160),
        (g["DA1_lPN"], np.unique(np.concatenate([g["pC1a"], g["mAL"], g["DNp13"], g["aIPg"]])), 140),
        (g["LC10a"], np.unique(np.concatenate([g["DNa02"], g["pC1a"], g["aIPg"]])), 140),
        (g["LPLC2"], np.unique(np.concatenate([g["GF"], g["MDN"], g["MN9"]])), 160),
        (g["sugar_GRN"], g["MN9"], 160),
        (g["bitter_GRN"], np.unique(np.concatenate([g["MDN"], g["MN9"]])), 140),
        (g["BM_InOm"], g["aDN"], 140),
    ]
    for s, d, k in bridges:
        keep.update(_top_k_bridge(pre, post, abs_w, n, s, d, k))

    # Add strong recurrent neighbors of vpoDN/DNp13/aIPg/oviDN for realistic social resonance
    core_soc = np.unique(np.concatenate([g["pC1a"], g["pC1d_e"], g["vpoEN"], g["vpoDN"], g["DNp13"], g["aIPg"], g["oviDN"]]))
    keep.update(_top_k_bridge(pre, post, abs_w, n, core_soc, core_soc, 180))

    role_map = {
        "JO_B": 2, "DA1_lPN": 4, "LC10a": 1, "LPLC2": 5, "sugar_GRN": 6, "bitter_GRN": 5, "BM_InOm": 7,
        "SAG": 3, "pC1a": 3, "vpoEN": 3, "vpoDN": 6, "DNp13": 5, "pC1d_e": 4, "aIPg": 4, "oviDN": 6,
        "GF": 5, "MDN": 5, "DNa02": 1, "MN9": 6, "aDN": 7, "mAL": 4,
    }
    return _pack_subconnectome(
        sorted(keep), g, role_map, pre, post, sw, n, xyz_full,
        {"sex": "female", "connectome": "FlyWire v783", "mode": "lif", "w_syn": 0.275, "f_poi": 250.0, "w_scale": 1.0},
        OUT_FEMALE, seed=78310,
    )


def export_male_malecns() -> dict[str, Any]:
    print("\n=== Exporting Male MaleCNS v1.0 Live Gym Connectome ===")
    raw = mcl.load_malecns_raw(min_w=1)
    v32b = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, rate_pools, _ = _build_rosters(raw, v32b)
    roster_base: dict[str, np.ndarray] = {}
    roster_base.update(rate_pools)
    roster_base.update(core_mods)
    for k in ("DNge035", "DNpe050"):
        if k in bilat_dn:
            roster_base[k] = bilat_dn[k]

    n = int(raw["n_neurons"])
    pre, post, sw = raw["pre"], raw["post"], raw["signed_cnt"].astype(np.float32)
    abs_w = np.abs(sw)
    id_to_idx = raw["id_to_idx"]

    df_ann = pd.read_feather(REPO_ROOT / "data" / "malecns_v1" / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    df_ann = df_ann[df_ann["bodyId"].isin(id_to_idx)].drop_duplicates("bodyId", keep="first").copy()
    df_ann["idx"] = df_ann["bodyId"].map(id_to_idx).astype(np.int64)

    # Extract 3D soma/tosoma coordinates (list/array of [x, y, z] in MaleCNS feather!)
    xyz_full = np.full((n, 3), np.nan, dtype=np.float32)
    for row in df_ann[["idx", "somaLocation", "tosomaLocation"]].itertuples(index=False):
        loc = row.somaLocation if row.somaLocation is not None else row.tosomaLocation
        if loc is not None and len(loc) == 3:
            xyz_full[int(row.idx)] = [float(loc[0]), float(loc[1]), float(loc[2])]

    def idx_ann(col: str, fn) -> np.ndarray:
        vals = df_ann[col].fillna("").astype(str)
        return np.asarray(sorted(set(df_ann.loc[fn(vals), "idx"].astype(int).tolist())), dtype=np.int64)

    g: dict[str, np.ndarray] = {
        "P1_strict": roster_base["P1_strict"],
        "vAB3": idx_ann("synonyms", lambda s: s.str.contains("vAB3", regex=False)),
        "DA1_lPN": idx_ann("type", lambda s: s == "DA1_lPN"),
        "mAL": np.asarray(_top_k_out(pre, abs_w, n, idx_ann("type", lambda s: s.str.startswith("mAL")), 90), dtype=np.int64),
        "LC10a": np.asarray(_top_k_out(pre, abs_w, n, roster_base["LC10a"], 120), dtype=np.int64),
        "pIP10": roster_base["pIP10"],
        "dPR1": roster_base["dPR1"],
        "vPR6": roster_base["vPR6"],
        "vMS11": roster_base["vMS11"],
        "DNge035": roster_base["DNge035"],
        "DNpe050": roster_base["DNpe050"],
        "wing_steer": roster_base["wing_steering_MNs"],
        "LPLC2": np.asarray(_top_k_out(pre, abs_w, n, roster_base["LPLC2"], 110), dtype=np.int64),
        "LC4": np.asarray(_top_k_out(pre, abs_w, n, roster_base["LC4"], 90), dtype=np.int64),
        "GF": roster_base["GF"],
        "TTMn": roster_base["TTMn"],
        "LB3bc_sugar": roster_base["LB3bc_sugar"],
        "LB1ad_bitter": roster_base["LB1ad_bitter"],
        "MN9": roster_base["MN9"],
        "BM_InOm": np.asarray(_top_k_out(pre, abs_w, n, roster_base["BM_InOm"], 110), dtype=np.int64),
        "JO_groom": np.asarray(_top_k_out(pre, abs_w, n, v32b["JO"], 90), dtype=np.int64),
        "aDN": roster_base["aDN"],
        "MDN": roster_base["MDN"],
        "DNa02": roster_base["DNa02"],
        "aIPg": np.asarray(_top_k_out(pre, abs_w, n, idx_ann("type", lambda s: s.str.startswith("aIPg")), 40), dtype=np.int64),
    }

    keep: set[int] = set()
    for arr in g.values():
        keep.update(int(x) for x in arr)

    song_dst = np.unique(np.concatenate([g["pIP10"], g["dPR1"], g["vPR6"], g["vMS11"], g["wing_steer"]]))
    bridges = [
        (g["LC10a"], np.unique(np.concatenate([g["P1_strict"], g["DNa02"], g["pIP10"]])), 180),
        (g["vAB3"], np.unique(np.concatenate([g["P1_strict"], g["mAL"], g["pIP10"]])), 150),
        (g["DA1_lPN"], np.unique(np.concatenate([g["mAL"], g["P1_strict"], g["aIPg"]])), 150),
        (g["P1_strict"], song_dst, 200),
        (np.unique(np.concatenate([g["DNge035"], g["DNpe050"]])), song_dst, 200),
        (np.unique(np.concatenate([g["LPLC2"], g["LC4"]])), np.unique(np.concatenate([g["GF"], g["TTMn"], g["vPR6"], g["MN9"]])), 220),
        (g["LB3bc_sugar"], g["MN9"], 160),
        (g["LB1ad_bitter"], np.unique(np.concatenate([g["MDN"], g["MN9"]])), 140),
        (np.unique(np.concatenate([g["BM_InOm"], g["JO_groom"]])), g["aDN"], 160),
    ]
    for s, d, k in bridges:
        keep.update(_top_k_bridge(pre, post, abs_w, n, s, d, k))

    # Mild motor R_in scaling matching V4 canonical engine (only on motor nodes inside kept set)
    keep_sorted = sorted(keep)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, abs_w)
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    rin_full = np.ones(n, dtype=np.float32)
    rin_full[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** ALPHA_RIN, 0.3, 10.0).astype(np.float32)
    rin_sub = [round(float(rin_full[i]), 3) for i in keep_sorted]

    role_map = {
        "LC10a": 1, "DNa02": 1, "P1_strict": 3, "vAB3": 3, "pIP10": 2, "dPR1": 2, "vPR6": 2, "vMS11": 2,
        "DNge035": 2, "DNpe050": 2, "wing_steer": 2, "DA1_lPN": 4, "mAL": 4, "aIPg": 4,
        "LPLC2": 5, "LC4": 5, "GF": 5, "TTMn": 5, "MDN": 5, "LB1ad_bitter": 5,
        "LB3bc_sugar": 6, "MN9": 6, "BM_InOm": 7, "JO_groom": 7, "aDN": 7,
    }
    return _pack_subconnectome(
        keep_sorted, g, role_map, pre, post, sw, n, xyz_full,
        {
            "sex": "male", "connectome": "MaleCNS v1.0", "mode": "coba",
            "w_syn": 0.275, "f_poi": 250.0, "g_unit_e": GE, "g_unit_i": GI,
            "w_scale": 1.0, "rin_scale": rin_sub,
        },
        OUT_MALE, seed=10101,
    )


def main() -> None:
    t0 = time.perf_counter()
    f_meta = export_female_v783()
    m_meta = export_male_malecns()

    cal = json.loads(CAL_SRC.read_text(encoding="utf-8"))
    f_st = cal["female_v783"]["stats"]
    m_st = cal["male_malecns"]["stats"]
    f_arms = cal["female_v783"]["arms"]
    m_arms = cal["male_malecns"]["arms"]

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_experiment": "exp_v4_17_dual_brain_social_calibration.json",
        "biophysics_reference": cal["biophysics_reference"],
        "female": {
            **f_meta,
            "verdicts": cal["female_v783"]["verdicts"],
            "notes": {
                "SAG_to_pC1a": f"pC1a={f_st['SAG_activates_pC1a']['mean_a']:.1f} Hz vs base {f_st['SAG_activates_pC1a']['mean_b']:.1f} Hz",
                "Virgin_song_to_vpoDN": f"vpoDN={f_st['virgin_vs_mated_vpoDN_JOB250']['mean_a']:.1f} Hz (V) vs {f_st['virgin_vs_mated_vpoDN_JOB250']['mean_b']:.1f} Hz (M); pC1a+JOB: {f_st['virgin_pC1a120_vs_mated_vpoDN']['mean_a']:.1f} Hz",
                "Mated_song_to_DNp13": f"DNp13={f_st['mated_JOB250_vs_base_DNp13']['mean_a']:.1f} Hz vs base {f_st['mated_JOB250_vs_base_DNp13']['mean_b']:.1f} Hz",
                "Defensive_pC1de_to_aIPg": f"aIPg={f_st['pC1de_activates_aIPg']['mean_a']:.1f} Hz vs base {f_st['pC1de_activates_aIPg']['mean_b']:.1f} Hz",
                "Escape_LPLC2_to_GF": f"GF={f_st['LPLC2_activates_GF']['mean_a']:.1f} Hz",
                "Feeding_sugar_to_MN9": f"MN9={f_st['sugar_activates_MN9']['mean_a']:.1f} Hz",
                "Groom_eye_to_aDN": f"aDN={f_st['eye_activates_aDN']['mean_a']:.1f} Hz",
            },
        },
        "male": {
            **m_meta,
            "verdicts": cal["male_malecns"]["verdicts"],
            "notes": {
                "LC10a_visual_to_P1_or_DNa02": f"P1={m_st['LC10a_activates_P1']['mean_a']:.1f} Hz, DNa02={m_st['LC10a_activates_DNa02']['mean_a']:.1f} Hz",
                "vAB3_contact_tap_to_P1": f"P1={m_st['vAB3_activates_P1']['mean_a']:.1f} Hz, mAL={m_st['vAB3_activates_mAL']['mean_a']:.1f} Hz",
                "P1_to_song_pIP10_dPR1": f"pIP10={m_st['P1_drives_pIP10']['mean_a']:.1f} Hz, dPR1={m_st['P1_drives_dPR1']['mean_a']:.1f} Hz, vPR6={m_st['P1_drives_vPR6']['mean_a']:.1f} Hz",
                "Song_DNge035_DNpe050_to_vPR6_LoomAbort": f"vPR6={m_arms['song_DNge035_DNpe050_250']['vPR6']['mean']:.1f} -> loom {m_arms['song_plus_LPLC2_150']['vPR6']['mean']:.1f} Hz",
                "cVA_mated_female_suppression": f"mAL={m_st['cVA_activates_mAL']['mean_a']:.1f} Hz; dPR1 Δ={m_st['cVA_suppresses_P1_dPR1']['diff']:+.1f}, vPR6 Δ={m_st['cVA_suppresses_song_vPR6']['diff']:+.1f} Hz",
                "Escape_LPLC2_to_GF": f"GF={m_st['escape_LPLC2_GF']['mean_a']:.1f} Hz",
                "Feeding_LB3bc_to_MN9": f"MN9={m_st['feed_sugar_MN9']['mean_a']:.1f} Hz",
                "Groom_BM_InOm_to_aDN": f"aDN={m_st['groom_eye_aDN']['mean_a']:.1f} Hz",
            },
        },
        "export_wall_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_CAL.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {OUT_CAL.name} ({OUT_CAL.stat().st_size:,} bytes) in {summary['export_wall_sec']}s")


if __name__ == "__main__":
    main()
