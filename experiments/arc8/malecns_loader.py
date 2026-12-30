"""Arc 8 Clean MaleCNS v1.0 Brain+VNC Loader (NT_HYGIENE, Zero Weight Edits).

Strictly read-only against published MaleCNS v1.0 feather tables:
  - body-annotations-male-cns-v1.0-minconf-0.5.feather
  - body-neurotransmitters-male-cns-v1.0.feather
  - connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather

Rules:
  - Zero edits to frozen src/ or Arcs 1-7.
  - Strict NT_HYGIENE matching Mac Job 42 (G_8_0):
      acetylcholine = +1.0
      gaba / glutamate / histamine = -1.0
      dopamine / serotonin / octopamine / unclear / unknown = 0.0 (muted fast EPSP)
      KC -> KC = +1.0 preserved
      self-loops (pre == post) dropped; weight >= min_w
  - ALWAYS maps neurons by bodyId -> active index (never trusts stale positional idx).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.connectome import _scipy_csr_to_torch_csr

REPO_ROOT = Path(__file__).resolve().parents[2]
MC_DIR = REPO_ROOT / "data" / "malecns_v1"
MC_ANN_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
MC_NT_FILE = "body-neurotransmitters-male-cns-v1.0.feather"
MC_WT_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"

RESULTS_ARC8 = REPO_ROOT / "results" / "arc8"
BP42_JSON = RESULTS_ARC8 / "audit_arc8_malecns_blueprint_mac.json"
ARC6_CX_JSON = REPO_ROOT / "results" / "arc6" / "audit_arc6_cx_ring_topology_mac.json"


def save_json_finite(obj: Any, path: Path) -> None:
    """Write strict RFC-8259 finite JSON (zero NaN/Inf)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def load_job42_blueprint(path: Path = BP42_JSON) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_nt_series(active: np.ndarray, nt_df: pd.DataFrame) -> np.ndarray:
    """Resolve consensus_nt -> predicted_nt fallback aligned to sorted active bodyIds."""
    nt_sub = nt_df[nt_df["body"].isin(active)][["body", "consensus_nt", "predicted_nt"]]
    nt_map: dict[int, str] = {}
    for row in nt_sub.itertuples(index=False):
        cn = "" if pd.isna(row.consensus_nt) else str(row.consensus_nt).lower().strip()
        pn = "" if pd.isna(row.predicted_nt) else str(row.predicted_nt).lower().strip()
        nt_map[int(row.body)] = cn if (cn and cn not in ("unclear", "none", "nan")) else pn
    return np.array([nt_map.get(int(b), "") for b in active], dtype=object)


def load_malecns_raw(
    mc_dir: Path = MC_DIR,
    min_w: int = 1,
) -> dict[str, Any]:
    """Load MaleCNS v1.0 tables once and apply strict NT_HYGIENE sign mapping."""
    ann = pd.read_feather(mc_dir / MC_ANN_FILE)
    nt_df = pd.read_feather(mc_dir / MC_NT_FILE)
    wt = pd.read_feather(mc_dir / MC_WT_FILE)

    b_pre = wt["body_pre"].to_numpy(dtype=np.int64)
    b_post = wt["body_post"].to_numpy(dtype=np.int64)
    raw_w = wt["weight"].to_numpy(dtype=np.float32)

    active = np.unique(np.concatenate([b_pre, b_post]))
    active.sort()
    n = int(len(active))
    id_to_idx = {int(b): i for i, b in enumerate(active)}

    ann_sub = ann[ann["bodyId"].isin(active)].copy()
    ann_sub = ann_sub.drop_duplicates(subset=["bodyId"], keep="first")
    ann_sub["idx"] = ann_sub["bodyId"].map(id_to_idx).astype(np.int64)

    cc_arr = np.full(n, "", dtype=object)
    ct_arr = np.full(n, "", dtype=object)
    sc_arr = np.full(n, "", dtype=object)
    side_arr = np.full(n, "", dtype=object)
    for row in ann_sub[["idx", "class", "type", "superclass", "somaSide", "rootSide"]].itertuples(index=False):
        i = int(row.idx)
        cc_arr[i] = "" if pd.isna(row._1) else str(row._1)
        ct_arr[i] = "" if pd.isna(row.type) else str(row.type)
        sc_arr[i] = "" if pd.isna(row.superclass) else str(row.superclass)
        sd = "" if pd.isna(row.somaSide) else str(row.somaSide).upper().strip()
        if not sd:
            sd = "" if pd.isna(row.rootSide) else str(row.rootSide).upper().strip()
        side_arr[i] = "L" if sd.startswith("L") else ("R" if sd.startswith("R") else sd)

    node_nt = _resolve_nt_series(active, nt_df)
    del nt_df, ann

    pre_all = np.searchsorted(active, b_pre).astype(np.int32)
    post_all = np.searchsorted(active, b_post).astype(np.int32)

    ent = node_nt[pre_all]
    is_kc = cc_arr == "Kenyon_Cell"
    is_kckc = is_kc[pre_all] & is_kc[post_all]

    sgn = np.zeros_like(raw_w, dtype=np.float32)
    sgn[ent == "acetylcholine"] = 1.0
    sgn[(ent == "gaba") | (ent == "glutamate") | (ent == "histamine")] = -1.0
    sgn[is_kckc] = 1.0
    # DA, 5-HT, OA, unclear, unknown remain 0.0 (strict NT_HYGIENE)

    keep_geom = (pre_all != post_all) & (raw_w >= float(min_w))
    keep_nz = keep_geom & (sgn != 0.0)

    meta = {
        "dataset": "malecns_v1.0_traced_only",
        "n_neurons": n,
        "min_w": int(min_w),
        "raw_edges_geom": int(keep_geom.sum()),
        "nt_hygiene_nonzero_edges": int(keep_nz.sum()),
        "exc_plus1_edges": int(((sgn > 0) & keep_geom).sum()),
        "inh_minus1_edges": int(((sgn < 0) & keep_geom).sum()),
        "muted_mod_or_unclear_edges": int(((sgn == 0) & keep_geom).sum()),
    }

    return {
        "n_neurons": n,
        "active": active,
        "id_to_idx": id_to_idx,
        "ann_sub": ann_sub,
        "wt_df": wt,
        "pre": pre_all[keep_nz],
        "post": post_all[keep_nz],
        "signed_cnt": (raw_w[keep_nz] * sgn[keep_nz]).astype(np.float32),
        "node_nt": node_nt,
        "node_class": cc_arr,
        "node_type": ct_arr,
        "node_superclass": sc_arr,
        "node_side": side_arr,
        "meta": meta,
    }


def build_csr_from_raw(
    raw: dict[str, Any],
    w_syn: float = 0.275,
    device: str | torch.device = "cuda",
    zero_out_pre: list[int] | np.ndarray | None = None,
    split_d7_to_epg: bool = False,
    delta7_idx: np.ndarray | None = None,
    epg_idx: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Convert raw NT_HYGIENE arrays into torch CSR matrix (optional GluCl split)."""
    dev = torch.device(device)
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    counts = raw["signed_cnt"]

    mask = np.ones(len(counts), dtype=bool)
    if zero_out_pre is not None and len(zero_out_pre) > 0:
        zm = np.zeros(n, dtype=bool)
        zm[np.asarray(zero_out_pre, dtype=np.int64)] = True
        mask &= ~zm[pre]

    pre_m = pre[mask]
    post_m = post[mask]
    cnt_m = counts[mask]
    raw_sum = float(np.sum(cnt_m, dtype=np.float64))

    W_glucl: torch.Tensor | None = None
    n_glucl = 0
    split_diff = 0.0
    if split_d7_to_epg and delta7_idx is not None and epg_idx is not None:
        d7m = np.zeros(n, dtype=bool)
        epgm = np.zeros(n, dtype=bool)
        d7m[np.asarray(delta7_idx, dtype=np.int64)] = True
        epgm[np.asarray(epg_idx, dtype=np.int64)] = True
        glm = d7m[pre_m] & epgm[post_m] & (cnt_m < 0.0)
        n_glucl = int(glm.sum())
        mat_gl = sp.csr_matrix(
            (cnt_m[glm] * float(w_syn), (post_m[glm], pre_m[glm])),
            shape=(n, n),
            dtype=np.float32,
        )
        mat_gl.sum_duplicates()
        W_glucl = _scipy_csr_to_torch_csr(mat_gl, dev)
        main_m = ~glm
        mat_main = sp.csr_matrix(
            (cnt_m[main_m] * float(w_syn), (post_m[main_m], pre_m[main_m])),
            shape=(n, n),
            dtype=np.float32,
        )
        mat_main.sum_duplicates()
        W_main = _scipy_csr_to_torch_csr(mat_main, dev)
        split_diff = abs(
            (float(np.sum(cnt_m[main_m], dtype=np.float64)) + float(np.sum(cnt_m[glm], dtype=np.float64)))
            - raw_sum
        )
    else:
        mat_main = sp.csr_matrix(
            (cnt_m * float(w_syn), (post_m, pre_m)),
            shape=(n, n),
            dtype=np.float32,
        )
        mat_main.sum_duplicates()
        W_main = _scipy_csr_to_torch_csr(mat_main, dev)

    return W_main, W_glucl, {
        **raw["meta"],
        "w_syn": float(w_syn),
        "n_edges_csr": int(mat_main.nnz),
        "n_glucl_edges": n_glucl,
        "split_conservation_diff_syn": split_diff,
    }


def ids_from_records(records: list[dict[str, Any]], id_to_idx: dict[int, int]) -> np.ndarray:
    """Resolve list of Job 42 / Arc 6 neuron dicts via bodyId -> active idx."""
    out = [id_to_idx[int(r["bodyId"])] for r in records if int(r["bodyId"]) in id_to_idx]
    return np.asarray(sorted(set(out)), dtype=np.int64)


def side_ids_from_records(records: list[dict[str, Any]], id_to_idx: dict[int, int], side: str) -> np.ndarray:
    s = side.upper()[0]
    out = [
        id_to_idx[int(r["bodyId"])]
        for r in records
        if int(r["bodyId"]) in id_to_idx and str(r.get("side", "")).upper().startswith(s)
    ]
    return np.asarray(sorted(set(out)), dtype=np.int64)


def build_malecns_bilateral_eye_map(
    raw: dict[str, Any],
    pd_unit_L: tuple[float, float] = (-0.5688, 0.8225),
    pd_unit_R: tuple[float, float] = (-0.5612, 0.8277),
) -> dict[str, Any]:
    """Build bilateral L2/L3 (u_prog in [-1, 1]) coordinates from assignedOlHex1/2.

    Propagates L3_L (0/880 raw assignedOlHex1/2 in MaleCNS v1.0) via weight-averaged
    outgoing L3_L -> medulla target hex coords (Job 42 verified 880/880 recoverable).
    """
    ann_sub = raw["ann_sub"]
    wt = raw["wt_df"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])

    h1 = ann_sub["assignedOlHex1"].to_numpy(dtype=np.float64)
    h2 = ann_sub["assignedOlHex2"].to_numpy(dtype=np.float64)
    idxs = ann_sub["idx"].to_numpy(dtype=np.int64)
    has_hex = np.isfinite(h1) & np.isfinite(h2)

    hex1_arr = np.full(n, np.nan, dtype=np.float64)
    hex2_arr = np.full(n, np.nan, dtype=np.float64)
    hex1_arr[idxs[has_hex]] = h1[has_hex]
    hex2_arr[idxs[has_hex]] = h2[has_hex]

    node_type = raw["node_type"]
    node_side = raw["node_side"]

    l3_l_idx = np.where((node_type == "L3") & (node_side == "L"))[0]
    l3_l_set = set(int(i) for i in l3_l_idx)
    raw_missing_l3l = int(np.sum(~np.isfinite(hex1_arr[l3_l_idx])))

    # Propagate missing L3_L hex coords from outgoing L3_L -> neurons with valid hex
    b_pre = wt["body_pre"].to_numpy(dtype=np.int64)
    b_post = wt["body_post"].to_numpy(dtype=np.int64)
    w_raw = wt["weight"].to_numpy(dtype=np.float64)
    l3_l_bids = raw["active"][l3_l_idx]
    m_l3 = np.isin(b_pre, l3_l_bids)
    acc_w: dict[int, float] = {}
    acc_h1: dict[int, float] = {}
    acc_h2: dict[int, float] = {}
    for bp, bt, ww in zip(b_pre[m_l3], b_post[m_l3], w_raw[m_l3]):
        pi = id_to_idx[int(bp)]
        ti = id_to_idx[int(bt)]
        if np.isfinite(hex1_arr[ti]) and np.isfinite(hex2_arr[ti]) and ww > 0.0:
            acc_w[pi] = acc_w.get(pi, 0.0) + ww
            acc_h1[pi] = acc_h1.get(pi, 0.0) + ww * hex1_arr[ti]
            acc_h2[pi] = acc_h2.get(pi, 0.0) + ww * hex2_arr[ti]
    recovered_l3l = 0
    for pi in l3_l_set:
        if not np.isfinite(hex1_arr[pi]) and acc_w.get(pi, 0.0) > 0.0:
            hex1_arr[pi] = acc_h1[pi] / acc_w[pi]
            hex2_arr[pi] = acc_h2[pi] / acc_w[pi]
            recovered_l3l += 1

    def _project(cell_type: str, side: str, pd_unit: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        cidx = np.where((node_type == cell_type) & (node_side == side))[0]
        ok = np.isfinite(hex1_arr[cidx]) & np.isfinite(hex2_arr[cidx])
        cidx = cidx[ok]
        proj = hex1_arr[cidx] * pd_unit[0] + hex2_arr[cidx] * pd_unit[1]
        lo, hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
        u = np.clip(2.0 * (proj - lo) / max(hi - lo, 1e-6) - 1.0, -1.0, 1.0).astype(np.float32)
        return cidx.astype(np.int64), u

    l2_L = _project("L2", "L", pd_unit_L)
    l3_L = _project("L3", "L", pd_unit_L)
    l2_R = _project("L2", "R", pd_unit_R)
    l3_R = _project("L3", "R", pd_unit_R)

    return {
        "l2_L": l2_L,
        "l3_L": l3_L,
        "l2_R": l2_R,
        "l3_R": l3_R,
        "meta": {
            "L2_L_n": int(len(l2_L[0])),
            "L3_L_n": int(len(l3_L[0])),
            "L2_R_n": int(len(l2_R[0])),
            "L3_R_n": int(len(l3_R[0])),
            "L3_L_raw_missing": raw_missing_l3l,
            "L3_L_recovered_via_outputs": recovered_l3l,
            "pd_unit_L": list(pd_unit_L),
            "pd_unit_R": list(pd_unit_R),
        },
    }


def load_malecns_cx_ring_angles(id_to_idx: dict[int, int]) -> dict[str, Any]:
    """Load independently pre-derived MaleCNS v1.0 EPG/FC2/PFL3 ring angles from Arc 6 Job 33."""
    d = json.loads(ARC6_CX_JSON.read_text(encoding="utf-8"))
    mc = d["malecns_v1"]
    epg_cells = mc["section1_epg_ring_phase"]["cells"]
    law2d = mc["section2_wiring_laws"]["2d_pfl3_offsets_and_fc2_atlas"]
    fc2_cells = law2d["fc2_cells"]
    pfl3_cells = law2d["pfl3_cells"]

    epg_idx, epg_theta_deg = [], []
    for c in epg_cells:
        b = int(c["bodyId"])
        if b in id_to_idx:
            epg_idx.append(id_to_idx[b])
            epg_theta_deg.append(float(c["theta_deg"]))

    fc2_idx, fc2_theta_deg = [], []
    for c in fc2_cells:
        b = int(c["bodyId"])
        if b in id_to_idx:
            fc2_idx.append(id_to_idx[b])
            fc2_theta_deg.append(float(c["theta_deg"]))

    pfl3_L_idx, pfl3_R_idx = [], []
    for c in pfl3_cells:
        b = int(c["bodyId"])
        if b in id_to_idx:
            if str(c.get("side", "")).upper().startswith("L"):
                pfl3_L_idx.append(id_to_idx[b])
            else:
                pfl3_R_idx.append(id_to_idx[b])

    return {
        "epg_idx": np.asarray(epg_idx, dtype=np.int64),
        "epg_theta_deg": np.asarray(epg_theta_deg, dtype=np.float32),
        "fc2_idx": np.asarray(fc2_idx, dtype=np.int64),
        "fc2_theta_deg": np.asarray(fc2_theta_deg, dtype=np.float32),
        "pfl3_L_idx": np.asarray(sorted(pfl3_L_idx), dtype=np.int64),
        "pfl3_R_idx": np.asarray(sorted(pfl3_R_idx), dtype=np.int64),
        "pfl3_all_idx": np.asarray(sorted(pfl3_L_idx + pfl3_R_idx), dtype=np.int64),
    }


def extract_8b_leg_mn_groups(raw: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract verified T1/T2/T3 leg motor neuron pools directly from somaNeuromere & type."""
    ann = raw["ann_sub"]
    t_str = ann["type"].fillna("").astype(str)
    sc = ann["superclass"].fillna("").astype(str)
    nm = ann["somaNeuromere"].fillna("").astype(str)
    is_mn = sc == "vnc_motor"

    groups: dict[str, np.ndarray] = {}
    for seg in ("T1", "T2", "T3"):
        m_all = is_mn & (nm == seg)
        groups[f"{seg}_all"] = np.sort(ann.loc[m_all, "idx"].to_numpy(dtype=np.int64))
        m_flex = m_all & t_str.str.contains("flexor", case=False, regex=False)
        m_ext = m_all & t_str.str.contains("extensor", case=False, regex=False)
        groups[f"{seg}_flex"] = np.sort(ann.loc[m_flex, "idx"].to_numpy(dtype=np.int64))
        groups[f"{seg}_ext"] = np.sort(ann.loc[m_ext, "idx"].to_numpy(dtype=np.int64))

    # Specific leg neuropil (fl/ml/hl) matching Job 42 exitNerve/type breakdown
    m_leg = is_mn & nm.isin(["T1", "T2", "T3"]) & (
        t_str.str.contains("MN|flexor|extensor|rotator|reductor|ltm|adduct", case=False, regex=True)
        & ~t_str.str.contains("DLM|DVM|TTM|b[12] MN|i[12] MN|hg[1-4]|tp[12]|iii|psi", case=False, regex=True)
    )
    groups["T1_leg"] = np.sort(ann.loc[m_leg & (nm == "T1"), "idx"].to_numpy(dtype=np.int64))
    groups["T2_leg"] = np.sort(ann.loc[m_leg & (nm == "T2"), "idx"].to_numpy(dtype=np.int64))
    groups["T3_leg"] = np.sort(ann.loc[m_leg & (nm == "T3"), "idx"].to_numpy(dtype=np.int64))
    return groups


def extract_by_type_mask(raw: dict[str, Any], predicate) -> np.ndarray:
    ann = raw["ann_sub"]
    m = predicate(ann)
    return np.sort(ann.loc[m, "idx"].to_numpy(dtype=np.int64))


if __name__ == "__main__":
    raw = load_malecns_raw(min_w=1)
    print("Meta:", raw["meta"])
    bp = load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    dna = ids_from_records(s2["DNa02"]["neurons"], raw["id_to_idx"])
    print("DNa02 idx:", dna, "bodyIds:", raw["active"][dna])
    eye = build_malecns_bilateral_eye_map(raw)
    print("Eye map:", eye["meta"])
    cx = load_malecns_cx_ring_angles(raw["id_to_idx"])
    print("CX angles:", {k: int(len(v)) for k, v in cx.items()})
    legs = extract_8b_leg_mn_groups(raw)
    print("Leg MNs:", {k: int(len(v)) for k, v in legs.items()})
