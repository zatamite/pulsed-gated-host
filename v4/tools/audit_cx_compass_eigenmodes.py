"""Pure-CPU Diagnostic: MaleCNS v1.0 Dark-Compass 8x8 Wedge Coupling & Fourier Eigenmodes.

Zero GPU, zero CUDA, zero weight edits. Inspects the exact structural wiring of
EPG (46n), PEG (18n), PEN_a (20n), Delta7 (42n), and ER (282n) in `MaleCNS v1.0 min_w=1`
to determine:
  1. Whether `EPG -> EPG`, `EPG -> PEG -> EPG`, `EPG -> PEN_a -> EPG`, `EPG -> Delta7 -> EPG`,
     and `EPG -> ER -> EPG` form a true `k = 1` ring-attractor Fourier mode.
  2. How strongly raw vs receptor-class homeostatic scaling flattens wedge-pinning anisotropy
     (peak-to-trough ratio & pinned attractor angle).
  3. Which exact `ER` subtypes dominate the `-123,998` `ER -> EPG` inhibitory load and
     2-hop `EPG -> ER -> EPG` feedback loop!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite

OUT_JSON = REPO_ROOT / "v4" / "results" / "audit_cx_compass_eigenmodes.json"
WEDGES = [0, 45, 90, 135, 180, 225, 270, 315]


def _wedge_assign(deg: np.ndarray) -> np.ndarray:
    w = np.zeros(len(deg), dtype=np.int32)
    for i, d in enumerate(deg):
        diffs = [abs(((float(d) - wd + 180.0) % 360.0) - 180.0) for wd in WEDGES]
        w[i] = int(np.argmin(diffs))
    return w


def _scale_ring_cpu(raw: dict[str, Any], epg_idx: np.ndarray, peg_idx: np.ndarray, pena_idx: np.ndarray) -> np.ndarray:
    n = int(raw["n_neurons"])
    pre, post = raw["pre"], raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    exc = sc > 0.0
    deg_e_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_e_in, post[exc], sc[exc])
    scale_e = np.ones(n, dtype=np.float64)
    for idx in (epg_idx, peg_idx, pena_idx):
        pos = deg_e_in[idx]
        med = float(np.median(pos[pos > 0]))
        scale_e[idx] = np.clip(med / np.maximum(pos, 50.0), 0.5, 2.0)

    ring_pre = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx]))
    pm = np.zeros(n, dtype=bool); pm[ring_pre] = True
    em = np.zeros(n, dtype=bool); em[epg_idx] = True
    is_r2e = exc & pm[pre] & em[post]
    r2e_in = np.zeros(n, dtype=np.float64)
    np.add.at(r2e_in, post[is_r2e], sc[is_r2e])
    rp = r2e_in[epg_idx]
    rmed = float(np.median(rp[rp > 0]))
    scale_r2e = np.ones(n, dtype=np.float64)
    scale_r2e[epg_idx] = np.clip(rmed / np.maximum(rp, 50.0), 0.5, 2.0)

    sc_new = sc.copy()
    sc_new[exc] *= scale_e[post[exc]]
    sc_new[is_r2e] = sc[is_r2e] * scale_r2e[post[is_r2e]]
    return sc_new


def _build_8x8(A: sp.csr_matrix, epg_idx: np.ndarray, w_of: np.ndarray, mid_idx: np.ndarray | None = None) -> np.ndarray:
    """Effective 8x8 wedge coupling matrix: M[i, j] = mean input to post EPG in wedge i per unit spike in wedge j."""
    M_epg = A[epg_idx, :]
    if mid_idx is None:
        G = M_epg[:, epg_idx].toarray()  # [46, 46]
    else:
        A_post = A[epg_idx, :][:, mid_idx].toarray()   # [46, n_mid]
        A_pre = A[mid_idx, :][:, epg_idx].toarray()    # [n_mid, 46]
        G = A_post @ A_pre
    out = np.zeros((8, 8), dtype=np.float64)
    for wi in range(8):
        ri = np.where(w_of == wi)[0]
        for wj in range(8):
            rj = np.where(w_of == wj)[0]
            if len(ri) > 0 and len(rj) > 0:
                # Mean postsynaptic input per EPG neuron in wedge wi, summed over presynaptic EPGs in wj
                # (so invariant to unequal wedge neuron counts? No — preserves true population sum!)
                out[wi, wj] = float(G[np.ix_(ri, rj)].mean(axis=0).sum())
    return out


def _circulant_profile_and_fft(M: np.ndarray) -> dict[str, Any]:
    prof = np.zeros(8, dtype=np.float64)
    for d in range(8):
        prof[d] = float(np.mean([M[(j + d) % 8, j] for j in range(8)]))
    spec = np.fft.rfft(prof).real
    # Leading real eigenvector of M
    vals, vecs = np.linalg.eig(M)
    idx = int(np.argmax(vals.real))
    ev = np.abs(vecs[:, idx].real)
    ev = ev / max(1e-12, float(ev.sum()))
    ang = np.deg2rad(np.asarray(WEDGES, dtype=np.float64))
    cx = float(np.sum(ev * np.cos(ang)))
    cy = float(np.sum(ev * np.sin(ang)))
    pin_deg = float((math.degrees(math.atan2(cy, cx)) + 360.0) % 360.0)
    pin_R = float(math.hypot(cx, cy))
    return {
        "circulant_profile_0_to_315": [round(float(x), 3) for x in prof],
        "fft_real_modes_k0_to_k4": {f"k{k}": round(float(spec[k]), 3) for k in range(5)},
        "k1_minus_k0": round(float(spec[1] - spec[0]), 3),
        "k1_gt_k2": bool(spec[1] > spec[2]),
        "leading_eigval": round(float(vals[idx].real), 3),
        "leading_eigvec_8w": [round(float(x), 4) for x in ev],
        "peak_to_trough_ratio": round(float(ev.max() / max(1e-9, ev.min())), 3),
        "pinned_angle_deg": round(pin_deg, 1),
        "pinned_R": round(pin_R, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[CPU Audit] Loading MaleCNS v1.0 min_w=1 CX ring...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id2i = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    pre, post = raw["pre"], raw["post"]
    sc_raw = raw["signed_cnt"].astype(np.float64)

    cx = mcl.load_malecns_cx_ring_angles(id2i)
    epg_idx = cx["epg_idx"]
    epg_deg = np.asarray(cx["epg_theta_deg"], dtype=np.float64)
    w_of = _wedge_assign(epg_deg)
    peg_idx = np.where(nt == "PEG")[0].astype(np.int64)
    pena_idx = np.where(np.char.startswith(nt, "PEN_a"))[0].astype(np.int64)
    d7_idx = np.where(nt == "Delta7")[0].astype(np.int64)
    er_idx = np.where(np.char.startswith(nt, "ER"))[0].astype(np.int64)

    wedge_counts = {f"{WEDGES[i]}": int(np.sum(w_of == i)) for i in range(8)}
    print(f"  EPG wedge counts: {wedge_counts}", flush=True)

    sc_hom = _scale_ring_cpu(raw, epg_idx, peg_idx, pena_idx)
    A_raw = sp.csr_matrix((sc_raw, (post, pre)), shape=(n, n), dtype=np.float64); A_raw.sum_duplicates()
    A_hom = sp.csr_matrix((sc_hom, (post, pre)), shape=(n, n), dtype=np.float64); A_hom.sum_duplicates()

    out_mats: dict[str, Any] = {}
    for label, A in (("raw", A_raw), ("homeostatic", A_hom)):
        M_e2e = _build_8x8(A, epg_idx, w_of, None)
        M_peg = _build_8x8(A, epg_idx, w_of, peg_idx)
        M_pena = _build_8x8(A, epg_idx, w_of, pena_idx)
        M_d7 = _build_8x8(A, epg_idx, w_of, d7_idx)
        M_er = _build_8x8(A, epg_idx, w_of, er_idx)
        # Scale 2-hop pathways down to approximate effective firing gain (0.002 matches rough LIF slope)
        M_comb = M_e2e + 0.002 * M_d7 + 0.002 * M_pena
        info = {
            "e2e": _circulant_profile_and_fft(M_e2e),
            "peg_2hop": _circulant_profile_and_fft(M_peg),
            "pena_2hop": _circulant_profile_and_fft(M_pena),
            "d7_2hop_signed": _circulant_profile_and_fft(M_d7),
            "er_2hop_signed": _circulant_profile_and_fft(M_er),
            "comb_e2e_plus_002_d7_pena": _circulant_profile_and_fft(M_comb),
        }
        out_mats[label] = info
        print(f"\n  [{label}]")
        for k in ("e2e", "peg_2hop", "pena_2hop", "d7_2hop_signed", "er_2hop_signed", "comb_e2e_plus_002_d7_pena"):
            d = info[k]
            print(
                f"    {k:26s} | k0={d['fft_real_modes_k0_to_k4']['k0']:+11.1f} k1={d['fft_real_modes_k0_to_k4']['k1']:+11.1f} "
                f"k2={d['fft_real_modes_k0_to_k4']['k2']:+11.1f} | eig={d['leading_eigval']:+11.1f} "
                f"p/t={d['peak_to_trough_ratio']:6.2f} pin={d['pinned_angle_deg']:5.1f}° (R={d['pinned_R']:.2f})",
                flush=True,
            )

    # ER subtype breakdown of the -123,998 ER -> EPG load & EPG -> ER -> EPG loop gain
    epg_set = set(epg_idx.tolist())
    er_types = sorted(set(nt[er_idx].tolist()))
    er_rows = []
    for et in er_types:
        et_ix = np.where(nt == et)[0]
        to_epg = float(A_raw[epg_idx, :][:, et_ix].sum())
        from_epg = float(A_raw[et_ix, :][:, epg_idx].sum())
        loop = float((A_raw[epg_idx, :][:, et_ix] @ A_raw[et_ix, :][:, epg_idx]).sum())
        if abs(to_epg) > 0 or abs(from_epg) > 0:
            er_rows.append({
                "type": et,
                "n": int(len(et_ix)),
                "from_epg_syn": round(from_epg, 1),
                "to_epg_syn": round(to_epg, 1),
                "epg_er_epg_loop_sum": round(loop, 1),
            })
    er_rows.sort(key=lambda r: abs(r["epg_er_epg_loop_sum"]), reverse=True)
    print("\n  [Top 12 ER subtypes by |EPG -> ER -> EPG| loop gain]:", flush=True)
    for r in er_rows[:12]:
        print(f"    {r['type']:12s} n={r['n']:2d} | EPG->ER={r['from_epg_syn']:+7.0f} ER->EPG={r['to_epg_syn']:+8.0f} loop={r['epg_er_epg_loop_sum']:+12.0f}", flush=True)

    save_json_finite({
        "audit": "audit_cx_compass_eigenmodes",
        "dataset": "malecns_v1.0_traced_only",
        "counts": {"EPG": int(len(epg_idx)), "PEG": int(len(peg_idx)), "PEN_a": int(len(pena_idx)), "Delta7": int(len(d7_idx)), "ER": int(len(er_idx))},
        "wedge_counts": wedge_counts,
        "wedge_coupling_analysis": out_mats,
        "top_15_er_subtypes": er_rows[:15],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\nSaved {OUT_JSON} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
