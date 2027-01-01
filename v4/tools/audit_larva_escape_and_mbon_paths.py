"""Pure-CPU Diagnostic: Winding et al. (2023) Larval Escape & Compartment MBON -> DN Pathways.

Zero GPU, zero CUDA, zero weight edits. Traces exact 1/2/3-hop class-signed connectivity in
`data/larva_winding2023/fly_larva.csv/{nodes,edges}.csv` for:
  1. Why `noci` (12 ascending) and `mechano-Ch` (12 ascending) recruited only `DN_VNC = 0.3 Hz`
     in `exp_v4_22` (lists top intermediate bridges & top targeted `DN-VNC` neurons).
  2. Whether the compartment-annotated `mbon_app` (24n) vs `mbon_av` (14n) populations that
     PASSED 3-factor STDP in `exp_v4_22b` converge onto distinct vs opposing `CN`, `pre-DN-VNC`,
     `DN-VNC`, and `DN-SEZ` motor pathways!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc6"))
from cx_utils import save_json_finite

LARVA_DIR = REPO_ROOT / "data" / "larva_winding2023" / "fly_larva.csv"
OUT_JSON = REPO_ROOT / "v4" / "results" / "audit_larva_escape_and_mbon_paths.json"

AV_PREFIXES = ("MBON-i1", "MBON-j1", "MBON-k1", "MBON-h1", "MBON-h2", "MBON-g1", "MBON-g2")
APP_PREFIXES = (
    "MBON-a1", "MBON-a2", "MBON-b1", "MBON-b2", "MBON-b3",
    "MBON-c1", "MBON-d1", "MBON-d2", "MBON-d3", "MBON-e1", "MBON-e2", "MBON-f1",
)


def _top_targets(vec: np.ndarray, idx_pool: np.ndarray, ctype: np.ndarray, ann: np.ndarray, k: int = 10) -> list[dict[str, Any]]:
    sub = vec[idx_pool]
    order = np.argsort(-np.abs(sub))[:k]
    rows = []
    for o in order:
        if abs(sub[o]) < 1e-6:
            continue
        gi = int(idx_pool[o])
        rows.append({
            "idx": gi,
            "cell_type": str(ctype[gi]),
            "ann": str(ann[gi]),
            "score": round(float(sub[o]), 1),
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    nd = pd.read_csv(LARVA_DIR / "nodes.csv")
    ed = pd.read_csv(LARVA_DIR / "edges.csv")
    nd.columns = [c.strip().lstrip("# ") for c in nd.columns]
    ed.columns = [c.strip().lstrip("# ") for c in ed.columns]
    n = len(nd)
    src = ed["source"].to_numpy(dtype=np.int32)
    dst = ed["target"].to_numpy(dtype=np.int32)
    cnt = ed["count"].to_numpy(dtype=np.float64)
    ctype = nd["cell_type"].fillna("").astype(str).str.strip().to_numpy()
    ann = nd["annotations"].fillna("").astype(str).str.strip().to_numpy()

    sign_vec = np.ones(n, dtype=np.float64)
    for i in range(n):
        ct, an = ctype[i], ann[i].lower()
        if ct == "LN" or ct == "MB-FFN" or "mpn" in an or "apl" in an:
            sign_vec[i] = -1.0
        elif ct == "MBIN":
            sign_vec[i] = 0.0

    keep = src != dst
    A = sp.csr_matrix((cnt[keep] * sign_vec[src[keep]], (dst[keep], src[keep])), shape=(n, n), dtype=np.float64)
    A.sum_duplicates()
    A_abs = sp.csr_matrix((cnt[keep], (dst[keep], src[keep])), shape=(n, n), dtype=np.float64)
    A_abs.sum_duplicates()

    groups = {
        "noci": np.array([i for i in range(n) if "noci" in ann[i].lower() and ctype[i] == "ascending"], dtype=np.int64),
        "mechano": np.array([i for i in range(n) if "mechano-ch" in ann[i].lower() and ctype[i] == "ascending"], dtype=np.int64),
        "noci_2nd": np.array([i for i in range(n) if "noci" in ann[i].lower() and ctype[i] == "PN-somato"], dtype=np.int64),
        "CN": np.where(ctype == "CN")[0].astype(np.int64),
        "pre_DN_VNC": np.where(ctype == "pre-DN-VNC")[0].astype(np.int64),
        "DN_VNC": np.where(ctype == "DN-VNC")[0].astype(np.int64),
        "DN_SEZ": np.where(ctype == "DN-SEZ")[0].astype(np.int64),
    }
    groups["noci_plus_mechano"] = np.unique(np.concatenate([groups["noci"], groups["mechano"]]))
    mbon = np.where(ctype == "MBON")[0].astype(np.int64)
    groups["mbon_av"] = np.array([int(i) for i in mbon if any(p in ann[i] for p in AV_PREFIXES)], dtype=np.int64)
    groups["mbon_app"] = np.array([int(i) for i in mbon if any(p in ann[i] for p in APP_PREFIXES)], dtype=np.int64)

    def trace(src_key: str) -> dict[str, Any]:
        ix = groups[src_key]
        v = np.zeros(n, dtype=np.float64); v[ix] = 1.0
        h1 = A @ v
        h2 = A @ h1
        h3 = A @ h2
        # Top direct 1-hop targets (bridges) across the whole brain
        all_pool = np.arange(n, dtype=np.int64)
        res: dict[str, Any] = {
            "n_src": int(len(ix)),
            "totals": {},
            "top_1hop_all": _top_targets(h1, all_pool, ctype, ann, 10),
            "top_1hop_DN_VNC": _top_targets(h1, groups["DN_VNC"], ctype, ann, 10),
            "top_2hop_DN_VNC": _top_targets(h2, groups["DN_VNC"], ctype, ann, 10),
            "top_2hop_pre_DN_VNC": _top_targets(h2, groups["pre_DN_VNC"], ctype, ann, 8),
        }
        for tk in ("CN", "pre_DN_VNC", "DN_VNC", "DN_SEZ"):
            tp = groups[tk]
            res["totals"][tk] = {
                "h1_sum": round(float(h1[tp].sum()), 1),
                "h1_n_hit": int(np.sum(np.abs(h1[tp]) > 0)),
                "h2_sum": round(float(h2[tp].sum()), 1),
                "h2_n_hit": int(np.sum(np.abs(h2[tp]) > 0)),
                "h3_sum": round(float(h3[tp].sum()), 1),
            }
        return res

    escape_audit = {k: trace(k) for k in ("noci", "mechano", "noci_plus_mechano", "noci_2nd")}
    mbon_audit = {k: trace(k) for k in ("mbon_app", "mbon_av")}

    # Cosine similarity of downstream 2-hop target vectors between mbon_app & mbon_av
    va = np.zeros(n); va[groups["mbon_app"]] = 1.0
    vv = np.zeros(n); vv[groups["mbon_av"]] = 1.0
    h2_app = A @ (A @ va)
    h2_av = A @ (A @ vv)
    mbon_cos = {}
    for tk in ("CN", "pre_DN_VNC", "DN_VNC", "DN_SEZ"):
        tp = groups[tk]
        x, y = h2_app[tp], h2_av[tp]
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        mbon_cos[tk] = round(float(np.dot(x, y) / denom), 4) if denom > 1e-9 else 0.0

    # Also measure raw 1-hop fraction of noci->pre-DN vs noci->DN (explains weak population DN_VNC avg!)
    print("[CPU Larva Audit] Escape Pathway Totals:")
    for k, d in escape_audit.items():
        t = d["totals"]
        print(f"  {k:18s} (n={d['n_src']:2d}) | h1->DN_VNC={t['DN_VNC']['h1_sum']:6.0f} ({t['DN_VNC']['h1_n_hit']:3d}/182) | h2->DN_VNC={t['DN_VNC']['h2_sum']:8.0f} ({t['DN_VNC']['h2_n_hit']:3d}/182) | h1->preDN={t['pre_DN_VNC']['h1_sum']:6.0f}")
    print("\n[CPU Larva Audit] Top 1-hop targets of `noci` (12 ascending):")
    for r in escape_audit["noci"]["top_1hop_all"][:8]:
        print(f"  {r['cell_type']:12s} | {r['ann']:40s} | syn={r['score']:+.0f}")
    print("\n[CPU Larva Audit] Top 2-hop DN-VNC targets of `noci`:")
    for r in escape_audit["noci"]["top_2hop_DN_VNC"][:8]:
        print(f"  idx={r['idx']:4d} | {r['ann']:40s} | h2={r['score']:+.0f}")
    print("\n[CPU Larva Audit] MBON app (24n) vs av (14n) downstream:")
    for k, d in mbon_audit.items():
        t = d["totals"]
        print(f"  {k:10s} | h1->CN={t['CN']['h1_sum']:6.0f} preDN={t['pre_DN_VNC']['h1_sum']:5.0f} DN_VNC={t['DN_VNC']['h1_sum']:5.0f} DN_SEZ={t['DN_SEZ']['h1_sum']:5.0f} | h2->DN_VNC={t['DN_VNC']['h2_sum']:8.0f}")
    print(f"  2-hop cosine(mbon_app, mbon_av): {mbon_cos}")

    save_json_finite({
        "audit": "audit_larva_escape_and_mbon_paths",
        "dataset": "Winding et al. (2023, Science) L1 larva brain (fly_larva.csv)",
        "escape_pathways": escape_audit,
        "mbon_compartment_pathways": mbon_audit,
        "mbon_app_vs_av_h2_cosine": mbon_cos,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\nSaved {OUT_JSON} in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
