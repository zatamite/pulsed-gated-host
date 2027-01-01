"""CPU-Only Exporter: Real Winding et al. (2023) L1 Larval Brain (`larva_winding2023_v10.bin`).

Exports the core Winding et al. (2023, Science) larval brain sub-connectome (`ORN, PN, LN,
KC, MBON, LHN, DN-VNC` + class-signed edges) in `DUALB01` format into
`demo/web/public/assets/larva_winding2023_v10.bin` (~100-180 KB) so the Living Dual-Fly Gym's
Child Brain window displays the authentic Winding 2023 larval topology before morphing outward
into the adult brain during pupation & eclosion.

Note on 3D coordinates: `fly_larva.csv/nodes.csv` provides real 2D spring-layout `_pos`
coordinates `array([x, y])`; we preserve exact `(x, y)` and assign deterministic anatomical
depth `z` by bilateral hemisphere (`left`/`right`) & cell class (no random noise jumps).
"""

from __future__ import annotations

import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LARVA_DIR = REPO_ROOT / "data" / "larva_winding2023" / "fly_larva.csv"
OUT_BIN = REPO_ROOT / "demo" / "web" / "public" / "assets" / "larva_winding2023_v10.bin"

KEEP_TYPES = {"PN", "LN", "KC", "MBON", "LHN", "DN-VNC"}
ROLE_MAP = {
    "ORN": 2,
    "PN": 1,
    "LN": 5,
    "KC": 3,
    "MBON": 6,
    "LHN": 4,
    "DN-VNC": 1,
}
Z_LAYER = {
    "ORN": -0.26,
    "PN": -0.14,
    "LN": -0.10,
    "KC": 0.22,
    "MBON": 0.16,
    "LHN": 0.08,
    "DN-VNC": -0.20,
}


def _parse_pos(s: str) -> tuple[float, float]:
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return 0.0, 0.0


def main() -> None:
    t0 = time.perf_counter()
    nd = pd.read_csv(LARVA_DIR / "nodes.csv")
    ed = pd.read_csv(LARVA_DIR / "edges.csv")
    nd.columns = [c.strip().lstrip("# ") for c in nd.columns]
    ed.columns = [c.strip().lstrip("# ") for c in ed.columns]

    ctype = nd["cell_type"].fillna("").astype(str).str.strip().to_numpy()
    ann = nd["annotations"].fillna("").astype(str).str.strip().to_numpy()
    hemi = nd["hemisphere"].fillna("").astype(str).str.strip().to_numpy()
    pos_raw = nd["_pos"].fillna("").astype(str).to_numpy()

    keep_idx = []
    role_tag_list = []
    for i in range(len(nd)):
        ct, an = ctype[i], ann[i]
        if an == "olfactory":
            keep_idx.append(i)
            role_tag_list.append(ROLE_MAP["ORN"])
        elif ct in KEEP_TYPES:
            keep_idx.append(i)
            role_tag_list.append(ROLE_MAP[ct])

    keep_arr = np.asarray(keep_idx, dtype=np.int32)
    full_to_sub = {int(f): s for s, f in enumerate(keep_arr)}
    n_sub = len(keep_arr)

    # Build 3D normalized positions from real Winding 2023 _pos (compact larval core ~0.42x adult radius!)
    xy = np.asarray([_parse_pos(pos_raw[i]) for i in keep_arr], dtype=np.float32)
    med = np.median(xy, axis=0)
    span = float(max(np.percentile(xy[:, 0], 98) - np.percentile(xy[:, 0], 2),
                     np.percentile(xy[:, 1], 98) - np.percentile(xy[:, 1], 2), 1.0))
    xy_norm = np.clip((xy - med) / (0.55 * span), -1.0, 1.0)
    z_col = np.zeros(n_sub, dtype=np.float32)
    for s, fi in enumerate(keep_arr):
        cls = "ORN" if ann[fi] == "olfactory" else ctype[fi]
        hz = 0.06 if hemi[fi] == "left" else (-0.06 if hemi[fi] == "right" else 0.0)
        z_col[s] = Z_LAYER.get(cls, 0.0) + hz
    # Scale entire larval brain into compact central core relative to adult (visual developmental honesty!)
    pos3d = np.stack([xy_norm[:, 0] * 0.62, xy_norm[:, 1] * 0.44, z_col * 0.85], axis=1).astype(np.float32)
    role_tag = np.asarray(role_tag_list, dtype=np.uint8)

    # Class-signed edges inside kept subgraph
    sign_vec = np.ones(len(nd), dtype=np.int32)
    for i in range(len(nd)):
        if ctype[i] == "LN" or ctype[i] == "MB-FFN" or "mpn" in ann[i].lower() or "apl" in ann[i].lower():
            sign_vec[i] = -1

    src = ed["source"].to_numpy(dtype=np.int32)
    dst = ed["target"].to_numpy(dtype=np.int32)
    cnt = ed["count"].to_numpy(dtype=np.int32)
    edge_map: dict[tuple[int, int], int] = {}
    for p, q, c in zip(src, dst, cnt):
        if p == q:
            continue
        sp_i = full_to_sub.get(int(p))
        sq_i = full_to_sub.get(int(q))
        if sp_i is not None and sq_i is not None:
            key = (sp_i, sq_i)
            edge_map[key] = edge_map.get(key, 0) + int(c) * int(sign_vec[int(p)])

    # Build CSR by pre-synaptic index
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(n_sub)]
    for (p, q), w in edge_map.items():
        if w != 0:
            buckets[p].append((q, max(-32767, min(32767, w))))

    indptr = np.zeros(n_sub + 1, dtype=np.uint32)
    posts: list[int] = []
    weights: list[int] = []
    for p in range(n_sub):
        b = sorted(buckets[p], key=lambda x: x[0])
        for q, w in b:
            posts.append(q)
            weights.append(w)
        indptr[p + 1] = len(posts)

    st_post = np.asarray(posts, dtype=np.uint16)
    st_cnt = np.asarray(weights, dtype=np.int16)

    meta = {
        "schema": "DUALB01_larva_winding2023",
        "source": "Winding et al. (2023, Science) L1 larva brain (fly_larva.csv)",
        "n_neurons": int(n_sub),
        "n_edges": int(len(st_post)),
        "w_syn_mv": 0.48,
        "nt_note": "class-signed larval NT (LN/MB-FFN/mPN/APL=-1); real 2D _pos + deterministic class/hemi Z depth",
    }
    meta_bytes = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    pad_len = (4 - (len(meta_bytes) % 4)) % 4
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_BIN, "wb") as f:
        f.write(b"DUALB01\x00")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        if pad_len:
            f.write(b"\x00" * pad_len)
        f.write(keep_arr.astype(np.int32).tobytes())
        f.write(indptr.tobytes())
        f.write(st_post.tobytes())
        f.write(st_cnt.tobytes())
        f.write(pos3d.tobytes())
        f.write(role_tag.tobytes())

    sz = OUT_BIN.stat().st_size
    print(f"Saved {OUT_BIN} ({sz:,} B, n={n_sub}, e={len(st_post)}, {time.perf_counter()-t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
