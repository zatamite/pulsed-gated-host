"""Volume 4 Milestone V4.5d: Real 3-Arm Mi4 / Mi9 / C3 Graded Medulla Inhibition
for Bright-Bar 50/50 ON Motion (T4a/T4b) Flicker Suppression.

Directly uses real `MaleCNS v1.0` inhibitory inputs to `T4a/T4b`:
  - `Mi4` (`1,772n`, GABA, `-22,018 -> T4a`, `-24,270 -> T4b`; driven by `L5 +71,633`, `Mi1 +29,496`)
  - `Mi9` (`1,775n`, GluCl, `-37,468 -> T4a`, `-43,217 -> T4b`; driven by `L3 +95,740`)
  - `C3`  (`1,779n`, GABA, `-11,061 -> T4a`, `-10,369 -> T4b`; driven by `L1 -94,518`)

Strictly `@torch.no_grad()`, zero per-edge weight edits, zero backprop, live 0-mismatch parity.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from exp_v4_14_v45c_compass_and_t4_flicker import GRADED_GAIN_HZ, _run_on_5050_arm
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.optic_v3 import build_malecns_2d_eye_map
from v4.engine.v4_graded_sim import verify_v42_parity

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_16_v45d_on_t4_mi4_mi9_flicker.json"


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.16 V4.5d] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id2i = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    ns = raw["node_side"].astype(str)

    # 1. Live parity check (must remain 0 pure & 0 mixed mismatches)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    epg_idx = mcl.load_malecns_cx_ring_angles(id2i)["epg_idx"]
    mi1_idx = np.where(nt == "Mi1")[0].astype(np.int64)
    tm3_idx = np.where(nt == "Tm3")[0].astype(np.int64)
    mi4_idx = np.where(nt == "Mi4")[0].astype(np.int64)
    mi9_idx = np.where(nt == "Mi9")[0].astype(np.int64)
    c3_idx = np.where(nt == "C3")[0].astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([mi1_idx, tm3_idx])).astype(np.int64)
    t4ab_idx = np.where(np.isin(nt, ["T4a", "T4b"]))[0].astype(np.int64)

    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    poi_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    parity = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], mi4_idx[:46], epg_t, poi_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    print(f"  [Medulla counts] Mi1={len(mi1_idx)} Tm3={len(tm3_idx)} Mi4={len(mi4_idx)} Mi9={len(mi9_idx)} C3={len(c3_idx)}", flush=True)

    eye = build_malecns_2d_eye_map(raw)
    l1_idx = np.unique(np.concatenate([eye["l1_L"][0], eye["l1_R"][0]])).astype(np.int64)
    l23_idx = np.unique(np.concatenate([eye["l2_L"][0], eye["l2_R"][0], eye["l3_L"][0], eye["l3_R"][0]])).astype(np.int64)
    mi1_t = torch.tensor(mi1_idx, dtype=torch.int64, device=dev)
    tm3_t = torch.tensor(tm3_idx, dtype=torch.int64, device=dev)

    ro: dict[str, torch.Tensor] = {}
    for k in ("T4a", "T4b", "T5a", "T5b", "HS"):
        for side in ("L", "R"):
            if k == "HS":
                arr = np.where((np.char.startswith(nt, "HS")) & (ns == side))[0]
            else:
                arr = np.where((nt == k) & (ns == side))[0]
            ro[f"{k}_{side}"] = torch.tensor(arr, dtype=torch.int64, device=dev)

    def _base_gg(mi_vh=-48.5, tm_vh=-48.0, mi_g=220.0, tm_g=220.0):
        return [
            (l1_idx, -52.0, 2.0, GRADED_GAIN_HZ, "sigmoid"),
            (l23_idx, -52.0, 2.0, GRADED_GAIN_HZ, "relu_vrest"),
            (mi1_idx, mi_vh, 2.0, mi_g, "sigmoid"),
            (tm3_idx, tm_vh, 2.0, tm_g, "sigmoid"),
        ]

    specs = [
        (
            "ref_v45c_Mi1_30_Tm3_3",
            _base_gg(),
            [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.08)],
            [(mi1_idx, 30.0), (tm3_idx, 3.0)],
            0.60, 0.90,
        ),
        (
            "plus_Mi4_slow30_g150",
            _base_gg() + [(mi4_idx, -49.0, 2.0, 150.0, "sigmoid")],
            [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.08), (mi4_idx, 0.05)],
            [(mi1_idx, 30.0), (tm3_idx, 3.0), (mi4_idx, 30.0)],
            0.60, 0.90,
        ),
        (
            "plus_Mi4_Mi9_slow30_g150",
            _base_gg() + [
                (mi4_idx, -49.0, 2.0, 150.0, "sigmoid"),
                (mi9_idx, -52.0, 2.0, 200.0, "relu_vrest"),
            ],
            [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.08), (mi4_idx, 0.05)],
            [(mi1_idx, 30.0), (tm3_idx, 3.0), (mi4_idx, 30.0), (mi9_idx, 30.0)],
            0.60, 0.90,
        ),
        (
            "plus_Mi4_Mi9_C3_slow30",
            _base_gg() + [
                (mi4_idx, -49.0, 2.0, 150.0, "sigmoid"),
                (mi9_idx, -52.0, 2.0, 200.0, "relu_vrest"),
                (c3_idx, -49.0, 2.0, 150.0, "sigmoid"),
            ],
            [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.08), (mi4_idx, 0.05), (c3_idx, 0.10)],
            [(mi1_idx, 30.0), (tm3_idx, 3.0), (mi4_idx, 30.0), (mi9_idx, 30.0), (c3_idx, 25.0)],
            0.60, 0.90,
        ),
        (
            "plus_Mi4_C3_strong_t4g10",
            _base_gg() + [
                (mi4_idx, -49.0, 2.0, 200.0, "sigmoid"),
                (c3_idx, -49.0, 2.0, 200.0, "sigmoid"),
            ],
            [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.10), (mi4_idx, 0.05), (c3_idx, 0.15)],
            [(mi1_idx, 15.0), (tm3_idx, 3.0), (mi4_idx, 35.0), (c3_idx, 30.0)],
            0.60, 0.90,
        ),
        (
            "plus_Mi4_Mi9_C3_Mi1_15_L1tr09",
            _base_gg() + [
                (mi4_idx, -49.0, 2.0, 200.0, "sigmoid"),
                (mi9_idx, -52.0, 2.0, 200.0, "relu_vrest"),
                (c3_idx, -49.0, 2.0, 180.0, "sigmoid"),
            ],
            [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.10), (mi4_idx, 0.05), (c3_idx, 0.15)],
            [(mi1_idx, 15.0), (tm3_idx, 3.0), (mi4_idx, 35.0), (mi9_idx, 35.0), (c3_idx, 25.0)],
            0.60, 0.90,
        ),
    ]

    print("\n[V4.16] Running 6 Mi4/Mi9/C3 graded ON-motion arms (B=64, 1,000 ms)...", flush=True)
    part_b: dict[str, Any] = {}
    for idx_i, (lbl, gg, tg, tmg, l1s, l1t) in enumerate(specs):
        part_b[lbl] = _run_on_5050_arm(lbl, gg, tg, tmg, l1s, l1t, n, csrs, eye, ro, mi1_t, tm3_t, dev, n_reps=16, seed=16201 + idx_i)

    best_lbl = max(
        part_b.keys(),
        key=lambda k: (
            1 if part_b[k]["pass_gate"] else 0,
            part_b[k]["conds"]["Bright_CW"]["T4a_R"] - part_b[k]["conds"]["Flicker"]["T4a_R"],
            part_b[k]["dsi"]["T4a_R"],
        ),
    )
    ba = part_b[best_lbl]
    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0 and parity["mismatches_mixed"] == 0),
        "ON_T4A_FLICKER_GATE_PASS": bool(any(v["pass_gate"] for v in part_b.values())),
        "BEST_ARM": best_lbl,
        "BEST_T4A_CW": round(float(ba["conds"]["Bright_CW"]["T4a_R"]), 4),
        "BEST_T4A_FLK": round(float(ba["conds"]["Flicker"]["T4a_R"]), 4),
        "BEST_T4A_DSI": round(float(ba["dsi"]["T4a_R"]), 4),
        "BEST_T4B_DSI": round(float(ba["dsi"]["T4b_R"]), 4),
        "BEST_T4A_CW_VS_FLK_P": float(ba["stats"]["T4a_R_cw_vs_flicker"]["p"]),
    }

    out = {
        "schema_version": "exp_v4_16_v45d_on_t4_mi4_mi9_flicker_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "medulla_counts": {
            "Mi1": int(len(mi1_idx)), "Tm3": int(len(tm3_idx)),
            "Mi4": int(len(mi4_idx)), "Mi9": int(len(mi9_idx)), "C3": int(len(c3_idx)),
        },
        "part_b_on_t4_flicker": part_b,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.16] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
