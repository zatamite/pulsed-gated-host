"""Volume 4 Milestone V4.5c-r2: Focused Pitch-Dark Compass Delta7 Gain/Threshold Sweep.

Directly targets the `V4.5c` (`exp_v4_14`) finding:
  - Setting `Delta7` sigmoid `v_half = -53.5 mV` (BELOW `v_rest = -52.0 mV`) dumped tonic
    inhibition at rest and squashed `EPG` to `1.3-5.4 Hz`.
  - Silencing `Delta7` at `g_tonic_e = 0.07` popped `EPG` to `32.8 Hz, R = 0.371`
    (`NoCue R = 0.207, p = 5.74e-7, pers = 3/32`).
  - Now sweeps `Delta7` `v_half` ABOVE rest (`-51.5` to `-49.5 mV`, `k = 1.5 mV`) with
    lower gain (`60-150 Hz`) and `g_tonic_e in {0.07, 0.085, 0.095}` so `Delta7` stays
    quiet at rest and fires bump-triggered lateral competition!

Strictly `@torch.no_grad()`, zero per-edge weight edits, zero backprop, live 0-mismatch parity.
"""

from __future__ import annotations

import json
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
from exp_v4_14_v45c_compass_and_t4_flicker import (
    JOB48_JSON,
    _run_dark_epg_arm,
    _scale_cx_receptor_homeostasis,
)
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v4.engine.v4_graded_sim import verify_v42_parity

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_15_v45c_compass_delta7_focus.json"


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.15 V4.5c-r2] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id2i = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)

    cx_ang = mcl.load_malecns_cx_ring_angles(id2i)
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)
    er_idx = np.where(np.char.startswith(nt, "ER"))[0].astype(np.int64)
    epg_idx = cx_ang["epg_idx"]

    # 1. Live parity check (must be 0 pure & 0 mixed mismatches)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    poi_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    parity = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], d7_idx, epg_t, poi_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    del csrs

    # 2. Receptor-class homeostasis (same exact transform as exp_v4_14, zero per-edge edits)
    raw_cx_h, cx_h_meta = _scale_cx_receptor_homeostasis(raw, epg_idx, pena_idx, alpha=1.0, lo=0.5, hi=2.0)
    csrs_slow_h = build_v2_csrs_from_raw(
        raw_cx_h, w_syn=0.275, device=dev,
        split_slow_pre_idx=pena_idx, split_slow_post_idx=epg_idx,
    )

    specs = [
        ("d7_vh-51.5_g60_t0.07_s100", -51.5, 1.5, 60.0, 0.07, 100.0),
        ("d7_vh-51.0_g80_t0.07_s100", -51.0, 1.5, 80.0, 0.07, 100.0),
        ("d7_vh-50.5_g100_t0.07_s100", -50.5, 1.5, 100.0, 0.07, 100.0),
        ("d7_vh-50.0_g120_t0.07_s100", -50.0, 1.5, 120.0, 0.07, 100.0),
        ("d7_vh-51.0_g60_t0.085_s100", -51.0, 1.5, 60.0, 0.085, 100.0),
        ("d7_vh-50.5_g100_t0.085_s150", -50.5, 1.5, 100.0, 0.085, 150.0),
        ("d7_vh-50.0_g120_t0.095_s150", -50.0, 1.5, 120.0, 0.095, 150.0),
        ("d7_vh-49.5_g150_t0.085_s150", -49.5, 1.5, 150.0, 0.085, 150.0),
    ]
    print("\n[V4.15] Sweeping 8 above-rest Delta7 operating points (B=64, 1,200 ms, bg=1.0 Hz)...", flush=True)
    arms: dict[str, Any] = {}
    for idx_i, (lbl, vh, km, dg, gt, ts) in enumerate(specs):
        arms[lbl] = _run_dark_epg_arm(
            lbl, vh, km, dg, gt, ts, None, n, csrs_slow_h, cx_ang,
            d7_idx, pena_idx, er_idx, dev, reps=4, seed=16101 + idx_i,
        )

    best_lbl = max(
        arms.keys(),
        key=lambda k: (
            1 if arms[k]["pass_gate"] else 0,
            arms[k]["cue"]["persistent_lanes"],
            arms[k]["cue"]["R_late_mean"] - arms[k]["nocue"]["R_late_mean"],
            -arms[k]["cue"]["err_late_deg_mean"],
        ),
    )
    be = arms[best_lbl]
    arms[f"abl_D7sil_{best_lbl}"] = _run_dark_epg_arm(
        f"abl_D7sil_{best_lbl}", be["v_half_mv"], be["k_mv"], be["d7_gain_hz"],
        be["g_tonic_e"], be["tau_slow_ms"], d7_idx, n, csrs_slow_h, cx_ang,
        d7_idx, pena_idx, er_idx, dev, reps=4, seed=16120,
    )

    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0 and parity["mismatches_mixed"] == 0),
        "DARK_COMPASS_PASS": bool(any(v["pass_gate"] for k, v in arms.items() if not k.startswith("abl_"))),
        "BEST_ARM": best_lbl,
        "BEST_PERSISTENT_LANES": int(be["cue"]["persistent_lanes"]),
        "BEST_R_LATE": round(float(be["cue"]["R_late_mean"]), 4),
        "BEST_ERR_DEG": round(float(be["cue"]["err_late_deg_mean"]), 2),
        "BEST_CUE_VS_NOCUE_P": float(be["R_late_cue_vs_nocue"]["p"]),
    }

    out = {
        "schema_version": "exp_v4_15_v45c_compass_delta7_focus_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "cx_receptor_homeostasis_meta": cx_h_meta,
        "part_a_dark_compass": arms,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.15] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
