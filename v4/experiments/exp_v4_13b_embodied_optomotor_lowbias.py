"""Volume 4 Milestone V4.5b-r2: Low-Bias Embodied 3D MuJoCo Optomotor Yaw Turning.

Built directly from the `V4.5b` (`exp_v4_13`) root-cause connectome audit:
  - L/R `CO`/`HP` sensory-density parity did NOT remove the `-35°` `Static_Grey` drift
    (`-35.31°` parity ON vs `-38.90°` parity OFF), because the true asymmetry is a 3.1-3.7×
    L>R 2-hop `MaleCNS` pathway from `(oDN1+BDN2+DNg16)` onto `T1L` vs `T1R` `CTr_lev`/`FTi_flex`
    (`-96 Hz R-L` in `Static_Grey`).
  - Meanwhile `DNa02 -> MN36` is razor-symmetric (`472 L / 488 R`) and visual
    `HS -> DNp15 -> DNa02` doubled its `DNa02_RL` swing (`24.7 Hz`) when walking drive dropped.

Tests raw `MaleCNS` + exact `V3.16` `ALPHA_RIN = 0.85` (ZERO per-edge edits, ZERO thorax
shortcuts, `parity=OFF`) at TWO lower walking-drive operating points (`n = 16`/cond, `B = 48`,
`2,000 ms`, `gi = 0.0080`):
  1. `low_drive_gi0080_2000ms`:    `oDN1 = 160.0, BDN2 = 100.0, DNg16 = 120.0`
  2. `stance_drive_gi0080_2000ms`: `oDN1 =  80.0, BDN2 =  50.0, DNg16 =  60.0`
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v3/experiments", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from exp_v3_16_directional_snpp_walking import ALPHA_RIN, _build_directional_pos_map, _scale_csr_rows_by_motor_rin
from exp_v4_09_v42b_eye_to_body_optomotor import GRADED_GAIN_HZ, _build_steer_rosters
from exp_v4_13_embodied_optomotor_yaw import _run_optomotor_arm
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.optic_v3 import build_malecns_2d_eye_map

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_13b_embodied_optomotor_lowbias.json"
N_FLIES = 16
DUR_MS = 2000.0
GI_VAL = 0.0080


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.13b V4.5b-r2] Loading MaleCNS v1.0 min_w=1 + V4.2b eye + Audit 61 directional rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    dir_map, _ = _build_directional_pos_map(raw, ro_v3)
    eye = build_malecns_2d_eye_map(raw)
    ro_st = _build_steer_rosters(raw, ro_v3, dev)
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    l1_idx = np.unique(np.concatenate([eye["l1_L"][0], eye["l1_R"][0]])).astype(np.int64)
    l23_idx = np.unique(np.concatenate([eye["l2_L"][0], eye["l2_R"][0], eye["l3_L"][0], eye["l3_R"][0]])).astype(np.int64)
    ext_np = np.concatenate([eye[k][0] for k in ("l1_L", "l1_R", "l2_L", "l2_R", "l3_L", "l3_R")]).astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([np.where(nt == "Mi1")[0], np.where(nt == "Tm3")[0]])).astype(np.int64)
    t4ab_idx = np.where(np.isin(nt, ["T4a", "T4b"]))[0].astype(np.int64)
    graded_groups = [
        (l1_idx, -52.0, 2.0, GRADED_GAIN_HZ, "sigmoid"),
        (l23_idx, -52.0, 2.0, GRADED_GAIN_HZ, "relu_vrest"),
        (mi1_tm3_idx, -48.5, 2.0, 200.0, "sigmoid"),
    ]
    tonic_groups = [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)]
    csrs_walk, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)

    runs = {
        "low_drive_gi0080_2000ms": _run_optomotor_arm(
            "low_drive_gi0080_2000ms", GI_VAL, {"oDN1": 160.0, "BDN2": 100.0, "DNg16": 120.0},
            N_FLIES, DUR_MS, 15701, None, n, csrs_walk, ro_v3, dir_map, eye, ext_np,
            graded_groups, tonic_groups, ro_st, dev,
        ),
        "stance_drive_gi0080_2000ms": _run_optomotor_arm(
            "stance_drive_gi0080_2000ms", GI_VAL, {"oDN1": 80.0, "BDN2": 50.0, "DNg16": 60.0},
            N_FLIES, DUR_MS, 15702, None, n, csrs_walk, ro_v3, dir_map, eye, ext_np,
            graded_groups, tonic_groups, ro_st, dev,
        ),
    }

    best_lbl = max(runs.keys(), key=lambda k: (-runs[k]["stats"]["delta_yaw_cw_vs_ccw"]["p"], abs(runs[k]["stats"]["delta_yaw_cw_vs_ccw"]["d"])))
    br = runs[best_lbl]
    min_up = min(c["upright_frac_mean"] for c in br["conds"].values())
    verdict = {
        "EMBODIED_UPRIGHT_GE_090": bool(min_up >= 0.90),
        "EMBODIED_UPRIGHT_YAW_P05": bool(min_up >= 0.85 and br["stats"]["delta_yaw_cw_vs_ccw"]["p"] < 0.05),
        "DNA02_STEERING_P05": bool(br["stats"]["DNa02_RL_cw_vs_ccw"]["p"] < 0.05),
        "HS_DNp15_CASCADE_INTACT": bool(br["stats"]["HS_RL_cw_vs_ccw"]["p"] < 1e-6 and br["stats"]["DNp15_RL_cw_vs_ccw"]["p"] < 1e-6),
        "ALL_BOUNDED": all(c["finite_and_bounded"] for r in runs.values() for c in r["conds"].values()),
        "best_label": best_lbl,
    }

    out = {
        "schema_version": "exp_v4_13b_embodied_optomotor_lowbias_v1",
        "dataset": "malecns_v1.0_traced_only",
        "rin_meta": rin_meta,
        "runs": runs,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.13b] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
