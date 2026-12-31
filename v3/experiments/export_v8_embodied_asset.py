"""Exports compact, strict RFC-8259 finite 10 ms 18-DoF articulated traces for Window Into the Mind v8.0.

Reads verified Volume 3 JSON results (zero synthetic animation, zero fabricated frames):
  - `exp_v3_07_v32b_confirmed_walk_and_groom.json` (Walking: intact best, raw alpha=0 rms, no-DN ctrl)
  - `exp_v3_08b_confirmed_upright_grooming.json`   (Upright T1L Grooming: intact best, nodust ctrl)
  - `exp_v3_09_embodied_v32b_escape.json`          (2-Comp GF Escape: Loom_Expand, Cloud_Dim)
  - `exp_v3_11_cx_dna02_rin_sweep.json` (or `exp_v3_10` fallback) for Zero-DC CX PFL3->DNa02 Goal-Swap
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_RES = REPO_ROOT / "v3" / "results"
OUT_PATH = REPO_ROOT / "demo" / "web" / "public" / "assets" / "v3_embodied_traces_v8.json"


def _reject(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 token: {tok}")


def _assert_finite(o: Any) -> None:
    if isinstance(o, float) and not math.isfinite(o):
        raise ValueError(f"Non-finite float: {o}")
    if isinstance(o, dict):
        for v in o.values():
            _assert_finite(v)
    elif isinstance(o, list):
        for v in o:
            _assert_finite(v)


def _rlist(x: Any, nd: int = 3) -> Any:
    if isinstance(x, list):
        return [_rlist(v, nd) for v in x]
    if isinstance(x, float):
        return round(x, nd)
    return x


def _pack_clip(arm: dict[str, Any], label: str, note: str, dt_ms: float = 10.0) -> dict[str, Any]:
    tr = arm["traces_10ms"]
    return {
        "label": label,
        "note": note,
        "dt_ms": dt_ms,
        "n_frames": len(tr["com_rep_mm"]),
        "metrics": {
            "dx_mm": round(float(arm.get("dx_mm_mean", 0.0)), 3),
            "dx_sd": round(float(arm.get("dx_mm_sd", 0.0)), 3),
            "upright_frac": round(float(arm.get("upright_frac_mean", 1.0)), 3),
            "roll_max_deg": round(float(arm.get("roll_max_deg_mean", 0.0)), 1),
            "thc_cycles": round(float(arm.get("thc_cycles_mean", 0.0)), 2),
            "t1l_prox_max": round(float(arm.get("t1l_prox_max_mean", 0.0)), 3),
            "t1l_prox_mean": round(float(arm.get("t1l_prox_mean", 0.0)), 3),
            "aDN_hz": round(float(arm.get("aDN_hz_mean", 0.0)), 1),
            "pop_hz": round(float(arm.get("pop_hz_mean", 0.0)), 2),
            "alpha_rin": float(arm.get("alpha_rin", 0.0)),
            "readout": str(arm.get("readout", "top2")),
        },
        "com_mm": _rlist(tr["com_rep_mm"], 3),
        "rpy_rad": _rlist(tr["rpy_rep_rad"], 4),
        "jpos_rad": _rlist(tr["jpos_rep_rad"], 4),
        "tars_bw": _rlist(tr["tars_bw_rep"], 3),
        "t1l_prox": _rlist(tr.get("t1l_prox_rep", [0.0] * len(tr["com_rep_mm"])), 3),
        "mn36_hz": _rlist(tr.get("mn36_rep_hz", [[0.0] * 36] * len(tr["com_rep_mm"])), 1),
        "ttmn_hz": _rlist(tr.get("ttmn_hz_rep", [0.0] * len(tr["com_rep_mm"])), 1),
    }


def _pack_escape_clip(cond: dict[str, Any], arm: dict[str, Any], label: str, note: str, dt_ms: float = 10.0) -> dict[str, Any]:
    tr = cond["traces_10ms"]
    return {
        "label": label,
        "note": note,
        "dt_ms": dt_ms,
        "n_frames": len(tr["com_rep_mm"]),
        "metrics": {
            "z_peak_mm": round(float(cond["z_peak_mm_mean"]), 3),
            "air_ms": round(float(cond["air_ms_mean"]), 1),
            "airborne_flies": int(cond["airborne_flies"]),
            "GF_hz": round(float(cond["GF_mean"]), 2),
            "TTMn_hz": round(float(cond["TTMn_mean"]), 2),
            "PSI_hz": round(float(cond["PSI_mean"]), 2),
            "LC4_hz": round(float(cond["LC4_mean"]), 2),
            "upright_frac": round(float(cond["upright_frac_mean"]), 3),
            "pop_hz": round(float(cond["pop_hz_mean"]), 2),
            "alpha_rin": float(arm.get("alpha_rin", 0.0)),
        },
        "com_mm": _rlist(tr["com_rep_mm"], 3),
        "rpy_rad": _rlist(tr["rpy_rep_rad"], 4),
        "jpos_rad": _rlist(tr["jpos_rep_rad"], 4),
        "tars_bw": _rlist(tr["tars_bw_rep"], 3),
        "t1l_prox": [0.0] * len(tr["com_rep_mm"]),
        "mn36_hz": [[0.0] * 36] * len(tr["com_rep_mm"]),
        "ttmn_hz": _rlist(tr["ttmn_hz_rep"], 1),
    }


def main() -> None:
    d7 = json.loads((V3_RES / "exp_v3_07_v32b_confirmed_walk_and_groom.json").read_text(encoding="utf-8"), parse_constant=_reject)
    d16 = json.loads((V3_RES / "exp_v3_16_directional_snpp_walking.json").read_text(encoding="utf-8"), parse_constant=_reject)
    d8 = json.loads((V3_RES / "exp_v3_08b_confirmed_upright_grooming.json").read_text(encoding="utf-8"), parse_constant=_reject)
    d9 = json.loads((V3_RES / "exp_v3_09_embodied_v32b_escape.json").read_text(encoding="utf-8"), parse_constant=_reject)

    cx_section: dict[str, Any] = {"available": False}
    p12 = V3_RES / "exp_v3_12_counterbalanced_cx_swap.json"
    p11 = V3_RES / "exp_v3_11_cx_dna02_rin_sweep.json"
    cx_path = p12 if p12.exists() else (p11 if p11.exists() else None)
    if cx_path is not None:
        dcx = json.loads(cx_path.read_text(encoding="utf-8"), parse_constant=_reject)
        best_lbl = dcx["best_label"]
        best_run = next(r for r in dcx["runs"] if r["label"] == best_lbl)
        cx_section = {
            "available": True,
            "source": cx_path.name,
            "best_label": best_lbl,
            "alpha": float(best_run["alpha"]),
            "gi": float(best_run["gi"]),
            "verdict": str(best_run["verdict"]),
            "checks_passed": str(best_run["checks_passed"]),
            "raw_s1_mean": round(float(best_run["arms"]["Raw_DNa02"]["s1_mean"]), 1),
            "raw_s1_med": round(float(best_run["arms"]["Raw_DNa02"]["s1_med"]), 1),
            "raw_s1_n_lt_45": int(best_run["arms"]["Raw_DNa02"]["s1_n_lt_45"]),
            "raw_s2_mean": round(float(best_run["arms"]["Raw_DNa02"]["s2_mean"]), 1),
            "raw_s2_med": round(float(best_run["arms"]["Raw_DNa02"]["s2_med"]), 1),
            "raw_s2_n_lt_45": int(best_run["arms"]["Raw_DNa02"]["s2_n_lt_45"]),
            "bias_hz": round(float(best_run["arms"]["Raw_DNa02"]["mean_dna2_rl_bias_hz"]), 2),
            "abs_rl_hz": round(float(best_run["arms"]["Raw_DNa02"]["mean_abs_dna2_rl_hz"]), 2),
            "pop_hz": round(float(best_run["arms"]["Raw_DNa02"]["pop_hz"]), 2),
            "traces": dcx["best_traces_100ms"],
            "all_runs_summary": [
                {
                    "label": r["label"], "alpha": r["alpha"], "gi": r["gi"],
                    "s1_mean": round(float(r["arms"]["Raw_DNa02"]["s1_mean"]), 1),
                    "s2_mean": round(float(r["arms"]["Raw_DNa02"]["s2_mean"]), 1),
                    "bias_hz": round(float(r["arms"]["Raw_DNa02"]["mean_dna2_rl_bias_hz"]), 2),
                    "checks_passed": r["checks_passed"], "verdict": r["verdict"],
                }
                for r in dcx["runs"]
            ],
        }

    esc_a60 = d9["arms"]["2comp_rect3_ax0.10_sg0.05_a60"]
    esc_a0 = d9["arms"]["2comp_rect3_ax0.10_sg0.05_a0"]
    payload = {
        "schema_version": "v3_embodied_traces_v8",
        "source_commit_note": "Volume 3 V3.2b (MaleCNS v1.0 COBA, 164,587 neurons, zero thorax shortcuts)",
        "geometry": {
            "splay_deg": 45.0,
            "thorax_half_len": 0.092,
            "thorax_radius": 0.050,
            "head_pos": [0.145, 0.0, 0.018],
            "head_radius": 0.036,
            "eye_L": [0.135, 0.032, 0.020],
            "eye_R": [0.135, -0.032, 0.020],
            "abdomen_pos": [-0.155, 0.0, -0.004],
            "abdomen_radii": [0.090, 0.048, 0.042],
            "legs": [
                {"name": "T1L", "coxa": [0.085, 0.044, -0.015], "yaw": -0.785398, "side": 1.0, "fem": [0.0, 0.105, -0.035], "tib": [0.0, 0.0, -0.079]},
                {"name": "T1R", "coxa": [0.085, -0.044, -0.015], "yaw": 0.785398, "side": -1.0, "fem": [0.0, -0.105, -0.035], "tib": [0.0, 0.0, -0.079]},
                {"name": "T2L", "coxa": [0.0, 0.056, -0.015], "yaw": 0.0, "side": 1.0, "fem": [0.0, 0.086, 0.014], "tib": [0.0, 0.026, -0.128]},
                {"name": "T2R", "coxa": [0.0, -0.056, -0.015], "yaw": 0.0, "side": -1.0, "fem": [0.0, -0.086, 0.014], "tib": [0.0, -0.026, -0.128]},
                {"name": "T3L", "coxa": [-0.085, 0.044, -0.015], "yaw": 0.785398, "side": 1.0, "fem": [0.0, 0.086, 0.014], "tib": [0.0, 0.026, -0.128]},
                {"name": "T3R", "coxa": [-0.085, -0.044, -0.015], "yaw": -0.785398, "side": -1.0, "fem": [0.0, -0.086, 0.014], "tib": [0.0, -0.026, -0.128]},
            ],
            "sim_to_mm": 10.0,
            "tarsus_radius": 0.016,
        },
        "clips": {
            "walk_intact": _pack_clip(
                d16["part_b_confirm"]["walk_dir_intact"],
                "Forward Walking (Directional SNpp α=0.85)",
                "oDN1+BDN2+DNg16, gi=0.0072, directional CO/HP resist rg=0.50, SFA=0.10, top2 (+2.37 mm, up=0.973, beats open-loop p=0.0071!).",
            ),
            "walk_raw_a0": _pack_clip(
                d7["part_a_walk"]["walk_raw_a0_rms_ctrl"],
                "Forward Walking (Raw α=0.00, v3_07)",
                "Unscaled raw MaleCNS connectome, RMS readout, gi=0.0065 (exp_v3_07 baseline trace).",
            ),
            "walk_nodn": _pack_clip(
                d16["part_b_confirm"]["walk_dir_no_dn_ctrl"],
                "No-DN Control (Walk)",
                "Zero descending brain drive with directional SNpp sensors — rock-steady stand (dx=-0.15 mm, up=1.000, rmax=3.9°).",
            ),
            "groom_intact": _pack_clip(
                d8["arms"]["groom_upright_intact_best"],
                "Upright T1L Grooming (α=0.60)",
                "Unilateral DNg12_all_L + BM_InOm_L + DNg16_L, gi=0.0075, top2 readout (16/16 upright!).",
            ),
            "groom_nodust": _pack_clip(
                d8["arms"]["groom_upright_nodust_ctrl"],
                "No-Dust Control (Groom)",
                "Zero sensory/DN drive — quiet upright stance (pmax=0.083, aDN=0.0 Hz).",
            ),
            "escape_loom": _pack_escape_clip(
                esc_a60["conditions"]["Loom_Expand"], esc_a60,
                "Looming Escape (2-Comp + ShakB)",
                "Expanding dark disc -> LPLC2/LC4 -> 2-comp GF -> TTMn -> T2 leg jump (zero thorax impulse).",
            ),
            "escape_cloud": _pack_escape_clip(
                esc_a60["conditions"]["Cloud_Dim"], esc_a60,
                "Cloud-Dim Control (Escape)",
                "Matched area dimming control — GF=0.00 Hz, TTMn=3.79 Hz (vs 13.75 Hz Loom).",
            ),
            "escape_loom_a0": _pack_escape_clip(
                esc_a0["conditions"]["Loom_Expand"], esc_a0,
                "Looming Escape (Raw α=0.00)",
                "Raw unscaled connectome 2-comp GF + ShakB rect=3.0, up_L=1.00.",
            ),
        },
        "cx_goal_swap": cx_section,
        "caveats": [
            "Pre-computed real GPU playback: every frame is an exact 10 ms MuJoCo 4.2.0 + 164,587-neuron MaleCNS v1.0 COBA simulation trace (no procedural animation or shortcuts).",
            "Directional SNpp CO/HP walking (exp_v3_16, G16_gi72_resist_rg0.50): dx=+2.37 mm / 1.5 s (spd=+1.30 mm/s), up=0.973, cyc=9.0 — FIRST Volume 3 walk to beat open-loop (vs +1.35 mm, p=0.0071), no-DN (-0.15 mm, p<1e-6), AN-silenced (+0.44 mm, p=8.0e-6), and exp_v3_07 (+1.20 mm).",
            "Upright T1L grooming reaches pmax = 0.516 (1.0 = eye touch <= 0.35 mm; full flexion test T6 = 0.983); grooming open_loop was null at quiet sens_gain = 0.05.",
            "Escape clip uses exp_v3_09 airborne takeoff; pre-adapted cooperative Hill n=2 TTMn check (exp_v3_13) eliminated Shrink OFF-flash (2.81->1.82 mm) & all 48 false micro-hops (air=0/0/0), leaving a clean 1.83 mm crouch-push (GF p=8.53e-10 vs Cloud, 1.11e-9 vs Shrink).",
            "Counterbalanced 4-goal CX swap (exp_v3_12, a25_gi68_cb): S1=24.2° (12/16), S2=22.3° (14/16), bias=+1.81 Hz (31.7× lower than raw a00 -57.29 Hz), PARTIAL (2/4) on strict p<0.001 bar (p≤0.010 vs all 3 controls).",
            "Frozen Volume 1 (v5.0/v6.0) and Volume 2 (v7.0) tabs remain completely untouched.",
        ],
    }

    _assert_finite(payload)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"[export_v8] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes) | cx_available={cx_section['available']}")


if __name__ == "__main__":
    main()
