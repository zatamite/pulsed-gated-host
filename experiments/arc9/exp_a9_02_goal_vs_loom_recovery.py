"""Arc 9 Phase 2 (G_9_2): Closed-Loop MaleCNS Goal-vs-Threat Conflict & Post-Loom Recovery.

Full 164,587-neuron MaleCNS v1.0 Brain+VNC (min_w=1, NT_HYGIENE, Slowpoke SFA=0.5,
NoClamp, ZERO backprop, ZERO weight edits, ZERO DC subtraction).

4 packed arms x 16 flies (4 headings {60, 120, 240, 300}° x 4 reps) = B=64, 3.0 s (30 x 100 ms):
  - Goal_Only              : goal=0° throughout, raw DNa02(R-L) closed-loop steering
  - Goal_Plus_Loom_150     : goal=0° throughout + real LPLC2+LC4 (150 Hz) during t=1.0-1.5 s
  - Goal_Sugar_Plus_Loom   : goal=0° + LB3bc (150 Hz) throughout + loom during t=1.0-1.5 s (tracks Fdg & MN9!)
  - Loom_Only_Control      : FC2=0 + loom during t=1.0-1.5 s (escape baseline)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc6_5", "experiments/arc8"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_biophysics import CXBioParams, CXBiophysicalSimulator
from cx_utils import save_json_finite, von_mises_rates, welch_or_exact

OUT_JSON = REPO_ROOT / "results" / "arc9" / "exp_a9_02_goal_vs_loom_recovery.json"


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-per-heading", type=int, default=4)
    ap.add_argument("--k-turn", type=float, default=6.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[9.2] Loading MaleCNS v1.0 min_w=1 (NT_HYGIENE)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s3 = bp["section_3_8b_brain_vnc_mn_and_minw_bottlenecks"]["rosters_8b"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    d7 = mcl.ids_from_records(s2["Delta7"]["neurons"], id_to_idx)

    loom = np.sort(np.concatenate([
        mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
        mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
    ]))
    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")
    fdg = mcl.extract_by_type_mask(raw, lambda a: a["flywireType"].fillna("").astype(str).isin(["CB0038"]) | a["type"].fillna("").astype(str).isin(["GNG588"]))
    if len(fdg) == 0:
        fdg = mn9

    ro = {
        "PFL3_L": torch.tensor(cx_ang["pfl3_L_idx"], dtype=torch.int64, device=dev),
        "PFL3_R": torch.tensor(cx_ang["pfl3_R_idx"], dtype=torch.int64, device=dev),
        "DNa02_L": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "GF": torch.tensor(mcl.ids_from_records(s3["escape"]["DNp01_GF"], id_to_idx), dtype=torch.int64, device=dev),
        "TTMn": torch.tensor(mcl.ids_from_records(s3["escape"]["TTMn"], id_to_idx), dtype=torch.int64, device=dev),
        "MN9": torch.tensor(mn9, dtype=torch.int64, device=dev),
        "Fdg": torch.tensor(fdg, dtype=torch.int64, device=dev),
    }

    arms = ["Goal_Only", "Goal_Plus_Loom_150", "Goal_Sugar_Plus_Loom", "Loom_Only_Control"]
    starts = [60.0, 120.0, 240.0, 300.0]
    n_arm = len(starts) * args.reps_per_heading
    B = len(arms) * n_arm

    W_main, W_glucl, csr_meta = mcl.build_csr_from_raw(raw, w_syn=0.275, device=dev, split_d7_to_epg=True, delta7_idx=d7, epg_idx=cx_ang["epg_idx"])
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    sim = CXBiophysicalSimulator(n, B, W_main, W_glucl, cx_ang["epg_idx"], cx_ang["pfl3_all_idx"], bio, device=dev, seed=9201)

    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    loom_t = torch.tensor(loom, dtype=torch.int64, device=dev)
    sug_t = torch.tensor(sugar, dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t, loom_t, sug_t], dim=0)
    o_fc = len(epg_t)
    o_lm = o_fc + len(fc2_t)
    o_su = o_lm + len(loom_t)

    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    fc2_g0 = von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).astype(np.float32)

    headings = np.zeros(B, dtype=np.float64)
    arm_of = np.zeros(B, dtype=np.int64)
    for ai in range(len(arms)):
        for hi, hd in enumerate(starts):
            for ri in range(args.reps_per_heading):
                idx = ai * n_arm + hi * args.reps_per_heading + ri
                headings[idx] = hd
                arm_of[idx] = ai

    n_blk = 30  # 3.0 s total
    blk_ms = 100.0
    blk_s = blk_ms * 1e-3
    blk_steps = int(round(blk_ms / sim.params.dt))

    h_err = np.zeros((n_blk, B), dtype=np.float64)
    h_gf = np.zeros((n_blk, B), dtype=np.float64)
    h_ttmn = np.zeros((n_blk, B), dtype=np.float64)
    h_fdg = np.zeros((n_blk, B), dtype=np.float64)
    h_mn9 = np.zeros((n_blk, B), dtype=np.float64)

    sim.reset_cx()
    sim.rng.manual_seed(9201)
    print(f"[9.2] Running 4 arms x {n_arm} flies (B={B}), loom window t=1.0-1.5 s (blk 10..14)...", flush=True)

    for bi in range(n_blk):
        in_loom = 10 <= bi < 15
        r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
        for lane in range(B):
            am = arms[arm_of[lane]]
            r_mat[:o_fc, lane] = von_mises_rates(epg_rad, math.radians(headings[lane]), 80.0, kappa=3.0).astype(np.float32)
            if am != "Loom_Only_Control":
                r_mat[o_fc:o_lm, lane] = fc2_g0
            if in_loom and am != "Goal_Only":
                r_mat[o_lm:o_su, lane] = 150.0
            if am == "Goal_Sugar_Plus_Loom":
                r_mat[o_su:, lane] = 150.0
        rates = torch.from_numpy(r_mat).to(dev)

        cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
        for _ in range(blk_steps):
            spk = sim.step_cx(poi_all, rates)
            sf = spk.to(torch.float32)
            for k, t in ro.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))

        cpu = {k: (v / blk_s).cpu().numpy() for k, v in cnt.items()}
        dna2_rl = cpu["DNa02_R"] - cpu["DNa02_L"]
        h_err[bi] = np.abs(_wrap_deg(headings - 0.0))
        h_gf[bi] = cpu["GF"]
        h_ttmn[bi] = cpu["TTMn"]
        h_fdg[bi] = cpu["Fdg"]
        h_mn9[bi] = cpu["MN9"]

        for lane in range(B):
            if arms[arm_of[lane]] != "Loom_Only_Control":
                headings[lane] = (headings[lane] - args.k_turn * float(dna2_rl[lane]) * blk_s) % 360.0

    pre_sl, loom_sl, post_sl = slice(6, 10), slice(10, 15), slice(20, 30)
    arms_out: dict[str, Any] = {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        arms_out[am] = {
            "pre_err_deg": float(h_err[pre_sl, c0:c1].mean()),
            "loom_err_deg": float(h_err[loom_sl, c0:c1].mean()),
            "post_err_deg": float(h_err[post_sl, c0:c1].mean()),
            "post_err_trials": [float(x) for x in h_err[post_sl, c0:c1].mean(axis=0)],
            "loom_gf_hz": float(h_gf[loom_sl, c0:c1].mean()),
            "loom_gf_trials": [float(x) for x in h_gf[loom_sl, c0:c1].mean(axis=0)],
            "loom_ttmn_hz": float(h_ttmn[loom_sl, c0:c1].mean()),
            "loom_ttmn_trials": [float(x) for x in h_ttmn[loom_sl, c0:c1].mean(axis=0)],
            "post_ttmn_hz": float(h_ttmn[post_sl, c0:c1].mean()),
            "pre_fdg_hz": float(h_fdg[pre_sl, c0:c1].mean()),
            "loom_fdg_hz": float(h_fdg[loom_sl, c0:c1].mean()),
            "post_fdg_hz": float(h_fdg[post_sl, c0:c1].mean()),
            "pre_fdg_trials": [float(x) for x in h_fdg[pre_sl, c0:c1].mean(axis=0)],
            "loom_fdg_trials": [float(x) for x in h_fdg[loom_sl, c0:c1].mean(axis=0)],
            "pre_mn9_hz": float(h_mn9[pre_sl, c0:c1].mean()),
            "loom_mn9_hz": float(h_mn9[loom_sl, c0:c1].mean()),
            "post_mn9_hz": float(h_mn9[post_sl, c0:c1].mean()),
        }
        print(
            f"  {am:22s} | err pre/loom/post={arms_out[am]['pre_err_deg']:4.1f}/{arms_out[am]['loom_err_deg']:4.1f}/{arms_out[am]['post_err_deg']:4.1f}° "
            f"| loom GF={arms_out[am]['loom_gf_hz']:5.1f} TTMn={arms_out[am]['loom_ttmn_hz']:4.1f} "
            f"| Fdg pre/loom/post={arms_out[am]['pre_fdg_hz']:4.1f}/{arms_out[am]['loom_fdg_hz']:4.1f}/{arms_out[am]['post_fdg_hz']:4.1f}",
            flush=True,
        )

    gl = arms_out["Goal_Plus_Loom_150"]
    go = arms_out["Goal_Only"]
    gs = arms_out["Goal_Sugar_Plus_Loom"]
    stats_out = {
        "loom_gf_vs_goal_only": welch_or_exact(gl["loom_gf_trials"], go["loom_gf_trials"]),
        "loom_ttmn_vs_goal_only": welch_or_exact(gl["loom_ttmn_trials"], go["loom_ttmn_trials"]),
        "post_err_goal_loom_vs_goal_only": welch_or_exact(gl["post_err_trials"], go["post_err_trials"]),
        "sugar_fdg_loom_vs_pre": welch_or_exact(gs["loom_fdg_trials"], gs["pre_fdg_trials"]),
    }

    checks = {
        "loom_fires_gf_and_ttmn_p_lt_0_001": bool(gl["loom_gf_hz"] > 100.0 and gl["loom_ttmn_hz"] > 30.0 and stats_out["loom_ttmn_vs_goal_only"]["p"] < 0.001),
        "post_loom_ttmn_clears_lt_5hz": bool(gl["post_ttmn_hz"] < 5.0),
        "post_loom_goal_recovers_lt_45deg": bool(gl["post_err_deg"] < 45.0),
        "goal_sugar_loom_aborts_fdg_p_lt_0_001": bool(stats_out["sugar_fdg_loom_vs_pre"]["diff"] < -5.0 and stats_out["sugar_fdg_loom_vs_pre"]["p"] < 0.001),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 2 else "FAIL")

    out = {
        "schema_version": "exp_a9_02_v1",
        "dataset": "malecns_v1.0_traced_only",
        "csr_meta": csr_meta,
        "fdg_count": int(len(fdg)),
        "sugar_lb3bc_count": int(len(sugar)),
        "arms": arms_out,
        "stats": stats_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[9.2] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
