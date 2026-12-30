"""Arc 9.5 Test 1 (G_9_1c): Closed-Loop MaleCNS v1.0 0° -> 180° Goal-Swap at min_w=5.

Exact apples-to-apples clone of exp_a9_01b_closed_loop_k15.py with ONLY min_w=1 -> min_w=5
changed (6,113,774 nonzero NT_HYGIENE edges; coarse-riverbed pruning test).
Same K_TURN=15.0 deg/s/Hz, block_ms=100.0, stage_blocks=15, 5 arms x 16 flies (B=80),
CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0,
clamp_exr6_5=False), seed=9102. ZERO backprop, ZERO weight edits, ZERO DC subtraction.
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

OUT_JSON = REPO_ROOT / "results" / "arc9" / "exp_a9_01c_closed_loop_mw5.json"
K_TURN_DPS_PER_HZ = 15.0


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _iqr(arr: np.ndarray) -> float:
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(q75 - q25)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-per-heading", type=int, default=2)
    ap.add_argument("--k-turn", type=float, default=K_TURN_DPS_PER_HZ)
    ap.add_argument("--block-ms", type=float, default=100.0)
    ap.add_argument("--stage-blocks", type=int, default=15)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[9.1c] Loading MaleCNS v1.0 min_w=5 (NT_HYGIENE, K_TURN={args.k_turn})...", flush=True)
    raw = mcl.load_malecns_raw(min_w=5)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    d7 = mcl.ids_from_records(s2["Delta7"]["neurons"], id_to_idx)
    legs = mcl.extract_8b_leg_mn_groups(raw)
    nside = raw["node_side"]

    def _dna(tname: str, side: str) -> torch.Tensor:
        arr = mcl.extract_by_type_mask(
            raw,
            lambda a: (a["type"].fillna("").astype(str) == tname)
            & (a["somaSide"].fillna("").astype(str).str.upper().str.startswith(side)),
        )
        return torch.tensor(arr, dtype=torch.int64, device=dev)

    ro = {
        "PFL3_L": torch.tensor(cx_ang["pfl3_L_idx"], dtype=torch.int64, device=dev),
        "PFL3_R": torch.tensor(cx_ang["pfl3_R_idx"], dtype=torch.int64, device=dev),
        "DNa01_L": _dna("DNa01", "L"), "DNa01_R": _dna("DNa01", "R"),
        "DNa02_L": _dna("DNa02", "L"), "DNa02_R": _dna("DNa02", "R"),
        "DNa03_L": _dna("DNa03", "L"), "DNa03_R": _dna("DNa03", "R"),
        "T1_L": torch.tensor(legs["T1_leg"][nside[legs["T1_leg"]] == "L"], dtype=torch.int64, device=dev),
        "T1_R": torch.tensor(legs["T1_leg"][nside[legs["T1_leg"]] == "R"], dtype=torch.int64, device=dev),
    }

    arms = ["Raw_DNa02", "Raw_DNa_Ens", "FC2_UNIFORM", "FC2_SHUF", "Open_Loop"]
    start_headings = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_arm = len(start_headings) * args.reps_per_heading
    B = len(arms) * n_arm

    W_main, W_glucl, csr_meta = mcl.build_csr_from_raw(
        raw, w_syn=0.275, device=dev, split_d7_to_epg=True, delta7_idx=d7, epg_idx=cx_ang["epg_idx"]
    )
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    sim = CXBiophysicalSimulator(n, B, W_main, W_glucl, cx_ang["epg_idx"], cx_ang["pfl3_all_idx"], bio, device=dev, seed=9102)

    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t], dim=0)
    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    rng_shuf = np.random.default_rng(777)
    fc2_rad_shuf = rng_shuf.permutation(fc2_rad)
    fc2_unif_hz = float(von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).mean())

    headings = np.zeros(B, dtype=np.float64)
    arm_of = np.zeros(B, dtype=np.int64)
    for ai in range(len(arms)):
        for hi, hd in enumerate(start_headings):
            for ri in range(args.reps_per_heading):
                idx = ai * n_arm + hi * args.reps_per_heading + ri
                headings[idx] = hd
                arm_of[idx] = ai

    n_blk_s = int(args.stage_blocks)
    n_blk_tot = 2 * n_blk_s
    blk_ms = float(args.block_ms)
    blk_s = blk_ms * 1e-3
    blk_steps = int(round(blk_ms / sim.params.dt))

    hist_err = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_heading = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_dna2 = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_ens = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_t1_lr = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_pfl3 = np.zeros((n_blk_tot, B), dtype=np.float64)

    sim.reset_cx()
    sim.rng.manual_seed(9102)
    print(f"[9.1c] Running {len(arms)} arms x {n_arm} flies (B={B}), {n_blk_tot} blocks x {blk_ms:.0f} ms...", flush=True)

    for bi in range(n_blk_tot):
        goal_deg = 0.0 if bi < n_blk_s else 180.0
        goal_rad = math.radians(goal_deg)

        r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
        for lane in range(B):
            r_mat[: len(epg_t), lane] = von_mises_rates(epg_rad, math.radians(headings[lane]), 80.0, kappa=3.0).astype(np.float32)
            am = arms[arm_of[lane]]
            if am == "FC2_UNIFORM":
                r_mat[len(epg_t) :, lane] = fc2_unif_hz
            elif am == "FC2_SHUF":
                r_mat[len(epg_t) :, lane] = von_mises_rates(fc2_rad_shuf, goal_rad, 220.0, kappa=3.0).astype(np.float32)
            else:
                r_mat[len(epg_t) :, lane] = von_mises_rates(fc2_rad, goal_rad, 220.0, kappa=3.0).astype(np.float32)
        rates = torch.from_numpy(r_mat).to(dev)

        cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
        for _ in range(blk_steps):
            spk = sim.step_cx(poi_all, rates)
            sf = spk.to(torch.float32)
            for k, t in ro.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))

        cpu = {k: (v / blk_s).cpu().numpy() for k, v in cnt.items()}
        pfl3_rl = cpu["PFL3_R"] - cpu["PFL3_L"]
        d1_rl = cpu["DNa01_R"] - cpu["DNa01_L"]
        d2_rl = cpu["DNa02_R"] - cpu["DNa02_L"]
        d3_rl = cpu["DNa03_R"] - cpu["DNa03_L"]
        ens_rl = (d1_rl + d2_rl + d3_rl) / 3.0
        t1_lr = cpu["T1_L"] - cpu["T1_R"]

        hist_heading[bi] = headings.copy()
        hist_err[bi] = np.abs(_wrap_deg(headings - goal_deg))
        hist_pfl3[bi] = pfl3_rl
        hist_dna2[bi] = d2_rl
        hist_ens[bi] = ens_rl
        hist_t1_lr[bi] = t1_lr

        for lane in range(B):
            am = arms[arm_of[lane]]
            if am == "Open_Loop":
                continue
            elif am == "Raw_DNa_Ens":
                sig = float(ens_rl[lane])
            else:
                sig = float(d2_rl[lane])
            headings[lane] = (headings[lane] - args.k_turn * sig * blk_s) % 360.0

        if (bi + 1) in (n_blk_s // 2, n_blk_s, n_blk_s + n_blk_s // 2, n_blk_tot):
            s = " | ".join(
                f"{am}:{hist_err[bi, ai*n_arm:(ai+1)*n_arm].mean():4.1f}°"
                for ai, am in enumerate(arms)
            )
            print(f"  blk {bi+1:2d}/{n_blk_tot} (goal={int(goal_deg):3d}°): {s}", flush=True)

    s1_sl = slice(n_blk_s - 5, n_blk_s)
    s2_sl = slice(n_blk_tot - 5, n_blk_tot)

    summary: dict[str, Any] = {}
    s1_err_by_arm, s2_err_by_arm = {}, {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        e1 = hist_err[s1_sl, c0:c1].mean(axis=0)
        e2 = hist_err[s2_sl, c0:c1].mean(axis=0)
        c1_cos = np.cos(np.deg2rad(hist_err[s1_sl, c0:c1])).mean(axis=0)
        c2_cos = np.cos(np.deg2rad(hist_err[s2_sl, c0:c1])).mean(axis=0)
        s1_err_by_arm[am] = e1
        s2_err_by_arm[am] = e2
        s1_signed = _wrap_deg(hist_heading[s1_sl, c0:c1] - 0.0).mean(axis=0)
        s2_signed = _wrap_deg(hist_heading[s2_sl, c0:c1] - 180.0).mean(axis=0)
        summary[am] = {
            "s1_goal0_abs_err_deg_mean": float(e1.mean()),
            "s1_goal0_abs_err_deg_sd": float(e1.std(ddof=1)),
            "s1_goal0_abs_err_deg_median": float(np.median(e1)),
            "s1_goal0_abs_err_deg_iqr": _iqr(e1),
            "s1_n_lt_45": int((e1 < 45.0).sum()),
            "s1_goal0_signed_err_mean": float(s1_signed.mean()),
            "s1_goal0_cos_mean": float(c1_cos.mean()),
            "s1_trials_abs_err": [float(x) for x in e1],
            "s2_goal180_abs_err_deg_mean": float(e2.mean()),
            "s2_goal180_abs_err_deg_sd": float(e2.std(ddof=1)),
            "s2_goal180_abs_err_deg_median": float(np.median(e2)),
            "s2_goal180_abs_err_deg_iqr": _iqr(e2),
            "s2_n_lt_45": int((e2 < 45.0).sum()),
            "s2_goal180_signed_err_mean": float(s2_signed.mean()),
            "s2_goal180_cos_mean": float(c2_cos.mean()),
            "s2_trials_abs_err": [float(x) for x in e2],
            "mean_abs_t1_lr_hz": float(np.abs(hist_t1_lr[:, c0:c1]).mean()),
            "mean_abs_dna2_rl_hz": float(np.abs(hist_dna2[:, c0:c1]).mean()),
            "mean_raw_dna2_rl_hz_steady_s1": float(hist_dna2[s1_sl, c0:c1].mean()),
            "mean_raw_dna2_rl_hz_steady_s2": float(hist_dna2[s2_sl, c0:c1].mean()),
        }
        print(
            f"  FINAL {am:12s} | S1(0°) mean={e1.mean():5.1f}° med={np.median(e1):4.1f}° ({int((e1<45).sum())}/16<45, signed={s1_signed.mean():+5.1f}°, cos={c1_cos.mean():+.3f}) "
            f"| S2(180°) mean={e2.mean():5.1f}° med={np.median(e2):4.1f}° ({int((e2<45).sum())}/16<45, signed={s2_signed.mean():+5.1f}°, cos={c2_cos.mean():+.3f})",
            flush=True,
        )

    stats_out = {
        "s1_dna02_vs_unif": welch_or_exact(s1_err_by_arm["Raw_DNa02"], s1_err_by_arm["FC2_UNIFORM"]),
        "s1_dna02_vs_shuf": welch_or_exact(s1_err_by_arm["Raw_DNa02"], s1_err_by_arm["FC2_SHUF"]),
        "s1_dna02_vs_open": welch_or_exact(s1_err_by_arm["Raw_DNa02"], s1_err_by_arm["Open_Loop"]),
        "s2_dna02_vs_unif": welch_or_exact(s2_err_by_arm["Raw_DNa02"], s2_err_by_arm["FC2_UNIFORM"]),
        "s2_dna02_vs_shuf": welch_or_exact(s2_err_by_arm["Raw_DNa02"], s2_err_by_arm["FC2_SHUF"]),
        "s2_dna02_vs_open": welch_or_exact(s2_err_by_arm["Raw_DNa02"], s2_err_by_arm["Open_Loop"]),
        "s1_ens_vs_dna02": welch_or_exact(s1_err_by_arm["Raw_DNa_Ens"], s1_err_by_arm["Raw_DNa02"]),
        "s2_ens_vs_dna02": welch_or_exact(s2_err_by_arm["Raw_DNa_Ens"], s2_err_by_arm["Raw_DNa02"]),
    }

    checks = {
        "s1_raw_dna02_err_lt_45deg": bool(summary["Raw_DNa02"]["s1_goal0_abs_err_deg_mean"] < 45.0),
        "s2_raw_dna02_err_lt_45deg": bool(summary["Raw_DNa02"]["s2_goal180_abs_err_deg_mean"] < 45.0),
        "s1_beats_all_3_controls_p_lt_0_001": bool(all(stats_out[k]["diff"] < 0 and stats_out[k]["p"] < 0.001 for k in ("s1_dna02_vs_unif", "s1_dna02_vs_shuf", "s1_dna02_vs_open"))),
        "s2_beats_all_3_controls_p_lt_0_001": bool(all(stats_out[k]["diff"] < 0 and stats_out[k]["p"] < 0.001 for k in ("s2_dna02_vs_unif", "s2_dna02_vs_shuf", "s2_dna02_vs_open"))),
        "ens_also_clears_45deg_both_stages": bool(summary["Raw_DNa_Ens"]["s1_goal0_abs_err_deg_mean"] < 45.0 and summary["Raw_DNa_Ens"]["s2_goal180_abs_err_deg_mean"] < 45.0),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 4 else ("PARTIAL_LOW" if n_pass >= 2 else "FAIL"))

    out = {
        "schema_version": "exp_a9_01c_mw5_v1",
        "dataset": "malecns_v1.0_traced_only",
        "min_w": 5,
        "seed": 9102,
        "pre_registered_note": "Apples-to-apples clone of exp_a9_01b_closed_loop_k15.py changing ONLY min_w=1 -> min_w=5.",
        "k_turn_dps_per_hz": args.k_turn,
        "block_ms": blk_ms,
        "stage_blocks": n_blk_s,
        "csr_meta": csr_meta,
        "arms": summary,
        "block_traces_mean_abs_err": {
            am: [float(x) for x in hist_err[:, ai * n_arm : (ai + 1) * n_arm].mean(axis=1)]
            for ai, am in enumerate(arms)
        },
        "stats": stats_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[9.1c] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
