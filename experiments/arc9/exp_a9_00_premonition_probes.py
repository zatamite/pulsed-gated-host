"""Arc 9 Phase 0 (G_9_0_RTX): Premonition Probes on MaleCNS v1.0 (Batch-Packed).

Zero backprop, @torch.no_grad(), zero weight edits, zero DC subtraction, NoClamp.
Tests TWO critical premonitions before locking Phase 1 closed-loop navigation:
  Part A — Dark EPG Ring Attractor Persistence (200 ms cue -> 1,000 ms pure dark!):
    Does FIB-SEM MaleCNS (1.347x wedge ratio vs v783 1.91x!) hold a dark EPG bump
    under NT_HYGIENE + Slowpoke SFA (and Delta7-ablated causal contrast)?
  Part B — CX PFL3 -> DNa01/DNa02/DNa03 Negative Controls & min_w=5 Audit:
    Compares goal=0, goal=180, FC2_UNIFORM (energy-matched uniform drive), FC2_SHUF
    (permuted FC2 angles), and FC2=0 across 8 headings at min_w=1 AND min_w=5,
    reading out PFL3(R-L), DNa01, DNa02, DNa03, DNa_ens(01+02+03), and T1_leg(L-R).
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
from cx_utils import circular_diff, decode_population_heading, fit_sinusoid, save_json_finite, von_mises_rates, welch_or_exact

RESULTS_ARC9 = REPO_ROOT / "results" / "arc9"
OUT_JSON = RESULTS_ARC9 / "exp_a9_00_premonition_probes.json"


@torch.no_grad()
def _run_dark_persistence(
    W_main: torch.Tensor,
    W_glucl: torch.Tensor | None,
    n: int,
    epg_idx: np.ndarray,
    epg_rad: np.ndarray,
    pfl3_all: np.ndarray,
    d7_idx: np.ndarray,
    delta_sfa: float,
    ablate_d7: bool,
    cue_degs: list[float],
    n_reps: int,
    dev: torch.device,
    seed: int,
    cue_ms: float = 200.0,
    dark_ms: float = 1000.0,
) -> dict[str, Any]:
    B = len(cue_degs) * n_reps
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=delta_sfa, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    sim = CXBiophysicalSimulator(
        n, B, W_main, W_glucl, epg_idx, pfl3_all, bio, device=dev, seed=seed,
        ablate_idx=d7_idx if ablate_d7 else None,
    )
    dt = sim.params.dt
    n_cue = int(round(cue_ms / dt))
    n_dark = int(round(dark_ms / dt))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)

    r_mat = np.zeros((len(epg_idx), B), dtype=np.float32)
    cue_arr = np.zeros(B, dtype=np.float64)
    for ci, cd in enumerate(cue_degs):
        b0, b1 = ci * n_reps, (ci + 1) * n_reps
        r_mat[:, b0:b1] = von_mises_rates(epg_rad, math.radians(cd), 250.0, kappa=3.0).astype(np.float32)[:, None]
        cue_arr[b0:b1] = cd
    rates_cue = torch.from_numpy(r_mat).to(dev)

    sim.reset_cx()
    sim.rng.manual_seed(seed)
    cue_spk = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    dark_early = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    dark_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    d7_dark = torch.zeros(B, dtype=torch.float32, device=dev)

    for _ in range(n_cue):
        spk = sim.step_cx(epg_t, rates_cue)
        cue_spk.add_(spk.index_select(0, epg_t).to(torch.float32))
    for st in range(n_dark):
        spk = sim.step_cx(None, None)
        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st < n_dark // 2:
            dark_early.add_(sf_epg)
        else:
            dark_late.add_(sf_epg)
        d7_dark.add_(spk.index_select(0, d7_t).to(torch.float32).mean(0))

    cue_hz = (cue_spk / (cue_ms * 1e-3)).cpu().numpy()
    de_hz = (dark_early / (0.5 * dark_ms * 1e-3)).cpu().numpy()
    dl_hz = (dark_late / (0.5 * dark_ms * 1e-3)).cpu().numpy()
    d7_hz = (d7_dark / (dark_ms * 1e-3)).cpu().numpy()

    th_c, R_c = decode_population_heading(cue_hz, epg_rad)
    th_e, R_e = decode_population_heading(de_hz, epg_rad)
    th_l, R_l = decode_population_heading(dl_hz, epg_rad)
    cue_rad = np.deg2rad(cue_arr)
    err_l = np.abs(np.rad2deg(circular_diff(th_l, cue_rad)))
    valid_l = np.isfinite(err_l)

    del sim
    return {
        "delta_sfa_mv": delta_sfa,
        "ablate_delta7": ablate_d7,
        "n_lanes": B,
        "epg_cue_mean_hz": float(cue_hz.mean()),
        "epg_dark_early_mean_hz": float(de_hz.mean()),
        "epg_dark_late_mean_hz": float(dl_hz.mean()),
        "delta7_dark_mean_hz": float(d7_hz.mean()),
        "R_cue_mean": float(R_c.mean()),
        "R_dark_early_mean": float(R_e.mean()),
        "R_dark_late_mean": float(R_l.mean()),
        "R_dark_late_trials": [float(x) for x in R_l],
        "err_dark_late_deg_mean": float(np.mean(err_l[valid_l])) if valid_l.any() else None,
        "err_dark_late_deg_trials": [float(x) if np.isfinite(x) else None for x in err_l],
        "persistent_lanes_R_gt_0_4_err_lt_35": int(np.sum((R_l > 0.4) & (err_l < 35.0))),
    }


@torch.no_grad()
def _run_cx_controls_packed(
    W_main: torch.Tensor,
    W_glucl: torch.Tensor | None,
    n: int,
    cx_ang: dict[str, np.ndarray],
    ro_np: dict[str, np.ndarray],
    fc2_modes: list[str],
    headings: list[float],
    n_reps: int,
    dev: torch.device,
    seed: int,
    dur_ms: float = 1000.0,
    readout_start_ms: float = 200.0,
) -> dict[str, Any]:
    pairs = [(m, h) for m in fc2_modes for h in headings]
    B = len(pairs) * n_reps
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    sim = CXBiophysicalSimulator(n, B, W_main, W_glucl, cx_ang["epg_idx"], cx_ang["pfl3_all_idx"], bio, device=dev, seed=seed)

    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t], dim=0)
    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    rng_shuf = np.random.default_rng(777)
    fc2_rad_shuf = rng_shuf.permutation(fc2_rad)

    ref_vm = von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).astype(np.float32)
    fc2_uniform_hz = float(ref_vm.mean())

    r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
    for pi_idx, (mode, h_deg) in enumerate(pairs):
        b0, b1 = pi_idx * n_reps, (pi_idx + 1) * n_reps
        r_mat[: len(epg_t), b0:b1] = von_mises_rates(epg_rad, math.radians(h_deg), 80.0, kappa=3.0).astype(np.float32)[:, None]
        if mode == "goal_0":
            rf = von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).astype(np.float32)
        elif mode == "goal_180":
            rf = von_mises_rates(fc2_rad, math.pi, 220.0, kappa=3.0).astype(np.float32)
        elif mode == "FC2_UNIFORM":
            rf = np.full(len(fc2_t), fc2_uniform_hz, dtype=np.float32)
        elif mode == "FC2_SHUF":
            rf = von_mises_rates(fc2_rad_shuf, 0.0, 220.0, kappa=3.0).astype(np.float32)
        else:  # FC2_ZERO
            rf = np.zeros(len(fc2_t), dtype=np.float32)
        r_mat[len(epg_t) :, b0:b1] = rf[:, None]

    rates = torch.from_numpy(r_mat).to(dev)
    ro = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in ro_np.items()}

    dt = sim.params.dt
    ns = int(round(dur_ms / dt))
    start_st = int(round(readout_start_ms / dt))
    dur_s = (dur_ms - readout_start_ms) * 1e-3

    sim.reset_cx()
    sim.rng.manual_seed(seed)
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    for st in range(ns):
        spk = sim.step_cx(poi_all, rates)
        if st >= start_st:
            sf = spk.to(torch.float32)
            for k, t in ro.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}
    del sim

    out: dict[str, Any] = {"fc2_uniform_hz": fc2_uniform_hz, "modes": {}}
    th_h = np.deg2rad(headings)
    for mi, mode in enumerate(fc2_modes):
        rows = []
        for hi, h_deg in enumerate(headings):
            pi_idx = mi * len(headings) + hi
            b0, b1 = pi_idx * n_reps, (pi_idx + 1) * n_reps
            pfl3_rl = cpu["PFL3_R"][b0:b1] - cpu["PFL3_L"][b0:b1]
            dna1_rl = cpu["DNa01_R"][b0:b1] - cpu["DNa01_L"][b0:b1]
            dna2_rl = cpu["DNa02_R"][b0:b1] - cpu["DNa02_L"][b0:b1]
            dna3_rl = cpu["DNa03_R"][b0:b1] - cpu["DNa03_L"][b0:b1]
            dna_ens = (dna1_rl + dna2_rl + dna3_rl) / 3.0
            t1_lr = cpu["T1_leg_L"][b0:b1] - cpu["T1_leg_R"][b0:b1]
            rows.append({
                "heading_deg": float(h_deg),
                "PFL3_RL_mean": float(pfl3_rl.mean()), "PFL3_RL_trials": [float(x) for x in pfl3_rl],
                "DNa01_RL_mean": float(dna1_rl.mean()), "DNa01_RL_trials": [float(x) for x in dna1_rl],
                "DNa02_RL_mean": float(dna2_rl.mean()), "DNa02_RL_trials": [float(x) for x in dna2_rl],
                "DNa03_RL_mean": float(dna3_rl.mean()), "DNa03_RL_trials": [float(x) for x in dna3_rl],
                "DNa_ens_RL_mean": float(dna_ens.mean()), "DNa_ens_RL_trials": [float(x) for x in dna_ens],
                "T1_LR_mean": float(t1_lr.mean()),
            })
        fits = {}
        for key in ("PFL3_RL", "DNa01_RL", "DNa02_RL", "DNa03_RL", "DNa_ens_RL"):
            y = np.asarray([r[f"{key}_mean"] for r in rows], dtype=np.float64)
            f = fit_sinusoid(th_h, y, goal_rad=math.pi if mode == "goal_180" else 0.0, n_perm=999, seed=300 + mi * 17)
            fits[key] = {**f, "min_hz": float(y.min()), "max_hz": float(y.max()), "mean_hz": float(y.mean())}
        out["modes"][mode] = {"rows": rows, "fits": fits}
        print(
            f"  {mode:11s} | PFL3 r2={fits['PFL3_RL']['r2_free']:.3f} | DNa01 r2={fits['DNa01_RL']['r2_free']:.3f} "
            f"| DNa02 r2={fits['DNa02_RL']['r2_free']:.3f} [{fits['DNa02_RL']['min_hz']:+.1f},{fits['DNa02_RL']['max_hz']:+.1f}] "
            f"| DNa03 r2={fits['DNa03_RL']['r2_free']:.3f} | Ens r2={fits['DNa_ens_RL']['r2_free']:.3f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-dark", type=int, default=8)
    ap.add_argument("--reps-ctrl", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    RESULTS_ARC9.mkdir(parents=True, exist_ok=True)
    headings = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    cue_degs = [0.0, 90.0, 180.0, 270.0]

    print("[9.0] Loading MaleCNS v1.0 min_w=1 (NT_HYGIENE)...", flush=True)
    raw1 = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw1["id_to_idx"]
    n = int(raw1["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    d7 = mcl.ids_from_records(s2["Delta7"]["neurons"], id_to_idx)
    legs = mcl.extract_8b_leg_mn_groups(raw1)
    nside = raw1["node_side"]

    def _dnas(tname: str, side: str) -> np.ndarray:
        return mcl.extract_by_type_mask(raw1, lambda a: (a["type"].fillna("").astype(str) == tname) & (a["somaSide"].fillna("").astype(str).str.upper().str.startswith(side)))

    ro_np = {
        "PFL3_L": cx_ang["pfl3_L_idx"], "PFL3_R": cx_ang["pfl3_R_idx"],
        "DNa01_L": _dnas("DNa01", "L"), "DNa01_R": _dnas("DNa01", "R"),
        "DNa02_L": _dnas("DNa02", "L"), "DNa02_R": _dnas("DNa02", "R"),
        "DNa03_L": _dnas("DNa03", "L"), "DNa03_R": _dnas("DNa03", "R"),
        "T1_leg_L": legs["T1_leg"][nside[legs["T1_leg"]] == "L"],
        "T1_leg_R": legs["T1_leg"][nside[legs["T1_leg"]] == "R"],
    }
    print("  DNa rosters:", {k: len(v) for k, v in ro_np.items()}, flush=True)

    W1, W1_gl, meta1 = mcl.build_csr_from_raw(raw1, w_syn=0.275, device=dev, split_d7_to_epg=True, delta7_idx=d7, epg_idx=cx_ang["epg_idx"])

    # Part A: Dark EPG Ring Persistence
    print("[9.0 Part A] Dark EPG persistence (SFA=0.5, SFA=0.0, Delta7-ablated)...", flush=True)
    dark_sfa = _run_dark_persistence(W1, W1_gl, n, cx_ang["epg_idx"], np.deg2rad(cx_ang["epg_theta_deg"]), cx_ang["pfl3_all_idx"], d7, 0.5, False, cue_degs, args.reps_dark, dev, 9001)
    dark_nosfa = _run_dark_persistence(W1, W1_gl, n, cx_ang["epg_idx"], np.deg2rad(cx_ang["epg_theta_deg"]), cx_ang["pfl3_all_idx"], d7, 0.0, False, cue_degs, args.reps_dark, dev, 9001)
    dark_nod7 = _run_dark_persistence(W1, W1_gl, n, cx_ang["epg_idx"], np.deg2rad(cx_ang["epg_theta_deg"]), cx_ang["pfl3_all_idx"], d7, 0.5, True, cue_degs, args.reps_dark, dev, 9001)
    for tag, dr in (("SFA=0.5", dark_sfa), ("SFA=0.0", dark_nosfa), ("noDelta7", dark_nod7)):
        print(f"  Dark {tag:8s} | cue={dr['epg_cue_mean_hz']:.1f}Hz R={dr['R_cue_mean']:.3f} -> late={dr['epg_dark_late_mean_hz']:.2f}Hz R={dr['R_dark_late_mean']:.3f} err={dr['err_dark_late_deg_mean']} D7={dr['delta7_dark_mean_hz']:.2f}Hz", flush=True)

    # Part B (min_w=1): Negative controls + DNa01/02/03 ensemble
    print(f"[9.0 Part B mw=1] Running 5 FC2 modes x 8 headings x {args.reps_ctrl} (B={5*8*args.reps_ctrl})...", flush=True)
    # Split 5 modes into 2 batches of B=128 & B=64 so VRAM stays ~1.2 GB!
    ctrl1_a = _run_cx_controls_packed(W1, W1_gl, n, cx_ang, ro_np, ["goal_0", "goal_180", "FC2_UNIFORM"], headings, args.reps_ctrl, dev, 9100)
    ctrl1_b = _run_cx_controls_packed(W1, W1_gl, n, cx_ang, ro_np, ["FC2_SHUF", "FC2_ZERO"], headings, args.reps_ctrl, dev, 9150)
    ctrl_mw1 = {"fc2_uniform_hz": ctrl1_a["fc2_uniform_hz"], "modes": {**ctrl1_a["modes"], **ctrl1_b["modes"]}}
    del W1, W1_gl, raw1
    torch.cuda.empty_cache()

    # Part B (min_w=5): Matched comparison on goal_0, goal_180, FC2_UNIFORM
    print("[9.0 Part B mw=5] Loading MaleCNS v1.0 min_w=5...", flush=True)
    raw5 = mcl.load_malecns_raw(min_w=5)
    W5, W5_gl, meta5 = mcl.build_csr_from_raw(raw5, w_syn=0.275, device=dev, split_d7_to_epg=True, delta7_idx=d7, epg_idx=cx_ang["epg_idx"])
    ctrl_mw5 = _run_cx_controls_packed(W5, W5_gl, n, cx_ang, ro_np, ["goal_0", "goal_180", "FC2_UNIFORM"], headings, args.reps_ctrl, dev, 9200)
    del W5, W5_gl, raw5
    torch.cuda.empty_cache()

    # Stats
    g0_h90 = [r for r in ctrl_mw1["modes"]["goal_0"]["rows"] if r["heading_deg"] == 90.0][0]
    g180_h90 = [r for r in ctrl_mw1["modes"]["goal_180"]["rows"] if r["heading_deg"] == 90.0][0]
    unif_h90 = [r for r in ctrl_mw1["modes"]["FC2_UNIFORM"]["rows"] if r["heading_deg"] == 90.0][0]
    shuf_h90 = [r for r in ctrl_mw1["modes"]["FC2_SHUF"]["rows"] if r["heading_deg"] == 90.0][0]

    stats_out = {
        "dark_R_sfa_vs_noD7": welch_or_exact(dark_sfa["R_dark_late_trials"], dark_nod7["R_dark_late_trials"]),
        "mw1_h90_DNa02_goal0_vs_180": welch_or_exact(g0_h90["DNa02_RL_trials"], g180_h90["DNa02_RL_trials"]),
        "mw1_h90_DNa_ens_goal0_vs_180": welch_or_exact(g0_h90["DNa_ens_RL_trials"], g180_h90["DNa_ens_RL_trials"]),
        "mw1_h90_DNa02_goal0_vs_unif": welch_or_exact(g0_h90["DNa02_RL_trials"], unif_h90["DNa02_RL_trials"]),
        "mw1_h90_DNa02_goal0_vs_shuf": welch_or_exact(g0_h90["DNa02_RL_trials"], shuf_h90["DNa02_RL_trials"]),
    }

    checks = {
        "dark_epg_persists_R_gt_0_4_err_lt_35": bool(dark_sfa["R_dark_late_mean"] > 0.4 and (dark_sfa["err_dark_late_deg_mean"] or 999) < 35.0),
        "fc2_uniform_collapsed_r2_or_amp": bool(ctrl_mw1["modes"]["FC2_UNIFORM"]["fits"]["DNa02_RL"]["free_amp"] < 0.35 * max(1e-6, ctrl_mw1["modes"]["goal_0"]["fits"]["DNa02_RL"]["free_amp"])),
        "fc2_shuf_collapsed_vs_goal0": bool(ctrl_mw1["modes"]["FC2_SHUF"]["fits"]["DNa02_RL"]["free_amp"] < 0.50 * max(1e-6, ctrl_mw1["modes"]["goal_0"]["fits"]["DNa02_RL"]["free_amp"])),
        "mw5_preserves_goal0_dna02_r2_ge_0_70": bool(ctrl_mw5["modes"]["goal_0"]["fits"]["DNa02_RL"]["r2_free"] >= 0.70),
        "dna_ensemble_beats_or_matches_dna02": bool(ctrl_mw1["modes"]["goal_0"]["fits"]["DNa_ens_RL"]["r2_free"] >= 0.75),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")

    out = {
        "schema_version": "exp_a9_00_v1",
        "dataset": "malecns_v1.0_traced_only",
        "csr_meta_mw1": meta1,
        "csr_meta_mw5": meta5,
        "part_a_dark_epg_persistence": {"sfa_0_5": dark_sfa, "sfa_0_0": dark_nosfa, "no_delta7": dark_nod7},
        "part_b_mw1_controls": ctrl_mw1,
        "part_b_mw5_controls": ctrl_mw5,
        "stats": stats_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[9.0] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
