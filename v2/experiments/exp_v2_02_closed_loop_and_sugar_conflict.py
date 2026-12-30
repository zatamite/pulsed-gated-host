"""Volume 2 V2.1 (exp_v2_02): Closed-Loop 0°->180° Goal-Swap & Sugar->DNa02 Conflict (CUBA-exact vs COBA).

Uses the exact global locked (g_unit_e, g_unit_i) from v2/results/exp_v2_00_parity_and_coba_bench.json.
ZERO backprop, @torch.no_grad(), ZERO per-edge weight edits, ZERO DC subtraction.

Part A: Closed-loop 0° -> 180° goal-swap walking (K_TURN=15.0 deg/s/Hz, 30 x 100 ms blocks,
        4 arms x 16 flies = B=64: Raw_DNa02, FC2_UNIFORM, FC2_SHUF, Open_Loop) under BOTH
        CUBA-exact (target_var='v' + g=0 reset) and COBA.
Part B: Sugar (LB3bc 150 Hz) vs CX (h=90°, g=0°) conflict (3 arms x 16 flies = B=48, 1.0 s:
        Sugar_Only, CX_Plus_Sugar, CX_Only) under BOTH CUBA-exact and COBA — testing whether
        Sugar still abolishes DNa02 downstream of intact PFL3 after fixing the g=0 reset!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, von_mises_rates, welch_or_exact
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw

V200_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_00_parity_and_coba_bench.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_02_closed_loop_and_sugar_conflict.json"
K_TURN_DPS_PER_HZ = 15.0


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _iqr(arr: np.ndarray) -> float:
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(q75 - q25)


@torch.no_grad()
def _run_closed_loop(
    label: str,
    params: V2Params,
    n: int,
    csrs: dict[str, Any],
    cx_ang: dict[str, Any],
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    reps: int = 2,
    k_turn: float = K_TURN_DPS_PER_HZ,
) -> dict[str, Any]:
    arms = ["Raw_DNa02", "FC2_UNIFORM", "FC2_SHUF", "Open_Loop"]
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_arm = len(starts) * reps
    B = len(arms) * n_arm

    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        epg_idx=cx_ang["epg_idx"],
        device=dev, seed=2201,
    )
    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t], dim=0)
    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    fc2_rad_shuf = np.random.default_rng(777).permutation(fc2_rad)
    fc2_unif_hz = float(von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).mean())

    headings = np.zeros(B, dtype=np.float64)
    arm_of = np.zeros(B, dtype=np.int64)
    for ai in range(len(arms)):
        for hi, hd in enumerate(starts):
            for ri in range(reps):
                idx = ai * n_arm + hi * reps + ri
                headings[idx] = hd
                arm_of[idx] = ai

    n_blk_s = 15
    n_blk_tot = 30
    blk_ms = 100.0
    blk_s = blk_ms * 1e-3
    blk_steps = int(round(blk_ms / params.dt))

    hist_err = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_h = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_d2 = np.zeros((n_blk_tot, B), dtype=np.float64)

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
        pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)

        cnt_d2l = torch.zeros(B, dtype=torch.float32, device=dev)
        cnt_d2r = torch.zeros(B, dtype=torch.float32, device=dev)
        for _ in range(blk_steps):
            spk = sim.step(pi, pp)
            sf = spk.to(torch.float32)
            cnt_d2l.add_(sf.index_select(0, ro["DNa02_L"]).mean(0))
            cnt_d2r.add_(sf.index_select(0, ro["DNa02_R"]).mean(0))

        d2_rl = ((cnt_d2r - cnt_d2l) / blk_s).cpu().numpy()
        hist_h[bi] = headings.copy()
        hist_err[bi] = np.abs(_wrap_deg(headings - goal_deg))
        hist_d2[bi] = d2_rl
        for lane in range(B):
            if arms[arm_of[lane]] != "Open_Loop":
                headings[lane] = (headings[lane] - k_turn * float(d2_rl[lane]) * blk_s) % 360.0

    s1_sl, s2_sl = slice(n_blk_s - 5, n_blk_s), slice(n_blk_tot - 5, n_blk_tot)
    arm_out: dict[str, Any] = {}
    s1_e, s2_e = {}, {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        e1 = hist_err[s1_sl, c0:c1].mean(axis=0)
        e2 = hist_err[s2_sl, c0:c1].mean(axis=0)
        s1_e[am], s2_e[am] = e1, e2
        arm_out[am] = {
            "s1_mean": float(e1.mean()), "s1_sd": float(e1.std(ddof=1)), "s1_med": float(np.median(e1)),
            "s1_iqr": _iqr(e1), "s1_n_lt_45": int((e1 < 45.0).sum()),
            "s1_signed": float(_wrap_deg(hist_h[s1_sl, c0:c1] - 0.0).mean()),
            "s1_cos": float(np.cos(np.deg2rad(hist_err[s1_sl, c0:c1])).mean()),
            "s1_trials": [float(x) for x in e1],
            "s2_mean": float(e2.mean()), "s2_sd": float(e2.std(ddof=1)), "s2_med": float(np.median(e2)),
            "s2_iqr": _iqr(e2), "s2_n_lt_45": int((e2 < 45.0).sum()),
            "s2_signed": float(_wrap_deg(hist_h[s2_sl, c0:c1] - 180.0).mean()),
            "s2_cos": float(np.cos(np.deg2rad(hist_err[s2_sl, c0:c1])).mean()),
            "s2_trials": [float(x) for x in e2],
            "mean_abs_dna2_rl_hz": float(np.abs(hist_d2[:, c0:c1]).mean()),
        }
    st = {
        "s1_vs_unif": welch_or_exact(s1_e["Raw_DNa02"], s1_e["FC2_UNIFORM"]),
        "s1_vs_shuf": welch_or_exact(s1_e["Raw_DNa02"], s1_e["FC2_SHUF"]),
        "s1_vs_open": welch_or_exact(s1_e["Raw_DNa02"], s1_e["Open_Loop"]),
        "s2_vs_unif": welch_or_exact(s2_e["Raw_DNa02"], s2_e["FC2_UNIFORM"]),
        "s2_vs_shuf": welch_or_exact(s2_e["Raw_DNa02"], s2_e["FC2_SHUF"]),
        "s2_vs_open": welch_or_exact(s2_e["Raw_DNa02"], s2_e["Open_Loop"]),
    }
    checks = {
        "s1_err_lt_45": bool(arm_out["Raw_DNa02"]["s1_mean"] < 45.0),
        "s2_err_lt_45": bool(arm_out["Raw_DNa02"]["s2_mean"] < 45.0),
        "s1_beats_all3_p_lt_0_001": bool(all(st[k]["diff"] < 0 and st[k]["p"] < 0.001 for k in ("s1_vs_unif", "s1_vs_shuf", "s1_vs_open"))),
        "s2_beats_all3_p_lt_0_001": bool(all(st[k]["diff"] < 0 and st[k]["p"] < 0.001 for k in ("s2_vs_unif", "s2_vs_shuf", "s2_vs_open"))),
    }
    np_ = sum(int(v) for v in checks.values())
    verdict = "PASS" if np_ == 4 else ("PARTIAL" if np_ >= 2 else "FAIL")
    print(
        f"  [CL {label:10s}] S1={arm_out['Raw_DNa02']['s1_mean']:5.1f}° (med={arm_out['Raw_DNa02']['s1_med']:4.1f}°, {arm_out['Raw_DNa02']['s1_n_lt_45']}/16) "
        f"| S2={arm_out['Raw_DNa02']['s2_mean']:5.1f}° (med={arm_out['Raw_DNa02']['s2_med']:4.1f}°, {arm_out['Raw_DNa02']['s2_n_lt_45']}/16) "
        f"| |DNa2|={arm_out['Raw_DNa02']['mean_abs_dna2_rl_hz']:5.2f} Hz | {verdict} ({np_}/4)",
        flush=True,
    )
    del sim
    return {"label": label, "arms": arm_out, "stats": st, "checks": checks, "checks_passed": f"{np_}/4", "verdict": verdict}


@torch.no_grad()
def _run_sugar_conflict(
    label: str,
    params: V2Params,
    n: int,
    csrs: dict[str, Any],
    cx_ang: dict[str, Any],
    sugar: np.ndarray,
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_arm: int = 16,
) -> dict[str, Any]:
    arms = ["Sugar_Only", "CX_Plus_Sugar", "CX_Only"]
    B = len(arms) * n_arm
    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        epg_idx=cx_ang["epg_idx"],
        device=dev, seed=2202,
    )
    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    sug_t = torch.tensor(sugar, dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t, sug_t], dim=0)
    o1 = len(epg_t)
    o2 = o1 + len(fc2_t)
    epg_r = von_mises_rates(np.deg2rad(cx_ang["epg_theta_deg"]), math.radians(90.0), 80.0, kappa=3.0).astype(np.float32)
    fc2_r = von_mises_rates(np.deg2rad(cx_ang["fc2_theta_deg"]), math.radians(0.0), 220.0, kappa=3.0).astype(np.float32)
    r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        if am in ("CX_Plus_Sugar", "CX_Only"):
            r_mat[:o1, c0:c1] = epg_r[:, None]
            r_mat[o1:o2, c0:c1] = fc2_r[:, None]
        if am in ("Sugar_Only", "CX_Plus_Sugar"):
            r_mat[o2:, c0:c1] = 150.0
    pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)

    n_steps = 10000
    s_start = 1500
    dur_s = (n_steps - s_start) * params.dt * 1e-3
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ("MN9", "Fdg", "PFL3_L", "PFL3_R", "DNa02_L", "DNa02_R")}
    for step in range(n_steps):
        spk = sim.step(pi, pp)
        if step >= s_start:
            sf = spk.to(torch.float32)
            for k in cnt:
                cnt[k].add_(sf.index_select(0, ro[k]).mean(0))
    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    out_a = {}
    d2_trials = {}
    mn9_trials = {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        d2 = cpu["DNa02_R"][c0:c1] - cpu["DNa02_L"][c0:c1]
        p3 = cpu["PFL3_R"][c0:c1] - cpu["PFL3_L"][c0:c1]
        d2_trials[am] = d2
        mn9_trials[am] = cpu["MN9"][c0:c1]
        out_a[am] = {
            "MN9_mean": float(cpu["MN9"][c0:c1].mean()),
            "Fdg_mean": float(cpu["Fdg"][c0:c1].mean()),
            "PFL3_RL_mean": float(p3.mean()),
            "DNa02_RL_mean": float(d2.mean()),
            "DNa02_RL_trials": [float(x) for x in d2],
            "MN9_trials": [float(x) for x in cpu["MN9"][c0:c1]],
        }
        print(f"  [SC {label:10s}] {am:14s} | MN9={out_a[am]['MN9_mean']:6.2f} Fdg={out_a[am]['Fdg_mean']:5.2f} | PFL3={out_a[am]['PFL3_RL_mean']:+6.2f} DNa02={out_a[am]['DNa02_RL_mean']:+6.2f}", flush=True)
    st = {
        "sugar_suppresses_dna02": welch_or_exact(d2_trials["CX_Plus_Sugar"], d2_trials["CX_Only"]),
        "cx_effect_on_mn9": welch_or_exact(mn9_trials["CX_Plus_Sugar"], mn9_trials["Sugar_Only"]),
    }
    del sim
    return {"label": label, "arms": out_a, "stats": st}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    v200 = json.loads(V200_JSON.read_text(encoding="utf-8"))
    ge = float(v200["locked_coba_params"]["g_unit_e"])
    gi = float(v200["locked_coba_params"]["g_unit_i"])
    print(f"[V2.2] Loading MaleCNS v1.0 min_w=1 (locked COBA ge={ge:.4f}, gi={gi:.4f})...", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")
    fdg = mcl.extract_by_type_mask(raw, lambda a: a["flywireType"].fillna("").astype(str).isin(["CB0038"]) | a["type"].fillna("").astype(str).isin(["GNG588"]))

    ro = {
        "PFL3_L": torch.tensor(cx_ang["pfl3_L_idx"], dtype=torch.int64, device=dev),
        "PFL3_R": torch.tensor(cx_ang["pfl3_R_idx"], dtype=torch.int64, device=dev),
        "DNa02_L": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "MN9": torch.tensor(mn9, dtype=torch.int64, device=dev),
        "Fdg": torch.tensor(fdg, dtype=torch.int64, device=dev),
    }

    p_cuba = V2Params(mode="cuba_exact", delta_sfa_mv=0.5)
    p_coba = V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, delta_sfa_mv=0.5)

    cl_cuba = _run_closed_loop("cuba_exact", p_cuba, n, csrs, cx_ang, ro, dev)
    cl_coba = _run_closed_loop("coba", p_coba, n, csrs, cx_ang, ro, dev)
    sc_cuba = _run_sugar_conflict("cuba_exact", p_cuba, n, csrs, cx_ang, sugar, ro, dev)
    sc_coba = _run_sugar_conflict("coba", p_coba, n, csrs, cx_ang, sugar, ro, dev)

    out = {
        "schema_version": "exp_v2_02_v1",
        "dataset": "malecns_v1.0_traced_only",
        "k_turn_dps_per_hz": K_TURN_DPS_PER_HZ,
        "locked_coba_params": v200["locked_coba_params"],
        "part_a_closed_loop": {"cuba_exact": cl_cuba, "coba": cl_coba},
        "part_b_sugar_conflict": {"cuba_exact": sc_cuba, "coba": sc_coba},
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.2] DONE | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
