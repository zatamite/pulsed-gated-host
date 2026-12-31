"""Volume 3 V3.2c (exp_v3_12): Zero-Loophole Counterbalanced 4-Goal CX PFL3 -> DNa02 Swap.

Closes the exact experimental loophole in `exp_v3_11` (where all-`0°->180°` trials let drifted
`FC2_UNIFORM`/`FC2_SHUF` controls inherit a free head-start toward `180°` after the swap).

Counterbalanced design (`B = 64 = Raw_DNa02 / FC2_UNIFORM / FC2_SHUF / Open_Loop x 16`):
  - 4 cardinal goal swaps x 4 cardinal starts = 16 trials/arm:
      * 0° -> 180°  from starts {0°, 90°, 180°, 270°}
      * 180° -> 0°  from starts {0°, 90°, 180°, 270°}
      * 90° -> 270° from starts {0°, 90°, 180°, 270°}
      * 270° -> 90° from starts {0°, 90°, 180°, 270°}
  - Every static bias has exact mathematical expected error 90.0° on BOTH S1 and S2!

2 arms (`MaleCNS v1.0 min_w=1`, `30 x 100 ms` blocks, `K_TURN = 15.0 deg/s/Hz`, zero DC sub,
`@torch.no_grad()`, zero backprop, zero per-edge edits):
  1. `a25_gi68_cb` (alpha = 0.25, gi = 0.0068 — exact `exp_v3_11` winner, zero retuning)
  2. `a00_gi68_cb` (alpha = 0.00, gi = 0.0068 — unscaled connectome baseline)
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
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, von_mises_rates, welch_or_exact
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_12_counterbalanced_cx_swap.json"

WHOLE_CNS_MEAN_DEG = 737.0
GE = 0.0053
GI = 0.0068
K_TURN_DPS_PER_HZ = 15.0

SWAP_PAIRS = [
    (0.0, 180.0),
    (180.0, 0.0),
    (90.0, 270.0),
    (270.0, 90.0),
]
STARTS = [0.0, 90.0, 180.0, 270.0]


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _iqr(arr: np.ndarray) -> float:
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(q75 - q25)


def _build_whole_cns_rin_raw(raw: dict[str, Any], alpha: float) -> tuple[dict[str, Any], dict[str, float]]:
    if alpha == 0.0:
        return raw, {"alpha": 0.0, "ref_deg": WHOLE_CNS_MEAN_DEG, "scale_min": 1.0, "scale_med": 1.0, "scale_max": 1.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    scale = np.clip((WHOLE_CNS_MEAN_DEG / np.maximum(deg_in, 50.0)) ** alpha, 0.25, 3.0).astype(np.float32)
    raw_s = dict(raw)
    raw_s["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha), "ref_deg": WHOLE_CNS_MEAN_DEG,
        "scale_min": float(scale.min()), "scale_med": float(np.median(scale)), "scale_max": float(scale.max()),
    }
    print(f"  [Whole-CNS R_in] {meta}", flush=True)
    return raw_s, meta


@torch.no_grad()
def _run_cb_arm(
    label: str,
    alpha: float,
    gi: float,
    n: int,
    csrs: dict[str, Any],
    cx_ang: dict[str, Any],
    ro_cx: dict[str, torch.Tensor],
    dev: torch.device,
    seed: int = 8101,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    arms = ["Raw_DNa02", "FC2_UNIFORM", "FC2_SHUF", "Open_Loop"]
    n_arm = len(SWAP_PAIRS) * len(STARTS)  # 16
    B = len(arms) * n_arm                  # 64

    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=gi, delta_sfa_mv=0.5)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        epg_idx=cx_ang["epg_idx"], device=dev, seed=seed,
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
    goal1_of = np.zeros(B, dtype=np.float64)
    goal2_of = np.zeros(B, dtype=np.float64)
    start_of = np.zeros(B, dtype=np.float64)
    for ai in range(len(arms)):
        ti = 0
        for g1, g2 in SWAP_PAIRS:
            for hd in STARTS:
                idx = ai * n_arm + ti
                headings[idx] = hd
                arm_of[idx] = ai
                goal1_of[idx] = g1
                goal2_of[idx] = g2
                start_of[idx] = hd
                ti += 1

    n_blk_s, n_blk_tot, blk_ms = 15, 30, 100.0
    blk_s = blk_ms * 1e-3
    blk_steps = int(round(blk_ms / params.dt))
    hist_h = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_err = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_d2 = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_d2l = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_d2r = np.zeros((n_blk_tot, B), dtype=np.float64)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for bi in range(n_blk_tot):
        r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
        goals_now = goal1_of if bi < n_blk_s else goal2_of
        for lane in range(B):
            g_deg = float(goals_now[lane])
            g_rad = math.radians(g_deg)
            r_mat[:len(epg_t), lane] = von_mises_rates(epg_rad, math.radians(headings[lane]), 80.0, kappa=3.0).astype(np.float32)
            am = arms[arm_of[lane]]
            if am == "FC2_UNIFORM":
                r_mat[len(epg_t):, lane] = fc2_unif_hz
            elif am == "FC2_SHUF":
                r_mat[len(epg_t):, lane] = von_mises_rates(fc2_rad_shuf, g_rad, 220.0, kappa=3.0).astype(np.float32)
            else:
                r_mat[len(epg_t):, lane] = von_mises_rates(fc2_rad, g_rad, 220.0, kappa=3.0).astype(np.float32)
        pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)
        cnt_l = torch.zeros(B, dtype=torch.float32, device=dev)
        cnt_r = torch.zeros(B, dtype=torch.float32, device=dev)
        for _ in range(blk_steps):
            spk = sim.step(pi, pp)
            sf = spk.to(torch.float32)
            cnt_l.add_(sf.index_select(0, ro_cx["DNa02_L"]).mean(0))
            cnt_r.add_(sf.index_select(0, ro_cx["DNa02_R"]).mean(0))
            pop_acc.add_(sf.mean(0))
        d2l_hz = (cnt_l / blk_s).cpu().numpy()
        d2r_hz = (cnt_r / blk_s).cpu().numpy()
        d2_rl = d2r_hz - d2l_hz
        hist_h[bi] = headings.copy()
        hist_err[bi] = np.abs(_wrap_deg(headings - goals_now))
        hist_d2[bi] = d2_rl
        hist_d2l[bi] = d2l_hz
        hist_d2r[bi] = d2r_hz
        for lane in range(B):
            if arms[arm_of[lane]] != "Open_Loop":
                headings[lane] = (headings[lane] - K_TURN_DPS_PER_HZ * float(d2_rl[lane]) * blk_s) % 360.0

    pop_hz = (pop_acc / (n_blk_tot * blk_s)).cpu().numpy()
    s1_sl, s2_sl = slice(n_blk_s - 5, n_blk_s), slice(n_blk_tot - 5, n_blk_tot)
    arm_out: dict[str, Any] = {}
    s1_e, s2_e = {}, {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        e1 = hist_err[s1_sl, c0:c1].mean(axis=0)
        e2 = hist_err[s2_sl, c0:c1].mean(axis=0)
        s1_e[am], s2_e[am] = e1, e2
        per_goal_s1: dict[str, float] = {}
        per_goal_s2: dict[str, float] = {}
        g1_sub = goal1_of[c0:c1]
        g2_sub = goal2_of[c0:c1]
        for g_val in (0.0, 90.0, 180.0, 270.0):
            gk = f"{int(g_val)}"
            per_goal_s1[gk] = float(e1[g1_sub == g_val].mean())
            per_goal_s2[gk] = float(e2[g2_sub == g_val].mean())
        arm_out[am] = {
            "s1_mean": float(e1.mean()), "s1_sd": float(e1.std(ddof=1)), "s1_med": float(np.median(e1)),
            "s1_iqr": _iqr(e1), "s1_n_lt_45": int((e1 < 45.0).sum()),
            "s1_trials": [float(x) for x in e1],
            "s2_mean": float(e2.mean()), "s2_sd": float(e2.std(ddof=1)), "s2_med": float(np.median(e2)),
            "s2_iqr": _iqr(e2), "s2_n_lt_45": int((e2 < 45.0).sum()),
            "s2_trials": [float(x) for x in e2],
            "per_goal_s1_mean_deg": per_goal_s1,
            "per_goal_s2_mean_deg": per_goal_s2,
            "mean_dna2_rl_bias_hz": float(hist_d2[:, c0:c1].mean()),
            "mean_abs_dna2_rl_hz": float(np.abs(hist_d2[:, c0:c1]).mean()),
            "mean_dna2_l_hz": float(hist_d2l[:, c0:c1].mean()),
            "mean_dna2_r_hz": float(hist_d2r[:, c0:c1].mean()),
            "pop_hz": float(pop_hz[c0:c1].mean()),
        }
    st = {
        "s1_vs_unif": welch_or_exact(s1_e["Raw_DNa02"], s1_e["FC2_UNIFORM"]),
        "s1_vs_shuf": welch_or_exact(s1_e["Raw_DNa02"], s1_e["FC2_SHUF"]),
        "s1_vs_open": welch_or_exact(s1_e["Raw_DNa02"], s1_e["Open_Loop"]),
        "s2_vs_unif": welch_or_exact(s2_e["Raw_DNa02"], s2_e["FC2_UNIFORM"]),
        "s2_vs_shuf": welch_or_exact(s2_e["Raw_DNa02"], s2_e["FC2_SHUF"]),
        "s2_vs_open": welch_or_exact(s2_e["Raw_DNa02"], s2_e["Open_Loop"]),
    }
    raw_o = arm_out["Raw_DNa02"]
    checks = {
        "s1_err_lt_45": bool(raw_o["s1_mean"] < 45.0),
        "s2_err_lt_45": bool(raw_o["s2_mean"] < 45.0),
        "s1_beats_all3": bool(all(st[k]["diff"] < 0 and st[k]["p"] < 0.001 for k in ("s1_vs_unif", "s1_vs_shuf", "s1_vs_open"))),
        "s2_beats_all3": bool(all(st[k]["diff"] < 0 and st[k]["p"] < 0.001 for k in ("s2_vs_unif", "s2_vs_shuf", "s2_vs_open"))),
    }
    n_p = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_p == 4 else ("PARTIAL" if n_p >= 2 else "FAIL")
    dt_s = time.perf_counter() - t0
    print(
        f"  [CB {label:14s}] S1={raw_o['s1_mean']:5.1f}°(med={raw_o['s1_med']:4.1f}°, {raw_o['s1_n_lt_45']:2d}/16) "
        f"| S2={raw_o['s2_mean']:5.1f}°(med={raw_o['s2_med']:4.1f}°, {raw_o['s2_n_lt_45']:2d}/16) "
        f"| UNIF={arm_out['FC2_UNIFORM']['s1_mean']:5.1f}/{arm_out['FC2_UNIFORM']['s2_mean']:5.1f} "
        f"| SHUF={arm_out['FC2_SHUF']['s1_mean']:5.1f}/{arm_out['FC2_SHUF']['s2_mean']:5.1f} "
        f"| bias={raw_o['mean_dna2_rl_bias_hz']:+5.2f} | pop={raw_o['pop_hz']:.2f} | {verdict} ({n_p}/4) ({dt_s:.1f}s)",
        flush=True,
    )
    print(f"    S1 per-goal: {raw_o['per_goal_s1_mean_deg']}", flush=True)
    print(f"    S2 per-goal: {raw_o['per_goal_s2_mean_deg']}", flush=True)
    traces = {
        "design": "counterbalanced_4x4_cardinal_swap",
        "t_ms": [float((bi + 1) * blk_ms) for bi in range(n_blk_tot)],
        "mean_err_deg": {
            am: np.round(hist_err[:, ai * n_arm:(ai + 1) * n_arm].mean(axis=1), 2).tolist()
            for ai, am in enumerate(arms)
        },
        "raw_dna2_rl_mean_hz": np.round(hist_d2[:, 0:n_arm].mean(axis=1), 2).tolist(),
        "raw_headings_deg": np.round(hist_h[:, 0:n_arm], 2).tolist(),
        "goal1_deg": [float(x) for x in goal1_of[:n_arm]],
        "goal2_deg": [float(x) for x in goal2_of[:n_arm]],
        "start_deg": [float(x) for x in start_of[:n_arm]],
    }
    del sim
    return {
        "label": label, "alpha": alpha, "ge": GE, "gi": gi,
        "arms": arm_out, "stats": st, "checks": checks, "checks_passed": f"{n_p}/4",
        "verdict": verdict, "runtime_sec": dt_s,
    }, traces


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)

    print("[V3.12] Loading MaleCNS v1.0 min_w=1 + Job 42 CX rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    ro_cx = {
        "DNa02_L": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
    }

    rin_metas: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    traces_by_label: dict[str, Any] = {}

    for si, (label, alpha) in enumerate([("a25_gi68_cb", 0.25), ("a00_gi68_cb", 0.0)]):
        print(f"\n[V3.12] === {label} (alpha={alpha:.2f}, gi={GI:.4f}) ===", flush=True)
        raw_s, rmeta = _build_whole_cns_rin_raw(raw, alpha)
        rin_metas[label] = rmeta
        csrs = build_v2_csrs_from_raw(raw_s, w_syn=0.275, device=dev)
        rec, tr = _run_cb_arm(label, alpha, GI, n, csrs, cx_ang, ro_cx, dev, seed=8101 + si)
        results.append(rec)
        traces_by_label[label] = tr
        del csrs
        torch.cuda.empty_cache()

    out = {
        "schema_version": "exp_v3_12_v1",
        "dataset": "malecns_v1.0_traced_only",
        "design": "4 counterbalanced cardinal swaps (0->180, 180->0, 90->270, 270->90) x 4 starts (0,90,180,270) = 16 trials/arm",
        "rin_law": "s_i = clip((737.0 / max(deg_i, 50.0))**alpha, 0.25, 3.0) across all 164,587 neurons",
        "k_turn_dps_per_hz": K_TURN_DPS_PER_HZ,
        "rin_metas": rin_metas,
        "runs": results,
        "best_label": "a25_gi68_cb",
        "best_traces_100ms": traces_by_label["a25_gi68_cb"],
        "any_pass_4of4": any(r["verdict"] == "PASS" for r in results),
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V3.12] ANY_PASS={out['any_pass_4of4']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
