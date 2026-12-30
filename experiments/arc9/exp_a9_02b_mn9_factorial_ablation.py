"""Arc 9.5 Test 2 (G_9_2b): 2x2 (+ CX_Only) Factorial Ablation of MN9 107.11 Hz vs G_8C 6.25 Hz.

Full 164,587-neuron MaleCNS v1.0 Brain+VNC (min_w=1, NT_HYGIENE, LB3bc 34n @ 150 Hz).
Separates:
  1. Active CX drive (EPG 80 Hz @ h=90° + FC2 220 Hz @ g=0° von Mises kappa=3.0)
  2. Slowpoke SFA (0.0 mV vs 0.5 mV, tau_sfa_ms=120.0, split_d7_to_epg=True)
  3. Readout window (win_8c: t=0.15-1.00 s vs win_92: t=0.60-1.00 s)

3 packed arms x 16 flies = B=48 per sweep: Sugar_Only, CX_Plus_Sugar, CX_Only.
ZERO backprop, @torch.no_grad(), ZERO weight edits, ZERO DC subtraction.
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

OUT_JSON = REPO_ROOT / "results" / "arc9" / "exp_a9_02b_mn9_factorial_ablation.json"


@torch.no_grad()
def _run_sweep(
    sfa_mv: float,
    n: int,
    W_main: torch.Tensor,
    W_glucl: torch.Tensor,
    cx_ang: dict[str, Any],
    ro: dict[str, torch.Tensor],
    poi_all: torch.Tensor,
    rates: torch.Tensor,
    n_arm: int,
    arms: list[str],
    dev: torch.device,
    seed: int = 9251,
) -> dict[str, Any]:
    B = len(arms) * n_arm
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=sfa_mv, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    sim = CXBiophysicalSimulator(n, B, W_main, W_glucl, cx_ang["epg_idx"], cx_ang["pfl3_all_idx"], bio, device=dev, seed=seed)
    sim.reset_cx()
    sim.rng.manual_seed(seed)

    dt_ms = float(sim.params.dt)
    n_steps = int(round(1000.0 / dt_ms))  # 1.0 s = 10,000 steps
    s_150 = int(round(150.0 / dt_ms))
    s_600 = int(round(600.0 / dt_ms))
    dur_8c = (n_steps - s_150) * dt_ms * 1e-3  # 0.85 s
    dur_92 = (n_steps - s_600) * dt_ms * 1e-3  # 0.40 s

    cnt_8c = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    cnt_92 = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}

    for step in range(n_steps):
        spk = sim.step_cx(poi_all, rates)
        if step >= s_150:
            sf = spk.to(torch.float32)
            for k, t in ro.items():
                m = sf.index_select(0, t).mean(0)
                cnt_8c[k].add_(m)
                if step >= s_600:
                    cnt_92[k].add_(m)

    out_arms: dict[str, Any] = {}
    raw_trials: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        arm_dict: dict[str, Any] = {}
        raw_trials[am] = {"win_8c": {}, "win_92": {}}
        for wname, cnt, dur in (("win_8c", cnt_8c, dur_8c), ("win_92", cnt_92, dur_92)):
            wdict: dict[str, Any] = {}
            for k in ("MN9", "MN9_L", "MN9_R", "Fdg"):
                vals = (cnt[k][c0:c1] / dur).cpu().numpy().astype(np.float64)
                raw_trials[am][wname][k] = vals
                wdict[k] = {
                    "mean_hz": float(vals.mean()),
                    "sd_hz": float(vals.std(ddof=1)),
                    "trials": [float(x) for x in vals],
                }
            pfl3_rl = ((cnt["PFL3_R"][c0:c1] - cnt["PFL3_L"][c0:c1]) / dur).cpu().numpy().astype(np.float64)
            dna2_rl = ((cnt["DNa02_R"][c0:c1] - cnt["DNa02_L"][c0:c1]) / dur).cpu().numpy().astype(np.float64)
            wdict["PFL3_RL_mean_hz"] = float(pfl3_rl.mean())
            wdict["DNa02_RL_mean_hz"] = float(dna2_rl.mean())
            arm_dict[wname] = wdict
        out_arms[am] = arm_dict
        print(
            f"  SFA={sfa_mv:.1f} | {am:14s} | w8c MN9={arm_dict['win_8c']['MN9']['mean_hz']:6.2f} (L={arm_dict['win_8c']['MN9_L']['mean_hz']:5.1f} R={arm_dict['win_8c']['MN9_R']['mean_hz']:5.1f}) Fdg={arm_dict['win_8c']['Fdg']['mean_hz']:5.2f} "
            f"| w92 MN9={arm_dict['win_92']['MN9']['mean_hz']:6.2f} Fdg={arm_dict['win_92']['Fdg']['mean_hz']:5.2f} | PFL3={arm_dict['win_92']['PFL3_RL_mean_hz']:+5.2f} DNa02={arm_dict['win_92']['DNa02_RL_mean_hz']:+5.2f}",
            flush=True,
        )
    return {"sfa_mv": sfa_mv, "dur_8c_s": dur_8c, "dur_92_s": dur_92, "arms": out_arms, "_raw": raw_trials}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-arm", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[9.2b] Loading MaleCNS v1.0 min_w=1 (NT_HYGIENE) for MN9 2x2 factorial ablation...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    d7 = mcl.ids_from_records(s2["Delta7"]["neurons"], id_to_idx)

    sugar = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).isin(["LB3b", "LB3c"]))
    mn9 = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str) == "MN9")
    nside = raw["node_side"]
    mn9_l = mn9[nside[mn9] == "L"]
    mn9_r = mn9[nside[mn9] == "R"]
    fdg = mcl.extract_by_type_mask(
        raw,
        lambda a: a["flywireType"].fillna("").astype(str).isin(["CB0038"]) | a["type"].fillna("").astype(str).isin(["GNG588"]),
    )

    ro = {
        "MN9": torch.tensor(mn9, dtype=torch.int64, device=dev),
        "MN9_L": torch.tensor(mn9_l, dtype=torch.int64, device=dev),
        "MN9_R": torch.tensor(mn9_r, dtype=torch.int64, device=dev),
        "Fdg": torch.tensor(fdg, dtype=torch.int64, device=dev),
        "PFL3_L": torch.tensor(cx_ang["pfl3_L_idx"], dtype=torch.int64, device=dev),
        "PFL3_R": torch.tensor(cx_ang["pfl3_R_idx"], dtype=torch.int64, device=dev),
        "DNa02_L": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
    }

    W_main, W_glucl, csr_meta = mcl.build_csr_from_raw(
        raw, w_syn=0.275, device=dev, split_d7_to_epg=True, delta7_idx=d7, epg_idx=cx_ang["epg_idx"]
    )

    arms = ["Sugar_Only", "CX_Plus_Sugar", "CX_Only"]
    n_arm = int(args.n_per_arm)
    B = len(arms) * n_arm

    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    sug_t = torch.tensor(sugar, dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t, sug_t], dim=0)
    o_fc = len(epg_t)
    o_su = o_fc + len(fc2_t)

    epg_rates = von_mises_rates(np.deg2rad(cx_ang["epg_theta_deg"]), math.radians(90.0), 80.0, kappa=3.0).astype(np.float32)
    fc2_rates = von_mises_rates(np.deg2rad(cx_ang["fc2_theta_deg"]), math.radians(0.0), 220.0, kappa=3.0).astype(np.float32)

    r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        if am in ("CX_Plus_Sugar", "CX_Only"):
            r_mat[:o_fc, c0:c1] = epg_rates[:, None]
            r_mat[o_fc:o_su, c0:c1] = fc2_rates[:, None]
        if am in ("Sugar_Only", "CX_Plus_Sugar"):
            r_mat[o_su:, c0:c1] = 150.0
    rates = torch.from_numpy(r_mat).to(dev)

    print(f"[9.2b] Counts: sugar_lb3bc={len(sugar)}, MN9={len(mn9)} (L={len(mn9_l)}, R={len(mn9_r)}), Fdg={len(fdg)}; B={B}", flush=True)
    res_s0 = _run_sweep(0.0, n, W_main, W_glucl, cx_ang, ro, poi_all, rates, n_arm, arms, dev, seed=9251)
    res_s5 = _run_sweep(0.5, n, W_main, W_glucl, cx_ang, ro, poi_all, rates, n_arm, arms, dev, seed=9251)

    t0_r = res_s0.pop("_raw")
    t5_r = res_s5.pop("_raw")

    stats_out = {
        "cx_effect_sfa0_w8c": welch_or_exact(t0_r["CX_Plus_Sugar"]["win_8c"]["MN9"], t0_r["Sugar_Only"]["win_8c"]["MN9"]),
        "cx_effect_sfa0_w92": welch_or_exact(t0_r["CX_Plus_Sugar"]["win_92"]["MN9"], t0_r["Sugar_Only"]["win_92"]["MN9"]),
        "cx_effect_sfa05_w8c": welch_or_exact(t5_r["CX_Plus_Sugar"]["win_8c"]["MN9"], t5_r["Sugar_Only"]["win_8c"]["MN9"]),
        "cx_effect_sfa05_w92": welch_or_exact(t5_r["CX_Plus_Sugar"]["win_92"]["MN9"], t5_r["Sugar_Only"]["win_92"]["MN9"]),
        "sfa_effect_sugar_w8c": welch_or_exact(t5_r["Sugar_Only"]["win_8c"]["MN9"], t0_r["Sugar_Only"]["win_8c"]["MN9"]),
        "sfa_effect_cx_sugar_w92": welch_or_exact(t5_r["CX_Plus_Sugar"]["win_92"]["MN9"], t0_r["CX_Plus_Sugar"]["win_92"]["MN9"]),
        "window_effect_cx_sugar_sfa05": welch_or_exact(t5_r["CX_Plus_Sugar"]["win_92"]["MN9"], t5_r["CX_Plus_Sugar"]["win_8c"]["MN9"]),
        "cx_only_vs_cx_sugar_sfa05_w92": welch_or_exact(t5_r["CX_Only"]["win_92"]["MN9"], t5_r["CX_Plus_Sugar"]["win_92"]["MN9"]),
    }

    print("[9.2b] Key MN9 contrasts:")
    for k, v in stats_out.items():
        print(f"  {k:32s}: diff={v['diff']:+7.2f} Hz, p={v['p']:.6g}")

    out = {
        "schema_version": "exp_a9_02b_mn9_factorial_v1",
        "dataset": "malecns_v1.0_traced_only",
        "min_w": 1,
        "seed": 9251,
        "n_per_arm": n_arm,
        "counts": {
            "sugar_lb3bc": int(len(sugar)),
            "mn9_total": int(len(mn9)),
            "mn9_L": int(len(mn9_l)),
            "mn9_R": int(len(mn9_r)),
            "fdg_gng588": int(len(fdg)),
        },
        "csr_meta": csr_meta,
        "sweeps": {"sfa_0_0": res_s0, "sfa_0_5": res_s5},
        "stats_mn9": stats_out,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[9.2b] DONE | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
