"""Volume 3 V3.2 (exp_v3_04): Zero-Shortcut Embodied 3-DoF/Leg Walking & AN+SA Feedback.

Connects full MaleCNS v1.0 (`COBA`, `ge=0.0053, gi=0.0080`, constant DC `oDN1 250 Hz + BDN2 200 Hz`)
in a true closed loop to the zero-shortcut 3-DoF/leg articulated MuJoCo 4.2.0 fly body:
  36 disjoint leg MNs (ThC pro/ret, CTr lev/dep, FTi flex/ext) + TTMn_L/R -> MuJoCo
  -> CO/CS/HP/tactile/haltere/wing -> VNC sensory -> AN/SA -> Brain.

ZERO thorax righting spring, ZERO fwd_thrust shortcut, ZERO yaw_torque shortcut,
ZERO magic jump impulse, ZERO hand-coded CPG oscillators, ZERO backprop, ZERO weight edits.

5 causal arms (`B = 16` flies, `1,500 ms` = `750` x `2.0 ms` frames, slip `t = 700..900 ms`):
  1. intact_sfa_0.00
  2. intact_sfa_0.05
  3. intact_sfa_0.15
  4. an_plus_sa_silenced_sfa_0.05  (silence_idx = AN + SA)
  5. proprio_open_loop_sfa_0.05    (frozen resting proprioception from frame 0)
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
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.job52_rosters import LEGS
from v3.engine.embodied_fly_v3 import (
    EmbodiedFlyV3Body,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v3_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_04_embodied_3dof_walking_and_an_feedback.json"

GE = 0.0053
GI = 0.0080
FRAME_STEPS = 20          # 2.0 ms physics frame (dt = 0.1 ms)
DUR_MS = 1500.0
SLIP_START_MS = 700.0
SLIP_END_MS = 900.0
SLIP_FY_BW = 0.45
SLIP_TAUZ_BW = 0.50
DS_FRAMES = 5             # 10 ms downsampling for compact saved traces (750 -> 150 bins)


def _smooth_gauss(x: np.ndarray, bin_ms: float = 10.0, sigma_ms: float = 15.0) -> np.ndarray:
    half = int(round(3.0 * sigma_ms / bin_ms))
    t = np.arange(-half, half + 1, dtype=np.float64) * bin_ms
    k = np.exp(-0.5 * (t / sigma_ms) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if np.isfinite(c) else 0.0


def _tripod_cycles(tri_sm: np.ndarray, hyst_hz: float = 5.0) -> float:
    st, flips = 0, 0
    for v in tri_sm:
        ns = 1 if (st <= 0 and v > hyst_hz) else (-1 if (st >= 0 and v < -hyst_hz) else st)
        if st != 0 and ns != st:
            flips += 1
        st = ns
    return float(flips / 2.0)


@torch.no_grad()
def _run_arm(
    arm_name: str,
    delta_g_sfa: float,
    silence_mode: str,
    open_loop: bool,
    n: int,
    csrs: dict[str, Any],
    ro32: dict[str, Any],
    dev: torch.device,
    n_flies: int = 16,
    seed: int = 4101,
) -> dict[str, Any]:
    B = n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))  # 750
    n_ds = n_frames // DS_FRAMES         # 150 (10 ms bins)

    if silence_mode == "an_sa":
        silence = np.unique(np.concatenate([ro32["an_idx"], ro32["sa_idx"]]))
    else:
        silence = None

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro32["vnc_sfa_idx"] if delta_g_sfa > 0.0 else None,
        silence_idx=silence,
        device=dev, seed=seed,
    )

    odn1_idx = ro32["dn"]["oDN1"]
    bdn2_idx = ro32["dn"]["BDN2"]
    sens_idx = ro32["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all = torch.tensor(np.concatenate([odn1_idx, bdn2_idx, sens_idx]).astype(np.int64), dtype=torch.int64, device=dev)
    n_od = len(odn1_idx)
    n_bd = len(bdn2_idx)
    o_sens = n_od + n_bd

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro32["mn36_order"]]
    ttmn_l_t = torch.tensor(ro32["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro32["TTMn_R"], dtype=torch.int64, device=dev)
    hub_tensors = {
        "MDN": torch.tensor(ro32["dn"]["MDN"], dtype=torch.int64, device=dev),
        "DNa02": torch.tensor(ro32["dn"]["DNa02"], dtype=torch.int64, device=dev),
        "DNa03": torch.tensor(ro32["DNa03"], dtype=torch.int64, device=dev),
        "DNp09": torch.tensor(ro32["dn"]["DNp09"], dtype=torch.int64, device=dev),
        "GF": torch.tensor(ro32["hubs"]["GF_DNp01"], dtype=torch.int64, device=dev) if "GF_DNp01" in ro32["hubs"] else ttmn_l_t,
        "AN": torch.tensor(ro32["an_idx"], dtype=torch.int64, device=dev),
    }

    hub_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in hub_tensors}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    # Full-resolution kinematic accumulators
    x_start = np.zeros(B, dtype=np.float64)
    path_fwd = np.zeros(B, dtype=np.float64)
    spd_acc = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    tripod_acc = np.zeros(B, dtype=np.float64)
    slip_peak_roll = np.zeros(B, dtype=np.float64)
    post_roll_acc = np.zeros(B, dtype=np.float64)
    post_frames = 0
    max_z_mm = np.zeros(B, dtype=np.float64)

    # 10 ms downsampled traces: mean & lane 0
    ds_com = np.zeros((n_ds, B, 3), dtype=np.float32)
    ds_rpy = np.zeros((n_ds, B, 3), dtype=np.float32)
    ds_tf = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_ang = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_pro = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_ret = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_spd = np.zeros((n_ds, B), dtype=np.float32)

    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    with EmbodiedFlyV3Body(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        rest_sr = obs_v3_to_sensory_rates_hz(prev_obs)
        rest_sens_mat = build_v3_sensory_rate_matrix(rest_sr, ro32["poi_group_pos"], n_sens, B, LEGS)

        for fi in range(n_frames):
            t_ms = fi * fms
            # Proprioceptive feedback -> VNC sensory neurons (frozen at rest for open-loop control)
            if open_loop:
                sens_mat = rest_sens_mat
            else:
                sr = obs_v3_to_sensory_rates_hz(prev_obs)
                sens_mat = build_v3_sensory_rate_matrix(sr, ro32["poi_group_pos"], n_sens, B, LEGS)

            rates_np = np.zeros((o_sens + n_sens, B), dtype=np.float32)
            rates_np[:n_od, :] = 250.0
            rates_np[n_od:o_sens, :] = 200.0
            rates_np[o_sens:, :] = sens_mat
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_np).to(dev), zero_refractory_on_active=True)

            f_mn = torch.zeros((B, 36), dtype=torch.float32, device=dev)
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_mn[:, mi].add_(sf.index_select(0, mt).mean(0))
                for hk, ht in hub_tensors.items():
                    hub_acc[hk].add_(sf.index_select(0, ht).mean(0))

            mn_hz = (f_mn / frame_s).cpu().numpy()
            cmds[:, 0:36] = mn_hz
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()

            # Explicit lateral slip perturbation ONLY during t = 700..900 ms
            pert.fill(0.0)
            if SLIP_START_MS <= t_ms < SLIP_END_MS:
                pert[:, 1] = SLIP_FY_BW
                pert[:, 3] = SLIP_TAUZ_BW

            obs = body.step(cmds, pert)
            prev_obs = obs

            spd_now = obs[:, 59].astype(np.float64)
            path_fwd += spd_now * frame_s
            spd_acc += spd_now
            up_acc += obs[:, 54].astype(np.float64)
            max_z_mm = np.maximum(max_z_mm, obs[:, 50].astype(np.float64))

            # Tripod stance index: exactly (T1L,T2R,T3L) XOR (T1R,T2L,T3R) dominant
            tf = obs[:, 36:42] > 0.02
            ta_on = tf[:, 0].astype(int) + tf[:, 3].astype(int) + tf[:, 4].astype(int)
            tb_on = tf[:, 1].astype(int) + tf[:, 2].astype(int) + tf[:, 5].astype(int)
            tripod_acc += (((ta_on >= 2) & (tb_on <= 1)) | ((tb_on >= 2) & (ta_on <= 1))).astype(np.float64)

            abs_roll_deg = np.abs(np.rad2deg(obs[:, 51].astype(np.float64)))
            if SLIP_START_MS <= t_ms < SLIP_END_MS:
                slip_peak_roll = np.maximum(slip_peak_roll, abs_roll_deg)
            elif t_ms >= 1100.0:
                post_roll_acc += abs_roll_deg
                post_frames += 1

            bi = fi // DS_FRAMES
            if bi < n_ds:
                ds_com[bi] += obs[:, 48:51] / DS_FRAMES
                ds_rpy[bi] += obs[:, 51:54] / DS_FRAMES
                ds_tf[bi] += obs[:, 36:42] / DS_FRAMES
                ds_thc_ang[bi] += obs[:, 0:18:3] / DS_FRAMES
                ds_thc_pro[bi] += mn_hz[:, 0:36:6] / DS_FRAMES
                ds_thc_ret[bi] += mn_hz[:, 1:36:6] / DS_FRAMES
                ds_spd[bi] += obs[:, 59] / DS_FRAMES

    dx_mm = (prev_obs[:, 48].astype(np.float64) - x_start)
    mean_spd = spd_acc / n_frames
    upright_frac = up_acc / n_frames
    tripod_frac = tripod_acc / n_frames
    post_roll = post_roll_acc / max(1, post_frames)

    # ThC alternation metrics from 10 ms bins (after 250 ms burn-in -> bins 25..150)
    pr_r0, lr_r0, t13_r0, cyc_list = [], [], [], []
    for b in range(B):
        pls, prs = [], []
        for li in range(6):
            sp_ = _smooth_gauss(ds_thc_pro[25:, b, li])
            sr_ = _smooth_gauss(ds_thc_ret[25:, b, li])
            pls.append(_safe_corr(sp_, sr_))
            prs.append(sp_)
        pr_r0.append(float(np.mean(pls)))
        lr_r0.append(float(np.mean([_safe_corr(prs[0], prs[1]), _safe_corr(prs[2], prs[3]), _safe_corr(prs[4], prs[5])])))
        t13_r0.append(float(np.mean([_safe_corr(prs[0], prs[4]), _safe_corr(prs[1], prs[5])])))
        ta = np.mean([ds_thc_pro[25:, b, li] - ds_thc_ret[25:, b, li] for li in (0, 3, 4)], axis=0)
        tb = np.mean([ds_thc_pro[25:, b, li] - ds_thc_ret[25:, b, li] for li in (1, 2, 5)], axis=0)
        cyc_list.append(_tripod_cycles(_smooth_gauss(ta - tb)))

    dur_s = DUR_MS * 1e-3
    hubs_out = {}
    for hk, hv in hub_acc.items():
        vals = (hv / dur_s).cpu().numpy().astype(np.float64)
        hubs_out[f"{hk}_mean"] = float(vals.mean())
        hubs_out[f"{hk}_sd"] = float(vals.std(ddof=1))
        hubs_out[f"{hk}_trials"] = [float(x) for x in vals]
    pop_vals = (pop_acc / dur_s).cpu().numpy().astype(np.float64)

    finite_ok = bool(np.all(np.isfinite(ds_com)) and np.all(np.isfinite(ds_rpy)) and float(max_z_mm.max()) < 50.0)
    print(
        f"  [{arm_name:28s}] dx={dx_mm.mean():+5.2f}mm path={path_fwd.mean():+5.2f}mm spd={mean_spd.mean():+5.2f}mm/s "
        f"| up={upright_frac.mean():.3f} roll_pk={slip_peak_roll.mean():5.1f}°->post={post_roll.mean():5.1f}° "
        f"| cyc={np.mean(cyc_list):4.1f} pr={np.mean(pr_r0):+.3f} LR={np.mean(lr_r0):+.3f} "
        f"| MDN={hubs_out['MDN_mean']:4.1f} DNa02={hubs_out['DNa02_mean']:4.1f} pop={pop_vals.mean():.2f}",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "delta_g_sfa": delta_g_sfa,
        "silence_mode": silence_mode,
        "open_loop": open_loop,
        "finite_and_bounded": finite_ok,
        "max_z_mm_global": float(max_z_mm.max()),
        "pop_hz_mean": float(pop_vals.mean()),
        "dx_mm_mean": float(dx_mm.mean()),
        "dx_mm_sd": float(dx_mm.std(ddof=1)),
        "dx_mm_trials": [float(x) for x in dx_mm],
        "path_fwd_mm_mean": float(path_fwd.mean()),
        "path_fwd_mm_sd": float(path_fwd.std(ddof=1)),
        "path_fwd_mm_trials": [float(x) for x in path_fwd],
        "fwd_speed_mm_s_mean": float(mean_spd.mean()),
        "fwd_speed_mm_s_trials": [float(x) for x in mean_spd],
        "upright_frac_mean": float(upright_frac.mean()),
        "upright_frac_trials": [float(x) for x in upright_frac],
        "tripod_stance_frac_mean": float(tripod_frac.mean()),
        "slip_peak_roll_deg_mean": float(slip_peak_roll.mean()),
        "post_slip_roll_deg_mean": float(post_roll.mean()),
        "post_slip_roll_deg_trials": [float(x) for x in post_roll],
        "thc_pro_ret_r0_mean": float(np.mean(pr_r0)),
        "thc_lr_r0_mean": float(np.mean(lr_r0)),
        "thc_t13_r0_mean": float(np.mean(t13_r0)),
        "thc_full_cycles_mean": float(np.mean(cyc_list)),
        "thc_full_cycles_trials": [float(x) for x in cyc_list],
        "brain_hubs": hubs_out,
        "traces_10ms": {
            "com_mean_mm": np.round(ds_com.mean(axis=1), 3).tolist(),
            "com_lane0_mm": np.round(ds_com[:, 0, :], 3).tolist(),
            "rpy_mean_rad": np.round(ds_rpy.mean(axis=1), 4).tolist(),
            "tars_bw_lane0": np.round(ds_tf[:, 0, :], 3).tolist(),
            "thc_ang_lane0_rad": np.round(ds_thc_ang[:, 0, :], 4).tolist(),
            "thc_pro_mean_hz": np.round(ds_thc_pro.mean(axis=1), 2).tolist(),
            "thc_ret_mean_hz": np.round(ds_thc_ret.mean(axis=1), 2).tolist(),
            "fwd_speed_mean_mm_s": np.round(ds_spd.mean(axis=1), 2).tolist(),
        },
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.04] Loading MaleCNS v1.0 min_w=1 + Job 55 3-DoF rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro32 = load_v32_embodied_rosters(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    n = int(raw["n_neurons"])
    print(f"[V3.04] Rosters: {ro32['meta']}", flush=True)

    specs = [
        ("intact_sfa_0.00", 0.00, "none", False, 4101),
        ("intact_sfa_0.05", 0.05, "none", False, 4102),
        ("intact_sfa_0.15", 0.15, "none", False, 4103),
        ("an_plus_sa_silenced_sfa_0.05", 0.05, "an_sa", False, 4104),
        ("proprio_open_loop_sfa_0.05", 0.05, "none", True, 4105),
    ]
    arms = {name: _run_arm(name, sfa, sm, ol, n, csrs, ro32, dev, seed=sd) for name, sfa, sm, ol, sd in specs}

    # Key causal Welch/exact stats
    a00 = arms["intact_sfa_0.00"]
    a05 = arms["intact_sfa_0.05"]
    a15 = arms["intact_sfa_0.15"]
    aan = arms["an_plus_sa_silenced_sfa_0.05"]
    aol = arms["proprio_open_loop_sfa_0.05"]
    stats_out = {
        "sfa005_vs_sfa000_cycles": welch_or_exact(a05["thc_full_cycles_trials"], a00["thc_full_cycles_trials"]),
        "sfa015_vs_sfa000_cycles": welch_or_exact(a15["thc_full_cycles_trials"], a00["thc_full_cycles_trials"]),
        "sfa005_vs_sfa000_path_fwd": welch_or_exact(a05["path_fwd_mm_trials"], a00["path_fwd_mm_trials"]),
        "sfa005_vs_an_silenced_MDN": welch_or_exact(a05["brain_hubs"]["MDN_trials"], aan["brain_hubs"]["MDN_trials"]),
        "sfa005_vs_an_silenced_DNa02": welch_or_exact(a05["brain_hubs"]["DNa02_trials"], aan["brain_hubs"]["DNa02_trials"]),
        "sfa005_vs_an_silenced_path_fwd": welch_or_exact(a05["path_fwd_mm_trials"], aan["path_fwd_mm_trials"]),
        "sfa005_vs_open_loop_MDN": welch_or_exact(a05["brain_hubs"]["MDN_trials"], aol["brain_hubs"]["MDN_trials"]),
        "sfa005_vs_open_loop_path_fwd": welch_or_exact(a05["path_fwd_mm_trials"], aol["path_fwd_mm_trials"]),
        "sfa005_vs_open_loop_post_roll": welch_or_exact(a05["post_slip_roll_deg_trials"], aol["post_slip_roll_deg_trials"]),
    }

    out = {
        "schema_version": "exp_v3_04_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32_3dof_zero_shortcut",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI, "dur_ms": DUR_MS, "frame_steps": FRAME_STEPS,
            "slip_window_ms": [SLIP_START_MS, SLIP_END_MS], "slip_fy_bw": SLIP_FY_BW, "slip_tauz_bw": SLIP_TAUZ_BW,
            "oDN1_hz": 250.0, "BDN2_hz": 200.0,
        },
        "rosters_meta": ro32["meta"],
        "arms": arms,
        "stats": stats_out,
        "all_finite_bounded": all(a["finite_and_bounded"] for a in arms.values()),
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.04] ALL_BOUNDED={out['all_finite_bounded']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
