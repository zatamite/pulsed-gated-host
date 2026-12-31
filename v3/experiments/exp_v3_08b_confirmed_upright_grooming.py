"""Volume 3 V3.2b (exp_v3_08b): Full B=16 Confirmed Upright T1L Eye Grooming.

Locks the winning configuration from `exp_v3_08_upright_grooming_screen.json`:
  - `drives = {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}` (unilateral left!)
  - `alpha_rin = 0.60`, clamped `[0.4, 5.0]` on `vnc_motor` (vs `alpha=0.00` raw reference!)
  - `ge = 0.0053, gi = 0.0075, delta_g_sfa = 0.00, sens_gain = 0.05, readout = "top2"`

5 causal arms (`B = 16` flies/arm, `1,000 ms`, strictly zero shortcuts):
  1. `groom_upright_intact_best`          (saves compact 10 ms 18-DoF traces for V3.3 v8.0)
  2. `groom_upright_nodust_ctrl`          (saves compact 10 ms traces)
  3. `groom_upright_an_plus_sa_silenced`  (AN + SA silenced)
  4. `groom_upright_proprio_open_loop`    (frozen resting proprioception)
  5. `groom_upright_raw_a0_ctrl`          (alpha=0.00, same drives/gi/sfa/readout)
"""

from __future__ import annotations

import argparse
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
from v3.engine.embodied_fly_v32b import (
    EmbodiedFlyV32bBody,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v32b_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_08b_confirmed_upright_grooming.json"

FRAME_STEPS = 20
DS_FRAMES = 5
N_FLIES = 16
DUR_MS = 1000.0
GE = 0.0053
GI = 0.0075
DELTA_G_SFA = 0.00
SENS_GAIN = 0.05
ALPHA_RIN = 0.60
CLAMP_LO, CLAMP_HI = 0.4, 5.0
BEST_DRIVES = {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}


def _scale_csr_rows_by_motor_rin(
    raw: dict[str, Any], alpha: float, lo: float, hi: float, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device), {"alpha": 0.0, "lo": 1.0, "hi": 1.0, "scale_min": 1.0, "scale_max": 1.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** alpha, lo, hi).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha), "lo": float(lo), "hi": float(hi), "deg_med": deg_med,
        "scale_min": float(scale[vm].min()), "scale_med": float(np.median(scale[vm])), "scale_max": float(scale[vm].max()),
    }
    print(f"  [R_in scaling] {meta}", flush=True)
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device), meta


def _pool_top2(pool_counts: torch.Tensor, frame_s: float) -> torch.Tensor:
    rates = pool_counts / frame_s
    k = min(2, int(rates.shape[0]))
    return torch.topk(rates, k=k, dim=0).values.mean(dim=0)


def _build_drive_table(raw: dict[str, Any], ro: dict[str, Any]) -> dict[str, np.ndarray]:
    nsd = raw["node_side"].astype(str)
    ed = ro["extra_dns"]
    dng12_all = ed["DNg12_all"]
    dng16 = ed["DNg16"]
    return {
        "DNg12_all_L": dng12_all[nsd[dng12_all] == "L"].astype(np.int64),
        "DNg16_L": dng16[nsd[dng16] == "L"].astype(np.int64),
        "BM_InOm_L": ro["BM_InOm_L"],
    }


def _pack_poi(arm_specs: list[dict[str, Any]], drive_table: dict[str, np.ndarray], sens_idx: np.ndarray):
    keys = sorted({k for sp in arm_specs for k in sp["drives"]})
    idx_to_row: dict[int, int] = {}
    drive_idx_list: list[int] = []
    for k in keys:
        for ix in drive_table[k]:
            ii = int(ix)
            if ii not in idx_to_row:
                idx_to_row[ii] = len(drive_idx_list)
                drive_idx_list.append(ii)
    drive_idx = np.array(drive_idx_list, dtype=np.int64)
    B = len(arm_specs) * N_FLIES
    base = np.zeros((len(drive_idx), B), dtype=np.float32)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        for k, hz in sp["drives"].items():
            for ix in drive_table[k]:
                base[idx_to_row[int(ix)], b0:b1] = np.maximum(base[idx_to_row[int(ix)], b0:b1], float(hz))
    return np.concatenate([drive_idx, sens_idx.astype(np.int64)], axis=0), base, len(drive_idx)


@torch.no_grad()
def _run_group(
    group_name: str,
    arm_specs: list[dict[str, Any]],
    alpha_rin: float,
    silence_an_sa: bool,
    n: int,
    csrs: dict[str, Any],
    ro: dict[str, Any],
    drive_table: dict[str, np.ndarray],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = len(arm_specs) * N_FLIES
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))
    n_ds = n_frames // DS_FRAMES

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    sil_idx = np.unique(np.concatenate([ro["an_idx"], ro["sa_idx"]])) if silence_an_sa else None
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        silence_idx=sil_idx, device=dev, seed=seed,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro["mn36_order"]]
    ttmn_l_t = torch.tensor(ro["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro["TTMn_R"], dtype=torch.int64, device=dev)
    adn_t = torch.tensor(ro["aDN"], dtype=torch.int64, device=dev)
    an_t = torch.tensor(ro["an_idx"], dtype=torch.int64, device=dev)

    x_start = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    duty_acc = np.zeros((B, 6), dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)
    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    an_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    save_flags = [bool(sp.get("save_traces", False)) for sp in arm_specs]
    need_trace = any(save_flags)
    if need_trace:
        ds_com = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_rpy = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_jpos = np.zeros((n_ds, B, 18), dtype=np.float32)
        ds_tf = np.zeros((n_ds, B, 6), dtype=np.float32)
        ds_prox = np.zeros((n_ds, B), dtype=np.float32)
        ds_mn = np.zeros((n_ds, B, 36), dtype=np.float32)

    ol_flags = np.array([bool(sp.get("open_loop", False)) for sp in arm_specs for _ in range(N_FLIES)], dtype=bool)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        rest_sens = build_v3_sensory_rate_matrix(obs_v32b_to_sensory_rates_hz(prev_obs, sens_gain=SENS_GAIN), ro["poi_group_pos"], n_sens, B, LEGS)
        for fi in range(n_frames):
            if np.all(ol_flags):
                sens_mat = rest_sens
            else:
                live_sens = build_v3_sensory_rate_matrix(obs_v32b_to_sensory_rates_hz(prev_obs, sens_gain=SENS_GAIN), ro["poi_group_pos"], n_sens, B, LEGS)
                if np.any(ol_flags):
                    sens_mat = live_sens.copy()
                    sens_mat[:, ol_flags] = rest_sens[:, ol_flags]
                else:
                    sens_mat = live_sens
            rates_buf[n_drive:, :] = sens_mat
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)

            f_counts = [torch.zeros((len(mt), B), dtype=torch.float32, device=dev) for mt in mn36_t]
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                adn_acc.add_(sf.index_select(0, adn_t).mean(0))
                an_acc.add_(sf.index_select(0, an_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))

            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                mn_hz[:, mi] = _pool_top2(f_counts[mi], frame_s).cpu().numpy()

            cmds[:, 0:36] = mn_hz
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()
            obs = body.step(cmds, pert)
            prev_obs = obs

            up_acc += obs[:, 54].astype(np.float64)
            roll_max = np.maximum(roll_max, np.abs(np.rad2deg(obs[:, 51].astype(np.float64))))
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))
            prox = obs[:, 55].astype(np.float64)
            prox_max = np.maximum(prox_max, prox)
            prox_acc += prox
            duty_acc += (obs[:, 36:42] > 0.02).astype(np.float64)
            mn_acc += mn_hz

            bi = fi // DS_FRAMES
            if need_trace and bi < n_ds:
                ds_com[bi] += obs[:, 48:51] / DS_FRAMES
                ds_rpy[bi] += obs[:, 51:54] / DS_FRAMES
                ds_jpos[bi] += obs[:, 0:18] / DS_FRAMES
                ds_tf[bi] += obs[:, 36:42] / DS_FRAMES
                ds_prox[bi] += obs[:, 55] / DS_FRAMES
                ds_mn[bi] += mn_hz / DS_FRAMES

    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    adn_hz = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    an_hz = (an_acc / dur_s).cpu().numpy().astype(np.float64)
    mn_mean = mn_acc / n_frames
    duty_mean = duty_acc / n_frames

    out_arms: dict[str, Any] = {}
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        leg_rates = {}
        tars_duty = {}
        for li, leg in enumerate(LEGS):
            m = mn_mean[b0:b1, li * 6:(li + 1) * 6].mean(axis=0)
            leg_rates[leg] = {
                "ThC_pro": float(m[0]), "ThC_ret": float(m[1]),
                "CTr_lev": float(m[2]), "CTr_dep_full": float(m[3]),
                "FTi_flex": float(m[4]), "FTi_ext": float(m[5]),
            }
            tars_duty[leg] = float(duty_mean[b0:b1, li].mean())
        finite_ok = bool(np.all(np.isfinite(prox_max[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec: dict[str, Any] = {
            "arm": sp["name"], "drives": sp["drives"], "readout": "top2",
            "alpha_rin": alpha_rin, "ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "sens_gain": SENS_GAIN,
            "an_sa_silenced": silence_an_sa, "open_loop": bool(sp.get("open_loop", False)),
            "finite_and_bounded": finite_ok,
            "max_z_mm_global": float(max_z[b0:b1].max()),
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_max_sd": float(prox_max[b0:b1].std(ddof=1)),
            "t1l_prox_max_trials": [float(x) for x in prox_max[b0:b1]],
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "t1l_prox_mean_sd": float((prox_acc[b0:b1] / n_frames).std(ddof=1)),
            "t1l_prox_mean_trials": [float(x) for x in (prox_acc[b0:b1] / n_frames)],
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "upright_frac_sd": float((up_acc[b0:b1] / n_frames).std(ddof=1)),
            "upright_frac_trials": [float(x) for x in (up_acc[b0:b1] / n_frames)],
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "aDN_hz_sd": float(adn_hz[b0:b1].std(ddof=1)),
            "aDN_hz_trials": [float(x) for x in adn_hz[b0:b1]],
            "AN_hz_mean": float(an_hz[b0:b1].mean()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "tarsal_duty_per_leg": tars_duty,
            "leg_mn_rates_hz": leg_rates,
        }
        if save_flags[ai]:
            med_lane = b0 + int(np.argsort(prox_max[b0:b1])[N_FLIES // 2])
            rec["traces_10ms"] = {
                "lane_global_idx": int(med_lane),
                "com_mean_mm": np.round(ds_com[:, b0:b1, :].mean(axis=1), 3).tolist(),
                "com_rep_mm": np.round(ds_com[:, med_lane, :], 3).tolist(),
                "rpy_rep_rad": np.round(ds_rpy[:, med_lane, :], 4).tolist(),
                "jpos_rep_rad": np.round(ds_jpos[:, med_lane, :], 4).tolist(),
                "tars_bw_rep": np.round(ds_tf[:, med_lane, :], 3).tolist(),
                "t1l_prox_mean": np.round(ds_prox[:, b0:b1].mean(axis=1), 4).tolist(),
                "t1l_prox_rep": np.round(ds_prox[:, med_lane], 4).tolist(),
                "mn36_rep_hz": np.round(ds_mn[:, med_lane, :], 1).tolist(),
            }
        out_arms[sp["name"]] = rec
        t1 = leg_rates["T1L"]
        print(
            f"  [GR {sp['name']:32s}] up={rec['upright_frac_mean']:.3f}±{rec['upright_frac_sd']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° "
            f"pmax={rec['t1l_prox_max_mean']:.3f}±{rec['t1l_prox_max_sd']:.3f} pmean={rec['t1l_prox_mean']:.3f} aDN={rec['aDN_hz_mean']:5.1f} "
            f"| T1L={t1['ThC_pro']:3.0f}/{t1['ThC_ret']:3.0f}/{t1['CTr_lev']:3.0f}/{t1['CTr_dep_full']:3.0f}/{t1['FTi_flex']:3.0f}/{t1['FTi_ext']:3.0f} | pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )
    print(f"  -> {group_name} (B={B}) done in {time.perf_counter() - t0:.1f}s", flush=True)
    del sim
    return out_arms


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)

    print("[V3.08b] Loading MaleCNS v1.0 min_w=1 + unilateral left grooming rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt = _build_drive_table(raw, ro)
    n = int(raw["n_neurons"])

    arms: dict[str, Any] = {}
    csrs_a60, rin_meta_a60 = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, lo=CLAMP_LO, hi=CLAMP_HI, device=dev)
    arms.update(_run_group("gr_up_a60_core", [
        {"name": "groom_upright_intact_best", "drives": BEST_DRIVES, "save_traces": True},
        {"name": "groom_upright_nodust_ctrl", "drives": {}, "save_traces": True},
        {"name": "groom_upright_proprio_open_loop", "drives": BEST_DRIVES, "open_loop": True},
    ], ALPHA_RIN, False, n, csrs_a60, ro, dt, dev, 5401))
    arms.update(_run_group("gr_up_a60_an_sil", [
        {"name": "groom_upright_an_plus_sa_silenced", "drives": BEST_DRIVES},
    ], ALPHA_RIN, True, n, csrs_a60, ro, dt, dev, 5402))
    del csrs_a60

    csrs_a0, rin_meta_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, lo=1.0, hi=1.0, device=dev)
    arms.update(_run_group("gr_up_raw_a0", [
        {"name": "groom_upright_raw_a0_ctrl", "drives": BEST_DRIVES},
    ], 0.0, False, n, csrs_a0, ro, dt, dev, 5403))
    del csrs_a0

    gb = arms["groom_upright_intact_best"]
    gn = arms["groom_upright_nodust_ctrl"]
    ga = arms["groom_upright_an_plus_sa_silenced"]
    go = arms["groom_upright_proprio_open_loop"]
    gr = arms["groom_upright_raw_a0_ctrl"]

    stats_out = {
        "best_vs_nodust_prox_max": welch_or_exact(gb["t1l_prox_max_trials"], gn["t1l_prox_max_trials"]),
        "best_vs_nodust_prox_mean": welch_or_exact(gb["t1l_prox_mean_trials"], gn["t1l_prox_mean_trials"]),
        "best_vs_nodust_up": welch_or_exact(gb["upright_frac_trials"], gn["upright_frac_trials"]),
        "best_vs_nodust_aDN": welch_or_exact(gb["aDN_hz_trials"], gn["aDN_hz_trials"]),
        "best_vs_an_sil_prox_max": welch_or_exact(gb["t1l_prox_max_trials"], ga["t1l_prox_max_trials"]),
        "best_vs_an_sil_up": welch_or_exact(gb["upright_frac_trials"], ga["upright_frac_trials"]),
        "best_vs_open_loop_prox_max": welch_or_exact(gb["t1l_prox_max_trials"], go["t1l_prox_max_trials"]),
        "best_vs_open_loop_up": welch_or_exact(gb["upright_frac_trials"], go["upright_frac_trials"]),
        "best_vs_raw_a0_prox_max": welch_or_exact(gb["t1l_prox_max_trials"], gr["t1l_prox_max_trials"]),
        "best_vs_raw_a0_up": welch_or_exact(gb["upright_frac_trials"], gr["upright_frac_trials"]),
        "best_vs_raw_a0_aDN": welch_or_exact(gb["aDN_hz_trials"], gr["aDN_hz_trials"]),
    }

    all_bounded = all(a["finite_and_bounded"] for a in arms.values())
    out = {
        "schema_version": "exp_v3_08b_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI, "delta_g_sfa": DELTA_G_SFA, "sens_gain": SENS_GAIN,
            "readout": "top2", "k_half_hz": 50.0, "n_flies_per_arm": N_FLIES, "dur_ms": DUR_MS,
            "drives": BEST_DRIVES, "rin_meta_a60": rin_meta_a60, "rin_meta_a0": rin_meta_a0,
        },
        "roster_counts": {k: int(len(v)) for k, v in dt.items()},
        "arms": arms,
        "stats": stats_out,
        "all_finite_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.08b] ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
