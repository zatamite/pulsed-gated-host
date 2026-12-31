"""Volume 3 V3.2b (exp_v3_07): Full B=16 Confirmed Embodied Walking & T1L Grooming.

Zero-shortcut charter (strictly enforced):
  - @torch.no_grad(), zero backprop, zero per-edge weight edits, zero DC subtraction,
    zero thorax righting/thrust/yaw/jump shortcuts, zero `groom_hz` flag hack, zero CPGs.
  - Global biophysical laws only:
      * Turrigiano unsupervised surface-area R_in scaling on `vnc_motor` (`alpha=0.85`,
        clamped `[0.3, 10.0]`, vs `alpha=0.00` raw-connectome reference arms!).
      * Henneman recruitment-ordered pool readout applied identically to all 36 MN pools
        (`top2` vs `rms` vs `mean`).
      * Quiet global sensory transducer gain `sens_gain = 0.05`.
      * Hill/Michaelis-Menten muscle saturation `K_half_hz = 50.0 Hz`.

Part A — Embodied Forward Walking (`1,500 ms`, `B=16` flies/arm, `oDN1=350 + BDN2=250 + DNg16=300`):
  1. `walk_intact_best`           (alpha=0.85, top2, gi=0.0062, sfa=0.10, closed-loop)
  2. `walk_sfa_0.00_ctrl`         (alpha=0.85, top2, gi=0.0062, sfa=0.00)
  3. `walk_an_plus_sa_silenced`   (alpha=0.85, top2, gi=0.0062, sfa=0.10, AN+SA silenced)
  4. `walk_proprio_open_loop`     (alpha=0.85, top2, gi=0.0062, sfa=0.10, frozen rest proprio)
  5. `walk_no_dn_standing_ctrl`   (alpha=0.85, top2, gi=0.0062, sfa=0.10, zero DN drive)
  6. `walk_raw_a0_rms_ctrl`       (alpha=0.00, rms,  gi=0.0065, sfa=0.10, raw connectome ref)
  7. `walk_raw_a0_mean_ctrl`      (alpha=0.00, mean, gi=0.0065, sfa=0.10, raw baseline ref)

Part B — Embodied T1L Eye Grooming (`1,000 ms`, `B=16` flies/arm, `BM_InOm_L=50 + DNg12_all=200 + DNg16=300`):
  1. `groom_intact_best`          (alpha=0.85, top2, gi=0.0062, sfa=0.00, closed-loop)
  2. `groom_nodust_ctrl`          (alpha=0.85, top2, gi=0.0062, sfa=0.00, zero drive)
  3. `groom_an_plus_sa_silenced`  (alpha=0.85, top2, gi=0.0062, sfa=0.00, AN+SA silenced)
  4. `groom_proprio_open_loop`    (alpha=0.85, top2, gi=0.0062, sfa=0.00, frozen rest proprio)
  5. `groom_raw_a0_top2_ctrl`     (alpha=0.00, top2, gi=0.0065, sfa=0.00, raw connectome ref)

Saves compact 10 ms full 18-DoF articulated traces for V3.3 (v8.0) live 3D web playback.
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

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_07_v32b_confirmed_walk_and_groom.json"

FRAME_STEPS = 20          # 2.0 ms frame (dt = 0.1 ms)
DS_FRAMES = 5             # 10 ms trace bins
N_FLIES = 16
WALK_DUR_MS = 1500.0
GROOM_DUR_MS = 1000.0
SENS_GAIN = 0.05
GE = 0.0053
GI_A85 = 0.0062
GI_A0 = 0.0065
ALPHA_RIN = 0.85

WALK_DRIVES = {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}
GROOM_DRIVES = {"BM_InOm_L": 50.0, "DNg12_all": 200.0, "DNg16": 300.0}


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


def _scale_csr_rows_by_motor_rin(raw: dict[str, Any], alpha: float, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device), {"alpha": 0.0, "deg_med": 0.0, "scale_min": 1.0, "scale_max": 1.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** alpha, 0.3, 10.0).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha),
        "deg_med": deg_med,
        "scale_min": float(scale[vm].min()),
        "scale_med": float(np.median(scale[vm])),
        "scale_max": float(scale[vm].max()),
    }
    print(f"  [R_in scaling] {meta}", flush=True)
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device), meta


def _pool_readout(pool_counts: torch.Tensor, frame_s: float, mode: str) -> torch.Tensor:
    rates = pool_counts / frame_s
    if mode == "mean":
        return rates.mean(dim=0)
    if mode == "rms":
        return torch.sqrt((rates * rates).mean(dim=0) + 1e-12)
    if mode == "top2":
        k = min(2, int(rates.shape[0]))
        return torch.topk(rates, k=k, dim=0).values.mean(dim=0)
    raise ValueError(f"Unknown readout mode: {mode}")


def _build_drive_table(ro: dict[str, Any]) -> dict[str, np.ndarray]:
    ed = ro["extra_dns"]
    return {
        "oDN1": ro["dn"]["oDN1"],
        "BDN2": ro["dn"]["BDN2"],
        "DNg16": ed["DNg16"],
        "DNg12_all": ed["DNg12_all"],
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
    mode_tag: str,
    arm_specs: list[dict[str, Any]],
    dur_ms: float,
    ge: float,
    gi: float,
    delta_g_sfa: float,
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
    n_frames = int(round(dur_ms / fms))
    n_ds = n_frames // DS_FRAMES

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    sil_idx = np.unique(np.concatenate([ro["an_idx"], ro["sa_idx"]])) if silence_an_sa else None
    params = V3Params(mode="coba", g_unit_e=ge, g_unit_i=gi, delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro["vnc_sfa_idx"] if delta_g_sfa > 0.0 else None,
        silence_idx=sil_idx,
        device=dev, seed=seed,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro["mn36_order"]]
    ttmn_l_t = torch.tensor(ro["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro["TTMn_R"], dtype=torch.int64, device=dev)
    adn_t = torch.tensor(ro["aDN"], dtype=torch.int64, device=dev)
    mdn_t = torch.tensor(ro["dn"]["MDN"], dtype=torch.int64, device=dev)
    dna02_t = torch.tensor(ro["dn"]["DNa02"], dtype=torch.int64, device=dev)
    an_t = torch.tensor(ro["an_idx"], dtype=torch.int64, device=dev)

    x_start = np.zeros(B, dtype=np.float64)
    path_fwd = np.zeros(B, dtype=np.float64)
    spd_acc = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    tripod_acc = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)

    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    mdn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    dna02_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    an_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    # Full 18-DoF articulated 10 ms traces for V3.3 (v8.0) playback
    save_flags = [bool(sp.get("save_traces", False)) for sp in arm_specs]
    need_trace = any(save_flags)
    if need_trace:
        ds_com = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_rpy = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_jpos = np.zeros((n_ds, B, 18), dtype=np.float32)
        ds_tf = np.zeros((n_ds, B, 6), dtype=np.float32)
        ds_prox = np.zeros((n_ds, B), dtype=np.float32)
        ds_mn = np.zeros((n_ds, B, 36), dtype=np.float32)
    ds_thc_pro = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_ret = np.zeros((n_ds, B, 6), dtype=np.float32)

    ol_flags = np.array([bool(sp.get("open_loop", False)) for sp in arm_specs for _ in range(N_FLIES)], dtype=bool)
    readout_modes = [str(sp["readout"]) for sp in arm_specs]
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
                mdn_acc.add_(sf.index_select(0, mdn_t).mean(0))
                dna02_acc.add_(sf.index_select(0, dna02_t).mean(0))
                an_acc.add_(sf.index_select(0, an_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))

            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                cache: dict[str, np.ndarray] = {}
                for ai, rmode in enumerate(readout_modes):
                    if rmode not in cache:
                        cache[rmode] = _pool_readout(f_counts[mi], frame_s, rmode).cpu().numpy()
                    b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
                    mn_hz[b0:b1, mi] = cache[rmode][b0:b1]

            cmds[:, 0:36] = mn_hz
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()
            obs = body.step(cmds, pert)
            prev_obs = obs

            spd_now = obs[:, 59].astype(np.float64)
            path_fwd += spd_now * frame_s
            spd_acc += spd_now
            up_acc += obs[:, 54].astype(np.float64)
            roll_max = np.maximum(roll_max, np.abs(np.rad2deg(obs[:, 51].astype(np.float64))))
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))
            tf = obs[:, 36:42] > 0.02
            ta_on = tf[:, 0].astype(int) + tf[:, 3].astype(int) + tf[:, 4].astype(int)
            tb_on = tf[:, 1].astype(int) + tf[:, 2].astype(int) + tf[:, 5].astype(int)
            tripod_acc += (((ta_on >= 2) & (tb_on <= 1)) | ((tb_on >= 2) & (ta_on <= 1))).astype(np.float64)
            prox = obs[:, 55].astype(np.float64)
            prox_max = np.maximum(prox_max, prox)
            prox_acc += prox
            mn_acc += mn_hz

            bi = fi // DS_FRAMES
            if bi < n_ds:
                ds_thc_pro[bi] += mn_hz[:, 0:36:6] / DS_FRAMES
                ds_thc_ret[bi] += mn_hz[:, 1:36:6] / DS_FRAMES
                if need_trace:
                    ds_com[bi] += obs[:, 48:51] / DS_FRAMES
                    ds_rpy[bi] += obs[:, 51:54] / DS_FRAMES
                    ds_jpos[bi] += obs[:, 0:18] / DS_FRAMES
                    ds_tf[bi] += obs[:, 36:42] / DS_FRAMES
                    ds_prox[bi] += obs[:, 55] / DS_FRAMES
                    ds_mn[bi] += mn_hz / DS_FRAMES

    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    dur_s = dur_ms * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    adn_hz = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    mdn_hz = (mdn_acc / dur_s).cpu().numpy().astype(np.float64)
    dna02_hz = (dna02_acc / dur_s).cpu().numpy().astype(np.float64)
    an_hz = (an_acc / dur_s).cpu().numpy().astype(np.float64)
    mn_mean = mn_acc / n_frames
    burn = min(25, n_ds // 4)

    out_arms: dict[str, Any] = {}
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        cyc, pr_list, lr_list = [], [], []
        for b in range(b0, b1):
            pls, prs = [], []
            for li in range(6):
                sp_ = _smooth_gauss(ds_thc_pro[burn:, b, li])
                sr_ = _smooth_gauss(ds_thc_ret[burn:, b, li])
                pls.append(_safe_corr(sp_, sr_))
                prs.append(sp_)
            pr_list.append(float(np.mean(pls)))
            lr_list.append(float(np.mean([_safe_corr(prs[0], prs[1]), _safe_corr(prs[2], prs[3]), _safe_corr(prs[4], prs[5])])))
            ta = np.mean([ds_thc_pro[burn:, b, li] - ds_thc_ret[burn:, b, li] for li in (0, 3, 4)], axis=0)
            tb = np.mean([ds_thc_pro[burn:, b, li] - ds_thc_ret[burn:, b, li] for li in (1, 2, 5)], axis=0)
            cyc.append(_tripod_cycles(_smooth_gauss(ta - tb)))

        leg_rates = {}
        for li, leg in enumerate(LEGS):
            m = mn_mean[b0:b1, li * 6:(li + 1) * 6].mean(axis=0)
            leg_rates[leg] = {
                "ThC_pro": float(m[0]), "ThC_ret": float(m[1]),
                "CTr_lev": float(m[2]), "CTr_dep_full": float(m[3]),
                "FTi_flex": float(m[4]), "FTi_ext": float(m[5]),
            }

        finite_ok = bool(np.all(np.isfinite(dx_mm[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec: dict[str, Any] = {
            "arm": sp["name"],
            "drives": sp["drives"],
            "readout": sp["readout"],
            "alpha_rin": alpha_rin,
            "ge": ge, "gi": gi, "delta_g_sfa": delta_g_sfa, "sens_gain": SENS_GAIN,
            "an_sa_silenced": silence_an_sa,
            "open_loop": bool(sp.get("open_loop", False)),
            "finite_and_bounded": finite_ok,
            "max_z_mm_global": float(max_z[b0:b1].max()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "dx_mm_sd": float(dx_mm[b0:b1].std(ddof=1)),
            "dx_mm_trials": [float(x) for x in dx_mm[b0:b1]],
            "path_fwd_mm_mean": float(path_fwd[b0:b1].mean()),
            "path_fwd_mm_sd": float(path_fwd[b0:b1].std(ddof=1)),
            "path_fwd_mm_trials": [float(x) for x in path_fwd[b0:b1]],
            "fwd_speed_mm_s_mean": float((spd_acc[b0:b1] / n_frames).mean()),
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "upright_frac_trials": [float(x) for x in (up_acc[b0:b1] / n_frames)],
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "tripod_stance_frac_mean": float((tripod_acc[b0:b1] / n_frames).mean()),
            "thc_cycles_mean": float(np.mean(cyc)),
            "thc_cycles_sd": float(np.std(cyc, ddof=1)),
            "thc_cycles_trials": [float(x) for x in cyc],
            "thc_pro_ret_r0_mean": float(np.mean(pr_list)),
            "thc_lr_r0_mean": float(np.mean(lr_list)),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_max_sd": float(prox_max[b0:b1].std(ddof=1)),
            "t1l_prox_max_trials": [float(x) for x in prox_max[b0:b1]],
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "t1l_prox_mean_trials": [float(x) for x in (prox_acc[b0:b1] / n_frames)],
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "aDN_hz_trials": [float(x) for x in adn_hz[b0:b1]],
            "MDN_hz_mean": float(mdn_hz[b0:b1].mean()),
            "DNa02_hz_mean": float(dna02_hz[b0:b1].mean()),
            "AN_hz_mean": float(an_hz[b0:b1].mean()),
            "leg_mn_rates_hz": leg_rates,
        }
        if save_flags[ai]:
            # Pick median-representative fly lane within slice [b0:b1] for honest visualization
            metric = dx_mm[b0:b1] if mode_tag == "walk" else prox_max[b0:b1]
            med_lane = b0 + int(np.argsort(metric)[len(metric) // 2])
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
            f"  [{mode_tag} {sp['name']:26s}] dx={rec['dx_mm_mean']:+5.2f}±{rec['dx_mm_sd']:.2f} "
            f"up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° cyc={rec['thc_cycles_mean']:4.1f} "
            f"| pmax={rec['t1l_prox_max_mean']:.3f}±{rec['t1l_prox_max_sd']:.3f} aDN={rec['aDN_hz_mean']:5.1f} "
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

    print("[V3.07] Loading MaleCNS v1.0 min_w=1 + V3.2b rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt = _build_drive_table(ro)
    n = int(raw["n_neurons"])

    csrs_a85, rin_meta_a85 = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    walk_arms: dict[str, Any] = {}
    groom_arms: dict[str, Any] = {}

    print("[V3.07] Part A — Walking (B=16/arm, 1,500 ms, alpha=0.85 core)...", flush=True)
    walk_arms.update(_run_group("wk_a85_sfa10_core", "WK", [
        {"name": "walk_intact_best", "drives": WALK_DRIVES, "readout": "top2", "save_traces": True},
        {"name": "walk_proprio_open_loop", "drives": WALK_DRIVES, "readout": "top2", "open_loop": True},
        {"name": "walk_no_dn_standing_ctrl", "drives": {}, "readout": "top2", "save_traces": True},
    ], WALK_DUR_MS, GE, GI_A85, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 5101))
    walk_arms.update(_run_group("wk_a85_sfa00", "WK", [
        {"name": "walk_sfa_0.00_ctrl", "drives": WALK_DRIVES, "readout": "top2"},
    ], WALK_DUR_MS, GE, GI_A85, 0.00, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 5102))
    walk_arms.update(_run_group("wk_a85_an_sil", "WK", [
        {"name": "walk_an_plus_sa_silenced", "drives": WALK_DRIVES, "readout": "top2"},
    ], WALK_DUR_MS, GE, GI_A85, 0.10, ALPHA_RIN, True, n, csrs_a85, ro, dt, dev, 5103))

    print("[V3.07] Part B — Grooming (B=16/arm, 1,000 ms, alpha=0.85 core)...", flush=True)
    groom_arms.update(_run_group("gr_a85_core", "GR", [
        {"name": "groom_intact_best", "drives": GROOM_DRIVES, "readout": "top2", "save_traces": True},
        {"name": "groom_nodust_ctrl", "drives": {}, "readout": "top2", "save_traces": True},
        {"name": "groom_proprio_open_loop", "drives": GROOM_DRIVES, "readout": "top2", "open_loop": True},
    ], GROOM_DUR_MS, GE, GI_A85, 0.00, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 5201))
    groom_arms.update(_run_group("gr_a85_an_sil", "GR", [
        {"name": "groom_an_plus_sa_silenced", "drives": GROOM_DRIVES, "readout": "top2"},
    ], GROOM_DUR_MS, GE, GI_A85, 0.00, ALPHA_RIN, True, n, csrs_a85, ro, dt, dev, 5202))
    del csrs_a85

    csrs_a0, rin_meta_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, device=dev)
    print("[V3.07] Raw Connectome Reference Arms (alpha=0.00, gi=0.0065)...", flush=True)
    walk_arms.update(_run_group("wk_a0_raw_ref", "WK", [
        {"name": "walk_raw_a0_rms_ctrl", "drives": WALK_DRIVES, "readout": "rms", "save_traces": True},
        {"name": "walk_raw_a0_mean_ctrl", "drives": WALK_DRIVES, "readout": "mean"},
    ], WALK_DUR_MS, GE, GI_A0, 0.10, 0.0, False, n, csrs_a0, ro, dt, dev, 5104))
    groom_arms.update(_run_group("gr_a0_raw_ref", "GR", [
        {"name": "groom_raw_a0_top2_ctrl", "drives": GROOM_DRIVES, "readout": "top2"},
    ], GROOM_DUR_MS, GE, GI_A0, 0.00, 0.0, False, n, csrs_a0, ro, dt, dev, 5203))
    del csrs_a0

    wi = walk_arms["walk_intact_best"]
    ws0 = walk_arms["walk_sfa_0.00_ctrl"]
    wan = walk_arms["walk_an_plus_sa_silenced"]
    wol = walk_arms["walk_proprio_open_loop"]
    wnd = walk_arms["walk_no_dn_standing_ctrl"]
    wrm = walk_arms["walk_raw_a0_rms_ctrl"]
    wmn = walk_arms["walk_raw_a0_mean_ctrl"]

    gi_ = groom_arms["groom_intact_best"]
    gnd = groom_arms["groom_nodust_ctrl"]
    gan = groom_arms["groom_an_plus_sa_silenced"]
    gol = groom_arms["groom_proprio_open_loop"]
    gr0 = groom_arms["groom_raw_a0_top2_ctrl"]

    stats_out = {
        "walk_best_vs_nodn_dx": welch_or_exact(wi["dx_mm_trials"], wnd["dx_mm_trials"]),
        "walk_best_vs_nodn_path_fwd": welch_or_exact(wi["path_fwd_mm_trials"], wnd["path_fwd_mm_trials"]),
        "walk_best_vs_nodn_cycles": welch_or_exact(wi["thc_cycles_trials"], wnd["thc_cycles_trials"]),
        "walk_best_vs_sfa0_cycles": welch_or_exact(wi["thc_cycles_trials"], ws0["thc_cycles_trials"]),
        "walk_best_vs_sfa0_dx": welch_or_exact(wi["dx_mm_trials"], ws0["dx_mm_trials"]),
        "walk_best_vs_an_sil_dx": welch_or_exact(wi["dx_mm_trials"], wan["dx_mm_trials"]),
        "walk_best_vs_an_sil_up": welch_or_exact(wi["upright_frac_trials"], wan["upright_frac_trials"]),
        "walk_best_vs_open_loop_dx": welch_or_exact(wi["dx_mm_trials"], wol["dx_mm_trials"]),
        "walk_raw_rms_vs_raw_mean_dx": welch_or_exact(wrm["dx_mm_trials"], wmn["dx_mm_trials"]),
        "walk_best_vs_raw_mean_dx": welch_or_exact(wi["dx_mm_trials"], wmn["dx_mm_trials"]),
        "walk_best_vs_raw_rms_cycles": welch_or_exact(wi["thc_cycles_trials"], wrm["thc_cycles_trials"]),
        "groom_best_vs_nodust_prox_max": welch_or_exact(gi_["t1l_prox_max_trials"], gnd["t1l_prox_max_trials"]),
        "groom_best_vs_nodust_prox_mean": welch_or_exact(gi_["t1l_prox_mean_trials"], gnd["t1l_prox_mean_trials"]),
        "groom_best_vs_nodust_aDN": welch_or_exact(gi_["aDN_hz_trials"], gnd["aDN_hz_trials"]),
        "groom_best_vs_an_sil_prox_max": welch_or_exact(gi_["t1l_prox_max_trials"], gan["t1l_prox_max_trials"]),
        "groom_best_vs_open_loop_prox_max": welch_or_exact(gi_["t1l_prox_max_trials"], gol["t1l_prox_max_trials"]),
        "groom_best_vs_raw_a0_prox_max": welch_or_exact(gi_["t1l_prox_max_trials"], gr0["t1l_prox_max_trials"]),
    }

    all_bounded = all(a["finite_and_bounded"] for a in walk_arms.values()) and all(a["finite_and_bounded"] for a in groom_arms.values())
    out = {
        "schema_version": "exp_v3_07_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "params": {
            "g_unit_e": GE, "gi_a85": GI_A85, "gi_a0": GI_A0, "sens_gain": SENS_GAIN,
            "k_half_hz": 50.0, "splay_deg": 45.0, "n_flies_per_arm": N_FLIES,
            "walk_dur_ms": WALK_DUR_MS, "groom_dur_ms": GROOM_DUR_MS,
            "walk_drives": WALK_DRIVES, "groom_drives": GROOM_DRIVES,
            "rin_meta_a85": rin_meta_a85, "rin_meta_a0": rin_meta_a0,
        },
        "rosters_meta": ro["meta"],
        "part_a_walk": walk_arms,
        "part_b_groom": groom_arms,
        "stats": stats_out,
        "all_finite_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.07] ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
