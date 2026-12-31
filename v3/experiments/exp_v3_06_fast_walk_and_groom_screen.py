"""Volume 3 V3.2b (exp_v3_06): Fast Batch-Packed Walking & Grooming Screen.

Uses the zero-shortcut splayed + bio-proportioned T1 Hill-saturated MuJoCo V3.2b body
(`mujoco_fly_v32b_worker.py`) and `CTr_dep_full` rosters (`load_v32b_embodied_rosters`).
ZERO backprop, ZERO weight edits, ZERO DC subtraction, ZERO thorax shortcuts,
ZERO groom_hz flag hack, ZERO CPG oscillators.

Batch-packed on RTX 5070 Ti so arms sharing (delta_g_sfa, g_ih_max) share one SpMM loop:
  - Part A (Walking, B=4 flies/arm, 1,200 ms): 10 arms packed into 4 GPU batches.
  - Part B (Grooming, B=4 flies/arm, 1,000 ms): 7 arms packed into 1 GPU batch.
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
from cx_utils import save_json_finite
from v2.engine.job52_rosters import LEGS
from v3.engine.embodied_fly_v32b import (
    EmbodiedFlyV32bBody,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v32b_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_06_fast_walk_and_groom_screen.json"

GE = 0.0053
GI = 0.0080
FRAME_STEPS = 20
WALK_DUR_MS = 1200.0
GROOM_DUR_MS = 1000.0
N_FLIES = 4


def _smooth_gauss(x: np.ndarray, bin_ms: float = 10.0, sigma_ms: float = 15.0) -> np.ndarray:
    half = int(round(3.0 * sigma_ms / bin_ms))
    t = np.arange(-half, half + 1, dtype=np.float64) * bin_ms
    k = np.exp(-0.5 * (t / sigma_ms) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def _tripod_cycles(tri_sm: np.ndarray, hyst_hz: float = 5.0) -> float:
    st, flips = 0, 0
    for v in tri_sm:
        ns = 1 if (st <= 0 and v > hyst_hz) else (-1 if (st >= 0 and v < -hyst_hz) else st)
        if st != 0 and ns != st:
            flips += 1
        st = ns
    return float(flips / 2.0)


def _build_drive_table(ro: dict[str, Any]) -> dict[str, np.ndarray]:
    ed = ro["extra_dns"]
    return {
        "oDN1": ro["dn"]["oDN1"],
        "BDN2": ro["dn"]["BDN2"],
        "DNp09": ro["dn"]["DNp09"],
        "DNg52": ed["DNg52"],
        "DNg16": ed["DNg16"],
        "DNg96": ed["DNg96"],
        "DNpe002": ed["DNpe002"],
        "BM_InOm_L": ro["BM_InOm_L"],
        "JO_L": ro["JO_L"],
        "DNge011_L": ed["DNge011_L"],
        "DNg11": ed["DNg11"],
    }


def _pack_poi_and_rates(
    arm_specs: list[dict[str, Any]],
    drive_table: dict[str, np.ndarray],
    sens_idx: np.ndarray,
    n_flies: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (poi_all_idx, base_drive_rates_np [n_drive, B], n_drive)."""
    keys = sorted({k for sp in arm_specs for k in sp["drives"]})
    # Build disjoint-safe mapping: each drive key gets its own slice in base rates if unique neurons,
    # or sum rates onto unique indices to avoid duplicate Poisson entries.
    idx_to_row: dict[int, int] = {}
    drive_idx_list: list[int] = []
    for k in keys:
        for ix in drive_table[k]:
            ii = int(ix)
            if ii not in idx_to_row:
                idx_to_row[ii] = len(drive_idx_list)
                drive_idx_list.append(ii)
    drive_idx = np.array(drive_idx_list, dtype=np.int64)
    B = len(arm_specs) * n_flies
    base = np.zeros((len(drive_idx), B), dtype=np.float32)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * n_flies, (ai + 1) * n_flies
        for k, hz in sp["drives"].items():
            for ix in drive_table[k]:
                row = idx_to_row[int(ix)]
                base[row, b0:b1] = np.maximum(base[row, b0:b1], float(hz))
    poi_all = np.concatenate([drive_idx, sens_idx.astype(np.int64)], axis=0)
    return poi_all, base, len(drive_idx)


@torch.no_grad()
def _run_packed_batch(
    batch_name: str,
    mode: str,
    arm_specs: list[dict[str, Any]],
    dur_ms: float,
    delta_g_sfa: float,
    g_ih_max: float,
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
    ds_frames = 5
    n_ds = n_frames // ds_frames

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi_and_rates(arm_specs, drive_table, sens_idx, N_FLIES)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0,
        g_ih_max=g_ih_max, tau_ih_ms=80.0, E_h=-30.0,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro["vnc_sfa_idx"] if delta_g_sfa > 0.0 else None,
        ih_idx=ro["vnc_sfa_idx"] if g_ih_max > 0.0 else None,
        device=dev, seed=seed,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro["mn36_order"]]
    ti_flx_t = torch.tensor(ro["ti_flx_only"]["T1L"], dtype=torch.int64, device=dev)
    acc_flx_t = torch.tensor(ro["acc_ti_flx_only"]["T1L"], dtype=torch.int64, device=dev)
    ttmn_l_t = torch.tensor(ro["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro["TTMn_R"], dtype=torch.int64, device=dev)
    adn_t = torch.tensor(ro["aDN"], dtype=torch.int64, device=dev)

    x_start = np.zeros(B, dtype=np.float64)
    path_fwd = np.zeros(B, dtype=np.float64)
    spd_acc = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    tars_duty_acc = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)
    ti_flx_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    acc_flx_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    ds_thc_pro = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_ret = np.zeros((n_ds, B, 6), dtype=np.float32)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)
    sg_vec = np.array([float(sp["sens_gain"]) for sp in arm_specs for _ in range(N_FLIES)], dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]

        for fi in range(n_frames):
            # Build per-fly sensory rates using each arm's global sens_gain scalar
            sr = obs_v32b_to_sensory_rates_hz(prev_obs, sens_gain=1.0)
            for k in sr:
                shape_pad = (B,) + (1,) * (sr[k].ndim - 1)
                sr[k] = np.clip(sr[k] * sg_vec.reshape(shape_pad), 0.0, 220.0).astype(np.float32)
            rates_buf[n_drive:, :] = build_v3_sensory_rate_matrix(sr, ro["poi_group_pos"], n_sens, B, LEGS)
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)

            f_mn = torch.zeros((B, 36), dtype=torch.float32, device=dev)
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                ti_flx_acc.add_(sf.index_select(0, ti_flx_t).mean(0))
                acc_flx_acc.add_(sf.index_select(0, acc_flx_t).mean(0))
                adn_acc.add_(sf.index_select(0, adn_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_mn[:, mi].add_(sf.index_select(0, mt).mean(0))

            mn_hz = (f_mn / frame_s).cpu().numpy()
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
            tars_duty_acc += (obs[:, 36:42] > 0.02).mean(axis=1)
            prox = obs[:, 55].astype(np.float64)
            prox_max = np.maximum(prox_max, prox)
            prox_acc += prox
            mn_acc += mn_hz

            bi = fi // ds_frames
            if bi < n_ds:
                ds_thc_pro[bi] += mn_hz[:, 0:36:6] / ds_frames
                ds_thc_ret[bi] += mn_hz[:, 1:36:6] / ds_frames

    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    dur_s = dur_ms * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    adn_hz = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    ti_flx_hz = (ti_flx_acc / dur_s).cpu().numpy().astype(np.float64)
    acc_flx_hz = (acc_flx_acc / dur_s).cpu().numpy().astype(np.float64)
    mn_mean = mn_acc / n_frames

    out_arms: dict[str, Any] = {}
    burn = min(20, n_ds // 4)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        cyc = []
        for b in range(b0, b1):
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
        rec = {
            "name": sp["name"],
            "drives": sp["drives"],
            "sens_gain": float(sp["sens_gain"]),
            "delta_g_sfa": delta_g_sfa,
            "g_ih_max": g_ih_max,
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "dx_mm_trials": [float(x) for x in dx_mm[b0:b1]],
            "path_fwd_mm_mean": float(path_fwd[b0:b1].mean()),
            "fwd_speed_mm_s_mean": float((spd_acc[b0:b1] / n_frames).mean()),
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "thc_cycles_mean": float(np.mean(cyc)),
            "tarsal_duty_mean": float((tars_duty_acc[b0:b1] / n_frames).mean()),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_max_trials": [float(x) for x in prox_max[b0:b1]],
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "T1L_Ti_flex_5mn_hz": float(ti_flx_hz[b0:b1].mean()),
            "T1L_Acc_ti_flex_10mn_hz": float(acc_flx_hz[b0:b1].mean()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "leg_mn_rates_hz": leg_rates,
        }
        out_arms[sp["name"]] = rec
        if mode == "walk":
            print(
                f"  [WK {sp['name']:28s}] dx={rec['dx_mm_mean']:+5.2f}mm path={rec['path_fwd_mm_mean']:+5.2f} "
                f"spd={rec['fwd_speed_mm_s_mean']:+5.2f} | up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° "
                f"| cyc={rec['thc_cycles_mean']:4.1f} duty={rec['tarsal_duty_mean']:.2f} | pop={rec['pop_hz_mean']:.2f}",
                flush=True,
            )
        else:
            t1 = leg_rates["T1L"]
            print(
                f"  [GR {sp['name']:30s}] pmax={rec['t1l_prox_max_mean']:.3f} pmean={rec['t1l_prox_mean']:.3f} "
                f"| up={rec['upright_frac_mean']:.3f} aDN={rec['aDN_hz_mean']:5.1f} "
                f"| T1L pro/lev/flx(5/10)/ext={t1['ThC_pro']:4.1f}/{t1['CTr_lev']:4.1f}/{rec['T1L_Ti_flex_5mn_hz']:4.1f}({rec['T1L_Acc_ti_flex_10mn_hz']:4.1f})/{t1['FTi_ext']:4.1f} | pop={rec['pop_hz_mean']:.2f}",
                flush=True,
            )

    dt_s = time.perf_counter() - t0
    print(f"  -> batch {batch_name} (B={B}) finished in {dt_s:.1f}s", flush=True)
    del sim
    return out_arms


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.06] Loading MaleCNS v1.0 min_w=1 + V3.2b rosters (CTr_dep_full + extra DNs)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    n = int(raw["n_neurons"])
    dt = _build_drive_table(ro)
    print(f"[V3.06] Rosters ready: {ro['meta']}", flush=True)

    walk_batches = [
        ("wk_sfa0.05", 0.05, 0.0, 4601, [
            {"name": "oDN1_only_sfa0.05_sg0.35", "drives": {"oDN1": 250.0}, "sens_gain": 0.35},
            {"name": "oDN1_DNp09_sfa0.05_sg0.35", "drives": {"oDN1": 250.0, "DNp09": 250.0}, "sens_gain": 0.35},
            {"name": "DNp09_only_sfa0.05_sg0.35", "drives": {"DNp09": 250.0}, "sens_gain": 0.35},
            {"name": "oDN1_BDN2_sfa0.05_sg0.35", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.35},
            {"name": "DNg52_only_sfa0.05_sg0.30", "drives": {"DNg52": 250.0}, "sens_gain": 0.30},
            {"name": "DNg96_DNpe002_sfa0.05_sg0.25", "drives": {"DNg96": 250.0, "DNpe002": 250.0}, "sens_gain": 0.25},
            {"name": "oDN1_DNg16_sfa0.05_sg0.30", "drives": {"oDN1": 250.0, "DNg16": 250.0}, "sens_gain": 0.30},
        ]),
        ("wk_sfa0.12", 0.12, 0.0, 4602, [
            {"name": "oDN1_BDN2_sfa0.12_sg0.25", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.25},
        ]),
        ("wk_sfa0.08", 0.08, 0.0, 4603, [
            {"name": "oDN1_DNg52_sfa0.08_sg0.25", "drives": {"oDN1": 250.0, "DNg52": 250.0}, "sens_gain": 0.25},
        ]),
        ("wk_sfa0.05_ih0.4", 0.05, 0.40, 4604, [
            {"name": "oDN1_DNg16_sfa0.05_ih0.4_sg0.30", "drives": {"oDN1": 250.0, "DNg16": 250.0}, "sens_gain": 0.30},
        ]),
    ]

    print("[V3.06] Part A: Walking Screen (10 arms in 4 packed GPU batches, 1,200 ms)...", flush=True)
    walk_arms: dict[str, Any] = {}
    for bn, sfa, ih, sd, specs in walk_batches:
        walk_arms.update(_run_packed_batch(bn, "walk", specs, WALK_DUR_MS, sfa, ih, n, csrs, ro, dt, dev, sd))

    groom_specs = [
        {"name": "BM_InOm_L_sg0.35", "drives": {"BM_InOm_L": 200.0}, "sens_gain": 0.35},
        {"name": "JO_L_sg0.35", "drives": {"JO_L": 200.0}, "sens_gain": 0.35},
        {"name": "BM_InOm_L_plus_JO_L_sg0.35", "drives": {"BM_InOm_L": 200.0, "JO_L": 200.0}, "sens_gain": 0.35},
        {"name": "BM_InOm_L_plus_JO_L_sg0.15", "drives": {"BM_InOm_L": 200.0, "JO_L": 200.0}, "sens_gain": 0.15},
        {"name": "BM_InOm_L_plus_DNge011_L_sg0.25", "drives": {"BM_InOm_L": 200.0, "DNge011_L": 300.0}, "sens_gain": 0.25},
        {"name": "BM_InOm_L_plus_DNg11_sg0.25", "drives": {"BM_InOm_L": 200.0, "DNg11": 250.0}, "sens_gain": 0.25},
        {"name": "nodust_ctrl_sg0.35", "drives": {}, "sens_gain": 0.35},
    ]
    print("[V3.06] Part B: Grooming Screen (7 arms in 1 packed GPU batch, 1,000 ms)...", flush=True)
    groom_arms = _run_packed_batch("gr_sfa0.00", "groom", groom_specs, GROOM_DUR_MS, 0.0, 0.0, n, csrs, ro, dt, dev, 4610)

    out = {
        "schema_version": "exp_v3_06_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI, "n_flies_per_arm": N_FLIES,
            "walk_dur_ms": WALK_DUR_MS, "groom_dur_ms": GROOM_DUR_MS,
            "K_half_hz": 50.0, "splay_deg": 45.0,
        },
        "rosters_meta": ro["meta"],
        "walk_arms": walk_arms,
        "groom_arms": groom_arms,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.06] DONE in {out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
