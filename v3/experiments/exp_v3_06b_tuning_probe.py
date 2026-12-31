"""Volume 3 V3.2b (exp_v3_06b): Targeted Breakthrough Probe — Sensory Flood vs GI/GE vs Surface-Area R_in Scaling.

Tests the 3 exact root-cause hypotheses revealed by `exp_v3_06` + the MaleCNS E/I degree audit:
  1. Sensory flood hypothesis: `exp_v3_06` `nodust_ctrl` fired `pop=4.91 Hz` (`T2L FTi_ext=117 Hz`)
     with ZERO brain drive because `sens_gain=0.35` flooded VNC sensory -> giant `FTi_ext` MNs,
     drowning out `oDN1`'s true `T1L` `FTi_flex (+1,246) / FTi_ext (-15,890)` sign!
     Test `sens_gain = 0.00, 0.05, 0.10`.
  2. Global `oDN1` + `BDN2` drive & `SFA=0.12` (where `exp_v3_06` already got `5.5` cycles!).
  3. Unsupervised Turrigiano surface-area input-resistance scaling (single global exponent
     `alpha = 0.5` applied identically to `vnc_motor` leak scale: `s_i = (deg_med / max(deg_i, 100))^0.5`,
     ZERO per-edge edits, ZERO pool labels) to test whether restoring tiny `FTi_flex` / `CTr_lev`
     MN excitability unlocks true forward walking AND true `T1L` eye-touch grooming!

Batch-packed on RTX 5070 Ti (`B=4` flies/arm, `1,200 ms` walk / `1,000 ms` groom).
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

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_06b_tuning_probe.json"

FRAME_STEPS = 20
N_FLIES = 4
WALK_DUR_MS = 1200.0
GROOM_DUR_MS = 1000.0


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


def _scale_csr_rows_by_motor_rin(raw: dict[str, Any], alpha: float, device: torch.device) -> dict[str, torch.Tensor]:
    """Single global surface-area law on vnc_motor: scale incoming synapses by (deg_med / deg_i)^alpha."""
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device)
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    # Clamped safely to [0.5, 4.0] to prevent division blow-up on 1-synapse edge cases
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 100.0)) ** alpha, 0.5, 4.0).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = (raw["signed_cnt"].astype(np.float32) * scale[post])
    print(f"  [R_in scaling] alpha={alpha:.2f} deg_med={deg_med:.0f} scale[vm] min={scale[vm].min():.2f} med={np.median(scale[vm]):.2f} max={scale[vm].max():.2f}", flush=True)
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device)


def _build_drive_table(ro: dict[str, Any]) -> dict[str, np.ndarray]:
    ed = ro["extra_dns"]
    return {
        "oDN1": ro["dn"]["oDN1"],
        "BDN2": ro["dn"]["BDN2"],
        "DNp09": ro["dn"]["DNp09"],
        "DNg52": ed["DNg52"],
        "BM_InOm_L": ro["BM_InOm_L"],
        "JO_L": ro["JO_L"],
        "DNge011_L": ed["DNge011_L"],
        "DNg11": ed["DNg11"],
    }


def _pack_poi_and_rates(arm_specs: list[dict[str, Any]], drive_table: dict[str, np.ndarray], sens_idx: np.ndarray):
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
def _run_batch(
    batch_name: str,
    mode: str,
    arm_specs: list[dict[str, Any]],
    dur_ms: float,
    ge: float,
    gi: float,
    delta_g_sfa: float,
    alpha_rin: float,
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
    poi_all_np, base_drive_np, n_drive = _pack_poi_and_rates(arm_specs, drive_table, sens_idx)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V3Params(mode="coba", g_unit_e=ge, g_unit_i=gi, delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro["vnc_sfa_idx"] if delta_g_sfa > 0.0 else None,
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
        t1 = leg_rates["T1L"]
        rec = {
            "name": sp["name"], "drives": sp["drives"], "sens_gain": float(sp["sens_gain"]),
            "ge": ge, "gi": gi, "delta_g_sfa": delta_g_sfa, "alpha_rin": alpha_rin,
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "path_fwd_mm_mean": float(path_fwd[b0:b1].mean()),
            "fwd_speed_mm_s_mean": float((spd_acc[b0:b1] / n_frames).mean()),
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "thc_cycles_mean": float(np.mean(cyc)),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "T1L_Ti_flex_5mn_hz": float(ti_flx_hz[b0:b1].mean()),
            "T1L_Acc_ti_flex_10mn_hz": float(acc_flx_hz[b0:b1].mean()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "leg_mn_rates_hz": leg_rates,
        }
        out_arms[sp["name"]] = rec
        print(
            f"  [{batch_name}:{sp['name']:28s}] dx={rec['dx_mm_mean']:+5.2f} up={rec['upright_frac_mean']:.2f} cyc={rec['thc_cycles_mean']:4.1f} "
            f"| pmax={rec['t1l_prox_max_mean']:.3f} aDN={rec['aDN_hz_mean']:5.1f} "
            f"| T1L p/r/l/d/f(5)/e={t1['ThC_pro']:4.0f}/{t1['ThC_ret']:3.0f}/{t1['CTr_lev']:3.0f}/{t1['CTr_dep_full']:3.0f}/{rec['T1L_Ti_flex_5mn_hz']:4.1f}/{t1['FTi_ext']:4.0f} | pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )
    print(f"  -> {batch_name} (B={B}) done in {time.perf_counter() - t0:.1f}s", flush=True)
    del sim
    return out_arms


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.06b] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt = _build_drive_table(ro)
    n = int(raw["n_neurons"])

    csrs_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, device=dev)
    res: dict[str, Any] = {}

    # Batch 1: Sensory-flood removal (alpha=0.0, ge=0.0053, gi=0.0080, sfa=0.05)
    print("[V3.06b] Batch 1: Sensory flood check (sg=0.00, 0.05, 0.10, strong DN, quiet rest)...", flush=True)
    res["b1_sg_alpha0"] = _run_batch("b1_sg0", "walk", [
        {"name": "oDN1_only_sg0.00", "drives": {"oDN1": 250.0}, "sens_gain": 0.00},
        {"name": "oDN1_BDN2_sg0.00", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.00},
        {"name": "oDN1_BDN2_sg0.05", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.05},
        {"name": "oDN1_BDN2_sg0.10", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.10},
        {"name": "oDN1_BDN2_500_sg0.05", "drives": {"oDN1": 500.0, "BDN2": 400.0}, "sens_gain": 0.05},
        {"name": "nodrive_sg0.05", "drives": {}, "sens_gain": 0.05},
    ], WALK_DUR_MS, 0.0053, 0.0080, 0.05, 0.0, n, csrs_a0, ro, dt, dev, 4701)

    # Batch 2: Global E/I ratio relaxation (gi=0.0055 -> gi/ge = 1.04) with quiet sens_gain=0.05
    print("[V3.06b] Batch 2: Relaxed global gi=0.0055 (walk+groom, sg=0.05, sfa=0.05)...", flush=True)
    res["b2_gi0055_alpha0"] = _run_batch("b2_gi55", "walk", [
        {"name": "oDN1_only_gi55_sg0.00", "drives": {"oDN1": 250.0}, "sens_gain": 0.00},
        {"name": "oDN1_BDN2_gi55_sg0.05", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.05},
        {"name": "oDN1_DNg52_gi55_sg0.05", "drives": {"oDN1": 250.0, "DNg52": 250.0}, "sens_gain": 0.05},
        {"name": "BM_InOm_L_gi55_sg0.05", "drives": {"BM_InOm_L": 200.0}, "sens_gain": 0.05},
        {"name": "BM_DNge011_gi55_sg0.05", "drives": {"BM_InOm_L": 200.0, "DNge011_L": 300.0}, "sens_gain": 0.05},
        {"name": "nodust_gi55_sg0.05", "drives": {}, "sens_gain": 0.05},
    ], WALK_DUR_MS, 0.0053, 0.0055, 0.05, 0.0, n, csrs_a0, ro, dt, dev, 4702)

    del csrs_a0
    csrs_a05 = _scale_csr_rows_by_motor_rin(raw, alpha=0.50, device=dev)

    # Batch 3: Unsupervised surface-area R_in scaling (alpha=0.50 on vnc_motor, zero per-edge tweaks)
    print("[V3.06b] Batch 3: Turrigiano R_in scaling alpha=0.50 on vnc_motor (walk+groom, sg=0.05, sfa=0.05)...", flush=True)
    res["b3_rin_alpha0.50"] = _run_batch("b3_a05", "walk", [
        {"name": "oDN1_only_a05_sg0.00", "drives": {"oDN1": 250.0}, "sens_gain": 0.00},
        {"name": "oDN1_BDN2_a05_sg0.05", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.05},
        {"name": "oDN1_BDN2_a05_sg0.25", "drives": {"oDN1": 250.0, "BDN2": 200.0}, "sens_gain": 0.25},
        {"name": "BM_InOm_L_a05_sg0.05", "drives": {"BM_InOm_L": 200.0}, "sens_gain": 0.05},
        {"name": "BM_DNg11_a05_sg0.05", "drives": {"BM_InOm_L": 200.0, "DNg11": 250.0}, "sens_gain": 0.05},
        {"name": "nodust_a05_sg0.05", "drives": {}, "sens_gain": 0.05},
    ], WALK_DUR_MS, 0.0053, 0.0080, 0.05, 0.50, n, csrs_a05, ro, dt, dev, 4703)

    out = {
        "schema_version": "exp_v3_06b_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "batches": res,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.06b] DONE in {out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
