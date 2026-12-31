"""Volume 3 V3.2c (exp_v3_14): Canonical Forward-Walking DNs on Unmodified V3.2b Body.

Tests whether canonical bilateral walking descending neurons (`DNp09`, `DNg52`, `DNg100`,
`DNg97`, `DNbe003` from `audit_v32b_dn_and_grooming_map.json`) paired with `oDN1 + BDN2`
deliver meaningfully faster upright forward walking than `exp_v3_07` (`+1.20 mm / 1.5 s`,
`~0.83 mm/s`, `up = 0.980`) on the EXACT unmodified `EmbodiedFlyV32bBody`.

Zero thorax shortcuts, zero backprop, `@torch.no_grad()`, zero per-edge edits, zero CPGs.

Part A — Fast `B = 4`/arm screen (1,000 ms, 2 packed batches + `gi=0.0068` + raw `alpha=0.00`):
  1. `oDN1_BDN2_DNp09`
  2. `oDN1_BDN2_DNg52`
  3. `oDN1_BDN2_DNp09_DNg52`
  4. `oDN1_BDN2_DNg100`
  5. `oDN1_BDN2_DNg97`
  6. `oDN1_BDN2_DNbe003`
  7. `oDN1_BDN2_DNg52_gi68`
  8. `oDN1_BDN2_DNg52_raw_top2` / `oDN1_BDN2_DNg52_raw_rms`

Part B — `B = 16`/arm confirmation (`1,500 ms`) of the best upright (`up >= 0.90`) screen winner
  vs `no_dn_standing_ctrl`, `sfa_0.00_ctrl`, `an_plus_sa_silenced`, `proprio_open_loop`, and `raw_a0_ctrl`.
"""

from __future__ import annotations

import argparse
import json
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

DN_MAP_JSON = REPO_ROOT / "v3" / "results" / "audit_v32b_dn_and_grooming_map.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_14_fast_canonical_walking.json"

FRAME_STEPS = 20
DS_FRAMES = 5
SCREEN_DUR_MS = 1000.0
CONF_DUR_MS = 1500.0
SENS_GAIN = 0.05
GE = 0.0053
GI_A85 = 0.0062
GI_A85_HI = 0.0068
GI_A0 = 0.0065
ALPHA_RIN = 0.85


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
        "alpha": float(alpha), "deg_med": deg_med,
        "scale_min": float(scale[vm].min()), "scale_med": float(np.median(scale[vm])), "scale_max": float(scale[vm].max()),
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


def _load_canonical_walk_dns(raw: dict[str, Any], ro: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    dm = json.loads(DN_MAP_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    named = dm["named_walking_and_grooming_dns"]
    top20 = {row["type"]: row for row in dm["top_20_bilateral_walking_dns"]}

    dt: dict[str, np.ndarray] = {
        "oDN1": ro["dn"]["oDN1"],
        "BDN2": ro["dn"]["BDN2"],
        "DNg16": ro["extra_dns"]["DNg16"],
    }
    meta_ids: dict[str, list[int]] = {}
    for name in ("DNp09", "DNg52", "DNg100", "DNg97", "DNbe003"):
        rec = named.get(name) or top20.get(name)
        if rec is None:
            raise KeyError(f"Missing canonical walking DN {name} in {DN_MAP_JSON}")
        bids = [int(b) for b in rec["bodyIds"]]
        idxs = np.array([id_to_idx[b] for b in bids if b in id_to_idx], dtype=np.int64)
        if len(idxs) == 0:
            raise RuntimeError(f"Zero mapped indices for {name}: {bids}")
        dt[name] = idxs
        meta_ids[name] = bids
        print(f"  [DN] {name:8s}: n={len(idxs)} bodyIds={bids}", flush=True)
    # Also include UW/Janelia canonical walking rhythm DN `DNb08` (4 bilateral Traced bodies)
    dnb08_bids = [12044, 12075, 12189, 12550]
    dnb08_idxs = np.array([id_to_idx[b] for b in dnb08_bids if b in id_to_idx], dtype=np.int64)
    if len(dnb08_idxs) == 0:
        raise RuntimeError(f"Zero mapped indices for DNb08: {dnb08_bids}")
    dt["DNb08"] = dnb08_idxs
    meta_ids["DNb08"] = dnb08_bids
    print(f"  [DN] {'DNb08':8s}: n={len(dnb08_idxs)} bodyIds={dnb08_bids}", flush=True)
    return dt, meta_ids


def _pack_poi(arm_specs: list[dict[str, Any]], drive_table: dict[str, np.ndarray], sens_idx: np.ndarray, n_flies: int):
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
    B = len(arm_specs) * n_flies
    base = np.zeros((len(drive_idx), B), dtype=np.float32)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * n_flies, (ai + 1) * n_flies
        for k, hz in sp["drives"].items():
            for ix in drive_table[k]:
                base[idx_to_row[int(ix)], b0:b1] = np.maximum(base[idx_to_row[int(ix)], b0:b1], float(hz))
    return np.concatenate([drive_idx, sens_idx.astype(np.int64)], axis=0), base, len(drive_idx)


@torch.no_grad()
def _run_group(
    group_name: str,
    arm_specs: list[dict[str, Any]],
    n_flies: int,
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
    B = len(arm_specs) * n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(dur_ms / fms))
    n_ds = n_frames // DS_FRAMES

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, n_flies)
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
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    x_start = np.zeros(B, dtype=np.float64)
    path_fwd = np.zeros(B, dtype=np.float64)
    spd_acc = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)
    ds_thc_pro = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_ret = np.zeros((n_ds, B, 6), dtype=np.float32)

    save_flags = [bool(sp.get("save_traces", False)) for sp in arm_specs]
    need_trace = any(save_flags)
    if need_trace:
        ds_com = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_rpy = np.zeros((n_ds, B, 3), dtype=np.float32)
        ds_jpos = np.zeros((n_ds, B, 18), dtype=np.float32)
        ds_tf = np.zeros((n_ds, B, 6), dtype=np.float32)
        ds_prox = np.zeros((n_ds, B), dtype=np.float32)
        ds_mn = np.zeros((n_ds, B, 36), dtype=np.float32)

    ol_flags = np.array([bool(sp.get("open_loop", False)) for sp in arm_specs for _ in range(n_flies)], dtype=bool)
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
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))

            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                cache: dict[str, np.ndarray] = {}
                for ai, rmode in enumerate(readout_modes):
                    if rmode not in cache:
                        cache[rmode] = _pool_readout(f_counts[mi], frame_s, rmode).cpu().numpy()
                    b0, b1 = ai * n_flies, (ai + 1) * n_flies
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
    mn_mean = mn_acc / n_frames
    burn = min(25, n_ds // 4)

    out_arms: dict[str, Any] = {}
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * n_flies, (ai + 1) * n_flies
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
        finite_ok = bool(np.all(np.isfinite(dx_mm[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec: dict[str, Any] = {
            "arm": sp["name"], "drives": sp["drives"], "readout": sp["readout"],
            "alpha_rin": alpha_rin, "ge": ge, "gi": gi, "delta_g_sfa": delta_g_sfa,
            "an_sa_silenced": silence_an_sa, "open_loop": bool(sp.get("open_loop", False)),
            "finite_and_bounded": finite_ok, "max_z_mm_global": float(max_z[b0:b1].max()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "dx_mm_sd": float(dx_mm[b0:b1].std(ddof=1)) if n_flies > 1 else 0.0,
            "dx_mm_trials": [float(x) for x in dx_mm[b0:b1]],
            "path_fwd_mm_mean": float(path_fwd[b0:b1].mean()),
            "path_fwd_mm_sd": float(path_fwd[b0:b1].std(ddof=1)) if n_flies > 1 else 0.0,
            "path_fwd_mm_trials": [float(x) for x in path_fwd[b0:b1]],
            "fwd_speed_mm_s_mean": float((spd_acc[b0:b1] / n_frames).mean()),
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "upright_frac_trials": [float(x) for x in (up_acc[b0:b1] / n_frames)],
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "thc_cycles_mean": float(np.mean(cyc)),
            "thc_cycles_sd": float(np.std(cyc, ddof=1)) if n_flies > 1 else 0.0,
            "thc_cycles_trials": [float(x) for x in cyc],
            "leg_mn_rates_hz": leg_rates,
        }
        if save_flags[ai]:
            med_lane = b0 + int(np.argsort(dx_mm[b0:b1])[n_flies // 2])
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
        print(
            f"  [{group_name} {sp['name']:26s}] dx={rec['dx_mm_mean']:+5.2f}mm spd={rec['fwd_speed_mm_s_mean']:+5.2f}mm/s "
            f"up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° cyc={rec['thc_cycles_mean']:4.1f} pop={rec['pop_hz_mean']:.2f}",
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

    print("[V3.14] Loading MaleCNS v1.0 min_w=1 + V3.2b rosters + canonical walking DNs...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt, dn_ids_meta = _load_canonical_walk_dns(raw, ro)
    n = int(raw["n_neurons"])

    csrs_a85, rin_a85 = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    screen: dict[str, Any] = {}
    print("\n[V3.14] Part A — Fast B=4/arm Screen (1,000 ms)...", flush=True)
    batch1 = [
        {"name": "oDN1_BDN2_DNp09", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNp09": 300.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNg52", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNp09_DNg52", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNp09": 300.0, "DNg52": 200.0}, "readout": "top2"},
    ]
    batch2 = [
        {"name": "oDN1_BDN2_DNg100", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg100": 250.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNb08", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNb08": 250.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNg100_DNb08", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg100": 200.0, "DNb08": 200.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNg97", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg97": 250.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNbe003", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNbe003": 250.0}, "readout": "top2"},
    ]
    screen.update(_run_group("SCR1", batch1, 4, SCREEN_DUR_MS, GE, GI_A85, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 8401))
    screen.update(_run_group("SCR2", batch2, 4, SCREEN_DUR_MS, GE, GI_A85, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 8402))
    screen.update(_run_group("SCR_GI68", [
        {"name": "oDN1_BDN2_DNg52_gi68", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "readout": "top2"},
    ], 4, SCREEN_DUR_MS, GE, GI_A85_HI, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 8403))

    csrs_a0, rin_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, device=dev)
    screen.update(_run_group("SCR_RAW", [
        {"name": "oDN1_BDN2_DNg52_raw_top2", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNg52_raw_rms", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "readout": "rms"},
    ], 4, SCREEN_DUR_MS, GE, GI_A0, 0.10, 0.0, False, n, csrs_a0, ro, dt, dev, 8404))

    # Pick best upright (up >= 0.90) α=0.85 screen winner by forward speed / dx
    cands = [v for v in screen.values() if v["alpha_rin"] == ALPHA_RIN and v["upright_frac_mean"] >= 0.90 and v["finite_and_bounded"]]
    if not cands:
        cands = [v for v in screen.values() if v["alpha_rin"] == ALPHA_RIN and v["finite_and_bounded"]]
        cands.sort(key=lambda r: (r["upright_frac_mean"], r["dx_mm_mean"]), reverse=True)
    else:
        cands.sort(key=lambda r: (r["fwd_speed_mm_s_mean"], r["dx_mm_mean"]), reverse=True)
    winner = cands[0]
    w_name = winner["arm"]
    w_drives = winner["drives"]
    w_gi = float(winner["gi"])
    print(f"\n[V3.14] Part B — Confirming WINNER '{w_name}' (drives={w_drives}, gi={w_gi}, B=16/arm, 1,500 ms)...", flush=True)

    confirm: dict[str, Any] = {}
    confirm.update(_run_group("CONF_CORE", [
        {"name": "walk_canon_intact", "drives": w_drives, "readout": "top2", "save_traces": True},
        {"name": "walk_canon_open_loop", "drives": w_drives, "readout": "top2", "open_loop": True},
        {"name": "walk_canon_no_dn_ctrl", "drives": {}, "readout": "top2"},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 8501))
    confirm.update(_run_group("CONF_SFA0", [
        {"name": "walk_canon_sfa0_ctrl", "drives": w_drives, "readout": "top2"},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.00, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 8502))
    confirm.update(_run_group("CONF_ANSIL", [
        {"name": "walk_canon_an_sil", "drives": w_drives, "readout": "top2"},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.10, ALPHA_RIN, True, n, csrs_a85, ro, dt, dev, 8503))
    confirm.update(_run_group("CONF_RAW", [
        {"name": "walk_canon_raw_a0_ctrl", "drives": w_drives, "readout": "rms"},
    ], 16, CONF_DUR_MS, GE, GI_A0, 0.10, 0.0, False, n, csrs_a0, ro, dt, dev, 8504))

    ci = confirm["walk_canon_intact"]
    cnd = confirm["walk_canon_no_dn_ctrl"]
    cs0 = confirm["walk_canon_sfa0_ctrl"]
    can = confirm["walk_canon_an_sil"]
    col = confirm["walk_canon_open_loop"]
    craw = confirm["walk_canon_raw_a0_ctrl"]

    stats_out = {
        "canon_vs_nodn_dx": welch_or_exact(ci["dx_mm_trials"], cnd["dx_mm_trials"]),
        "canon_vs_nodn_path_fwd": welch_or_exact(ci["path_fwd_mm_trials"], cnd["path_fwd_mm_trials"]),
        "canon_vs_nodn_cycles": welch_or_exact(ci["thc_cycles_trials"], cnd["thc_cycles_trials"]),
        "canon_vs_sfa0_cycles": welch_or_exact(ci["thc_cycles_trials"], cs0["thc_cycles_trials"]),
        "canon_vs_sfa0_dx": welch_or_exact(ci["dx_mm_trials"], cs0["dx_mm_trials"]),
        "canon_vs_an_sil_dx": welch_or_exact(ci["dx_mm_trials"], can["dx_mm_trials"]),
        "canon_vs_an_sil_up": welch_or_exact(ci["upright_frac_trials"], can["upright_frac_trials"]),
        "canon_vs_open_loop_dx": welch_or_exact(ci["dx_mm_trials"], col["dx_mm_trials"]),
        "canon_vs_raw_a0_dx": welch_or_exact(ci["dx_mm_trials"], craw["dx_mm_trials"]),
    }

    # Compare vs exp_v3_07 (`dx = +1.20 mm, spd = +0.83 mm/s, up = 0.980`)
    all_bounded = all(a["finite_and_bounded"] for a in screen.values()) and all(a["finite_and_bounded"] for a in confirm.values())
    beats_v307 = bool(ci["upright_frac_mean"] >= 0.90 and ci["dx_mm_mean"] > 1.20 and ci["fwd_speed_mm_s_mean"] > 0.83)
    out = {
        "schema_version": "exp_v3_14_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "dn_body_ids": dn_ids_meta,
        "params": {
            "g_unit_e": GE, "gi_a85": GI_A85, "gi_a85_hi": GI_A85_HI, "gi_a0": GI_A0,
            "sens_gain": SENS_GAIN, "rin_a85": rin_a85, "rin_a0": rin_a0,
            "screen_dur_ms": SCREEN_DUR_MS, "confirm_dur_ms": CONF_DUR_MS,
        },
        "screen_winner": {"arm": w_name, "drives": w_drives, "gi": w_gi, "screen_up": winner["upright_frac_mean"], "screen_dx": winner["dx_mm_mean"]},
        "part_a_screen": screen,
        "part_b_confirm": confirm,
        "stats": stats_out,
        "beats_v307_upright_dx": beats_v307,
        "all_finite_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.14] BEATS_V307={beats_v307} | ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
