"""Volume 3 V3.2c Follow-Up (exp_v3_15): Biologically Adapting Proprioceptive Reflex Walking.

Directly tests Mac Job 59's exact anatomical finding (`audit_v3_job59_walk_phase_and_vpr6_mac.json`):
  - Our earlier standing sensory flood at `sens_gain = 0.35` came from driving all `1,665` tactile
    leg bristles (`6.34x` 2-hop gain!) continuously during static standing.
  - Turning `sens_gain = 0.05` cured the flood but muted `HP_leg` (`78` n, `2.69x` 1-hop MN drive)
    and `CO` (`403` n, `2.04x` 1-hop MN drive) down to `0.004-0.03%` of MN input!
  - Fix (100% biological, zero shortcuts, zero CPGs, unmodified `EmbodiedFlyV32bBody`):
      * Rapidly-adapting **phasic tactile bristles**: fire strictly on foot contact-force change
        `|tars_f - prev_tars_f| / frame_s` -> `0 Hz` during quiet static standing!
      * **`HP_leg`, `CO`, `CS_leg`, haltere, wing** keep exact monotonic physical formulas at
        higher physiological `reflex_gain` (`0.35 / 0.70 / 1.00`).

Part A — Fast `B = 4`/arm screen (`1,000 ms`, 3 packed batches):
  - `DNg52` (`oDN1+BDN2+DNg52`, `gi=0.0068`) at `rg = 0.35 / 0.70 / 1.00` + `open_loop` + `no_dn`
  - `DNg16` (`oDN1+BDN2+DNg16`, `gi=0.0062`) at `rg = 0.35 / 0.70 / 1.00`
  - `oDN1_BDN2` (`gi=0.0068`) at `rg = 0.70`

Part B — `B = 16`/arm confirmation (`1,500 ms`) of the best upright (`up >= 0.90`) closed-loop
  reflex winner vs `open_loop`, `no_dn_ctrl`, `sfa0_ctrl`, `an_sil`, and `raw_a0_ctrl`.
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
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

DN_MAP_JSON = REPO_ROOT / "v3" / "results" / "audit_v32b_dn_and_grooming_map.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_15_proprio_reflex_walking.json"

FRAME_STEPS = 20
DS_FRAMES = 5
SCREEN_DUR_MS = 1000.0
CONF_DUR_MS = 1500.0
GE = 0.0053
GI_62 = 0.0062
GI_68 = 0.0068
GI_A0 = 0.0065
ALPHA_RIN = 0.85


def obs_to_adapting_sensory_rates_hz(
    obs: np.ndarray,
    prev_tars_f: np.ndarray,
    frame_s: float,
    reflex_gain: float,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Biologically adapting mechanoreceptors: phasic tactile bristles (0 Hz at static rest)
    + exact monotonic HP/CO/CS/haltere/wing channels at global `reflex_gain`."""
    jpos = obs[:, 0:18].reshape(-1, 6, 3)
    jvel = obs[:, 18:36].reshape(-1, 6, 3)
    tars_f = np.clip(obs[:, 36:42], 0.0, 6.0)
    angvel = obs[:, 42:45]
    linacc = obs[:, 45:48]
    g = float(reflex_gain)

    # Rapidly-adapting phasic tactile bristles: fire strictly on contact-force transient |dF/dt|
    df_dt = np.abs(tars_f - prev_tars_f) / max(1e-6, frame_s)
    tac_mag = np.clip(g * (df_dt * 1.2), 0.0, 220.0)

    # Exact monotonic HP/CO/CS/haltere/wing formulas from V3.2b
    co_mag = np.clip(g * ((np.abs(jpos[:, :, 2]) + 0.5 * np.abs(jpos[:, :, 1])) * 90.0 + (np.abs(jvel[:, :, 2]) + 0.5 * np.abs(jvel[:, :, 1])) * 4.0), 0.0, 220.0)
    cs_mag = np.clip(g * (tars_f * 160.0), 0.0, 220.0)
    hp_mag = np.clip(g * (np.maximum(0.0, np.abs(jpos[:, :, 0]) - 0.08) * 260.0), 0.0, 220.0)

    halt_l = np.clip(g * (np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, angvel[:, 0]) * 20.0 + np.maximum(0.0, angvel[:, 2]) * 16.0), 0.0, 220.0)
    halt_r = np.clip(g * (np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, -angvel[:, 0]) * 20.0 + np.maximum(0.0, -angvel[:, 2]) * 16.0), 0.0, 220.0)
    wing_l = np.clip(g * (np.abs(linacc[:, 2]) * 20.0 + np.maximum(0.0, linacc[:, 1]) * 30.0), 0.0, 220.0)
    wing_r = np.clip(g * (np.abs(linacc[:, 2]) * 20.0 + np.maximum(0.0, -linacc[:, 1]) * 30.0), 0.0, 220.0)

    return {
        "CO": co_mag.astype(np.float32),
        "CS": cs_mag.astype(np.float32),
        "HP": hp_mag.astype(np.float32),
        "tactile": tac_mag.astype(np.float32),
        "haltere_L": halt_l.astype(np.float32),
        "haltere_R": halt_r.astype(np.float32),
        "wing_L": wing_l.astype(np.float32),
        "wing_R": wing_r.astype(np.float32),
    }, tars_f.copy()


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


def _pool_top2(pool_counts: torch.Tensor, frame_s: float) -> torch.Tensor:
    rates = pool_counts / frame_s
    k = min(2, int(rates.shape[0]))
    return torch.topk(rates, k=k, dim=0).values.mean(dim=0)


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

    rg_vec = np.array([float(sp["reflex_gain"]) for sp in arm_specs for _ in range(n_flies)], dtype=np.float32)
    ol_flags = np.array([bool(sp.get("open_loop", False)) for sp in arm_specs for _ in range(n_flies)], dtype=bool)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()

        # Rest sensory rates per lane's reflex_gain (phasic tactile == 0 Hz at rest)
        sr_rest, _ = obs_to_adapting_sensory_rates_hz(prev_obs, prev_tars_f, frame_s, 1.0)
        rest_sens = build_v3_sensory_rate_matrix(sr_rest, ro["poi_group_pos"], n_sens, B, LEGS) * rg_vec[None, :]

        for fi in range(n_frames):
            sr_live, prev_tars_f = obs_to_adapting_sensory_rates_hz(prev_obs, prev_tars_f, frame_s, 1.0)
            live_sens = build_v3_sensory_rate_matrix(sr_live, ro["poi_group_pos"], n_sens, B, LEGS) * rg_vec[None, :]
            if np.any(ol_flags):
                live_sens[:, ol_flags] = rest_sens[:, ol_flags]
            rates_buf[n_drive:, :] = np.clip(live_sens, 0.0, 220.0)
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
                mn_hz[:, mi] = _pool_top2(f_counts[mi], frame_s).cpu().numpy()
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
    burn = min(25, n_ds // 4)

    out_arms: dict[str, Any] = {}
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * n_flies, (ai + 1) * n_flies
        cyc = []
        for b in range(b0, b1):
            ta = np.mean([ds_thc_pro[burn:, b, li] - ds_thc_ret[burn:, b, li] for li in (0, 3, 4)], axis=0)
            tb = np.mean([ds_thc_pro[burn:, b, li] - ds_thc_ret[burn:, b, li] for li in (1, 2, 5)], axis=0)
            cyc.append(_tripod_cycles(_smooth_gauss(ta - tb)))
        finite_ok = bool(np.all(np.isfinite(dx_mm[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec: dict[str, Any] = {
            "arm": sp["name"], "drives": sp["drives"], "reflex_gain": float(sp["reflex_gain"]),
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
            f"  [{group_name} {sp['name']:24s}] dx={rec['dx_mm_mean']:+5.2f}mm spd={rec['fwd_speed_mm_s_mean']:+5.2f}mm/s "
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

    print("[V3.15] Loading MaleCNS v1.0 min_w=1 + V3.2b rosters + DNg52...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dm = json.loads(DN_MAP_JSON.read_text(encoding="utf-8"))
    dng52_bids = [int(b) for b in {r["type"]: r for r in dm["top_20_bilateral_walking_dns"]}["DNg52"]["bodyIds"]]
    dng52_idx = np.array([raw["id_to_idx"][b] for b in dng52_bids if b in raw["id_to_idx"]], dtype=np.int64)
    dt = {
        "oDN1": ro["dn"]["oDN1"],
        "BDN2": ro["dn"]["BDN2"],
        "DNg16": ro["extra_dns"]["DNg16"],
        "DNg52": dng52_idx,
    }
    n = int(raw["n_neurons"])

    csrs_a85, rin_a85 = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    screen: dict[str, Any] = {}
    print("\n[V3.15] Part A — Adapting HP+CO+Phasic-Tactile Reflex Screen (B=4/arm, 1,000 ms)...", flush=True)
    screen.update(_run_group("SCR_G52", [
        {"name": "DNg52_gi68_rg0.35", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "reflex_gain": 0.35},
        {"name": "DNg52_gi68_rg0.70", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "reflex_gain": 0.70},
        {"name": "DNg52_gi68_rg1.00", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "reflex_gain": 1.00},
        {"name": "DNg52_gi68_ol", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "reflex_gain": 0.70, "open_loop": True},
        {"name": "oDN1_BDN2_gi68_rg0.70", "drives": {"oDN1": 350.0, "BDN2": 250.0}, "reflex_gain": 0.70},
        {"name": "DNg52_gi68_rg0.70_nodn", "drives": {}, "reflex_gain": 0.70},
    ], 4, SCREEN_DUR_MS, GE, GI_68, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 9101))
    screen.update(_run_group("SCR_G16", [
        {"name": "DNg16_gi62_rg0.35", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "reflex_gain": 0.35},
        {"name": "DNg16_gi62_rg0.70", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "reflex_gain": 0.70},
        {"name": "DNg16_gi62_rg1.00", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "reflex_gain": 1.00},
    ], 4, SCREEN_DUR_MS, GE, GI_62, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 9102))

    cands = [
        v for v in screen.values()
        if v["drives"] and not v["open_loop"] and v["upright_frac_mean"] >= 0.90 and v["finite_and_bounded"]
    ]
    if not cands:
        cands = [v for v in screen.values() if v["drives"] and not v["open_loop"] and v["finite_and_bounded"]]
        cands.sort(key=lambda r: (r["upright_frac_mean"], r["dx_mm_mean"]), reverse=True)
    else:
        cands.sort(key=lambda r: (r["fwd_speed_mm_s_mean"], r["dx_mm_mean"]), reverse=True)
    winner = cands[0]
    w_name, w_drives, w_gi, w_rg = winner["arm"], winner["drives"], float(winner["gi"]), float(winner["reflex_gain"])
    print(f"\n[V3.15] Part B — Confirming WINNER '{w_name}' (gi={w_gi}, rg={w_rg}, B=16/arm, 1,500 ms)...", flush=True)

    confirm: dict[str, Any] = {}
    confirm.update(_run_group("CONF_CORE", [
        {"name": "walk_reflex_intact", "drives": w_drives, "reflex_gain": w_rg, "save_traces": True},
        {"name": "walk_reflex_open_loop", "drives": w_drives, "reflex_gain": w_rg, "open_loop": True},
        {"name": "walk_reflex_no_dn_ctrl", "drives": {}, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 9201))
    confirm.update(_run_group("CONF_SFA0", [
        {"name": "walk_reflex_sfa0_ctrl", "drives": w_drives, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.00, ALPHA_RIN, False, n, csrs_a85, ro, dt, dev, 9202))
    confirm.update(_run_group("CONF_ANSIL", [
        {"name": "walk_reflex_an_sil", "drives": w_drives, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.10, ALPHA_RIN, True, n, csrs_a85, ro, dt, dev, 9203))
    del csrs_a85

    csrs_a0, rin_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, device=dev)
    confirm.update(_run_group("CONF_RAW", [
        {"name": "walk_reflex_raw_a0_ctrl", "drives": w_drives, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, GI_A0, 0.10, 0.0, False, n, csrs_a0, ro, dt, dev, 9204))

    ci = confirm["walk_reflex_intact"]
    col = confirm["walk_reflex_open_loop"]
    cnd = confirm["walk_reflex_no_dn_ctrl"]
    cs0 = confirm["walk_reflex_sfa0_ctrl"]
    can = confirm["walk_reflex_an_sil"]
    craw = confirm["walk_reflex_raw_a0_ctrl"]

    stats_out = {
        "intact_vs_open_loop_dx": welch_or_exact(ci["dx_mm_trials"], col["dx_mm_trials"]),
        "intact_vs_open_loop_path_fwd": welch_or_exact(ci["path_fwd_mm_trials"], col["path_fwd_mm_trials"]),
        "intact_vs_open_loop_cycles": welch_or_exact(ci["thc_cycles_trials"], col["thc_cycles_trials"]),
        "intact_vs_nodn_dx": welch_or_exact(ci["dx_mm_trials"], cnd["dx_mm_trials"]),
        "intact_vs_sfa0_cycles": welch_or_exact(ci["thc_cycles_trials"], cs0["thc_cycles_trials"]),
        "intact_vs_an_sil_up": welch_or_exact(ci["upright_frac_trials"], can["upright_frac_trials"]),
        "intact_vs_raw_a0_dx": welch_or_exact(ci["dx_mm_trials"], craw["dx_mm_trials"]),
    }

    beats_v307 = bool(ci["upright_frac_mean"] >= 0.90 and ci["dx_mm_mean"] > 1.20)
    beats_ol = bool(stats_out["intact_vs_open_loop_dx"]["diff"] > 0 and stats_out["intact_vs_open_loop_dx"]["p"] < 0.05)
    all_bounded = all(a["finite_and_bounded"] for a in screen.values()) and all(a["finite_and_bounded"] for a in confirm.values())

    out = {
        "schema_version": "exp_v3_15_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut_adapting_reflex",
        "job59_basis": "Phasic tactile bristles (|dF/dt|, 0 Hz static) + high-gain HP_leg (2.69x) & CO (2.04x) & CS_leg",
        "params": {"g_unit_e": GE, "gi_62": GI_62, "gi_68": GI_68, "gi_a0": GI_A0, "rin_a85": rin_a85, "rin_a0": rin_a0},
        "screen_winner": {"arm": w_name, "drives": w_drives, "gi": w_gi, "reflex_gain": w_rg, "screen_up": winner["upright_frac_mean"], "screen_dx": winner["dx_mm_mean"]},
        "part_a_screen": screen,
        "part_b_confirm": confirm,
        "stats": stats_out,
        "beats_v307_upright_dx": beats_v307,
        "beats_open_loop_p05": beats_ol,
        "all_finite_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.15] BEATS_V307={beats_v307} | BEATS_OL={beats_ol} | ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
