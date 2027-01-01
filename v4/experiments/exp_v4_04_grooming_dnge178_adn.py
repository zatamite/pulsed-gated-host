"""Volume 4 Track 2 (V4.1b): Eye-Touch Grooming Upgrade — DNge178_L Solo & aDN Synergies.

Reuses the exact `EmbodiedFlyV32bBody` grooming harness from
`v3/experiments/exp_v3_08b_confirmed_upright_grooming.py` (ZERO edits to frozen `v3/`).

Baseline to beat (`exp_v3_08b` `groom_upright_intact_best`):
  upright_frac = 1.000, t1l_prox_max = 0.516, t1l_prox_mean = 0.378, roll_max = 15.5 deg, pop = 1.91 Hz

Part A (Screen, n_flies=6, 1,000 ms, 9 arms):
  1. ref_v308b_DNg12_DNg16_L      (DNg12_all_L=200, BM_InOm_L=50, DNg16_L=300)
  2. DNge178_L_solo_200           (DNge178_L=200)
  3. DNge178_L_solo_250           (DNge178_L=250)
  4. DNge178_L_plus_BM_InOm_L     (DNge178_L=200, BM_InOm_L=50)
  5. DNge178_L_plus_aDN_L         (DNge178_L=200, aDN_L=150)
  6. DNge024_L_solo_250           (DNge024_L=250)
  7. aDN_L_plus_PFL3_L            (aDN_L=200, PFL3_L=150)
  8. aDN_L_plus_DNpe050_L         (aDN_L=200, DNpe050_L=150)
  9. trap_check_DNg16_L_plus_DNge178_L (DNg16_L=250, DNge178_L=200 — tests 30x30 conflict warning!)

Part B (Confirm, n_flies=16, 1,000 ms, 6 arms):
  1. v4_winner_intact             (saves 10 ms traces)
  2. ref_v308b_intact             (same-session exact V3.08b ref!)
  3. v4_winner_nodust_ctrl        (0 drive)
  4. v4_winner_right_chirality_ctrl (exact L -> R mirrored drive!)
  5. v4_winner_open_loop          (frozen resting proprioception)
  6. v4_winner_an_sa_silenced     (AN + SA silenced)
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
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v3/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v3_08b_confirmed_upright_grooming import (
    ALPHA_RIN,
    BEST_DRIVES,
    CLAMP_HI,
    CLAMP_LO,
    DELTA_G_SFA,
    DS_FRAMES,
    DUR_MS,
    FRAME_STEPS,
    GE,
    GI,
    SENS_GAIN,
    _pool_top2,
    _scale_csr_rows_by_motor_rin,
)
from v2.engine.job52_rosters import LEGS
from v3.engine.embodied_fly_v32b import (
    EmbodiedFlyV32bBody,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v32b_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_04_grooming_dnge178_adn.json"


def _build_lr_drive_table(raw: dict[str, Any], ro: dict[str, Any]) -> dict[str, np.ndarray]:
    nt = raw["node_type"].astype(str)
    nsd = raw["node_side"].astype(str)

    def lr_pair(arr: np.ndarray, name: str) -> dict[str, np.ndarray]:
        l_arr = arr[nsd[arr] == "L"].astype(np.int64)
        r_arr = arr[nsd[arr] == "R"].astype(np.int64)
        assert len(l_arr) > 0, f"Empty L roster for {name}"
        assert len(r_arr) > 0, f"Empty R roster for {name}"
        return {f"{name}_L": l_arr, f"{name}_R": r_arr}

    dt: dict[str, np.ndarray] = {}
    for ty in ("DNge178", "DNge024", "PFL3", "DNpe050"):
        dt.update(lr_pair(np.where(nt == ty)[0], ty))
    dt.update(lr_pair(ro["aDN"], "aDN"))
    dt.update(lr_pair(ro["extra_dns"]["DNg12_all"], "DNg12_all"))
    dt.update(lr_pair(ro["extra_dns"]["DNg16"], "DNg16"))
    dt.update(lr_pair(ro["BM_InOm_all"], "BM_InOm"))
    return dt


def _mirror_drives_l_to_r(drives: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in drives.items():
        if k.endswith("_L"):
            out[k[:-2] + "_R"] = float(v)
        elif k.endswith("_R"):
            out[k[:-2] + "_L"] = float(v)
        else:
            out[k] = float(v)
    return out


def _pack_poi_n(arm_specs: list[dict[str, Any]], drive_table: dict[str, np.ndarray], sens_idx: np.ndarray, n_flies: int):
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
def _run_groom_group(
    group_name: str,
    arm_specs: list[dict[str, Any]],
    n_flies: int,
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
    n_frames = int(round(DUR_MS / fms))
    n_ds = n_frames // DS_FRAMES

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi_n(arm_specs, drive_table, sens_idx, n_flies)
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
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)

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
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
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
            mn_acc += mn_hz

            bi = fi // DS_FRAMES
            if need_trace and bi < n_ds:
                ds_com[bi] += obs[:, 48:51] / DS_FRAMES
                ds_rpy[bi] += obs[:, 51:54] / DS_FRAMES
                ds_jpos[bi] += obs[:, 0:18] / DS_FRAMES
                ds_tf[bi] += obs[:, 36:42] / DS_FRAMES
                ds_prox[bi] += obs[:, 55] / DS_FRAMES
                ds_mn[bi] += mn_hz / DS_FRAMES

    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    adn_hz = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    mn_mean = mn_acc / n_frames

    out_arms: dict[str, Any] = {}
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * n_flies, (ai + 1) * n_flies
        t1l_m = float(mn_mean[b0:b1, 0:6].mean())
        t1r_m = float(mn_mean[b0:b1, 6:12].mean())
        t23_m = float(mn_mean[b0:b1, 12:36].mean())
        finite_ok = bool(np.all(np.isfinite(prox_max[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec: dict[str, Any] = {
            "arm": sp["name"], "drives": sp["drives"],
            "an_sa_silenced": silence_an_sa, "open_loop": bool(sp.get("open_loop", False)),
            "finite_and_bounded": finite_ok, "max_z_mm_global": float(max_z[b0:b1].max()),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_max_sd": float(prox_max[b0:b1].std(ddof=1)) if n_flies > 1 else 0.0,
            "t1l_prox_max_trials": [float(x) for x in prox_max[b0:b1]],
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "t1l_prox_mean_sd": float((prox_acc[b0:b1] / n_frames).std(ddof=1)) if n_flies > 1 else 0.0,
            "t1l_prox_mean_trials": [float(x) for x in (prox_acc[b0:b1] / n_frames)],
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "upright_frac_sd": float((up_acc[b0:b1] / n_frames).std(ddof=1)) if n_flies > 1 else 0.0,
            "upright_frac_trials": [float(x) for x in (up_acc[b0:b1] / n_frames)],
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "t1l_mn_hz_mean": t1l_m,
            "t1r_mn_hz_mean": t1r_m,
            "t23_mn_hz_mean": t23_m,
            "t1l_vs_t23_ratio": float(t1l_m / max(0.5, t23_m)),
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
        }
        if save_flags[ai]:
            med_lane = b0 + int(np.argsort(prox_max[b0:b1])[n_flies // 2])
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
            f"  [{group_name:9s} {sp['name']:32s}] up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° "
            f"pmax={rec['t1l_prox_max_mean']:.3f}±{rec['t1l_prox_max_sd']:.3f} pmean={rec['t1l_prox_mean']:.3f} "
            f"T1L/R/T23={t1l_m:4.1f}/{t1r_m:4.1f}/{t23_m:4.1f} aDN={rec['aDN_hz_mean']:4.1f} pop={rec['pop_hz_mean']:.2f}",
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

    print("[V4.04 Track 2] Loading MaleCNS v1.0 min_w=1 + unilateral L/R grooming rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt = _build_lr_drive_table(raw, ro)
    n = int(raw["n_neurons"])
    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, lo=CLAMP_LO, hi=CLAMP_HI, device=dev)

    print("\n[V4.04] Part A — Screen (9 arms, n_flies=6, 1,000 ms)...", flush=True)
    screen: dict[str, Any] = {}
    screen.update(_run_groom_group("SCR_A1", [
        {"name": "ref_v308b_DNg12_DNg16_L", "drives": dict(BEST_DRIVES)},
        {"name": "DNge178_L_solo_200", "drives": {"DNge178_L": 200.0}},
        {"name": "DNge178_L_solo_250", "drives": {"DNge178_L": 250.0}},
        {"name": "DNge178_L_plus_BM_InOm_L", "drives": {"DNge178_L": 200.0, "BM_InOm_L": 50.0}},
        {"name": "DNge178_L_plus_aDN_L", "drives": {"DNge178_L": 200.0, "aDN_L": 150.0}},
    ], 6, False, n, csrs, ro, dt, dev, 14301))

    screen.update(_run_groom_group("SCR_A2", [
        {"name": "DNge024_L_solo_250", "drives": {"DNge024_L": 250.0}},
        {"name": "aDN_L_plus_PFL3_L", "drives": {"aDN_L": 200.0, "PFL3_L": 150.0}},
        {"name": "aDN_L_plus_DNpe050_L", "drives": {"aDN_L": 200.0, "DNpe050_L": 150.0}},
        {"name": "trap_check_DNg16_L_plus_DNge178_L", "drives": {"DNg16_L": 250.0, "DNge178_L": 200.0}},
    ], 6, False, n, csrs, ro, dt, dev, 14302))

    # Pick best upright (>=0.85) novel V4 candidate (exclude ref & trap_check from winning unless nothing else qualifies)
    novel_cands = [
        v for k, v in screen.items()
        if k not in ("ref_v308b_DNg12_DNg16_L",) and v["upright_frac_mean"] >= 0.85 and v["finite_and_bounded"]
    ]
    if not novel_cands:
        novel_cands = [v for k, v in screen.items() if k != "ref_v308b_DNg12_DNg16_L" and v["finite_and_bounded"]]
        novel_cands.sort(key=lambda r: (r["upright_frac_mean"], r["t1l_prox_max_mean"]), reverse=True)
    else:
        novel_cands.sort(key=lambda r: r["t1l_prox_max_mean"], reverse=True)
    winner = novel_cands[0]
    w_name, w_drives = winner["arm"], winner["drives"]
    w_drives_r = _mirror_drives_l_to_r(w_drives)
    print(f"\n[V4.04] Part B — Confirming WINNER '{w_name}' (drives={w_drives}, R_ctrl={w_drives_r}, n_flies=16, 1,000 ms)...", flush=True)

    confirm: dict[str, Any] = {}
    confirm.update(_run_groom_group("CONF_C1", [
        {"name": "v4_winner_intact", "drives": w_drives, "save_traces": True},
        {"name": "ref_v308b_intact", "drives": dict(BEST_DRIVES)},
        {"name": "v4_winner_nodust_ctrl", "drives": {}},
    ], 16, False, n, csrs, ro, dt, dev, 14401))

    confirm.update(_run_groom_group("CONF_C2", [
        {"name": "v4_winner_right_chirality_ctrl", "drives": w_drives_r},
        {"name": "v4_winner_open_loop", "drives": w_drives, "open_loop": True},
    ], 16, False, n, csrs, ro, dt, dev, 14402))

    confirm.update(_run_groom_group("CONF_ANSA", [
        {"name": "v4_winner_an_sa_silenced", "drives": w_drives},
    ], 16, True, n, csrs, ro, dt, dev, 14403))

    wi = confirm["v4_winner_intact"]
    rf = confirm["ref_v308b_intact"]
    nd = confirm["v4_winner_nodust_ctrl"]
    rc = confirm["v4_winner_right_chirality_ctrl"]
    ol = confirm["v4_winner_open_loop"]
    an = confirm["v4_winner_an_sa_silenced"]

    stats_out: dict[str, Any] = {}
    for cname, carr in (("ref_v308b", rf), ("nodust_ctrl", nd), ("right_chirality_ctrl", rc), ("open_loop", ol), ("an_sa_silenced", an)):
        for mkey, tkey in (
            ("t1l_prox_max", "t1l_prox_max_trials"),
            ("t1l_prox_mean", "t1l_prox_mean_trials"),
            ("upright_frac", "upright_frac_trials"),
        ):
            stats_out[f"winner_vs_{cname}_{mkey}"] = welch_or_exact(wi[tkey], carr[tkey])

    trap = screen["trap_check_DNg16_L_plus_DNge178_L"]
    solo178 = screen["DNge178_L_solo_200"]
    all_bounded = all(a["finite_and_bounded"] for a in screen.values()) and all(a["finite_and_bounded"] for a in confirm.values())

    out = {
        "schema_version": "exp_v4_04_grooming_dnge178_adn_v1",
        "dataset": "malecns_v1.0_traced_only",
        "baseline_v308b_ref": {"arm": "groom_upright_intact_best", "upright_frac": 1.000, "t1l_prox_max": 0.516, "t1l_prox_mean": 0.378, "roll_max_deg": 15.5, "pop_hz": 1.91},
        "roster_counts": {k: int(len(v)) for k, v in dt.items()},
        "params": {"ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "sens_gain": SENS_GAIN, "alpha_rin": ALPHA_RIN, "rin_meta": rin_meta},
        "screen_winner": {"arm": w_name, "drives": w_drives, "drives_right_ctrl": w_drives_r, "screen_pmax": winner["t1l_prox_max_mean"], "screen_up": winner["upright_frac_mean"]},
        "trap_check_summary": {
            "DNge178_L_solo_200_pmax": solo178["t1l_prox_max_mean"],
            "DNge178_L_solo_200_ratio": solo178["t1l_vs_t23_ratio"],
            "trap_DNg16_plus_DNge178_pmax": trap["t1l_prox_max_mean"],
            "trap_DNg16_plus_DNge178_ratio": trap["t1l_vs_t23_ratio"],
            "trap_DNg16_plus_DNge178_up": trap["upright_frac_mean"],
        },
        "part_a_screen": screen,
        "part_b_confirm": confirm,
        "stats": stats_out,
        "verdict": {
            "BEATS_V308B_PMAX": bool(wi["t1l_prox_max_mean"] > 0.516 and wi["upright_frac_mean"] >= 0.90),
            "BEATS_SESSION_REF_P05": bool(stats_out["winner_vs_ref_v308b_t1l_prox_max"]["diff"] > 0 and stats_out["winner_vs_ref_v308b_t1l_prox_max"]["p"] < 0.05),
            "UNILATERAL_LEFT_SPECIFIC": bool(stats_out["winner_vs_right_chirality_ctrl_t1l_prox_max"]["diff"] > 0 and stats_out["winner_vs_right_chirality_ctrl_t1l_prox_max"]["p"] < 0.05),
            "ALL_BOUNDED": all_bounded,
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.04] VERDICT={out['verdict']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
