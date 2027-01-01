"""Volume 4 Track 1 (V4.1a): Fast Walking Upgrade — DNge037 + IN19A016 Brake Release.

Reuses the exact `EmbodiedFlyV32bBody` + Audit 61 directional `SNpp` `CO/HP` resist loop
from `v3/experiments/exp_v3_16_directional_snpp_walking.py` (ZERO edits to frozen `v3/`).

Baseline to beat (`exp_v3_16` `G16_gi72_resist_rg0.50`):
  dx = +2.37 ± 1.19 mm, spd = +1.30 mm/s, up = 0.973, cyc = 9.0, pop = 2.70 Hz

Part A (Screen, n_flies=6, 1,000 ms, 8 arms):
  1. ref_v316_DNg16             (DNg16=200 Hz)
  2. DNge037_solo               (DNge037=200 Hz)
  3. DNge037_plus_DNg52         (DNge037=200 Hz, DNg52=150 Hz)
  4. DNge037_plus_BDN2          (DNge037=180 Hz, BDN2=150 Hz)
  5. DNge037_plus_DNg16         (DNge037=150 Hz, DNg16=150 Hz)
  6. DNge037_IN19A016_sil       (DNge037=200 Hz, IN19A016 silenced)
  7. DNg16_IN19A016_sil         (DNg16=200 Hz, IN19A016 silenced)
  8. DNge037_DNg52_IN19A016_sil (DNge037=200 Hz, DNg52=150 Hz, IN19A016 silenced)

Part B (Confirm, n_flies=16, 1,500 ms, 6 arms):
  1. winner_intact_closed_loop  (saves 10 ms traces)
  2. ref_v316_DNg16_intact      (same-session baseline!)
  3. winner_open_loop           (frozen resting proprioception)
  4. winner_no_dn_ctrl          (0 DN drive, closed-loop sensory)
  5. winner_an_sa_silenced      (AN + SA silenced)
  6. winner_brake_counterfactual (flip ONLY IN19A016 silence state vs winner!)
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
from exp_v3_16_directional_snpp_walking import (
    ALPHA_RIN,
    CONF_DUR_MS,
    DS_FRAMES,
    FRAME_STEPS,
    GE,
    GI_72,
    SCREEN_DUR_MS,
    _build_directional_pos_map,
    _compute_directional_sens_matrix,
    _pack_poi,
    _pool_top2,
    _scale_csr_rows_by_motor_rin,
    _smooth_gauss,
    _tripod_cycles,
)
from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_03_walking_dnge037_in19a016.json"
RG = 0.50
DELTA_G_SFA = 0.10


@torch.no_grad()
def _run_walk_group(
    group_name: str,
    arm_specs: list[dict[str, Any]],
    n_flies: int,
    dur_ms: float,
    silence_idx: np.ndarray | None,
    n: int,
    csrs: dict[str, Any],
    ro: dict[str, Any],
    dir_map: dict[str, dict[str, np.ndarray]],
    drive_table: dict[str, np.ndarray],
    dev: torch.device,
    seed: int,
    sil_label: str = "none",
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

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI_72,
        delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0,
    )
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro["vnc_sfa_idx"],
        silence_idx=silence_idx,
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
        ds_mn = np.zeros((n_ds, B, 36), dtype=np.float32)

    modes = ["resist"] * B
    rg_vec = np.full(B, RG, dtype=np.float32)
    ol_flags = np.array([bool(sp.get("open_loop", False)) for sp in arm_specs for _ in range(n_flies)], dtype=bool)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()
        rest_sens, _ = _compute_directional_sens_matrix(prev_obs, prev_tars_f, frame_s, ro, dir_map, n_sens, B, modes, rg_vec)

        for fi in range(n_frames):
            live_sens, prev_tars_f = _compute_directional_sens_matrix(prev_obs, prev_tars_f, frame_s, ro, dir_map, n_sens, B, modes, rg_vec)
            if np.any(ol_flags):
                live_sens[:, ol_flags] = rest_sens[:, ol_flags]
            rates_buf[n_drive:, :] = live_sens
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
        spd_trials = (spd_acc[b0:b1] / n_frames).tolist()
        up_trials = (up_acc[b0:b1] / n_frames).tolist()
        finite_ok = bool(np.all(np.isfinite(dx_mm[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec: dict[str, Any] = {
            "arm": sp["name"],
            "drives": sp["drives"],
            "silence": sil_label,
            "in19a016_silenced": bool(sil_label == "IN19A016"),
            "an_sa_silenced": bool(sil_label == "AN+SA"),
            "open_loop": bool(sp.get("open_loop", False)),
            "mode": "resist",
            "reflex_gain": RG,
            "alpha_rin": ALPHA_RIN,
            "ge": GE, "gi": GI_72, "delta_g_sfa": DELTA_G_SFA,
            "finite_and_bounded": finite_ok,
            "max_z_mm_global": float(max_z[b0:b1].max()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "dx_mm_sd": float(dx_mm[b0:b1].std(ddof=1)) if n_flies > 1 else 0.0,
            "dx_mm_trials": [float(x) for x in dx_mm[b0:b1]],
            "path_fwd_mm_mean": float(path_fwd[b0:b1].mean()),
            "path_fwd_mm_trials": [float(x) for x in path_fwd[b0:b1]],
            "fwd_speed_mm_s_mean": float(np.mean(spd_trials)),
            "fwd_speed_mm_s_sd": float(np.std(spd_trials, ddof=1)) if n_flies > 1 else 0.0,
            "fwd_speed_mm_s_trials": [float(x) for x in spd_trials],
            "upright_frac_mean": float(np.mean(up_trials)),
            "upright_frac_sd": float(np.std(up_trials, ddof=1)) if n_flies > 1 else 0.0,
            "upright_frac_trials": [float(x) for x in up_trials],
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "tripod_cycles_mean": float(np.mean(cyc)),
            "tripod_cycles_sd": float(np.std(cyc, ddof=1)) if n_flies > 1 else 0.0,
            "tripod_cycles_trials": [float(x) for x in cyc],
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
                "mn36_rep_hz": np.round(ds_mn[:, med_lane, :], 1).tolist(),
            }
        out_arms[sp["name"]] = rec
        print(
            f"  [{group_name:9s} {sp['name']:27s}] dx={rec['dx_mm_mean']:+5.2f}±{rec['dx_mm_sd']:.2f}mm "
            f"spd={rec['fwd_speed_mm_s_mean']:+5.2f} up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° "
            f"cyc={rec['tripod_cycles_mean']:4.1f} pop={rec['pop_hz_mean']:.2f} sil={sil_label}",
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

    print("[V4.03 Track 1] Loading MaleCNS v1.0 min_w=1 + DNge037/DNg52/BDN2/DNg16/IN19A016 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dir_map, dir_meta = _build_directional_pos_map(raw, ro)
    nt = raw["node_type"].astype(str)

    dnge037_idx = np.where(nt == "DNge037")[0].astype(np.int64)
    in19_idx = np.where(nt == "IN19A016")[0].astype(np.int64)
    an_sa_idx = np.unique(np.concatenate([ro["an_idx"], ro["sa_idx"]])).astype(np.int64)
    assert len(dnge037_idx) == 2, f"Expected 2 DNge037, got {len(dnge037_idx)}"
    assert len(in19_idx) == 12, f"Expected 12 IN19A016, got {len(in19_idx)}"

    dt = {
        "DNge037": dnge037_idx,
        "DNg52": ro["extra_dns"]["DNg52"],
        "BDN2": ro["dn"]["BDN2"],
        "DNg16": ro["extra_dns"]["DNg16"],
    }
    n = int(raw["n_neurons"])
    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)

    print("\n[V4.03] Part A — Screen (8 arms, n_flies=6, 1,000 ms)...", flush=True)
    screen: dict[str, Any] = {}
    screen.update(_run_walk_group("SCR_INT", [
        {"name": "ref_v316_DNg16", "drives": {"DNg16": 200.0}},
        {"name": "DNge037_solo", "drives": {"DNge037": 200.0}},
        {"name": "DNge037_plus_DNg52", "drives": {"DNge037": 200.0, "DNg52": 150.0}},
        {"name": "DNge037_plus_BDN2", "drives": {"DNge037": 180.0, "BDN2": 150.0}},
        {"name": "DNge037_plus_DNg16", "drives": {"DNge037": 150.0, "DNg16": 150.0}},
    ], 6, SCREEN_DUR_MS, None, n, csrs, ro, dir_map, dt, dev, 14101, sil_label="none"))

    screen.update(_run_walk_group("SCR_IN19", [
        {"name": "DNge037_IN19A016_sil", "drives": {"DNge037": 200.0}},
        {"name": "DNg16_IN19A016_sil", "drives": {"DNg16": 200.0}},
        {"name": "DNge037_DNg52_IN19A016_sil", "drives": {"DNge037": 200.0, "DNg52": 150.0}},
    ], 6, SCREEN_DUR_MS, in19_idx, n, csrs, ro, dir_map, dt, dev, 14102, sil_label="IN19A016"))

    # Select highest-dx upright non-reference arm
    cands = [
        v for k, v in screen.items()
        if k != "ref_v316_DNg16" and v["upright_frac_mean"] >= 0.88 and v["finite_and_bounded"]
    ]
    if not cands:
        cands = [v for k, v in screen.items() if k != "ref_v316_DNg16" and v["finite_and_bounded"]]
        cands.sort(key=lambda r: (r["upright_frac_mean"], r["dx_mm_mean"]), reverse=True)
    else:
        cands.sort(key=lambda r: r["dx_mm_mean"], reverse=True)
    winner = cands[0]
    w_name = winner["arm"]
    w_drives = winner["drives"]
    w_in19_sil = bool(winner["in19a016_silenced"])
    w_sil_arr = in19_idx if w_in19_sil else None
    w_sil_lbl = "IN19A016" if w_in19_sil else "none"
    cf_sil_arr = None if w_in19_sil else in19_idx
    cf_sil_lbl = "none" if w_in19_sil else "IN19A016"
    print(f"\n[V4.03] Part B — Confirming WINNER '{w_name}' (drives={w_drives}, sil={w_sil_lbl}, n_flies=16, 1,500 ms)...", flush=True)

    confirm: dict[str, Any] = {}
    confirm.update(_run_walk_group("CONF_WIN", [
        {"name": "winner_intact_closed_loop", "drives": w_drives, "save_traces": True},
        {"name": "winner_open_loop", "drives": w_drives, "open_loop": True},
        {"name": "winner_no_dn_ctrl", "drives": {}},
    ], 16, CONF_DUR_MS, w_sil_arr, n, csrs, ro, dir_map, dt, dev, 14201, sil_label=w_sil_lbl))

    confirm.update(_run_walk_group("CONF_REF", [
        {"name": "ref_v316_DNg16_intact", "drives": {"DNg16": 200.0}},
    ], 16, CONF_DUR_MS, None, n, csrs, ro, dir_map, dt, dev, 14202, sil_label="none"))

    confirm.update(_run_walk_group("CONF_ANSA", [
        {"name": "winner_an_sa_silenced", "drives": w_drives},
    ], 16, CONF_DUR_MS, an_sa_idx, n, csrs, ro, dir_map, dt, dev, 14203, sil_label="AN+SA"))

    confirm.update(_run_walk_group("CONF_CF", [
        {"name": "winner_brake_counterfactual", "drives": w_drives},
    ], 16, CONF_DUR_MS, cf_sil_arr, n, csrs, ro, dir_map, dt, dev, 14204, sil_label=cf_sil_lbl))

    wi = confirm["winner_intact_closed_loop"]
    rf = confirm["ref_v316_DNg16_intact"]
    ol = confirm["winner_open_loop"]
    nd = confirm["winner_no_dn_ctrl"]
    an = confirm["winner_an_sa_silenced"]
    cf = confirm["winner_brake_counterfactual"]

    stats_out: dict[str, Any] = {}
    for cname, carr in (("ref_v316", rf), ("open_loop", ol), ("no_dn_ctrl", nd), ("an_sa_silenced", an), ("brake_counterfactual", cf)):
        for mkey, tkey in (
            ("dx_mm", "dx_mm_trials"),
            ("fwd_speed_mm_s", "fwd_speed_mm_s_trials"),
            ("upright_frac", "upright_frac_trials"),
            ("tripod_cycles", "tripod_cycles_trials"),
        ):
            stats_out[f"winner_vs_{cname}_{mkey}"] = welch_or_exact(wi[tkey], carr[tkey])

    beats_v316_dx = bool(wi["dx_mm_mean"] > 2.37 and wi["upright_frac_mean"] >= 0.90)
    beats_session_ref = bool(stats_out["winner_vs_ref_v316_dx_mm"]["diff"] > 0 and stats_out["winner_vs_ref_v316_dx_mm"]["p"] < 0.05)
    beats_ol = bool(stats_out["winner_vs_open_loop_dx_mm"]["diff"] > 0 and stats_out["winner_vs_open_loop_dx_mm"]["p"] < 0.05)
    all_bounded = all(a["finite_and_bounded"] for a in screen.values()) and all(a["finite_and_bounded"] for a in confirm.values())

    out = {
        "schema_version": "exp_v4_03_walking_dnge037_in19a016_v1",
        "dataset": "malecns_v1.0_traced_only",
        "baseline_v316_ref": {"arm": "G16_gi72_resist_rg0.50", "dx_mm": 2.37, "fwd_speed_mm_s": 1.30, "upright_frac": 0.973, "tripod_cycles": 9.0, "pop_hz": 2.70},
        "roster_counts": {k: int(len(v)) for k, v in dt.items()} | {"IN19A016": int(len(in19_idx))},
        "audit61_basis": dir_meta,
        "params": {"ge": GE, "gi": GI_72, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "reflex_gain": RG, "rin_meta": rin_meta},
        "screen_winner": {"arm": w_name, "drives": w_drives, "in19a016_silenced": w_in19_sil, "screen_dx_mm": winner["dx_mm_mean"], "screen_up": winner["upright_frac_mean"]},
        "part_a_screen": screen,
        "part_b_confirm": confirm,
        "stats": stats_out,
        "verdict": {
            "BEATS_V316_DX": beats_v316_dx,
            "BEATS_SESSION_REF_P05": beats_session_ref,
            "BEATS_OPEN_LOOP": beats_ol,
            "ALL_BOUNDED": all_bounded,
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.03] VERDICT={out['verdict']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
