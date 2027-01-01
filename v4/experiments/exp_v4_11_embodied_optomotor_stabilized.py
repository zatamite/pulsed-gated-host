"""Volume 4 Milestone V4.4b: Posturally Stabilized Embodied 3D MuJoCo Optomotor Turning.

Reuses the exact `V4.3b` (`exp_v4_09`) closed-loop `V4.2b` symmetric `ON+OFF` eye +
`V3.16` directional `SNpp` walking loop (`oDN1=350, BDN2=250, DNg16=300`, `rg=0.50`,
`alpha_rin=0.85`), raising `gi` from `0.0072` to `{0.0076, 0.0080}` at `n_flies = 16`
per condition (`B = 48` per `gi` setting, `1,200 ms`) so upright posture (`up >= 0.85`)
converts the massive `+27.9 Hz` `DNa02_RL` steering signal into clean 3D CW vs CCW yaw.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v3/experiments", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v3_16_directional_snpp_walking import (
    ALPHA_RIN,
    DS_FRAMES,
    FRAME_STEPS,
    _build_directional_pos_map,
    _compute_directional_sens_matrix,
    _pack_poi,
    _pool_top2,
    _scale_csr_rows_by_motor_rin,
)
from exp_v4_09_v42b_eye_to_body_optomotor import (
    GE,
    GRADED_EXT_G,
    GRADED_GAIN_HZ,
    NOISE_MV_STD,
    TAU_M_GRADED_MS,
    _build_steer_rosters,
    _make_lamina_filters,
    _optic_frame_mv,
)
from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.optic_v3 import build_malecns_2d_eye_map
from v4.engine.v4_graded_sim import V4GradedBiophysicalSimulator, V4GradedParams

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_11_embodied_optomotor_stabilized.json"
N_FLIES = 16
DUR_MS = 1200.0


@torch.no_grad()
def _run_gi_setting(
    gi_val: float,
    seed: int,
    n: int,
    csrs_walk: dict[str, torch.Tensor],
    ro_v3: dict[str, Any],
    dir_map: dict[str, dict[str, np.ndarray]],
    eye: dict[str, Any],
    ext_np: np.ndarray,
    graded_groups: list[tuple],
    tonic_groups: list[tuple[np.ndarray, float]],
    ro_st: dict[str, torch.Tensor],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    conds = ["Bright_CW", "Bright_CCW", "Static_Grey"]
    B = len(conds) * N_FLIES  # 48
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))
    n_ds = n_frames // DS_FRAMES

    drive_table = {
        "oDN1": ro_v3["dn"]["oDN1"],
        "BDN2": ro_v3["dn"]["BDN2"],
        "DNg16": ro_v3["extra_dns"]["DNg16"],
    }
    arm_specs = [{"name": c, "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}} for c in conds]
    sens_idx = ro_v3["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, N_FLIES)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    ext_t = torch.from_numpy(ext_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=gi_val,
        delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        graded_mode="sigmoid", graded_v_half_mv=-52.0, graded_k_mv=2.0,
    )
    sim = V4GradedBiophysicalSimulator(
        n, B, params, W_exc=csrs_walk["W_exc"], W_inh=csrs_walk["W_inh"],
        sfa_idx=ro_v3["vnc_sfa_idx"],
        graded_groups=graded_groups, tonic_groups=tonic_groups,
        device=dev, seed=seed,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro_v3["mn36_order"]]
    ttmn_l_t = torch.tensor(ro_v3["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro_v3["TTMn_R"], dtype=torch.int64, device=dev)
    st_keys = ("HS_L", "HS_R", "DNp15_L", "DNp15_R", "DNa02_L", "DNa02_R", "DNa01_L", "DNa01_R")
    st_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in st_keys}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    filters = _make_lamina_filters(eye, fms, conds)
    modes = ["resist"] * B
    rg_vec = np.full(B, 0.50, dtype=np.float32)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    x_start = np.zeros(B, dtype=np.float64)
    yaw_prev = np.zeros(B, dtype=np.float64)
    yaw_unwrapped = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)

    ds_com = np.zeros((n_ds, B, 3), dtype=np.float32)
    ds_yaw = np.zeros((n_ds, B), dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        yaw_prev[:] = prev_obs[:, 53].astype(np.float64)
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()

        for fi in range(n_frames):
            t_s = (fi + 0.5) * frame_s
            live_sens, prev_tars_f = _compute_directional_sens_matrix(prev_obs, prev_tars_f, frame_s, ro_v3, dir_map, n_sens, B, modes, rg_vec)
            rates_buf[n_drive:, :] = live_sens
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)
            g_mv = torch.from_numpy(_optic_frame_mv(eye, filters, conds, N_FLIES, t_s)).to(dev)

            f_counts = [torch.zeros((len(mt), B), dtype=torch.float32, device=dev) for mt in mn36_t]
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                for k in st_keys:
                    st_acc[k].add_(sf.index_select(0, ro_st[k]).mean(0))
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

            ynow = obs[:, 53].astype(np.float64)
            yaw_unwrapped += np.arctan2(np.sin(ynow - yaw_prev), np.cos(ynow - yaw_prev))
            yaw_prev[:] = ynow
            up_acc += obs[:, 54].astype(np.float64)
            roll_max = np.maximum(roll_max, np.abs(np.rad2deg(obs[:, 51].astype(np.float64))))
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))

            bi = fi // DS_FRAMES
            if bi < n_ds:
                ds_com[bi] += obs[:, 48:51] / DS_FRAMES
                ds_yaw[bi] += np.rad2deg(yaw_unwrapped).astype(np.float32) / DS_FRAMES

    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    dyaw_deg = np.rad2deg(yaw_unwrapped)
    up_arr = up_acc / n_frames
    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    st_cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in st_acc.items()}

    out_c: dict[str, Any] = {}
    print(f"\n[V4.11 gi={gi_val:.4f}] Closed-Loop Embodied Optomotor (3×16=48 flies, 1,200 ms)", flush=True)
    for ci, cond in enumerate(conds):
        b0, b1 = ci * N_FLIES, (ci + 1) * N_FLIES
        y_sub = dyaw_deg[b0:b1]
        u_sub = up_arr[b0:b1]
        up_mask = u_sub >= 0.85
        hs_rl = st_cpu["HS_R"][b0:b1] - st_cpu["HS_L"][b0:b1]
        dnp_rl = st_cpu["DNp15_R"][b0:b1] - st_cpu["DNp15_L"][b0:b1]
        dna2_rl = st_cpu["DNa02_R"][b0:b1] - st_cpu["DNa02_L"][b0:b1]
        dna1_rl = st_cpu["DNa01_R"][b0:b1] - st_cpu["DNa01_L"][b0:b1]
        rec: dict[str, Any] = {
            "n_flies": N_FLIES,
            "finite_and_bounded": bool(np.all(np.isfinite(y_sub)) and float(max_z[b0:b1].max()) < 50.0),
            "delta_yaw_deg_mean": round(float(y_sub.mean()), 3),
            "delta_yaw_deg_sd": round(float(y_sub.std(ddof=1)), 3),
            "delta_yaw_deg_trials": [round(float(x), 4) for x in y_sub],
            "upright_subset_n": int(up_mask.sum()),
            "upright_subset_yaw_mean": round(float(y_sub[up_mask].mean()), 3) if up_mask.any() else None,
            "dx_mm_mean": round(float(dx_mm[b0:b1].mean()), 3),
            "upright_frac_mean": round(float(u_sub.mean()), 3),
            "roll_max_deg_mean": round(float(roll_max[b0:b1].mean()), 1),
            "HS_RL_mean": round(float(hs_rl.mean()), 2),
            "HS_RL_trials": [round(float(x), 3) for x in hs_rl],
            "DNp15_RL_mean": round(float(dnp_rl.mean()), 2),
            "DNp15_RL_trials": [round(float(x), 3) for x in dnp_rl],
            "DNa02_RL_mean": round(float(dna2_rl.mean()), 2),
            "DNa02_RL_trials": [round(float(x), 3) for x in dna2_rl],
            "DNa01_RL_mean": round(float(dna1_rl.mean()), 2),
            "pop_hz_mean": round(float(pop_hz[b0:b1].mean()), 3),
        }
        if float(u_sub.mean()) >= 0.85:
            rec["yaw_10ms_mean_deg"] = np.round(ds_yaw[:, b0:b1].mean(axis=1), 2).tolist()
            rec["com_10ms_mean_mm"] = np.round(ds_com[:, b0:b1, :].mean(axis=1), 3).tolist()
        out_c[cond] = rec
        print(
            f"  [gi={gi_val:.4f} {cond:12s}] yaw={rec['delta_yaw_deg_mean']:+6.2f}±{rec['delta_yaw_deg_sd']:5.2f}° "
            f"(up85 n={rec['upright_subset_n']:2d}: {rec['upright_subset_yaw_mean']}) dx={rec['dx_mm_mean']:+5.2f}mm "
            f"up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° "
            f"| HS={rec['HS_RL_mean']:+6.2f} DNp15={rec['DNp15_RL_mean']:+6.2f} DNa02={rec['DNa02_RL_mean']:+6.2f} pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )

    cw, ccw, gry = out_c["Bright_CW"], out_c["Bright_CCW"], out_c["Static_Grey"]
    stats = {
        "delta_yaw_cw_vs_ccw": welch_or_exact(cw["delta_yaw_deg_trials"], ccw["delta_yaw_deg_trials"]),
        "delta_yaw_cw_vs_grey": welch_or_exact(cw["delta_yaw_deg_trials"], gry["delta_yaw_deg_trials"]),
        "HS_RL_cw_vs_ccw": welch_or_exact(cw["HS_RL_trials"], ccw["HS_RL_trials"]),
        "DNp15_RL_cw_vs_ccw": welch_or_exact(cw["DNp15_RL_trials"], ccw["DNp15_RL_trials"]),
        "DNa02_RL_cw_vs_ccw": welch_or_exact(cw["DNa02_RL_trials"], ccw["DNa02_RL_trials"]),
    }
    print(f"  -> gi={gi_val:.4f} done in {time.perf_counter()-t0:.1f}s | yaw_p={stats['delta_yaw_cw_vs_ccw']['p']:.3e} (diff={stats['delta_yaw_cw_vs_ccw']['diff']:+.2f}°)", flush=True)
    del sim
    return {"gi": gi_val, "elapsed_sec": round(time.perf_counter() - t0, 2), "conds": out_c, "stats": stats}


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.11 V4.4b] Loading MaleCNS v1.0 min_w=1 + V4.2b eye + Audit 61 directional rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    dir_map, _ = _build_directional_pos_map(raw, ro_v3)
    eye = build_malecns_2d_eye_map(raw)
    ro_st = _build_steer_rosters(raw, ro_v3, dev)
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    l1_idx = np.unique(np.concatenate([eye["l1_L"][0], eye["l1_R"][0]])).astype(np.int64)
    l23_idx = np.unique(np.concatenate([eye["l2_L"][0], eye["l2_R"][0], eye["l3_L"][0], eye["l3_R"][0]])).astype(np.int64)
    ext_np = np.concatenate([eye[k][0] for k in ("l1_L", "l1_R", "l2_L", "l2_R", "l3_L", "l3_R")]).astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([np.where(nt == "Mi1")[0], np.where(nt == "Tm3")[0]])).astype(np.int64)
    t4ab_idx = np.where(np.isin(nt, ["T4a", "T4b"]))[0].astype(np.int64)
    graded_groups = [
        (l1_idx, -52.0, 2.0, GRADED_GAIN_HZ, "sigmoid"),
        (l23_idx, -52.0, 2.0, GRADED_GAIN_HZ, "relu_vrest"),
        (mi1_tm3_idx, -48.5, 2.0, 200.0, "sigmoid"),
    ]
    tonic_groups = [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)]

    csrs_walk, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    runs = {
        "gi_0.0076": _run_gi_setting(0.0076, 15401, n, csrs_walk, ro_v3, dir_map, eye, ext_np, graded_groups, tonic_groups, ro_st, dev),
        "gi_0.0080": _run_gi_setting(0.0080, 15402, n, csrs_walk, ro_v3, dir_map, eye, ext_np, graded_groups, tonic_groups, ro_st, dev),
    }

    yaw_pass = any(r["stats"]["delta_yaw_cw_vs_ccw"]["p"] < 0.05 and r["conds"]["Bright_CW"]["upright_frac_mean"] >= 0.85 for r in runs.values())
    all_bounded = all(c["finite_and_bounded"] for r in runs.values() for c in r["conds"].values())
    dna_pass = any(r["stats"]["DNa02_RL_cw_vs_ccw"]["p"] < 0.05 for r in runs.values())

    out = {
        "schema_version": "exp_v4_11_embodied_optomotor_stabilized_v1",
        "dataset": "malecns_v1.0_traced_only",
        "rin_meta": rin_meta,
        "runs": runs,
        "verdict": {
            "EMBODIED_UPRIGHT_YAW_P05": yaw_pass,
            "DNA02_STEERING_P05": dna_pass,
            "ALL_BOUNDED": all_bounded,
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.11] VERDICT={out['verdict']} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
