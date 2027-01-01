"""Volume 4 Milestone V4.5b: Real 3D Embodied MuJoCo Optomotor Yaw Turning.

Directly addresses the `V4.4b` (`exp_v4_11`) root-cause CPU audit:
  - `exp_v4_11` at `gi = 0.0080` already achieved upright posture (`up = 0.977-1.000`),
    live `HS_RL = +55.2 vs -55.6 Hz`, `DNp15_RL = +29.8 vs -46.7 Hz`, `DNa02_RL = +6.25 vs -3.65 Hz
    (p = 3.03e-4)`, AND the right optomotor following sign (`Bright_CW -25.66°` vs `Bright_CCW -21.25°`).
  - However, `Static_Grey` drifted `-22.16°` left, masking the visual turn differential.
    Our CPU audit discovered a 4.32× EM synaptic sampling imbalance in `CO` between
    `T1L` (`45 cells, 19,778 out-syn`) and `T1R` (`18 cells, 4,579 out-syn`), plus a
    `T3L/T3R` imbalance (`49,621` vs `67,238`).

Applies strictly biophysically principled L/R sensory-density parity identically across ALL
visual conditions (`Bright_CW`, `Bright_CCW`, `Static_Grey`), with ZERO per-edge weight edits,
ZERO thorax shortcuts, and ZERO visual-condition cheating:
  - For each L/R leg pair, scales each leg's `CO` and `HP` afferent rate multiplier by
    `clip((S_pair / S_leg) ** alpha_sens, 0.5, 2.5)` (capped at 220 Hz).
  - Stage A (`n = 8`/cond, `B = 24`, `1,500 ms`): screens 3 operating points (`gi=0.0080 std`,
    `gi=0.0076 std`, `gi=0.0078 mod`).
  - Stage B (`n = 16`/cond, `B = 48`, `2,000 ms`): confirms the best upright (`up >= 0.90`)
    candidate from Stage A, logging per-leg `MN36` L/R firing rates during `Static_Grey`.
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

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_13_embodied_optomotor_yaw.json"
LEG_PAIRS = [("T1L", "T1R"), ("T2L", "T2R"), ("T3L", "T3R")]


def _compute_sensory_parity_multipliers(
    raw: dict[str, Any],
    ro_v3: dict[str, Any],
    alpha_sens: float = 1.0,
    lo: float = 0.5,
    hi: float = 2.5,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute per-leg sensory-density parity row multipliers aligned with `all_sens_idx`."""
    pre = raw["pre"]
    sc = np.abs(raw["signed_cnt"].astype(np.float64))
    n = int(raw["n_neurons"])
    out_syn = np.zeros(n, dtype=np.float64)
    np.add.at(out_syn, pre, sc)

    sens_idx = ro_v3["all_sens_idx"]
    g_to_pos = {int(g): i for i, g in enumerate(sens_idx)}
    row_mult = np.ones(len(sens_idx), dtype=np.float32)
    meta: dict[str, Any] = {"alpha_sens": float(alpha_sens), "lo": float(lo), "hi": float(hi), "classes": {}}

    for cname in ("CO", "HP"):
        c_meta: dict[str, Any] = {}
        for l_leg, r_leg in LEG_PAIRS:
            ix_l = ro_v3["sensory"][cname][l_leg]
            ix_r = ro_v3["sensory"][cname][r_leg]
            sl = float(out_syn[ix_l].sum())
            sr = float(out_syn[ix_r].sum())
            s_pair = 0.5 * (sl + sr)
            ml = float(np.clip((s_pair / max(1.0, sl)) ** alpha_sens, lo, hi))
            mr = float(np.clip((s_pair / max(1.0, sr)) ** alpha_sens, lo, hi))
            for g in ix_l:
                row_mult[g_to_pos[int(g)]] = ml
            for g in ix_r:
                row_mult[g_to_pos[int(g)]] = mr
            c_meta[f"{l_leg}_vs_{r_leg}"] = {
                "n_L": int(len(ix_l)), "n_R": int(len(ix_r)),
                "out_syn_L": round(sl, 1), "out_syn_R": round(sr, 1),
                "mult_L": round(ml, 4), "mult_R": round(mr, 4),
            }
        meta["classes"][cname] = c_meta
    return {"row_mult": row_mult}, meta


@torch.no_grad()
def _run_optomotor_arm(
    label: str,
    gi_val: float,
    drives: dict[str, float],
    n_flies: int,
    dur_ms: float,
    seed: int,
    row_mult: np.ndarray | None,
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
    B = len(conds) * n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(dur_ms / fms))
    n_ds = n_frames // DS_FRAMES

    drive_table = {
        "oDN1": ro_v3["dn"]["oDN1"],
        "BDN2": ro_v3["dn"]["BDN2"],
        "DNg16": ro_v3["extra_dns"]["DNg16"],
    }
    arm_specs = [{"name": c, "drives": drives} for c in conds]
    sens_idx = ro_v3["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, n_flies)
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
    mn36_labels = [f"{l}_{nm}" for l, nm, _ in ro_v3["mn36_order"]]
    ttmn_l_t = torch.tensor(ro_v3["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro_v3["TTMn_R"], dtype=torch.int64, device=dev)
    st_keys = ("HS_L", "HS_R", "DNp15_L", "DNp15_R", "DNa02_L", "DNa02_R", "DNa01_L", "DNa01_R")
    st_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in st_keys}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    mn_total_acc = np.zeros((B, 36), dtype=np.float64)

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
            if row_mult is not None:
                live_sens = np.clip(live_sens * row_mult[:, None], 0.0, 220.0)
            rates_buf[n_drive:, :] = live_sens
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)
            g_mv = torch.from_numpy(_optic_frame_mv(eye, filters, conds, n_flies, t_s)).to(dev)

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
            mn_total_acc += mn_hz / n_frames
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
    dur_s = dur_ms * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    st_cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in st_acc.items()}

    out_c: dict[str, Any] = {}
    print(f"\n[V4.13 {label}] gi={gi_val:.4f} drives={drives} n={n_flies}/cond {dur_ms:.0f} ms (parity={'ON' if row_mult is not None else 'OFF'})", flush=True)
    for ci, cond in enumerate(conds):
        b0, b1 = ci * n_flies, (ci + 1) * n_flies
        y_sub = dyaw_deg[b0:b1]
        u_sub = up_arr[b0:b1]
        up_mask = u_sub >= 0.85
        hs_rl = st_cpu["HS_R"][b0:b1] - st_cpu["HS_L"][b0:b1]
        dnp_rl = st_cpu["DNp15_R"][b0:b1] - st_cpu["DNp15_L"][b0:b1]
        dna2_rl = st_cpu["DNa02_R"][b0:b1] - st_cpu["DNa02_L"][b0:b1]
        dna1_rl = st_cpu["DNa01_R"][b0:b1] - st_cpu["DNa01_L"][b0:b1]
        rec: dict[str, Any] = {
            "n_flies": int(n_flies),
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
        if cond == "Static_Grey":
            # Log per-leg MN36 L/R means for bias transparency
            mn_grey = mn_total_acc[b0:b1].mean(axis=0)
            rec["static_grey_mn36_hz"] = {mn36_labels[i]: round(float(mn_grey[i]), 2) for i in range(36)}
            leg_diff = {}
            for ll, lr in LEG_PAIRS:
                vl = sum(mn_grey[i] for i, lb in enumerate(mn36_labels) if lb.startswith(ll + "_"))
                vr = sum(mn_grey[i] for i, lb in enumerate(mn36_labels) if lb.startswith(lr + "_"))
                leg_diff[f"{lr}_minus_{ll}"] = round(float(vr - vl), 2)
            rec["static_grey_leg_mn_R_minus_L"] = leg_diff
        if float(u_sub.mean()) >= 0.85:
            rec["yaw_10ms_mean_deg"] = np.round(ds_yaw[:, b0:b1].mean(axis=1), 2).tolist()
            rec["com_10ms_mean_mm"] = np.round(ds_com[:, b0:b1, :].mean(axis=1), 3).tolist()
        out_c[cond] = rec
        print(
            f"  [{cond:12s}] yaw={rec['delta_yaw_deg_mean']:+6.2f}±{rec['delta_yaw_deg_sd']:5.2f}° "
            f"dx={rec['dx_mm_mean']:+5.2f}mm up={rec['upright_frac_mean']:.3f} "
            f"| HS={rec['HS_RL_mean']:+6.2f} DNp15={rec['DNp15_RL_mean']:+6.2f} DNa02={rec['DNa02_RL_mean']:+6.2f} pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )
    print(f"    Static_Grey MN R-L: {out_c['Static_Grey']['static_grey_leg_mn_R_minus_L']}", flush=True)

    cw, ccw, gry = out_c["Bright_CW"], out_c["Bright_CCW"], out_c["Static_Grey"]
    stats = {
        "delta_yaw_cw_vs_ccw": welch_or_exact(cw["delta_yaw_deg_trials"], ccw["delta_yaw_deg_trials"]),
        "delta_yaw_cw_vs_grey": welch_or_exact(cw["delta_yaw_deg_trials"], gry["delta_yaw_deg_trials"]),
        "delta_yaw_ccw_vs_grey": welch_or_exact(ccw["delta_yaw_deg_trials"], gry["delta_yaw_deg_trials"]),
        "HS_RL_cw_vs_ccw": welch_or_exact(cw["HS_RL_trials"], ccw["HS_RL_trials"]),
        "DNp15_RL_cw_vs_ccw": welch_or_exact(cw["DNp15_RL_trials"], ccw["DNp15_RL_trials"]),
        "DNa02_RL_cw_vs_ccw": welch_or_exact(cw["DNa02_RL_trials"], ccw["DNa02_RL_trials"]),
    }
    print(
        f"  -> {label} done in {time.perf_counter()-t0:.1f}s | yaw CW-CCW={stats['delta_yaw_cw_vs_ccw']['diff']:+.2f}° "
        f"(p={stats['delta_yaw_cw_vs_ccw']['p']:.3e}, d={stats['delta_yaw_cw_vs_ccw']['d']:+.2f})",
        flush=True,
    )
    del sim
    return {
        "label": label, "gi": gi_val, "drives": drives, "n_flies": int(n_flies),
        "dur_ms": float(dur_ms), "sensory_parity": bool(row_mult is not None),
        "elapsed_sec": round(time.perf_counter() - t0, 2), "conds": out_c, "stats": stats,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.13 V4.5b] Loading MaleCNS v1.0 min_w=1 + V4.2b eye + Audit 61 directional rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    dir_map, _ = _build_directional_pos_map(raw, ro_v3)
    eye = build_malecns_2d_eye_map(raw)
    ro_st = _build_steer_rosters(raw, ro_v3, dev)
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    parity_buf, parity_meta = _compute_sensory_parity_multipliers(raw, ro_v3, alpha_sens=1.0, lo=0.5, hi=2.5)
    print(f"  [Sensory Parity Meta] {parity_meta}", flush=True)
    row_mult = parity_buf["row_mult"]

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

    # Stage A: Fast screen (n=8/cond, B=24, 1,500 ms)
    std_drv = {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}
    mod_drv = {"oDN1": 220.0, "BDN2": 150.0, "DNg16": 180.0}
    screen_specs = [
        ("sens_parity_gi0080_std", 0.0080, std_drv, 15501, row_mult),
        ("sens_parity_gi0076_std", 0.0076, std_drv, 15502, row_mult),
        ("sens_parity_gi0078_mod", 0.0078, mod_drv, 15503, row_mult),
    ]
    stage_a: dict[str, Any] = {}
    for lbl, gi, drv, sd, rm in screen_specs:
        stage_a[lbl] = _run_optomotor_arm(
            lbl, gi, drv, 8, 1500.0, sd, rm, n, csrs_walk, ro_v3, dir_map, eye, ext_np, graded_groups, tonic_groups, ro_st, dev
        )

    # Pick best upright (min up >= 0.85) screen candidate by |yaw CW - CCW| / SD (lowest p-value)
    def _rank(r: dict[str, Any]) -> tuple[int, float, float]:
        min_up = min(c["upright_frac_mean"] for c in r["conds"].values())
        return (1 if min_up >= 0.85 else 0, -float(r["stats"]["delta_yaw_cw_vs_ccw"]["p"]), abs(float(r["stats"]["delta_yaw_cw_vs_ccw"]["d"])))

    best_lbl = max(stage_a.keys(), key=lambda k: _rank(stage_a[k]))
    best_cfg = stage_a[best_lbl]
    print(f"\n[V4.13 Stage B] Confirming winner `{best_lbl}` at n=16/cond, 2,000 ms (+ raw no-parity control)...", flush=True)

    stage_b = {
        f"confirm_{best_lbl}_2000ms": _run_optomotor_arm(
            f"confirm_{best_lbl}_2000ms", best_cfg["gi"], best_cfg["drives"], 16, 2000.0, 15601, row_mult,
            n, csrs_walk, ro_v3, dir_map, eye, ext_np, graded_groups, tonic_groups, ro_st, dev
        ),
        f"ctrl_raw_noparity_gi{best_cfg['gi']:.4f}_2000ms": _run_optomotor_arm(
            f"ctrl_raw_noparity_gi{best_cfg['gi']:.4f}_2000ms", best_cfg["gi"], best_cfg["drives"], 16, 2000.0, 15601, None,
            n, csrs_walk, ro_v3, dir_map, eye, ext_np, graded_groups, tonic_groups, ro_st, dev
        ),
    }

    cw_conf = stage_b[f"confirm_{best_lbl}_2000ms"]
    min_up_conf = min(c["upright_frac_mean"] for c in cw_conf["conds"].values())
    verdict = {
        "EMBODIED_UPRIGHT_GE_090": bool(min_up_conf >= 0.90),
        "EMBODIED_UPRIGHT_YAW_P05": bool(min_up_conf >= 0.85 and cw_conf["stats"]["delta_yaw_cw_vs_ccw"]["p"] < 0.05),
        "DNA02_STEERING_P05": bool(cw_conf["stats"]["DNa02_RL_cw_vs_ccw"]["p"] < 0.05),
        "HS_DNp15_CASCADE_INTACT": bool(cw_conf["stats"]["HS_RL_cw_vs_ccw"]["p"] < 1e-10 and cw_conf["stats"]["DNp15_RL_cw_vs_ccw"]["p"] < 1e-10),
        "ALL_BOUNDED": all(c["finite_and_bounded"] for d in (stage_a, stage_b) for r in d.values() for c in r["conds"].values()),
        "winner_label": best_lbl,
    }

    out = {
        "schema_version": "exp_v4_13_embodied_optomotor_yaw_v1",
        "dataset": "malecns_v1.0_traced_only",
        "rin_meta": rin_meta,
        "sensory_parity_meta": parity_meta,
        "stage_a_screen": stage_a,
        "stage_b_confirm": stage_b,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.13] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
