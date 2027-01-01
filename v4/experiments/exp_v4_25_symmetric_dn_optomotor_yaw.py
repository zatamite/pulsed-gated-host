"""Volume 4 Final Science Test (V4.12): Symmetric Walk-DN 3D MuJoCo Optomotor Yaw.

CPU 2-hop L/R symmetry audit of top A100 `walk_stance_hz` descending neurons revealed:
  - `DNge037` is actually MORE left-biased (-20.7% total, T1 -37.0%, T2 -25.1%) than
    `oDN1` (-6.3%), `BDN2` (-2.3%), and `DNg16` (-6.0%).
  - The two most L/R-balanced top A100 walking DNs are `DNp45` (+4.6% total, n=2 [1L/1R])
    and `DNp06` (-0.6% total, T2 +0.0%, n=2 [1L/1R]).

Tests two bit-exact CRN paired arms (`n = 16` each, `B = 48`, `2,000 ms`, `ALPHA_RIN = 1.0`,
`gi = 0.0080`, zero per-edge edits, zero thorax shortcuts):
  1. `DNp45_DNp06_rin1.0`: `{"DNp45": 160.0, "DNp06": 160.0}`
  2. `low_trio_rin1.0`:    `{"oDN1": 100.0, "BDN2": 70.0, "DNg16": 80.0}`

If either arm clears `min_up >= 0.90`, `min_dx >= 0.5 mm`, `ALL_BOUNDED` (`max_pop < 12.0`),
AND `yaw CW - CCW paired_p < 0.05` (positive direction) at `n = 16`, automatically runs a
second CRN batch (`seed = 25002`) and pools all `n = 32` paired flies!
"""

from __future__ import annotations

import math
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
from cx_utils import save_json_finite
from exp_v3_16_directional_snpp_walking import (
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
from exp_v4_18_paired_seed_embodied_yaw import (
    CONDS,
    DUR_MS,
    GI_VAL,
    N_PER_BATCH,
    PairedLaneV4GradedSim,
    _paired_stats,
    _verify_crn_self_test,
)
from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.optic_v3 import build_malecns_2d_eye_map
from v4.engine.v4_graded_sim import V4GradedParams

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_25_symmetric_dn_optomotor_yaw.json"
ALPHA_RIN_V412 = 1.0
CPU_WALK_DN_SYMMETRY_AUDIT = [
    {"dn": "DNge037", "n": "2(1/1)", "T1_as_pct": -37.0, "T2_as_pct": -25.1, "T3_as_pct": 2.1, "tot_as_pct": -20.7},
    {"dn": "DNg61",   "n": "2(1/1)", "T1_as_pct": -42.6, "T2_as_pct": -31.7, "T3_as_pct": 27.5, "tot_as_pct": -33.9},
    {"dn": "DNg100",  "n": "2(1/1)", "T1_as_pct": -23.4, "T2_as_pct": -6.3,  "T3_as_pct": 18.8, "tot_as_pct": -2.3},
    {"dn": "DNp45",   "n": "2(1/1)", "T1_as_pct": -16.0, "T2_as_pct": 14.8,  "T3_as_pct": 15.3, "tot_as_pct": 4.6},
    {"dn": "DNp06",   "n": "2(1/1)", "T1_as_pct": -37.2, "T2_as_pct": 0.0,   "T3_as_pct": 19.4, "tot_as_pct": -0.6},
    {"dn": "DNg16",   "n": "2(1/1)", "T1_as_pct": -24.1, "T2_as_pct": -15.8, "T3_as_pct": 18.9, "tot_as_pct": -6.0},
    {"dn": "oDN1",    "n": "2(1/1)", "T1_as_pct": -27.0, "T2_as_pct": 0.7,   "T3_as_pct": 17.4, "tot_as_pct": -6.3},
    {"dn": "BDN2",    "n": "2(1/1)", "T1_as_pct": -23.4, "T2_as_pct": -6.3,  "T3_as_pct": 18.8, "tot_as_pct": -2.3},
]


@torch.no_grad()
def _run_arm_batch(
    arm_name: str,
    drives: dict[str, float],
    drive_table: dict[str, np.ndarray],
    seed: int,
    n_flies: int,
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
    B = len(CONDS) * n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))

    arm_specs = [{"name": c, "drives": drives} for c in CONDS]
    sens_idx = ro_v3["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, n_flies)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    ext_t = torch.from_numpy(ext_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI_VAL,
        delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        graded_mode="sigmoid", graded_v_half_mv=-52.0, graded_k_mv=2.0,
    )
    sim = PairedLaneV4GradedSim(
        n, B, params, W_exc=csrs_walk["W_exc"], W_inh=csrs_walk["W_inh"],
        sfa_idx=ro_v3["vnc_sfa_idx"],
        graded_groups=graded_groups, tonic_groups=tonic_groups,
        device=dev, seed=seed, n_conds=len(CONDS), n_flies=n_flies,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro_v3["mn36_order"]]
    ttmn_l_t = torch.tensor(ro_v3["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro_v3["TTMn_R"], dtype=torch.int64, device=dev)
    st_keys = ("HS_L", "HS_R", "DNp15_L", "DNp15_R", "DNa02_L", "DNa02_R")
    st_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in st_keys}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    filters = _make_lamina_filters(eye, fms, CONDS)
    modes = ["resist"] * B
    rg_vec = np.full(B, 0.50, dtype=np.float32)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    yaw_prev = np.zeros(B, dtype=np.float64)
    yaw_unwrapped = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    x_start = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)

    with (
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b_cw,
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b_ccw,
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b_gry,
    ):
        bodies = [b_cw, b_ccw, b_gry]
        for bd in bodies:
            bd.reset(seed=seed)
        prev_obs = np.concatenate([
            bd.step(cmds[ci * n_flies:(ci + 1) * n_flies], pert[ci * n_flies:(ci + 1) * n_flies])
            for ci, bd in enumerate(bodies)
        ], axis=0)
        init_pos_max_diff = float(max(
            np.abs(prev_obs[:n_flies, 48:54] - prev_obs[n_flies:2 * n_flies, 48:54]).max(),
            np.abs(prev_obs[:n_flies, 48:54] - prev_obs[2 * n_flies:, 48:54]).max(),
        ))
        print(f"  [{arm_name} seed={seed}] init_pose_max_diff={init_pos_max_diff:.3e}", flush=True)
        x_start[:] = prev_obs[:, 48]
        yaw_prev[:] = prev_obs[:, 53].astype(np.float64)
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()

        for fi in range(n_frames):
            t_s = (fi + 0.5) * frame_s
            live_sens, prev_tars_f = _compute_directional_sens_matrix(
                prev_obs, prev_tars_f, frame_s, ro_v3, dir_map, n_sens, B, modes, rg_vec
            )
            rates_buf[n_drive:, :] = live_sens
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)
            g_mv = torch.from_numpy(_optic_frame_mv(eye, filters, CONDS, n_flies, t_s)).to(dev)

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

            obs = np.concatenate([
                bd.step(cmds[ci * n_flies:(ci + 1) * n_flies], pert[ci * n_flies:(ci + 1) * n_flies])
                for ci, bd in enumerate(bodies)
            ], axis=0)
            prev_obs = obs

            ynow = obs[:, 53].astype(np.float64)
            yaw_unwrapped += np.arctan2(np.sin(ynow - yaw_prev), np.cos(ynow - yaw_prev))
            yaw_prev[:] = ynow
            up_acc += obs[:, 54].astype(np.float64)
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))

    dyaw_deg = np.rad2deg(yaw_unwrapped)
    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    up_arr = up_acc / n_frames
    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    st_cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in st_acc.items()}

    out = {"seed": int(seed), "init_pose_max_diff": init_pos_max_diff, "elapsed_sec": round(time.perf_counter() - t0, 2), "conds": {}}
    for ci, c in enumerate(CONDS):
        b0, b1 = ci * n_flies, (ci + 1) * n_flies
        out["conds"][c] = {
            "yaw_deg": dyaw_deg[b0:b1].tolist(),
            "dx_mm": dx_mm[b0:b1].tolist(),
            "upright": up_arr[b0:b1].tolist(),
            "pop_hz": pop_hz[b0:b1].tolist(),
            "HS_RL": (st_cpu["HS_R"][b0:b1] - st_cpu["HS_L"][b0:b1]).tolist(),
            "DNp15_RL": (st_cpu["DNp15_R"][b0:b1] - st_cpu["DNp15_L"][b0:b1]).tolist(),
            "DNa02_RL": (st_cpu["DNa02_R"][b0:b1] - st_cpu["DNa02_L"][b0:b1]).tolist(),
            "bounded": bool(np.all(np.isfinite(dyaw_deg[b0:b1])) and float(max_z[b0:b1].max()) < 50.0),
        }
        print(
            f"    [{c:12s}] yaw={dyaw_deg[b0:b1].mean():+6.2f}±{dyaw_deg[b0:b1].std(ddof=1):5.2f}° "
            f"dx={dx_mm[b0:b1].mean():+5.2f}mm up={up_arr[b0:b1].mean():.3f} "
            f"HS={np.mean(out['conds'][c]['HS_RL']):+6.1f} DNa02={np.mean(out['conds'][c]['DNa02_RL']):+6.2f} "
            f"pop={pop_hz[b0:b1].mean():.2f}",
            flush=True,
        )
    del sim
    return out


def _summarize_batches(batches: list[dict[str, Any]]) -> dict[str, Any]:
    pooled = {}
    for c in CONDS:
        pooled[c] = {
            k: np.concatenate([np.asarray(b["conds"][c][k], dtype=np.float64) for b in batches])
            for k in ("yaw_deg", "dx_mm", "upright", "pop_hz", "HS_RL", "DNp15_RL", "DNa02_RL")
        }
    stats = {
        "yaw_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["yaw_deg"], pooled["Bright_CCW"]["yaw_deg"]),
        "yaw_CW_vs_Grey": _paired_stats(pooled["Bright_CW"]["yaw_deg"], pooled["Static_Grey"]["yaw_deg"]),
        "yaw_CCW_vs_Grey": _paired_stats(pooled["Bright_CCW"]["yaw_deg"], pooled["Static_Grey"]["yaw_deg"]),
        "HS_RL_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["HS_RL"], pooled["Bright_CCW"]["HS_RL"]),
        "DNp15_RL_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["DNp15_RL"], pooled["Bright_CCW"]["DNp15_RL"]),
        "DNa02_RL_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["DNa02_RL"], pooled["Bright_CCW"]["DNa02_RL"]),
    }
    conds_s = {
        c: {
            "n_flies": int(len(pooled[c]["yaw_deg"])),
            "yaw_deg_mean": round(float(pooled[c]["yaw_deg"].mean()), 3),
            "yaw_deg_sd": round(float(pooled[c]["yaw_deg"].std(ddof=1)), 3),
            "dx_mm_mean": round(float(pooled[c]["dx_mm"].mean()), 3),
            "upright_mean": round(float(pooled[c]["upright"].mean()), 3),
            "pop_hz_mean": round(float(pooled[c]["pop_hz"].mean()), 3),
            "HS_RL_mean": round(float(pooled[c]["HS_RL"].mean()), 2),
            "DNp15_RL_mean": round(float(pooled[c]["DNp15_RL"].mean()), 2),
            "DNa02_RL_mean": round(float(pooled[c]["DNa02_RL"].mean()), 2),
        }
        for c in CONDS
    }
    min_up = min(conds_s[c]["upright_mean"] for c in CONDS)
    min_dx = min(conds_s[c]["dx_mm_mean"] for c in CONDS)
    max_pop = max(conds_s[c]["pop_hz_mean"] for c in CONDS)
    all_bounded = all(b["conds"][c]["bounded"] for b in batches for c in CONDS) and max_pop < 12.0
    ycw = stats["yaw_CW_vs_CCW"]
    pass_arm = bool(min_up >= 0.90 and min_dx >= 0.5 and all_bounded and ycw["mean_diff"] > 0.0 and ycw["paired_p"] < 0.05)
    return {
        "n_pairs": int(len(pooled["Bright_CW"]["yaw_deg"])),
        "summary_conds": conds_s,
        "paired_stats": stats,
        "min_up": round(min_up, 4),
        "min_dx_mm": round(min_dx, 3),
        "max_pop_hz": round(max_pop, 3),
        "all_bounded": all_bounded,
        "crn_init_exact": all(b["init_pose_max_diff"] == 0.0 for b in batches),
        "pass_gate": pass_arm,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    crn_check = _verify_crn_self_test(dev)
    print(f"[V4.25 V4.12] CRN self-test OK: {crn_check}", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    dir_map, _ = _build_directional_pos_map(raw, ro_v3)
    eye = build_malecns_2d_eye_map(raw)
    ro_st = _build_steer_rosters(raw, ro_v3, dev)
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    dnp45_idx = np.where(nt == "DNp45")[0].astype(np.int64)
    dnp06_idx = np.where(nt == "DNp06")[0].astype(np.int64)
    assert len(dnp45_idx) == 2 and len(dnp06_idx) == 2, f"Expected 2 DNp45 & 2 DNp06, got {len(dnp45_idx)}, {len(dnp06_idx)}"
    drive_table = {
        "DNp45": dnp45_idx,
        "DNp06": dnp06_idx,
        "oDN1": ro_v3["dn"]["oDN1"],
        "BDN2": ro_v3["dn"]["BDN2"],
        "DNg16": ro_v3["extra_dns"]["DNg16"],
    }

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
    csrs_walk, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN_V412, device=dev)

    arm_defs = [
        ("DNp45_DNp06_rin1.0", {"DNp45": 160.0, "DNp06": 160.0}),
        ("low_trio_rin1.0", {"oDN1": 100.0, "BDN2": 70.0, "DNg16": 80.0}),
    ]
    arms_batches: dict[str, list[dict[str, Any]]] = {}
    arms_summary: dict[str, Any] = {}

    for aname, drives in arm_defs:
        print(f"\n[V4.25 Screen n=16] `{aname}` drives={drives} ALPHA_RIN={ALPHA_RIN_V412}", flush=True)
        b1 = _run_arm_batch(
            aname, drives, drive_table, 25001, N_PER_BATCH, n, csrs_walk, ro_v3, dir_map,
            eye, ext_np, graded_groups, tonic_groups, ro_st, dev,
        )
        arms_batches[aname] = [b1]
        arms_summary[aname] = _summarize_batches([b1])
        ycw = arms_summary[aname]["paired_stats"]["yaw_CW_vs_CCW"]
        print(
            f"  => [{aname}] CW-CCW={ycw['mean_diff']:+.2f}°±{ycw['sd_diff']:.2f}° "
            f"(p={ycw['paired_p']:.3e}, d_z={ycw['d_z']:+.3f}) up>={arms_summary[aname]['min_up']:.3f} "
            f"dx>={arms_summary[aname]['min_dx_mm']:+.2f}mm PASS={arms_summary[aname]['pass_gate']}",
            flush=True,
        )

    # Automatic n=32 confirmation if either arm clears n=16 gate!
    confirm_arm: str | None = None
    cands = [k for k, v in arms_summary.items() if v["pass_gate"]]
    if cands:
        confirm_arm = max(cands, key=lambda k: (arms_summary[k]["paired_stats"]["yaw_CW_vs_CCW"]["d_z"], -arms_summary[k]["paired_stats"]["yaw_CW_vs_CCW"]["paired_p"]))
        drives_c = dict(arm_defs)[confirm_arm]
        print(f"\n[V4.25 Confirm n=32] Running seed=25002 on `{confirm_arm}`...", flush=True)
        b2 = _run_arm_batch(
            f"{confirm_arm}_b2", drives_c, drive_table, 25002, N_PER_BATCH, n, csrs_walk, ro_v3, dir_map,
            eye, ext_np, graded_groups, tonic_groups, ro_st, dev,
        )
        arms_batches[confirm_arm].append(b2)
        arms_summary[confirm_arm] = _summarize_batches(arms_batches[confirm_arm])

    best_arm = max(
        arms_summary.keys(),
        key=lambda k: (
            1 if arms_summary[k]["pass_gate"] else 0,
            1 if (arms_summary[k]["min_up"] >= 0.90 and arms_summary[k]["all_bounded"]) else 0,
            arms_summary[k]["paired_stats"]["yaw_CW_vs_CCW"]["d_z"],
        ),
    )
    bs = arms_summary[best_arm]
    ycw_b = bs["paired_stats"]["yaw_CW_vs_CCW"]
    dna_b = bs["paired_stats"]["DNa02_RL_CW_vs_CCW"]
    status = "PASS" if (bs["pass_gate"] and bs["n_pairs"] >= 32) else ("PARTIAL" if (bs["min_up"] >= 0.90 and dna_b["paired_p"] < 0.05) else "NO_GO")
    verdict = {
        "STATUS": status,
        "BEST_ARM": best_arm,
        "CONFIRM_N32_ARM": confirm_arm,
        "N_PAIRS": int(bs["n_pairs"]),
        "YAW_CW_VS_CCW_DIFF_DEG": float(ycw_b["mean_diff"]),
        "YAW_CW_VS_CCW_PAIRED_P": float(ycw_b["paired_p"]),
        "YAW_CW_VS_CCW_DZ": float(ycw_b["d_z"]),
        "DNA02_RL_DIFF_HZ": float(dna_b["mean_diff"]),
        "DNA02_RL_PAIRED_P": float(dna_b["paired_p"]),
        "MIN_UPRIGHT": float(bs["min_up"]),
        "MIN_DX_MM": float(bs["min_dx_mm"]),
        "ALL_BOUNDED": bool(bs["all_bounded"]),
        "CRN_INIT_EXACT": bool(bs["crn_init_exact"]),
    }

    save_json_finite({
        "experiment": "exp_v4_25_symmetric_dn_optomotor_yaw",
        "milestone": "V4.12",
        "dataset": "malecns_v1.0_traced_only",
        "config": {"gi": GI_VAL, "alpha_rin": ALPHA_RIN_V412, "dur_ms": DUR_MS, "n_per_batch": N_PER_BATCH},
        "crn_self_test": crn_check,
        "cpu_walk_dn_symmetry_audit": CPU_WALK_DN_SYMMETRY_AUDIT,
        "rin_meta": rin_meta,
        "arms": arms_summary,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\n[V4.25] VERDICT={verdict} | total={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
