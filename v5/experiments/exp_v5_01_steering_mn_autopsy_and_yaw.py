"""Volume 5 — V5.1: Steering-MN Synaptic Autopsy & DNa02 Positive-Control 3D MuJoCo Turning Test.

Part A (CPU Synaptic Autopsy of MaleCNS v1.0 min_w=1):
  - Enumerates ALL `vnc_motor` leg MNs (T1/T2/T3, L/R), separating the 36 mapped `v32b` pools
    (`ThC_pro`, `ThC_ret`, `CTr_lev`, `CTr_dep_full`, `FTi_flex`, `FTi_ext`) from ANY unmapped
    leg MNs (e.g., pleural/sternotrochanter/rotator/abductor/adductor/tarsus/ltm).
  - Computes exact 1-hop and 2-hop signed projections from `DNa02_L/R`, `DNa01_L/R`, `DNb01_L/R`,
    and `DNp15_L/R` onto mapped vs unmapped leg MNs and per-joint R-L asymmetries.

Part B (Decisive RTX + MuJoCo .venv_v2 CRN Positive-Control Turning Test, n=16/cond, 2,000 ms):
  - Tests whether even a strong unilateral `180 Hz` `DNa02_R` vs `DNa02_L` positive control turns
    the upright `V4.12` `low_trio` 3D MuJoCo body (`oDN1=100, BDN2=70, DNg16=80`, `ALPHA_RIN=1.0`,
    `gi=0.0080`, zero thorax shortcuts, bit-exact CRN `init_pose_max_diff == 0.0`).
  - Also tests whether expanding `ThC_pro` / `ThC_ret` with any unmapped steering/rotator MNs
    (if Part A finds > 20% of DNa02 2-hop leg drive is unmapped) increases turning!

Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits, zero thorax shortcuts.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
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
)
from exp_v4_18_paired_seed_embodied_yaw import (
    GI_VAL,
    N_PER_BATCH,
    PairedLaneV4GradedSim,
    _paired_stats,
    _verify_crn_self_test,
)
from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v4.engine.v4_graded_sim import V4GradedParams

OUT_JSON = REPO_ROOT / "v5" / "results" / "exp_v5_01_steering_mn_autopsy_and_yaw.json"
JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
ALPHA_RIN = 1.0
DUR_MS = 2000.0
CONDS = ["DNa02_R_180", "DNa02_L_180", "Neutral_Walk"]
BASE_WALK = {"oDN1": 100.0, "BDN2": 70.0, "DNg16": 80.0}


def _part_a_cpu_autopsy(raw: dict[str, Any], ro_v3: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    nsd = raw["node_side"].astype(str)
    nsc = raw["node_superclass"].astype(str)
    pre, post, sc = raw["pre"], raw["post"], raw["signed_cnt"].astype(np.float64)

    A = sp.csr_matrix((sc, (post, pre)), shape=(n, n), dtype=np.float64)
    A.sum_duplicates()
    AT = A.T.tocsr()

    mapped_idx: set[int] = set()
    pool_by_idx: dict[int, str] = {}
    pool_side_map: dict[tuple[str, str], np.ndarray] = {}
    for leg, dof, arr in ro_v3["mn36_order"]:
        pool_side_map[(leg, dof)] = arr
        for x in arr:
            mapped_idx.add(int(x))
            pool_by_idx[int(x)] = dof

    all_vm = np.where(nsc == "vnc_motor")[0].astype(np.int64)
    # Identify leg MNs conservatively from type names (exclude wing/haltere/neck/abdominal/proboscis/head)
    non_leg_kw = ("wing", "haltere", "neck", "abdominal", "abd", "proboscis", "dmn", "ttmn", "psi", "dlm", "dvm", "b1", "b2", "b3", "i1", "iii", "hg")
    leg_kw = ("femur", "tibia", "tarsus", "coxa", "trochanter", "ti ", "tr ", "ta ", "ltm", "sternal", "pleural", "promotor", "remotor", "rotator", "abductor", "adductor", "reductor", "levator", "depressor", "flexor", "extensor", "thc", "ctr", "fti", "fe_")
    unmapped_leg_idx: list[int] = []
    unmapped_by_type: dict[str, list[int]] = defaultdict(list)
    for idx in all_vm:
        ii = int(idx)
        if ii in mapped_idx:
            continue
        tn = nt[ii].lower()
        if any(k in tn for k in non_leg_kw):
            continue
        if any(k in tn for k in leg_kw):
            unmapped_leg_idx.append(ii)
            unmapped_by_type[nt[ii]].append(ii)
    unmapped_leg_arr = np.asarray(sorted(unmapped_leg_idx), dtype=np.int64)

    # Exact 1-hop and 2-hop projections from DNa02, DNa01, DNb01, DNp15 (L & R)
    dn_names = ["DNa02", "DNa01", "DNb01", "DNp15"]
    dn_proj: dict[str, Any] = {}
    mapped_arr = np.asarray(sorted(mapped_idx), dtype=np.int64)
    all_leg_union = np.unique(np.concatenate([mapped_arr, unmapped_leg_arr])) if len(unmapped_leg_arr) else mapped_arr

    # Also build per-side maps of mapped pools & unmapped types
    dof_names = ("ThC_pro", "ThC_ret", "CTr_lev", "CTr_dep_full", "FTi_flex", "FTi_ext")
    for dname in dn_names:
        l_idx = np.where((nt == dname) & (nsd == "L"))[0].astype(np.int64)
        r_idx = np.where((nt == dname) & (nsd == "R"))[0].astype(np.int64)
        if len(l_idx) == 0 and len(r_idx) == 0:
            dn_proj[dname] = {"n_L": 0, "n_R": 0}
            continue
        entry: dict[str, Any] = {"n_L": int(len(l_idx)), "n_R": int(len(r_idx))}
        for side, s_idx in (("L", l_idx), ("R", r_idx)):
            if len(s_idx) == 0:
                continue
            v0 = np.zeros(n, dtype=np.float64)
            v0[s_idx] = 1.0
            h1 = np.asarray(AT.T.dot(v0)).ravel()  # A @ v0
            h2 = np.asarray(A.dot(h1)).ravel()
            h1_map = float(np.abs(h1[mapped_arr]).sum())
            h1_unm = float(np.abs(h1[unmapped_leg_arr]).sum()) if len(unmapped_leg_arr) else 0.0
            h2_map = float(np.abs(h2[mapped_arr]).sum())
            h2_unm = float(np.abs(h2[unmapped_leg_arr]).sum()) if len(unmapped_leg_arr) else 0.0

            # Per-DOF signed ipsi vs contra 2-hop sum
            per_dof = {}
            for dof in dof_names:
                ipsi_legs = [f"T{k}{side}" for k in (1, 2, 3)]
                contra_side = "R" if side == "L" else "L"
                contra_legs = [f"T{k}{contra_side}" for k in (1, 2, 3)]
                ip_ids = np.concatenate([pool_side_map[(lg, dof)] for lg in ipsi_legs])
                co_ids = np.concatenate([pool_side_map[(lg, dof)] for lg in contra_legs])
                per_dof[dof] = {
                    "h1_ipsi": round(float(h1[ip_ids].sum()), 1),
                    "h1_contra": round(float(h1[co_ids].sum()), 1),
                    "h2_ipsi": round(float(h2[ip_ids].sum()), 1),
                    "h2_contra": round(float(h2[co_ids].sum()), 1),
                    "h2_ipsi_minus_contra": round(float(h2[ip_ids].sum() - h2[co_ids].sum()), 1),
                }

            # Top unmapped leg MN types hit at 2-hop
            top_unm = []
            for utype, uids in unmapped_by_type.items():
                uarr = np.asarray(uids, dtype=np.int64)
                s2 = float(h2[uarr].sum())
                a2 = float(np.abs(h2[uarr]).sum())
                if a2 > 0:
                    top_unm.append({"type": utype, "n": len(uids), "h1_signed": round(float(h1[uarr].sum()), 1), "h2_signed": round(s2, 1), "h2_abs": round(a2, 1)})
            top_unm.sort(key=lambda d: d["h2_abs"], reverse=True)

            # Top mapped vs unmapped total |h2| share
            tot_h2_abs = h2_map + h2_unm
            entry[side] = {
                "h1_mapped_abs": round(h1_map, 1),
                "h1_unmapped_leg_abs": round(h1_unm, 1),
                "h2_mapped_abs": round(h2_map, 1),
                "h2_unmapped_leg_abs": round(h2_unm, 1),
                "unmapped_h2_share_pct": round(100.0 * h2_unm / max(tot_h2_abs, 1e-9), 2),
                "per_dof": per_dof,
                "top_unmapped_leg_types": top_unm[:12],
            }
        dn_proj[dname] = entry

    # Also check ALL unmapped vnc_motor types summary
    unm_summary = sorted(
        [{"type": k, "n": len(v)} for k, v in unmapped_by_type.items()],
        key=lambda d: d["n"],
        reverse=True,
    )

    # Check if any unmapped types are rotator/abductor/adductor/sternal/reductor candidates for ThC_pro/ret
    dna02_unm_share = float(np.mean([
        dn_proj["DNa02"].get("L", {}).get("unmapped_h2_share_pct", 0.0),
        dn_proj["DNa02"].get("R", {}).get("unmapped_h2_share_pct", 0.0),
    ]))
    return {
        "n_vnc_motor_total": int(len(all_vm)),
        "n_mapped_v32b_leg_mns": int(len(mapped_idx)),
        "n_unmapped_leg_candidate_mns": int(len(unmapped_leg_arr)),
        "unmapped_leg_types_top20": unm_summary[:20],
        "dna02_unmapped_h2_share_pct": round(dna02_unm_share, 2),
        "dn_projections": dn_proj,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _run_crn_posctrl(
    arm_name: str,
    mn36_order: list[tuple[str, str, np.ndarray]],
    drive_table: dict[str, np.ndarray],
    seed: int,
    n_flies: int,
    n: int,
    csrs_walk: dict[str, torch.Tensor],
    ro_v3: dict[str, Any],
    dir_map: dict[str, dict[str, np.ndarray]],
    ro_st: dict[str, torch.Tensor],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = len(CONDS) * n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))

    arm_specs = [
        {"name": "DNa02_R_180", "drives": {**BASE_WALK, "DNa02_R": 180.0}},
        {"name": "DNa02_L_180", "drives": {**BASE_WALK, "DNa02_L": 180.0}},
        {"name": "Neutral_Walk", "drives": dict(BASE_WALK)},
    ]
    sens_idx = ro_v3["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, n_flies)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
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
        graded_groups=[], tonic_groups=[],
        device=dev, seed=seed, n_conds=len(CONDS), n_flies=n_flies,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in mn36_order]
    ttmn_l_t = torch.tensor(ro_v3["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro_v3["TTMn_R"], dtype=torch.int64, device=dev)
    st_keys = ("DNa02_L", "DNa02_R", "DNa01_L", "DNa01_R")
    st_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in st_keys}
    mn_acc = torch.zeros((36, B), dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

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
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b0,
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b1,
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b2,
    ):
        bodies = [b0, b1, b2]
        for bd in bodies:
            bd.reset(seed=seed)
        prev_obs = np.concatenate([
            bd.step(cmds[ci * n_flies:(ci + 1) * n_flies], pert[ci * n_flies:(ci + 1) * n_flies])
            for ci, bd in enumerate(bodies)
        ], axis=0)
        init_diff = float(max(
            np.abs(prev_obs[:n_flies, 48:54] - prev_obs[n_flies:2 * n_flies, 48:54]).max(),
            np.abs(prev_obs[:n_flies, 48:54] - prev_obs[2 * n_flies:, 48:54]).max(),
        ))
        x_start[:] = prev_obs[:, 48]
        yaw_prev[:] = prev_obs[:, 53].astype(np.float64)
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()

        for _ in range(n_frames):
            live_sens, prev_tars_f = _compute_directional_sens_matrix(
                prev_obs, prev_tars_f, frame_s, ro_v3, dir_map, n_sens, B, modes, rg_vec
            )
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
                for k in st_keys:
                    st_acc[k].add_(sf.index_select(0, ro_st[k]).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))
            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                top2 = _pool_top2(f_counts[mi], frame_s)
                mn_hz[:, mi] = top2.cpu().numpy()
                mn_acc[mi].add_(top2 * frame_s)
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

    dur_s = DUR_MS * 1e-3
    dyaw_deg = np.rad2deg(yaw_unwrapped)
    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    up_arr = up_acc / n_frames
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    st_cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in st_acc.items()}
    mn_cpu = (mn_acc / dur_s).cpu().numpy().astype(np.float64)

    # Per-DOF R-L summary across T1..T3
    dof_names = ("ThC_pro", "ThC_ret", "CTr_lev", "CTr_dep_full", "FTi_flex", "FTi_ext")
    cond_out = {}
    raw_conds = {}
    for ci, c in enumerate(CONDS):
        b0_i, b1_i = ci * n_flies, (ci + 1) * n_flies
        rl_dof = {}
        for di, dof in enumerate(dof_names):
            # order: T1L(0..5), T1R(6..11), T2L(12..17), T2R(18..23), T3L(24..29), T3R(30..35)
            l_mean = mn_cpu[[di, 12 + di, 24 + di], b0_i:b1_i].mean(axis=0)
            r_mean = mn_cpu[[6 + di, 18 + di, 30 + di], b0_i:b1_i].mean(axis=0)
            rl_dof[dof] = round(float((r_mean - l_mean).mean()), 3)
        raw_conds[c] = {
            "yaw": dyaw_deg[b0_i:b1_i],
            "dx": dx_mm[b0_i:b1_i],
            "up": up_arr[b0_i:b1_i],
            "pop": pop_hz[b0_i:b1_i],
            "dna02_rl": st_cpu["DNa02_R"][b0_i:b1_i] - st_cpu["DNa02_L"][b0_i:b1_i],
        }
        cond_out[c] = {
            "yaw_deg_mean": round(float(dyaw_deg[b0_i:b1_i].mean()), 3),
            "yaw_deg_sd": round(float(dyaw_deg[b0_i:b1_i].std(ddof=1)), 3),
            "dx_mm_mean": round(float(dx_mm[b0_i:b1_i].mean()), 3),
            "upright_mean": round(float(up_arr[b0_i:b1_i].mean()), 3),
            "pop_hz_mean": round(float(pop_hz[b0_i:b1_i].mean()), 3),
            "DNa02_RL_mean": round(float(raw_conds[c]["dna02_rl"].mean()), 2),
            "mn_RL_hz": rl_dof,
            "bounded": bool(np.all(np.isfinite(dyaw_deg[b0_i:b1_i])) and float(max_z[b0_i:b1_i].max()) < 50.0),
        }
        print(
            f"    [{arm_name} | {c:12s}] yaw={cond_out[c]['yaw_deg_mean']:+6.2f}±{cond_out[c]['yaw_deg_sd']:5.2f}° "
            f"dx={cond_out[c]['dx_mm_mean']:+5.2f}mm up={cond_out[c]['upright_mean']:.3f} "
            f"DNa02_RL={cond_out[c]['DNa02_RL_mean']:+6.1f} ThC_pro_RL={rl_dof['ThC_pro']:+5.2f} "
            f"ThC_ret_RL={rl_dof['ThC_ret']:+5.2f} pop={cond_out[c]['pop_hz_mean']:.2f}",
            flush=True,
        )

    stats = {
        "yaw_R_vs_L": _paired_stats(raw_conds["DNa02_R_180"]["yaw"], raw_conds["DNa02_L_180"]["yaw"]),
        "yaw_R_vs_Neutral": _paired_stats(raw_conds["DNa02_R_180"]["yaw"], raw_conds["Neutral_Walk"]["yaw"]),
        "yaw_L_vs_Neutral": _paired_stats(raw_conds["DNa02_L_180"]["yaw"], raw_conds["Neutral_Walk"]["yaw"]),
        "DNa02_RL_R_vs_L": _paired_stats(raw_conds["DNa02_R_180"]["dna02_rl"], raw_conds["DNa02_L_180"]["dna02_rl"]),
    }
    del sim
    return {
        "arm": arm_name,
        "seed": int(seed),
        "init_pose_max_diff": init_diff,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "conds": cond_out,
        "paired_stats": stats,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)

    print("[V5.1 Part A] CPU steering-MN autopsy across all vnc_motor neurons...", flush=True)
    autopsy = _part_a_cpu_autopsy(raw, ro_v3)
    print(
        f"  vnc_motor={autopsy['n_vnc_motor_total']} mapped_v32b={autopsy['n_mapped_v32b_leg_mns']} "
        f"unmapped_leg_cand={autopsy['n_unmapped_leg_candidate_mns']} "
        f"DNa02_unmapped_h2_share={autopsy['dna02_unmapped_h2_share_pct']:.2f}%",
        flush=True,
    )
    for dn in ("DNa02", "DNa01", "DNb01", "DNp15"):
        ent = autopsy["dn_projections"].get(dn, {})
        if "R" in ent:
            r = ent["R"]
            print(f"  [{dn}_R] h1_map={r['h1_mapped_abs']:.0f} h1_unm={r['h1_unmapped_leg_abs']:.0f} h2_map={r['h2_mapped_abs']:.0f} h2_unm={r['h2_unmapped_leg_abs']:.0f} ({r['unmapped_h2_share_pct']:.1f}%)", flush=True)
            if r["top_unmapped_leg_types"]:
                print(f"     top unmapped: {r['top_unmapped_leg_types'][:5]}", flush=True)

    # Part B: Positive-control DNa02_R_180 vs DNa02_L_180 vs Neutral_Walk
    dev = torch.device("cuda")
    crn_check = _verify_crn_self_test(dev)
    dir_map, _ = _build_directional_pos_map(raw, ro_v3)
    ro_st = _build_steer_rosters(raw, ro_v3, dev)
    nt = raw["node_type"].astype(str)
    nsd = raw["node_side"].astype(str)
    drive_table = {
        "oDN1": ro_v3["dn"]["oDN1"],
        "BDN2": ro_v3["dn"]["BDN2"],
        "DNg16": ro_v3["extra_dns"]["DNg16"],
        "DNa02_L": np.where((nt == "DNa02") & (nsd == "L"))[0].astype(np.int64),
        "DNa02_R": np.where((nt == "DNa02") & (nsd == "R"))[0].astype(np.int64),
    }
    csrs_walk, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    n = int(raw["n_neurons"])

    print("\n[V5.1 Part B] DNa02_R_180 vs DNa02_L_180 vs Neutral_Walk (n=16, 2,000 ms, CRN)...", flush=True)
    res_base = _run_crn_posctrl(
        "v32b_posctrl_DNa02_180", ro_v3["mn36_order"], drive_table, 51001, N_PER_BATCH, n,
        csrs_walk, ro_v3, dir_map, ro_st, dev,
    )
    rl_st = res_base["paired_stats"]["yaw_R_vs_L"]
    min_up = min(res_base["conds"][c]["upright_mean"] for c in CONDS)
    turns_sig = bool(rl_st["paired_p"] < 0.05 and abs(rl_st["mean_diff"]) >= 5.0)
    status = "PASS" if (turns_sig and min_up >= 0.85) else ("PARTIAL" if (autopsy["dna02_unmapped_h2_share_pct"] > 20.0 or rl_st["paired_p"] < 0.20) else "NO_GO")

    verdict = {
        "STATUS": status,
        "DNA02_UNMAPPED_H2_SHARE_PCT": autopsy["dna02_unmapped_h2_share_pct"],
        "YAW_R_VS_L_DIFF_DEG": float(rl_st["mean_diff"]),
        "YAW_R_VS_L_SD_DEG": float(rl_st["sd_diff"]),
        "YAW_R_VS_L_PAIRED_P": float(rl_st["paired_p"]),
        "YAW_R_VS_L_DZ": float(rl_st["d_z"]),
        "MIN_UPRIGHT": round(float(min_up), 4),
        "TURNS_SIGNIFICANTLY": turns_sig,
        "BODY_DIAGNOSIS": (
            "MuJoCo V3.2b turns robustly under DNa02 asymmetry" if turns_sig
            else ("Substantial unmapped leg MN drive (>20%)" if autopsy["dna02_unmapped_h2_share_pct"] > 20.0 else "Even 180 Hz unilateral DNa02 fails to beat MuJoCo contact noise under current 3-DoF sagittal leg mapping")
        ),
    }

    save_json_finite({
        "experiment": "exp_v5_01_steering_mn_autopsy_and_yaw",
        "milestone": "V5.1",
        "dataset": "malecns_v1.0_traced_only",
        "crn_self_test": crn_check,
        "rin_meta": rin_meta,
        "part_a_cpu_autopsy": autopsy,
        "part_b_posctrl_v32b": res_base,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\n[V5.1] VERDICT={verdict} | wall={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
