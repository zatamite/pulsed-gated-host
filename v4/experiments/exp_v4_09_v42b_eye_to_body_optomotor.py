"""Volume 4 Milestone V4.3b: Symmetric V4.2b ON+OFF Eye -> DNp15/DNa02 Steering &
Closed-Loop Embodied MuJoCo Optomotor Turning.

Uses `V4GradedBiophysicalSimulator` (`v4/engine/v4_graded_sim.py`) with the exact winning
`V4.2b` eye configuration (`L1` bipolar sigmoid `-4.5 + 9.0*r1`, `L2/L3` exact V3
`relu_vrest`, `Mi1/Tm3` sigmoid `v_half=-48.5, k=2.0, gain=200`, `tonic_groups=[(mi1_tm3, 0.22),
(t4ab, 0.06)]`). ZERO edits to frozen Volumes 1-3 (`v3/`).

Part A — Whole-CNS Vision-to-Steering Cascade (`B=64`: Bright_CW/CCW/Flicker/Static_Grey × 16, 1,000 ms):
  Measures T4a/T4b, T5a/T5b, HS_RL, DNp15_RL, DNa02_RL, DNa01_RL, LR_leg_turn_hz, pop_hz.

Part B — Closed-Loop Embodied MuJoCo Optomotor Walking (`3 × 8 = 24` flies, 1,200 ms):
  Combines `EmbodiedFlyV32bBody` + `V3.16` upright walking (`oDN1=350, BDN2=250, DNg16=300`,
  Audit 61 directional SNpp CO/HP resist `rg=0.50`, `alpha_rin=0.85` on vnc_motor, `ge=0.0053,
  gi=0.0072, delta_g_sfa=0.10`) WITH the live rotating `V4.2b` 50/50 bright-bar drum!
  Measures unwrapped 3D MuJoCo `delta_yaw_deg`, `dx_mm`, `upright_frac`, `HS_RL`, `DNp15_RL`,
  `DNa02_RL`, and `pop_hz`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v3/experiments", "v4/engine"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v3_16_directional_snpp_walking import (
    ALPHA_RIN,
    FRAME_STEPS,
    _build_directional_pos_map,
    _compute_directional_sens_matrix,
    _pack_poi,
    _pool_top2,
    _scale_csr_rows_by_motor_rin,
)
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.optic_v3 import (
    LaminaL1BipolarFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v4.engine.v4_graded_sim import V4GradedBiophysicalSimulator, V4GradedParams

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_09_v42b_eye_to_body_optomotor.json"

GE = 0.0053
GI_EYE = 0.0080
GI_WALK = 0.0072
GRADED_GAIN_HZ = 1000.0
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
K_U = 1.5
SPEED_U = 2.0


def _dsi(pref: float, null: float) -> float:
    den = abs(pref) + abs(null)
    return float((pref - null) / den) if den > 1e-6 else 0.0


def _make_lamina_filters(eye: dict[str, Any], fms: float, conds: list[str]):
    l1L, _, _ = eye["l1_L"]
    l1R, _, _ = eye["l1_R"]
    l2L, _, _ = eye["l2_L"]
    l2R, _, _ = eye["l2_R"]
    l3L, _, _ = eye["l3_L"]
    l3R, _, _ = eye["l3_R"]
    return (
        [LaminaL1BipolarFilter(len(l1L), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=0.5) for _ in conds],
        [LaminaL1BipolarFilter(len(l1R), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=0.5) for _ in conds],
        [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds],
        [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds],
        [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds],
        [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds],
    )


def _optic_frame_mv(eye: dict[str, Any], filters, conds: list[str], n_reps: int, t_s: float) -> np.ndarray:
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]
    f1L, f1R, f2L, f2R, f3L, f3R = filters
    n_ext = len(l1L) + len(l1R) + len(l2L) + len(l2R) + len(l3L) + len(l3R)
    B = len(conds) * n_reps
    mat = np.zeros((n_ext, B), dtype=np.float32)
    for ci, cond in enumerate(conds):
        b0, b1 = ci * n_reps, (ci + 1) * n_reps
        if cond == "Bright_CW":
            d1L = (np.sin(2.0 * math.pi * (K_U * u1L + SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d2L = (np.sin(2.0 * math.pi * (K_U * u2L + SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d3L = (np.sin(2.0 * math.pi * (K_U * u3L + SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d1R = (np.sin(2.0 * math.pi * (K_U * u1R - SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d2R = (np.sin(2.0 * math.pi * (K_U * u2R - SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d3R = (np.sin(2.0 * math.pi * (K_U * u3R - SPEED_U * t_s)) >= 0.0).astype(np.float32)
        elif cond == "Bright_CCW":
            d1L = (np.sin(2.0 * math.pi * (K_U * u1L - SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d2L = (np.sin(2.0 * math.pi * (K_U * u2L - SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d3L = (np.sin(2.0 * math.pi * (K_U * u3L - SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d1R = (np.sin(2.0 * math.pi * (K_U * u1R + SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d2R = (np.sin(2.0 * math.pi * (K_U * u2R + SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d3R = (np.sin(2.0 * math.pi * (K_U * u3R + SPEED_U * t_s)) >= 0.0).astype(np.float32)
        elif cond == "Flicker":
            val = 1.0 if (math.sin(2.0 * math.pi * SPEED_U * t_s) >= 0.0) else 0.0
            d1L, d1R = np.full(len(l1L), val, np.float32), np.full(len(l1R), val, np.float32)
            d2L, d2R = np.full(len(l2L), val, np.float32), np.full(len(l2R), val, np.float32)
            d3L, d3R = np.full(len(l3L), val, np.float32), np.full(len(l3R), val, np.float32)
        else:
            d1L, d1R = np.full(len(l1L), 0.5, np.float32), np.full(len(l1R), 0.5, np.float32)
            d2L, d2R = np.full(len(l2L), 0.5, np.float32), np.full(len(l2R), 0.5, np.float32)
            d3L, d3R = np.full(len(l3L), 0.5, np.float32), np.full(len(l3R), 0.5, np.float32)
        r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
        r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
        r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
        col = np.concatenate([
            -4.5 + 9.0 * r1L, -4.5 + 9.0 * r1R,
            r2L * L2_DEPOL_MV, r2R * L2_DEPOL_MV,
            r3L * L3_DEPOL_MV, r3R * L3_DEPOL_MV,
        ], axis=0)
        mat[:, b0:b1] = col[:, None]
    return mat


def _build_steer_rosters(raw: dict[str, Any], ro_v3: dict[str, Any], dev: torch.device) -> dict[str, torch.Tensor]:
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id2i = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    ns = raw["node_side"].astype(str)
    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]

    def lr_t(tname: str, side: str) -> torch.Tensor:
        ix = np.where((nt == tname) & (ns == side))[0]
        assert len(ix) > 0, f"Empty {tname}_{side}"
        return torch.tensor(ix, dtype=torch.int64, device=dev)

    leg_l = np.unique(np.concatenate([arr for leg, suf, arr in ro_v3["mn36_order"] if leg in ("T1L", "T2L", "T3L") and suf == "ThC_pro"]))
    leg_r = np.unique(np.concatenate([arr for leg, suf, arr in ro_v3["mn36_order"] if leg in ("T1R", "T2R", "T3R") and suf == "ThC_pro"]))
    return {
        "T4a_L": torch.tensor(sorted(id2i[int(b)] for b in s2["T4a"]["bodyIds_L"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T4a_R": torch.tensor(sorted(id2i[int(b)] for b in s2["T4a"]["bodyIds_R"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T4b_L": torch.tensor(sorted(id2i[int(b)] for b in s2["T4b"]["bodyIds_L"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T4b_R": torch.tensor(sorted(id2i[int(b)] for b in s2["T4b"]["bodyIds_R"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T5a_L": torch.tensor(sorted(id2i[int(b)] for b in s2["T5a"]["bodyIds_L"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T5a_R": torch.tensor(sorted(id2i[int(b)] for b in s2["T5a"]["bodyIds_R"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T5b_L": torch.tensor(sorted(id2i[int(b)] for b in s2["T5b"]["bodyIds_L"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "T5b_R": torch.tensor(sorted(id2i[int(b)] for b in s2["T5b"]["bodyIds_R"] if int(b) in id2i), dtype=torch.int64, device=dev),
        "HS_L": torch.tensor(mcl.side_ids_from_records(hs_recs, id2i, "L"), dtype=torch.int64, device=dev),
        "HS_R": torch.tensor(mcl.side_ids_from_records(hs_recs, id2i, "R"), dtype=torch.int64, device=dev),
        "DNp15_L": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id2i, "L"), dtype=torch.int64, device=dev),
        "DNp15_R": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id2i, "R"), dtype=torch.int64, device=dev),
        "DNa02_L": lr_t("DNa02", "L"),
        "DNa02_R": lr_t("DNa02", "R"),
        "DNa01_L": lr_t("DNa01", "L"),
        "DNa01_R": lr_t("DNa01", "R"),
        "LegPro_L": torch.tensor(leg_l, dtype=torch.int64, device=dev),
        "LegPro_R": torch.tensor(leg_r, dtype=torch.int64, device=dev),
    }


@torch.no_grad()
def _run_part_a_cascade(
    n: int,
    csrs: dict[str, torch.Tensor],
    eye: dict[str, Any],
    ext_t: torch.Tensor,
    graded_groups: list[tuple],
    tonic_groups: list[tuple[np.ndarray, float]],
    ro_st: dict[str, torch.Tensor],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    conds = ["Bright_CW", "Bright_CCW", "Flicker", "Static_Grey"]
    n_reps = 16
    B = len(conds) * n_reps  # 64
    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI_EYE,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        graded_mode="sigmoid", graded_v_half_mv=-52.0, graded_k_mv=2.0,
    )
    sim = V4GradedBiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_groups=graded_groups, tonic_groups=tonic_groups,
        device=dev, seed=15101,
    )
    dt = params.dt
    fms = FRAME_STEPS * dt
    filters = _make_lamina_filters(eye, fms, conds)
    n_steps = int(round(1000.0 / dt))
    start_st = int(round(150.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_st}
    pop = torch.zeros(B, dtype=torch.float32, device=dev)
    for c0_st in range(0, n_steps, FRAME_STEPS):
        t_s = ((c0_st + 0.5 * FRAME_STEPS) * dt) * 1e-3
        g_mv = torch.from_numpy(_optic_frame_mv(eye, filters, conds, n_reps, t_s)).to(dev)
        for st in range(c0_st, min(c0_st + FRAME_STEPS, n_steps)):
            spk = sim.step(None, None, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
            if st >= start_st:
                sf = spk.to(torch.float32)
                pop.add_(sf.mean(0))
                for k, t in ro_st.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop / dur_s).cpu().numpy().astype(np.float64)

    out_c: dict[str, Any] = {}
    print("\n[V4.09 Part A] Vision-to-Steering Cascade (B=64, n_reps=16, 1,000 ms)", flush=True)
    for ci, cond in enumerate(conds):
        b0, b1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {"pop_hz": round(float(pop_hz[b0:b1].mean()), 3)}
        for k in ("T4a", "T4b", "T5a", "T5b", "HS", "DNp15", "DNa02", "DNa01", "LegPro"):
            rl = cpu[f"{k}_R"][b0:b1] - cpu[f"{k}_L"][b0:b1]
            cd[f"{k}_R"] = round(float(cpu[f"{k}_R"][b0:b1].mean()), 3)
            cd[f"{k}_RL_mean"] = round(float(rl.mean()), 3)
            cd[f"{k}_RL_trials"] = [round(float(x), 4) for x in rl]
        out_c[cond] = cd
        print(
            f"  [A {cond:12s}] T4a={cd['T4a_R']:4.2f} T4b={cd['T4b_R']:4.2f} T5a={cd['T5a_R']:4.2f} "
            f"| HS={cd['HS_RL_mean']:+6.2f} DNp15={cd['DNp15_RL_mean']:+6.2f} DNa02={cd['DNa02_RL_mean']:+6.2f} "
            f"DNa01={cd['DNa01_RL_mean']:+6.2f} LegPro={cd['LegPro_RL_mean']:+5.2f} | pop={cd['pop_hz']:.2f}",
            flush=True,
        )

    cw, ccw, gry = out_c["Bright_CW"], out_c["Bright_CCW"], out_c["Static_Grey"]
    stats_a = {
        f"{k}_RL_cw_vs_ccw": welch_or_exact(cw[f"{k}_RL_trials"], ccw[f"{k}_RL_trials"])
        for k in ("HS", "DNp15", "DNa02", "DNa01", "LegPro")
    }
    stats_a["HS_RL_cw_vs_grey"] = welch_or_exact(cw["HS_RL_trials"], gry["HS_RL_trials"])
    print(f"  -> Part A done in {time.perf_counter()-t0:.1f}s", flush=True)
    del sim
    return {"elapsed_sec": round(time.perf_counter() - t0, 2), "conds": out_c, "stats": stats_a}


@torch.no_grad()
def _run_part_b_embodied(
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
    n_flies = 8
    B = len(conds) * n_flies  # 24
    dur_ms = 1200.0
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(dur_ms / fms))

    drive_table = {
        "oDN1": ro_v3["dn"]["oDN1"],
        "BDN2": ro_v3["dn"]["BDN2"],
        "DNg16": ro_v3["extra_dns"]["DNg16"],
    }
    arm_specs = [{"name": c, "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}} for c in conds]
    sens_idx = ro_v3["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, n_flies)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    ext_t = torch.from_numpy(ext_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI_WALK,
        delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        graded_mode="sigmoid", graded_v_half_mv=-52.0, graded_k_mv=2.0,
    )
    sim = V4GradedBiophysicalSimulator(
        n, B, params, W_exc=csrs_walk["W_exc"], W_inh=csrs_walk["W_inh"],
        sfa_idx=ro_v3["vnc_sfa_idx"],
        graded_groups=graded_groups, tonic_groups=tonic_groups,
        device=dev, seed=15201,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro_v3["mn36_order"]]
    ttmn_l_t = torch.tensor(ro_v3["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro_v3["TTMn_R"], dtype=torch.int64, device=dev)
    st_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ("HS_L", "HS_R", "DNp15_L", "DNp15_R", "DNa02_L", "DNa02_R")}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    filters = _make_lamina_filters(eye, fms, conds)
    modes = ["resist"] * B
    rg_vec = np.full(B, 0.50, dtype=np.float32)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    x_start = np.zeros(B, dtype=np.float64)
    yaw_prev = np.zeros(B, dtype=np.float64)
    yaw_unwrapped_delta = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=15201)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        yaw_prev[:] = prev_obs[:, 53].astype(np.float64)
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()

        for fi in range(n_frames):
            t_s = (fi + 0.5) * frame_s
            live_sens, prev_tars_f = _compute_directional_sens_matrix(prev_obs, prev_tars_f, frame_s, ro_v3, dir_map, n_sens, B, modes, rg_vec)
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
                for k in st_acc:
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
            dy = np.arctan2(np.sin(ynow - yaw_prev), np.cos(ynow - yaw_prev))
            yaw_unwrapped_delta += dy
            yaw_prev[:] = ynow
            up_acc += obs[:, 54].astype(np.float64)
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))

    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    dyaw_deg = np.rad2deg(yaw_unwrapped_delta)
    dur_s = dur_ms * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    st_cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in st_acc.items()}

    out_c: dict[str, Any] = {}
    print("\n[V4.09 Part B] Closed-Loop Embodied MuJoCo Optomotor Walking (3×8=24 flies, 1,200 ms)", flush=True)
    for ci, cond in enumerate(conds):
        b0, b1 = ci * n_flies, (ci + 1) * n_flies
        hs_rl = st_cpu["HS_R"][b0:b1] - st_cpu["HS_L"][b0:b1]
        dnp_rl = st_cpu["DNp15_R"][b0:b1] - st_cpu["DNp15_L"][b0:b1]
        dna_rl = st_cpu["DNa02_R"][b0:b1] - st_cpu["DNa02_L"][b0:b1]
        rec = {
            "n_flies": n_flies,
            "finite_and_bounded": bool(np.all(np.isfinite(dyaw_deg[b0:b1])) and float(max_z[b0:b1].max()) < 50.0),
            "delta_yaw_deg_mean": round(float(dyaw_deg[b0:b1].mean()), 3),
            "delta_yaw_deg_sd": round(float(dyaw_deg[b0:b1].std(ddof=1)), 3),
            "delta_yaw_deg_trials": [round(float(x), 4) for x in dyaw_deg[b0:b1]],
            "dx_mm_mean": round(float(dx_mm[b0:b1].mean()), 3),
            "upright_frac_mean": round(float((up_acc[b0:b1] / n_frames).mean()), 3),
            "HS_RL_mean": round(float(hs_rl.mean()), 2),
            "HS_RL_trials": [round(float(x), 3) for x in hs_rl],
            "DNp15_RL_mean": round(float(dnp_rl.mean()), 2),
            "DNa02_RL_mean": round(float(dna_rl.mean()), 2),
            "pop_hz_mean": round(float(pop_hz[b0:b1].mean()), 3),
        }
        out_c[cond] = rec
        print(
            f"  [B {cond:12s}] yaw={rec['delta_yaw_deg_mean']:+6.2f}±{rec['delta_yaw_deg_sd']:5.2f}° "
            f"dx={rec['dx_mm_mean']:+5.2f}mm up={rec['upright_frac_mean']:.3f} "
            f"| HS={rec['HS_RL_mean']:+6.2f} DNp15={rec['DNp15_RL_mean']:+6.2f} DNa02={rec['DNa02_RL_mean']:+6.2f} pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )

    cw, ccw = out_c["Bright_CW"], out_c["Bright_CCW"]
    stats_b = {
        "delta_yaw_cw_vs_ccw": welch_or_exact(cw["delta_yaw_deg_trials"], ccw["delta_yaw_deg_trials"]),
        "HS_RL_cw_vs_ccw": welch_or_exact(cw["HS_RL_trials"], ccw["HS_RL_trials"]),
    }
    print(f"  -> Part B done in {time.perf_counter()-t0:.1f}s", flush=True)
    del sim
    return {"elapsed_sec": round(time.perf_counter() - t0, 2), "conds": out_c, "stats": stats_b}


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.09 V4.3b] Loading MaleCNS v1.0 min_w=1 + V4.2b eye + Audit 61 directional rosters...", flush=True)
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
    ext_t = torch.from_numpy(ext_np).to(dev)
    mi1_tm3_idx = np.unique(np.concatenate([np.where(nt == "Mi1")[0], np.where(nt == "Tm3")[0]])).astype(np.int64)
    t4ab_idx = np.where(np.isin(nt, ["T4a", "T4b"]))[0].astype(np.int64)

    graded_groups = [
        (l1_idx, -52.0, 2.0, GRADED_GAIN_HZ, "sigmoid"),
        (l23_idx, -52.0, 2.0, GRADED_GAIN_HZ, "relu_vrest"),
        (mi1_tm3_idx, -48.5, 2.0, 200.0, "sigmoid"),
    ]
    tonic_groups = [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)]

    csrs_raw = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    part_a = _run_part_a_cascade(n, csrs_raw, eye, ext_t, graded_groups, tonic_groups, ro_st, dev)
    del csrs_raw

    csrs_walk, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    part_b = _run_part_b_embodied(n, csrs_walk, ro_v3, dir_map, eye, ext_np, graded_groups, tonic_groups, ro_st, dev)

    all_bounded = all(c["finite_and_bounded"] for c in part_b["conds"].values())
    verdict = {
        "HS_SYMMETRIC_CW_CCW_P001": bool(part_a["stats"]["HS_RL_cw_vs_ccw"]["p"] < 0.001),
        "DNP15_CW_CCW_P05": bool(part_a["stats"]["DNp15_RL_cw_vs_ccw"]["p"] < 0.05),
        "DNA02_CW_CCW_P05": bool(part_a["stats"]["DNa02_RL_cw_vs_ccw"]["p"] < 0.05),
        "EMBODIED_YAW_CW_CCW_P05": bool(part_b["stats"]["delta_yaw_cw_vs_ccw"]["p"] < 0.05),
        "ALL_BOUNDED": all_bounded,
    }
    out = {
        "schema_version": "exp_v4_09_v42b_eye_to_body_optomotor_v1",
        "dataset": "malecns_v1.0_traced_only",
        "rin_meta": rin_meta,
        "part_a_cascade": part_a,
        "part_b_embodied": part_b,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.09] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
