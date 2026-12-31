"""Volume 3 Exp V3.16: Directional SNpp CO/HP_leg Reflex Walking + DNg16 gi Bracket.

Directly applies Audit 61 (`v3/results/audit_v3_61_directional_proprio_and_unification.json`):
  - MaleCNS `CO` (403n) and `HP_leg` (78n) `SNpp*` subtypes carry razor-sharp ±1.0 stance/swing
    & flex/ext anatomical polarity. Using `abs(jpos/jvel)` in `exp_v3_15` fired opposing subtypes
    together and cancelled them out.
  - Drives each leg's disjoint directional `bodyId` rosters (`CO`: `flex_biased`, `ext_biased`,
    `fe_neutral`; `HP_leg`: `pro_biased`, `ret_biased`, `pr_neutral`) strictly from signed joint
    angle/velocity in `EmbodiedFlyV32bBody` (`+j_thc` = protraction, `+j_ctr` = levation,
    `+j_fti` = flexion), keeping phasic tactile bristles (`|dF/dt|`, 0 Hz static) and zero CPGs.
  - Part A screens BOTH `"resist"` (negative-feedback phase switching) and `"assist"` (positive
    feedback) polarities, plus `DNg16` at stabilized `gi = 0.0072 / 0.0076` (after `exp_v3_15`
    showed `DNg16` surged to `+4.37 mm` at `gi = 0.0062` while tipping).
  - Part B confirms the best upright (`up >= 0.88`) closed-loop directional winner at `B = 16`,
    `1,500 ms` vs `open_loop`, `no_dn_ctrl`, `sfa0_ctrl`, `an_sil`, and `raw_a0_ctrl`.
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

AUDIT61_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
DN_MAP_JSON = REPO_ROOT / "v3" / "results" / "audit_v32b_dn_and_grooming_map.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_16_directional_snpp_walking.json"

FRAME_STEPS = 20
DS_FRAMES = 5
SCREEN_DUR_MS = 1000.0
CONF_DUR_MS = 1500.0
GE = 0.0053
GI_68 = 0.0068
GI_72 = 0.0072
GI_76 = 0.0076
GI_A0 = 0.0065
ALPHA_RIN = 0.85


def _build_directional_pos_map(raw: dict[str, Any], ro: dict[str, Any]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Map Audit 61 zero-overlap CO & HP_leg directional bodyId rosters into `all_sens_idx` rows."""
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    sens_idx = ro["all_sens_idx"]
    global_to_sens_pos = {int(gi): pos for pos, gi in enumerate(sens_idx)}

    dir_map: dict[str, dict[str, np.ndarray]] = {"CO": {}, "HP": {}}
    seen_co: set[int] = set()
    seen_hp: set[int] = set()
    counts: dict[str, dict[str, int]] = {"CO": {}, "HP": {}}

    for leg in LEGS:
        co_r = a61["part_a_directional_proprio"]["CO"]["directional_bodyId_rosters"][leg]
        hp_r = a61["part_a_directional_proprio"]["HP_leg"]["directional_bodyId_rosters"][leg]
        for key in ("flex_biased", "ext_biased", "fe_neutral"):
            rows = []
            for bid in co_r[key]:
                g = id_to_idx[int(bid)]
                p = global_to_sens_pos[int(g)]
                assert p not in seen_co, f"Overlap CO row {p}"
                seen_co.add(p)
                rows.append(p)
            dir_map["CO"][f"{leg}_{key}"] = np.asarray(rows, dtype=np.int64)
            counts["CO"][f"{leg}_{key}"] = len(rows)

        for key in ("pro_biased", "ret_biased", "pr_neutral"):
            rows = []
            for bid in hp_r[key]:
                g = id_to_idx[int(bid)]
                p = global_to_sens_pos[int(g)]
                assert p not in seen_hp, f"Overlap HP row {p}"
                seen_hp.add(p)
                rows.append(p)
            dir_map["HP"][f"{leg}_{key}"] = np.asarray(rows, dtype=np.int64)
            counts["HP"][f"{leg}_{key}"] = len(rows)

    expected_co = sum(len(ro["sensory"]["CO"][l]) for l in LEGS)
    expected_hp = sum(len(ro["sensory"]["HP"][l]) for l in LEGS)
    assert len(seen_co) == expected_co, f"CO coverage {len(seen_co)} != {expected_co}"
    assert len(seen_hp) == expected_hp, f"HP coverage {len(seen_hp)} != {expected_hp}"
    return dir_map, {"n_co_mapped": len(seen_co), "n_hp_mapped": len(seen_hp), "per_leg": counts}


def _compute_directional_sens_matrix(
    obs: np.ndarray,
    prev_tars_f: np.ndarray,
    frame_s: float,
    ro: dict[str, Any],
    dir_map: dict[str, dict[str, np.ndarray]],
    n_sens: int,
    B: int,
    modes: list[str],
    rg_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unit-scaled sensory matrix overwritten with exact signed directional CO & HP_leg rates."""
    jpos = obs[:, 0:18].reshape(B, 6, 3)   # [ThC(+pro), CTr(+lev), FTi(+flex)]
    jvel = obs[:, 18:36].reshape(B, 6, 3)
    tars_f = np.clip(obs[:, 36:42], 0.0, 6.0)
    angvel = obs[:, 42:45]
    linacc = obs[:, 45:48]

    # Phasic tactile bristles (0 Hz at static rest) + CS + haltere + wing identical to exp_v3_15
    df_dt = np.abs(tars_f - prev_tars_f) / max(1e-6, frame_s)
    tac_mag = np.clip(df_dt * 1.2, 0.0, 220.0).astype(np.float32)
    cs_mag = np.clip(tars_f * 160.0, 0.0, 220.0).astype(np.float32)
    halt_l = np.clip(np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, angvel[:, 0]) * 20.0 + np.maximum(0.0, angvel[:, 2]) * 16.0, 0.0, 220.0).astype(np.float32)
    halt_r = np.clip(np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, -angvel[:, 0]) * 20.0 + np.maximum(0.0, -angvel[:, 2]) * 16.0, 0.0, 220.0).astype(np.float32)
    wing_l = np.clip(np.abs(linacc[:, 2]) * 20.0 + np.maximum(0.0, linacc[:, 1]) * 30.0, 0.0, 220.0).astype(np.float32)
    wing_r = np.clip(np.abs(linacc[:, 2]) * 20.0 + np.maximum(0.0, -linacc[:, 1]) * 30.0, 0.0, 220.0).astype(np.float32)

    sr_base = {
        "CO": np.zeros((B, 6), dtype=np.float32),
        "CS": cs_mag,
        "HP": np.zeros((B, 6), dtype=np.float32),
        "tactile": tac_mag,
        "haltere_L": halt_l,
        "haltere_R": halt_r,
        "wing_L": wing_l,
        "wing_R": wing_r,
    }
    mat = build_v3_sensory_rate_matrix(sr_base, ro["poi_group_pos"], n_sens, B, LEGS)

    # Signed physical channels per leg (B, 6)
    j_thc, j_ctr, j_fti = jpos[:, :, 0], jpos[:, :, 1], jpos[:, :, 2]
    v_fti = jvel[:, :, 2]

    hp_on_pro = np.clip(np.maximum(0.0, j_thc - 0.06) * 260.0, 0.0, 220.0).astype(np.float32)
    hp_on_ret = np.clip(np.maximum(0.0, -j_thc - 0.06) * 260.0, 0.0, 220.0).astype(np.float32)
    hp_neut = np.clip(np.maximum(0.0, np.abs(j_thc) - 0.08) * 260.0, 0.0, 220.0).astype(np.float32)

    co_on_flex = np.clip(np.maximum(0.0, j_fti) * 110.0 + np.maximum(0.0, v_fti) * 6.0 + np.maximum(0.0, -j_ctr) * 40.0, 0.0, 220.0).astype(np.float32)
    co_on_ext = np.clip(np.maximum(0.0, -j_fti) * 110.0 + np.maximum(0.0, -v_fti) * 6.0 + np.maximum(0.0, j_ctr) * 40.0, 0.0, 220.0).astype(np.float32)
    co_neut = np.clip(0.5 * (np.abs(j_fti) * 90.0 + np.abs(v_fti) * 4.0), 0.0, 220.0).astype(np.float32)

    is_assist = np.array([m == "assist" for m in modes], dtype=bool)
    is_resist = ~is_assist

    for li, leg in enumerate(LEGS):
        r_ext = dir_map["CO"][f"{leg}_ext_biased"]
        r_flx = dir_map["CO"][f"{leg}_flex_biased"]
        r_cne = dir_map["CO"][f"{leg}_fe_neutral"]
        if len(r_ext):
            vec = np.where(is_resist, co_on_flex[:, li], co_on_ext[:, li])
            mat[r_ext, :] = vec[None, :]
        if len(r_flx):
            vec = np.where(is_resist, co_on_ext[:, li], co_on_flex[:, li])
            mat[r_flx, :] = vec[None, :]
        if len(r_cne):
            mat[r_cne, :] = co_neut[:, li][None, :]

        r_ret = dir_map["HP"][f"{leg}_ret_biased"]
        r_pro = dir_map["HP"][f"{leg}_pro_biased"]
        r_hne = dir_map["HP"][f"{leg}_pr_neutral"]
        if len(r_ret):
            vec = np.where(is_resist, hp_on_pro[:, li], hp_on_ret[:, li])
            mat[r_ret, :] = vec[None, :]
        if len(r_pro):
            vec = np.where(is_resist, hp_on_ret[:, li], hp_on_pro[:, li])
            mat[r_pro, :] = vec[None, :]
        if len(r_hne):
            mat[r_hne, :] = hp_neut[:, li][None, :]

    mat *= rg_vec[None, :]
    return np.clip(mat, 0.0, 220.0), tars_f.copy()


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
    dir_map: dict[str, dict[str, np.ndarray]],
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
        silence_idx=sil_idx, device=dev, seed=seed,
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

    modes = [str(sp.get("mode", "resist")) for sp in arm_specs for _ in range(n_flies)]
    rg_vec = np.array([float(sp["reflex_gain"]) for sp in arm_specs for _ in range(n_flies)], dtype=np.float32)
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
            "arm": sp["name"], "drives": sp["drives"], "mode": str(sp.get("mode", "resist")),
            "reflex_gain": float(sp["reflex_gain"]), "alpha_rin": alpha_rin, "ge": ge, "gi": gi,
            "delta_g_sfa": delta_g_sfa, "an_sa_silenced": silence_an_sa,
            "open_loop": bool(sp.get("open_loop", False)), "readout": "top2",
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
            f"  [{group_name:10s} {sp['name']:24s}] dx={rec['dx_mm_mean']:+5.2f}mm spd={rec['fwd_speed_mm_s_mean']:+5.2f}mm/s "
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

    print("[V3.16] Loading MaleCNS v1.0 min_w=1 + V3.2b rosters + Audit 61 directional SNpp maps...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dir_map, dir_meta = _build_directional_pos_map(raw, ro)
    print(f"  [Directional map] CO={dir_meta['n_co_mapped']}, HP={dir_meta['n_hp_mapped']} zero-overlap verified", flush=True)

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
    print("\n[V3.16] Part A — Directional SNpp CO/HP Screen + DNg16 gi=0.0072/0.0076 (B=4/arm, 1,000 ms)...", flush=True)
    screen.update(_run_group("SCR_G52_68", [
        {"name": "G52_resist_rg0.50", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "mode": "resist", "reflex_gain": 0.50},
        {"name": "G52_resist_rg0.85", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "mode": "resist", "reflex_gain": 0.85},
        {"name": "G52_assist_rg0.50", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "mode": "assist", "reflex_gain": 0.50},
        {"name": "G52_assist_rg0.85", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "mode": "assist", "reflex_gain": 0.85},
        {"name": "G52_ol", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "mode": "resist", "reflex_gain": 0.50, "open_loop": True},
        {"name": "G52_resist_nodn", "drives": {}, "mode": "resist", "reflex_gain": 0.50},
    ], 4, SCREEN_DUR_MS, GE, GI_68, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dir_map, dt, dev, 9301))

    screen.update(_run_group("SCR_72", [
        {"name": "G16_gi72_resist_rg0.50", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "resist", "reflex_gain": 0.50},
        {"name": "G16_gi72_resist_rg0.85", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "resist", "reflex_gain": 0.85},
        {"name": "G16_gi72_assist_rg0.50", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "assist", "reflex_gain": 0.50},
        {"name": "G16_gi72_ol", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "resist", "reflex_gain": 0.50, "open_loop": True},
        {"name": "G16_gi72_nodn", "drives": {}, "mode": "resist", "reflex_gain": 0.50},
        {"name": "G52_gi72_resist_rg0.70", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg52": 250.0}, "mode": "resist", "reflex_gain": 0.70},
    ], 4, SCREEN_DUR_MS, GE, GI_72, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dir_map, dt, dev, 9302))

    screen.update(_run_group("SCR_76", [
        {"name": "G16_gi76_resist_rg0.50", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "resist", "reflex_gain": 0.50},
        {"name": "G16_gi76_resist_rg0.85", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "resist", "reflex_gain": 0.85},
        {"name": "G16_gi76_assist_rg0.50", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "assist", "reflex_gain": 0.50},
        {"name": "G16_gi76_ol", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "mode": "resist", "reflex_gain": 0.50, "open_loop": True},
    ], 4, SCREEN_DUR_MS, GE, GI_76, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dir_map, dt, dev, 9303))

    cands = [
        v for v in screen.values()
        if v["drives"] and not v["open_loop"] and v["upright_frac_mean"] >= 0.88 and v["finite_and_bounded"]
    ]
    if not cands:
        cands = [v for v in screen.values() if v["drives"] and not v["open_loop"] and v["finite_and_bounded"]]
        cands.sort(key=lambda r: (r["upright_frac_mean"], r["dx_mm_mean"]), reverse=True)
    else:
        cands.sort(key=lambda r: r["dx_mm_mean"], reverse=True)
    winner = cands[0]
    w_name, w_drives, w_mode, w_gi, w_rg = (
        winner["arm"], winner["drives"], winner["mode"], float(winner["gi"]), float(winner["reflex_gain"])
    )
    print(f"\n[V3.16] Part B — Confirming WINNER '{w_name}' (mode={w_mode}, gi={w_gi}, rg={w_rg}, B=16/arm, 1,500 ms)...", flush=True)

    confirm: dict[str, Any] = {}
    confirm.update(_run_group("CONF_CORE", [
        {"name": "walk_dir_intact", "drives": w_drives, "mode": w_mode, "reflex_gain": w_rg, "save_traces": True},
        {"name": "walk_dir_open_loop", "drives": w_drives, "mode": w_mode, "reflex_gain": w_rg, "open_loop": True},
        {"name": "walk_dir_no_dn_ctrl", "drives": {}, "mode": w_mode, "reflex_gain": w_rg, "save_traces": True},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.10, ALPHA_RIN, False, n, csrs_a85, ro, dir_map, dt, dev, 9401))
    confirm.update(_run_group("CONF_SFA0", [
        {"name": "walk_dir_sfa0_ctrl", "drives": w_drives, "mode": w_mode, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.00, ALPHA_RIN, False, n, csrs_a85, ro, dir_map, dt, dev, 9402))
    confirm.update(_run_group("CONF_ANSIL", [
        {"name": "walk_dir_an_sil", "drives": w_drives, "mode": w_mode, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, w_gi, 0.10, ALPHA_RIN, True, n, csrs_a85, ro, dir_map, dt, dev, 9403))
    del csrs_a85

    csrs_a0, rin_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, device=dev)
    confirm.update(_run_group("CONF_RAW", [
        {"name": "walk_dir_raw_a0_ctrl", "drives": w_drives, "mode": w_mode, "reflex_gain": w_rg},
    ], 16, CONF_DUR_MS, GE, GI_A0, 0.10, 0.0, False, n, csrs_a0, ro, dir_map, dt, dev, 9404))

    ci = confirm["walk_dir_intact"]
    col = confirm["walk_dir_open_loop"]
    cnd = confirm["walk_dir_no_dn_ctrl"]
    cs0 = confirm["walk_dir_sfa0_ctrl"]
    can = confirm["walk_dir_an_sil"]
    craw = confirm["walk_dir_raw_a0_ctrl"]

    stats_out = {
        "intact_vs_open_loop_dx": welch_or_exact(ci["dx_mm_trials"], col["dx_mm_trials"]),
        "intact_vs_open_loop_path_fwd": welch_or_exact(ci["path_fwd_mm_trials"], col["path_fwd_mm_trials"]),
        "intact_vs_open_loop_cycles": welch_or_exact(ci["thc_cycles_trials"], col["thc_cycles_trials"]),
        "intact_vs_nodn_dx": welch_or_exact(ci["dx_mm_trials"], cnd["dx_mm_trials"]),
        "intact_vs_sfa0_cycles": welch_or_exact(ci["thc_cycles_trials"], cs0["thc_cycles_trials"]),
        "intact_vs_an_sil_dx": welch_or_exact(ci["dx_mm_trials"], can["dx_mm_trials"]),
        "intact_vs_an_sil_up": welch_or_exact(ci["upright_frac_trials"], can["upright_frac_trials"]),
        "intact_vs_raw_a0_dx": welch_or_exact(ci["dx_mm_trials"], craw["dx_mm_trials"]),
    }

    beats_v307 = bool(ci["upright_frac_mean"] >= 0.90 and ci["dx_mm_mean"] > 1.20)
    beats_ol_dx = bool(stats_out["intact_vs_open_loop_dx"]["diff"] > 0 and stats_out["intact_vs_open_loop_dx"]["p"] < 0.05)
    all_bounded = all(a["finite_and_bounded"] for a in screen.values()) and all(a["finite_and_bounded"] for a in confirm.values())

    out = {
        "schema_version": "exp_v3_16_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut_directional_snpp",
        "audit61_basis": dir_meta,
        "params": {"g_unit_e": GE, "gi_68": GI_68, "gi_72": GI_72, "gi_76": GI_76, "gi_a0": GI_A0, "rin_a85": rin_a85, "rin_a0": rin_a0},
        "screen_winner": {
            "arm": w_name, "drives": w_drives, "mode": w_mode, "gi": w_gi, "reflex_gain": w_rg,
            "screen_up": winner["upright_frac_mean"], "screen_dx": winner["dx_mm_mean"],
        },
        "part_a_screen": screen,
        "part_b_confirm": confirm,
        "stats": stats_out,
        "beats_v307_upright_dx": beats_v307,
        "beats_open_loop_dx_p05": beats_ol_dx,
        "all_finite_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.16] BEATS_V307={beats_v307} | BEATS_OL_DX={beats_ol_dx} | ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
