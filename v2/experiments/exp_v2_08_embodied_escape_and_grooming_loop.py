"""Volume 2 V2.3 (exp_v2_08): Embodied Escape Takeoff & Dust Grooming Loops.

Part A — Embodied Pixel-Looming Escape Takeoff (700 ms, B=16 stochastic lanes/arm):
  Wires V2.2b graded L1_truebio+L2+L3 eye + best split ShakB (g_gap_ohmic, g_gap_rect) from
  exp_v2_06 to the isolated MuJoCo 4.2 6-leg fly body across Loom_Expand / Cloud_Dim / Shrink_Contract.
  Compares: intact_closed_loop vs an_silenced (1,846 ANs) vs chem_only (g_gap=0).

Part B — Embodied Dust Grooming (800 ms, B=16 stochastic lanes/arm):
  Drives BM_InOm (eye dust) & JO (antennal dust) -> aDN1/2 -> T1 foreleg MNs -> MuJoCo
  T1 foreleg sweep toward head -> ProLN CO/tactile feedback -> ANs -> Brain hubs.
  Compares: intact_closed_loop vs an_silenced (1,846 ANs) vs proprio_open_loop.

ZERO CPG oscillators, ZERO per-edge edits, ZERO backprop, ZERO DC subtraction.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw
from v2.engine.embodied_fly_body import EmbodiedFlyBody, obs_to_sensory_rates_hz
from v2.engine.job52_rosters import LEGS, load_job52_embodied_rosters
from v2.engine.optic_eye_map import (
    LaminaL1TrueBioFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)

V206_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_06_shakb_split_and_stochastic_check.json"
JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_08_embodied_escape_and_grooming_loop.json"

GE = 0.0053
GI = 0.0080
FRAME_STEPS = 20
GRADED_GAIN_HZ = 1000.0
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
ESCAPE_DUR_MS = 700.0
GROOM_DUR_MS = 800.0


def _loom_radius(frac: float) -> float:
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - np.hypot(u, v)) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


def _build_sensory_rates(sr: dict[str, np.ndarray], group_pos: list[tuple[str, str, np.ndarray]], n_sens: int, B: int) -> np.ndarray:
    rates = np.zeros((n_sens, B), dtype=np.float32)
    leg_i_map = {name: i for i, name in enumerate(LEGS)}
    for mod, slot, pos in group_pos:
        if mod == "CO":
            val = sr["CO"][:, leg_i_map[slot]]
        elif mod == "CS":
            val = sr["CS"][:, leg_i_map[slot]]
        elif mod == "HP":
            val = sr["HP"][:, leg_i_map[slot]]
        elif mod == "leg_tactile_bristles":
            val = sr["tactile"][:, leg_i_map[slot]]
        elif mod == "haltere":
            val = sr["haltere_L"] if slot == "L" else sr["haltere_R"]
        elif mod == "wing":
            val = sr["wing_L"] if slot == "L" else sr["wing_R"]
        else:
            continue
        rates[pos, :] = val[None, :]
    return rates


@torch.no_grad()
def _run_escape_arm(
    arm_name: str,
    g_ohm: float,
    g_rect: float,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    j52: dict[str, Any],
    ro_esc: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 2801,
) -> dict[str, Any]:
    conds = ["Loom_Expand", "Cloud_Dim", "Shrink_Contract"]
    B = len(conds) * n_reps
    silence = j52["an_idx"] if arm_name == "an_silenced" else None
    params = V2Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        g_gap=0.0, g_gap_ohmic=g_ohm, g_gap_rect=g_rect, rect_gap_symmetric=True,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
    )
    l1L, u1L, v1L = eye["l1_L"]
    l1R, u1R, v1R = eye["l1_R"]
    l2L, u2L, v2L = eye["l2_L"]
    l2R, u2R, v2R = eye["l2_R"]
    l3L, u3L, v3L = eye["l3_L"]
    l3R, u3R, v3R = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    sim = V2BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=ext_idx_np,
        gap_pairs=gap_pairs if (g_ohm > 0.0 or g_rect > 0.0) else None,
        silence_idx=silence,
        device=dev, seed=seed,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(ESCAPE_DUR_MS / fms))

    f1L = [LaminaL1TrueBioFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1TrueBioFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    sens_idx = j52["all_sens_idx"]
    sens_t = torch.tensor(sens_idx, dtype=torch.int64, device=dev)
    n_sens = len(sens_idx)
    mn = j52["mn"]
    leg_flex_t = [torch.tensor(mn[f"{lg}_flex"], dtype=torch.int64, device=dev) for lg in LEGS]
    leg_ext_t = [torch.tensor(mn[f"{lg}_ext"], dtype=torch.int64, device=dev) for lg in LEGS]
    ttmn_t = torch.tensor(mn["TTMn"], dtype=torch.int64, device=dev)
    dlmn_t = torch.tensor(mn["DLMn_ab"], dtype=torch.int64, device=dev)
    an_t = torch.tensor(j52["an_idx"], dtype=torch.int64, device=dev)

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_esc}
    an_acc = np.zeros(B, dtype=np.float64)
    pop_acc = np.zeros(B, dtype=np.float64)
    max_z_mm = np.zeros(B, dtype=np.float64)
    air_frames = np.zeros(B, dtype=np.float64)
    max_halt_hz = np.zeros(B, dtype=np.float64)

    cmds = np.zeros((B, 16), dtype=np.float32)
    with EmbodiedFlyBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds)

        for fi in range(n_frames):
            frac = ((fi + 0.5) * fms) / ESCAPE_DUR_MS
            r_exp = _loom_radius(frac)
            r_shr = _loom_radius(1.0 - frac)
            area_dim = float(min(1.0, math.pi * (r_exp ** 2) / 4.0))
            mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
            for ci, cond in enumerate(conds):
                b0, b1 = ci * n_reps, (ci + 1) * n_reps
                if cond == "Loom_Expand":
                    d1L, d1R = _disc_dark(u1L, v1L, r_exp), _disc_dark(u1R, v1R, r_exp)
                    d2L, d2R = _disc_dark(u2L, v2L, r_exp), _disc_dark(u2R, v2R, r_exp)
                    d3L, d3R = _disc_dark(u3L, v3L, r_exp), _disc_dark(u3R, v3R, r_exp)
                elif cond == "Cloud_Dim":
                    d1L, d1R = np.full(len(l1L), area_dim, np.float32), np.full(len(l1R), area_dim, np.float32)
                    d2L, d2R = np.full(len(l2L), area_dim, np.float32), np.full(len(l2R), area_dim, np.float32)
                    d3L, d3R = np.full(len(l3L), area_dim, np.float32), np.full(len(l3R), area_dim, np.float32)
                else:
                    d1L, d1R = _disc_dark(u1L, v1L, r_shr), _disc_dark(u1R, v1R, r_shr)
                    d2L, d2R = _disc_dark(u2L, v2L, r_shr), _disc_dark(u2R, v2R, r_shr)
                    d3L, d3R = _disc_dark(u3L, v3L, r_shr), _disc_dark(u3R, v3R, r_shr)
                r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
                r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
                r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
                col = np.concatenate([
                    r1L * L1_DEPOL_MV, r1R * L1_DEPOL_MV,
                    r2L * L2_DEPOL_MV, r2R * L2_DEPOL_MV,
                    r3L * L3_DEPOL_MV, r3R * L3_DEPOL_MV,
                ], axis=0)
                mat[:, b0:b1] = col[:, None]

            sr = obs_to_sensory_rates_hz(prev_obs)
            s_rates = _build_sensory_rates(sr, j52["poi_group_pos"], n_sens, B)
            pi, pp = sim.configure_poisson_inputs(sens_t, torch.from_numpy(s_rates).to(dev), zero_refractory_on_active=True)
            g_mv = torch.from_numpy(mat).to(dev)

            f_flex = torch.zeros((B, 6), dtype=torch.float32, device=dev)
            f_ext = torch.zeros((B, 6), dtype=torch.float32, device=dev)
            f_ttmn = torch.zeros(B, dtype=torch.float32, device=dev)
            f_dlmn = torch.zeros(B, dtype=torch.float32, device=dev)
            f_an = torch.zeros(B, dtype=torch.float32, device=dev)
            f_pop = torch.zeros(B, dtype=torch.float32, device=dev)

            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
                sf = spk.to(torch.float32)
                f_pop.add_(sf.mean(0))
                f_an.add_(sf.index_select(0, an_t).mean(0))
                f_ttmn.add_(sf.index_select(0, ttmn_t).mean(0))
                f_dlmn.add_(sf.index_select(0, dlmn_t).mean(0))
                for li in range(6):
                    f_flex[:, li].add_(sf.index_select(0, leg_flex_t[li]).mean(0))
                    f_ext[:, li].add_(sf.index_select(0, leg_ext_t[li]).mean(0))
                if fi >= 50:  # skip first 100 ms settle
                    for k, t in ro_esc.items():
                        cnt[k].add_(sf.index_select(0, t).mean(0))

            cmds[:, 0:6] = (f_flex / frame_s).cpu().numpy()
            cmds[:, 6:12] = (f_ext / frame_s).cpu().numpy()
            cmds[:, 12] = (f_ttmn / frame_s).cpu().numpy()
            cmds[:, 13] = (f_dlmn / frame_s).cpu().numpy()
            obs = body.step(cmds)
            prev_obs = obs

            max_z_mm = np.maximum(max_z_mm, obs[:, 32])
            air_frames += obs[:, 40]
            max_halt_hz = np.maximum(max_halt_hz, 0.5 * (sr["haltere_L"] + sr["haltere_R"]))
            an_acc += (f_an / frame_s).cpu().numpy()
            pop_acc += (f_pop / frame_s).cpu().numpy()

    dur_s = (n_frames - 50) * frame_s
    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {
            "pop_hz": float((pop_acc[c0:c1] / n_frames).mean()),
            "AN_hz_mean": float((an_acc[c0:c1] / n_frames).mean()),
            "max_z_mm_mean": float(max_z_mm[c0:c1].mean()),
            "max_z_mm_sd": float(max_z_mm[c0:c1].std(ddof=1)),
            "max_z_mm_trials": [float(x) for x in max_z_mm[c0:c1]],
            "air_ms_mean": float((air_frames[c0:c1] * fms).mean()),
            "max_haltere_hz_mean": float(max_halt_hz[c0:c1].mean()),
        }
        for k in ro_esc:
            vals = cpu[k][c0:c1]
            cd[f"{k}_mean"] = float(vals.mean())
            cd[f"{k}_sd"] = float(vals.std(ddof=1))
            cd[f"{k}_trials"] = [float(x) for x in vals]
        by_cond[cond] = cd

    L, C, S = by_cond["Loom_Expand"], by_cond["Cloud_Dim"], by_cond["Shrink_Contract"]
    print(
        f"  [ESC {arm_name:18s}] z_L/C/S={L['max_z_mm_mean']:.2f}/{C['max_z_mm_mean']:.2f}/{S['max_z_mm_mean']:.2f}mm "
        f"| air_L={L['air_ms_mean']:.0f}ms | GF={L['GF_mean']:.2f} | TTMn={L['TTMn_mean']:.2f} "
        f"| LC4={L['LC4_mean']:.2f}/{C['LC4_mean']:.2f}/{S['LC4_mean']:.2f} | AN={L['AN_hz_mean']:.2f}Hz | pop={L['pop_hz']:.2f}",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "g_gap_ohmic": float(g_ohm),
        "g_gap_rect": float(g_rect),
        "conditions": by_cond,
        "stats": {
            "LC4_loom_vs_cloud": welch_or_exact(L["LC4_trials"], C["LC4_trials"]),
            "LPLC2_loom_vs_cloud": welch_or_exact(L["LPLC2_trials"], C["LPLC2_trials"]),
            "max_z_loom_vs_cloud": welch_or_exact(L["max_z_mm_trials"], C["max_z_mm_trials"]),
            "max_z_loom_vs_shrink": welch_or_exact(L["max_z_mm_trials"], S["max_z_mm_trials"]),
        },
    }


@torch.no_grad()
def _run_groom_arm(
    arm_name: str,
    n: int,
    csrs: dict[str, Any],
    j52: dict[str, Any],
    bm_inom_idx: np.ndarray,
    jo_idx: np.ndarray,
    dev: torch.device,
    n_flies: int = 16,
    seed: int = 2851,
) -> dict[str, Any]:
    B = n_flies
    silence = j52["an_idx"] if arm_name == "an_silenced" else None
    params = V2Params(mode="coba", g_unit_e=GE, g_unit_i=GI)
    sim = V2BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        silence_idx=silence, device=dev, seed=seed,
    )

    sens_idx = j52["all_sens_idx"]
    n_sens = len(sens_idx)
    dust_idx = np.unique(np.concatenate([bm_inom_idx, jo_idx]))
    poi_all = torch.tensor(np.concatenate([dust_idx, sens_idx]).astype(np.int64), dtype=torch.int64, device=dev)
    o_sens = len(dust_idx)

    mn = j52["mn"]
    leg_flex_t = [torch.tensor(mn[f"{lg}_flex"], dtype=torch.int64, device=dev) for lg in LEGS]
    leg_ext_t = [torch.tensor(mn[f"{lg}_ext"], dtype=torch.int64, device=dev) for lg in LEGS]
    adn_idx = np.unique(np.concatenate([j52["hubs"]["aDN1_DNg62"], j52["hubs"]["aDN2_DNge078"]]))
    adn_t = torch.tensor(adn_idx, dtype=torch.int64, device=dev)
    an_t = torch.tensor(j52["an_idx"], dtype=torch.int64, device=dev)
    odn1_t = torch.tensor(j52["hubs"]["oDN1_DNg97"], dtype=torch.int64, device=dev)
    dna02_t = torch.tensor(j52["hubs"]["DNa02"], dtype=torch.int64, device=dev)

    fms = FRAME_STEPS * params.dt
    frame_s = fms * 1e-3
    n_frames = int(round(GROOM_DUR_MS / fms))

    adn_acc = np.zeros(B, dtype=np.float64)
    an_acc = np.zeros(B, dtype=np.float64)
    odn1_acc = np.zeros(B, dtype=np.float64)
    dna02_acc = np.zeros(B, dtype=np.float64)
    t1_flex_acc = np.zeros(B, dtype=np.float64)
    t23_ext_acc = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    tripod_up = np.zeros(B, dtype=np.float64)

    cmds = np.zeros((B, 16), dtype=np.float32)
    with EmbodiedFlyBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds)

        for fi in range(n_frames):
            r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
            # Dust stimulus active t = 100..600 ms
            t_ms = fi * fms
            if 100.0 <= t_ms < 600.0:
                r_mat[:o_sens, :] = 120.0
            if arm_name != "proprio_open_loop":
                sr = obs_to_sensory_rates_hz(prev_obs)
                r_mat[o_sens:, :] = _build_sensory_rates(sr, j52["poi_group_pos"], n_sens, B)

            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)
            f_flex = torch.zeros((B, 6), dtype=torch.float32, device=dev)
            f_ext = torch.zeros((B, 6), dtype=torch.float32, device=dev)
            f_adn = torch.zeros(B, dtype=torch.float32, device=dev)
            f_an = torch.zeros(B, dtype=torch.float32, device=dev)
            f_odn1 = torch.zeros(B, dtype=torch.float32, device=dev)
            f_dna02 = torch.zeros(B, dtype=torch.float32, device=dev)

            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                f_adn.add_(sf.index_select(0, adn_t).mean(0))
                f_an.add_(sf.index_select(0, an_t).mean(0))
                f_odn1.add_(sf.index_select(0, odn1_t).mean(0))
                f_dna02.add_(sf.index_select(0, dna02_t).mean(0))
                for li in range(6):
                    f_flex[:, li].add_(sf.index_select(0, leg_flex_t[li]).mean(0))
                    f_ext[:, li].add_(sf.index_select(0, leg_ext_t[li]).mean(0))

            flex_hz = (f_flex / frame_s).cpu().numpy()
            ext_hz = (f_ext / frame_s).cpu().numpy()
            adn_hz = (f_adn / frame_s).cpu().numpy()
            cmds[:, 0:6] = flex_hz
            cmds[:, 6:12] = ext_hz
            cmds[:, 12:15] = 0.0
            cmds[:, 15] = adn_hz  # purely raw aDN1/2 firing rate — zero CPG/oscillator!
            obs = body.step(cmds)
            prev_obs = obs

            prox = 0.5 * (obs[:, 37] + obs[:, 38])
            prox_acc += prox
            prox_max = np.maximum(prox_max, prox)
            tripod_up += obs[:, 36]
            adn_acc += adn_hz
            an_acc += (f_an / frame_s).cpu().numpy()
            odn1_acc += (f_odn1 / frame_s).cpu().numpy()
            dna02_acc += (f_dna02 / frame_s).cpu().numpy()
            t1_flex_acc += 0.5 * (flex_hz[:, 0] + flex_hz[:, 1])
            t23_ext_acc += 0.25 * (ext_hz[:, 2] + ext_hz[:, 3] + ext_hz[:, 4] + ext_hz[:, 5])

    print(
        f"  [GRM {arm_name:18s}] aDN={float((adn_acc/n_frames).mean()):5.1f}Hz | T1_fl={float((t1_flex_acc/n_frames).mean()):5.1f}Hz "
        f"| T23_ext={float((t23_ext_acc/n_frames).mean()):4.1f}Hz | prox_max={float(prox_max.mean()):.3f} "
        f"| up={float((tripod_up/n_frames).mean()):.2f} | AN={float((an_acc/n_frames).mean()):5.2f}Hz | oDN1={float((odn1_acc/n_frames).mean()):4.2f}Hz",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "aDN_hz_mean": float((adn_acc / n_frames).mean()),
        "aDN_hz_sd": float((adn_acc / n_frames).std(ddof=1)),
        "aDN_hz_trials": [float(x) for x in (adn_acc / n_frames)],
        "T1_flex_hz_mean": float((t1_flex_acc / n_frames).mean()),
        "T1_flex_hz_sd": float((t1_flex_acc / n_frames).std(ddof=1)),
        "T1_flex_hz_trials": [float(x) for x in (t1_flex_acc / n_frames)],
        "T23_ext_hz_mean": float((t23_ext_acc / n_frames).mean()),
        "prox_mean": float((prox_acc / n_frames).mean()),
        "prox_max_mean": float(prox_max.mean()),
        "prox_max_sd": float(prox_max.std(ddof=1)),
        "prox_max_trials": [float(x) for x in prox_max],
        "upright_frac_mean": float((tripod_up / n_frames).mean()),
        "AN_hz_mean": float((an_acc / n_frames).mean()),
        "oDN1_hz_mean": float((odn1_acc / n_frames).mean()),
        "oDN1_hz_trials": [float(x) for x in (odn1_acc / n_frames)],
        "DNa02_hz_mean": float((dna02_acc / n_frames).mean()),
        "DNa02_hz_trials": [float(x) for x in (dna02_acc / n_frames)],
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    v06 = json.loads(V206_JSON.read_text(encoding="utf-8"))
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    best_go = float(v06["best_shakb_split"]["g_gap_ohmic"])
    best_gr = float(v06["best_shakb_split"]["g_gap_rect"])
    print(f"[V2.08] Loading MaleCNS v1.0 min_w=1 (best ShakB split ohm={best_go}, rect={best_gr})...", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    j52 = load_job52_embodied_rosters(id_to_idx)

    # Gap pairs
    mp = j48["section_3_shakb_giant_fiber_escape"]["matched_lr_pairs_for_w_gap"]
    gf_l, gf_r = id_to_idx[int(mp["DNp01_GF"]["L"][0])], id_to_idx[int(mp["DNp01_GF"]["R"][0])]
    ttmn_l, ttmn_r = id_to_idx[int(mp["TTMn"]["L"][0])], id_to_idx[int(mp["TTMn"]["R"][0])]
    psi_l, psi_r = id_to_idx[int(mp["PSI"]["L"][0])], id_to_idx[int(mp["PSI"]["R"][0])]
    gci_l = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["L"]]
    gci_r = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["R"]]
    gap_pairs: list[tuple[int, int, bool]] = [
        (gf_l, ttmn_l, True), (gf_r, ttmn_r, True),
        (gf_l, psi_l, True), (gf_r, psi_r, True),
    ]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))

    ro_esc = {
        "LPLC2": torch.tensor(mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "LC4": torch.tensor(mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "GF": torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev),
        "TTMn": torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev),
        "PSI": torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev),
        "DLMn_ab": torch.tensor(j52["mn"]["DLMn_ab"], dtype=torch.int64, device=dev),
    }

    # If best_go == 0 and best_gr == 0, still test (0.0, 5.0) as the ShakB comparison arm so we compare cleanly!
    alt_go, alt_gr = (0.0, 0.0) if (best_go > 0 or best_gr > 0) else (0.0, 5.0)
    alt_label = "chem_only" if (alt_go == 0 and alt_gr == 0) else "sym_rect_5_0"
    escape_arms = {
        "intact_closed_loop": _run_escape_arm("intact_closed_loop", best_go, best_gr, n, csrs, eye, gap_pairs, j52, ro_esc, dev, seed=2801),
        "an_silenced": _run_escape_arm("an_silenced", best_go, best_gr, n, csrs, eye, gap_pairs, j52, ro_esc, dev, seed=2802),
        alt_label: _run_escape_arm(alt_label, alt_go, alt_gr, n, csrs, eye, gap_pairs, j52, ro_esc, dev, seed=2803),
    }

    # Grooming sensory rosters matching exp_a8_02
    types = raw["node_type"]
    bm_inom_idx = np.where(np.char.find(types.astype(str), "BM_InOm") >= 0)[0].astype(np.int64)
    import re
    jo_re = re.compile(r"^JO[-_A-Z]")
    jo_idx = np.array([i for i, t in enumerate(types) if jo_re.match(str(t))], dtype=np.int64)
    print(f"[V2.08] Grooming sensory: BM_InOm={len(bm_inom_idx)}, JO={len(jo_idx)}", flush=True)

    groom_arms = {
        name: _run_groom_arm(name, n, csrs, j52, bm_inom_idx, jo_idx, dev, seed=2851 + i)
        for i, name in enumerate(["intact_closed_loop", "an_silenced", "proprio_open_loop"])
    }
    g_intact = groom_arms["intact_closed_loop"]
    groom_stats = {}
    for ctrl in ("an_silenced", "proprio_open_loop"):
        groom_stats[f"t1_flex_intact_vs_{ctrl}"] = welch_or_exact(g_intact["T1_flex_hz_trials"], groom_arms[ctrl]["T1_flex_hz_trials"])
        groom_stats[f"prox_max_intact_vs_{ctrl}"] = welch_or_exact(g_intact["prox_max_trials"], groom_arms[ctrl]["prox_max_trials"])
        groom_stats[f"aDN_intact_vs_{ctrl}"] = welch_or_exact(g_intact["aDN_hz_trials"], groom_arms[ctrl]["aDN_hz_trials"])
        groom_stats[f"oDN1_intact_vs_{ctrl}"] = welch_or_exact(g_intact["oDN1_hz_trials"], groom_arms[ctrl]["oDN1_hz_trials"])

    out = {
        "schema_version": "exp_v2_08_v1",
        "dataset": "malecns_v1.0_traced_only",
        "physics_backend": "mujoco_4_2_isolated_venv_v2",
        "best_shakb_from_06": v06["best_shakb_split"],
        "grooming_sensory_counts": {"BM_InOm": int(len(bm_inom_idx)), "JO": int(len(jo_idx))},
        "escape_part_a": escape_arms,
        "grooming_part_b": groom_arms,
        "grooming_stats": groom_stats,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.08] DONE | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
