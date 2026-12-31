"""Volume 3 (exp_v3_10): Whole-CNS Global Turrigiano R_in Scaling on 4 Historic Ceilings.

Tests ONE single global, label-free surface-area `R_in` law applied identically to ALL 164,587 neurons:
  `s_i = clip((737.0 / max(deg_i, 50.0)) ** alpha, 0.25, 3.0)`
anchored to the exact whole-CNS mean input degree (`737.0`). ZERO per-edge weight edits,
ZERO backprop, ZERO DC subtraction, ZERO edits to frozen Volume 1/2.

4 historic ceilings tested head-to-head (`alpha = 0.00` vs `0.35` vs `0.50`):
  - Part A: Dark `EPG` Ring Attractor (exact `exp_v3_02b` protocol + `Delta7` tonic baseline lift)
  - Part B: `CX PFL3 -> DNa02` Closed-Loop `0° -> 180°` Goal-Swap (zero DC sub)
  - Part C: Male Courtship `vPR6` Interneuron & Wing Song (`P1=150 Hz`, intact vs `pIP10` silenced)
  - Part D: ON-Pathway `T4a/T4b` 50/50 Motion Selectivity (spiking + gentle graded `250 Hz`)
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
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import (
    circular_diff,
    decode_population_heading,
    save_json_finite,
    von_mises_rates,
    welch_or_exact,
)
from v3.engine.optic_v3 import (
    LaminaL1BipolarFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_10_whole_cns_rin_ceilings.json"

WHOLE_CNS_MEAN_DEG = 737.0
GE = 0.0053
DARK_BG_HZ = 1.0
K_TURN_DPS_PER_HZ = 15.0
FRAME_STEPS = 20
TAU_M_GRADED_MS = 3.0
GRADED_EXT_G = 20.0
NOISE_MV_STD = 0.35
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
K_U = 1.5
SPEED_U = 2.0


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _iqr(arr: np.ndarray) -> float:
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(q75 - q25)


def _dsi(pref: float, null: float) -> float:
    denom = abs(pref) + abs(null)
    return float((pref - null) / denom) if denom > 1e-6 else 0.0


def _build_whole_cns_rin_raw(raw: dict[str, Any], alpha: float) -> tuple[dict[str, Any], dict[str, float]]:
    if alpha == 0.0:
        return raw, {"alpha": 0.0, "ref_deg": WHOLE_CNS_MEAN_DEG, "scale_min": 1.0, "scale_med": 1.0, "scale_max": 1.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    scale = np.clip((WHOLE_CNS_MEAN_DEG / np.maximum(deg_in, 50.0)) ** alpha, 0.25, 3.0).astype(np.float32)
    raw_s = dict(raw)
    raw_s["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha), "ref_deg": WHOLE_CNS_MEAN_DEG,
        "scale_min": float(scale.min()), "scale_med": float(np.median(scale)), "scale_max": float(scale.max()),
    }
    print(f"  [Whole-CNS R_in] {meta}", flush=True)
    return raw_s, meta


# ---------------------------------------------------------------------------
# Part A — Dark EPG Ring Attractor
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_dark_epg(
    label: str,
    alpha: float,
    g_d7_tonic: float,
    n: int,
    csrs_slow: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    pena_idx: np.ndarray,
    dev: torch.device,
    reps: int = 4,
    seed: int = 6101,
) -> dict[str, Any]:
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_cue = len(starts) * reps  # 32 Cue
    B = n_cue * 2               # 32 Cue + 32 NoCue
    epg_idx = cx_ang["epg_idx"]
    epg_rad = np.deg2rad(np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)
    tonic_epg_pena = np.unique(np.concatenate([epg_idx, pena_idx])).astype(np.int64)
    tg: list[tuple[np.ndarray, float]] = [(tonic_epg_pena, 0.11)]
    if g_d7_tonic > 0.0:
        tg.append((d7_idx, g_d7_tonic))

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=0.0080, g_unit_slow=GE,
        tau_slow=100.0, graded_gain_hz=1000.0, delta_sfa_mv=0.5,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs_slow["W_exc"], W_inh=csrs_slow["W_inh"], W_slow=csrs_slow["W_slow"],
        epg_idx=epg_idx, graded_idx=d7_idx, tonic_groups=tg,
        device=dev, seed=seed,
    )
    cue_deg = np.array([h for h in starts for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(n_cue):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)
    pi_cue, pp_cue = sim.configure_poisson_inputs(epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=True)
    r_bg = torch.full((len(epg_idx), B), DARK_BG_HZ, dtype=torch.float32, device=dev)
    pi_bg, pp_bg = sim.configure_poisson_inputs(epg_t, r_bg, zero_refractory_on_active=False)

    dt = params.dt
    st_cue = int(round(200.0 / dt))
    st_late_0 = int(round(700.0 / dt))
    st_tot = int(round(1200.0 / dt))
    c_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    d7_v_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    for st in range(st_tot):
        spk = sim.step(pi_cue, pp_cue) if st < st_cue else sim.step(pi_bg, pp_bg)
        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st < st_cue:
            c_cue.add_(sf_epg)
        elif st >= st_late_0:
            c_late.add_(sf_epg)
            pop_acc.add_(spk.to(torch.float32).mean(0))
            d7_v_acc.add_(sim.v.index_select(0, d7_t).mean(0))

    r_c = (c_cue / 0.200).cpu().numpy()
    r_l = (c_late / 0.500).cpu().numpy()
    pop_hz = (pop_acc / 0.500).cpu().numpy()
    d7_v_mv = (d7_v_acc / (st_tot - st_late_0)).cpu().numpy()

    def _sum(b0: int, b1: int, is_cue: bool) -> dict[str, Any]:
        _, Rc = decode_population_heading(r_c[:, b0:b1], epg_rad)
        hl_rad, Rl = decode_population_heading(r_l[:, b0:b1], epg_rad)
        errs, pers = [], 0
        for i in range(b1 - b0):
            rl_i = float(Rl[i])
            if rl_i > 0.0 and math.isfinite(float(hl_rad[i])) and is_cue:
                err = abs(math.degrees(float(circular_diff(float(hl_rad[i]), math.radians(cue_deg[i])))))
                errs.append(err)
                if rl_i > 0.40 and err < 35.0:
                    pers += 1
        return {
            "epg_cue_hz": float(r_c[:, b0:b1].mean()),
            "epg_late_hz": float(r_l[:, b0:b1].mean()),
            "d7_late_v_mv": float(d7_v_mv[b0:b1].mean()),
            "pop_late_hz": float(pop_hz[b0:b1].mean()),
            "R_cue_mean": float(np.mean(Rc)),
            "R_late_mean": float(np.mean(Rl)),
            "R_late_sd": float(np.std(Rl, ddof=1)),
            "R_late_trials": [float(x) for x in Rl],
            "err_late_deg_mean": float(np.mean(errs)) if errs else 180.0,
            "persistent_lanes": int(pers),
        }

    cue_s = _sum(0, n_cue, True)
    nocue_s = _sum(n_cue, B, False)
    st_r = welch_or_exact(cue_s["R_late_trials"], nocue_s["R_late_trials"])
    pass_gate = bool(
        cue_s["persistent_lanes"] > 16 and cue_s["R_late_mean"] > 0.40
        and cue_s["err_late_deg_mean"] < 35.0 and st_r["diff"] > 0.0
        and st_r["p"] < 0.001 and cue_s["pop_late_hz"] < 10.0
    )
    print(
        f"  [EPG {label:16s}] cue={cue_s['epg_cue_hz']:4.1f} late={cue_s['epg_late_hz']:4.1f}Hz "
        f"R={cue_s['R_late_mean']:.3f} err={cue_s['err_late_deg_mean']:5.1f}° pers={cue_s['persistent_lanes']:2d}/32 "
        f"| NoCue R={nocue_s['R_late_mean']:.3f} p={st_r['p']:.2e} | D7v={cue_s['d7_late_v_mv']:.1f}mV pop={cue_s['pop_late_hz']:.2f} | PASS={pass_gate}",
        flush=True,
    )
    del sim
    return {"label": label, "alpha": alpha, "g_d7_tonic": g_d7_tonic, "cue": cue_s, "nocue": nocue_s, "R_late_cue_vs_nocue": st_r, "pass_gate": pass_gate}


# ---------------------------------------------------------------------------
# Part B — CX PFL3 -> DNa02 Closed-Loop 0° -> 180° Goal-Swap
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_closed_loop(
    label: str,
    alpha: float,
    n: int,
    csrs: dict[str, Any],
    cx_ang: dict[str, Any],
    ro_cx: dict[str, torch.Tensor],
    dev: torch.device,
    reps: int = 2,
    seed: int = 6201,
) -> dict[str, Any]:
    arms = ["Raw_DNa02", "FC2_UNIFORM", "FC2_SHUF", "Open_Loop"]
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_arm = len(starts) * reps
    B = len(arms) * n_arm
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=0.0080, delta_sfa_mv=0.5)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        epg_idx=cx_ang["epg_idx"], device=dev, seed=seed,
    )
    epg_t = torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev)
    fc2_t = torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev)
    poi_all = torch.cat([epg_t, fc2_t], dim=0)
    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    fc2_rad_shuf = np.random.default_rng(777).permutation(fc2_rad)
    fc2_unif_hz = float(von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).mean())

    headings = np.zeros(B, dtype=np.float64)
    arm_of = np.zeros(B, dtype=np.int64)
    for ai in range(len(arms)):
        for hi, hd in enumerate(starts):
            for ri in range(reps):
                idx = ai * n_arm + hi * reps + ri
                headings[idx] = hd
                arm_of[idx] = ai

    n_blk_s, n_blk_tot, blk_ms = 15, 30, 100.0
    blk_s = blk_ms * 1e-3
    blk_steps = int(round(blk_ms / params.dt))
    hist_err = np.zeros((n_blk_tot, B), dtype=np.float64)
    hist_d2 = np.zeros((n_blk_tot, B), dtype=np.float64)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for bi in range(n_blk_tot):
        goal_deg = 0.0 if bi < n_blk_s else 180.0
        goal_rad = math.radians(goal_deg)
        r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
        for lane in range(B):
            r_mat[:len(epg_t), lane] = von_mises_rates(epg_rad, math.radians(headings[lane]), 80.0, kappa=3.0).astype(np.float32)
            am = arms[arm_of[lane]]
            if am == "FC2_UNIFORM":
                r_mat[len(epg_t):, lane] = fc2_unif_hz
            elif am == "FC2_SHUF":
                r_mat[len(epg_t):, lane] = von_mises_rates(fc2_rad_shuf, goal_rad, 220.0, kappa=3.0).astype(np.float32)
            else:
                r_mat[len(epg_t):, lane] = von_mises_rates(fc2_rad, goal_rad, 220.0, kappa=3.0).astype(np.float32)
        pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)
        cnt_l = torch.zeros(B, dtype=torch.float32, device=dev)
        cnt_r = torch.zeros(B, dtype=torch.float32, device=dev)
        for _ in range(blk_steps):
            spk = sim.step(pi, pp)
            sf = spk.to(torch.float32)
            cnt_l.add_(sf.index_select(0, ro_cx["DNa02_L"]).mean(0))
            cnt_r.add_(sf.index_select(0, ro_cx["DNa02_R"]).mean(0))
            pop_acc.add_(sf.mean(0))
        d2_rl = ((cnt_r - cnt_l) / blk_s).cpu().numpy()
        hist_err[bi] = np.abs(_wrap_deg(headings - goal_deg))
        hist_d2[bi] = d2_rl
        for lane in range(B):
            if arms[arm_of[lane]] != "Open_Loop":
                headings[lane] = (headings[lane] - K_TURN_DPS_PER_HZ * float(d2_rl[lane]) * blk_s) % 360.0

    pop_hz = (pop_acc / (n_blk_tot * blk_s)).cpu().numpy()
    s1_sl, s2_sl = slice(n_blk_s - 5, n_blk_s), slice(n_blk_tot - 5, n_blk_tot)
    arm_out: dict[str, Any] = {}
    s1_e, s2_e = {}, {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        e1, e2 = hist_err[s1_sl, c0:c1].mean(axis=0), hist_err[s2_sl, c0:c1].mean(axis=0)
        s1_e[am], s2_e[am] = e1, e2
        arm_out[am] = {
            "s1_mean": float(e1.mean()), "s1_med": float(np.median(e1)), "s1_iqr": _iqr(e1), "s1_n_lt_45": int((e1 < 45.0).sum()),
            "s1_trials": [float(x) for x in e1],
            "s2_mean": float(e2.mean()), "s2_med": float(np.median(e2)), "s2_iqr": _iqr(e2), "s2_n_lt_45": int((e2 < 45.0).sum()),
            "s2_trials": [float(x) for x in e2],
            "mean_dna2_rl_bias_hz": float(hist_d2[:, c0:c1].mean()),
            "mean_abs_dna2_rl_hz": float(np.abs(hist_d2[:, c0:c1]).mean()),
            "pop_hz": float(pop_hz[c0:c1].mean()),
        }
    st = {
        "s1_vs_unif": welch_or_exact(s1_e["Raw_DNa02"], s1_e["FC2_UNIFORM"]),
        "s1_vs_shuf": welch_or_exact(s1_e["Raw_DNa02"], s1_e["FC2_SHUF"]),
        "s1_vs_open": welch_or_exact(s1_e["Raw_DNa02"], s1_e["Open_Loop"]),
        "s2_vs_unif": welch_or_exact(s2_e["Raw_DNa02"], s2_e["FC2_UNIFORM"]),
        "s2_vs_shuf": welch_or_exact(s2_e["Raw_DNa02"], s2_e["FC2_SHUF"]),
        "s2_vs_open": welch_or_exact(s2_e["Raw_DNa02"], s2_e["Open_Loop"]),
    }
    raw_o = arm_out["Raw_DNa02"]
    checks = {
        "s1_err_lt_45": bool(raw_o["s1_mean"] < 45.0),
        "s2_err_lt_45": bool(raw_o["s2_mean"] < 45.0),
        "s1_beats_all3": bool(all(st[k]["diff"] < 0 and st[k]["p"] < 0.001 for k in ("s1_vs_unif", "s1_vs_shuf", "s1_vs_open"))),
        "s2_beats_all3": bool(all(st[k]["diff"] < 0 and st[k]["p"] < 0.001 for k in ("s2_vs_unif", "s2_vs_shuf", "s2_vs_open"))),
    }
    n_p = sum(int(v) for v in checks.values())
    print(
        f"  [CL  {label:10s}] S1={raw_o['s1_mean']:5.1f}°(med={raw_o['s1_med']:4.1f}°) S2={raw_o['s2_mean']:5.1f}°(med={raw_o['s2_med']:4.1f}°) "
        f"| bias={raw_o['mean_dna2_rl_bias_hz']:+5.2f} |D2|={raw_o['mean_abs_dna2_rl_hz']:5.2f} | pop={raw_o['pop_hz']:.2f} | {n_p}/4",
        flush=True,
    )
    del sim
    return {"label": label, "alpha": alpha, "arms": arm_out, "stats": st, "checks": checks, "checks_passed": f"{n_p}/4"}


# ---------------------------------------------------------------------------
# Part C — Male Courtship vPR6 & Wing Song
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_courtship(
    label: str,
    alpha: float,
    gi: float,
    n: int,
    csrs: dict[str, Any],
    p1_idx: np.ndarray,
    pip10_idx: np.ndarray,
    ro_song: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 6301,
) -> dict[str, Any]:
    def _exec(conds: list[tuple[str, float]], sil: np.ndarray | None, sd: int) -> dict[str, dict[str, np.ndarray]]:
        B = len(conds) * n_reps
        params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=gi, delta_sfa_mv=0.5)
        sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], silence_idx=sil, device=dev, seed=sd)
        p1_t = torch.tensor(p1_idx, dtype=torch.int64, device=dev)
        rmat = np.zeros((len(p1_idx), B), dtype=np.float32)
        for ci, (_, hz) in enumerate(conds):
            rmat[:, ci * n_reps:(ci + 1) * n_reps] = hz
        pi, pp = sim.configure_poisson_inputs(p1_t, torch.from_numpy(rmat).to(dev), zero_refractory_on_active=True)
        ns = int(round(1000.0 / params.dt))
        st0 = int(round(150.0 / params.dt))
        dur_s = (ns - st0) * params.dt * 1e-3
        cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_song}
        pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        for st in range(ns):
            spk = sim.step(pi, pp)
            if st >= st0:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k, t in ro_song.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))
        cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
        cpu["pop_hz"] = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
        del sim
        return {cn: {k: cpu[k][ci * n_reps:(ci + 1) * n_reps] for k in cpu} for ci, (cn, _) in enumerate(conds)}

    res = _exec([("baseline", 0.0), ("P1_150Hz", 150.0)], None, seed)
    res.update(_exec([("P1_150Hz_pIP10_sil", 150.0)], pip10_idx, seed + 50))
    st_out = {
        "P1_vs_base_vPR6": welch_or_exact(res["P1_150Hz"]["vPR6"], res["baseline"]["vPR6"]),
        "P1_vs_base_dPR1": welch_or_exact(res["P1_150Hz"]["dPR1"], res["baseline"]["dPR1"]),
        "P1_vs_base_wSteer": welch_or_exact(res["P1_150Hz"]["wing_steering_MNs"], res["baseline"]["wing_steering_MNs"]),
        "P1_vs_pIP10sil_vPR6": welch_or_exact(res["P1_150Hz"]["vPR6"], res["P1_150Hz_pIP10_sil"]["vPR6"]),
        "P1_vs_pIP10sil_dPR1": welch_or_exact(res["P1_150Hz"]["dPR1"], res["P1_150Hz_pIP10_sil"]["dPR1"]),
        "P1_vs_pIP10sil_wSteer": welch_or_exact(res["P1_150Hz"]["wing_steering_MNs"], res["P1_150Hz_pIP10_sil"]["wing_steering_MNs"]),
    }
    p1 = res["P1_150Hz"]
    ps = res["P1_150Hz_pIP10_sil"]
    bs = res["baseline"]
    print(
        f"  [SNG {label:12s}] P1={p1['P1_strict'].mean():5.1f} pIP10={p1['pIP10'].mean():5.1f} dPR1={p1['dPR1'].mean():5.1f} "
        f"vPR6={p1['vPR6'].mean():4.2f}(base={bs['vPR6'].mean():4.2f}, sil={ps['vPR6'].mean():4.2f}) "
        f"vMS={p1['vMS11_16'].mean():4.1f} wSteer={p1['wing_steering_MNs'].mean():4.1f} pop={p1['pop_hz'].mean():.2f}",
        flush=True,
    )
    packed = {
        cn: {k: {"mean_hz": float(v.mean()), "sd_hz": float(v.std(ddof=1)), "trials": [float(x) for x in v]} for k, v in rd.items()}
        for cn, rd in res.items()
    }
    return {"label": label, "alpha": alpha, "gi": gi, "conditions": packed, "stats": st_out}


# ---------------------------------------------------------------------------
# Part D — ON-Pathway T4a/T4b 50/50 Motion Selectivity
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_on_5050(
    label: str,
    alpha: float,
    grade_mi_tm: bool,
    graded_gain_hz: float,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    mi1_tm3_idx: np.ndarray,
    ro_on: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
    seed: int = 6401,
) -> dict[str, Any]:
    conds = ["Bright_CW", "Bright_CCW", "Dark_CW", "Dark_CCW"]
    B = len(conds) * n_reps
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]
    ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
    ext_t = torch.from_numpy(ext_idx_np).to(dev)
    graded_idx_np = np.unique(np.concatenate([ext_idx_np, mi1_tm3_idx])) if grade_mi_tm else ext_idx_np

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=0.0075,
        graded_gain_hz=graded_gain_hz, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
    )
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        graded_idx=graded_idx_np, device=dev, seed=seed,
    )
    dt = params.dt
    fms = FRAME_STEPS * dt
    f1L = [LaminaL1BipolarFilter(len(l1L), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=0.5) for _ in conds]
    f1R = [LaminaL1BipolarFilter(len(l1R), fms, rest=0.65, sustain_gain=0.70, trans_gain=0.80, init_dark=0.5) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    n_steps = int(round(600.0 / dt))
    start_st = int(round(120.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_on}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for c0_st in range(0, n_steps, FRAME_STEPS):
        t_s = ((c0_st + 0.5 * FRAME_STEPS) * dt) * 1e-3
        mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
        for ci, cond in enumerate(conds):
            b0, b1 = ci * n_reps, (ci + 1) * n_reps
            is_cw = cond.endswith("CW")
            sgn_L = +1.0 if is_cw else -1.0
            d1L = (np.sin(2.0 * math.pi * (K_U * u1L + sgn_L * SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d2L = (np.sin(2.0 * math.pi * (K_U * u2L + sgn_L * SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d3L = (np.sin(2.0 * math.pi * (K_U * u3L + sgn_L * SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d1R = (np.sin(2.0 * math.pi * (K_U * u1R - sgn_L * SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d2R = (np.sin(2.0 * math.pi * (K_U * u2R - sgn_L * SPEED_U * t_s)) >= 0.0).astype(np.float32)
            d3R = (np.sin(2.0 * math.pi * (K_U * u3R - sgn_L * SPEED_U * t_s)) >= 0.0).astype(np.float32)
            if cond.startswith("Dark"):
                # Pure dark-bar emphasis (75% dark mean) matching historical OFF-pathway check
                d1L = np.where(d1L > 0.5, 1.0, 0.25).astype(np.float32)
                d2L = np.where(d2L > 0.5, 1.0, 0.25).astype(np.float32)
                d3L = np.where(d3L > 0.5, 1.0, 0.25).astype(np.float32)
                d1R = np.where(d1R > 0.5, 1.0, 0.25).astype(np.float32)
                d2R = np.where(d2R > 0.5, 1.0, 0.25).astype(np.float32)
                d3R = np.where(d3R > 0.5, 1.0, 0.25).astype(np.float32)
            r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
            r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
            r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
            col = np.concatenate([
                r1L * L1_DEPOL_MV, r1R * L1_DEPOL_MV,
                r2L * L2_DEPOL_MV, r2R * L2_DEPOL_MV,
                r3L * L3_DEPOL_MV, r3R * L3_DEPOL_MV,
            ], axis=0)
            mat[:, b0:b1] = col[:, None]
        g_mv = torch.from_numpy(mat).to(dev)
        for st in range(c0_st, min(c0_st + FRAME_STEPS, n_steps)):
            spk = sim.step(None, None, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
            if st >= start_st:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k, t in ro_on.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {"pop_hz": float(pop_hz[c0:c1].mean())}
        for k in ("Mi1", "Tm3"):
            cd[k] = float(cpu[k][c0:c1].mean())
        for k in ("T4a", "T4b", "T5a", "T5b", "HS", "DNp15"):
            rl = cpu[f"{k}_R"][c0:c1] - cpu[f"{k}_L"][c0:c1]
            cd[f"{k}_R"] = float(cpu[f"{k}_R"][c0:c1].mean())
            cd[f"{k}_R_trials"] = [float(x) for x in cpu[f"{k}_R"][c0:c1]]
            cd[f"{k}_RL_mean"] = float(rl.mean())
            cd[f"{k}_RL_trials"] = [float(x) for x in rl]
        by_cond[cond] = cd

    bcw, bccw = by_cond["Bright_CW"], by_cond["Bright_CCW"]
    dcw, dccw = by_cond["Dark_CW"], by_cond["Dark_CCW"]
    dsi = {
        "T4a_R_bright": _dsi(bcw["T4a_R"], bccw["T4a_R"]),
        "T4b_R_bright": _dsi(bccw["T4b_R"], bcw["T4b_R"]),
        "T5a_R_dark": _dsi(dcw["T5a_R"], dccw["T5a_R"]),
    }
    max_pop = max(by_cond[c]["pop_hz"] for c in conds)
    st_out = {
        "T4a_bright_cw_vs_ccw": welch_or_exact(bcw["T4a_R_trials"], bccw["T4a_R_trials"]),
        "T4b_bright_cw_vs_ccw": welch_or_exact(bcw["T4b_R_trials"], bccw["T4b_R_trials"]),
        "HS_bright_cw_vs_ccw": welch_or_exact(bcw["HS_RL_trials"], bccw["HS_RL_trials"]),
    }
    print(
        f"  [ON  {label:16s}] Mi1={bcw['Mi1']:4.1f} Tm3={bcw['Tm3']:4.1f} T4a={bcw['T4a_R']:4.1f}/{bccw['T4a_R']:4.1f}(DSI={dsi['T4a_R_bright']:+.3f}) "
        f"T4b={bcw['T4b_R']:4.1f}/{bccw['T4b_R']:4.1f}(DSI={dsi['T4b_R_bright']:+.3f}) T5a_DSI={dsi['T5a_R_dark']:+.3f} "
        f"HS={bcw['HS_RL_mean']:+5.1f}/{bccw['HS_RL_mean']:+5.1f} max_pop={max_pop:.2f}",
        flush=True,
    )
    del sim
    return {
        "label": label, "alpha": alpha, "grade_mi_tm": grade_mi_tm, "graded_gain_hz": graded_gain_hz,
        "max_pop_hz": float(max_pop), "dsi": dsi, "conditions": by_cond, "stats": st_out,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)

    print("[V3.10] Loading MaleCNS v1.0 min_w=1 + Job 42/48 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])

    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)

    ro_cx = {
        "DNa02_L": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
    }

    p1_idx = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    pip10_idx = mcl.ids_from_records(s4["pIP10"], id_to_idx)
    ro_song = {
        "P1_strict": torch.tensor(p1_idx, dtype=torch.int64, device=dev),
        "pIP10": torch.tensor(pip10_idx, dtype=torch.int64, device=dev),
        "dPR1": torch.tensor(mcl.ids_from_records(s4["dPR1"], id_to_idx), dtype=torch.int64, device=dev),
        "vPR6": torch.tensor(mcl.ids_from_records(s4["vPR6"], id_to_idx), dtype=torch.int64, device=dev),
        "vMS11_16": torch.tensor(mcl.ids_from_records(s4["vMS11_16"], id_to_idx), dtype=torch.int64, device=dev),
        "wing_steering_MNs": torch.tensor(mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx), dtype=torch.int64, device=dev),
    }

    eye = build_malecns_2d_eye_map(raw)
    mi1_idx = np.where(raw["node_type"] == "Mi1")[0].astype(np.int64)
    tm3_idx = np.where(raw["node_type"] == "Tm3")[0].astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([mi1_idx, tm3_idx])).astype(np.int64)
    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]
    ro_on = {
        "Mi1": torch.tensor(mi1_idx, dtype=torch.int64, device=dev),
        "Tm3": torch.tensor(tm3_idx, dtype=torch.int64, device=dev),
        "T4a_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4a"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4b_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4b"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T4b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T4b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5a_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5a_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5a"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5b_L": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "T5b_R": torch.tensor(sorted(id_to_idx[int(b)] for b in s2["T5b"]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev),
        "HS_L": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "L"), dtype=torch.int64, device=dev),
        "HS_R": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNp15_L": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNp15_R": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
    }

    rin_metas: dict[str, Any] = {}
    epg_res, cl_res, sng_res, on_res = [], [], [], []

    for alpha, gi_sng in ((0.0, 0.0080), (0.35, 0.0075), (0.50, 0.0068)):
        print(f"\n[V3.10] === ALPHA = {alpha:.2f} ===", flush=True)
        raw_s, rmeta = _build_whole_cns_rin_raw(raw, alpha)
        rin_metas[f"a{alpha:.2f}"] = rmeta
        csrs_slow = build_v2_csrs_from_raw(
            raw_s, w_syn=0.275, device=dev,
            split_slow_pre_idx=pena_idx, split_slow_post_idx=cx_ang["epg_idx"],
        )
        csrs = build_v2_csrs_from_raw(raw_s, w_syn=0.275, device=dev)

        if alpha == 0.0:
            epg_res.append(_run_dark_epg("a0_d7ton0.00", alpha, 0.00, n, csrs_slow, cx_ang, d7_idx, pena_idx, dev, seed=6101))
        epg_res.append(_run_dark_epg(f"a{int(alpha*100):02d}_d7ton0.14", alpha, 0.14, n, csrs_slow, cx_ang, d7_idx, pena_idx, dev, seed=6102 + int(alpha * 100)))
        del csrs_slow

        cl_res.append(_run_closed_loop(f"a{int(alpha*100):02d}_cl", alpha, n, csrs, cx_ang, ro_cx, dev, seed=6201 + int(alpha * 100)))
        sng_res.append(_run_courtship(f"a{int(alpha*100):02d}_gi{int(gi_sng*10000)}", alpha, gi_sng, n, csrs, p1_idx, pip10_idx, ro_song, dev, seed=6301 + int(alpha * 100)))
        on_res.append(_run_on_5050(f"a{int(alpha*100):02d}_spiking", alpha, False, 1000.0, n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=6401 + int(alpha * 100)))
        if alpha == 0.35:
            on_res.append(_run_on_5050("a35_graded250", alpha, True, 250.0, n, csrs, eye, mi1_tm3_idx, ro_on, dev, seed=6499))
        del csrs
        torch.cuda.empty_cache()

    out = {
        "schema_version": "exp_v3_10_v1",
        "dataset": "malecns_v1.0_traced_only",
        "rin_law": "s_i = clip((737.0 / max(deg_i, 50.0))**alpha, 0.25, 3.0) across all 164,587 neurons",
        "rin_metas": rin_metas,
        "part_a_dark_epg": epg_res,
        "part_b_closed_loop_cx": cl_res,
        "part_c_courtship_vpr6": sng_res,
        "part_d_on_t4_motion": on_res,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V3.10] DONE in {out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
