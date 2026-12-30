"""Volume 2 V2.3 (exp_v2_07): Embodied 6-Leg Locomotion & Closed-Loop AN Feedback.

Closes the FULL physical sensorimotor loop with ZERO CPG oscillators & ZERO if/else arbiters:
  Brain (oDN1 + CX PFL3->DNa02)
    -> VNC Motor Neurons (Job 52 disjoint T1/T2/T3 flex/ext, somaSide)
    -> Isolated MuJoCo 4.2 6-leg articulated body (.venv_v2, real gravity & Coulomb friction)
    -> Physical observables (CO pos/vel, CS tarsal load, HP coxa, tactile, DMetaN haltere, ADMN wing)
    -> MaleCNS vnc_sensory (Job 52 rootSide rosters)
    -> ascending_neuron (1,846) + sensory_ascending (533)
    -> Brain hubs (DNa01/02/03, oDN1, MDN, DNp09, DNp01/GF, aDN1/2, PFL3, EPG, LAL)

Compares 4 matched causal arms (n_eff=16 stochastic lanes per arm, 1,000 ms trial,
unilateral lateral slip/gust perturbation at t=400..600 ms):
  1. intact_closed_loop       : full body -> vnc_sensory -> AN/SA -> Brain loop
  2. an_silenced              : exact Job 52 ascending_neuron (1,846) silenced (local VNC reflexes intact)
  3. an_plus_sa_silenced      : ascending_neuron (1,846) + sensory_ascending (533) = 2,379 silenced
  4. proprio_open_loop        : deafferented (zero vnc_sensory feedback)
  5. sham_shuffled_feedback   : same sensory rate distribution shuffled across modalities/sides/time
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
from cx_utils import save_json_finite, von_mises_rates, welch_or_exact
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw
from v2.engine.embodied_fly_body import EmbodiedFlyBody, obs_to_sensory_rates_hz
from v2.engine.job52_rosters import LEGS, load_job52_embodied_rosters

OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_07_embodied_locomotion_an_feedback.json"

GE = 0.0053
GI = 0.0080
DUR_MS = 1000.0
FRAME_STEPS = 20  # 2.0 ms physics step (dt=0.1 ms)
ODN1_HZ = 120.0
SLIP_START_MS = 400.0
SLIP_END_MS = 600.0
SLIP_FY_BW = 0.55
SLIP_TAUZ_BW = 0.80


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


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
def _run_arm(
    arm_name: str,
    n: int,
    csrs: dict[str, Any],
    j52: dict[str, Any],
    cx_ang: dict[str, Any],
    dev: torch.device,
    n_flies: int = 16,
    seed: int = 2701,
) -> dict[str, Any]:
    B = n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    n_frames = int(round(DUR_MS / fms))

    if arm_name == "an_silenced":
        silence = j52["an_idx"]
    elif arm_name == "an_plus_sa_silenced":
        silence = np.unique(np.concatenate([j52["an_idx"], j52["sa_idx"]]))
    else:
        silence = None
    params = V2Params(mode="coba", g_unit_e=GE, g_unit_i=GI, tau_sfa_ms=120.0, delta_sfa_mv=0.5)
    sim = V2BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        epg_idx=cx_ang["epg_idx"],
        silence_idx=silence,
        device=dev, seed=seed,
    )

    # Fixed Brain drive: oDN1 (forward locomotion) + CX goal=0 deg
    epg_idx = cx_ang["epg_idx"]
    fc2_idx = cx_ang["fc2_idx"]
    odn1_idx = j52["hubs"]["oDN1_DNg97"]
    sens_idx = j52["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all = torch.tensor(np.concatenate([odn1_idx, epg_idx, fc2_idx, sens_idx]).astype(np.int64), dtype=torch.int64, device=dev)
    o_epg = len(odn1_idx)
    o_fc2 = o_epg + len(epg_idx)
    o_sens = o_fc2 + len(fc2_idx)
    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    goal_rates = von_mises_rates(fc2_rad, 0.0, 220.0, kappa=3.0).astype(np.float32)

    mn = j52["mn"]
    leg_flex_t = [torch.tensor(mn[f"{lg}_flex"], dtype=torch.int64, device=dev) for lg in LEGS]
    leg_ext_t = [torch.tensor(mn[f"{lg}_ext"], dtype=torch.int64, device=dev) for lg in LEGS]
    ttmn_t = torch.tensor(mn["TTMn"], dtype=torch.int64, device=dev)
    dlmn_t = torch.tensor(mn["DLMn_ab"], dtype=torch.int64, device=dev)
    an_t = torch.tensor(j52["an_idx"], dtype=torch.int64, device=dev)
    hub_t = {hk: torch.tensor(hv, dtype=torch.int64, device=dev) for hk, hv in j52["hubs"].items() if len(hv) > 0}
    hub_t["DNa02_L"] = torch.tensor(sorted(set(j52["hubs"]["DNa02"].tolist()) & set(cx_ang.get("dna02_l", j52["hubs"]["DNa02"].tolist()))), dtype=torch.int64, device=dev)

    # Track rates and kinematics across all 500 frames
    an_acc = np.zeros(B, dtype=np.float64)
    pop_acc = np.zeros(B, dtype=np.float64)
    hub_acc = {hk: np.zeros(B, dtype=np.float64) for hk in hub_t}
    flex_acc = np.zeros((B, 6), dtype=np.float64)
    ext_acc = np.zeros((B, 6), dtype=np.float64)

    com_x = np.zeros((n_frames, B), dtype=np.float32)
    com_y = np.zeros((n_frames, B), dtype=np.float32)
    com_z = np.zeros((n_frames, B), dtype=np.float32)
    roll_deg = np.zeros((n_frames, B), dtype=np.float32)
    pitch_deg = np.zeros((n_frames, B), dtype=np.float32)
    yaw_deg = np.zeros((n_frames, B), dtype=np.float32)
    upright = np.zeros((n_frames, B), dtype=np.float32)
    stance_bw = np.zeros((n_frames, B), dtype=np.float32)
    contact_frac = np.zeros((n_frames, B), dtype=np.float32)

    shuf_rng = np.random.default_rng(seed + 999)
    prev_obs = None
    cmds = np.zeros((B, 16), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)
    dur_s = DUR_MS * 1e-3
    frame_s = fms * 1e-3

    # Also measure sensory->AN response latency during slip onset (frames 200..230)
    an_pre_slip = np.zeros(B, dtype=np.float64)
    an_during_slip = np.zeros(B, dtype=np.float64)
    an_post_slip = np.zeros(B, dtype=np.float64)
    n_pre = n_dur = n_post = 0

    with EmbodiedFlyBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        obs = body.step(cmds, pert)
        prev_obs = obs

        for fi in range(n_frames):
            t_ms = fi * fms
            # Heading-locked EPG drive from physical MuJoCo yaw (zero proxy bridge!)
            cur_yaw_rad = prev_obs[:, 35].astype(np.float64)
            r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
            r_mat[:o_epg, :] = ODN1_HZ
            for lane in range(B):
                r_mat[o_epg:o_fc2, lane] = von_mises_rates(epg_rad, float(cur_yaw_rad[lane]), 80.0, kappa=3.0).astype(np.float32)
            r_mat[o_fc2:o_sens, :] = goal_rates[:, None]

            if arm_name != "proprio_open_loop":
                sr = obs_to_sensory_rates_hz(prev_obs)
                s_rates = _build_sensory_rates(sr, j52["poi_group_pos"], n_sens, B)
                if arm_name == "sham_shuffled_feedback":
                    # Preserve exact total sensory rate distribution per lane, destroy nerve/side/modality mapping
                    for lane in range(B):
                        s_rates[:, lane] = shuf_rng.permutation(s_rates[:, lane])
                r_mat[o_sens:, :] = s_rates

            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)

            f_flex = torch.zeros((B, 6), dtype=torch.float32, device=dev)
            f_ext = torch.zeros((B, 6), dtype=torch.float32, device=dev)
            f_ttmn = torch.zeros(B, dtype=torch.float32, device=dev)
            f_dlmn = torch.zeros(B, dtype=torch.float32, device=dev)
            f_an = torch.zeros(B, dtype=torch.float32, device=dev)
            f_pop = torch.zeros(B, dtype=torch.float32, device=dev)
            f_hub = {hk: torch.zeros(B, dtype=torch.float32, device=dev) for hk in hub_t}

            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                f_pop.add_(sf.mean(0))
                f_an.add_(sf.index_select(0, an_t).mean(0))
                f_ttmn.add_(sf.index_select(0, ttmn_t).mean(0))
                f_dlmn.add_(sf.index_select(0, dlmn_t).mean(0))
                for li in range(6):
                    f_flex[:, li].add_(sf.index_select(0, leg_flex_t[li]).mean(0))
                    f_ext[:, li].add_(sf.index_select(0, leg_ext_t[li]).mean(0))
                for hk, ht in hub_t.items():
                    f_hub[hk].add_(sf.index_select(0, ht).mean(0))

            # Convert frame spike counts -> Hz
            cmds[:, 0:6] = (f_flex / frame_s).cpu().numpy()
            cmds[:, 6:12] = (f_ext / frame_s).cpu().numpy()
            cmds[:, 12] = (f_ttmn / frame_s).cpu().numpy()
            cmds[:, 13] = (f_dlmn / frame_s).cpu().numpy()
            cmds[:, 14] = 0.0
            cmds[:, 15] = 0.0

            # Unilateral lateral slip perturbation during t = 400..600 ms
            pert.fill(0.0)
            if SLIP_START_MS <= t_ms < SLIP_END_MS:
                pert[:, 1] = SLIP_FY_BW
                pert[:, 3] = SLIP_TAUZ_BW

            obs = body.step(cmds, pert)
            prev_obs = obs

            com_x[fi] = obs[:, 30]
            com_y[fi] = obs[:, 31]
            com_z[fi] = obs[:, 32]
            roll_deg[fi] = np.degrees(obs[:, 33])
            pitch_deg[fi] = np.degrees(obs[:, 34])
            yaw_deg[fi] = np.degrees(obs[:, 35])
            upright[fi] = obs[:, 36]
            stance_bw[fi] = obs[:, 39]
            contact_frac[fi] = (obs[:, 12:18] > 0.02).mean(axis=1)

            an_hz = (f_an / frame_s).cpu().numpy().astype(np.float64)
            an_acc += an_hz
            pop_acc += (f_pop / frame_s).cpu().numpy().astype(np.float64)
            flex_acc += (f_flex / frame_s).cpu().numpy().astype(np.float64)
            ext_acc += (f_ext / frame_s).cpu().numpy().astype(np.float64)
            for hk in hub_t:
                hub_acc[hk] += (f_hub[hk] / frame_s).cpu().numpy().astype(np.float64)

            if t_ms < SLIP_START_MS:
                an_pre_slip += an_hz; n_pre += 1
            elif t_ms < SLIP_END_MS:
                an_during_slip += an_hz; n_dur += 1
            else:
                an_post_slip += an_hz; n_post += 1

    # Physical metrics per fly (n_eff = 16)
    disp_mm = np.hypot(com_x[-1] - com_x[0], com_y[-1] - com_y[0]).astype(np.float64)
    up_frac = upright.mean(axis=0).astype(np.float64)
    roll_rms = np.sqrt((roll_deg ** 2).mean(axis=0)).astype(np.float64)
    pitch_rms = np.sqrt((pitch_deg ** 2).mean(axis=0)).astype(np.float64)
    duty_cycle = contact_frac.mean(axis=0).astype(np.float64)
    # Slip heading error: |yaw| at end of slip (frame 299) vs end of trial (frame 499)
    end_slip_err = np.abs(_wrap_deg(yaw_deg[int(SLIP_END_MS / fms) - 1]))
    final_err = np.abs(_wrap_deg(yaw_deg[-1]))
    yaw_recovery_deg = (end_slip_err - final_err).astype(np.float64)

    an_mean = (an_acc / n_frames)
    pop_mean = (pop_acc / n_frames)
    hub_means = {hk: float((hv / n_frames).mean()) for hk, hv in hub_acc.items()}
    hub_trials = {hk: [float(x) for x in (hv / n_frames)] for hk, hv in hub_acc.items()}

    print(
        f"  [{arm_name:24s}] disp={disp_mm.mean():5.2f}mm (sd={disp_mm.std(ddof=1):.2f}) | up={up_frac.mean():.2f} "
        f"| roll_rms={roll_rms.mean():4.1f}deg | slip_rec={yaw_recovery_deg.mean():+5.1f}deg "
        f"| AN={an_mean.mean():5.2f}Hz (pre/dur/post={an_pre_slip.mean()/n_pre:.2f}/{an_during_slip.mean()/n_dur:.2f}/{an_post_slip.mean()/n_post:.2f}) "
        f"| pop={pop_mean.mean():.2f}Hz",
        flush=True,
    )
    del sim
    return {
        "arm": arm_name,
        "an_silenced_count": int(len(silence)) if silence is not None else 0,
        "kinematics": {
            "displacement_mm_mean": float(disp_mm.mean()), "displacement_mm_sd": float(disp_mm.std(ddof=1)), "displacement_mm_trials": [float(x) for x in disp_mm],
            "upright_frac_mean": float(up_frac.mean()), "upright_frac_sd": float(up_frac.std(ddof=1)), "upright_frac_trials": [float(x) for x in up_frac],
            "roll_rms_deg_mean": float(roll_rms.mean()), "roll_rms_deg_sd": float(roll_rms.std(ddof=1)), "roll_rms_deg_trials": [float(x) for x in roll_rms],
            "pitch_rms_deg_mean": float(pitch_rms.mean()), "pitch_rms_deg_sd": float(pitch_rms.std(ddof=1)), "pitch_rms_deg_trials": [float(x) for x in pitch_rms],
            "stance_duty_mean": float(duty_cycle.mean()), "stance_duty_sd": float(duty_cycle.std(ddof=1)),
            "end_slip_yaw_err_deg_mean": float(end_slip_err.mean()),
            "final_yaw_err_deg_mean": float(final_err.mean()),
            "yaw_recovery_deg_mean": float(yaw_recovery_deg.mean()), "yaw_recovery_deg_sd": float(yaw_recovery_deg.std(ddof=1)), "yaw_recovery_deg_trials": [float(x) for x in yaw_recovery_deg],
        },
        "neural": {
            "pop_hz_mean": float(pop_mean.mean()), "pop_hz_sd": float(pop_mean.std(ddof=1)),
            "AN_hz_mean": float(an_mean.mean()), "AN_hz_sd": float(an_mean.std(ddof=1)), "AN_hz_trials": [float(x) for x in an_mean],
            "AN_pre_slip_hz": float(an_pre_slip.mean() / n_pre),
            "AN_during_slip_hz": float(an_during_slip.mean() / n_dur),
            "AN_post_slip_hz": float(an_post_slip.mean() / n_post),
            "leg_flex_hz_mean": [float(x) for x in (flex_acc / n_frames).mean(axis=0)],
            "leg_ext_hz_mean": [float(x) for x in (ext_acc / n_frames).mean(axis=0)],
            "brain_hub_hz_mean": hub_means,
            "brain_hub_hz_trials": hub_trials,
        },
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[V2.07] Loading MaleCNS v1.0 min_w=1 + Job 52 embodied rosters (COBA ge={GE}, gi={GI})...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    cx_ang = mcl.load_malecns_cx_ring_angles(raw["id_to_idx"])
    j52 = load_job52_embodied_rosters(raw["id_to_idx"])
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    n = int(raw["n_neurons"])

    arm_names = ["intact_closed_loop", "an_silenced", "an_plus_sa_silenced", "proprio_open_loop", "sham_shuffled_feedback"]
    arms = {
        name: _run_arm(name, n, csrs, j52, cx_ang, dev, n_flies=16, seed=2701 + i)
        for i, name in enumerate(arm_names)
    }

    intact = arms["intact_closed_loop"]
    stats: dict[str, Any] = {}
    for ctrl in ("an_silenced", "an_plus_sa_silenced", "proprio_open_loop", "sham_shuffled_feedback"):
        stats[f"disp_intact_vs_{ctrl}"] = welch_or_exact(intact["kinematics"]["displacement_mm_trials"], arms[ctrl]["kinematics"]["displacement_mm_trials"])
        stats[f"yaw_rec_intact_vs_{ctrl}"] = welch_or_exact(intact["kinematics"]["yaw_recovery_deg_trials"], arms[ctrl]["kinematics"]["yaw_recovery_deg_trials"])
        stats[f"roll_rms_intact_vs_{ctrl}"] = welch_or_exact(intact["kinematics"]["roll_rms_deg_trials"], arms[ctrl]["kinematics"]["roll_rms_deg_trials"])
        for hk in ("DNa02", "oDN1_DNg97", "MDN", "DNp09", "LAL"):
            if hk in intact["neural"]["brain_hub_hz_trials"]:
                stats[f"hub_{hk}_intact_vs_{ctrl}"] = welch_or_exact(
                    intact["neural"]["brain_hub_hz_trials"][hk],
                    arms[ctrl]["neural"]["brain_hub_hz_trials"][hk],
                )

    out = {
        "schema_version": "exp_v2_07_v1",
        "dataset": "malecns_v1.0_traced_only",
        "physics_backend": "mujoco_4_2_isolated_venv_v2",
        "roster_meta": j52["meta"],
        "params": {
            "g_unit_e": GE, "g_unit_i": GI, "DUR_MS": DUR_MS, "FRAME_STEPS": FRAME_STEPS,
            "ODN1_HZ": ODN1_HZ, "SLIP_START_MS": SLIP_START_MS, "SLIP_END_MS": SLIP_END_MS,
            "SLIP_FY_BW": SLIP_FY_BW, "SLIP_TAUZ_BW": SLIP_TAUZ_BW,
        },
        "arms": arms,
        "stats": stats,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.07] DONE | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
