"""Volume 4 Follow-Up (V4.11c): Pitch-Dark `PEN_a` L/R Angular-Velocity Turn Tracking.

Tests whether the intact `MaleCNS v1.0` compass circuit (`V4.11b` winner:
`ei_m0.033_d7g0_s25`, zero `Delta7` silencing, zero per-edge weight edits, zero engine
edits) actually **rotates** its heading bump CW vs CCW in pitch darkness when driven by
push-pull `PEN_a_L` vs `PEN_a_R` angular-velocity modulation (modeling `GLNO`/`LNO`
push-pull subthreshold inputs).

Measured `MaleCNS v1.0` 2-hop `EPG -> PEN_a -> EPG` angular shifts:
  - `PEN_a_L (n = 10)`: `+5.77 deg` (10/10 positive; sum_in=3,108, sum_out=7,368)
  - `PEN_a_R (n = 10)`: `-6.23 deg` (9/10 negative;  sum_in=2,992, sum_out=7,030)

Mechanism: uses the existing `graded_ext_idx` / `graded_ext_mv` path (`graded_ext_g = 0.0`)
on `V4GradedBiophysicalSimulator`, adding `+delta_mv` to one `PEN_a` hemisphere and
`-delta_mv` to the other during `400-1,100 ms` in pitch darkness (`bg = 1.0 Hz`).

Batch `B = 96` (3 conditions x 32 lanes = 8 headings 0..315 deg x 4 reps):
  - `Turn_Pos`: `+delta_mv` on `pena_pos_idx`, `-delta_mv` on `pena_neg_idx`
  - `Static`:   `0.0 mV` on both
  - `Turn_Neg`: `-delta_mv` on `pena_pos_idx`, `+delta_mv` on `pena_neg_idx`

Strictly `@torch.no_grad()`, zero backprop, zero per-edge edits, `zero_refractory_on_active=False`,
`silence_idx=None`, plus Stage B causal shuffled-LR control (`abl_pena_shuffled_lr`).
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
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import circular_diff, decode_population_heading, save_json_finite, von_mises_rates, welch_or_exact
from exp_v4_14_v45c_compass_and_t4_flicker import DARK_BG_HZ, GE, GI, JOB48_JSON
from exp_v4_23b_dark_compass_ei_homeostasis import STARTS, _scale_epg_ei_receptor_homeostasis
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v4.engine.v4_graded_sim import V4GradedBiophysicalSimulator, V4GradedParams, verify_v42_parity

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_24_dark_compass_pena_turn.json"


@torch.no_grad()
def _run_turn_arm(
    label: str,
    delta_mv: float,
    pena_pos_idx: np.ndarray,
    pena_neg_idx: np.ndarray,
    pena_L_idx: np.ndarray,
    pena_R_idx: np.ndarray,
    n: int,
    csrs_ei: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    peg_idx: np.ndarray,
    pena_idx: np.ndarray,
    dev: torch.device,
    reps: int = 4,
    seed: int = 24001,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_cond = len(STARTS) * reps  # 32 lanes per condition
    B = n_cond * 3               # 96 total lanes: Pos | Static | Neg
    epg_idx = cx_ang["epg_idx"]
    epg_rad = np.deg2rad(np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    pena_L_t = torch.tensor(pena_L_idx, dtype=torch.int64, device=dev)
    pena_R_t = torch.tensor(pena_R_idx, dtype=torch.int64, device=dev)
    tonic_ring = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx])).astype(np.int64)

    # Exact V4.11b winner params (intact brain, spiking-only Delta7, NMDA 150 ms)
    params = V4GradedParams(
        mode="coba",
        g_unit_e=GE,
        g_unit_i=GI,
        g_unit_slow=GE * 0.033,
        tau_slow=150.0,
        graded_gain_hz=0.0,
        delta_sfa_mv=0.25,
        g_tonic_e=0.02,
        graded_mode="sigmoid",
        graded_v_half_mv=-50.5,
        graded_k_mv=1.5,
        preserve_g_slow_on_spike=True,
        graded_ext_g=0.0,
    )
    sim = V4GradedBiophysicalSimulator(
        n,
        B,
        params,
        W_exc=csrs_ei["W_exc"],
        W_inh=csrs_ei["W_inh"],
        W_slow=csrs_ei["W_slow"],
        epg_idx=epg_idx,
        graded_groups=[(d7_idx, -50.5, 1.5, 0.0, "sigmoid")],
        tonic_idx=tonic_ring,
        silence_idx=None,
        device=dev,
        seed=seed,
    )

    # Identical visual heading cues across all 3 conditions (0..31, 32..63, 64..95)
    cue_deg = np.array([h for h in STARTS for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for c in range(3):
        off = c * n_cond
        for i in range(n_cond):
            r_cue[:, off + i] = von_mises_rates(
                epg_rad, math.radians(cue_deg[i]), 80.0, kappa=3.0
            ).astype(np.float32)

    pi_cue, pp_cue = sim.configure_poisson_inputs(
        epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=False
    )
    r_bg = torch.full((len(epg_idx), B), DARK_BG_HZ, dtype=torch.float32, device=dev)
    pi_bg, pp_bg = sim.configure_poisson_inputs(epg_t, r_bg, zero_refractory_on_active=False)

    # Push-pull graded subthreshold angular-velocity drive on PEN_a
    pena_lr_idx = np.concatenate([pena_pos_idx, pena_neg_idx]).astype(np.int64)
    n_pos = len(pena_pos_idx)
    pena_lr_t = torch.tensor(pena_lr_idx, dtype=torch.int64, device=dev)
    turn_mv_np = np.zeros((len(pena_lr_idx), B), dtype=np.float32)
    # Turn_Pos (0..31): +delta_mv on pos, -delta_mv on neg
    turn_mv_np[:n_pos, :n_cond] = float(delta_mv)
    turn_mv_np[n_pos:, :n_cond] = -float(delta_mv)
    # Static (32..63): 0.0 mV
    # Turn_Neg (64..95): -delta_mv on pos, +delta_mv on neg
    turn_mv_np[:n_pos, 2 * n_cond :] = -float(delta_mv)
    turn_mv_np[n_pos:, 2 * n_cond :] = float(delta_mv)
    turn_mv_t = torch.from_numpy(turn_mv_np).to(dev)

    dt = params.dt
    st_cue = int(round(200.0 / dt))      # 0..200 ms: visual cue
    st_pre0 = int(round(250.0 / dt))     # 250..400 ms: pre-turn baseline
    st_bin0 = int(round(300.0 / dt))     # 300..1,400 ms: 11 bins x 100 ms
    st_bin_w = int(round(100.0 / dt))    # 1,000 steps / bin
    st_turn0 = int(round(400.0 / dt))    # 400..1,100 ms: turn drive ON
    st_turn1 = int(round(1100.0 / dt))   # 1,100..1,400 ms: post-turn hold
    st_tot = int(round(1400.0 / dt))     # 14,000 steps
    n_bins = 11

    c_pre = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_post = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_bins = torch.zeros((n_bins, len(epg_idx), B), dtype=torch.float32, device=dev)
    c_pena_L_turn = torch.zeros(B, dtype=torch.float32, device=dev)
    c_pena_R_turn = torch.zeros(B, dtype=torch.float32, device=dev)
    c_pena_L_pre = torch.zeros(B, dtype=torch.float32, device=dev)
    c_pena_R_pre = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_post = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_turn = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        if st < st_cue:
            spk = sim.step(pi_cue, pp_cue)
        elif st_turn0 <= st < st_turn1:
            spk = sim.step(pi_bg, pp_bg, graded_ext_idx=pena_lr_t, graded_ext_mv=turn_mv_t)
        else:
            spk = sim.step(pi_bg, pp_bg)

        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st_pre0 <= st < st_turn0:
            c_pre.add_(sf_epg)
            c_pena_L_pre.add_(spk.index_select(0, pena_L_t).to(torch.float32).mean(0))
            c_pena_R_pre.add_(spk.index_select(0, pena_R_t).to(torch.float32).mean(0))
        elif st_turn0 <= st < st_turn1:
            c_pena_L_turn.add_(spk.index_select(0, pena_L_t).to(torch.float32).mean(0))
            c_pena_R_turn.add_(spk.index_select(0, pena_R_t).to(torch.float32).mean(0))
            pop_turn.add_(spk.to(torch.float32).mean(0))
        elif st >= st_turn1:
            c_post.add_(sf_epg)
            pop_post.add_(spk.to(torch.float32).mean(0))

        if st >= st_bin0:
            b = (st - st_bin0) // st_bin_w
            if 0 <= b < n_bins:
                c_bins[b].add_(sf_epg)

    r_pre = (c_pre / 0.150).cpu().numpy()
    r_post = (c_post / 0.300).cpu().numpy()
    r_bins = (c_bins / 0.100).cpu().numpy()
    pena_L_pre_hz = (c_pena_L_pre / 0.150).cpu().numpy()
    pena_R_pre_hz = (c_pena_R_pre / 0.150).cpu().numpy()
    pena_L_turn_hz = (c_pena_L_turn / 0.700).cpu().numpy()
    pena_R_turn_hz = (c_pena_R_turn / 0.700).cpu().numpy()
    pop_turn_hz = (pop_turn / 0.700).cpu().numpy()
    pop_post_hz = (pop_post / 0.300).cpu().numpy()

    th_pre, R_pre = decode_population_heading(r_pre, epg_rad)
    th_post, R_post = decode_population_heading(r_post, epg_rad)
    th_bins = np.zeros((n_bins, B), dtype=np.float64)
    R_bins = np.zeros((n_bins, B), dtype=np.float64)
    for b in range(n_bins):
        tb, Rb = decode_population_heading(r_bins[b], epg_rad)
        th_bins[b] = tb
        R_bins[b] = Rb

    dtheta_direct = np.zeros(B, dtype=np.float64)
    dtheta_unwrapped = np.zeros(B, dtype=np.float64)
    vel_turn_dps = np.zeros(B, dtype=np.float64)
    valid_bins_cnt = np.zeros(B, dtype=np.int32)

    for lane in range(B):
        if R_pre[lane] > 0.0 and R_post[lane] > 0.0 and math.isfinite(th_pre[lane]) and math.isfinite(th_post[lane]):
            dtheta_direct[lane] = math.degrees(float(circular_diff(float(th_post[lane]), float(th_pre[lane]))))

        # Unwrapped trajectory across 100 ms bins (b=0 is 300-400 ms, b=7 is 1000-1100 ms, b=10 is 1300-1400 ms)
        acc = 0.0
        acc_turn = 0.0
        prev_th: float | None = None
        v_cnt = 0
        for b in range(n_bins):
            if R_bins[b, lane] > 0.25 and math.isfinite(th_bins[b, lane]):
                v_cnt += 1
                cur = float(th_bins[b, lane])
                if prev_th is not None:
                    step_d = math.degrees(float(circular_diff(cur, prev_th)))
                    acc += step_d
                    if b <= 7:
                        acc_turn += step_d
                prev_th = cur
        dtheta_unwrapped[lane] = acc
        vel_turn_dps[lane] = acc_turn / 0.700
        valid_bins_cnt[lane] = v_cnt

    cond_names = ("Turn_Pos", "Static", "Turn_Neg")
    conds: dict[str, Any] = {}
    for ci, cname in enumerate(cond_names):
        s, e = ci * n_cond, (ci + 1) * n_cond
        per_w: dict[str, Any] = {}
        for wi, hd in enumerate(STARTS):
            j0, j1 = s + wi * reps, s + (wi + 1) * reps
            per_w[f"{int(hd)}"] = {
                "dtheta_unwrapped_deg": round(float(np.mean(dtheta_unwrapped[j0:j1])), 2),
                "dtheta_direct_deg": round(float(np.mean(dtheta_direct[j0:j1])), 2),
                "vel_dps": round(float(np.mean(vel_turn_dps[j0:j1])), 2),
                "R_post": round(float(np.mean(R_post[j0:j1])), 4),
            }
        # Mean unwrapped trajectory curve across all 32 lanes (relative to b=0)
        traj_deg = [0.0]
        cum = 0.0
        for b in range(1, n_bins):
            diffs_b = []
            for lane in range(s, e):
                if R_bins[b - 1, lane] > 0.25 and R_bins[b, lane] > 0.25 and math.isfinite(th_bins[b - 1, lane]) and math.isfinite(th_bins[b, lane]):
                    diffs_b.append(math.degrees(float(circular_diff(float(th_bins[b, lane]), float(th_bins[b - 1, lane])))))
            cum += float(np.mean(diffs_b)) if diffs_b else 0.0
            traj_deg.append(round(cum, 2))

        conds[cname] = {
            "R_pre_mean": round(float(np.mean(R_pre[s:e])), 4),
            "R_post_mean": round(float(np.mean(R_post[s:e])), 4),
            "epg_pre_hz": round(float(r_pre[:, s:e].mean()), 3),
            "epg_post_hz": round(float(r_post[:, s:e].mean()), 3),
            "pena_L_pre_hz": round(float(pena_L_pre_hz[s:e].mean()), 3),
            "pena_R_pre_hz": round(float(pena_R_pre_hz[s:e].mean()), 3),
            "pena_L_turn_hz": round(float(pena_L_turn_hz[s:e].mean()), 3),
            "pena_R_turn_hz": round(float(pena_R_turn_hz[s:e].mean()), 3),
            "pop_turn_hz": round(float(pop_turn_hz[s:e].mean()), 3),
            "pop_post_hz": round(float(pop_post_hz[s:e].mean()), 3),
            "valid_bins_mean": round(float(valid_bins_cnt[s:e].mean()), 2),
            "dtheta_direct_mean": round(float(np.mean(dtheta_direct[s:e])), 2),
            "dtheta_direct_sd": round(float(np.std(dtheta_direct[s:e], ddof=1)), 2),
            "dtheta_direct_trials": [round(float(x), 4) for x in dtheta_direct[s:e]],
            "dtheta_unwrapped_mean": round(float(np.mean(dtheta_unwrapped[s:e])), 2),
            "dtheta_unwrapped_sd": round(float(np.std(dtheta_unwrapped[s:e], ddof=1)), 2),
            "dtheta_unwrapped_trials": [round(float(x), 4) for x in dtheta_unwrapped[s:e]],
            "vel_turn_dps_mean": round(float(np.mean(vel_turn_dps[s:e])), 2),
            "vel_turn_dps_sd": round(float(np.std(vel_turn_dps[s:e], ddof=1)), 2),
            "traj_100ms_deg": traj_deg,
            "per_wedge": per_w,
        }

    st_u = {
        "pos_vs_neg": welch_or_exact(conds["Turn_Pos"]["dtheta_unwrapped_trials"], conds["Turn_Neg"]["dtheta_unwrapped_trials"]),
        "pos_vs_static": welch_or_exact(conds["Turn_Pos"]["dtheta_unwrapped_trials"], conds["Static"]["dtheta_unwrapped_trials"]),
        "neg_vs_static": welch_or_exact(conds["Turn_Neg"]["dtheta_unwrapped_trials"], conds["Static"]["dtheta_unwrapped_trials"]),
    }
    st_d = {
        "pos_vs_neg": welch_or_exact(conds["Turn_Pos"]["dtheta_direct_trials"], conds["Turn_Neg"]["dtheta_direct_trials"]),
        "pos_vs_static": welch_or_exact(conds["Turn_Pos"]["dtheta_direct_trials"], conds["Static"]["dtheta_direct_trials"]),
        "neg_vs_static": welch_or_exact(conds["Turn_Neg"]["dtheta_direct_trials"], conds["Static"]["dtheta_direct_trials"]),
    }

    min_R_post = min(conds[c]["R_post_mean"] for c in cond_names)
    max_pop_post = max(conds[c]["pop_post_hz"] for c in cond_names)
    max_pop_turn = max(conds[c]["pop_turn_hz"] for c in cond_names)
    pass_gate = bool(
        st_u["pos_vs_neg"]["diff"] > 0.0
        and st_u["pos_vs_neg"]["p"] < 0.001
        and st_u["pos_vs_static"]["diff"] > 0.0
        and st_u["pos_vs_static"]["p"] < 0.05
        and st_u["neg_vs_static"]["diff"] < 0.0
        and st_u["neg_vs_static"]["p"] < 0.05
        and min_R_post > 0.40
        and max_pop_post < 10.0
        and max_pop_turn < 10.0
    )

    print(
        f"  [{label:22s}] Pos={conds['Turn_Pos']['dtheta_unwrapped_mean']:+6.1f}° ({conds['Turn_Pos']['vel_turn_dps_mean']:+5.1f}°/s, R={conds['Turn_Pos']['R_post_mean']:.2f}) "
        f"| Stat={conds['Static']['dtheta_unwrapped_mean']:+6.1f}° (R={conds['Static']['R_post_mean']:.2f}) "
        f"| Neg={conds['Turn_Neg']['dtheta_unwrapped_mean']:+6.1f}° ({conds['Turn_Neg']['vel_turn_dps_mean']:+5.1f}°/s, R={conds['Turn_Neg']['R_post_mean']:.2f}) "
        f"| P-N={st_u['pos_vs_neg']['diff']:+6.1f}° p={st_u['pos_vs_neg']['p']:.2e} "
        f"| PEN_pos L/R={conds['Turn_Pos']['pena_L_turn_hz']:.1f}/{conds['Turn_Pos']['pena_R_turn_hz']:.1f}Hz "
        f"pop={max_pop_turn:.2f}/{max_pop_post:.2f} PASS={pass_gate} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "delta_mv": float(delta_mv),
        "conditions": conds,
        "stats_unwrapped": st_u,
        "stats_direct": st_d,
        "min_R_post": round(min_R_post, 4),
        "max_pop_turn": round(max_pop_turn, 3),
        "max_pop_post": round(max_pop_post, 3),
        "pass_gate": pass_gate,
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.24 V4.11c] Loading MaleCNS v1.0 min_w=1 for Pitch-Dark PEN_a L/R Turn Tracking...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id2i = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    ns = raw["node_side"].astype(str)

    cx_ang = mcl.load_malecns_cx_ring_angles(id2i)
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)
    pena_L_idx = pena_idx[ns[pena_idx] == "L"].astype(np.int64)
    pena_R_idx = pena_idx[ns[pena_idx] == "R"].astype(np.int64)
    assert len(pena_L_idx) == 10 and len(pena_R_idx) == 10, f"Unexpected PEN_a L/R counts: {len(pena_L_idx)}, {len(pena_R_idx)}"
    peg_idx = np.where(nt == "PEG")[0].astype(np.int64)
    er_idx = np.where(np.char.startswith(nt, "ER"))[0].astype(np.int64)
    epg_idx = cx_ang["epg_idx"]
    epg_theta_deg = np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64)
    ring_pre = np.unique(np.concatenate([epg_idx, peg_idx, pena_idx])).astype(np.int64)

    # 1. Startup default parity gate
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    poi_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    parity = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], d7_idx, epg_t, poi_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    if parity["mismatches"] != 0 or parity["mismatches_mixed"] != 0:
        raise RuntimeError(f"Parity check failed: {parity}")
    del csrs
    torch.cuda.empty_cache()

    # 2. Exact V4.11b E+I receptor-class homeostasis connectome
    raw_ei, ei_meta = _scale_epg_ei_receptor_homeostasis(
        raw, epg_idx, peg_idx, pena_idx, er_idx, d7_idx, epg_theta_deg,
        alpha=1.0, lo=0.5, hi=2.0, include_inh_homeostasis=True,
    )
    csrs_ei = build_v2_csrs_from_raw(
        raw_ei, w_syn=0.275, device=dev,
        split_slow_pre_idx=ring_pre, split_slow_post_idx=epg_idx,
    )
    del raw_ei

    # 3. Stage A: 3 push-pull amplitudes on intact PEN_a_L (+5.77°) vs PEN_a_R (-6.23°)
    print("\n[V4.24 Stage A] Sweeping 3 push-pull PEN_a L/R amplitudes (B=96, 1,400 ms, intact brain)...", flush=True)
    stage_a: dict[str, Any] = {}
    for i, dmv in enumerate((3.5, 5.5, 8.0)):
        lbl = f"pushpull_{dmv:.1f}mV"
        stage_a[lbl] = _run_turn_arm(
            lbl, dmv, pena_L_idx, pena_R_idx, pena_L_idx, pena_R_idx,
            n, csrs_ei, cx_ang, d7_idx, peg_idx, pena_idx, dev,
            reps=4, seed=24001 + i,
        )

    def _rank(r: dict[str, Any]):
        coh_bnd = 1 if (r["min_R_post"] > 0.40 and r["max_pop_post"] < 10.0 and r["max_pop_turn"] < 10.0) else 0
        return (
            1 if r["pass_gate"] else 0,
            coh_bnd,
            abs(r["stats_unwrapped"]["pos_vs_neg"]["diff"]),
            -r["stats_unwrapped"]["pos_vs_neg"]["p"],
        )

    best_lbl = max(stage_a.keys(), key=lambda k: _rank(stage_a[k]))
    be = stage_a[best_lbl]
    best_dmv = float(be["delta_mv"])
    print(f"\n[V4.24 Stage A Winner] `{best_lbl}` (delta_mv={best_dmv} mV)", flush=True)

    # 4. Stage B: Causal shuffled-LR control (balanced 5L+5R random split)
    rng = np.random.default_rng(24999)
    pL = rng.permutation(pena_L_idx)
    pR = rng.permutation(pena_R_idx)
    shuf_pos = np.concatenate([pL[:5], pR[:5]]).astype(np.int64)
    shuf_neg = np.concatenate([pL[5:], pR[5:]]).astype(np.int64)
    print(f"\n[V4.24 Stage B] Causal ablation `abl_pena_shuffled_lr` (5L+5R balanced split, {best_dmv} mV)...", flush=True)
    shuf = _run_turn_arm(
        "abl_pena_shuffled_lr", best_dmv, shuf_pos, shuf_neg, pena_L_idx, pena_R_idx,
        n, csrs_ei, cx_ang, d7_idx, peg_idx, pena_idx, dev,
        reps=4, seed=24101,
    )

    del csrs_ei
    torch.cuda.empty_cache()

    any_pass = bool(any(r["pass_gate"] for r in stage_a.values()))
    shuf_collapsed = bool(abs(shuf["stats_unwrapped"]["pos_vs_neg"]["diff"]) < 0.35 * abs(be["stats_unwrapped"]["pos_vs_neg"]["diff"]) or shuf["stats_unwrapped"]["pos_vs_neg"]["p"] > 0.05)
    pn_u = be["stats_unwrapped"]["pos_vs_neg"]
    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0 and parity["mismatches_mixed"] == 0),
        "PENA_TURN_TRACKING_PASS": bool(any_pass and shuf_collapsed),
        "STATUS": "PASS" if (any_pass and shuf_collapsed) else ("PARTIAL" if (pn_u["diff"] > 0.0 and pn_u["p"] < 0.05) else "NO_GO"),
        "BEST_ARM": best_lbl,
        "BEST_DELTA_MV": best_dmv,
        "POS_DTHETA_DEG": float(be["conditions"]["Turn_Pos"]["dtheta_unwrapped_mean"]),
        "STATIC_DTHETA_DEG": float(be["conditions"]["Static"]["dtheta_unwrapped_mean"]),
        "NEG_DTHETA_DEG": float(be["conditions"]["Turn_Neg"]["dtheta_unwrapped_mean"]),
        "POS_VEL_DPS": float(be["conditions"]["Turn_Pos"]["vel_turn_dps_mean"]),
        "NEG_VEL_DPS": float(be["conditions"]["Turn_Neg"]["vel_turn_dps_mean"]),
        "POS_VS_NEG_DIFF_DEG": float(pn_u["diff"]),
        "POS_VS_NEG_P": float(pn_u["p"]),
        "MIN_R_POST": float(be["min_R_post"]),
        "MAX_POP_TURN": float(be["max_pop_turn"]),
        "SHUF_POS_VS_NEG_DIFF_DEG": float(shuf["stats_unwrapped"]["pos_vs_neg"]["diff"]),
        "SHUF_POS_VS_NEG_P": float(shuf["stats_unwrapped"]["pos_vs_neg"]["p"]),
        "SHUF_COLLAPSED": shuf_collapsed,
    }

    save_json_finite(
        {
            "experiment": "exp_v4_24_dark_compass_pena_turn",
            "milestone": "V4.11c",
            "dataset": "malecns_v1.0_traced_only",
            "parity_check": parity,
            "pena_anatomy": {
                "n_L": 10,
                "n_R": 10,
                "two_hop_shift_L_deg": 5.77,
                "two_hop_shift_R_deg": -6.23,
            },
            "ei_homeostasis_pools": ei_meta["epg_pools"],
            "stage_a_pushpull_sweep": stage_a,
            "stage_b_ablations": {"abl_pena_shuffled_lr": shuf},
            "verdict": verdict,
            "total_runtime_sec": round(time.perf_counter() - t0, 2),
        },
        OUT_JSON,
    )
    print(f"\n[V4.24] VERDICT={verdict} | total={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
