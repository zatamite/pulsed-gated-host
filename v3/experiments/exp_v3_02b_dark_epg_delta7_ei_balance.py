"""Volume 3 Mini-Probe 2 (exp_v3_02b): Dark EPG Ring Persistence — Delta7 Gain & E/I Balance Fix.

Directly fixes BOTH root causes identified by Mac Job 56 in exp_v3_02 Part B:
  1. Explicitly sets `Delta7` `graded_gain_hz` in {500.0, 1000.0} (instead of silent 150 Hz default,
     which left slow `PEN_a -> EPG` ~6.31x over-excited relative to `Delta7` inhibition).
  2. Sweeps strictly sub-threshold `g_tonic_e` in {0.08, 0.11, 0.14, 0.155} (< g_crit=0.1556).
  3. Eliminates `NoCue` zero-variance pseudoreplication (`sd=0.0`) by giving ALL 64 lanes
     (32 Cue + 32 NoCue) tiny matched spontaneous Poisson background kicks (`bg_hz = 1.0 Hz`
     onto `EPG` during darkness -> true independent `n_eff = 32` on both Cue & NoCue).
  4. Tests `tau_slow = 30 ms` and `PEN_b`-silenced ablation at the best `(graded_gain_hz, g_tonic_e)`.

Strict pass target: persistent_lanes > 16/32, R_late > 0.40, err_late < 35 deg,
Cue R_late > NoCue R_late (p < 0.001), pop < 10 Hz.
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
from cx_utils import circular_diff, decode_population_heading, save_json_finite, von_mises_rates, welch_or_exact
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_02b_dark_epg_delta7_ei_balance.json"

GE = 0.0053
GI = 0.0080
DARK_BG_HZ = 1.0  # tiny matched noise onto EPG across ALL 64 lanes -> breaks NoCue determinism (n_eff=32)


@torch.no_grad()
def _run_epg_arm(
    label: str,
    d7_gain_hz: float,
    g_tonic: float,
    tau_slow_ms: float,
    silence_idx: np.ndarray | None,
    n: int,
    csrs_slow: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    pena_idx: np.ndarray,
    dev: torch.device,
    reps: int = 4,
    seed: int = 3701,
) -> dict[str, Any]:
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    n_cue = len(starts) * reps  # 32 Cue
    B = n_cue * 2               # 32 Cue + 32 NoCue
    epg_idx = cx_ang["epg_idx"]
    epg_rad = np.deg2rad(np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64))
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=dev)
    tonic_epg_pena = np.unique(np.concatenate([epg_idx, pena_idx])).astype(np.int64)

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI, g_unit_slow=GE,
        tau_slow=tau_slow_ms, graded_gain_hz=d7_gain_hz,
        delta_sfa_mv=0.5, g_tonic_e=g_tonic,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs_slow["W_exc"], W_inh=csrs_slow["W_inh"], W_slow=csrs_slow["W_slow"],
        epg_idx=epg_idx,
        graded_idx=d7_idx,
        tonic_idx=tonic_epg_pena if g_tonic > 0.0 else None,
        silence_idx=silence_idx,
        device=dev, seed=seed,
    )

    cue_deg = np.array([h for h in starts for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(n_cue):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)
    pi_cue, pp_cue = sim.configure_poisson_inputs(epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=True)
    # Matched dark background kicks across ALL 64 lanes (gives true n_eff=32 on NoCue)
    r_bg = torch.full((len(epg_idx), B), DARK_BG_HZ, dtype=torch.float32, device=dev)
    pi_bg, pp_bg = sim.configure_poisson_inputs(epg_t, r_bg, zero_refractory_on_active=False)

    dt = params.dt
    st_cue = int(round(200.0 / dt))
    st_late_0 = int(round(700.0 / dt))
    st_tot = int(round(1200.0 / dt))

    c_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_pena = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    d7_v_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        spk = sim.step(pi_cue, pp_cue) if st < st_cue else sim.step(pi_bg, pp_bg)
        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st < st_cue:
            c_cue.add_(sf_epg)
        elif st >= st_late_0:
            c_late.add_(sf_epg)
            c_pena.add_(spk.index_select(0, pena_t).to(torch.float32).mean(0))
            pop_acc.add_(spk.to(torch.float32).mean(0))
            d7_v_acc.add_(sim.v.index_select(0, d7_t).mean(0))

    r_c = (c_cue / 0.200).cpu().numpy()
    r_l = (c_late / 0.500).cpu().numpy()
    pena_hz = (c_pena / 0.500).cpu().numpy()
    pop_hz = (pop_acc / 0.500).cpu().numpy()
    d7_v_mv = (d7_v_acc / (st_tot - st_late_0)).cpu().numpy()

    def _sum(b0: int, b1: int, is_cue: bool) -> dict[str, Any]:
        _, Rc = decode_population_heading(r_c[:, b0:b1], epg_rad)
        hl_rad, Rl = decode_population_heading(r_l[:, b0:b1], epg_rad)
        errs = []
        pers = 0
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
            "pena_late_hz": float(pena_hz[b0:b1].mean()),
            "d7_late_v_mv": float(d7_v_mv[b0:b1].mean()),
            "pop_late_hz": float(pop_hz[b0:b1].mean()),
            "R_cue_mean": float(np.mean(Rc)),
            "R_late_mean": float(np.mean(Rl)),
            "R_late_sd": float(np.std(Rl, ddof=1)),
            "R_late_trials": [float(x) for x in Rl],
            "err_late_deg_mean": float(np.mean(errs)) if errs else 180.0,
            "persistent_lanes": int(pers),
            "n_lanes": int(b1 - b0),
        }

    cue_s = _sum(0, n_cue, True)
    nocue_s = _sum(n_cue, B, False)
    st_r = welch_or_exact(cue_s["R_late_trials"], nocue_s["R_late_trials"])
    pass_gate = bool(
        cue_s["persistent_lanes"] > (n_cue // 2)
        and cue_s["R_late_mean"] > 0.40
        and cue_s["err_late_deg_mean"] < 35.0
        and st_r["diff"] > 0.0
        and st_r["p"] < 0.001
        and cue_s["pop_late_hz"] < 10.0
    )
    print(
        f"  [{label:26s}] cue={cue_s['epg_cue_hz']:4.1f}Hz(R={cue_s['R_cue_mean']:.3f}) "
        f"-> late={cue_s['epg_late_hz']:4.1f}Hz(R={cue_s['R_late_mean']:.3f}, err={cue_s['err_late_deg_mean']:5.1f}°, "
        f"pers={cue_s['persistent_lanes']:2d}/32) | NoCue R={nocue_s['R_late_mean']:.3f}(sd={nocue_s['R_late_sd']:.3f}) "
        f"| p={st_r['p']:.2e} | D7v={cue_s['d7_late_v_mv']:.1f}mV pop={cue_s['pop_late_hz']:.2f} | PASS={pass_gate}",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "delta7_graded_gain_hz": d7_gain_hz,
        "g_tonic_e": g_tonic,
        "tau_slow_ms": tau_slow_ms,
        "penb_silenced": silence_idx is not None,
        "cue": cue_s,
        "nocue": nocue_s,
        "R_late_cue_vs_nocue": st_r,
        "pass_gate": pass_gate,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.02b] Loading MaleCNS v1.0 min_w=1 + Job 48/55 CX rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)
    penb_r = j55["on_pathway_and_epg_rosters"]["rosters"]["PEN_b"]
    penb_idx = np.array(sorted({id_to_idx[int(b)] for b in (penb_r["L"] + penb_r["R"]) if int(b) in id_to_idx}), dtype=np.int64)

    csrs_slow = build_v2_csrs_from_raw(
        raw, w_syn=0.275, device=dev,
        split_slow_pre_idx=pena_idx, split_slow_post_idx=cx_ang["epg_idx"],
    )
    print(f"[V3.02b] EPG={len(cx_ang['epg_idx'])}, D7={len(d7_idx)}, PEN_a={len(pena_idx)}, PEN_b={len(penb_idx)} | bg={DARK_BG_HZ} Hz", flush=True)

    configs = [
        (500.0, 0.08, 100.0),
        (500.0, 0.11, 100.0),
        (500.0, 0.14, 100.0),
        (500.0, 0.155, 100.0),
        (1000.0, 0.11, 100.0),
        (1000.0, 0.14, 100.0),
        (1000.0, 0.155, 100.0),
    ]
    arms = [
        _run_epg_arm(f"d7_{int(dg)}_g{gt:.3f}_ts100", dg, gt, ts, None, n, csrs_slow, cx_ang, d7_idx, pena_idx, dev, seed=3701 + i)
        for i, (dg, gt, ts) in enumerate(configs)
    ]

    safe = [a for a in arms if a["cue"]["pop_late_hz"] < 10.0]
    best = max(safe or arms, key=lambda a: (a["cue"]["persistent_lanes"], a["cue"]["R_late_mean"] - a["nocue"]["R_late_mean"], -a["cue"]["err_late_deg_mean"]))
    bg_dg, bg_gt = best["delta7_graded_gain_hz"], best["g_tonic_e"]

    arms.append(_run_epg_arm(f"d7_{int(bg_dg)}_g{bg_gt:.3f}_ts30", bg_dg, bg_gt, 30.0, None, n, csrs_slow, cx_ang, d7_idx, pena_idx, dev, seed=3791))
    arms.append(_run_epg_arm(f"d7_{int(bg_dg)}_g{bg_gt:.3f}_noPENb", bg_dg, bg_gt, 100.0, penb_idx, n, csrs_slow, cx_ang, d7_idx, pena_idx, dev, seed=3792))

    any_pass = any(a["pass_gate"] for a in arms)
    out = {
        "schema_version": "exp_v3_02b_v1",
        "dataset": "malecns_v1.0_traced_only",
        "dark_bg_hz": DARK_BG_HZ,
        "rosters_meta": {"n_EPG": int(len(cx_ang["epg_idx"])), "n_D7": int(len(d7_idx)), "n_PEN_a": int(len(pena_idx)), "n_PEN_b": int(len(penb_idx))},
        "split_slow_meta": csrs_slow["meta"],
        "arms": arms,
        "best_grid_arm": best["label"],
        "summary": {
            "any_pass": any_pass,
            "passing_arms": [a["label"] for a in arms if a["pass_gate"]],
            "verdict": "PASS" if any_pass else "FAIL",
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.02b] VERDICT={out['summary']['verdict']} (passing={out['summary']['passing_arms']}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
