"""Volume 2 V2.2 (exp_v2_04b): Calibrated Lamina-Scale Graded L1/L2/L3 Optomotor.

Follow-up to exp_v2_04 (kept untouched as the honest 150 Hz sub-threshold baseline).
Matches Arc 5/5.5/8A physiological lamina vesicle-release scale (ZERO per-edge edits,
ZERO manual T4/T5 shunting hacks, ZERO DC subtraction):
  - L1_DRIVE = 990.0 Hz-eq (7.0 mV at graded_gain_hz=1000.0)
  - L2_DRIVE = 990.0 Hz-eq (7.0 mV at graded_gain_hz=1000.0)
  - L3_DRIVE = 1500.0 Hz-eq (10.5 mV at graded_gain_hz=1000.0)
  - SPEED_U = 2.0 Hz, FRAME_STEPS = 20 (2.0 ms frames), K_U = 1.5

MaleCNS v1.0 min_w=1 NT_HYGIENE, B=64 (CW, CCW, Flicker, Static_Dark x 16 flies, 1.0 s).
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
from v2.engine.optic_eye_map import (
    LaminaL1ONFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)

V200_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_00_parity_and_coba_bench.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_04b_graded_optomotor_cal.json"

K_U = 1.5
SPEED_U = 2.0
FRAME_STEPS = 20  # 2.0 ms per frame at dt=0.1 ms
L2_SPIKE_HZ = 990.0
L3_SPIKE_HZ = 1500.0
GRADED_GAIN_HZ = 1000.0
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5


def _dsi(pref: float, null: float) -> float:
    denom = abs(pref) + abs(null)
    return float((pref - null) / denom) if denom > 1e-6 else 0.0


@torch.no_grad()
def _run_arm(
    label: str,
    params: V2Params,
    use_graded: bool,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
) -> dict[str, Any]:
    conds = ["CW", "CCW", "Flicker", "Static_Dark"]
    B = len(conds) * n_reps
    l1L, u1L, _ = eye["l1_L"]
    l1R, u1R, _ = eye["l1_R"]
    l2L, u2L, _ = eye["l2_L"]
    l2R, u2R, _ = eye["l2_R"]
    l3L, u3L, _ = eye["l3_L"]
    l3R, u3R, _ = eye["l3_R"]

    if use_graded:
        ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
        graded_idx = ext_idx_np
    else:
        ext_idx_np = np.concatenate([l2L, l2R, l3L, l3R]).astype(np.int64)
        graded_idx = None
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        graded_idx=graded_idx,
        device=dev, seed=2402,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    f1L = [LaminaL1ONFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1ONFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms, tau_ms=45.0) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms, tau_ms=45.0) for _ in conds]

    n_steps = int(round(1000.0 / dt))
    start_st = int(round(150.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for c0_st in range(0, n_steps, FRAME_STEPS):
        t_s = ((c0_st + 0.5 * FRAME_STEPS) * dt) * 1e-3
        mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
        for ci, cond in enumerate(conds):
            b0, b1 = ci * n_reps, (ci + 1) * n_reps
            if cond == "CW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R - SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "CCW":
                d1L = (np.sin(2.0 * math.pi * (K_U * u1L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2L = (np.sin(2.0 * math.pi * (K_U * u2L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * u3L - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d1R = (np.sin(2.0 * math.pi * (K_U * u1R + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * u2R + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * u3R + SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "Flicker":
                val = 1.0 if (math.sin(2.0 * math.pi * SPEED_U * t_s) < -0.5) else 0.0
                d1L = np.full(len(l1L), val, dtype=np.float32)
                d2L = np.full(len(l2L), val, dtype=np.float32)
                d3L = np.full(len(l3L), val, dtype=np.float32)
                d1R = np.full(len(l1R), val, dtype=np.float32)
                d2R = np.full(len(l2R), val, dtype=np.float32)
                d3R = np.full(len(l3R), val, dtype=np.float32)
            else:
                d1L = np.zeros(len(l1L), dtype=np.float32)
                d2L = np.zeros(len(l2L), dtype=np.float32)
                d3L = np.zeros(len(l3L), dtype=np.float32)
                d1R = np.zeros(len(l1R), dtype=np.float32)
                d2R = np.zeros(len(l2R), dtype=np.float32)
                d3R = np.zeros(len(l3R), dtype=np.float32)
            r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
            r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
            if use_graded:
                r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
                col = np.concatenate([
                    r1L * L1_DEPOL_MV, r1R * L1_DEPOL_MV,
                    r2L * L2_DEPOL_MV, r2R * L2_DEPOL_MV,
                    r3L * L3_DEPOL_MV, r3R * L3_DEPOL_MV,
                ], axis=0)
            else:
                col = np.concatenate([
                    r2L * L2_SPIKE_HZ, r2R * L2_SPIKE_HZ,
                    r3L * L3_SPIKE_HZ, r3R * L3_SPIKE_HZ,
                ], axis=0)
            mat[:, b0:b1] = col[:, None]

        ten = torch.from_numpy(mat).to(dev)
        if use_graded:
            pi, pp = None, None
            g_idx, g_mv = ext_t, ten
        else:
            pi, pp = sim.configure_poisson_inputs(ext_t, ten, zero_refractory_on_active=True)
            g_idx, g_mv = None, None

        for st in range(c0_st, min(c0_st + FRAME_STEPS, n_steps)):
            spk = sim.step(pi, pp, graded_ext_idx=g_idx, graded_ext_mv=g_mv)
            if st >= start_st:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k, t in ro.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)

    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {"pop_hz": float(pop_hz[c0:c1].mean())}
        for k in ("T4a", "T4b", "T5a", "T5b", "HS", "DNp15"):
            rl = cpu[f"{k}_R"][c0:c1] - cpu[f"{k}_L"][c0:c1]
            cd[f"{k}_L"] = float(cpu[f"{k}_L"][c0:c1].mean())
            cd[f"{k}_R"] = float(cpu[f"{k}_R"][c0:c1].mean())
            cd[f"{k}_RL_mean"] = float(rl.mean())
            cd[f"{k}_RL_trials"] = [float(x) for x in rl]
        by_cond[cond] = cd

    st_out = {
        "hs_cw_vs_ccw": welch_or_exact(by_cond["CW"]["HS_RL_trials"], by_cond["CCW"]["HS_RL_trials"]),
        "hs_cw_vs_flicker": welch_or_exact(by_cond["CW"]["HS_RL_trials"], by_cond["Flicker"]["HS_RL_trials"]),
        "hs_ccw_vs_flicker": welch_or_exact(by_cond["CCW"]["HS_RL_trials"], by_cond["Flicker"]["HS_RL_trials"]),
        "dnp15_cw_vs_ccw": welch_or_exact(by_cond["CW"]["DNp15_RL_trials"], by_cond["CCW"]["DNp15_RL_trials"]),
        "dnp15_cw_vs_flicker": welch_or_exact(by_cond["CW"]["DNp15_RL_trials"], by_cond["Flicker"]["DNp15_RL_trials"]),
        "dnp15_ccw_vs_flicker": welch_or_exact(by_cond["CCW"]["DNp15_RL_trials"], by_cond["Flicker"]["DNp15_RL_trials"]),
    }
    cw_hs, ccw_hs, fl_hs = by_cond["CW"]["HS_RL_mean"], by_cond["CCW"]["HS_RL_mean"], by_cond["Flicker"]["HS_RL_mean"]
    cw_dn, ccw_dn, fl_dn = by_cond["CW"]["DNp15_RL_mean"], by_cond["CCW"]["DNp15_RL_mean"], by_cond["Flicker"]["DNp15_RL_mean"]
    dsi = {
        "T4a_R": _dsi(by_cond["CW"]["T4a_R"], by_cond["CCW"]["T4a_R"]),
        "T4b_R": _dsi(by_cond["CCW"]["T4b_R"], by_cond["CW"]["T4b_R"]),
        "T5a_R": _dsi(by_cond["CW"]["T5a_R"], by_cond["CCW"]["T5a_R"]),
        "T5b_R": _dsi(by_cond["CCW"]["T5b_R"], by_cond["CW"]["T5b_R"]),
    }
    checks = {
        "hs_sign_inverts": bool((cw_hs > 0 and ccw_hs < 0) or (cw_hs < 0 and ccw_hs > 0)),
        "dnp15_sign_inverts": bool((cw_dn > 0 and ccw_dn < 0) or (cw_dn < 0 and ccw_dn > 0)),
        "hs_cw_vs_ccw_p_lt_0_001": bool(st_out["hs_cw_vs_ccw"]["p"] < 0.001),
        "dnp15_cw_vs_ccw_p_lt_0_001": bool(st_out["dnp15_cw_vs_ccw"]["p"] < 0.001),
        "no_seizure_pop_lt_10hz": bool(max(by_cond[c]["pop_hz"] for c in conds) < 10.0),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")
    print(
        f"  [{label:24s}] T5a_R CW/CCW={by_cond['CW']['T5a_R']:4.1f}/{by_cond['CCW']['T5a_R']:4.1f} (DSI={dsi['T5a_R']:+.2f}) "
        f"| HS(R-L) CW={cw_hs:+6.2f} CCW={ccw_hs:+6.2f} Fl={fl_hs:+6.2f} "
        f"| DNp15(R-L) CW={cw_dn:+6.2f} CCW={ccw_dn:+6.2f} Fl={fl_dn:+6.2f} "
        f"| pop={by_cond['CW']['pop_hz']:.2f} Hz | {verdict} ({n_pass}/{len(checks)})",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "use_graded_L1L2L3": use_graded,
        "conditions": by_cond,
        "dsi": dsi,
        "stats": st_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    v200 = json.loads(V200_JSON.read_text(encoding="utf-8"))
    ge = float(v200["locked_coba_params"]["g_unit_e"])
    gi = float(v200["locked_coba_params"]["g_unit_i"])
    print(f"[V2.4b] Loading MaleCNS v1.0 min_w=1 (calibrated lamina scale, ge={ge:.4f}, gi={gi:.4f})...", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    ro = {}
    for k in ("T4a", "T4b", "T5a", "T5b"):
        ro[f"{k}_L"] = torch.tensor(sorted(id_to_idx[int(b)] for b in s2[k]["bodyIds_L"] if int(b) in id_to_idx), dtype=torch.int64, device=dev)
        ro[f"{k}_R"] = torch.tensor(sorted(id_to_idx[int(b)] for b in s2[k]["bodyIds_R"] if int(b) in id_to_idx), dtype=torch.int64, device=dev)
    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]
    for k, recs in (("HS", hs_recs), ("DNp15", s2["DNp15"]["neurons"])):
        ro[f"{k}_L"] = torch.tensor(mcl.side_ids_from_records(recs, id_to_idx, "L"), dtype=torch.int64, device=dev)
        ro[f"{k}_R"] = torch.tensor(mcl.side_ids_from_records(recs, id_to_idx, "R"), dtype=torch.int64, device=dev)

    arms = [
        _run_arm("cuba_exact_spiking_L2L3", V2Params(mode="cuba_exact"), False, n, csrs, eye, ro, dev),
        _run_arm("coba_spiking_L2L3", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi), False, n, csrs, eye, ro, dev),
        _run_arm("coba_graded_L1L2L3", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, graded_gain_hz=GRADED_GAIN_HZ), True, n, csrs, eye, ro, dev),
    ]
    out = {
        "schema_version": "exp_v2_04b_v1",
        "dataset": "malecns_v1.0_traced_only",
        "locked_coba_params": v200["locked_coba_params"],
        "eye_map_meta": eye["meta"],
        "stimulus_params": {
            "K_U": K_U, "SPEED_U": SPEED_U, "FRAME_STEPS": FRAME_STEPS,
            "L2_SPIKE_HZ": L2_SPIKE_HZ, "L3_SPIKE_HZ": L3_SPIKE_HZ,
            "GRADED_GAIN_HZ": GRADED_GAIN_HZ,
            "L1_DEPOL_MV": L1_DEPOL_MV, "L2_DEPOL_MV": L2_DEPOL_MV, "L3_DEPOL_MV": L3_DEPOL_MV,
        },
        "arms": arms,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.4b] DONE | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
