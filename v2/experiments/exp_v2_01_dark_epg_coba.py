"""Volume 2 V2.1 (exp_v2_01): Dark EPG Ring Attractor Persistence (CUBA-exact vs COBA + Graded Delta7 + Slow PEN_a).

200 ms von Mises cue (EPG 80 Hz) -> 1,000 ms pure darkness (32 lanes = 8 headings x 4 reps)
on MaleCNS v1.0 min_w=1 NT_HYGIENE comparing 4 arms:
  1. cuba_exact_sfa05           : CUBA-exact parity baseline + Slowpoke SFA=0.5 mV
  2. coba_spiking_d7            : COBA reversal-potential shunting (locked g_unit_e/g_unit_i)
  3. coba_graded_d7             : COBA + non-spiking graded Delta7 release
  4. coba_graded_d7_slow_pena   : COBA + graded Delta7 + slow NMDA-like PEN_a->EPG (tau_slow=80 ms,
                                  exact zero-edit conservation split from W_exc)

Gate: persistent_lanes > 16/32 AND R_dark_late > 0.4 AND err_dark_late_deg < 35.0.
ZERO backprop, @torch.no_grad(), ZERO per-edge weight edits, ZERO DC subtraction.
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
from cx_utils import circular_diff, decode_population_heading, save_json_finite, von_mises_rates
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw

V200_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_00_parity_and_coba_bench.json"
JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_01_dark_epg_coba.json"


@torch.no_grad()
def _run_arm(
    label: str,
    params: V2Params,
    n: int,
    csrs: dict[str, Any],
    cx_ang: dict[str, Any],
    d7_idx: np.ndarray,
    pena_idx: np.ndarray,
    use_graded_d7: bool,
    use_slow_pena: bool,
    dev: torch.device,
    reps: int = 4,
) -> dict[str, Any]:
    starts = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    B = len(starts) * reps
    epg_idx = cx_ang["epg_idx"]
    epg_deg = np.asarray(cx_ang["epg_theta_deg"], dtype=np.float64)
    epg_rad = np.deg2rad(epg_deg)
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    d7_t = torch.tensor(d7_idx, dtype=torch.int64, device=dev)
    pena_t = torch.tensor(pena_idx, dtype=torch.int64, device=dev)

    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        W_slow=csrs["W_slow"] if (params.mode == "coba" and use_slow_pena) else None,
        epg_idx=epg_idx,
        graded_idx=d7_idx if (params.mode == "coba" and use_graded_d7) else None,
        device=dev, seed=2101,
    )

    cue_deg = np.array([h for h in starts for _ in range(reps)], dtype=np.float64)
    r_cue = np.zeros((len(epg_idx), B), dtype=np.float32)
    for lane in range(B):
        r_cue[:, lane] = von_mises_rates(epg_rad, math.radians(cue_deg[lane]), 80.0, kappa=3.0).astype(np.float32)
    pi_cue, pp_cue = sim.configure_poisson_inputs(epg_t, torch.from_numpy(r_cue).to(dev), zero_refractory_on_active=True)

    dt = params.dt
    st_cue = int(round(200.0 / dt))      # 0-200 ms cue
    st_early_0 = int(round(250.0 / dt))  # 250-550 ms dark early
    st_early_1 = int(round(550.0 / dt))
    st_late_0 = int(round(700.0 / dt))   # 700-1200 ms dark late
    st_tot = int(round(1200.0 / dt))

    c_cue = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_early = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_late = torch.zeros((len(epg_idx), B), dtype=torch.float32, device=dev)
    c_d7 = torch.zeros(B, dtype=torch.float32, device=dev)
    c_pena = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        if st < st_cue:
            spk = sim.step(pi_cue, pp_cue)
        else:
            spk = sim.step(None, None)
        sf_epg = spk.index_select(0, epg_t).to(torch.float32)
        if st < st_cue:
            c_cue.add_(sf_epg)
        elif st_early_0 <= st < st_early_1:
            c_early.add_(sf_epg)
        elif st >= st_late_0:
            c_late.add_(sf_epg)
            c_d7.add_(spk.index_select(0, d7_t).to(torch.float32).mean(0))
            c_pena.add_(spk.index_select(0, pena_t).to(torch.float32).mean(0))

    r_c = (c_cue / 0.200).cpu().numpy()
    r_e = (c_early / 0.300).cpu().numpy()
    r_l = (c_late / 0.500).cpu().numpy()
    d7_hz = float((c_d7 / 0.500).mean().item())
    pena_hz = float((c_pena / 0.500).mean().item())

    _, R_cue_arr = decode_population_heading(r_c, epg_rad)
    _, R_early_arr = decode_population_heading(r_e, epg_rad)
    hl_rad_arr, R_late_arr = decode_population_heading(r_l, epg_rad)
    R_cue = [float(x) for x in R_cue_arr]
    R_early = [float(x) for x in R_early_arr]
    R_late = [float(x) for x in R_late_arr]
    errs_late = []
    pers = 0
    for lane in range(B):
        rl = float(R_late_arr[lane])
        hl_rad = float(hl_rad_arr[lane])
        if rl > 0.0 and math.isfinite(hl_rad):
            err = abs(math.degrees(float(circular_diff(hl_rad, math.radians(cue_deg[lane])))))
            errs_late.append(err)
            if rl > 0.4 and err < 35.0:
                pers += 1

    mean_err = float(np.mean(errs_late)) if errs_late else 180.0
    res = {
        "label": label,
        "use_graded_d7": use_graded_d7,
        "use_slow_pena": use_slow_pena,
        "epg_cue_mean_hz": float(r_c.mean()),
        "epg_dark_early_mean_hz": float(r_e.mean()),
        "epg_dark_late_mean_hz": float(r_l.mean()),
        "delta7_dark_late_hz": d7_hz,
        "pena_dark_late_hz": pena_hz,
        "R_cue_mean": float(np.mean(R_cue)),
        "R_dark_early_mean": float(np.mean(R_early)),
        "R_dark_late_mean": float(np.mean(R_late)),
        "err_dark_late_deg_mean": mean_err,
        "n_lanes_with_spikes_late": len(errs_late),
        "persistent_lanes_R_gt_0_4_err_lt_35": pers,
        "n_lanes": B,
        "pass_gate": bool(pers > (B // 2) and float(np.mean(R_late)) > 0.4 and mean_err < 35.0),
    }
    print(
        f"  {label:26s} | cue={res['epg_cue_mean_hz']:5.1f} (R={res['R_cue_mean']:.3f}) "
        f"-> early={res['epg_dark_early_mean_hz']:5.1f} (R={res['R_dark_early_mean']:.3f}) "
        f"-> late={res['epg_dark_late_mean_hz']:5.1f} (R={res['R_dark_late_mean']:.3f}, err={mean_err:5.1f}°, "
        f"D7={d7_hz:4.1f}, PENa={pena_hz:4.1f}, pers={pers}/{B}) PASS={res['pass_gate']}",
        flush=True,
    )
    del sim
    return res


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    v200 = json.loads(V200_JSON.read_text(encoding="utf-8"))
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    ge = float(v200["locked_coba_params"]["g_unit_e"])
    gi = float(v200["locked_coba_params"]["g_unit_i"])
    print(f"[V2.1] Loading MaleCNS v1.0 min_w=1 (locked COBA ge={ge:.4f}, gi={gi:.4f})...", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    pena_idx = np.array([id_to_idx[int(x["bodyId"])] for x in cx_r["PEN_a"]["neurons"]], dtype=np.int64)

    csrs_nosplit = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    csrs_slow = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev, split_slow_pre_idx=pena_idx, split_slow_post_idx=cx_ang["epg_idx"])
    print(f"[V2.1] Rosters: EPG={len(cx_ang['epg_idx'])}, Delta7={len(d7_idx)}, PEN_a={len(pena_idx)} | PEN_a->EPG slow_syn={csrs_slow['meta']['slow_syn_sum']:.0f} (cons_diff={csrs_slow['meta']['exc_conservation_diff_syn']})", flush=True)

    arms = [
        _run_arm("cuba_exact_sfa05", V2Params(mode="cuba_exact", delta_sfa_mv=0.5), n, csrs_nosplit, cx_ang, d7_idx, pena_idx, False, False, dev),
        _run_arm("coba_spiking_d7", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, delta_sfa_mv=0.5), n, csrs_nosplit, cx_ang, d7_idx, pena_idx, False, False, dev),
        _run_arm("coba_graded_d7", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, delta_sfa_mv=0.5), n, csrs_nosplit, cx_ang, d7_idx, pena_idx, True, False, dev),
        _run_arm("coba_graded_d7_slow_pena", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, g_unit_slow=ge, tau_slow=80.0, delta_sfa_mv=0.5), n, csrs_slow, cx_ang, d7_idx, pena_idx, True, True, dev),
    ]
    any_pass = any(a["pass_gate"] for a in arms)
    out = {
        "schema_version": "exp_v2_01_v1",
        "dataset": "malecns_v1.0_traced_only",
        "locked_coba_params": v200["locked_coba_params"],
        "split_slow_meta": csrs_slow["meta"],
        "arms": arms,
        "any_arm_passed": any_pass,
        "v783_followup_triggered": any_pass,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.1] ANY_PASS={any_pass} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
