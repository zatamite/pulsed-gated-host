"""Arc 8A (G_8A): MaleCNS v1.0 Cross-Sex Symmetry Verdict (Batch-Packed for RTX Speed).

Two zero-edit, zero-DC-subtraction whole-CNS tests (164,587 traced Brain+VNC neurons,
NT_HYGIENE primary at min_w=1, @torch.no_grad(), zero backpropagation):

  Part 1 — CX PFL3 -> DNa02 Symmetry Test (NoClamp, Slowpoke SFA):
    Packs 2 goals x 8 headings x n_reps=8 = B=128 lanes per SpMM pass (exact same physics,
    ~10x faster than sequential B=16!).
  Part 2 — Bilateral Pixel T4/T5 Shunting -> HS -> DNp15 Optomotor:
    Packs ALL 4 conditions (CW, CCW, Flicker, Static_Dark) x n_reps=16 = B=64 lanes into
    ONE single SpMM pass.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc5", "experiments/arc5_5", "experiments/arc6", "experiments/arc6_5", "experiments/arc8"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import ct1_local
import malecns_loader as mcl
import t5_shunting_engine as t5e
from cx_biophysics import CXBioParams, CXBiophysicalSimulator
from cx_utils import fit_sinusoid, save_json_finite, von_mises_rates, welch_or_exact

OUT_JSON = mcl.RESULTS_ARC8 / "exp_a8_01_malecns_cx_and_optomotor.json"

FRAME_STEPS = 20
TAU_L3_MS = 45.0
DRIVE_L3_HZ = ct1_local.L3_HZ
K_U = 1.5
SPEED_U = 2.0


@torch.no_grad()
def _run_cx_packed(
    sim: CXBiophysicalSimulator,
    epg_t: torch.Tensor,
    epg_theta_rad: np.ndarray,
    fc2_t: torch.Tensor,
    fc2_theta_rad: np.ndarray,
    readouts: dict[str, torch.Tensor],
    pairs: list[tuple[float | None, float]],
    n_reps: int,
    epg_peak_hz: float,
    fc2_peak_hz: float,
    seed: int,
    dur_ms: float = 1000.0,
    readout_start_ms: float = 200.0,
) -> dict[tuple[float | None, float], dict[str, Any]]:
    """Run arbitrary list of (goal_deg, heading_deg) x n_reps packed across batch dim."""
    B = len(pairs) * n_reps
    assert B == sim.batch_size
    dt = sim.params.dt
    ns = int(round(dur_ms / dt))
    start_st = int(round(readout_start_ms / dt))
    dur_s = (dur_ms - readout_start_ms) * 1e-3

    use_fc2 = any(g is not None and fc2_peak_hz > 0.0 for g, _ in pairs)
    if use_fc2:
        poi_all = torch.cat([epg_t, fc2_t], dim=0)
        r_mat = np.zeros((len(epg_t) + len(fc2_t), B), dtype=np.float32)
    else:
        poi_all = epg_t
        r_mat = np.zeros((len(epg_t), B), dtype=np.float32)

    for pi_idx, (g_deg, h_deg) in enumerate(pairs):
        c0 = pi_idx * n_reps
        c1 = c0 + n_reps
        r_epg = von_mises_rates(epg_theta_rad, math.radians(h_deg), epg_peak_hz, kappa=3.0).astype(np.float32)
        r_mat[: len(epg_t), c0:c1] = r_epg[:, None]
        if use_fc2 and g_deg is not None and fc2_peak_hz > 0.0:
            r_fc2 = von_mises_rates(fc2_theta_rad, math.radians(g_deg), fc2_peak_hz, kappa=3.0).astype(np.float32)
            r_mat[len(epg_t) :, c0:c1] = r_fc2[:, None]

    rates = torch.from_numpy(r_mat).to(sim.device)
    sim.reset_cx()
    sim.rng.manual_seed(seed)
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=sim.device) for k in readouts}
    for st in range(ns):
        spk = sim.step_cx(poi_all, rates)
        if st >= start_st:
            sf = spk.to(torch.float32)
            for k, t in readouts.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu_cnt = {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}
    out: dict[tuple[float | None, float], dict[str, Any]] = {}
    for pi_idx, (g_deg, h_deg) in enumerate(pairs):
        c0 = pi_idx * n_reps
        c1 = c0 + n_reps
        rec: dict[str, Any] = {"heading_deg": float(h_deg), "goal_deg": None if g_deg is None else float(g_deg)}
        for k, arr_all in cpu_cnt.items():
            arr = arr_all[c0:c1]
            rec[f"{k}_mean_hz"] = float(arr.mean())
            rec[f"{k}_sd_hz"] = float(arr.std(ddof=1)) if n_reps > 1 else 0.0
            rec[f"{k}_trials"] = [float(x) for x in arr]
        pfl3_rl = np.asarray(rec["PFL3_R_trials"]) - np.asarray(rec["PFL3_L_trials"])
        dna_rl = np.asarray(rec["DNa02_R_trials"]) - np.asarray(rec["DNa02_L_trials"])
        rec["PFL3_R_minus_L_mean"] = float(pfl3_rl.mean())
        rec["PFL3_R_minus_L_trials"] = [float(x) for x in pfl3_rl]
        rec["DNa02_R_minus_L_mean"] = float(dna_rl.mean())
        rec["DNa02_R_minus_L_trials"] = [float(x) for x in dna_rl]
        out[(g_deg, h_deg)] = rec
    return out


@torch.no_grad()
def _run_pixel_packed(
    sim: t5e.T5ShuntingSimulator,
    eye: dict[str, Any],
    readouts: dict[str, torch.Tensor],
    cond_names: list[str],
    n_reps: int,
    seed: int,
    dur_ms: float = 1200.0,
    readout_start_ms: float = 200.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Run all 4 visual conditions x n_reps simultaneously in ONE SpMM pass."""
    B = len(cond_names) * n_reps
    assert B == sim.batch_size
    dt = sim.params.dt
    ns = int(round(dur_ms / dt))
    start_st = int(round(readout_start_ms / dt))

    l2L_idx, l2L_u = eye["l2_L"]
    l3L_idx, l3L_u = eye["l3_L"]
    l2R_idx, l2R_u = eye["l2_R"]
    l3R_idx, l3R_u = eye["l3_R"]
    poi_all = torch.from_numpy(np.concatenate([l2L_idx, l2R_idx, l3L_idx, l3R_idx]).astype(np.int64)).to(sim.device)
    n2L, n2R, n3L, n3R = len(l2L_idx), len(l2R_idx), len(l3L_idx), len(l3R_idx)
    n_tot = n2L + n2R + n3L + n3R

    flt2L = [t5e.AdaptingL2Filter(n2L, frame_ms=FRAME_STEPS * dt) for _ in cond_names]
    flt2R = [t5e.AdaptingL2Filter(n2R, frame_ms=FRAME_STEPS * dt) for _ in cond_names]
    alpha_l3 = 1.0 - math.exp(-(FRAME_STEPS * dt) / TAU_L3_MS)
    l3L_f = [np.zeros(n3L, dtype=np.float32) for _ in cond_names]
    l3R_f = [np.zeros(n3R, dtype=np.float32) for _ in cond_names]

    sim.reset_state()
    sim.rng.manual_seed(seed)
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=sim.device) for k in readouts}

    for c0_st in range(0, ns, FRAME_STEPS):
        t_s = ((c0_st + 0.5 * FRAME_STEPS) * dt) * 1e-3
        r_mat = np.zeros((n_tot, B), dtype=np.float32)
        for ci, cond in enumerate(cond_names):
            b0 = ci * n_reps
            b1 = b0 + n_reps
            if cond == "CW":
                d2L = (np.sin(2.0 * math.pi * (K_U * l2L_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * l3L_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * l2R_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * l3R_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "CCW":
                d2L = (np.sin(2.0 * math.pi * (K_U * l2L_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * l3L_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * l2R_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * l3R_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
            elif cond == "Flicker":
                val = 1.0 if (math.sin(2.0 * math.pi * SPEED_U * t_s) < -0.5) else 0.0
                d2L = np.full(n2L, val, dtype=np.float32)
                d3L = np.full(n3L, val, dtype=np.float32)
                d2R = np.full(n2R, val, dtype=np.float32)
                d3R = np.full(n3R, val, dtype=np.float32)
            else:
                d2L = np.zeros(n2L, dtype=np.float32)
                d3L = np.zeros(n3L, dtype=np.float32)
                d2R = np.zeros(n2R, dtype=np.float32)
                d3R = np.zeros(n3R, dtype=np.float32)
            r2L = flt2L[ci].step(d2L)
            r2R = flt2R[ci].step(d2R)
            l3L_f[ci] += alpha_l3 * (d3L - l3L_f[ci])
            l3R_f[ci] += alpha_l3 * (d3R - l3R_f[ci])
            col = np.concatenate([r2L, r2R, DRIVE_L3_HZ * l3L_f[ci], DRIVE_L3_HZ * l3R_f[ci]], axis=0)
            r_mat[:, b0:b1] = col[:, None]

        rates = torch.from_numpy(r_mat).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)
        for st in range(c0_st, min(c0_st + FRAME_STEPS, ns)):
            spk = sim.step(pi, pp)
            if st >= start_st:
                sf = spk.to(torch.float32)
                for k, t in readouts.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    dur_s = (dur_ms - readout_start_ms) * 1e-3
    cpu = {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}
    return {
        cond: {k: cpu[k][ci * n_reps : (ci + 1) * n_reps] for k in cpu}
        for ci, cond in enumerate(cond_names)
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-cx", type=int, default=8)
    ap.add_argument("--reps-opt", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    dev = torch.device(args.device)
    print(f"[8A] Loading MaleCNS v1.0 (min_w=1, NT_HYGIENE, reps_cx={args.reps_cx}, reps_opt={args.reps_opt})...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])

    cx_ang = mcl.load_malecns_cx_ring_angles(id_to_idx)
    eye = mcl.build_malecns_bilateral_eye_map(raw)
    print("[8A] Eye map:", eye["meta"], flush=True)

    # ===== PART 1: CX PFL3 -> DNa02 Symmetry Test (NoClamp, Slowpoke SFA) =====
    t0_p1 = time.perf_counter()
    dna02_L = mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "L")
    dna02_R = mcl.side_ids_from_records(s2["DNa02"]["neurons"], id_to_idx, "R")
    pfl2_all = mcl.ids_from_records(s2["PFL2"]["neurons"], id_to_idx)
    d7_all = mcl.ids_from_records(s2["Delta7"]["neurons"], id_to_idx)
    W_main, W_glucl, csr_meta = mcl.build_csr_from_raw(
        raw, w_syn=0.275, device=dev, split_d7_to_epg=True, delta7_idx=d7_all, epg_idx=cx_ang["epg_idx"]
    )
    bio = CXBioParams(tau_sfa_ms=120.0, delta_sfa_mv=0.5, tau_glucl_ms=5.0, v_rest_pfl3_mv=-52.0, clamp_exr6_5=False)
    epg_rad = np.deg2rad(cx_ang["epg_theta_deg"])
    fc2_rad = np.deg2rad(cx_ang["fc2_theta_deg"])
    headings = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    ro_cx = {
        "EPG": torch.tensor(cx_ang["epg_idx"], dtype=torch.int64, device=dev),
        "FC2": torch.tensor(cx_ang["fc2_idx"], dtype=torch.int64, device=dev),
        "PFL2": torch.tensor(pfl2_all, dtype=torch.int64, device=dev),
        "PFL3_L": torch.tensor(cx_ang["pfl3_L_idx"], dtype=torch.int64, device=dev),
        "PFL3_R": torch.tensor(cx_ang["pfl3_R_idx"], dtype=torch.int64, device=dev),
        "DNa02_L": torch.tensor(dna02_L, dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(dna02_R, dtype=torch.int64, device=dev),
        "Delta7": torch.tensor(d7_all, dtype=torch.int64, device=dev),
    }

    # Pass 1a: FC2=0 baseline (4 headings x n_reps)
    base_pairs = [(None, h) for h in [0.0, 90.0, 180.0, 270.0]]
    sim_b = CXBiophysicalSimulator(n, len(base_pairs) * args.reps_cx, W_main, W_glucl, cx_ang["epg_idx"], cx_ang["pfl3_all_idx"], bio, device=dev, seed=42)
    print(f"[8A Part 1a] FC2=0 baseline (B={sim_b.batch_size})...", flush=True)
    res_b = _run_cx_packed(sim_b, ro_cx["EPG"], epg_rad, ro_cx["FC2"], fc2_rad, ro_cx, base_pairs, args.reps_cx, 80.0, 0.0, 8100)
    cx_base = [res_b[p] for p in base_pairs]
    base_dna_dc = float(np.mean([r["DNa02_R_minus_L_mean"] for r in cx_base]))
    del sim_b

    # Pass 1b & 1c: Pack 2 goals x 8 headings x n_reps (=128 lanes) per sweep!
    all_goal_recs: dict[tuple[float | None, float], dict[str, Any]] = {}
    for gi, gpair in enumerate(([0.0, 180.0], [90.0, 270.0])):
        pairs = [(g, h) for g in gpair for h in headings]
        sim_g = CXBiophysicalSimulator(n, len(pairs) * args.reps_cx, W_main, W_glucl, cx_ang["epg_idx"], cx_ang["pfl3_all_idx"], bio, device=dev, seed=42)
        print(f"[8A Part 1b.{gi+1}] goals={gpair} x 8 headings (B={sim_g.batch_size})...", flush=True)
        res_g = _run_cx_packed(sim_g, ro_cx["EPG"], epg_rad, ro_cx["FC2"], fc2_rad, ro_cx, pairs, args.reps_cx, 80.0, 220.0, 8200 + gi * 500)
        all_goal_recs.update(res_g)
        del sim_g

    goal_results: dict[str, Any] = {}
    for gi, g_deg in enumerate([0.0, 90.0, 180.0, 270.0]):
        rows = [all_goal_recs[(g_deg, h)] for h in headings]
        th_rel = np.deg2rad([(h - g_deg) % 360.0 for h in headings])
        pfl3_y = np.asarray([r["PFL3_R_minus_L_mean"] for r in rows], dtype=np.float64)
        dna_y = np.asarray([r["DNa02_R_minus_L_mean"] for r in rows], dtype=np.float64)
        fit_pfl3 = fit_sinusoid(th_rel, pfl3_y, n_perm=999, seed=101 + gi)
        fit_dna = fit_sinusoid(th_rel, dna_y, n_perm=999, seed=201 + gi)
        goal_results[f"goal_{int(g_deg)}"] = {
            "rows": rows,
            "pfl3_sin_fit": fit_pfl3,
            "dna02_sin_fit": fit_dna,
            "pfl3_amp_abs": float(fit_pfl3["free_amp"]),
            "dna02_mean_R_minus_L": float(dna_y.mean()),
            "dna02_min_max_R_minus_L": [float(dna_y.min()), float(dna_y.max())],
            "dna02_inverts_sign": bool(dna_y.min() < -1.0 and dna_y.max() > 1.0),
        }
        print(
            f"  goal={int(g_deg):3d} deg | PFL3 r2={fit_pfl3['r2_free']:.3f} p={fit_pfl3['perm_p_free']:.4g} "
            f"| DNa02 r2={fit_dna['r2_free']:.3f} range=[{dna_y.min():+.1f}, {dna_y.max():+.1f}] Hz",
            flush=True,
        )

    g0_90 = all_goal_recs[(0.0, 90.0)]
    g180_90 = all_goal_recs[(180.0, 90.0)]
    g0_270 = all_goal_recs[(0.0, 270.0)]
    g180_270 = all_goal_recs[(180.0, 270.0)]
    swap_stats = {
        "h90_pfl3_0_vs_180": welch_or_exact(g0_90["PFL3_R_minus_L_trials"], g180_90["PFL3_R_minus_L_trials"]),
        "h270_pfl3_0_vs_180": welch_or_exact(g0_270["PFL3_R_minus_L_trials"], g180_270["PFL3_R_minus_L_trials"]),
        "h90_dna02_0_vs_180": welch_or_exact(g0_90["DNa02_R_minus_L_trials"], g180_90["DNa02_R_minus_L_trials"]),
        "h270_dna02_0_vs_180": welch_or_exact(g0_270["DNa02_R_minus_L_trials"], g180_270["DNa02_R_minus_L_trials"]),
    }
    p1_sec = time.perf_counter() - t0_p1
    print(f"[8A Part 1] Done in {p1_sec:.1f}s | FC2=0 DNa02(R-L) DC={base_dna_dc:+.2f} Hz", flush=True)
    del W_main, W_glucl
    torch.cuda.empty_cache()

    # ===== PART 2: Bilateral Pixel T4/T5 Shunting -> HS -> DNp15 Optomotor =====
    t0_p2 = time.perf_counter()
    ct1_idx = np.where(raw["node_type"] == "CT1")[0].tolist()
    t5_all = []
    for k in ("T5a", "T5b", "T5c", "T5d"):
        bids = list(s2[k]["bodyIds_L"]) + list(s2[k]["bodyIds_R"])
        t5_all.extend(id_to_idx[int(b)] for b in bids if int(b) in id_to_idx)
    t5_all = sorted(set(t5_all))

    cond_names = ["CW", "CCW", "Flicker", "Static_Dark"]
    print(f"[8A Part 2] Splitting T5 ({len(t5_all)} cells), zeroing CT1={ct1_idx}, packing 4 conds x {args.reps_opt} (B={4*args.reps_opt})...", flush=True)
    W_non, W_exc, W_inh, split_stats = t5e.build_split_t5_matrices(
        raw["pre"], raw["post"], raw["signed_cnt"], n, t5_all, 0.275, ct1_idx, dev
    )
    sim_opt = t5e.T5ShuntingSimulator(
        n, len(cond_names) * args.reps_opt, W_non, W_exc, W_inh, t5_all, mode="shunting_ca", k_ca=1.5, device=dev, seed=42
    )

    def _side_t5(key: str, side: str) -> torch.Tensor:
        bids = s2[key][f"bodyIds_{side}"]
        return torch.tensor(sorted(id_to_idx[int(b)] for b in bids if int(b) in id_to_idx), dtype=torch.int64, device=dev)

    hs_recs = s2["HSN"]["neurons"] + s2["HSE"]["neurons"] + s2["HSS"]["neurons"]
    ro_opt = {
        "T4a_L": _side_t5("T4a", "L"), "T4a_R": _side_t5("T4a", "R"),
        "T4b_L": _side_t5("T4b", "L"), "T4b_R": _side_t5("T4b", "R"),
        "T5a_L": _side_t5("T5a", "L"), "T5a_R": _side_t5("T5a", "R"),
        "T5b_L": _side_t5("T5b", "L"), "T5b_R": _side_t5("T5b", "R"),
        "HS_L": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "L"), dtype=torch.int64, device=dev),
        "HS_R": torch.tensor(mcl.side_ids_from_records(hs_recs, id_to_idx, "R"), dtype=torch.int64, device=dev),
        "VS_L": torch.tensor(mcl.side_ids_from_records(s2["VS"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "VS_R": torch.tensor(mcl.side_ids_from_records(s2["VS"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNp15_L": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNp15_R": torch.tensor(mcl.side_ids_from_records(s2["DNp15"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNp17_L": torch.tensor(mcl.side_ids_from_records(s2["DNp17"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNp17_R": torch.tensor(mcl.side_ids_from_records(s2["DNp17"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNp20_L": torch.tensor(mcl.side_ids_from_records(s2["DNp20"]["neurons"], id_to_idx, "L"), dtype=torch.int64, device=dev),
        "DNp20_R": torch.tensor(mcl.side_ids_from_records(s2["DNp20"]["neurons"], id_to_idx, "R"), dtype=torch.int64, device=dev),
        "DNa02_L": torch.tensor(dna02_L, dtype=torch.int64, device=dev),
        "DNa02_R": torch.tensor(dna02_R, dtype=torch.int64, device=dev),
    }

    opt_raw = _run_pixel_packed(sim_opt, eye, ro_opt, cond_names, args.reps_opt, seed=8900)
    opt_conds: dict[str, Any] = {}
    for cname in cond_names:
        res = opt_raw[cname]
        hs_rl = res["HS_R"] - res["HS_L"]
        dn_rl = res["DNp15_R"] - res["DNp15_L"]
        opt_conds[cname] = {
            k: {"mean_hz": float(v.mean()), "sd_hz": float(v.std(ddof=1)) if args.reps_opt > 1 else 0.0, "trials": [float(x) for x in v]}
            for k, v in res.items()
        }
        opt_conds[cname]["HS_R_minus_L"] = {"mean_hz": float(hs_rl.mean()), "sd_hz": float(hs_rl.std(ddof=1)) if args.reps_opt > 1 else 0.0, "trials": [float(x) for x in hs_rl]}
        opt_conds[cname]["DNp15_R_minus_L"] = {"mean_hz": float(dn_rl.mean()), "sd_hz": float(dn_rl.std(ddof=1)) if args.reps_opt > 1 else 0.0, "trials": [float(x) for x in dn_rl]}
        print(
            f"  {cname:11s} | T5a={res['T5a_L'].mean():.2f}/{res['T5a_R'].mean():.2f} "
            f"| HS={res['HS_L'].mean():.1f}/{res['HS_R'].mean():.1f} (R-L={hs_rl.mean():+.2f}) "
            f"| DNp15={res['DNp15_L'].mean():.1f}/{res['DNp15_R'].mean():.1f} (R-L={dn_rl.mean():+.2f})",
            flush=True,
        )

    hs_cw_ccw = welch_or_exact(opt_raw["CW"]["HS_R"] - opt_raw["CW"]["HS_L"], opt_raw["CCW"]["HS_R"] - opt_raw["CCW"]["HS_L"])
    dn15_cw_ccw = welch_or_exact(opt_raw["CW"]["DNp15_R"] - opt_raw["CW"]["DNp15_L"], opt_raw["CCW"]["DNp15_R"] - opt_raw["CCW"]["DNp15_L"])
    dn17_cw_ccw = welch_or_exact(opt_raw["CW"]["DNp17_R"] - opt_raw["CW"]["DNp17_L"], opt_raw["CCW"]["DNp17_R"] - opt_raw["CCW"]["DNp17_L"])
    hs_inverts = bool(opt_conds["CW"]["HS_R_minus_L"]["mean_hz"] > 0.0 and opt_conds["CCW"]["HS_R_minus_L"]["mean_hz"] < 0.0 and hs_cw_ccw["p"] < 0.001)
    dn15_inverts = bool(opt_conds["CW"]["DNp15_R_minus_L"]["mean_hz"] > 0.0 and opt_conds["CCW"]["DNp15_R_minus_L"]["mean_hz"] < 0.0 and dn15_cw_ccw["p"] < 0.001)
    p2_sec = time.perf_counter() - t0_p2

    checks = {
        "pfl3_all_4_goals_r2_ge_0_70": all(goal_results[f"goal_{g}"]["pfl3_sin_fit"]["r2_free"] >= 0.70 for g in (0, 90, 180, 270)),
        "pfl3_swap_0_vs_180_p_lt_0_001": bool(swap_stats["h90_pfl3_0_vs_180"]["p"] < 0.001 and swap_stats["h270_pfl3_0_vs_180"]["p"] < 0.001),
        "dna02_all_4_goals_invert_sign": all(goal_results[f"goal_{g}"]["dna02_inverts_sign"] for g in (0, 90, 180, 270)),
        "dna02_baseline_dc_lt_10hz": bool(abs(base_dna_dc) < 10.0),
        "hs_bidirectional_inversion_p_lt_0_001": hs_inverts,
        "dnp15_bidirectional_inversion_p_lt_0_001": dn15_inverts,
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")

    out = {
        "schema_version": "exp_a8_01_v1",
        "dataset": "malecns_v1.0_traced_only",
        "csr_meta": csr_meta,
        "eye_map_meta": eye["meta"],
        "ct1_zeroed_idx": ct1_idx,
        "t5_split_stats": split_stats,
        "part1_cx_pfl3_dna02": {
            "bio_params": bio.__dict__,
            "reps_per_cell": args.reps_cx,
            "fc2_zero_baseline": cx_base,
            "fc2_zero_dna02_R_minus_L_dc_hz": base_dna_dc,
            "goals": goal_results,
            "swap_0_vs_180_stats": swap_stats,
            "runtime_sec": p1_sec,
        },
        "part2_pixel_optomotor": {
            "k_ca": 1.5,
            "reps_per_cond": args.reps_opt,
            "drive_l3_hz": float(DRIVE_L3_HZ),
            "k_u": K_U,
            "speed_u": SPEED_U,
            "conditions": opt_conds,
            "stats": {
                "HS_R_minus_L_CW_vs_CCW": hs_cw_ccw,
                "DNp15_R_minus_L_CW_vs_CCW": dn15_cw_ccw,
                "DNp17_R_minus_L_CW_vs_CCW": dn17_cw_ccw,
            },
            "runtime_sec": p2_sec,
        },
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
        "total_runtime_sec": time.perf_counter() - t0_all,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[8A] VERDICT={verdict} ({n_pass}/{len(checks)}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
