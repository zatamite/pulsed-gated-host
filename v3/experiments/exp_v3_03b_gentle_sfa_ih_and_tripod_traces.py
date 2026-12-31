"""Volume 3 Mini-Probe 1 (exp_v3_03b): Gentle SFA/I_h Sweep + Full Tripod Time-Series & Renewal Null.

Directly answers Mac Job 56 Rank-1 pre-V3.2 recommendation:
  - Tests gentle `delta_g_sfa` in {0.0, 0.02, 0.05, 0.15, 0.40} x `g_ih_max` in {0.0, 0.4, 0.8}
    (8 structured arms, B=16: 8 lanes pure constant oDN1 250 Hz + 8 lanes oDN1 250 + BDN2 200 Hz,
    2,000 ms, burn-in 250 ms, 10 ms bins -> 175 bins).
  - Saves full raw `[175, 16]` `ThC pro/ret` spike-count traces (integer, compact & lossless)
    for every arm so cyclic Tripod A<->B switching vs static/flickering tripod bias is testable.
  - Computes:
      * Tripod index: A(t)=mean(T1L,T2R,T3L pro-ret), B(t)=mean(T1R,T2L,T3R pro-ret), tri(t)=A(t)-B(t).
      * Hysteresis (+/-5 Hz) Tripod A<->B flip count, full cycle count, dwell-time mean/SD/CV.
      * Per-lane polarity fraction (mean(tri) > 0 vs < 0 across 8 independent seeds/lanes)
        to distinguish connectome-hardwired bias vs spontaneous symmetry breaking.
      * Autocorrelation peak lag (50..500 ms -> 2..20 Hz) and peak height on tri(t).
      * Lag cross-correlations: T1L-T3L, T1L-T1R, pro-ret.
      * Rate-matched Poisson/renewal FFT 3-15 Hz null (200 draws per lane) + empirical p-value.

ZERO oscillating inputs, ZERO Python sine-wave CPGs, ZERO if/else phase switches, ZERO weight edits.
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
from v2.engine.job52_rosters import load_job52_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_03b_gentle_sfa_ih_and_tripod_traces.json"

GE = 0.0053
GI = 0.0080
DUR_MS = 2000.0
BURN_MS = 250.0
BIN_MS = 10.0
HYST_HZ = 5.0
N_NULL_DRAWS = 200

LEGS = ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R")
JOB55_LEGS = ("T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R")
TRIPOD_A = ("T1L", "T2R", "T3L")
TRIPOD_B = ("T1R", "T2L", "T3R")

SWEEP_GRID: list[tuple[float, float]] = [
    (0.00, 0.0),
    (0.02, 0.0),
    (0.05, 0.0),
    (0.15, 0.0),
    (0.00, 0.4),
    (0.05, 0.4),
    (0.15, 0.4),
    (0.40, 0.8),
]


def _smooth_gauss(x: np.ndarray, bin_ms: float = BIN_MS, sigma_ms: float = 15.0) -> np.ndarray:
    half = int(round(3.0 * sigma_ms / bin_ms))
    t = np.arange(-half, half + 1, dtype=np.float64) * bin_ms
    k = np.exp(-0.5 * (t / sigma_ms) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if np.isfinite(c) else 0.0


def _fft_band_3_15(x: np.ndarray, bin_ms: float = BIN_MS) -> tuple[float, float]:
    if x.std() < 1e-9:
        return 0.0, 0.0
    xc = x - x.mean()
    freqs = np.fft.rfftfreq(len(xc), d=bin_ms * 1e-3)
    psd = np.abs(np.fft.rfft(xc)) ** 2
    tot_m = (freqs >= 0.5) & (freqs <= 30.0)
    band_m = (freqs >= 3.0) & (freqs <= 15.0)
    tot_p = float(psd[tot_m].sum())
    if tot_p <= 1e-12:
        return 0.0, 0.0
    return float(psd[band_m].sum() / tot_p), float(freqs[band_m][int(np.argmax(psd[band_m]))])


def _tripod_flips_and_dwells(tri_sm: np.ndarray, hyst_hz: float = HYST_HZ) -> dict[str, Any]:
    state = 0
    flips = 0
    dwells: list[int] = []
    cur_len = 0
    for val in tri_sm:
        new_st = state
        if state <= 0 and val > hyst_hz:
            new_st = 1
        elif state >= 0 and val < -hyst_hz:
            new_st = -1
        if state != 0 and new_st != state:
            flips += 1
            dwells.append(cur_len)
            cur_len = 1
        else:
            if new_st != 0:
                cur_len += 1
        state = new_st
    dwell_ms = [float(d * BIN_MS) for d in dwells]
    cv = float(np.std(dwell_ms, ddof=1) / np.mean(dwell_ms)) if len(dwell_ms) >= 2 and np.mean(dwell_ms) > 1e-6 else None
    return {
        "flips": int(flips),
        "full_cycles": float(flips / 2.0),
        "dwell_ms_mean": float(np.mean(dwell_ms)) if dwell_ms else None,
        "dwell_ms_cv": cv,
        "final_state": int(state),
    }


def _autocorr_peak(x: np.ndarray, min_lag: int = 5, max_lag: int = 50) -> tuple[float, float]:
    """Return (best_peak_corr in lag 50..500 ms, implied_hz)."""
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom < 1e-9:
        return 0.0, 0.0
    max_lag = min(max_lag, len(xc) // 2)
    best_r = -1.0
    best_lag = min_lag
    for lg in range(min_lag, max_lag + 1):
        r = float(np.dot(xc[:-lg], xc[lg:]) / denom)
        if r > best_r:
            best_r = r
            best_lag = lg
    hz = 1000.0 / (best_lag * BIN_MS)
    return best_r, hz


def _analyze_drive(
    thc_hz: dict[str, np.ndarray],
    thc_counts: dict[str, np.ndarray],
    mn_sizes: dict[str, int],
    flex_ext_hz: dict[str, np.ndarray],
    pop_hz: np.ndarray,
    b0: int,
    b1: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n_bins = next(iter(thc_hz.values())).shape[0]
    n_lanes = b1 - b0
    lane_thc_hz, lane_tri_mean, lane_flips, lane_cycles = [], [], [], []
    lane_ac_r, lane_ac_hz = [], []
    lane_fft, lane_null_fft, lane_pk_hz = [], [], []
    lane_pr_r0, lane_lr_r0, lane_t13_r0 = [], [], []
    lane_fe_r0, lane_fe_fft = [], []
    dwell_cvs: list[float] = []

    for lane in range(b0, b1):
        # Per-leg pro-ret signal & mean rates
        pr_list, hz_list = [], []
        sm_pro: dict[str, np.ndarray] = {}
        sm_diff: dict[str, np.ndarray] = {}
        for leg in LEGS:
            pro = thc_hz[f"{leg}_thc_pro"][:, lane].astype(np.float64)
            ret = thc_hz[f"{leg}_thc_ret"][:, lane].astype(np.float64)
            hz_list.append(0.5 * (float(pro.mean()) + float(ret.mean())))
            sp_ = _smooth_gauss(pro)
            sr_ = _smooth_gauss(ret)
            sm_pro[leg] = sp_
            sm_diff[leg] = sp_ - sr_
            pr_list.append(_safe_corr(sp_, sr_))
        lane_thc_hz.append(float(np.mean(hz_list)))
        lane_pr_r0.append(float(np.mean(pr_list)))
        lane_lr_r0.append(float(np.mean([
            _safe_corr(sm_pro["T1L"], sm_pro["T1R"]),
            _safe_corr(sm_pro["T2L"], sm_pro["T2R"]),
            _safe_corr(sm_pro["T3L"], sm_pro["T3R"]),
        ])))
        lane_t13_r0.append(float(np.mean([
            _safe_corr(sm_pro["T1L"], sm_pro["T3L"]),
            _safe_corr(sm_pro["T1R"], sm_pro["T3R"]),
        ])))

        # Tripod A - B difference trace
        tri_a = np.mean([thc_hz[f"{lg}_thc_pro"][:, lane] - thc_hz[f"{lg}_thc_ret"][:, lane] for lg in TRIPOD_A], axis=0)
        tri_b = np.mean([thc_hz[f"{lg}_thc_pro"][:, lane] - thc_hz[f"{lg}_thc_ret"][:, lane] for lg in TRIPOD_B], axis=0)
        tri = (tri_a - tri_b).astype(np.float64)
        tri_sm = _smooth_gauss(tri)
        lane_tri_mean.append(float(tri.mean()))
        fd = _tripod_flips_and_dwells(tri_sm)
        lane_flips.append(fd["flips"])
        lane_cycles.append(fd["full_cycles"])
        if fd["dwell_ms_cv"] is not None:
            dwell_cvs.append(fd["dwell_ms_cv"])
        ac_r, ac_hz = _autocorr_peak(tri_sm)
        lane_ac_r.append(ac_r)
        lane_ac_hz.append(ac_hz)

        bf, pk = _fft_band_3_15(tri)
        lane_fft.append(bf)
        lane_pk_hz.append(pk)

        # Rate-matched Poisson/renewal FFT null (200 draws per lane with exact pool sizes & mean rates)
        bin_s = BIN_MS * 1e-3
        lam_map = {k: float(thc_counts[k][:, lane].mean()) for k in thc_counts}
        null_bfs = np.empty(N_NULL_DRAWS, dtype=np.float64)
        for di in range(N_NULL_DRAWS):
            ta = np.zeros(n_bins, dtype=np.float64)
            tb = np.zeros(n_bins, dtype=np.float64)
            for lg in TRIPOD_A:
                kp, kr = f"{lg}_thc_pro", f"{lg}_thc_ret"
                p_sim = rng.poisson(lam_map[kp], size=n_bins) / (mn_sizes[kp] * bin_s)
                r_sim = rng.poisson(lam_map[kr], size=n_bins) / (mn_sizes[kr] * bin_s)
                ta += (p_sim - r_sim) / 3.0
            for lg in TRIPOD_B:
                kp, kr = f"{lg}_thc_pro", f"{lg}_thc_ret"
                p_sim = rng.poisson(lam_map[kp], size=n_bins) / (mn_sizes[kp] * bin_s)
                r_sim = rng.poisson(lam_map[kr], size=n_bins) / (mn_sizes[kr] * bin_s)
                tb += (p_sim - r_sim) / 3.0
            null_bfs[di], _ = _fft_band_3_15(ta - tb)
        lane_null_fft.append(float(null_bfs.mean()))

        # Canonical flex/ext check
        fe_rs, fe_bfs = [], []
        for lg in LEGS:
            fl = flex_ext_hz[f"{lg}_flex"][:, lane].astype(np.float64)
            ex = flex_ext_hz[f"{lg}_ext"][:, lane].astype(np.float64)
            fe_rs.append(_safe_corr(_smooth_gauss(fl), _smooth_gauss(ex)))
            bf_fe, _ = _fft_band_3_15(fl - ex)
            fe_bfs.append(bf_fe)
        lane_fe_r0.append(float(np.mean(fe_rs)))
        lane_fe_fft.append(float(np.mean(fe_bfs)))

    pos_lanes = sum(1 for x in lane_tri_mean if x > 0.0)
    neg_lanes = n_lanes - pos_lanes
    st_fft_vs_null = welch_or_exact(lane_fft, lane_null_fft)
    return {
        "n_lanes": n_lanes,
        "pop_hz_mean": float(pop_hz[b0:b1].mean()),
        "thc_hz_mean": float(np.mean(lane_thc_hz)),
        "tripod_mean_hz": float(np.mean(lane_tri_mean)),
        "tripod_mean_by_lane": [float(x) for x in lane_tri_mean],
        "polarity_A_gt_B_lanes": int(pos_lanes),
        "polarity_B_gt_A_lanes": int(neg_lanes),
        "polarity_bias_frac": float(max(pos_lanes, neg_lanes) / n_lanes),
        "tripod_flips_mean": float(np.mean(lane_flips)),
        "tripod_full_cycles_mean": float(np.mean(lane_cycles)),
        "tripod_dwell_cv_mean": float(np.mean(dwell_cvs)) if dwell_cvs else None,
        "tripod_autocorr_peak_r_mean": float(np.mean(lane_ac_r)),
        "tripod_autocorr_peak_hz_mean": float(np.mean(lane_ac_hz)),
        "tripod_fft_3_15hz_mean": float(np.mean(lane_fft)),
        "tripod_fft_3_15hz_sd": float(np.std(lane_fft, ddof=1)),
        "tripod_fft_3_15hz_trials": [float(x) for x in lane_fft],
        "tripod_null_fft_3_15hz_mean": float(np.mean(lane_null_fft)),
        "tripod_null_fft_3_15hz_trials": [float(x) for x in lane_null_fft],
        "tripod_fft_vs_renewal_null": st_fft_vs_null,
        "tripod_peak_hz_mean": float(np.mean(lane_pk_hz)),
        "thc_pro_ret_r0_mean": float(np.mean(lane_pr_r0)),
        "thc_lr_contra_r0_mean": float(np.mean(lane_lr_r0)),
        "thc_ipsi_t1_t3_r0_mean": float(np.mean(lane_t13_r0)),
        "flex_ext_r0_mean": float(np.mean(lane_fe_r0)),
        "flex_ext_fft_3_15hz_mean": float(np.mean(lane_fe_fft)),
    }


@torch.no_grad()
def _run_arm(
    delta_g_sfa: float,
    g_ih_max: float,
    n: int,
    csrs: dict[str, Any],
    vnc_sfa_ih_idx: np.ndarray,
    odn1_idx: np.ndarray,
    bdn2_idx: np.ndarray,
    thc_ro: dict[str, torch.Tensor],
    fe_ro: dict[str, torch.Tensor],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    label = f"sfa_{delta_g_sfa:.2f}_ih_{g_ih_max:.1f}"
    n_reps = 8
    B = n_reps * 2  # [0:8] oDN1 250 Hz, [8:16] oDN1 250 + BDN2 200 Hz

    params = V3Params(
        mode="coba", g_unit_e=GE, g_unit_i=GI,
        delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0,
        g_ih_max=g_ih_max, v_ih_half=-56.0, k_ih_mv=4.0, tau_ih_ms=80.0, E_h=-30.0,
    )
    sim = V3BiophysicalSimulator(
        n, B, params,
        W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=vnc_sfa_ih_idx if delta_g_sfa > 0.0 else None,
        ih_idx=vnc_sfa_ih_idx if g_ih_max > 0.0 else None,
        device=dev, seed=seed,
    )

    poi_np = np.concatenate([odn1_idx, bdn2_idx]).astype(np.int64)
    rates = np.zeros((len(poi_np), B), dtype=np.float32)
    rates[:len(odn1_idx), :] = 250.0
    rates[len(odn1_idx):, n_reps:] = 200.0
    pi, pp = sim.configure_poisson_inputs(torch.from_numpy(poi_np).to(dev), torch.from_numpy(rates).to(dev))

    dt = params.dt
    st_tot = int(round(DUR_MS / dt))
    st_burn = int(round(BURN_MS / dt))
    bin_steps = int(round(BIN_MS / dt))
    n_bins = (st_tot - st_burn) // bin_steps
    bin_s = bin_steps * dt * 1e-3

    thc_cnt_gpu = {k: torch.zeros((n_bins, B), dtype=torch.float32, device=dev) for k in thc_ro}
    fe_gpu = {k: torch.zeros((n_bins, B), dtype=torch.float32, device=dev) for k in fe_ro}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        spk = sim.step(pi, pp)
        if st >= st_burn:
            bi = (st - st_burn) // bin_steps
            if bi < n_bins:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k, t in thc_ro.items():
                    thc_cnt_gpu[k][bi].add_(sf.index_select(0, t).sum(0))
                for k, t in fe_ro.items():
                    fe_gpu[k][bi].add_(sf.index_select(0, t).mean(0))

    mn_sizes = {k: int(t.numel()) for k, t in thc_ro.items()}
    thc_counts_cpu = {k: v.cpu().numpy().astype(np.int32) for k, v in thc_cnt_gpu.items()}
    thc_hz_cpu = {k: (thc_counts_cpu[k] / (mn_sizes[k] * bin_s)).astype(np.float32) for k in thc_ro}
    fe_hz_cpu = {k: (v / bin_s).cpu().numpy().astype(np.float32) for k, v in fe_gpu.items()}
    pop_hz = (pop_acc / ((st_tot - st_burn) * dt * 1e-3)).cpu().numpy().astype(np.float64)

    rng_null = np.random.default_rng(seed + 9000)
    res_odn1 = _analyze_drive(thc_hz_cpu, thc_counts_cpu, mn_sizes, fe_hz_cpu, pop_hz, 0, n_reps, rng_null)
    res_both = _analyze_drive(thc_hz_cpu, thc_counts_cpu, mn_sizes, fe_hz_cpu, pop_hz, n_reps, B, rng_null)

    b = res_both
    print(
        f"  [{label:16s}] oDN1+BDN2: ThC={b['thc_hz_mean']:4.1f}Hz pop={b['pop_hz_mean']:.2f} "
        f"| tri_mean={b['tripod_mean_hz']:+5.1f} (A>B:{b['polarity_A_gt_B_lanes']}/8) "
        f"| cyc={b['tripod_full_cycles_mean']:4.1f} AC={b['tripod_autocorr_peak_r_mean']:+.3f}@{b['tripod_autocorr_peak_hz_mean']:4.1f}Hz "
        f"| FFT={b['tripod_fft_3_15hz_mean']:.3f} vs null={b['tripod_null_fft_3_15hz_mean']:.3f} (p={b['tripod_fft_vs_renewal_null']['p']:.2e}) "
        f"| pr={b['thc_pro_ret_r0_mean']:+.3f} LR={b['thc_lr_contra_r0_mean']:+.3f} T13={b['thc_ipsi_t1_t3_r0_mean']:+.3f}",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "delta_g_sfa": delta_g_sfa,
        "g_ih_max": g_ih_max,
        "oDN1_only": res_odn1,
        "oDN1_plus_BDN2": res_both,
        # Exact lossless [175, 16] integer spike counts for offline audit/animation
        "raw_thc_counts_10ms": {k: v.tolist() for k, v in thc_counts_cpu.items()},
        "thc_pool_sizes": mn_sizes,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.03b] Loading MaleCNS v1.0 min_w=1 + Job 55 VNC rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    j52 = load_job52_embodied_rosters(id_to_idx)

    vi_bids = j55["vnc_counts_summary"]["vnc_intrinsic"]["bodyIds"]
    vi_idx = np.array(sorted({id_to_idx[int(b)] for b in vi_bids if int(b) in id_to_idx}), dtype=np.int64)
    vm_idx = np.where(raw["node_superclass"] == "vnc_motor")[0].astype(np.int64)
    vnc_sfa_ih_idx = np.unique(np.concatenate([vi_idx, vm_idx])).astype(np.int64)

    dp = j55["vnc_intrinsic_half_center_audit"]["descending_projections"]
    odn1_idx = np.array(sorted({id_to_idx[int(b)] for b in (dp["oDN1"]["roster"]["L"] + dp["oDN1"]["roster"]["R"]) if int(b) in id_to_idx}), dtype=np.int64)
    bdn2_idx = np.array(sorted({id_to_idx[int(b)] for b in (dp["BDN2"]["roster"]["L"] + dp["BDN2"]["roster"]["R"]) if int(b) in id_to_idx}), dtype=np.int64)

    fp_mn = j55["full_3dof_leg_mn_rosters"]["flat_pools"]
    thc_ro: dict[str, torch.Tensor] = {}
    fe_ro: dict[str, torch.Tensor] = {}
    for leg, jleg in zip(LEGS, JOB55_LEGS):
        tp_b = fp_mn[f"{jleg}_ThC_flexor_protract"]["bodyIds"]
        tr_b = fp_mn[f"{jleg}_ThC_extensor_retract"]["bodyIds"]
        thc_ro[f"{leg}_thc_pro"] = torch.tensor(sorted({id_to_idx[int(b)] for b in tp_b if int(b) in id_to_idx}), dtype=torch.int64, device=dev)
        thc_ro[f"{leg}_thc_ret"] = torch.tensor(sorted({id_to_idx[int(b)] for b in tr_b if int(b) in id_to_idx}), dtype=torch.int64, device=dev)
        fe_ro[f"{leg}_flex"] = torch.from_numpy(j52["mn"][f"{leg}_flex"]).to(dev)
        fe_ro[f"{leg}_ext"] = torch.from_numpy(j52["mn"][f"{leg}_ext"]).to(dev)

    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    arms = [
        _run_arm(sfa, ih, n, csrs, vnc_sfa_ih_idx, odn1_idx, bdn2_idx, thc_ro, fe_ro, dev, seed=3601 + i * 17)
        for i, (sfa, ih) in enumerate(SWEEP_GRID)
    ]

    # Strict Job 56 pass target: ThC >= 20 Hz, pop < 5 Hz, >2 full cycles / 1.75 s,
    # T1-T3 r > +0.25, LR r < -0.25, FFT above renewal null p < 0.001
    passing_arms = []
    for a in arms:
        for dk in ("oDN1_only", "oDN1_plus_BDN2"):
            d_ = a[dk]
            if (
                d_["thc_hz_mean"] >= 20.0
                and d_["pop_hz_mean"] < 5.0
                and d_["tripod_full_cycles_mean"] > 2.0
                and d_["thc_ipsi_t1_t3_r0_mean"] > 0.25
                and d_["thc_lr_contra_r0_mean"] < -0.25
                and d_["tripod_fft_vs_renewal_null"]["diff"] > 0.0
                and d_["tripod_fft_vs_renewal_null"]["p"] < 0.001
            ):
                passing_arms.append(f"{a['label']}:{dk}")

    out = {
        "schema_version": "exp_v3_03b_v1",
        "dataset": "malecns_v1.0_traced_only",
        "params": {
            "g_unit_e": GE, "g_unit_i": GI,
            "tau_sfa_gen_ms": 120.0, "E_k": -75.0,
            "tau_ih_ms": 80.0, "v_ih_half": -56.0, "k_ih_mv": 4.0, "E_h": -30.0,
            "dur_ms": DUR_MS, "burn_ms": BURN_MS, "bin_ms": BIN_MS, "n_bins": 175,
            "hyst_hz": HYST_HZ, "n_null_draws": N_NULL_DRAWS,
            "oDN1_hz": 250.0, "BDN2_hz": 200.0,
        },
        "arms": arms,
        "summary": {
            "passing_arms": passing_arms,
            "cyclic_tripod_proven": bool(len(passing_arms) > 0),
            "verdict": "PASS" if passing_arms else "FAIL",
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.03b] VERDICT={out['summary']['verdict']} (passing={passing_arms}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
