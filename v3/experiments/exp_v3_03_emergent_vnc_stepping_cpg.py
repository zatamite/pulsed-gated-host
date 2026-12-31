"""Volume 3 V3.1 (exp_v3_03): Emergent VNC Stepping Rhythm From Pure Constant DC Drive.

Tests whether adding intrinsic, literature-motivated *Drosophila* burst/rebound channels
(`Slowpoke` K_Ca SFA with E_k=-75 mV + `I_h` HCN rebound with E_h=-30 mV, v_half=-56 mV)
uniformly to `vnc_intrinsic + vnc_motor` causes emergent 3-15 Hz alternating stepping rhythms
strictly from pure constant DC descending drive (`oDN1` and `oDN1 + BDN2`).

ZERO oscillating inputs, ZERO Python sine-wave CPGs, ZERO if/else phase switches,
ZERO per-edge weight edits, ZERO backprop, ZERO DC subtraction.

Uses exact Job 55 rosters (`audit_v3_job55_vnc_cpg_and_rosters_mac.json`).
Sweep: `(delta_g_sfa, g_ih_max)` in {(0,0), (0.8,0), (0.8,0.8), (1.5,1.5), (2.5,2.5), (3.5,3.5)}.
Each arm runs `B=16` (`8` lanes constant `oDN1 250 Hz` + `8` lanes constant `oDN1 250 + BDN2 200 Hz`)
for `2,000 ms` (`dt=0.1 ms`; burn-in `250 ms`, analyzed in `10 ms` bins).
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
OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_03_emergent_vnc_stepping_cpg.json"

GE = 0.0053
GI = 0.0080
DUR_MS = 2000.0
BURN_MS = 250.0
BIN_MS = 10.0
LEGS = ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R")
JOB55_LEGS = ("T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R")

SWEEP_GRID: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.8, 0.0),
    (0.8, 0.8),
    (1.5, 1.5),
    (2.5, 2.5),
    (3.5, 3.5),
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


def _fft_band_metrics(x: np.ndarray, bin_ms: float = BIN_MS) -> tuple[float, float]:
    """Return (3-15 Hz band power fraction of 0.5-30 Hz, peak frequency in 3-15 Hz)."""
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
    band_p = float(psd[band_m].sum())
    pk_hz = float(freqs[band_m][int(np.argmax(psd[band_m]))])
    return float(band_p / tot_p), pk_hz


def _analyze_drive_lanes(
    traces: dict[str, np.ndarray],
    pop_hz: np.ndarray,
    b0: int,
    b1: int,
) -> dict[str, Any]:
    """traces[name] has shape [n_bins, B] in Hz."""
    n_lanes = b1 - b0
    lane_band_frac: list[float] = []
    lane_peak_hz: list[float] = []
    lane_fe_r0: list[float] = []
    lane_fe_rmin: list[float] = []
    lane_lr_r0: list[float] = []
    lane_ipsi_adj_r0: list[float] = []
    lane_ipsi_13_r0: list[float] = []
    lane_mn_mean_hz: list[float] = []
    lane_pre_mean_hz: list[float] = []

    per_leg_rates: dict[str, float] = {}
    for leg in LEGS:
        per_leg_rates[f"{leg}_flex_hz"] = float(traces[f"{leg}_flex"][:, b0:b1].mean())
        per_leg_rates[f"{leg}_ext_hz"] = float(traces[f"{leg}_ext"][:, b0:b1].mean())
        per_leg_rates[f"{leg}_flex_pre_hz"] = float(traces[f"{leg}_fpre"][:, b0:b1].mean())
        per_leg_rates[f"{leg}_ext_pre_hz"] = float(traces[f"{leg}_epre"][:, b0:b1].mean())

    max_lag = 10  # +/- 100 ms
    for lane in range(b0, b1):
        bf_list, pk_list, fe0_list, femin_list, mn_hz_list, pre_hz_list = [], [], [], [], [], []
        sm_flex: dict[str, np.ndarray] = {}
        sm_ext: dict[str, np.ndarray] = {}
        for leg in LEGS:
            fl = traces[f"{leg}_flex"][:, lane].astype(np.float64)
            ex = traces[f"{leg}_ext"][:, lane].astype(np.float64)
            mn_hz_list.append(0.5 * (float(fl.mean()) + float(ex.mean())))
            pre_hz_list.append(0.5 * (float(traces[f"{leg}_fpre"][:, lane].mean()) + float(traces[f"{leg}_epre"][:, lane].mean())))
            bf, pk = _fft_band_metrics(fl - ex)
            bf_list.append(bf)
            pk_list.append(pk)
            sf = _smooth_gauss(fl)
            se = _smooth_gauss(ex)
            sm_flex[leg] = sf
            sm_ext[leg] = se
            fe0_list.append(_safe_corr(sf, se))
            r_lags = [_safe_corr(sf[max_lag:-max_lag], se[max_lag + lg: len(se) - max_lag + lg]) for lg in range(-max_lag, max_lag + 1)]
            femin_list.append(float(min(r_lags)))

        lr_list = [
            _safe_corr(sm_flex["T1L"], sm_flex["T1R"]),
            _safe_corr(sm_flex["T2L"], sm_flex["T2R"]),
            _safe_corr(sm_flex["T3L"], sm_flex["T3R"]),
        ]
        adj_list = [
            _safe_corr(sm_flex["T1L"], sm_flex["T2L"]),
            _safe_corr(sm_flex["T2L"], sm_flex["T3L"]),
            _safe_corr(sm_flex["T1R"], sm_flex["T2R"]),
            _safe_corr(sm_flex["T2R"], sm_flex["T3R"]),
        ]
        t13_list = [
            _safe_corr(sm_flex["T1L"], sm_flex["T3L"]),
            _safe_corr(sm_flex["T1R"], sm_flex["T3R"]),
        ]
        lane_band_frac.append(float(np.mean(bf_list)))
        lane_peak_hz.append(float(np.mean(pk_list)))
        lane_fe_r0.append(float(np.mean(fe0_list)))
        lane_fe_rmin.append(float(np.mean(femin_list)))
        lane_lr_r0.append(float(np.mean(lr_list)))
        lane_ipsi_adj_r0.append(float(np.mean(adj_list)))
        lane_ipsi_13_r0.append(float(np.mean(t13_list)))
        lane_mn_mean_hz.append(float(np.mean(mn_hz_list)))
        lane_pre_mean_hz.append(float(np.mean(pre_hz_list)))

    # Premotor band power check (flex_pre - ext_pre)
    pre_bf = []
    for lane in range(b0, b1):
        for leg in LEGS:
            bf, _ = _fft_band_metrics(traces[f"{leg}_fpre"][:, lane] - traces[f"{leg}_epre"][:, lane])
            pre_bf.append(bf)

    # Job 55 ThC protraction/retraction MN pool metrics (BDN2's strongest MN target)
    thc_bf_lanes, thc_pk_lanes, thc_pr_r0_lanes, thc_lr_r0_lanes, thc_adj_r0_lanes, thc_13_r0_lanes, thc_hz_lanes = [], [], [], [], [], [], []
    for leg in LEGS:
        per_leg_rates[f"{leg}_thc_pro_hz"] = float(traces[f"{leg}_thc_pro"][:, b0:b1].mean())
        per_leg_rates[f"{leg}_thc_ret_hz"] = float(traces[f"{leg}_thc_ret"][:, b0:b1].mean())
    for lane in range(b0, b1):
        bfl, pkl, prl, hzl = [], [], [], []
        sm_pro: dict[str, np.ndarray] = {}
        for leg in LEGS:
            pr = traces[f"{leg}_thc_pro"][:, lane].astype(np.float64)
            rt = traces[f"{leg}_thc_ret"][:, lane].astype(np.float64)
            hzl.append(0.5 * (float(pr.mean()) + float(rt.mean())))
            bf, pk = _fft_band_metrics(pr - rt)
            bfl.append(bf)
            pkl.append(pk)
            spr = _smooth_gauss(pr)
            srt = _smooth_gauss(rt)
            sm_pro[leg] = spr
            prl.append(_safe_corr(spr, srt))
        thc_bf_lanes.append(float(np.mean(bfl)))
        thc_pk_lanes.append(float(np.mean(pkl)))
        thc_pr_r0_lanes.append(float(np.mean(prl)))
        thc_hz_lanes.append(float(np.mean(hzl)))
        thc_lr_r0_lanes.append(float(np.mean([_safe_corr(sm_pro["T1L"], sm_pro["T1R"]), _safe_corr(sm_pro["T2L"], sm_pro["T2R"]), _safe_corr(sm_pro["T3L"], sm_pro["T3R"])])))
        thc_adj_r0_lanes.append(float(np.mean([_safe_corr(sm_pro["T1L"], sm_pro["T2L"]), _safe_corr(sm_pro["T2L"], sm_pro["T3L"]), _safe_corr(sm_pro["T1R"], sm_pro["T2R"]), _safe_corr(sm_pro["T2R"], sm_pro["T3R"])])))
        thc_13_r0_lanes.append(float(np.mean([_safe_corr(sm_pro["T1L"], sm_pro["T3L"]), _safe_corr(sm_pro["T1R"], sm_pro["T3R"])])))

    return {
        "n_lanes": n_lanes,
        "pop_hz_mean": float(pop_hz[b0:b1].mean()),
        "mn_mean_hz": float(np.mean(lane_mn_mean_hz)),
        "premotor_mean_hz": float(np.mean(lane_pre_mean_hz)),
        "fft_3_15hz_frac_mean": float(np.mean(lane_band_frac)),
        "fft_3_15hz_frac_sd": float(np.std(lane_band_frac, ddof=1)),
        "fft_3_15hz_frac_trials": lane_band_frac,
        "peak_hz_mean": float(np.mean(lane_peak_hz)),
        "premotor_fft_3_15hz_frac_mean": float(np.mean(pre_bf)),
        "flex_ext_r0_mean": float(np.mean(lane_fe_r0)),
        "flex_ext_r0_sd": float(np.std(lane_fe_r0, ddof=1)),
        "flex_ext_r0_trials": lane_fe_r0,
        "flex_ext_rmin_mean": float(np.mean(lane_fe_rmin)),
        "lr_contra_r0_mean": float(np.mean(lane_lr_r0)),
        "ipsi_adj_t12_t23_r0_mean": float(np.mean(lane_ipsi_adj_r0)),
        "ipsi_t1_t3_r0_mean": float(np.mean(lane_ipsi_13_r0)),
        "thc_mean_hz": float(np.mean(thc_hz_lanes)),
        "thc_fft_3_15hz_frac_mean": float(np.mean(thc_bf_lanes)),
        "thc_fft_3_15hz_frac_sd": float(np.std(thc_bf_lanes, ddof=1)),
        "thc_fft_3_15hz_frac_trials": thc_bf_lanes,
        "thc_peak_hz_mean": float(np.mean(thc_pk_lanes)),
        "thc_pro_ret_r0_mean": float(np.mean(thc_pr_r0_lanes)),
        "thc_pro_ret_r0_sd": float(np.std(thc_pr_r0_lanes, ddof=1)),
        "thc_pro_ret_r0_trials": thc_pr_r0_lanes,
        "thc_lr_contra_r0_mean": float(np.mean(thc_lr_r0_lanes)),
        "thc_ipsi_adj_t12_t23_r0_mean": float(np.mean(thc_adj_r0_lanes)),
        "thc_ipsi_t1_t3_r0_mean": float(np.mean(thc_13_r0_lanes)),
        "per_leg_rates_hz": per_leg_rates,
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
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    seed: int = 3501,
) -> dict[str, Any]:
    label = f"sfa_{delta_g_sfa:.1f}_ih_{g_ih_max:.1f}"
    n_reps = 8
    B = n_reps * 2  # [0:8] oDN1_only (250 Hz), [8:16] oDN1 (250 Hz) + BDN2 (200 Hz)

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

    # Pure CONSTANT DC Poisson drive — ZERO oscillation, ZERO phase cues!
    poi_idx_np = np.concatenate([odn1_idx, bdn2_idx]).astype(np.int64)
    rates = np.zeros((len(poi_idx_np), B), dtype=np.float32)
    rates[:len(odn1_idx), :] = 250.0
    rates[len(odn1_idx):, n_reps:] = 200.0
    pi, pp = sim.configure_poisson_inputs(torch.from_numpy(poi_idx_np).to(dev), torch.from_numpy(rates).to(dev))

    dt = params.dt
    st_tot = int(round(DUR_MS / dt))
    st_burn = int(round(BURN_MS / dt))
    bin_steps = int(round(BIN_MS / dt))
    n_bins = (st_tot - st_burn) // bin_steps
    bin_dur_s = bin_steps * dt * 1e-3

    ro_keys = list(ro.keys())
    traces_gpu = {k: torch.zeros((n_bins, B), dtype=torch.float32, device=dev) for k in ro_keys}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(st_tot):
        spk = sim.step(pi, pp)
        if st >= st_burn:
            bi = (st - st_burn) // bin_steps
            if bi < n_bins:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k in ro_keys:
                    traces_gpu[k][bi].add_(sf.index_select(0, ro[k]).mean(0))

    traces_cpu = {k: (v / bin_dur_s).cpu().numpy().astype(np.float32) for k, v in traces_gpu.items()}
    pop_hz = (pop_acc / ((st_tot - st_burn) * dt * 1e-3)).cpu().numpy().astype(np.float64)

    res_odn1 = _analyze_drive_lanes(traces_cpu, pop_hz, 0, n_reps)
    res_both = _analyze_drive_lanes(traces_cpu, pop_hz, n_reps, B)

    print(
        f"  [{label:16s}] oDN1: MN={res_odn1['mn_mean_hz']:4.1f}Hz pre={res_odn1['premotor_mean_hz']:4.1f}Hz "
        f"FFT={res_odn1['fft_3_15hz_frac_mean']:.3f} pk={res_odn1['peak_hz_mean']:4.1f} FE={res_odn1['flex_ext_r0_mean']:+.3f} "
        f"ThC={res_odn1['thc_mean_hz']:4.1f}Hz(r={res_odn1['thc_pro_ret_r0_mean']:+.3f}) | "
        f"oDN1+BDN2: MN={res_both['mn_mean_hz']:4.1f}Hz FFT={res_both['fft_3_15hz_frac_mean']:.3f} "
        f"FE={res_both['flex_ext_r0_mean']:+.3f} ThC={res_both['thc_mean_hz']:4.1f}Hz(r={res_both['thc_pro_ret_r0_mean']:+.3f}, "
        f"FFT={res_both['thc_fft_3_15hz_frac_mean']:.3f}) LR={res_both['lr_contra_r0_mean']:+.3f} pop={res_both['pop_hz_mean']:.2f}",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "delta_g_sfa": delta_g_sfa,
        "g_ih_max": g_ih_max,
        "oDN1_only": res_odn1,
        "oDN1_plus_BDN2": res_both,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    print("[V3.03] Loading MaleCNS v1.0 min_w=1 + Job 55 VNC half-center rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    j52 = load_job52_embodied_rosters(id_to_idx)

    # Exact VNC intrinsic + motor bodies for uniform SFA + I_h
    vi_bids = j55["vnc_counts_summary"]["vnc_intrinsic"]["bodyIds"]
    vi_idx = np.array(sorted({id_to_idx[int(b)] for b in vi_bids if int(b) in id_to_idx}), dtype=np.int64)
    vm_idx = np.where(raw["node_superclass"] == "vnc_motor")[0].astype(np.int64)
    vnc_sfa_ih_idx = np.unique(np.concatenate([vi_idx, vm_idx])).astype(np.int64)

    dp = j55["vnc_intrinsic_half_center_audit"]["descending_projections"]
    odn1_bids = dp["oDN1"]["roster"]["L"] + dp["oDN1"]["roster"]["R"]
    bdn2_bids = dp["BDN2"]["roster"]["L"] + dp["BDN2"]["roster"]["R"]
    odn1_idx = np.array(sorted({id_to_idx[int(b)] for b in odn1_bids if int(b) in id_to_idx}), dtype=np.int64)
    bdn2_idx = np.array(sorted({id_to_idx[int(b)] for b in bdn2_bids if int(b) in id_to_idx}), dtype=np.int64)

    ro: dict[str, torch.Tensor] = {}
    hc = j55["vnc_intrinsic_half_center_audit"]["per_leg_half_centers"]
    fp_mn = j55["full_3dof_leg_mn_rosters"]["flat_pools"]
    for leg, jleg in zip(LEGS, JOB55_LEGS):
        ro[f"{leg}_flex"] = torch.from_numpy(j52["mn"][f"{leg}_flex"]).to(dev)
        ro[f"{leg}_ext"] = torch.from_numpy(j52["mn"][f"{leg}_ext"]).to(dev)
        fp_b = hc[jleg]["flex_pre"]["exclusive_bodyIds"]
        ep_b = hc[jleg]["ext_pre"]["exclusive_bodyIds"]
        ro[f"{leg}_fpre"] = torch.tensor(sorted({id_to_idx[int(b)] for b in fp_b if int(b) in id_to_idx}), dtype=torch.int64, device=dev)
        ro[f"{leg}_epre"] = torch.tensor(sorted({id_to_idx[int(b)] for b in ep_b if int(b) in id_to_idx}), dtype=torch.int64, device=dev)
        tp_b = fp_mn[f"{jleg}_ThC_flexor_protract"]["bodyIds"]
        tr_b = fp_mn[f"{jleg}_ThC_extensor_retract"]["bodyIds"]
        ro[f"{leg}_thc_pro"] = torch.tensor(sorted({id_to_idx[int(b)] for b in tp_b if int(b) in id_to_idx}), dtype=torch.int64, device=dev)
        ro[f"{leg}_thc_ret"] = torch.tensor(sorted({id_to_idx[int(b)] for b in tr_b if int(b) in id_to_idx}), dtype=torch.int64, device=dev)

    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)
    print(
        f"[V3.03] vnc_intrinsic={len(vi_idx)}, vnc_motor={len(vm_idx)}, union={len(vnc_sfa_ih_idx)} "
        f"| oDN1={len(odn1_idx)}, BDN2={len(bdn2_idx)}",
        flush=True,
    )

    arms = [
        _run_arm(sfa, ih, n, csrs, vnc_sfa_ih_idx, odn1_idx, bdn2_idx, ro, dev, seed=3501 + i)
        for i, (sfa, ih) in enumerate(SWEEP_GRID)
    ]

    # Compare every active arm vs (0.0, 0.0) OFF control on both drives
    ctrl = arms[0]
    stats_vs_ctrl: dict[str, Any] = {}
    for arm in arms[1:]:
        sd = {}
        for dk in ("oDN1_only", "oDN1_plus_BDN2"):
            sd[dk] = {
                "fft_3_15hz_vs_ctrl": welch_or_exact(arm[dk]["fft_3_15hz_frac_trials"], ctrl[dk]["fft_3_15hz_frac_trials"]),
                "flex_ext_r0_vs_ctrl": welch_or_exact(arm[dk]["flex_ext_r0_trials"], ctrl[dk]["flex_ext_r0_trials"]),
                "thc_fft_3_15hz_vs_ctrl": welch_or_exact(arm[dk]["thc_fft_3_15hz_frac_trials"], ctrl[dk]["thc_fft_3_15hz_frac_trials"]),
                "thc_pro_ret_r0_vs_ctrl": welch_or_exact(arm[dk]["thc_pro_ret_r0_trials"], ctrl[dk]["thc_pro_ret_r0_trials"]),
            }
        stats_vs_ctrl[arm["label"]] = sd

    # Honest emergent rhythm criterion:
    # (1) MN active (>= 1.0 Hz), (2) pop < 10 Hz, (3) FFT 3-15 Hz band > ctrl at p < 0.001,
    # (4) flex_ext_r0 < -0.15 OR strongly more anti-phase than ctrl (diff < -0.15, p < 0.001)
    emergent_pass = []
    thc_emergent_pass = []
    for arm in arms[1:]:
        for dk in ("oDN1_only", "oDN1_plus_BDN2"):
            a = arm[dk]
            st_f = stats_vs_ctrl[arm["label"]][dk]["fft_3_15hz_vs_ctrl"]
            st_r = stats_vs_ctrl[arm["label"]][dk]["flex_ext_r0_vs_ctrl"]
            if (
                a["mn_mean_hz"] >= 1.0
                and a["pop_hz_mean"] < 10.0
                and st_f["diff"] > 0.0
                and st_f["p"] < 0.001
                and (a["flex_ext_r0_mean"] < -0.15 or (st_r["diff"] < -0.15 and st_r["p"] < 0.001))
            ):
                emergent_pass.append(f"{arm['label']}:{dk}")
            st_tf = stats_vs_ctrl[arm["label"]][dk]["thc_fft_3_15hz_vs_ctrl"]
            st_tr = stats_vs_ctrl[arm["label"]][dk]["thc_pro_ret_r0_vs_ctrl"]
            if (
                a["thc_mean_hz"] >= 1.0
                and a["pop_hz_mean"] < 10.0
                and st_tf["diff"] > 0.0
                and st_tf["p"] < 0.001
                and (a["thc_pro_ret_r0_mean"] < -0.15 or (st_tr["diff"] < -0.15 and st_tr["p"] < 0.001))
            ):
                thc_emergent_pass.append(f"{arm['label']}:{dk}")

    out = {
        "schema_version": "exp_v3_03_v1",
        "dataset": "malecns_v1.0_traced_only",
        "job55_source": str(JOB55_JSON.name),
        "params": {
            "g_unit_e": GE, "g_unit_i": GI,
            "tau_sfa_gen_ms": 120.0, "E_k": -75.0,
            "tau_ih_ms": 80.0, "v_ih_half": -56.0, "k_ih_mv": 4.0, "E_h": -30.0,
            "dur_ms": DUR_MS, "burn_ms": BURN_MS, "bin_ms": BIN_MS,
            "oDN1_hz": 250.0, "BDN2_hz": 200.0,
            "n_vnc_intrinsic": int(len(vi_idx)),
            "n_vnc_motor": int(len(vm_idx)),
            "n_sfa_ih_union": int(len(vnc_sfa_ih_idx)),
        },
        "arms": arms,
        "stats_vs_off_ctrl": stats_vs_ctrl,
        "summary": {
            "emergent_pass_arms": emergent_pass,
            "thc_emergent_pass_arms": thc_emergent_pass,
            "any_emergent_stepping": bool(len(emergent_pass) > 0 or len(thc_emergent_pass) > 0),
            "verdict": "PASS" if (len(emergent_pass) > 0 or len(thc_emergent_pass) > 0) else "FAIL",
        },
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.03] VERDICT={out['summary']['verdict']} (passed={emergent_pass}) | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
