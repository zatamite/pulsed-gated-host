"""Arc 4.5 Experiment 5 (Gate G_4_5): Cross-Specimen Unsupervised Local Baseline Adaptation.

Directly tests the root cause discovered in `src/mb_plasticity.py`: legacy `keyed_local_mbon_pe`
subtracts only `0.8 * d_slow`, leaving a permanent 20% tonic leak (exceeding `dan_burst_thresh=0.10`
under MaleCNS's 54.84 Hz tonic PPL1 wash).

Runs the EXACT Arc 2 `eghh04` (MaleCNS v1.0 r2_f5_parity) or `eghh02` (FlyWire v783) B=32 (N=8/arm)
protocol across 4 ablation arms with ZERO moved goalposts:
  0. keyed_bidir_nogate
  1. keyed_local_mbon_pe             (legacy 0.8 * d_slow, r_half = 6.0 Hz)
  2. keyed_local_mbon_pe_full_adapt  (1.0 * d_slow, r_half = 6.0 Hz)
  3. keyed_local_mbon_pe_auto_rhalf  (1.0 * d_slow, r_half = clamp(r_pred, min=3.0 Hz))

Pre-registered gates (UNCHANGED female-calibrated cutoffs):
  - MaleCNS: G_M0 (maxJ < 0.25), G_M1 (P1>=0.15 & RevMean>=0.15 & max|w|<500),
             G_M2 (B2dL2 < 0.08 AND Welch p < 0.01 vs nogate),
             G_M3_no_rigidity (RevMean >= 0.90 * legacy OR p >= 0.05 vs legacy, Ret% >= 85%).
  - v783:    G_V0 (stage0 PASS), G_V1 (P1/RevMean>=0.15, Ret%>=85%),
             G_V2 (B2dL2 < 0.04 AND Welch p < 0.01 vs nogate),
             G_V3 (MN9_L Bitter suppression >= 90%).

Saves:
  - results/arc4/exp_a4_05_{specimen}_local_adapt.json
  - results/arc4/exp_a4_05_{specimen}_local_adapt.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats as sp_stats
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("", "experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import eghh02_local_mismatch_gate as e2
import eghh04_malecns_replication as e4
from src.connectome import PlasticEdgeSet, _scipy_csr_to_torch_csr, load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import GradedAPLFeedback, MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

OUT_DIR = REPO_ROOT / "results" / "arc4"
ARMS_4 = [
    "keyed_bidir_nogate",
    "keyed_local_mbon_pe",
    "keyed_local_mbon_pe_full_adapt",
    "keyed_local_mbon_pe_auto_rhalf",
]
SHORT_LABELS = ["nogate", "legacy\n(0.8·ds)", "full_adapt\n(1.0·ds)", "auto_rhalf\n(1.0·ds+rp)"]
LANE_POLICIES_32 = [a for a in ARMS_4 for _ in range(8)]


def _stat_dict(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    c0, c1 = a[0::2], a[1::2]
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "c0_mean": float(c0.mean()) if c0.size else 0.0,
        "c1_mean": float(c1.mean()) if c1.size else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "vals": [float(x) for x in a.tolist()],
    }


def _welch(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 0.0))
    diff = ma - mb
    d = 0.0 if (psd < 1e-12 and abs(diff) < 1e-12) else (diff / psd if psd >= 1e-12 else math.copysign(1e6, diff))
    if va < 1e-24 and vb < 1e-24:
        p = 1.0 if abs(diff) < 1e-12 else 0.0
    else:
        p = float(sp_stats.ttest_ind(a, b, equal_var=False).pvalue)
    c0_diff = float(a[0::2].mean() - b[0::2].mean())
    c1_diff = float(a[1::2].mean() - b[1::2].mean())
    same_sign = bool((c0_diff * c1_diff) > 0.0 or (abs(c0_diff) < 1e-12 and abs(c1_diff) < 1e-12))
    loo_ps = []
    if len(a) >= 3 and len(b) >= 3:
        for i in range(len(a)):
            aa = np.delete(a, i)
            if aa.var(ddof=1) < 1e-24 and vb < 1e-24:
                loo_ps.append(1.0 if abs(aa.mean() - mb) < 1e-12 else 0.0)
            else:
                loo_ps.append(float(sp_stats.ttest_ind(aa, b, equal_var=False).pvalue))
    return {
        "a_mean": ma, "b_mean": mb, "diff": diff, "p_value": p, "cohens_d": d,
        "c0_diff": c0_diff, "c1_diff": c1_diff, "clone_same_sign": same_sign,
        "max_loo_p": float(max(loo_ps)) if loo_ps else p,
    }


def _make_plot(specimen: str, payload: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
    fig.patch.set_facecolor("white")
    arm_sum = payload["arm_summaries"]
    cols = ["#dc2626", "#f59e0b", "#059669", "#2563eb"]
    x = np.arange(4)
    xs = np.arange(5)
    cutoff = 0.08 if specimen == "malecns" else 0.04
    title_sp = "MaleCNS v1.0 r2_f5_parity" if specimen == "malecns" else "FlyWire v783"

    ax = axes[0, 0]
    for i, r in enumerate(arm_sum):
        m = np.array([r[k]["mean"] for k in ("p1", "p2", "p3", "p4", "p5")])
        s = np.array([r[k]["sd"] for k in ("p1", "p2", "p3", "p4", "p5")])
        ax.plot(xs, m, marker="o", lw=2.1, color=cols[i], label=ARMS_4[i])
        ax.fill_between(xs, m - s, m + s, color=cols[i], alpha=0.14)
    ax.axhline(0.15, color="#111827", ls="--", lw=0.9)
    ax.axhline(0.0, color="#111827", ls=":", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(["P1\n(Acq)", "P2\n(Wash)", "P3\n(Rev1)", "P4\n(Rev2)", "P5\n(Rev3)"])
    ax.set_ylabel("Contingency Score")
    ax.set_title(f"{title_sp}: 5-Epoch Trajectory (Mean ± SD)", fontweight="bold")
    ax.legend(fontsize=7.3); ax.grid(alpha=0.28)

    ax = axes[0, 1]
    b2m = [r["b2_drift_delta"]["mean"] for r in arm_sum]
    b2s = [r["b2_drift_delta"]["sd"] for r in arm_sum]
    bars = ax.bar(x, b2m, 0.58, yerr=b2s, capsize=3.5, color=cols, alpha=0.88)
    ax.axhline(cutoff, color="#dc2626", ls="--", lw=1.3, label=f"Unchanged Gate (< {cutoff:.2f})")
    for b, v in zip(bars, b2m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(SHORT_LABELS, fontsize=8.3)
    ax.set_ylabel("Block 2 Wash L2 Weight Drift (B2dL2)")
    ax.set_title("5,000 ms Un-Baselined Wash Drift (Lower = Better)", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.28)

    ax = axes[1, 0]
    w = 0.34
    gm = [r["b2_mean_g_mbon"]["mean"] for r in arm_sum]
    dfm = [r["abs_dval_f_p2"]["mean"] for r in arm_sum]
    ax.bar(x - w / 2, gm, w, color="#475569", label="Mean Gate-Open (G_B2)")
    ax.bar(x + w / 2, dfm, w, color="#7c3aed", label="Distractor |dVal_F| P2")
    ax.set_xticks(x); ax.set_xticklabels(SHORT_LABELS, fontsize=8.3)
    ax.set_ylabel("Fraction / |ΔValence|")
    ax.set_title("Wash Gate-Open Fraction & Distractor Bleed", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.28)

    ax = axes[1, 1]
    revm = [r["rev_mean"]["mean"] for r in arm_sum]
    revs = [r["rev_mean"]["sd"] for r in arm_sum]
    retm = [r["ret_ratio_mean"] for r in arm_sum]
    ax.bar(x - w / 2, revm, w, yerr=revs, capsize=3, color="#0284c7", label="RevMean (P3–P5)")
    ax.bar(x + w / 2, retm, w, color="#16a34a", label="Ret Ratio (P2/P1)")
    ax.axhline(0.85, color="#16a34a", ls="--", lw=0.9, label="Ret ≥ 0.85")
    ax.axhline(0.15, color="#0284c7", ls=":", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(SHORT_LABELS, fontsize=8.3)
    ax.set_ylabel("Score / Ratio")
    ax.set_title("Reversal Strength & Post-Wash Retention", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.28)

    fig.suptitle(
        f"Arc 4.5 exp_a4_05 — Cross-Specimen Local Adaptation ({title_sp}, B=32, N=8/arm)",
        fontsize=12.0, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_malecns(device: torch.device, seed: int) -> dict[str, Any]:
    B = 32
    w_syn, t_delay, eta, tau_e, iti_ms, active_ms, n_cycles = 0.320, 1.8, 4.5e-2, 80.0, 500.0, 400.0, 3
    odor_hz, dan_hz, wash_ms, wash_alpn_hz, beta_rec, bound_mult, alpha_norm = 200.0, 150.0, 5000.0, 5.0, 0.6, 2.5, 0.5
    apl_gain, tau_apl, stage0_ms, probe_ms = 0.0005, 5.0, 1000.0, 800.0

    mc = e4.load_malecns_v1(REPO_ROOT / "data" / "malecns_v1", w_syn=w_syn, device=device, min_weight=5.0, mute_non_ionotropic=True, mute_alln_ach=True)
    def _glom(gloms: list[str]) -> list[int]:
        return sorted({i for g in gloms for i in mc["glom_map"].get(g, [])})
    odor_d, odor_e, odor_f = _glom(e4.HELD_OUT_GLOMS["odor_d"]), _glom(e4.HELD_OUT_GLOMS["odor_e"]), _glom(e4.HELD_OUT_GLOMS["odor_f"])
    bg_alpn = [i for i in mc["alpn_ranked"] if i not in set(odor_d + odor_e + odor_f)]
    cues = {"odor_d": odor_d, "odor_e": odor_e, "odor_f": odor_f}
    lif = LIFParams(w_syn=w_syn, t_delay=t_delay)

    s0 = e4.run_stage0_odors(mc["W_csr"], mc["n_neurons"], cues, mc, lif, device, seed, apl_gain=apl_gain, probe_ms=stage0_ms, dan_norm_hz=dan_hz, max_j_gate=0.25, odor_hz=odor_hz)
    v_pre = {k: s0["per_cue"][k]["valence"] for k in ("odor_d", "odor_e", "odor_f")}
    d_pam_base = float(min(0.90, max(v["d_pam_raw"] for v in s0["per_cue"].values()) + 0.05))
    d_ppl1_base = float(min(0.90, max(v["d_ppl1_raw"] for v in s0["per_cue"].values()) + 0.05))
    print(f"  [MaleCNS Stage 0] maxJ={s0['max_j']:.3f} ok={s0['ok']} d_base=({d_pam_base:.4f}, {d_ppl1_base:.4f})")

    kc_m = np.zeros(mc["n_neurons"], dtype=bool); kc_m[np.array(mc["kc_idx"], dtype=np.int32)] = True
    mb_m = np.zeros(mc["n_neurons"], dtype=bool); mb_m[np.array(mc["mbon_idx"], dtype=np.int32)] = True
    pm = kc_m[mc["csr_pre"]] & mb_m[mc["csr_post"]]
    fm = ~pm
    mat_f = sp.coo_matrix((mc["csr_counts"][fm] * w_syn, (mc["csr_post"][fm], mc["csr_pre"][fm])), shape=(mc["n_neurons"], mc["n_neurons"]), dtype=np.float32).tocsr()
    mat_f.sum_duplicates(); mat_f.sort_indices(); mat_f.eliminate_zeros()
    W_frozen = _scipy_csr_to_torch_csr(mat_f, device)
    del mat_f
    pe = PlasticEdgeSet(
        torch.from_numpy(mc["csr_pre"][pm].astype(np.int64)).to(device),
        torch.from_numpy(mc["csr_post"][pm].astype(np.int64)).to(device),
        torch.from_numpy((mc["csr_counts"][pm] * w_syn).astype(np.float32)).to(device),
        batch_size=B,
    )
    max_diff = verify_split_equivalence(mc["W_csr"], W_frozen, pe, mc["n_neurons"], B, device)
    del mc["W_csr"]
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(mc["n_neurons"], B, W_frozen, params=lif, plastic_edges=pe, device=device, seed=seed)
    apl = GradedAPLFeedback(mc["n_neurons"], B, mc["apl_l"], mc["apl_r"], mc["kc_idx"], mc["pre_raw"], mc["post_raw"], mc["cnt_raw"], w_syn=w_syn, apl_gain=apl_gain, tau_apl=tau_apl, dt=lif.dt, device=device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=mc["n_neurons"],
        pam_dan_idx=mc["pam_dan_top40"], ppl1_dan_idx=mc["ppl1_dan_idx"],
        mbon_all_idx=mc["mbon_idx"], mbon_pam_dom_idx=mc["pam_dom_idx"], mbon_ppl1_dom_idx=mc["ppl1_dom_idx"],
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=tau_e, eta=eta, beta_rec=beta_rec, bound_mult=bound_mult, w_syn=w_syn,
            dan_norm_hz=dan_hz, tau_fast=150.0, tau_pred=600.0, pe_thresh=0.55, k_pe=10.0,
            shuffle_seed=seed, d_pam_base=d_pam_base, d_ppl1_base=d_ppl1_base,
            tau_dan_slow=600.0, dan_burst_thresh=0.10, local_mbon_r_half=6.0,
        ),
        lane_policy_override=LANE_POLICIES_32,
    )
    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=mc["n_neurons"], lane_modes=["norm"] * B, params=HomeostasisParams(dt=lif.dt, alpha_norm=alpha_norm, homeo_interval_ms=10.0))
    pd_t = torch.tensor(mc["pam_dom_idx"], dtype=torch.int64, device=device)
    ld_t = torch.tensor(mc["ppl1_dom_idx"], dtype=torch.int64, device=device)

    all_poi = sorted(set(odor_d + odor_e + odor_f + bg_alpn + mc["pam_dan_top40"] + mc["ppl1_dan_idx"]))
    pos = {i: p for p, i in enumerate(all_poi)}

    def _pack_trial(ol: list[int], c0_r: str):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        for i in ol:
            r[pos[i], :] = odor_hz
        c1_r = "ppl1" if c0_r == "pam" else "pam"
        for b in range(B):
            rt = c1_r if (b % 2 == 1) else c0_r
            for i in (mc["pam_dan_top40"] if rt == "pam" else mc["ppl1_dan_idx"]):
                r[pos[i], b] = dan_hz
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)

    p_Dp, p_El = _pack_trial(odor_d, "pam"), _pack_trial(odor_e, "ppl1")
    p_Dl, p_Ep = _pack_trial(odor_d, "ppl1"), _pack_trial(odor_e, "pam")
    p_rest = sim.configure_poisson_inputs(all_poi, torch.zeros((len(all_poi), B), device=device), zero_refractory_on_active=True)
    wr = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    for i in odor_f:
        wr[pos[i], :] = odor_hz
    for i in bg_alpn:
        wr[pos[i], :] = wash_alpn_hz
    p_wash = sim.configure_poisson_inputs(all_poi, wr, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    def _run_block(trials, desc: str, bseed: int):
        tb = time.perf_counter()
        sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sim.rng.manual_seed(bseed)
        na, ni = int(round(active_ms / lif.dt)), int(round(iti_ms / lif.dt))
        sg = 0
        for pia, ppa in trials:
            for pi, pp, ns in ((pia, ppa, na), (p_rest[0], p_rest[1], ni)):
                for _ in range(ns):
                    sg += 1
                    apl.inject_into_g(sim.g)
                    spk = sim.step(pi, pp)
                    apl.update(spk)
                    mb_plast.update(spk, t_ms=sg * lif.dt)
                    homeo.apply(sg)
        assert bool(torch.isfinite(pe.weights).all().item())
        print(f"  [Done] {desc:28s} | {time.perf_counter()-tb:5.1f} s | elapsed={time.perf_counter()-t0:6.1f} s")

    fwd, rev = [p_Dp, p_El] * n_cycles, [p_Dl, p_Ep] * n_cycles
    _run_block(fwd, "Block 1 Acq (D+/E-)", seed + 101)
    st1, w_p1 = mb_plast.stats(), pe.weights.clone()
    p1 = e4.run_frozen_probe(sim, apl, cues, pd_t, ld_t, odor_hz, probe_ms, seed + 1)

    tb_w = time.perf_counter()
    sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sim.rng.manual_seed(seed + 202)
    mb_plast.set_dan_baselines(0.0, 0.0)
    nw = int(round(wash_ms / lif.dt))
    g_sum = torch.zeros(B, device=device); dpr_sum = torch.zeros(B, device=device); dlr_sum = torch.zeros(B, device=device)
    for sg in range(1, nw + 1):
        apl.inject_into_g(sim.g)
        spk = sim.step(p_wash[0], p_wash[1])
        apl.update(spk)
        gm, _dpe, _dle, dpr, dlr = mb_plast.update(spk, t_ms=sg * lif.dt)
        homeo.apply(sg)
        g_sum.add_(gm); dpr_sum.add_(dpr); dlr_sum.add_(dlr)
    mb_plast.set_dan_baselines(d_pam_base, d_ppl1_base)
    assert bool(torch.isfinite(pe.weights).all().item())
    st2 = mb_plast.stats()
    b2_dl2 = [float(x) for x in (torch.linalg.vector_norm(pe.weights - w_p1, dim=0) / mb_plast._w_init_norm).cpu().tolist()]
    del w_p1
    print(f"  [Done] {'Block 2 Un-Baselined Wash':28s} | {time.perf_counter()-tb_w:5.1f} s | elapsed={time.perf_counter()-t0:6.1f} s")
    p2 = e4.run_frozen_probe(sim, apl, cues, pd_t, ld_t, odor_hz, probe_ms, seed + 2)

    _run_block(rev, "Block 3 Rev 1 (D-/E+)", seed + 303); st3 = mb_plast.stats(); p3 = e4.run_frozen_probe(sim, apl, cues, pd_t, ld_t, odor_hz, probe_ms, seed + 3)
    _run_block(fwd, "Block 4 Rev 2 (D+/E-)", seed + 404); st4 = mb_plast.stats(); p4 = e4.run_frozen_probe(sim, apl, cues, pd_t, ld_t, odor_hz, probe_ms, seed + 4)
    _run_block(rev, "Block 5 Rev 3 (D-/E+)", seed + 505); st5 = mb_plast.stats(); p5 = e4.run_frozen_probe(sim, apl, cues, pd_t, ld_t, odor_hz, probe_ms, seed + 5)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    s1 = e4._pair_score(p1, v_pre, B, False)
    s2 = e4._pair_score(p2, v_pre, B, False)
    s3 = e4._pair_score(p3, v_pre, B, True)
    s4 = e4._pair_score(p4, v_pre, B, False)
    s5 = e4._pair_score(p5, v_pre, B, True)
    g_b2 = [float(x) for x in (g_sum / max(nw, 1)).cpu().tolist()]
    dpr_hz = float((dpr_sum / max(nw, 1)).mean().item() * dan_hz)
    dlr_hz = float((dlr_sum / max(nw, 1)).mean().item() * dan_hz)

    arm_summaries = []
    for ai, nm in enumerate(ARMS_4):
        sl = slice(ai * 8, (ai + 1) * 8)
        revm = [float(np.mean([s3[b], s4[b], s5[b]])) for b in range(ai * 8, (ai + 1) * 8)]
        df_p2 = [abs(p2["odor_f"][b] - v_pre["odor_f"]) for b in range(ai * 8, (ai + 1) * 8)]
        ret_m = float(np.mean(s2[sl]) / max(np.mean(s1[sl]), 1e-6))
        arm_summaries.append({
            "arm": nm,
            "p1": _stat_dict(s1[sl]), "p2": _stat_dict(s2[sl]),
            "p3": _stat_dict(s3[sl]), "p4": _stat_dict(s4[sl]), "p5": _stat_dict(s5[sl]),
            "rev_mean": _stat_dict(revm),
            "ret_ratio_mean": ret_m,
            "b2_drift_delta": _stat_dict(b2_dl2[sl]),
            "b2_mean_g_mbon": _stat_dict(g_b2[sl]),
            "abs_dval_f_p2": _stat_dict(df_p2),
            "drift_p5": _stat_dict(st5["rel_l2_drift"][sl]),
            "max_abs_w_p5": _stat_dict(st5["max_abs_w"][sl]),
        })

    ng, leg, fa, ar = arm_summaries
    tests = {
        "full_adapt_vs_nogate_b2": _welch(fa["b2_drift_delta"]["vals"], ng["b2_drift_delta"]["vals"]),
        "full_adapt_vs_legacy_b2": _welch(fa["b2_drift_delta"]["vals"], leg["b2_drift_delta"]["vals"]),
        "full_adapt_vs_legacy_rev": _welch(fa["rev_mean"]["vals"], leg["rev_mean"]["vals"]),
        "auto_rhalf_vs_nogate_b2": _welch(ar["b2_drift_delta"]["vals"], ng["b2_drift_delta"]["vals"]),
        "auto_rhalf_vs_legacy_b2": _welch(ar["b2_drift_delta"]["vals"], leg["b2_drift_delta"]["vals"]),
        "auto_rhalf_vs_legacy_rev": _welch(ar["rev_mean"]["vals"], leg["rev_mean"]["vals"]),
    }

    def _mc_gates(cand, w_ng_b2, w_leg_rev):
        return {
            "G_M0_stage0": bool(s0["ok"]),
            "G_M1_acq_rev_bound": bool(cand["p1"]["mean"] >= 0.15 and cand["rev_mean"]["mean"] >= 0.15 and cand["max_abs_w_p5"]["max"] < 500.0),
            "G_M2_b2_lt_008_vs_nogate": bool(cand["b2_drift_delta"]["mean"] < 0.08 and w_ng_b2["diff"] < 0.0 and w_ng_b2["p_value"] < 0.01),
            "G_M3_no_rigidity": bool((cand["rev_mean"]["mean"] >= 0.90 * leg["rev_mean"]["mean"] or w_leg_rev["p_value"] >= 0.05) and cand["ret_ratio_mean"] >= 0.85),
        }

    g_fa = _mc_gates(fa, tests["full_adapt_vs_nogate_b2"], tests["full_adapt_vs_legacy_rev"])
    g_ar = _mc_gates(ar, tests["auto_rhalf_vs_nogate_b2"], tests["auto_rhalf_vs_legacy_rev"])

    return {
        "experiment": "exp_a4_05_cross_specimen_local_adapt",
        "specimen": "malecns",
        "connectome_version": "flyem_male_cns_v1.0_r2_f5_parity",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(wall_sec),
        "peak_vram_mb": peak_mb,
        "split_max_abs_diff_mV": float(max_diff),
        "n_neurons": mc["n_neurons"],
        "n_plastic_edges": int(pm.sum()),
        "block2_raw_dan_hz": {"pam": dpr_hz, "ppl1": dlr_hz},
        "d_base": {"pam": d_pam_base, "ppl1": d_ppl1_base},
        "stage0_ok": bool(s0["ok"]),
        "stage0_max_j": float(s0["max_j"]),
        "arm_summaries": arm_summaries,
        "welch_tests": tests,
        "gates": {
            "full_adapt": {**g_fa, "ALL_PASS": bool(all(g_fa.values()))},
            "auto_rhalf": {**g_ar, "ALL_PASS": bool(all(g_ar.values()))},
        },
    }


@torch.no_grad()
def run_v783(device: torch.device, seed: int) -> dict[str, Any]:
    B = 32
    w_syn, t_delay, eta, tau_e, iti_ms, active_ms, n_cycles = 0.275, 1.8, 4.5e-2, 80.0, 500.0, 400.0, 3
    odor_hz, dan_hz, wash_ms, wash_alpn_hz, beta_rec, bound_mult, alpha_norm = 150.0, 150.0, 5000.0, 5.0, 0.6, 2.5, 0.5
    apl_gain, tau_apl, stage0_ms, probe_ms, reflex_ms = 0.002, 5.0, 1000.0, 800.0, 1000.0

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    ver_ids = json.loads((data_dir / "verified_ids.json").read_text(encoding="utf-8"))
    apl_l, apl_r = mb["apl_by_side"]["apl_left"]["idx"], mb["apl_by_side"]["apl_right"]["idx"]
    conn = load_flywire_version(data_dir, version="783", w_syn=w_syn, device=device, zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True)
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    rid_to_idx = {rid: i for i, rid in enumerate(idx_to_rid)}
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    vg = ver_ids["groups"]
    sugar_v783 = [rid_to_idx[str(r)] for r in vg["sugar_grn_right"]["root_ids"] if str(r) in rid_to_idx]
    bitter_v783 = [rid_to_idx[str(r)] for r in vg["bitter_grn"]["root_ids"] if str(r) in rid_to_idx]
    mn9_v783 = [rid_to_idx[str(r)] for r in vg["mn9_left"]["root_ids"] if str(r) in rid_to_idx]
    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    pam_dan_top40 = e2._select_top_pam_dans(mb, con_path, k=40)

    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    glom_to_idxs: dict[str, list[int]] = {}
    for idx in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[idx], "")
        glom_to_idxs.setdefault(ct.split("_")[0] if "_" in ct else ct, []).append(idx)
    odor_d = sorted(set(i for g in e2.HELD_OUT_GLOMS["odor_d"] for i in glom_to_idxs.get(g, [])))
    odor_e = sorted(set(i for g in e2.HELD_OUT_GLOMS["odor_e"] for i in glom_to_idxs.get(g, [])))
    odor_f = sorted(set(i for g in e2.HELD_OUT_GLOMS["odor_f"] for i in glom_to_idxs.get(g, [])))
    bg_alpn = [i for i in alpn_ranked if i not in set(odor_d + odor_e + odor_f)]
    cues = {"odor_d": [(i, odor_hz) for i in odor_d], "odor_e": [(i, odor_hz) for i in odor_e], "odor_f": [(i, odor_hz) for i in odor_f]}

    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    edge_nt_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((edge_nt_r == "gaba") | (edge_nt_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif = LIFParams(w_syn=w_syn, t_delay=t_delay)
    apl_s0 = GradedAPLFeedback(conn.n_neurons, 3, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=w_syn, apl_gain=apl_gain, tau_apl=tau_apl, dt=lif.dt, device=device)
    s0_odors, _ = e2.run_stage0_odors(conn.W_csr, conn.n_neurons, cues, kc_idx, pam_dom_idx, ppl1_dom_idx, pam_dan_top40, ppl1_dan_idx, lif, device, seed, apl_fb=apl_s0, probe_ms=stage0_ms, dan_norm_hz=dan_hz, max_jaccard_gate=0.25)
    del apl_s0
    apl_sr = GradedAPLFeedback(conn.n_neurons, 2, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=w_syn, apl_gain=apl_gain, tau_apl=tau_apl, dt=lif.dt, device=device)
    s0_reflex = e2.run_stage0_reflex(conn.W_csr, conn.n_neurons, sugar_v783, bitter_v783, mn9_v783, lif, device, seed + 50, apl_fb=apl_sr, reflex_ms=reflex_ms)
    del apl_sr

    v_pre = s0_odors["v_pre"]
    d_pam_base = float(min(0.90, max(v["d_pam_raw"] for v in s0_odors["per_cue"].values()) + 0.05))
    d_ppl1_base = float(min(0.90, max(v["d_ppl1_raw"] for v in s0_odors["per_cue"].values()) + 0.05))
    g0_pass = bool(s0_odors["ok"] and s0_reflex["gate_mn9_ge_40hz"] and s0_reflex["gate_supp_ge_80pct"])
    print(f"  [v783 Stage 0] ok={g0_pass} d_base=({d_pam_base:.4f}, {d_ppl1_base:.4f})")

    kc_mask_n = np.zeros(conn.n_neurons, dtype=bool); kc_mask_n[np.array(kc_idx, dtype=np.int32)] = True
    mbon_mask_n = np.zeros(conn.n_neurons, dtype=bool); mbon_mask_n[np.array(mbon_all_idx, dtype=np.int32)] = True
    plastic_mask = kc_mask_n[conn.csr_pre] & mbon_mask_n[conn.csr_post]
    W_frozen_csr, pe = split_connectome(conn, plastic_mask, batch_size=B, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, pe, conn.n_neurons, batch_size=B, device=device)
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(conn.n_neurons, B, W_frozen_csr, params=lif, plastic_edges=pe, device=device, seed=seed)
    apl = GradedAPLFeedback(conn.n_neurons, B, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=w_syn, apl_gain=apl_gain, tau_apl=tau_apl, dt=lif.dt, device=device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=conn.n_neurons,
        pam_dan_idx=pam_dan_top40, ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx, mbon_pam_dom_idx=pam_dom_idx, mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=tau_e, eta=eta, beta_rec=beta_rec, bound_mult=bound_mult, w_syn=w_syn,
            dan_norm_hz=dan_hz, tau_fast=150.0, tau_pred=600.0, pe_thresh=0.55, k_pe=10.0,
            shuffle_seed=seed, d_pam_base=d_pam_base, d_ppl1_base=d_ppl1_base,
            tau_dan_slow=600.0, dan_burst_thresh=0.10, local_mbon_r_half=6.0,
        ),
        lane_policy_override=LANE_POLICIES_32,
    )
    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=conn.n_neurons, lane_modes=["norm"] * B, params=HomeostasisParams(dt=lif.dt, alpha_norm=alpha_norm, homeo_interval_ms=10.0))
    pd_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ld_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)

    all_poi = sorted(set(odor_d + odor_e + odor_f + bg_alpn + pam_dan_top40 + ppl1_dan_idx))
    pos = {i: p for p, i in enumerate(all_poi)}

    def _pack_trial(ol: list[int], c0_r: str):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        for i in ol:
            r[pos[i], :] = odor_hz
        c1_r = "ppl1" if c0_r == "pam" else "pam"
        for b in range(B):
            rt = c1_r if (b % 2 == 1) else c0_r
            for i in (pam_dan_top40 if rt == "pam" else ppl1_dan_idx):
                r[pos[i], b] = dan_hz
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)

    p_Dp, p_El = _pack_trial(odor_d, "pam"), _pack_trial(odor_e, "ppl1")
    p_Dl, p_Ep = _pack_trial(odor_d, "ppl1"), _pack_trial(odor_e, "pam")
    p_rest = sim.configure_poisson_inputs(all_poi, torch.zeros((len(all_poi), B), device=device), zero_refractory_on_active=True)
    wr = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    for i in odor_f:
        wr[pos[i], :] = odor_hz
    for i in bg_alpn:
        wr[pos[i], :] = wash_alpn_hz
    p_wash = sim.configure_poisson_inputs(all_poi, wr, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    def _run_block(trials, desc: str, bseed: int):
        tb = time.perf_counter()
        sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sim.rng.manual_seed(bseed)
        na, ni = int(round(active_ms / lif.dt)), int(round(iti_ms / lif.dt))
        sg = 0
        for pia, ppa in trials:
            for pi, pp, ns in ((pia, ppa, na), (p_rest[0], p_rest[1], ni)):
                for _ in range(ns):
                    sg += 1
                    apl.inject_into_g(sim.g)
                    spk = sim.step(pi, pp)
                    apl.update(spk)
                    mb_plast.update(spk, t_ms=sg * lif.dt)
                    homeo.apply(sg)
        assert bool(torch.isfinite(pe.weights).all().item())
        print(f"  [Done] {desc:28s} | {time.perf_counter()-tb:5.1f} s | elapsed={time.perf_counter()-t0:6.1f} s")

    fwd, rev = [p_Dp, p_El] * n_cycles, [p_Dl, p_Ep] * n_cycles
    probe_cues = ["odor_d", "odor_e", "odor_f"]
    _run_block(fwd, "Block 1 Acq (D+/E-)", seed + 101)
    st1, w_p1 = mb_plast.stats(), pe.weights.clone()
    p1 = e2.run_frozen_probe(sim, cues, probe_cues, pd_t, ld_t, probe_ms, 1, seed, apl)

    tb_w = time.perf_counter()
    sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sim.rng.manual_seed(seed + 202)
    mb_plast.set_dan_baselines(0.0, 0.0)
    nw = int(round(wash_ms / lif.dt))
    g_sum = torch.zeros(B, device=device); dpr_sum = torch.zeros(B, device=device); dlr_sum = torch.zeros(B, device=device)
    for sg in range(1, nw + 1):
        apl.inject_into_g(sim.g)
        spk = sim.step(p_wash[0], p_wash[1])
        apl.update(spk)
        gm, _dpe, _dle, dpr, dlr = mb_plast.update(spk, t_ms=sg * lif.dt)
        homeo.apply(sg)
        g_sum.add_(gm); dpr_sum.add_(dpr); dlr_sum.add_(dlr)
    mb_plast.set_dan_baselines(d_pam_base, d_ppl1_base)
    assert bool(torch.isfinite(pe.weights).all().item())
    st2 = mb_plast.stats()
    b2_dl2 = [float(x) for x in (torch.linalg.vector_norm(pe.weights - w_p1, dim=0) / mb_plast._w_init_norm).cpu().tolist()]
    del w_p1
    print(f"  [Done] {'Block 2 Un-Baselined Wash':28s} | {time.perf_counter()-tb_w:5.1f} s | elapsed={time.perf_counter()-t0:6.1f} s")
    p2 = e2.run_frozen_probe(sim, cues, probe_cues, pd_t, ld_t, probe_ms, 2, seed, apl)

    _run_block(rev, "Block 3 Rev 1 (D-/E+)", seed + 303); st3 = mb_plast.stats(); p3 = e2.run_frozen_probe(sim, cues, probe_cues, pd_t, ld_t, probe_ms, 3, seed, apl)
    _run_block(fwd, "Block 4 Rev 2 (D+/E-)", seed + 404); st4 = mb_plast.stats(); p4 = e2.run_frozen_probe(sim, cues, probe_cues, pd_t, ld_t, probe_ms, 4, seed, apl)
    _run_block(rev, "Block 5 Rev 3 (D-/E+)", seed + 505); st5 = mb_plast.stats(); p5 = e2.run_frozen_probe(sim, cues, probe_cues, pd_t, ld_t, probe_ms, 5, seed, apl)

    stage_c = e2.run_stage_c_reflex(sim, sugar_v783, bitter_v783, mn9_v783, reflex_ms, seed, apl)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    s1, _, _ = e2._pair_score(p1, v_pre, "odor_d", "odor_e", B, False)
    s2, _, _ = e2._pair_score(p2, v_pre, "odor_d", "odor_e", B, False)
    s3, _, _ = e2._pair_score(p3, v_pre, "odor_d", "odor_e", B, True)
    s4, _, _ = e2._pair_score(p4, v_pre, "odor_d", "odor_e", B, False)
    s5, _, _ = e2._pair_score(p5, v_pre, "odor_d", "odor_e", B, True)
    g_b2 = [float(x) for x in (g_sum / max(nw, 1)).cpu().tolist()]
    dpr_hz = float((dpr_sum / max(nw, 1)).mean().item() * dan_hz)
    dlr_hz = float((dlr_sum / max(nw, 1)).mean().item() * dan_hz)

    arm_summaries = []
    for ai, nm in enumerate(ARMS_4):
        sl = slice(ai * 8, (ai + 1) * 8)
        revm = [float(np.mean([s3[b], s4[b], s5[b]])) for b in range(ai * 8, (ai + 1) * 8)]
        df_p2 = [abs(p2["odor_f"]["valence"][b] - v_pre["odor_f"]) for b in range(ai * 8, (ai + 1) * 8)]
        ret_m = float(np.mean(s2[sl]) / max(np.mean(s1[sl]), 1e-6))
        arm_summaries.append({
            "arm": nm,
            "p1": _stat_dict(s1[sl]), "p2": _stat_dict(s2[sl]),
            "p3": _stat_dict(s3[sl]), "p4": _stat_dict(s4[sl]), "p5": _stat_dict(s5[sl]),
            "rev_mean": _stat_dict(revm),
            "ret_ratio_mean": ret_m,
            "b2_drift_delta": _stat_dict(b2_dl2[sl]),
            "b2_mean_g_mbon": _stat_dict(g_b2[sl]),
            "abs_dval_f_p2": _stat_dict(df_p2),
            "drift_p5": _stat_dict(st5["rel_l2_drift"][sl]),
            "max_abs_w_p5": _stat_dict(st5["max_abs_w"][sl]),
            "stage_c_sugar_hz": _stat_dict(stage_c["sugar_hz"][sl]),
            "stage_c_supp_pct": _stat_dict(stage_c["bitter_suppression_pct"][sl]),
        })

    ng, leg, fa, ar = arm_summaries
    tests = {
        "full_adapt_vs_nogate_b2": _welch(fa["b2_drift_delta"]["vals"], ng["b2_drift_delta"]["vals"]),
        "full_adapt_vs_legacy_b2": _welch(fa["b2_drift_delta"]["vals"], leg["b2_drift_delta"]["vals"]),
        "full_adapt_vs_legacy_rev": _welch(fa["rev_mean"]["vals"], leg["rev_mean"]["vals"]),
        "auto_rhalf_vs_nogate_b2": _welch(ar["b2_drift_delta"]["vals"], ng["b2_drift_delta"]["vals"]),
        "auto_rhalf_vs_legacy_b2": _welch(ar["b2_drift_delta"]["vals"], leg["b2_drift_delta"]["vals"]),
        "auto_rhalf_vs_legacy_rev": _welch(ar["rev_mean"]["vals"], leg["rev_mean"]["vals"]),
    }

    def _v_gates(cand, w_ng_b2):
        return {
            "G_V0_stage0": bool(g0_pass),
            "G_V1_acq_rev_ret": bool(cand["p1"]["mean"] >= 0.15 and cand["rev_mean"]["mean"] >= 0.15 and cand["ret_ratio_mean"] >= 0.85),
            "G_V2_b2_lt_004_vs_nogate": bool(cand["b2_drift_delta"]["mean"] < 0.04 and w_ng_b2["diff"] < 0.0 and w_ng_b2["p_value"] < 0.01),
            "G_V3_mn9_supp_ge_90": bool(cand["stage_c_supp_pct"]["mean"] >= 90.0),
        }

    g_fa = _v_gates(fa, tests["full_adapt_vs_nogate_b2"])
    g_ar = _v_gates(ar, tests["auto_rhalf_vs_nogate_b2"])

    return {
        "experiment": "exp_a4_05_cross_specimen_local_adapt",
        "specimen": "v783",
        "connectome_version": "flywire_v783",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(wall_sec),
        "peak_vram_mb": peak_mb,
        "split_max_abs_diff_mV": float(max_diff),
        "n_neurons": conn.n_neurons,
        "n_plastic_edges": int(plastic_mask.sum()),
        "block2_raw_dan_hz": {"pam": dpr_hz, "ppl1": dlr_hz},
        "d_base": {"pam": d_pam_base, "ppl1": d_ppl1_base},
        "stage0_ok": bool(g0_pass),
        "arm_summaries": arm_summaries,
        "welch_tests": tests,
        "gates": {
            "full_adapt": {**g_fa, "ALL_PASS": bool(all(g_fa.values()))},
            "auto_rhalf": {**g_ar, "ALL_PASS": bool(all(g_ar.values()))},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", choices=["malecns", "v783"], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 4.5 exp_a4_05 Cross-Specimen Local Adaptation: {args.specimen} ({device}) ===")
    payload = run_malecns(device, args.seed) if args.specimen == "malecns" else run_v783(device, args.seed)

    out_json = OUT_DIR / f"exp_a4_05_{args.specimen}_local_adapt.json"
    out_png = OUT_DIR / f"exp_a4_05_{args.specimen}_local_adapt.png"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _make_plot(args.specimen, payload, out_png)

    print(f"\nWall={payload['wall_sec']:.1f} s ({payload['wall_sec']/60:.1f} min) | Peak VRAM={payload['peak_vram_mb']:.1f} MB")
    print(f"Block 2 Raw DAN: PAM={payload['block2_raw_dan_hz']['pam']:.2f} Hz | PPL1={payload['block2_raw_dan_hz']['ppl1']:.2f} Hz")
    print(f"{'Arm':32s} | {'P1':>7s} {'P2':>7s} {'RevM':>7s} {'Ret%':>6s} | {'B2dL2':>7s} {'G_B2':>6s} {'|dF|P2':>7s}")
    for r in payload["arm_summaries"]:
        print(
            f"{r['arm']:32s} | {r['p1']['mean']:+7.3f} {r['p2']['mean']:+7.3f} {r['rev_mean']['mean']:+7.3f} "
            f"{100*r['ret_ratio_mean']:5.1f}% | {r['b2_drift_delta']['mean']:7.4f} {r['b2_mean_g_mbon']['mean']:6.3f} {r['abs_dval_f_p2']['mean']:7.3f}"
        )
    print(f"Gates: {json.dumps(payload['gates'])}")
    print(f"[DONE] Wrote {out_json} & {out_png}")


if __name__ == "__main__":
    main()
