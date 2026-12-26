"""Phase 4 (v4.0): B=32 Final Falsification & Held-Out Stress Test on FlyWire v783.

Frozen v3.0d engine (ZERO new simulator patches, ZERO hyperparameter retuning):
  - Repaired FlyWire v783 AL NT signs (repair_al_nt_signs=True)
  - Hemispheric graded non-spiking APL (apl_gain=0.002, tau_apl=5.0 ms)
  - Verified 62,261 KC->MBON plastic edges (KC->KC untouched at 1.0x)
  - eta=4.5e-2, tau_e=80.0 ms, ITI=500.0 ms, active=400.0 ms, n_cycles=3

4 Core Arms x 8 Independent Flies (4 Clone-0 + 4 mirror Clone-1) = B=32 parallel lanes:
  - Lanes  0.. 7: frozen_ctrl        (zero-learning baseline)
  - Lanes  8..15: keyed_bidir_nogate (ungated keyed baseline)
  - Lanes 16..23: keyed_valence_pe   (unpulsed valence-PE winner, H0b)
  - Lanes 24..31: keyed_pulsed_norm  (pulsed 6/40 Hz + valence-PE, H1)

3 Stress Tests in One Run on BRAND-NEW Held-Out Glomerulus Bundles (Odor D, E, F):
  1. Held-out zero-retuning generalization + 4 consecutive rule flips (Acq->Rev1->Rev2->Rev3)
  2. 5,000 ms un-baselined noisy distractor wash (d_pam_base=0, d_ppl1_base=0 during Block 2 ONLY)
  3. Final innate Sugar/Bitter MN9_L feeding-reflex preservation check (frozen, B=32)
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
import torch
from scipy import stats as sp_stats
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import GradedAPLFeedback, MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

V40_ARM_NAMES = [
    "frozen_ctrl",
    "keyed_bidir_nogate",
    "keyed_valence_pe",
    "keyed_pulsed_norm",
]

V40_LANE_POLICIES = (
    ["frozen"] * 8
    + ["keyed_bidir_nogate"] * 8
    + ["keyed_valence_pe"] * 8
    + ["keyed_pulsed_norm"] * 8
)

HELD_OUT_GLOMS = {
    "odor_d": ["VA5", "DM3", "VC2"],
    "odor_e": ["VC4", "DM5", "VA4"],
    "odor_f": ["VA1v", "VP1d+VP4", "DL1"],
}

V30_V31_USED_GLOMS = {"DL2v", "DC2", "DP1l", "DM6", "VL2a", "VA1d", "VC5", "DL2d", "VA6"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 4 (v4.0): B=32 Final Stress & Falsification Suite")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--eta", type=float, default=4.5e-2)
    ap.add_argument("--tau-e", type=float, default=80.0)
    ap.add_argument("--iti-ms", type=float, default=500.0)
    ap.add_argument("--active-ms", type=float, default=400.0)
    ap.add_argument("--n-cycles", type=int, default=3)
    ap.add_argument("--odor-hz", type=float, default=150.0)
    ap.add_argument("--dan-hz", type=float, default=150.0)
    ap.add_argument("--wash-ms", type=float, default=5000.0)
    ap.add_argument("--wash-alpn-hz", type=float, default=5.0)
    ap.add_argument("--beta-rec", type=float, default=0.6)
    ap.add_argument("--bound-mult", type=float, default=2.5)
    ap.add_argument("--alpha-norm", type=float, default=0.5)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--stage0-ms", type=float, default=1000.0)
    ap.add_argument("--probe-ms", type=float, default=800.0)
    ap.add_argument("--reflex-ms", type=float, default=1000.0)
    ap.add_argument("--max-jaccard-gate", type=float, default=0.25)
    ap.add_argument("--tau-fast", type=float, default=150.0)
    ap.add_argument("--tau-pred", type=float, default=600.0)
    ap.add_argument("--pe-thresh", type=float, default=0.55)
    ap.add_argument("--k-pe", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="v783")
    return ap.parse_args()


def _select_top_pam_dans(mb_meta: dict[str, Any], con_path: Path, k: int = 40) -> list[int]:
    pam_set = set(mb_meta["groups"]["pam_dan"]["indices"])
    target_set = set(mb_meta["groups"]["mbon"]["indices"]) | set(mb_meta["groups"]["kenyon_cell"]["indices"])
    df_con = pd.read_parquet(con_path)
    m = df_con["Presynaptic_Index"].isin(pam_set) & df_con["Postsynaptic_Index"].isin(target_set)
    agg = (
        df_con.loc[m]
        .assign(abs_syn=lambda d: d["Excitatory x Connectivity"].abs())
        .groupby("Presynaptic_Index")["abs_syn"]
        .sum()
        .sort_values(ascending=False)
    )
    top = [int(i) for i in agg.index[:k].tolist()]
    if len(top) < k:
        for idx in sorted(pam_set):
            if idx not in top:
                top.append(idx)
            if len(top) >= k:
                break
    return top[:k]


def _summary_stats(vals: list[float], even_c0: list[float] | None = None, odd_c1: list[float] | None = None) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    out: dict[str, float] = {
        "mean": float(arr.mean()),
        "sd": sd,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
    if even_c0 is not None and odd_c1 is not None:
        out["c0_mean"] = float(np.mean(even_c0))
        out["c1_mean"] = float(np.mean(odd_c1))
    return out


def _welch_and_cohens_d(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    pooled_sd = math.sqrt(max(0.5 * (va + vb), 0.0))
    diff = ma - mb
    if pooled_sd < 1e-12:
        cohens_d = 0.0 if abs(diff) < 1e-12 else (float("inf") if diff > 0 else float("-inf"))
    else:
        cohens_d = diff / pooled_sd
    if va < 1e-24 and vb < 1e-24:
        t_stat = 0.0 if abs(diff) < 1e-12 else (float("inf") if diff > 0 else float("-inf"))
        p_val = 1.0 if abs(diff) < 1e-12 else 0.0
    else:
        res = sp_stats.ttest_ind(a, b, equal_var=False)
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)
    return {
        "a_mean": ma,
        "a_sd": math.sqrt(va),
        "b_mean": mb,
        "b_sd": math.sqrt(vb),
        "diff": diff,
        "t_stat": t_stat,
        "p_value": p_val,
        "cohens_d": cohens_d,
    }


@torch.no_grad()
def run_stage0_odors(
    W_csr: torch.Tensor,
    n_neurons: int,
    cues: dict[str, list[tuple[int, float]]],
    kc_idx: list[int],
    pam_dom_idx: list[int],
    ppl1_dom_idx: list[int],
    pam_dan_idx: list[int],
    ppl1_dan_idx: list[int],
    params: LIFParams,
    device: torch.device,
    seed: int,
    apl_fb: GradedAPLFeedback,
    probe_ms: float = 1000.0,
    dan_norm_hz: float = 150.0,
    max_jaccard_gate: float = 0.25,
) -> tuple[dict[str, Any], bool]:
    cue_names = ["odor_d", "odor_e", "odor_f"]
    B = len(cue_names)
    all_poi = sorted(set(idx for cn in cue_names for idx, _ in cues[cn]))
    pos = {idx: p for p, idx in enumerate(all_poi)}
    rates = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    for b, cn in enumerate(cue_names):
        for idx, hz in cues[cn]:
            rates[pos[idx], b] = hz

    sim = LIFSimulator(n_neurons=n_neurons, batch_size=B, W_csr=W_csr, params=params, device=device, seed=seed)
    apl_fb.reset()
    p_idx, p_probs = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)

    kc_t = torch.tensor(kc_idx, dtype=torch.int64, device=device)
    pam_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    pam_dan_t = torch.tensor(pam_dan_idx, dtype=torch.int64, device=device)
    ppl1_dan_t = torch.tensor(ppl1_dan_idx, dtype=torch.int64, device=device)

    kc_spk = torch.zeros((len(kc_idx), B), dtype=torch.float32, device=device)
    pam_spk = torch.zeros((len(pam_dom_idx), B), dtype=torch.float32, device=device)
    ppl1_spk = torch.zeros((len(ppl1_dom_idx), B), dtype=torch.float32, device=device)
    pam_d_spk = torch.zeros((len(pam_dan_idx), B), dtype=torch.float32, device=device)
    ppl1_d_spk = torch.zeros((len(ppl1_dan_idx), B), dtype=torch.float32, device=device)

    n_steps = int(round(probe_ms / params.dt))
    t_sec = probe_ms / 1000.0
    for _ in range(n_steps):
        apl_fb.inject_into_g(sim.g)
        spk = sim.step(p_idx, p_probs)
        apl_fb.update(spk)
        sf = spk.to(torch.float32)
        kc_spk.add_(sf.index_select(0, kc_t))
        pam_spk.add_(sf.index_select(0, pam_t))
        ppl1_spk.add_(sf.index_select(0, ppl1_t))
        pam_d_spk.add_(sf.index_select(0, pam_dan_t))
        ppl1_d_spk.add_(sf.index_select(0, ppl1_dan_t))

    kc_r = (kc_spk / t_sec).cpu().numpy()
    pam_r = (pam_spk / t_sec).cpu().numpy()
    ppl1_r = (ppl1_spk / t_sec).cpu().numpy()
    pam_d_r = (pam_d_spk / t_sec).cpu().numpy()
    ppl1_d_r = (ppl1_d_spk / t_sec).cpu().numpy()

    sets: dict[str, set[int]] = {}
    per_cue: dict[str, dict[str, Any]] = {}
    v_pre: dict[str, float] = {}
    for b, cn in enumerate(cue_names):
        act = set(np.flatnonzero(kc_r[:, b] >= 2.0).tolist())
        sets[cn] = act
        rp = float(pam_r[:, b].mean())
        rl = float(ppl1_r[:, b].mean())
        dp_hz = float(pam_d_r[:, b].mean())
        dl_hz = float(ppl1_d_r[:, b].mean())
        vp = float((rl - rp) / (rl + rp + 1.0))
        v_pre[cn] = vp
        per_cue[cn] = {
            "active_kcs": len(act),
            "r_pam_hz": rp,
            "r_ppl1_hz": rl,
            "active_pam_mbons_ge2hz": int((pam_r[:, b] >= 2.0).sum()),
            "active_ppl1_mbons_ge2hz": int((ppl1_r[:, b] >= 2.0).sum()),
            "v_pre": vp,
            "r_pam_dan_hz": dp_hz,
            "r_ppl1_dan_hz": dl_hz,
            "d_pam_raw": float(min(1.0, dp_hz / max(dan_norm_hz, 1.0))),
            "d_ppl1_raw": float(min(1.0, dl_hz / max(dan_norm_hz, 1.0))),
        }
        print(
            f"  [Stage 0] {cn:8s} | KC={len(act):3d} | R_pam={rp:5.2f} ({per_cue[cn]['active_pam_mbons_ge2hz']:2d}/{len(pam_dom_idx)}) | "
            f"R_ppl1={rl:5.2f} ({per_cue[cn]['active_ppl1_mbons_ge2hz']:2d}/{len(ppl1_dom_idx)}) | V_pre={vp:+.3f} | "
            f"DAN(PAM/PPL1)={dp_hz:4.2f}/{dl_hz:5.2f} Hz"
        )

    def _jacc(a: str, b: str) -> float:
        u = len(sets[a] | sets[b])
        return float(len(sets[a] & sets[b]) / u) if u else 0.0

    jaccards = {
        "odor_de": _jacc("odor_d", "odor_e"),
        "odor_df": _jacc("odor_d", "odor_f"),
        "odor_ef": _jacc("odor_e", "odor_f"),
    }
    max_j = float(max(jaccards.values()))
    min_kc = min(per_cue[c]["active_kcs"] for c in cue_names)
    min_mbon = min(min(per_cue[c]["r_pam_hz"], per_cue[c]["r_ppl1_hz"]) for c in cue_names)
    ok = bool(min_kc >= 50 and max_j <= max_jaccard_gate and min_mbon >= 2.0)
    print(f"  Jaccards: { {k: round(v, 3) for k, v in jaccards.items()} } (max={max_j:.3f}, gate<={max_jaccard_gate:.2f})")
    return {
        "probe_ms": float(probe_ms),
        "per_cue": per_cue,
        "v_pre": v_pre,
        "jaccards": jaccards,
        "max_jaccard": max_j,
        "min_kc": int(min_kc),
        "min_mbon_hz": float(min_mbon),
        "gate_kc_ge_50": bool(min_kc >= 50),
        "gate_max_j_ok": bool(max_j <= max_jaccard_gate),
        "gate_mbon_ge_2hz": bool(min_mbon >= 2.0),
        "ok": ok,
    }, not ok


@torch.no_grad()
def run_stage0_reflex(
    W_csr: torch.Tensor,
    n_neurons: int,
    sugar_idx: list[int],
    bitter_idx: list[int],
    mn9_idx: list[int],
    params: LIFParams,
    device: torch.device,
    seed: int,
    apl_fb: GradedAPLFeedback,
    reflex_ms: float = 1000.0,
) -> dict[str, Any]:
    all_poi = sorted(set(sugar_idx + bitter_idx))
    pos = {i: p for p, i in enumerate(all_poi)}
    rates = torch.zeros((len(all_poi), 2), dtype=torch.float32, device=device)
    for i in sugar_idx:
        rates[pos[i], 0] = 100.0
        rates[pos[i], 1] = 100.0
    for i in bitter_idx:
        rates[pos[i], 1] = 100.0

    sim = LIFSimulator(n_neurons=n_neurons, batch_size=2, W_csr=W_csr, params=params, device=device, seed=seed)
    apl_fb.reset()
    p_idx, p_probs = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)
    mn9_t = torch.tensor(mn9_idx, dtype=torch.int64, device=device)
    cnt = torch.zeros(2, dtype=torch.float32, device=device)
    n_steps = int(round(reflex_ms / params.dt))
    t_sec = reflex_ms / 1000.0
    for _ in range(n_steps):
        apl_fb.inject_into_g(sim.g)
        spk = sim.step(p_idx, p_probs)
        apl_fb.update(spk)
        cnt.add_(spk.index_select(0, mn9_t).to(torch.float32).mean(dim=0))
    sugar_hz = float((cnt[0] / t_sec).item())
    sb_hz = float((cnt[1] / t_sec).item())
    supp = float(100.0 * (1.0 - sb_hz / max(sugar_hz, 1e-6))) if sugar_hz > 0.0 else 0.0
    print(f"  [Stage 0 Reflex] MN9_L Sugar={sugar_hz:.2f} Hz | Sugar+Bitter={sb_hz:.2f} Hz | Suppression={supp:.2f}%")
    return {
        "reflex_ms": float(reflex_ms),
        "mn9_idx": mn9_idx,
        "sugar_hz": sugar_hz,
        "sugar_bitter_hz": sb_hz,
        "bitter_suppression_pct": supp,
        "gate_mn9_ge_40hz": bool(sugar_hz >= 40.0),
        "gate_supp_ge_80pct": bool(supp >= 80.0),
    }


@torch.no_grad()
def run_frozen_probe(
    sim: LIFSimulator,
    cues: dict[str, list[tuple[int, float]]],
    cue_list: list[str],
    pam_dom_t: torch.Tensor,
    ppl1_dom_t: torch.Tensor,
    probe_ms: float,
    probe_idx: int,
    base_seed: int,
    apl_fb: GradedAPLFeedback,
) -> dict[str, dict[str, list[float]]]:
    B = sim.batch_size
    n_steps = int(round(probe_ms / sim.params.dt))
    t_sec = probe_ms / 1000.0
    n_pam = int(pam_dom_t.numel())
    n_ppl1 = int(ppl1_dom_t.numel())
    out: dict[str, dict[str, list[float]]] = {}

    for ci, cn in enumerate(cue_list):
        sim.reset_state()
        apl_fb.reset()
        sim.rng.manual_seed(base_seed + 1000 * probe_idx + 19 * ci)
        entries = cues[cn]
        idx_list = [idx for idx, _ in entries]
        rates = torch.zeros((len(idx_list), B), dtype=torch.float32, device=sim.device)
        for row_i, (_, hz) in enumerate(entries):
            rates[row_i, :] = hz
        p_idx, p_probs = sim.configure_poisson_inputs(idx_list, rates, zero_refractory_on_active=True)

        pam_cnt = torch.zeros(B, dtype=torch.float32, device=sim.device)
        ppl1_cnt = torch.zeros(B, dtype=torch.float32, device=sim.device)
        for _ in range(n_steps):
            apl_fb.inject_into_g(sim.g)
            spk = sim.step(p_idx, p_probs)
            apl_fb.update(spk)
            sf = spk.to(torch.float32)
            pam_cnt.add_(sf.index_select(0, pam_dom_t).sum(dim=0))
            ppl1_cnt.add_(sf.index_select(0, ppl1_dom_t).sum(dim=0))

        rp = pam_cnt / (n_pam * t_sec)
        rl = ppl1_cnt / (n_ppl1 * t_sec)
        val = (rl - rp) / (rl + rp + 1.0)
        out[cn] = {
            "r_pam": [float(x) for x in rp.cpu().tolist()],
            "r_ppl1": [float(x) for x in rl.cpu().tolist()],
            "valence": [float(x) for x in val.cpu().tolist()],
        }
    return out


@torch.no_grad()
def run_stage_c_reflex(
    sim: LIFSimulator,
    sugar_idx: list[int],
    bitter_idx: list[int],
    mn9_idx: list[int],
    reflex_ms: float,
    seed: int,
    apl_fb: GradedAPLFeedback,
) -> dict[str, list[float]]:
    B = sim.batch_size
    n_steps = int(round(reflex_ms / sim.params.dt))
    t_sec = reflex_ms / 1000.0
    mn9_t = torch.tensor(mn9_idx, dtype=torch.int64, device=sim.device)
    all_poi = sorted(set(sugar_idx + bitter_idx))
    pos = {i: p for p, i in enumerate(all_poi)}

    def _probe(use_bitter: bool, s_off: int) -> list[float]:
        sim.reset_state()
        apl_fb.reset()
        sim.rng.manual_seed(seed + s_off)
        rates = torch.zeros((len(all_poi), B), dtype=torch.float32, device=sim.device)
        for i in sugar_idx:
            rates[pos[i], :] = 100.0
        if use_bitter:
            for i in bitter_idx:
                rates[pos[i], :] = 100.0
        p_idx, p_probs = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)
        cnt = torch.zeros(B, dtype=torch.float32, device=sim.device)
        for _ in range(n_steps):
            apl_fb.inject_into_g(sim.g)
            spk = sim.step(p_idx, p_probs)
            apl_fb.update(spk)
            cnt.add_(spk.index_select(0, mn9_t).to(torch.float32).mean(dim=0))
        return [float(x) for x in (cnt / t_sec).cpu().tolist()]

    sugar_hz = _probe(False, 9001)
    sb_hz = _probe(True, 9002)
    supp_pct = [100.0 * (1.0 - sb / max(s, 1e-6)) if s > 0.0 else 0.0 for s, sb in zip(sugar_hz, sb_hz)]
    return {"sugar_hz": sugar_hz, "sugar_bitter_hz": sb_hz, "bitter_suppression_pct": supp_pct}


def _pair_score(
    probe: dict[str, dict[str, list[float]]],
    v_pre: dict[str, float],
    cue_pos_c0: str,
    cue_neg_c0: str,
    B: int,
    reversed_phase: bool = False,
) -> tuple[list[float], list[float], list[float]]:
    dp = [probe[cue_pos_c0]["valence"][b] - v_pre[cue_pos_c0] for b in range(B)]
    dn = [probe[cue_neg_c0]["valence"][b] - v_pre[cue_neg_c0] for b in range(B)]
    sc: list[float] = []
    for b in range(B):
        is_c1 = (b % 2) == 1
        s = (dn[b] - dp[b]) if is_c1 else (dp[b] - dn[b])
        sc.append(-s if reversed_phase else s)
    return sc, dp, dn


def make_plot(
    s0_reflex: dict[str, Any],
    arm_summaries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=140)
    fig.suptitle(
        "Phase 4 (v4.0): B=32 Final Falsification & Held-Out Stress Test (FlyWire v783, N=8 flies/arm, Mean ± SD)",
        fontsize=12.5,
        fontweight="bold",
    )
    arm_colors = {
        "frozen_ctrl": "#64748b",
        "keyed_bidir_nogate": "#dc2626",
        "keyed_valence_pe": "#2563eb",
        "keyed_pulsed_norm": "#059669",
    }
    short_names = [a.replace("keyed_", "") for a in V40_ARM_NAMES]

    # Panel A: 5-Probe Trajectory (P1->P2->P3->P4->P5) with Mean +/- SD bands
    ax = axes[0, 0]
    xs = np.arange(5)
    for r in arm_summaries:
        name = r["arm"]
        c = arm_colors[name]
        means = np.array([r[k]["mean"] for k in ("p1_acq", "p2_ret", "p3_rev1", "p4_rev2", "p5_rev3")])
        sds = np.array([r[k]["sd"] for k in ("p1_acq", "p2_ret", "p3_rev1", "p4_rev2", "p5_rev3")])
        ax.plot(xs, means, marker="o", lw=2.2, color=c, label=name)
        ax.fill_between(xs, means - sds, means + sds, color=c, alpha=0.16)
    ax.axhline(0.15, color="#111827", ls="--", lw=1.0, alpha=0.75, label="+0.15 Pass Gate")
    ax.axhline(0.0, color="#111827", ls=":", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(["P1\n(Acq)", "P2\n(5s Noisy Wash)", "P3\n(Rev 1)", "P4\n(Rev 2)", "P5\n(Rev 3)"])
    ax.set_ylabel("Contingency Score (Aligned to Epoch)")
    ax.set_title("Held-Out Odor D/E: 4 Consecutive Rule Epochs (Mean ± SD)")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel B: Block 2 Un-Baselined 5,000 ms Noisy Wash Audit
    ax = axes[0, 1]
    x = np.arange(len(arm_summaries))
    w = 0.25
    ret_m = [r["ret_ratio"]["mean"] for r in arm_summaries]
    ret_s = [r["ret_ratio"]["sd"] for r in arm_summaries]
    b2_d_m = [r["b2_drift_delta"]["mean"] for r in arm_summaries]
    b2_d_s = [r["b2_drift_delta"]["sd"] for r in arm_summaries]
    df_m = [r["abs_dval_f_p2"]["mean"] for r in arm_summaries]
    df_s = [r["abs_dval_f_p2"]["sd"] for r in arm_summaries]
    ax.bar(x - w, ret_m, w, yerr=ret_s, capsize=3, color="#2563eb", label="Ret Ratio (P2/P1)")
    ax.bar(x, b2_d_m, w, yerr=b2_d_s, capsize=3, color="#f59e0b", label="B2 Drift Delta")
    ax.bar(x + w, df_m, w, yerr=df_s, capsize=3, color="#7c3aed", label="|dVal_F| P2")
    ax.axhline(0.70, color="#2563eb", ls="--", lw=0.9, alpha=0.75, label="0.70 Ret Gate")
    ax.axhline(0.08, color="#dc2626", ls="--", lw=0.9, alpha=0.75, label="0.08 |dF| Limit")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.4)
    ax.set_ylabel("Ratio / L2 Delta / |dVal_F|")
    ax.set_title("Block 2: 5,000 ms Un-Baselined Noisy Wash Audit")
    ax.legend(fontsize=7.3, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Weight Drift Trajectory & Final Max |w|
    ax = axes[1, 0]
    for r in arm_summaries:
        name = r["arm"]
        c = arm_colors[name]
        dm = np.array([r[k]["mean"] for k in ("drift_p1", "drift_p2", "drift_p3", "drift_p4", "drift_p5")])
        ds = np.array([r[k]["sd"] for k in ("drift_p1", "drift_p2", "drift_p3", "drift_p4", "drift_p5")])
        ax.plot(xs, dm, marker="s", lw=2.0, color=c, label=f"{name} (max|w|={r['max_abs_w_p5']['max']:.1f} mV)")
        ax.fill_between(xs, dm - ds, dm + ds, color=c, alpha=0.14)
    ax.set_xticks(xs)
    ax.set_xticklabels(["P1", "P2\n(Wash)", "P3\n(Rev1)", "P4\n(Rev2)", "P5\n(Rev3)"])
    ax.set_ylabel("Relative L2 Weight Drift (||w - w0|| / ||w0||)")
    ax.set_title("Long-Horizon Weight Drift Across 5 Epochs (Cap < 500 mV)")
    ax.legend(fontsize=7.3, loc="upper left")
    ax.grid(alpha=0.3)

    # Panel D: Stage C Final Innate Sugar/Bitter Reflex Preservation
    ax = axes[1, 1]
    sug_m = [r["stage_c_sugar_hz"]["mean"] for r in arm_summaries]
    sug_s = [r["stage_c_sugar_hz"]["sd"] for r in arm_summaries]
    sb_m = [r["stage_c_sugar_bitter_hz"]["mean"] for r in arm_summaries]
    sb_s = [r["stage_c_sugar_bitter_hz"]["sd"] for r in arm_summaries]
    supp_m = [r["stage_c_supp_pct"]["mean"] for r in arm_summaries]
    w2 = 0.32
    b1 = ax.bar(x - w2 / 2, sug_m, w2, yerr=sug_s, capsize=3, color="#059669", label="Sugar 100 Hz (MN9_L)")
    ax.bar(x + w2 / 2, sb_m, w2, yerr=sb_s, capsize=3, color="#dc2626", label="Sugar+Bitter 100 Hz")
    ax.axhline(s0_reflex["sugar_hz"], color="#059669", ls="--", lw=1.0, alpha=0.8, label=f"Pre Sugar ({s0_reflex['sugar_hz']:.1f} Hz)")
    ax.axhline(40.0, color="#111827", ls=":", lw=1.0, alpha=0.75, label="40 Hz Floor")
    for bar, sp in zip(b1, supp_m):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{sp:.1f}%\nsupp", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, max(max(sug_m), s0_reflex["sugar_hz"], 50.0) * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.4)
    ax.set_ylabel("MN9_L Firing Rate (Hz)")
    ax.set_title(f"Stage C Final Reflex Preservation (Pre Supp={s0_reflex['bitter_suppression_pct']:.1f}%)")
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    B = 32
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    print("=" * 94)
    print("PHASE 4 (v4.0): B=32 HELD-OUT MULTI-REVERSAL, UN-BASELINED WASH & REFLEX STRESS TEST (v783)")
    print("=" * 94)

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    ver_ids = json.loads((data_dir / "verified_ids.json").read_text(encoding="utf-8"))
    apl_by_side = mb["apl_by_side"]
    apl_l, apl_r = apl_by_side["apl_left"]["idx"], apl_by_side["apl_right"]["idx"]

    conn = load_flywire_version(
        data_dir, version="783", w_syn=args.w_syn, device=device,
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    con_path = data_dir / conn.metadata["connectivity_file"]
    comp_path = data_dir / conn.metadata["completeness_file"]
    df_comp = pd.read_csv(comp_path, index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    rid_to_idx = {rid: i for i, rid in enumerate(idx_to_rid)}

    tsv = pd.read_csv(
        data_dir / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t", usecols=["root_id", "cell_type", "top_nt"], low_memory=False,
    )
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    rep_m = conn.metadata["nt_sign_repair"]
    print(f"AL NT-sign repair ENABLED: flipped {rep_m['n_inh_flipped_edges']:,} GABA/Glu edges | muted {rep_m['n_alln_mod_muted_edges']:,} ALLN 5-HT/DA/OA edges")

    # Verify held-out glomeruli are 100% disjoint from v3.0/v3.1
    all_held_gloms = set(g for gs in HELD_OUT_GLOMS.values() for g in gs)
    overlap_gloms = all_held_gloms & V30_V31_USED_GLOMS
    assert not overlap_gloms, f"Held-out glomeruli overlap with v3.0/v3.1: {overlap_gloms}"

    # Map verified Sugar/Bitter/MN9 root_ids into v783 indices
    ver_groups = ver_ids["groups"]
    sugar_v783 = [rid_to_idx[str(r)] for r in ver_groups["sugar_grn_right"]["root_ids"] if str(r) in rid_to_idx]
    bitter_v783 = [rid_to_idx[str(r)] for r in ver_groups["bitter_grn"]["root_ids"] if str(r) in rid_to_idx]
    mn9_v783 = [rid_to_idx[str(r)] for r in ver_groups["mn9_left"]["root_ids"] if str(r) in rid_to_idx]
    assert len(sugar_v783) >= 15, f"Too few v783 sugar_grn_right matches: {len(sugar_v783)}"
    assert len(bitter_v783) >= 15, f"Too few v783 bitter_grn matches: {len(bitter_v783)}"
    assert len(mn9_v783) >= 1, f"Missing v783 mn9_left match: {mn9_v783}"
    print(f"v783 Reflex IDs: sugar_right={len(sugar_v783)}, bitter={len(bitter_v783)}, mn9_left={mn9_v783}")

    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    pam_dan_top40 = _select_top_pam_dans(mb, con_path, k=40)

    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    glom_to_idxs: dict[str, list[int]] = {}
    for idx in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[idx], "")
        glom_to_idxs.setdefault(ct.split("_")[0] if "_" in ct else ct, []).append(idx)

    odor_d = sorted(set(i for g in HELD_OUT_GLOMS["odor_d"] for i in glom_to_idxs.get(g, [])))
    odor_e = sorted(set(i for g in HELD_OUT_GLOMS["odor_e"] for i in glom_to_idxs.get(g, [])))
    odor_f = sorted(set(i for g in HELD_OUT_GLOMS["odor_f"] for i in glom_to_idxs.get(g, [])))
    used_def = set(odor_d + odor_e + odor_f)
    bg_alpn = [i for i in alpn_ranked if i not in used_def]
    print(
        f"Held-out Ensembles: Odor D={len(odor_d)} {HELD_OUT_GLOMS['odor_d']}, "
        f"Odor E={len(odor_e)} {HELD_OUT_GLOMS['odor_e']}, "
        f"Odor F={len(odor_f)} {HELD_OUT_GLOMS['odor_f']} (@{args.odor_hz:.0f} Hz) | wash bg={len(bg_alpn)} ALPNs"
    )

    cues = {
        "odor_d": [(i, args.odor_hz) for i in odor_d],
        "odor_e": [(i, args.odor_hz) for i in odor_e],
        "odor_f": [(i, args.odor_hz) for i in odor_f],
    }

    # Exact repaired counts for hemispheric graded non-spiking APL
    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    edge_nt_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((edge_nt_r == "gaba") | (edge_nt_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif_params = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"exp04_metrics_{args.tag}.json"
    plot_path = results_dir / f"exp04_stress_falsification_{args.tag}.png"

    print(f"\n--- Stage 0: Held-Out Odor D/E/F Audit ({args.stage0_ms:.0f} ms, B=3) & v783 Reflex ({args.reflex_ms:.0f} ms, B=2) ---")
    apl_s0_o = GradedAPLFeedback(conn.n_neurons, 3, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device)
    s0_odors, odor_aborted = run_stage0_odors(
        conn.W_csr, conn.n_neurons, cues, kc_idx, pam_dom_idx, ppl1_dom_idx,
        pam_dan_top40, ppl1_dan_idx, lif_params, device, args.seed,
        apl_fb=apl_s0_o, probe_ms=args.stage0_ms, dan_norm_hz=args.dan_hz, max_jaccard_gate=args.max_jaccard_gate,
    )
    del apl_s0_o

    apl_s0_r = GradedAPLFeedback(conn.n_neurons, 2, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device)
    s0_reflex = run_stage0_reflex(
        conn.W_csr, conn.n_neurons, sugar_v783, bitter_v783, mn9_v783,
        lif_params, device, args.seed + 50, apl_fb=apl_s0_r, reflex_ms=args.reflex_ms,
    )
    del apl_s0_r

    g0_pass = bool(s0_odors["ok"] and s0_reflex["gate_mn9_ge_40hz"] and s0_reflex["gate_supp_ge_80pct"])
    if not g0_pass:
        print("\n[ABORT] Stage 0 Pre-Flight Gate FAILED.")
        metrics_path.write_text(json.dumps({
            "stage0_aborted": True, "stage0_odors": s0_odors, "stage0_reflex": s0_reflex,
        }, indent=2), encoding="utf-8")
        sys.exit(0)

    v_pre = s0_odors["v_pre"]
    d_pam_base = float(min(0.90, max(v["d_pam_raw"] for v in s0_odors["per_cue"].values()) + 0.05))
    d_ppl1_base = float(min(0.90, max(v["d_ppl1_raw"] for v in s0_odors["per_cue"].values()) + 0.05))
    print(f"Phasic DAN baselines (D/E/F max+0.05): d_pam_base={d_pam_base:.4f}, d_ppl1_base={d_ppl1_base:.4f}")

    # Split exact KC->MBON plastic mask at B=32
    kc_mask_n = np.zeros(conn.n_neurons, dtype=bool)
    mbon_mask_n = np.zeros(conn.n_neurons, dtype=bool)
    kc_mask_n[np.array(kc_idx, dtype=np.int32)] = True
    mbon_mask_n[np.array(mbon_all_idx, dtype=np.int32)] = True
    plastic_mask = kc_mask_n[conn.csr_pre] & mbon_mask_n[conn.csr_post]
    n_mb_edges = int(plastic_mask.sum())
    W_frozen_csr, plastic_edges = split_connectome(conn, plastic_mask, batch_size=B, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, plastic_edges, conn.n_neurons, batch_size=B, device=device)
    print(f"Plastic KC->MBON edges: {n_mb_edges:,} | Split max_abs_diff (B=32) = {max_diff:.3e} mV")
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(conn.n_neurons, B, W_frozen_csr, params=lif_params, plastic_edges=plastic_edges, device=device, seed=args.seed)
    apl_32 = GradedAPLFeedback(conn.n_neurons, B, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        pam_dan_idx=pam_dan_top40,
        ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx,
        mbon_pam_dom_idx=pam_dom_idx,
        mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=MBPlasticityParams(
            dt=lif_params.dt, tau_e=args.tau_e, eta=args.eta, beta_rec=args.beta_rec,
            bound_mult=args.bound_mult, w_syn=args.w_syn, dan_norm_hz=args.dan_hz,
            tau_fast=args.tau_fast, tau_pred=args.tau_pred, pe_thresh=args.pe_thresh,
            k_pe=args.k_pe, shuffle_seed=args.seed, d_pam_base=d_pam_base, d_ppl1_base=d_ppl1_base,
        ),
        lane_policy_override=V40_LANE_POLICIES,
    )
    homeo = HomeostaticBank(
        plastic_edges=plastic_edges, n_neurons=conn.n_neurons,
        lane_modes=["none"] * 8 + ["norm"] * 24,
        params=HomeostasisParams(dt=lif_params.dt, alpha_norm=args.alpha_norm, homeo_interval_ms=10.0),
    )
    d_osc = mb_plast.d_osc
    print(f"d_osc={d_osc:.4f} | eta_base={args.eta:.4f} | eta_pulsed={args.eta/d_osc:.5f}")

    pam_dom_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_dom_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    all_poi_train = sorted(set(odor_d + odor_e + odor_f + bg_alpn + pam_dan_top40 + ppl1_dan_idx))
    pos = {i: p for p, i in enumerate(all_poi_train)}

    def _pack_trial(odor_list: list[int], c0_reinf: str) -> tuple[torch.Tensor, torch.Tensor]:
        rates = torch.zeros((len(all_poi_train), B), dtype=torch.float32, device=device)
        for i in odor_list:
            rates[pos[i], :] = args.odor_hz
        c1_reinf = "ppl1" if c0_reinf == "pam" else "pam"
        for b in range(B):
            r_type = c1_reinf if (b % 2 == 1) else c0_reinf
            d_list = pam_dan_top40 if r_type == "pam" else ppl1_dan_idx
            for i in d_list:
                rates[pos[i], b] = args.dan_hz
        return sim.configure_poisson_inputs(all_poi_train, rates, zero_refractory_on_active=True)

    p_D_pam = _pack_trial(odor_d, "pam")
    p_E_ppl1 = _pack_trial(odor_e, "ppl1")
    p_D_ppl1 = _pack_trial(odor_d, "ppl1")
    p_E_pam = _pack_trial(odor_e, "pam")
    p_rest = sim.configure_poisson_inputs(all_poi_train, torch.zeros((len(all_poi_train), B), dtype=torch.float32, device=device), zero_refractory_on_active=True)

    wash_rates = torch.zeros((len(all_poi_train), B), dtype=torch.float32, device=device)
    for i in odor_f:
        wash_rates[pos[i], :] = args.odor_hz
    for i in bg_alpn:
        wash_rates[pos[i], :] = args.wash_alpn_hz
    p_wash = sim.configure_poisson_inputs(all_poi_train, wash_rates, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    def _check_finite(label: str) -> None:
        if not bool(torch.isfinite(plastic_edges.weights).all().item()):
            raise RuntimeError(f"Non-finite weights detected after {label}!")

    def _run_block_trials(trials: list[tuple[torch.Tensor, torch.Tensor]], desc: str, block_seed: int) -> None:
        t_b0 = time.perf_counter()
        sim.reset_state()
        apl_32.reset()
        mb_plast.reset_traces()
        sim.rng.manual_seed(block_seed)
        n_act = int(round(args.active_ms / lif_params.dt))
        n_iti = int(round(args.iti_ms / lif_params.dt))
        total_steps = len(trials) * (n_act + n_iti)
        step_g = 0
        with tqdm(total=total_steps, desc=desc, unit="step", leave=False) as pbar:
            for (pi_act, pp_act) in trials:
                for pi, pp, n_s in ((pi_act, pp_act, n_act), (p_rest[0], p_rest[1], n_iti)):
                    for _ in range(n_s):
                        step_g += 1
                        t_ms = step_g * lif_params.dt
                        apl_32.inject_into_g(sim.g)
                        spk = sim.step(pi, pp)
                        apl_32.update(spk)
                        mb_plast.update(spk, t_ms=t_ms)
                        homeo.apply(step_g)
                    pbar.update(n_s)
        _check_finite(desc)
        print(f"  [Done] {desc:28s} | {time.perf_counter() - t_b0:5.1f} s | elapsed={time.perf_counter() - t0:6.1f} s")

    def _run_unbaselined_wash(dur_ms: float, block_seed: int) -> dict[str, Any]:
        t_b0 = time.perf_counter()
        sim.reset_state()
        apl_32.reset()
        mb_plast.reset_traces()
        sim.rng.manual_seed(block_seed)
        # EXPLICITLY DISABLE phasic baseline subtraction for Block 2 ONLY
        mb_plast.set_dan_baselines(0.0, 0.0)
        n_s = int(round(dur_ms / lif_params.dt))
        pi, pp = p_wash
        g_sum = torch.zeros(B, dtype=torch.float32, device=device)
        dp_raw_sum = torch.zeros(B, dtype=torch.float32, device=device)
        dl_raw_sum = torch.zeros(B, dtype=torch.float32, device=device)
        with tqdm(total=n_s, desc="Block 2 Un-Baselined Wash", unit="step", leave=False) as pbar:
            for step_g in range(1, n_s + 1):
                t_ms = step_g * lif_params.dt
                apl_32.inject_into_g(sim.g)
                spk = sim.step(pi, pp)
                apl_32.update(spk)
                g_m, _dp_e, _dl_e, dp_raw, dl_raw = mb_plast.update(spk, t_ms=t_ms)
                homeo.apply(step_g)
                g_sum.add_(g_m)
                dp_raw_sum.add_(dp_raw)
                dl_raw_sum.add_(dl_raw)
                if step_g % 1000 == 0:
                    pbar.update(1000)
        # RESTORE Stage 0 phasic baselines immediately after Block 2
        mb_plast.set_dan_baselines(d_pam_base, d_ppl1_base)
        _check_finite("Block 2 Un-Baselined Wash")
        print(f"  [Done] {'Block 2 Un-Baselined Wash':28s} | {time.perf_counter() - t_b0:5.1f} s | elapsed={time.perf_counter() - t0:6.1f} s")
        return {
            "mean_g_mbon": [float(x) for x in (g_sum / max(n_s, 1)).cpu().tolist()],
            "mean_d_pam_raw": [float(x) for x in (dp_raw_sum / max(n_s, 1)).cpu().tolist()],
            "mean_d_ppl1_raw": [float(x) for x in (dl_raw_sum / max(n_s, 1)).cpu().tolist()],
        }

    probe_cues = ["odor_d", "odor_e", "odor_f"]
    fwd_trials = [p_D_pam, p_E_ppl1] * args.n_cycles
    rev_trials = [p_D_ppl1, p_E_pam] * args.n_cycles

    print(f"\n--- Running 5-Epoch Stress Protocol (B=32, {args.n_cycles} cycles/epoch, wash={args.wash_ms:.0f} ms) ---")
    # Block 1: Acquisition (D+PAM / E+PPL1 for C0)
    _run_block_trials(fwd_trials, "Block 1 Acq (D+/E-)", args.seed + 101)
    st_p1 = mb_plast.stats()
    w_p1 = plastic_edges.weights.clone()
    p1 = run_frozen_probe(sim, cues, probe_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, 1, args.seed, apl_32)

    # Block 2: Long Un-Baselined Noisy Distractor Wash (5,000 ms, d_base=0/0)
    b2_tel = _run_unbaselined_wash(args.wash_ms, args.seed + 202)
    st_p2 = mb_plast.stats()
    b2_drift_delta = (torch.linalg.vector_norm(plastic_edges.weights - w_p1, dim=0) / mb_plast._w_init_norm).cpu().tolist()
    del w_p1
    p2 = run_frozen_probe(sim, cues, probe_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, 2, args.seed, apl_32)

    # Block 3: Reversal 1 (D+PPL1 / E+PAM for C0)
    _run_block_trials(rev_trials, "Block 3 Rev 1 (D-/E+)", args.seed + 303)
    st_p3 = mb_plast.stats()
    p3 = run_frozen_probe(sim, cues, probe_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, 3, args.seed, apl_32)

    # Block 4: Reversal 2 (D+PAM / E+PPL1 for C0)
    _run_block_trials(fwd_trials, "Block 4 Rev 2 (D+/E-)", args.seed + 404)
    st_p4 = mb_plast.stats()
    p4 = run_frozen_probe(sim, cues, probe_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, 4, args.seed, apl_32)

    # Block 5: Reversal 3 (D+PPL1 / E+PAM for C0)
    _run_block_trials(rev_trials, "Block 5 Rev 3 (D-/E+)", args.seed + 505)
    st_p5 = mb_plast.stats()
    p5 = run_frozen_probe(sim, cues, probe_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, 5, args.seed, apl_32)

    # Stage C: Final Innate Sugar/Bitter Feeding Reflex Preservation (Frozen, B=32)
    t_c0 = time.perf_counter()
    stage_c = run_stage_c_reflex(sim, sugar_v783, bitter_v783, mn9_v783, args.reflex_ms, args.seed, apl_32)
    print(f"  [Done] {'Stage C Final Reflex':28s} | {time.perf_counter() - t_c0:5.1f} s | elapsed={time.perf_counter() - t0:6.1f} s")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    total_sim_ms = (
        4 * (2 * args.n_cycles * (args.active_ms + args.iti_ms))
        + args.wash_ms
        + 5 * (3 * args.probe_ms)
        + 2 * args.reflex_ms
    )
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

    # Per-lane scores aligned to each epoch's target contingency
    s1, d1_d, d1_e = _pair_score(p1, v_pre, "odor_d", "odor_e", B, reversed_phase=False)
    s2, d2_d, d2_e = _pair_score(p2, v_pre, "odor_d", "odor_e", B, reversed_phase=False)
    s3, d3_d, d3_e = _pair_score(p3, v_pre, "odor_d", "odor_e", B, reversed_phase=True)
    s4, d4_d, d4_e = _pair_score(p4, v_pre, "odor_d", "odor_e", B, reversed_phase=False)
    s5, d5_d, d5_e = _pair_score(p5, v_pre, "odor_d", "odor_e", B, reversed_phase=True)

    df1 = [abs(p1["odor_f"]["valence"][b] - v_pre["odor_f"]) for b in range(B)]
    df2 = [abs(p2["odor_f"]["valence"][b] - v_pre["odor_f"]) for b in range(B)]
    df3 = [abs(p3["odor_f"]["valence"][b] - v_pre["odor_f"]) for b in range(B)]
    df4 = [abs(p4["odor_f"]["valence"][b] - v_pre["odor_f"]) for b in range(B)]
    df5 = [abs(p5["odor_f"]["valence"][b] - v_pre["odor_f"]) for b in range(B)]

    print(f"\nWall={wall_sec:.1f} s ({total_sim_ms / max(wall_sec, 1e-6):.1f} sim_ms/s) | "
          f"Peak VRAM={peak_bytes / (1024**2):.1f} MB ({peak_bytes / (1024**3):.3f} GB)")
    print(f"Block 2 un-baselined raw DAN mean (all 32 lanes): "
          f"PAM={np.mean(b2_tel['mean_d_pam_raw']):.4f} ({np.mean(b2_tel['mean_d_pam_raw'])*args.dan_hz:.2f} Hz) | "
          f"PPL1={np.mean(b2_tel['mean_d_ppl1_raw']):.4f} ({np.mean(b2_tel['mean_d_ppl1_raw'])*args.dan_hz:.2f} Hz)")

    print(
        f"\n{'Arm (N=8)':>20} | {'P1 Acq':>13} {'P2 Ret':>13} {'P3 Rev1':>13} {'P4 Rev2':>13} {'P5 Rev3':>13} | "
        f"{'Ret%':>6} {'B2dL2':>6} {'G_B2':>5} {'|dF|P2':>6} {'Drift':>6} {'MaxW':>5} | {'MN9_S':>5} {'Supp%':>5}"
    )
    print("-" * 166)

    arm_summaries: list[dict[str, Any]] = []
    per_arm_raw: dict[str, dict[str, list[float]]] = {}
    for ai, name in enumerate(V40_ARM_NAMES):
        idx = list(range(8 * ai, 8 * (ai + 1)))
        c0_idx = [b for b in idx if (b % 2) == 0]
        c1_idx = [b for b in idx if (b % 2) == 1]
        tw_idx = list(range(4 * ai, 4 * (ai + 1)))

        p1_a = [s1[b] for b in idx]
        p2_a = [s2[b] for b in idx]
        p3_a = [s3[b] for b in idx]
        p4_a = [s4[b] for b in idx]
        p5_a = [s5[b] for b in idx]
        p1_m = float(np.mean(p1_a))
        ret_a = [s2[b] / p1_a[k] if abs(p1_a[k]) > 0.03 else 0.0 for k, b in enumerate(idx)]
        ret_ratio_of_means = float(np.mean(p2_a) / p1_m) if abs(p1_m) > 0.03 else 0.0
        rev_delta_a = [p5_a[k] - p3_a[k] for k in range(8)]
        b2_d_a = [float(b2_drift_delta[b]) for b in idx]
        b2_g_a = [float(b2_tel["mean_g_mbon"][b]) for b in idx]
        df_p1_a = [df1[b] for b in idx]
        df_p2_a = [df2[b] for b in idx]
        df_p3_a = [df3[b] for b in idx]
        df_p4_a = [df4[b] for b in idx]
        df_p5_a = [df5[b] for b in idx]
        df_max_a = [max(df1[b], df2[b], df3[b], df4[b], df5[b]) for b in idx]

        per_arm_raw[name] = {
            "p1": p1_a, "p2": p2_a, "p3": p3_a, "p4": p4_a, "p5": p5_a,
            "ret_ratio": ret_a, "rev3_minus_rev1": rev_delta_a,
            "b2_drift_delta": b2_d_a, "abs_dval_f_p2": df_p2_a,
            "drift_p5": [st_p5["rel_l2_drift"][b] for b in idx],
            "sugar_hz": [stage_c["sugar_hz"][b] for b in idx],
            "supp_pct": [stage_c["bitter_suppression_pct"][b] for b in idx],
        }

        rec = {
            "arm": name,
            "lanes": idx,
            "p1_acq": _summary_stats(p1_a, [s1[b] for b in c0_idx], [s1[b] for b in c1_idx]),
            "p2_ret": _summary_stats(p2_a, [s2[b] for b in c0_idx], [s2[b] for b in c1_idx]),
            "p3_rev1": _summary_stats(p3_a, [s3[b] for b in c0_idx], [s3[b] for b in c1_idx]),
            "p4_rev2": _summary_stats(p4_a, [s4[b] for b in c0_idx], [s4[b] for b in c1_idx]),
            "p5_rev3": _summary_stats(p5_a, [s5[b] for b in c0_idx], [s5[b] for b in c1_idx]),
            "ret_ratio": _summary_stats(ret_a),
            "ret_ratio_of_means": ret_ratio_of_means,
            "rev3_minus_rev1": _summary_stats(rev_delta_a),
            "b2_drift_delta": _summary_stats(b2_d_a),
            "b2_mean_g_mbon": _summary_stats(b2_g_a),
            "abs_dval_f_p1": _summary_stats(df_p1_a),
            "abs_dval_f_p2": _summary_stats(df_p2_a),
            "abs_dval_f_p3": _summary_stats(df_p3_a),
            "abs_dval_f_p4": _summary_stats(df_p4_a),
            "abs_dval_f_p5": _summary_stats(df_p5_a),
            "abs_dval_f_max_all": _summary_stats(df_max_a),
            "drift_p1": _summary_stats([st_p1["rel_l2_drift"][b] for b in idx]),
            "drift_p2": _summary_stats([st_p2["rel_l2_drift"][b] for b in idx]),
            "drift_p3": _summary_stats([st_p3["rel_l2_drift"][b] for b in idx]),
            "drift_p4": _summary_stats([st_p4["rel_l2_drift"][b] for b in idx]),
            "drift_p5": _summary_stats([st_p5["rel_l2_drift"][b] for b in idx]),
            "max_abs_w_p5": _summary_stats([st_p5["max_abs_w"][b] for b in idx]),
            "zeroed_frac_p5": _summary_stats([st_p5["zeroed_frac"][b] for b in idx]),
            "twin_cos_dist_p1": _summary_stats([st_p1["twin_cos_dist"][t] for t in tw_idx]),
            "twin_cos_dist_p2": _summary_stats([st_p2["twin_cos_dist"][t] for t in tw_idx]),
            "twin_cos_dist_p3": _summary_stats([st_p3["twin_cos_dist"][t] for t in tw_idx]),
            "twin_cos_dist_p4": _summary_stats([st_p4["twin_cos_dist"][t] for t in tw_idx]),
            "twin_cos_dist_p5": _summary_stats([st_p5["twin_cos_dist"][t] for t in tw_idx]),
            "stage_c_sugar_hz": _summary_stats([stage_c["sugar_hz"][b] for b in idx]),
            "stage_c_sugar_bitter_hz": _summary_stats([stage_c["sugar_bitter_hz"][b] for b in idx]),
            "stage_c_supp_pct": _summary_stats([stage_c["bitter_suppression_pct"][b] for b in idx]),
            "per_lane_scores": {
                "p1": p1_a, "p2": p2_a, "p3": p3_a, "p4": p4_a, "p5": p5_a,
                "dval_d_p1": [d1_d[b] for b in idx], "dval_e_p1": [d1_e[b] for b in idx],
                "dval_d_p3": [d3_d[b] for b in idx], "dval_e_p3": [d3_e[b] for b in idx],
                "dval_d_p5": [d5_d[b] for b in idx], "dval_e_p5": [d5_e[b] for b in idx],
                "abs_dval_f_p2": df_p2_a,
                "b2_drift_delta": b2_d_a,
                "stage_c_sugar_hz": [stage_c["sugar_hz"][b] for b in idx],
                "stage_c_sugar_bitter_hz": [stage_c["sugar_bitter_hz"][b] for b in idx],
                "stage_c_supp_pct": [stage_c["bitter_suppression_pct"][b] for b in idx],
            },
        }
        arm_summaries.append(rec)
        print(
            f"{name:>20s} | {rec['p1_acq']['mean']:+6.3f}±{rec['p1_acq']['sd']:.3f} "
            f"{rec['p2_ret']['mean']:+6.3f}±{rec['p2_ret']['sd']:.3f} "
            f"{rec['p3_rev1']['mean']:+6.3f}±{rec['p3_rev1']['sd']:.3f} "
            f"{rec['p4_rev2']['mean']:+6.3f}±{rec['p4_rev2']['sd']:.3f} "
            f"{rec['p5_rev3']['mean']:+6.3f}±{rec['p5_rev3']['sd']:.3f} | "
            f"{100*rec['ret_ratio_of_means']:5.1f}% {rec['b2_drift_delta']['mean']:6.4f} "
            f"{rec['b2_mean_g_mbon']['mean']:5.3f} {rec['abs_dval_f_p2']['mean']:6.3f} "
            f"{rec['drift_p5']['mean']:6.3f} {rec['max_abs_w_p5']['max']:5.1f} | "
            f"{rec['stage_c_sugar_hz']['mean']:5.1f} {rec['stage_c_supp_pct']['mean']:5.1f}"
        )

    # Welch t-tests & Cohen's d
    stats_tests = {
        "valence_pe_vs_nogate": {
            m: _welch_and_cohens_d(per_arm_raw["keyed_valence_pe"][m], per_arm_raw["keyed_bidir_nogate"][m])
            for m in ("p2", "ret_ratio", "b2_drift_delta", "abs_dval_f_p2")
        },
        "pulsed_norm_vs_valence_pe": {
            m: _welch_and_cohens_d(per_arm_raw["keyed_pulsed_norm"][m], per_arm_raw["keyed_valence_pe"][m])
            for m in ("p1", "p2", "p3", "p4", "p5", "rev3_minus_rev1", "b2_drift_delta", "drift_p5")
        },
    }

    # Pre-registered Pass Gates (per arm)
    by = {r["arm"]: r for r in arm_summaries}
    ctrl = by["frozen_ctrl"]
    g1_ctrl = bool(
        all(abs(ctrl[k]["mean"]) < 0.05 for k in ("p1_acq", "p2_ret", "p3_rev1", "p4_rev2", "p5_rev3"))
        and ctrl["drift_p5"]["max"] == 0.0
    )
    per_arm_gates: dict[str, dict[str, bool]] = {}
    for name in ("keyed_bidir_nogate", "keyed_valence_pe", "keyed_pulsed_norm"):
        r = by[name]
        g2 = bool(r["p1_acq"]["mean"] >= 0.15)
        g3 = bool(
            r["ret_ratio_of_means"] >= 0.70
            and r["abs_dval_f_p2"]["mean"] <= 0.08
            and r["twin_cos_dist_p2"]["mean"] > 0.005
        )
        max_df_mean = max(r[k]["mean"] for k in ("abs_dval_f_p1", "abs_dval_f_p2", "abs_dval_f_p3", "abs_dval_f_p4", "abs_dval_f_p5"))
        g4 = bool(
            r["p3_rev1"]["mean"] >= 0.15
            and r["p4_rev2"]["mean"] >= 0.15
            and r["p5_rev3"]["mean"] >= 0.15
            and r["p5_rev3"]["mean"] >= 0.75 * r["p3_rev1"]["mean"]
            and max_df_mean <= 0.10
            and r["max_abs_w_p5"]["max"] < 500.0
        )
        g5 = bool(r["stage_c_sugar_hz"]["mean"] >= 40.0 and r["stage_c_supp_pct"]["mean"] >= 80.0)
        per_arm_gates[name] = {
            "G0_stage0": g0_pass,
            "G1_frozen_ctrl": g1_ctrl,
            "G2_acq_ge_015": g2,
            "G3_wash_ret_anchor_twin": g3,
            "G4_multi_rev_stability": g4,
            "G5_final_reflex": g5,
            "ALL_PASS": bool(g0_pass and g1_ctrl and g2 and g3 and g4 and g5),
        }

    print("\n--- Pre-Registered Pass Gates (G0..G5) ---")
    print(f"  G0_stage0      : {'PASS' if g0_pass else 'FAIL'}")
    print(f"  G1_frozen_ctrl : {'PASS' if g1_ctrl else 'FAIL'}")
    for name, gd in per_arm_gates.items():
        print(
            f"  {name:>20s} | G2_Acq={'P' if gd['G2_acq_ge_015'] else 'F'} | "
            f"G3_Wash={'P' if gd['G3_wash_ret_anchor_twin'] else 'F'} | "
            f"G4_Rev={'P' if gd['G4_multi_rev_stability'] else 'F'} | "
            f"G5_Refl={'P' if gd['G5_final_reflex'] else 'F'} | ALL={'PASS' if gd['ALL_PASS'] else 'FAIL'}"
        )

    print("\n--- Welch t-tests & Cohen's d (N=8 vs N=8) ---")
    for comp_name, metrics in stats_tests.items():
        print(f"  [{comp_name}]")
        for m, st in metrics.items():
            print(
                f"    {m:>16s}: {st['a_mean']:+.4f}±{st['a_sd']:.4f} vs {st['b_mean']:+.4f}±{st['b_sd']:.4f} "
                f"| Δ={st['diff']:+.4f} | t={st['t_stat']:+.2f}, p={st['p_value']:.4g}, d={st['cohens_d']:+.2f}"
            )

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": conn.version,
        "batch_size": B,
        "n_flies_per_arm": 8,
        "nt_sign_repair": conn.metadata["nt_sign_repair"],
        "held_out_gloms": HELD_OUT_GLOMS,
        "ensembles": {"odor_d": odor_d, "odor_e": odor_e, "odor_f": odor_f, "n_bg_alpn": len(bg_alpn)},
        "reflex_ids_v783": {"sugar_right": len(sugar_v783), "bitter": len(bitter_v783), "mn9_left": mn9_v783},
        "n_neurons": conn.n_neurons,
        "n_plastic_kc_mbon_edges": n_mb_edges,
        "split_max_abs_diff_mV": max_diff,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "wall_sec": float(wall_sec),
        "total_sim_ms": float(total_sim_ms),
        "throughput_sim_ms_per_sec": float(total_sim_ms / max(wall_sec, 1e-9)),
        "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
        "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        "d_osc": d_osc,
        "dan_baselines_b1_b3_b4_b5": {"d_pam_base": d_pam_base, "d_ppl1_base": d_ppl1_base},
        "block2_unbaselined_dan_raw_mean": {
            "d_pam_raw": float(np.mean(b2_tel["mean_d_pam_raw"])),
            "d_ppl1_raw": float(np.mean(b2_tel["mean_d_ppl1_raw"])),
            "pam_hz": float(np.mean(b2_tel["mean_d_pam_raw"]) * args.dan_hz),
            "ppl1_hz": float(np.mean(b2_tel["mean_d_ppl1_raw"]) * args.dan_hz),
        },
        "params": vars(args),
        "stage0_aborted": False,
        "stage0_odors": s0_odors,
        "stage0_reflex": s0_reflex,
        "arm_summaries": arm_summaries,
        "stats_tests": stats_tests,
        "gates": {"G0_stage0": g0_pass, "G1_frozen_ctrl": g1_ctrl, "per_arm": per_arm_gates},
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(s0_reflex, arm_summaries, plot_path)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
