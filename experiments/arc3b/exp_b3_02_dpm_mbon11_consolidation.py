"""Arc 3B Experiment 2 (Gate G_B2): Endogenous DPM + MBON11-Driven Offline
gamma -> alpha/beta Sleep Consolidation with Complete E_gamma Wipe Proof (FlyWire v783).

Scientific & Anti-Cheating Guarantees:
  - @torch.no_grad() everywhere (zero backpropagation / zero surrogate gradients).
  - ZERO Sugar/Bitter GRNs, ZERO external PAM/PPL1 DAN Poisson, and ZERO external
    DPM Poisson during Offline Sleep Replay (assert == 0.0).
  - Strict compartment isolation:
      * Phase A (Wake, B=16, 4.6 s): ONLY E_gamma (26,386 edges) is plastic.
        E_ab (14,617 edges: KC_ab -> MBON_ab_only) is strictly frozen (dW_ab == 0).
      * Phase B (Sleep Replay, B=48, 5.0 s): ONLY E_ab is plastic, gated solely by
        endogenous DPM (>=60 Hz) and causal MBON11 deviation (r_m11 - r_m11_base).
        E_gamma is strictly frozen during sleep.
      * KILLER WIPE: Immediately after Sleep, E_gamma is RESET COMPLETELY back to
        naive w_init across all 48 lanes (assert max|E_gamma - w_init| == 0.0).
      * Phase C (Recall, B=48): Clean Odor_A vs Odor_B recall on strict non-overlapping
        MBON_ab_only (8 PAM vs 12 PPL1) at both APL=0.0005 and Wake_APL=0.0020.

6 Counterbalanced Arms (N=8/arm = 4 Clone-0 + 4 Clone-1):
  0. WakeOnly_NoSleep        (w_g_trained, eta_ab=0.0)
  1. Sleep_Intact_DPM_MBON11 (w_g_trained, eta_ab=0.12, real locks, intact DPM & MBON11)
  2. Sleep_Frozen_Naive_g    (w_g_frozen,  eta_ab=0.12, real locks)
  3. Sleep_NoDPM_Lesion      (w_g_trained, eta_ab=0.12, real locks, DPM clamped to v_rest in sleep)
  4. Sleep_NoMBON11_Memory   (w_g_trained w/ KC_g->MBON11 reset to w_init, eta_ab=0.12)
  5. Sleep_Shuffled_Locks    (w_g_trained, eta_ab=0.12, permuted MBON_ab locks, seed=42)

Saves JSON + 3-panel PNG to results/arc3b/.
"""

from __future__ import annotations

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
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))
if str(REPO_ROOT / "experiments" / "arc3b") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3b"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_02_dpm_mbon11_consolidation.json"
OUT_PNG = OUT_DIR / "exp_b3_02_dpm_mbon11_consolidation.png"

ARM_NAMES = [
    "WakeOnly_NoSleep",
    "Sleep_Intact_DPM_MBON11",
    "Sleep_Frozen_Naive_g",
    "Sleep_NoDPM_Lesion",
    "Sleep_NoMBON11_Memory",
    "Sleep_Shuffled_Locks",
]
CONTROL_ARMS = [a for a in ARM_NAMES if a != "Sleep_Intact_DPM_MBON11"]


class DualPlasticEdgeSet:
    """Composite wrapper injecting both E_gamma and E_ab currents into LIFSimulator."""

    def __init__(self, pe_gamma: rtx.PlasticEdgeSet, pe_ab: rtx.PlasticEdgeSet) -> None:
        self.pe_gamma = pe_gamma
        self.pe_ab = pe_ab

    @torch.no_grad()
    def compute_current(self, spk_del_f: torch.Tensor, out: torch.Tensor) -> None:
        self.pe_gamma.compute_current(spk_del_f, out=out)
        self.pe_ab.compute_current(spk_del_f, out=out)


class SleepDPMMBON11Plasticity:
    """Endogenous DPM + causal MBON11 three-factor plasticity on E_ab (zero external labels)."""

    def __init__(
        self,
        pe_ab: rtx.PlasticEdgeSet,
        n_neurons: int,
        mbon11_idx: list[int],
        dpm_idx: list[int],
        mbon_ab_pam: list[int],
        mbon_ab_ppl1: list[int],
        etas_per_lane: list[float],
        shuffled_lanes: list[bool],
        dt: float = 0.1,
        tau_e: float = 80.0,
        tau_fast: float = 150.0,
        tau_base: float = 1000.0,
        dpm_lo: float = 60.0,
        dpm_span: float = 40.0,
        m11_deadzone: float = 3.0,
        m11_span: float = 10.0,
        beta_rec: float = 0.6,
        bound_mult: float = 2.5,
        w_syn: float = 0.275,
        shuffle_seed: int = 42,
    ) -> None:
        self.edges = pe_ab
        self.n_neurons = int(n_neurons)
        self.B = pe_ab.batch_size
        self.device = pe_ab.weights.device
        self.dt = float(dt)
        self.dpm_lo = float(dpm_lo)
        self.dpm_span = float(dpm_span)
        self.m11_deadzone = float(m11_deadzone)
        self.m11_span = float(m11_span)
        self.beta_rec = float(beta_rec)

        self.m11_t = torch.tensor(mbon11_idx, dtype=torch.int64, device=self.device)
        self.dpm_t = torch.tensor(dpm_idx, dtype=torch.int64, device=self.device)

        pn = torch.zeros(n_neurons, device=self.device)
        pn[torch.tensor(mbon_ab_pam, dtype=torch.int64, device=self.device)] = 1.0
        ln = torch.zeros(n_neurons, device=self.device)
        ln[torch.tensor(mbon_ab_ppl1, dtype=torch.int64, device=self.device)] = 1.0
        ep_real = pn.index_select(0, pe_ab.post_idx)
        el_real = ln.index_select(0, pe_ab.post_idx)

        rng = np.random.default_rng(shuffle_seed)
        all_ab = np.array(sorted(set(mbon_ab_pam) | set(mbon_ab_ppl1)), dtype=np.int64)
        perm = rng.permutation(all_ab)
        n_p = len(mbon_ab_pam)
        ps = torch.zeros(n_neurons, device=self.device)
        ls = torch.zeros(n_neurons, device=self.device)
        ps[torch.from_numpy(perm[:n_p]).to(self.device)] = 1.0
        ls[torch.from_numpy(perm[n_p:]).to(self.device)] = 1.0
        ep_shuf = ps.index_select(0, pe_ab.post_idx)
        el_shuf = ls.index_select(0, pe_ab.post_idx)

        E = pe_ab.n_edges
        self.mask_pam = ep_real.unsqueeze(1).expand(E, self.B).clone()
        self.mask_ppl1 = el_real.unsqueeze(1).expand(E, self.B).clone()
        for bi, is_sh in enumerate(shuffled_lanes):
            if is_sh:
                self.mask_pam[:, bi] = ep_shuf
                self.mask_ppl1[:, bi] = el_shuf

        self.etas = torch.tensor(etas_per_lane, dtype=torch.float32, device=self.device).view(1, self.B)
        self._sign_col = pe_ab.sign.unsqueeze(1)
        self._w_max = (bound_mult * torch.clamp(pe_ab.w_init.abs(), min=w_syn)).unsqueeze(1).contiguous()
        self._de = math.exp(-dt / tau_e)
        self._df = math.exp(-dt / tau_fast)
        self._af = 1000.0 / tau_fast
        self._db = math.exp(-dt / tau_base)
        self._ab = 1000.0 / tau_base
        self.reset_traces()

    @torch.no_grad()
    def reset_traces(self) -> None:
        self.e_kc = torch.zeros((self.n_neurons, self.B), device=self.device)
        self.r_m11 = torch.zeros(self.B, device=self.device)
        self.r_m11_base = torch.zeros(self.B, device=self.device)
        self.r_dpm = torch.zeros(self.B, device=self.device)
        self.ever_updated = torch.zeros(self.B, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor, plasticity_enabled: bool = True) -> None:
        sf = spk_nb.to(torch.float32)
        self.e_kc.mul_(self._de).add_(sf)
        m11_now = sf.index_select(0, self.m11_t).mean(0)
        dpm_now = sf.index_select(0, self.dpm_t).mean(0)
        self.r_m11.mul_(self._df).add_(m11_now, alpha=self._af)
        self.r_m11_base.mul_(self._db).add_(m11_now, alpha=self._ab)
        self.r_dpm.mul_(self._df).add_(dpm_now, alpha=self._af)
        if not plasticity_enabled:
            return
        g_dpm = ((self.r_dpm - self.dpm_lo) / self.dpm_span).clamp(0.0, 1.0)
        delta = self.r_m11 - self.r_m11_base
        eff = torch.sign(delta) * (delta.abs() - self.m11_deadzone).clamp(min=0.0)
        u_pos = (eff / self.m11_span).clamp(0.0, 1.0)
        u_neg = (-eff / self.m11_span).clamp(0.0, 1.0)
        active_lanes = (g_dpm > 0.0) & ((u_pos > 0.0) | (u_neg > 0.0)) & (self.etas.squeeze(0) > 0.0)
        if not bool(active_lanes.any().item()):
            return
        self.ever_updated |= active_lanes
        e_pre = self.e_kc.index_select(0, self.edges.pre_idx).clamp(max=15.0)
        up_v, un_v = u_pos.view(1, self.B), u_neg.view(1, self.B)
        gd_v = g_dpm.view(1, self.B)
        drive = self.mask_pam * (un_v * self.beta_rec - up_v) + self.mask_ppl1 * (up_v * self.beta_rec - un_v)
        dw = self.etas * gd_v * e_pre * drive * self._sign_col
        self.edges.weights.add_(dw)
        mag = torch.minimum((self.edges.weights * self._sign_col).clamp(min=0.0), self._w_max)
        self.edges.weights.copy_(mag * self._sign_col)


def _compute_m_ab_weight(
    w_ab: np.ndarray,
    w0_ab: np.ndarray,
    pre_ab: np.ndarray,
    post_ab: np.ndarray,
    fw,
    part: dict[str, Any],
    odor_a: list[int],
    odor_b: list[int],
    is_clone1_48: list[bool],
) -> tuple[np.ndarray, dict[str, int]]:
    kc_ab_s = set(part["kc_ab"])
    pre_a = np.isin(fw.pre_arr, np.array(odor_a, dtype=np.int32)) & (fw.cnt_arr > 0)
    pre_b = np.isin(fw.pre_arr, np.array(odor_b, dtype=np.int32)) & (fw.cnt_arr > 0)
    kca = set(int(v) for v in np.unique(fw.post_arr[pre_a]) if int(v) in kc_ab_s)
    kcb = set(int(v) for v in np.unique(fw.post_arr[pre_b]) if int(v) in kc_ab_s)
    kca_only = kca - kcb
    kcb_only = kcb - kca

    pam_s = set(part["mbon_ab_pam"])
    ppl1_s = set(part["mbon_ab_ppl1"])
    m_a = np.array([int(u) in kca_only for u in pre_ab], dtype=bool)
    m_b = np.array([int(u) in kcb_only for u in pre_ab], dtype=bool)
    m_p = np.array([int(v) in pam_s for v in post_ab], dtype=bool)
    m_l = np.array([int(v) in ppl1_s for v in post_ab], dtype=bool)

    wa = np.abs(w_ab)
    w0 = np.abs(w0_ab)
    def _frac(mk: np.ndarray) -> np.ndarray:
        den = float(w0[mk].sum())
        return wa[mk].sum(axis=0) / max(den, 1e-12)

    va = _frac(m_a & m_l) - _frac(m_a & m_p)
    vb = _frac(m_b & m_l) - _frac(m_b & m_p)
    c1 = np.asarray(is_clone1_48, dtype=bool)
    m_ab = np.where(c1, vb - va, va - vb)
    return m_ab, {"kca_only": len(kca_only), "kcb_only": len(kcb_only), "edges_a_pam": int((m_a & m_p).sum()), "edges_a_ppl1": int((m_a & m_l).sum())}


def _compute_recall_valence(
    hz_a: np.ndarray,
    hz_b: np.ndarray,
    pam_idxs: list[int],
    ppl1_idxs: list[int],
    is_clone1_48: list[bool],
) -> dict[str, np.ndarray]:
    def _val(hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rp = hz[pam_idxs, :].mean(axis=0)
        rl = hz[ppl1_idxs, :].mean(axis=0)
        return (rl - rp) / (rl + rp + 1.0), (rl - rp)

    va, da = _val(hz_a)
    vb, db = _val(hz_b)
    c1 = np.asarray(is_clone1_48, dtype=bool)
    return {
        "dval": np.where(c1, vb - va, va - vb),
        "drate": np.where(c1, db - da, da - db),
        "val_csp": np.where(c1, vb, va),
        "val_csm": np.where(c1, va, vb),
    }


def _clone_center_vs_ctrl(arm_vals: np.ndarray, ctrl_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(arm_vals, dtype=np.float64)
    c = np.asarray(ctrl_vals, dtype=np.float64)
    a_cc = np.concatenate([a[:4] - c[:4].mean(), a[4:] - c[4:].mean()])
    c_cc = np.concatenate([c[:4] - c[:4].mean(), c[4:] - c[4:].mean()])
    return a_cc, c_cc


def _run_recall_probe(
    N: int, B: int, W_base, dual_pe, fw, apl_gain: float,
    p_a_idx, p_a_rates, p_b_idx, p_b_rates, seed: int, label: str,
) -> tuple[np.ndarray, np.ndarray]:
    sim = rtx.LIFSimulator(N, B, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), dual_pe, rtx.DEVICE, seed=seed)
    apl = b1b.PerLaneGradedAPL(N, B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [apl_gain] * B, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim.reset_state(); apl.reset()
    pia, ppa = sim.configure_poisson_inputs(p_a_idx, p_a_rates, True)
    hza = b1._run_window(sim, apl, pia, ppa, 10000, desc=f"{label} OdorA")
    sim.reset_state(); apl.reset()
    pib, ppb = sim.configure_poisson_inputs(p_b_idx, p_b_rates, True)
    hzb = b1._run_window(sim, apl, pib, ppb, 10000, desc=f"{label} OdorB")
    del sim, apl
    torch.cuda.empty_cache()
    return hza, hzb


def _make_figure(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor="#0b1120")
    labels = ["WakeOnly\nNoSleep", "Sleep\nIntact", "Sleep\nNaive γ", "Sleep\nNoDPM", "Sleep\nNoMBON11", "Sleep\nShufLocks"]
    colors = ["#64748b", "#10b981", "#38bdf8", "#f59e0b", "#f97316", "#f43f5e"]
    x = np.arange(len(ARM_NAMES))
    rng = np.random.default_rng(7)

    # Panel A: Synaptic weight consolidation M_ab_weight
    ax = axes[0]
    ax.set_facecolor("#0f172a")
    means = [res["arms"][a]["m_ab_weight_mean"] for a in ARM_NAMES]
    sds = [res["arms"][a]["m_ab_weight_sd"] for a in ARM_NAMES]
    ax.bar(x, means, yerr=sds, color=colors, alpha=0.82, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    for i, a in enumerate(ARM_NAMES):
        vals = np.asarray(res["arms"][a]["m_ab_weight_vals"])
        ax.scatter(x[i] + rng.uniform(-0.18, 0.18, len(vals)), vals, color="#f8fafc", s=16, zorder=4, alpha=0.85)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("A. Post-Sleep E_ab Weight Consolidation\n(KC_ab → MBON_ab_only, M_ab)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Fractional ΔW Index (CS+ − CS−)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)

    # Panel B: Post-wipe live spiking MBON_ab_only ΔValence (APL=0.0005 & Wake APL=0.0020)
    ax = axes[1]
    ax.set_facecolor("#0f172a")
    w = 0.36
    m05 = [res["arms"][a]["recall_apl0005"]["dval_mean"] for a in ARM_NAMES]
    s05 = [res["arms"][a]["recall_apl0005"]["dval_sd"] for a in ARM_NAMES]
    m20 = [res["arms"][a]["recall_apl0020"]["dval_mean"] for a in ARM_NAMES]
    s20 = [res["arms"][a]["recall_apl0020"]["dval_sd"] for a in ARM_NAMES]
    ax.bar(x - w / 2, m05, width=w, yerr=s05, color="#10b981", alpha=0.88, capsize=3, label="APL 0.0005 (Sleep)")
    ax.bar(x + w / 2, m20, width=w, yerr=s20, color="#38bdf8", alpha=0.82, capsize=3, label="APL 0.0020 (Wake)")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("B. POST-WIPE MBON_ab_only Recall\n(E_gamma wiped to w_init, max|Δ|=0.0)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("ΔValence_ab (CS+ − CS−)", color="#cbd5e1", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)
    ax.legend(facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel C: Post-wipe MBON_gamma & MBON11 sanity check (γ erased!)
    ax = axes[2]
    ax.set_facecolor("#0f172a")
    mg = [res["arms"][a]["recall_apl0005"]["gamma_dval_mean"] for a in ARM_NAMES]
    sg = [res["arms"][a]["recall_apl0005"]["gamma_dval_sd"] for a in ARM_NAMES]
    mm11 = [res["arms"][a]["recall_apl0005"]["mbon11_drate_mean"] for a in ARM_NAMES]
    ax.bar(x - w / 2, mg, width=w, yerr=sg, color="#a78bfa", alpha=0.85, capsize=3, label="MBON_g ΔValence (post-wipe)")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("C. Killer-Wipe Sanity Check (E_gamma = w_init)\nγ Memory Erased While α/β Holds Trace", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Post-Wipe MBON_g ΔValence", color="#a78bfa", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="y", colors="#cbd5e1"); ax.grid(axis="y", color="#1e293b", lw=0.6)
    ax2 = ax.twinx()
    ax2.plot(x, mm11, "o--", color="#fbbf24", lw=1.6, ms=5, label="MBON11 ΔHz (CS+−CS−)")
    ax2.set_ylabel("MBON11 ΔHz", color="#fbbf24", fontsize=9.5)
    ax2.tick_params(axis="y", colors="#fbbf24")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, loc="upper right")

    for a in axes:
        for sp_k in ("top", "right"):
            if a is not axes[2]:
                a.spines[sp_k].set_visible(False)
        for sp_k in ("bottom", "left"):
            a.spines[sp_k].set_color("#334155")

    fig.suptitle(
        f"Arc 3B exp_b3_02 — Endogenous DPM + MBON11 Offline Sleep Consolidation (FlyWire v783, G_B2={'PASS' if res['gate_g_b2']['pass'] else 'FAIL'})",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    odor_a = sorted(set(v7["odor_a"]["L"] + v7["odor_a"]["R"]))
    odor_b = sorted(set(v7["odor_b"]["L"] + v7["odor_b"]["R"]))

    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    N = fw.n_neurons
    part = b1._partition_v783_compartments(fw)

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True

    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())
    print(f"[Edges] E_gamma={int(e_gamma_mask.sum()):,} | E_ab={int(e_ab_mask.sum()):,} | Strict disjoint=True")

    # W_base excludes BOTH E_gamma and E_ab so DualPlasticEdgeSet injects both cleanly with zero double-counting
    W_base = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~(e_gamma_mask | e_ab_mask), rtx.DEVICE)

    pg_pre = torch.from_numpy(fw.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(fw.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((fw.cnt_arr[e_gamma_mask] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)

    pa_pre_np = fw.pre_arr[e_ab_mask].astype(np.int64)
    pa_post_np = fw.post_arr[e_ab_mask].astype(np.int64)
    pa_w0_np = (fw.cnt_arr[e_ab_mask] * fw.w_syn).astype(np.float32)
    pa_pre = torch.from_numpy(pa_pre_np).to(rtx.DEVICE)
    pa_post = torch.from_numpy(pa_post_np).to(rtx.DEVICE)
    pa_w0 = torch.from_numpy(pa_w0_np).to(rtx.DEVICE)

    forbidden_sleep = sorted(set(part["dan_all"]) | set(fw.sugar_idx) | set(fw.bitter_idx) | set(b1.DPM_V783))

    # =========================================================================
    # PHASE A: Counterbalanced Interleaved Wake Conditioning (E_gamma ONLY!)
    # =========================================================================
    print("\n=== PHASE A: Live Wake Conditioning (E_gamma ONLY, B=16, 4.6 s, eta=0.08, dW_ab==0) ===")
    t_a = time.perf_counter()
    B_wake = 16
    c0_w = [0, 1, 2, 3, 8, 9, 10, 11]
    c1_w = [4, 5, 6, 7, 12, 13, 14, 15]
    is_clone1_8 = [False] * 4 + [True] * 4

    pe_g_w = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_wake)
    pe_a_w = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_wake)
    dual_w = DualPlasticEdgeSet(pe_g_w, pe_a_w)
    plast_w = rtx.MBKeyedPlasticity(
        pe_g_w, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 8,
        eta=0.08, w_syn=fw.w_syn,
    )
    norm_w = rtx.SoftEINormBank(pe_g_w, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 8)
    sim_w = rtx.LIFSimulator(N, B_wake, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), dual_w, rtx.DEVICE, seed=42)
    apl_w = rtx.GradedAPLFeedback(N, B_wake, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim_w.reset_state(); apl_w.reset(); plast_w.reset_traces()

    pi_a, pp_a = sim_w.configure_poisson_inputs(
        *b1b._make_lane_poisson(N, B_wake, [
            (odor_a, slice(0, B_wake), 150.0),
            (fw.sugar_idx, c0_w, 100.0), (part["pam_g_top40"], c0_w, 150.0),
            (fw.bitter_idx, c1_w, 100.0), (part["ppl1_g_strict"], c1_w, 150.0),
        ]), True,
    )
    pi_b, pp_b = sim_w.configure_poisson_inputs(
        *b1b._make_lane_poisson(N, B_wake, [
            (odor_b, slice(0, B_wake), 150.0),
            (fw.bitter_idx, c0_w, 100.0), (part["ppl1_g_strict"], c0_w, 150.0),
            (fw.sugar_idx, c1_w, 100.0), (part["pam_g_top40"], c1_w, 150.0),
        ]), True,
    )

    soff = 0
    for bout in (1, 2):
        b1._run_window(sim_w, apl_w, pi_a, pp_a, 10000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"Wake B{bout} OdorA")
        soff += 10000
        b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"Wake B{bout} Wash1")
        soff += 2000
        b1._run_window(sim_w, apl_w, pi_b, pp_b, 10000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"Wake B{bout} OdorB")
        soff += 10000
        if bout == 1:
            b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast_w, norm=norm_w, step_offset=soff, desc=f"Wake B{bout} Wash2")
            soff += 2000

    dw_g = (pe_g_w.weights - pg_w0.unsqueeze(1)).abs()
    dw_a_wake_max = float((pe_a_w.weights - pa_w0.unsqueeze(1)).abs().max().item())
    dw_g_fr_max = float(dw_g[:, 0:8].max().item())
    dw_g_tr_mean = float(dw_g[:, 8:16].mean().item())
    assert dw_a_wake_max == 0.0, f"E_ab mutated during Wake! {dw_a_wake_max}"
    assert dw_g_fr_max == 0.0, f"Frozen E_gamma changed! {dw_g_fr_max}"
    assert dw_g_tr_mean > 0.0, "Trained E_gamma did not learn!"

    w_g_frozen = pe_g_w.weights[:, 0:8].detach().clone()
    w_g_trained = pe_g_w.weights[:, 8:16].detach().clone()
    wake_info = {
        "wall_sec": float(time.perf_counter() - t_a),
        "dw_gamma_frozen_max": dw_g_fr_max,
        "dw_gamma_trained_mean": dw_g_tr_mean,
        "dw_ab_wake_max": dw_a_wake_max,
    }
    print(f"  dW_g Frozen_max={dw_g_fr_max:.6f} | Trained_mean={dw_g_tr_mean:.6f} | dW_ab_wake_max={dw_a_wake_max:.6f} ({wake_info['wall_sec']:.1f} s)")
    del pe_g_w, pe_a_w, dual_w, plast_w, norm_w, sim_w, apl_w
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: Offline Sleep Replay Consolidation (B=48, E_ab ONLY, ZERO labels!)
    # =========================================================================
    print("\n=== PHASE B: Offline Sleep Replay Consolidation (B=48, 6 arms, APL=0.0005, ZERO taste/DAN/DPM Poisson) ===")
    t_b = time.perf_counter()
    B_sl = 48
    is_clone1_48 = is_clone1_8 * 6

    pe_g_s = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_sl)
    pe_a_s = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_sl)

    m11_edge_mask = torch.isin(pg_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    w_g_no_m11 = w_g_trained.clone()
    w_g_no_m11[m11_edge_mask, :] = pg_w0[m11_edge_mask].unsqueeze(1)

    w_g_init_48 = torch.cat([
        w_g_trained,   # Arm 0: WakeOnly_NoSleep
        w_g_trained,   # Arm 1: Sleep_Intact_DPM_MBON11
        w_g_frozen,    # Arm 2: Sleep_Frozen_Naive_g
        w_g_trained,   # Arm 3: Sleep_NoDPM_Lesion
        w_g_no_m11,    # Arm 4: Sleep_NoMBON11_Memory
        w_g_trained,   # Arm 5: Sleep_Shuffled_Locks
    ], dim=1)
    assert w_g_init_48.shape[1] == B_sl
    pe_g_s.weights.copy_(w_g_init_48)
    w_g_pre_sleep = pe_g_s.weights.detach().clone()

    etas_ab = [0.0] * 8 + [0.12] * 40
    shuf_lanes = [False] * 40 + [True] * 8
    norm_mask = [False] * 8 + [True] * 40
    dual_s = DualPlasticEdgeSet(pe_g_s, pe_a_s)
    plast_ab = SleepDPMMBON11Plasticity(
        pe_a_s, N, part["mbon11"], b1.DPM_V783, part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=etas_ab, shuffled_lanes=shuf_lanes, dt=0.1, w_syn=fw.w_syn, shuffle_seed=42,
    )
    norm_ab = rtx.SoftEINormBank(pe_a_s, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=norm_mask)
    sim_s = rtx.LIFSimulator(N, B_sl, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), dual_s, rtx.DEVICE, seed=77)
    apl_s = b1b.PerLaneGradedAPL(N, B_sl, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [0.0005] * B_sl, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim_s.reset_state(); apl_s.reset(); plast_ab.reset_traces()

    # Strictly ZERO taste GRNs, ZERO PAM/PPL1 DANs, ZERO external DPM drive!
    sa_idx, sa_rates = b1b._make_lane_poisson(N, B_sl, [(odor_a, slice(0, B_sl), 150.0)], forbidden=forbidden_sleep, tag="Sleep_OdorA")
    sb_idx, sb_rates = b1b._make_lane_poisson(N, B_sl, [(odor_b, slice(0, B_sl), 150.0)], forbidden=forbidden_sleep, tag="Sleep_OdorB")
    pia_s, ppa_s = sim_s.configure_poisson_inputs(sa_idx, sa_rates, True)
    pib_s, ppb_s = sim_s.configure_poisson_inputs(sb_idx, sb_rates, True)

    dpm_t = torch.tensor(b1.DPM_V783, dtype=torch.int64, device=rtx.DEVICE)
    dpm_arm3_cols = torch.arange(24, 32, dtype=torch.int64, device=rtx.DEVICE)
    v_rest = sim_s.params.v_rest

    def _run_sleep_seg(poi_i, poi_p, n_steps: int, enable_plast: bool, desc: str) -> tuple[np.ndarray, np.ndarray]:
        dpm_cnt = torch.zeros(B_sl, dtype=torch.int32, device=rtx.DEVICE)
        m11_cnt = torch.zeros(B_sl, dtype=torch.int32, device=rtx.DEVICE)
        m11_t = torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE)
        with torch.no_grad():
            for st in rtx._tqdm(range(n_steps), desc=desc, leave=False):
                # Causal DPM clamp during sleep for Arm 3 (lanes 24..31)
                sim_s.v[dpm_t[:, None], dpm_arm3_cols[None, :]] = v_rest
                sim_s.g[dpm_t[:, None], dpm_arm3_cols[None, :]] = 0.0
                apl_s.inject_into_g(sim_s.g)
                spk = sim_s.step(poi_i, poi_p)
                # Ensure DPM cannot spike on Arm 3 even from Poisson/delay tail
                spk[dpm_t[:, None], dpm_arm3_cols[None, :]] = False
                apl_s.update(spk)
                plast_ab.update(spk, plasticity_enabled=enable_plast)
                if enable_plast:
                    norm_ab.mask_norm[0].copy_(plast_ab.ever_updated)
                    norm_ab.apply(st + 1)
                dpm_cnt.add_(spk.index_select(0, dpm_t).sum(0).int())
                m11_cnt.add_(spk.index_select(0, m11_t).sum(0).int())
        dur_s = n_steps * 0.0001
        return (dpm_cnt.float().cpu().numpy() / (len(b1.DPM_V783) * dur_s), m11_cnt.float().cpu().numpy() / (len(part["mbon11"]) * dur_s))

    # 1.0 s unlabeled settling pass (0.5 s A + 0.5 s B, plasticity OFF)
    _run_sleep_seg(pia_s, ppa_s, 5000, False, "Sleep Settle A")
    _run_sleep_seg(pib_s, ppb_s, 5000, False, "Sleep Settle B")

    # 4.0 s unlabeled alternating consolidation pass (8 x 0.5 s)
    dpm_hist, m11_hist = [], []
    for k in range(4):
        da, ma = _run_sleep_seg(pia_s, ppa_s, 5000, True, f"Sleep Consol {k+1}A")
        db, mb = _run_sleep_seg(pib_s, ppb_s, 5000, True, f"Sleep Consol {k+1}B")
        dpm_hist.append(0.5 * (da + db))
        m11_hist.append(0.5 * (ma + mb))
    dpm_sleep_hz = np.mean(dpm_hist, axis=0)
    m11_sleep_hz = np.mean(m11_hist, axis=0)

    # Verify strict compartment isolation & causal DPM block
    dw_g_sleep_max = float((pe_g_s.weights - w_g_pre_sleep).abs().max().item())
    dw_ab_abs = (pe_a_s.weights - pa_w0.unsqueeze(1)).abs()
    dw_ab_arm0_max = float(dw_ab_abs[:, 0:8].max().item())
    dw_ab_arm3_max = float(dw_ab_abs[:, 24:32].max().item())
    assert dw_g_sleep_max == 0.0, f"E_gamma mutated during sleep! {dw_g_sleep_max}"
    assert dw_ab_arm0_max == 0.0, f"WakeOnly arm mutated E_ab! {dw_ab_arm0_max}"
    assert dw_ab_arm3_max == 0.0, f"NoDPM arm mutated E_ab! {dw_ab_arm3_max}"
    assert float(dpm_sleep_hz[24:32].max()) == 0.0, "NoDPM arm fired DPM spikes!"

    w_ab_np = pe_a_s.weights.detach().cpu().numpy()
    m_ab_vals, m_ab_meta = _compute_m_ab_weight(w_ab_np, pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_48)
    print(f"  Sleep wall={time.perf_counter() - t_b:.1f} s | dW_g_sleep_max={dw_g_sleep_max:.6f} | dW_ab_arm0={dw_ab_arm0_max:.6f} | dW_ab_arm3={dw_ab_arm3_max:.6f}")
    print(f"  E_ab odor-selective KC_ab: A_only={m_ab_meta['kca_only']}, B_only={m_ab_meta['kcb_only']} (edges A->PAM={m_ab_meta['edges_a_pam']}, A->PPL1={m_ab_meta['edges_a_ppl1']})")
    for ai, aname in enumerate(ARM_NAMES):
        sl = slice(ai * 8, (ai + 1) * 8)
        print(f"  Arm {ai} [{aname:23s}] | DPM={dpm_sleep_hz[sl].mean():5.1f} Hz | MB11={m11_sleep_hz[sl].mean():5.1f} Hz | |dW_ab|={float(dw_ab_abs[:, sl].mean().item()):.5f} | M_ab_w={m_ab_vals[sl].mean():+.4f}±{m_ab_vals[sl].std(ddof=1):.4f}")

    del sim_s, apl_s, plast_ab, norm_ab
    torch.cuda.empty_cache()

    # =========================================================================
    # KILLER WIPE: RESET E_gamma COMPLETELY BACK TO NAIVE w_init!
    # =========================================================================
    pe_g_s.weights.copy_(pg_w0.unsqueeze(1).expand_as(pe_g_s.weights))
    wipe_max = float((pe_g_s.weights - pg_w0.unsqueeze(1)).abs().max().item())
    assert wipe_max == 0.0, f"E_gamma wipe failed! max={wipe_max}"
    print(f"\n=== KILLER WIPE VERIFIED: max|E_gamma - w_init| = {wipe_max:.6f} across all {B_sl} lanes ===")

    # =========================================================================
    # PHASE C: Clean Post-Wipe Independent alpha/beta Recall Probes (plasticity OFF)
    # =========================================================================
    print("\n=== PHASE C: Clean Post-Wipe MBON_ab_only Recall Probes (ZERO taste/DAN/DPM Poisson) ===")
    dual_p = DualPlasticEdgeSet(pe_g_s, pe_a_s)
    hza_05, hzb_05 = _run_recall_probe(N, B_sl, W_base, dual_p, fw, 0.0005, sa_idx, sa_rates, sb_idx, sb_rates, 303, "Recall APL0.0005")
    hza_20, hzb_20 = _run_recall_probe(N, B_sl, W_base, dual_p, fw, 0.0020, sa_idx, sa_rates, sb_idx, sb_rates, 404, "Recall APL0.0020")

    ab05 = _compute_recall_valence(hza_05, hzb_05, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_48)
    ab20 = _compute_recall_valence(hza_20, hzb_20, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_48)
    g05 = _compute_recall_valence(hza_05, hzb_05, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_48)
    m11_05 = _compute_recall_valence(hza_05, hzb_05, part["mbon_g_pam"], part["mbon11"], is_clone1_48)
    c1_b = np.asarray(is_clone1_48, dtype=bool)
    m11_a = hza_05[part["mbon11"], :].mean(0)
    m11_b = hzb_05[part["mbon11"], :].mean(0)
    m11_drate_05 = np.where(c1_b, m11_b - m11_a, m11_a - m11_b)

    arms_out: dict[str, Any] = {}
    for ai, aname in enumerate(ARM_NAMES):
        sl = slice(ai * 8, (ai + 1) * 8)
        arms_out[aname] = {
            "dpm_sleep_hz_mean": float(dpm_sleep_hz[sl].mean()),
            "mbon11_sleep_hz_mean": float(m11_sleep_hz[sl].mean()),
            "dw_ab_abs_mean": float(dw_ab_abs[:, sl].mean().item()),
            "m_ab_weight_mean": float(m_ab_vals[sl].mean()),
            "m_ab_weight_sd": float(m_ab_vals[sl].std(ddof=1)),
            "m_ab_weight_vals": m_ab_vals[sl].tolist(),
            "recall_apl0005": {
                "dval_mean": float(ab05["dval"][sl].mean()),
                "dval_sd": float(ab05["dval"][sl].std(ddof=1)),
                "dval_vals": ab05["dval"][sl].tolist(),
                "drate_mean": float(ab05["drate"][sl].mean()),
                "drate_vals": ab05["drate"][sl].tolist(),
                "gamma_dval_mean": float(g05["dval"][sl].mean()),
                "gamma_dval_sd": float(g05["dval"][sl].std(ddof=1)),
                "mbon11_drate_mean": float(m11_drate_05[sl].mean()),
                "mbon11_drate_vals": m11_drate_05[sl].tolist(),
            },
            "recall_apl0020": {
                "dval_mean": float(ab20["dval"][sl].mean()),
                "dval_sd": float(ab20["dval"][sl].std(ddof=1)),
                "dval_vals": ab20["dval"][sl].tolist(),
                "drate_mean": float(ab20["drate"][sl].mean()),
                "drate_vals": ab20["drate"][sl].tolist(),
            },
        }
        a0 = arms_out[aname]
        print(
            f"  [{aname:23s}] M_ab={a0['m_ab_weight_mean']:+.4f} | "
            f"PostWipe ΔVal05={a0['recall_apl0005']['dval_mean']:+.4f}±{a0['recall_apl0005']['dval_sd']:.4f} ({a0['recall_apl0005']['drate_mean']:+5.2f} Hz) | "
            f"ΔVal20={a0['recall_apl0020']['dval_mean']:+.4f} | γ_dVal={a0['recall_apl0005']['gamma_dval_mean']:+.3f} | MB11_Δ={a0['recall_apl0005']['mbon11_drate_mean']:+5.2f}"
        )

    # Welch t-tests: Sleep_Intact vs all 5 controls (raw + clone-centered)
    print("\n--- Welch t-tests: Sleep_Intact_DPM_MBON11 vs ALL 5 Controls ---")
    intact = arms_out["Sleep_Intact_DPM_MBON11"]
    stats_out: dict[str, Any] = {}
    pass_05_raw, pass_05_cc, pass_wt = True, True, True
    for cname in CONTROL_ARMS:
        ctrl = arms_out[cname]
        w_wt = rtx._welch_d(intact["m_ab_weight_vals"], ctrl["m_ab_weight_vals"])
        w_05 = rtx._welch_d(intact["recall_apl0005"]["dval_vals"], ctrl["recall_apl0005"]["dval_vals"])
        w_20 = rtx._welch_d(intact["recall_apl0020"]["dval_vals"], ctrl["recall_apl0020"]["dval_vals"])
        a_cc, c_cc = _clone_center_vs_ctrl(intact["recall_apl0005"]["dval_vals"], ctrl["recall_apl0005"]["dval_vals"])
        w_05_cc = rtx._welch_d(a_cc, c_cc)
        stats_out[cname] = {"m_ab_weight": w_wt, "recall_apl0005_raw": w_05, "recall_apl0005_cc": w_05_cc, "recall_apl0020_raw": w_20}
        if not (w_05["p"] < 0.01 and abs(w_05["d"]) >= 0.8 and w_05["delta"] > 0.0):
            pass_05_raw = False
        if not (w_05_cc["p"] < 0.01 and abs(w_05_cc["d"]) >= 0.8 and w_05_cc["delta"] > 0.0):
            pass_05_cc = False
        if not (w_wt["p"] < 0.01 and abs(w_wt["d"]) >= 0.8 and w_wt["delta"] > 0.0):
            pass_wt = False
        print(
            f"  vs {cname:22s} | M_ab Δ={w_wt['delta']:+.4f} d={w_wt['d']:+5.2f} p={w_wt['p']:.2e} | "
            f"ΔVal05={w_05['delta']:+.4f} d={w_05['d']:+5.2f} p={w_05['p']:.2e} (cc p={w_05_cc['p']:.2e}) | "
            f"ΔVal20={w_20['delta']:+.4f} p={w_20['p']:.2e}"
        )

    g_b2_pass = bool(pass_05_raw and pass_wt and wipe_max == 0.0)
    out = {
        "experiment": "exp_b3_02_dpm_mbon11_consolidation",
        "connectome": "flywire_v783",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "phase_a_wake": wake_info,
        "sleep_isolation_checks": {
            "dw_gamma_during_sleep_max": dw_g_sleep_max,
            "dw_ab_arm0_wakeonly_max": dw_ab_arm0_max,
            "dw_ab_arm3_nodpm_max": dw_ab_arm3_max,
            "post_sleep_gamma_wipe_max": wipe_max,
        },
        "m_ab_meta": m_ab_meta,
        "arms": arms_out,
        "welch_vs_intact": stats_out,
        "gate_g_b2": {
            "pass": g_b2_pass,
            "pass_m_ab_weight_all5": pass_wt,
            "pass_recall_apl0005_raw_all5": pass_05_raw,
            "pass_recall_apl0005_cc_all5": pass_05_cc,
            "wipe_exact_zero": bool(wipe_max == 0.0),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out)
    print(f"\n[G_B2 Verdict] PASS={g_b2_pass} (wt_all5={pass_wt}, raw05_all5={pass_05_raw}, cc05_all5={pass_05_cc}, wipe_zero={wipe_max==0.0})")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
