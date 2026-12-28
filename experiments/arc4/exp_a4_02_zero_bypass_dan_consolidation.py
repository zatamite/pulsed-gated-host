"""Arc 4 Experiment 2 (Gate G_4_2): Zero-Bypass DAN_alpha_beta-Routed Offline
gamma -> alpha/beta Sleep Consolidation + Unlocked Wake-2 Protection (FlyWire v783).

Strictly Zero-Bypass Charter (@torch.no_grad() everywhere):
  - ZERO backpropagation, zero autograd, zero surrogate gradients.
  - ZERO Python MBON11 / DPM teaching bridge, zero odor-ID oracles.
  - ZERO Sugar/Bitter GRNs, zero external PAM/PPL1/DPM Poisson during Sleep & Recall.
  - ZeroBypassDANAlphaBetaPlasticity reads ONLY presynaptic KC_ab eligibility and real
    endogenous spikes of DAN_ab_strict (81 PAM_ab, 4 PPL1_ab) inside R1_Comp_Mod
    (g_ax=0.15, g_de=3.0, uniform scalar i_ton=0.18 on all 85 DAN_ab_strict neurons).
  - Exact E_gamma wipe (max|E_gamma - w_init| == 0.0) before G_4_2a Recall.
  - Wake-2 (G_4_2b) leaves ZeroBypassDANAlphaBetaPlasticity (eta_ab=0.10) AND
    i_ton=0.18 UNLOCKED/ON (no state-switch cheating!).

Saves:
  - results/arc4/exp_a4_02_zero_bypass_dan_consolidation.json
  - results/arc4/exp_a4_02_zero_bypass_dan_consolidation.png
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
for sub in ("experiments/arc3", "experiments/arc3b", "experiments/arc4", "scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_arc3_colab_notebook as nb_builder
import exp_a4_01_compartmental_dan_probe as a41
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_02_dpm_mbon11_consolidation as b2
import exp_b3_03_catastrophic_forgetting as b3
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_02_zero_bypass_dan_consolidation.json"
OUT_PNG = OUT_DIR / "exp_a4_02_zero_bypass_dan_consolidation.png"

# R1_Comp_Mod (winning regime from exp_a4_01 G_4_1)
G_AX = 0.15
G_DE = 3.0
I_TON = 0.18
SLEEP_APL = 0.0005
WAKE_APL = 0.0020

# Zero-bypass DAN_ab plasticity calibration
ETA_AB = 0.10
BETA_REC = 0.6
TAU_E_MS = 80.0
TAU_DAN_MS = 200.0
PAM_BASE_HZ = 25.0
PAM_SPAN_HZ = 25.0
PPL1_BASE_HZ = 0.0
PPL1_SPAN_HZ = 10.0

G42A_ARMS = [
    "WakeOnly_NoSleep",
    "Sleep_Intact",
    "Sleep_Frozen_Naive_g",
    "Sleep_NoMBONgOut",
    "Sleep_Shuffled_Locks",
]
G42A_CONTROLS = [a for a in G42A_ARMS if a != "Sleep_Intact"]

G42B_ARMS = [
    "Consol_NoInterference",
    "Consol_Wake2_CD_Unlocked",
    "Consol_Wake2_AB_Rev_Unlocked",
    "NoSleep_Wake2_AB_Rev_Unlocked",
]

ODOR_C_V783 = b3.ODOR_C_V783
ODOR_D_V783 = b3.ODOR_D_V783


class ZeroBypassDANAlphaBetaPlasticity:
    """Strictly local 3-factor KC_ab -> MBON_ab_only plasticity gated ONLY by real
    endogenous spikes from DAN_ab_strict (PAM_ab & PPL1_ab). Zero MBON11/DPM readout."""

    def __init__(
        self,
        pe_ab: rtx.PlasticEdgeSet,
        n_neurons: int,
        pam_ab_idx: list[int],
        ppl1_ab_idx: list[int],
        mbon_ab_pam: list[int],
        mbon_ab_ppl1: list[int],
        etas_per_lane: list[float],
        shuffled_lanes: list[bool],
        dt: float = 0.1,
        tau_e: float = TAU_E_MS,
        tau_dan: float = TAU_DAN_MS,
        pam_base_hz: float = PAM_BASE_HZ,
        pam_span_hz: float = PAM_SPAN_HZ,
        ppl1_base_hz: float = PPL1_BASE_HZ,
        ppl1_span_hz: float = PPL1_SPAN_HZ,
        beta_rec: float = BETA_REC,
        bound_mult: float = 2.5,
        w_syn: float = 0.275,
        shuf_seed: int = 42,
    ) -> None:
        self.edges = pe_ab
        self.n_neurons = int(n_neurons)
        self.B = pe_ab.batch_size
        self.device = pe_ab.weights.device
        self.dt = float(dt)
        self.pam_base_hz = float(pam_base_hz)
        self.pam_span_hz = float(pam_span_hz)
        self.ppl1_base_hz = float(ppl1_base_hz)
        self.ppl1_span_hz = float(ppl1_span_hz)
        self.beta_rec = float(beta_rec)

        assert len(etas_per_lane) == self.B
        assert len(shuffled_lanes) == self.B

        self.pam_dan_t = torch.tensor(pam_ab_idx, dtype=torch.int64, device=self.device)
        self.ppl1_dan_t = torch.tensor(ppl1_ab_idx, dtype=torch.int64, device=self.device)

        # Build compartment valence lock masks (real vs per-lane permuted MBON_ab_only labels)
        mbon_all = sorted(set(mbon_ab_pam) | set(mbon_ab_ppl1))
        assert len(mbon_all) == len(mbon_ab_pam) + len(mbon_ab_ppl1)
        pam_set = set(mbon_ab_pam)
        labels_real = [1 if m in pam_set else -1 for m in mbon_all]

        rng = np.random.default_rng(shuf_seed)
        labels_shuf = list(labels_real)
        rng.shuffle(labels_shuf)

        def _edge_masks(lbls: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            pn = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
            ln = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
            for m, lb in zip(mbon_all, lbls):
                if lb > 0:
                    pn[m] = 1.0
                else:
                    ln[m] = 1.0
            return pn.index_select(0, pe_ab.post_idx), ln.index_select(0, pe_ab.post_idx)

        ep_real, el_real = _edge_masks(labels_real)
        ep_shuf, el_shuf = _edge_masks(labels_shuf)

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
        self._dd = math.exp(-dt / tau_dan)
        self._ad = 1000.0 / tau_dan
        self.reset_traces()

    @torch.no_grad()
    def reset_traces(self) -> None:
        self.e_kc = torch.zeros((self.n_neurons, self.B), dtype=torch.float32, device=self.device)
        self.r_pam_dan = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        self.r_ppl1_dan = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        self.ever_updated = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.pam_sum_hz = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.ppl1_sum_hz = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.n_steps_seen = 0

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor, plasticity_enabled: bool = True) -> None:
        sf = spk_nb.to(torch.float32)
        self.e_kc.mul_(self._de).add_(sf)
        pam_now = sf.index_select(0, self.pam_dan_t).mean(0)
        ppl1_now = sf.index_select(0, self.ppl1_dan_t).mean(0)
        self.r_pam_dan.mul_(self._dd).add_(pam_now, alpha=self._ad)
        self.r_ppl1_dan.mul_(self._dd).add_(ppl1_now, alpha=self._ad)
        self.pam_sum_hz.add_(pam_now.to(torch.float64) * (1000.0 / self.dt))
        self.ppl1_sum_hz.add_(ppl1_now.to(torch.float64) * (1000.0 / self.dt))
        self.n_steps_seen += 1
        if not plasticity_enabled:
            return
        dp = ((self.r_pam_dan - self.pam_base_hz) / self.pam_span_hz).clamp(0.0, 1.0)
        dl = ((self.r_ppl1_dan - self.ppl1_base_hz) / self.ppl1_span_hz).clamp(0.0, 1.0)
        active_lanes = ((dp > 0.0) | (dl > 0.0)) & (self.etas.squeeze(0) > 0.0)
        if not bool(active_lanes.any().item()):
            return
        self.ever_updated |= active_lanes
        e_pre = self.e_kc.index_select(0, self.edges.pre_idx).clamp(max=15.0)
        dp_v, dl_v = dp.view(1, self.B), dl.view(1, self.B)
        drive = self.mask_pam * (dl_v * self.beta_rec - dp_v) + self.mask_ppl1 * (dp_v * self.beta_rec - dl_v)
        dw = self.etas * e_pre * drive * self._sign_col
        updated = self.edges.weights + dw
        mag = torch.minimum((updated * self._sign_col).clamp(min=0.0), self._w_max)
        # Mask update & clamp strictly to active lanes so frozen/inactive lanes remain bit-exact
        self.edges.weights.copy_(torch.where(active_lanes.view(1, self.B), mag * self._sign_col, self.edges.weights))

    def telemetry(self) -> tuple[np.ndarray, np.ndarray]:
        den = max(self.n_steps_seen, 1)
        return (
            (self.pam_sum_hz / den).cpu().numpy(),
            (self.ppl1_sum_hz / den).cpu().numpy(),
        )


def _compare_raw_and_cc(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    is_clone1: np.ndarray,
) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    w_raw = rtx._welch_d(a.tolist(), b.tolist())
    a_cc, b_cc = a41._clone_center(a, b, is_clone1)
    w_cc = rtx._welch_d(a_cc.tolist(), b_cc.tolist())
    return {
        "raw": w_raw,
        "cc": w_cc,
        "same_sign": bool(w_raw["delta"] * w_cc["delta"] > 0.0),
    }


def _make_figure(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=150)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)

    # Panel A: G_4_2a post-sleep M_ab weight consolidation (5 arms)
    ax = axes[0]
    a_labels = ["WakeOnly\nNoSleep", "Sleep\nIntact", "Sleep\nNaive γ", "Sleep\nNoMBONg", "Sleep\nShufLocks"]
    a_cols = ["#757575", "#2E7D32", "#1565C0", "#AD1457", "#EF6C00"]
    xa = np.arange(len(G42A_ARMS))
    m_means = [res["g42a"]["arms"][a]["m_ab_mean"] for a in G42A_ARMS]
    m_sems = [res["g42a"]["arms"][a]["m_ab_sd"] / np.sqrt(16.0) for a in G42A_ARMS]
    ax.bar(xa, m_means, yerr=m_sems, color=a_cols, capsize=3, alpha=0.88)
    for i, a in enumerate(G42A_ARMS):
        v = np.asarray(res["g42a"]["arms"][a]["m_ab_vals"])
        ax.scatter(xa[i] + rng.uniform(-0.16, 0.16, len(v)), v, color="#111111", s=10, alpha=0.55, zorder=4)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(a_labels, fontsize=8)
    ax.set_ylabel("M_ab Fractional ΔW Index (CS+ − CS−)")
    ax.set_title("A. G_4_2a Post-Sleep E_αβ Weights\n(Zero-Bypass DAN_ab Only, N=16/arm)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: G_4_2a post-E_gamma-wipe live spiking α/β(A/B) dVal & raw drate
    ax = axes[1]
    bw = 0.36
    dv_m = [res["g42a"]["arms"][a]["dval_mean"] for a in G42A_ARMS]
    dv_s = [res["g42a"]["arms"][a]["dval_sd"] / np.sqrt(16.0) for a in G42A_ARMS]
    dr_m = [res["g42a"]["arms"][a]["drate_mean"] for a in G42A_ARMS]
    dr_s = [res["g42a"]["arms"][a]["drate_sd"] / np.sqrt(16.0) for a in G42A_ARMS]
    ax.bar(xa - bw / 2, dv_m, bw, yerr=dv_s, color="#1565C0", capsize=2.5, label="α/β dVal (norm)")
    ax.set_ylabel("α/β dVal (norm, ±SEM)", color="#1565C0")
    ax.tick_params(axis="y", labelcolor="#1565C0")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(a_labels, fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(xa + bw / 2, dr_m, bw, yerr=dr_s, color="#C62828", capsize=2.5, alpha=0.82, label="α/β drate (Hz)")
    ax2.set_ylabel("α/β drate (Hz, ±SEM)", color="#C62828")
    ax2.tick_params(axis="y", labelcolor="#C62828")
    ax.set_title("B. G_4_2a Recall After Exact E_γ Wipe\n(max|ΔE_γ| == 0.0, APL=0.0005)", fontsize=10, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: G_4_2b unlocked Wake-2 dual-timescale coexistence
    ax = axes[2]
    b_labels = ["Consol\nNoIntf", "Consol\n+C/D Unlk", "Consol\n+ABRev Unlk", "NoSleep\n+ABRev Unlk"]
    xb = np.arange(len(G42B_ARMS))
    bw3 = 0.25
    ab_dv = [res["g42b"]["arms"][a]["ab_AB_dval_mean"] for a in G42B_ARMS]
    ab_dv_s = [res["g42b"]["arms"][a]["ab_AB_dval_sd"] / np.sqrt(16.0) for a in G42B_ARMS]
    g_ab = [res["g42b"]["arms"][a]["gamma_AB_drate_mean"] for a in G42B_ARMS]
    g_ab_s = [res["g42b"]["arms"][a]["gamma_AB_drate_sd"] / np.sqrt(16.0) for a in G42B_ARMS]
    g_cd = [res["g42b"]["arms"][a]["gamma_CD_drate_mean"] if res["g42b"]["arms"][a]["gamma_CD_drate_mean"] is not None else 0.0 for a in G42B_ARMS]
    g_cd_s = [res["g42b"]["arms"][a]["gamma_CD_drate_sd"] / np.sqrt(16.0) if res["g42b"]["arms"][a]["gamma_CD_drate_sd"] is not None else 0.0 for a in G42B_ARMS]
    ax.bar(xb - bw3, ab_dv, bw3, yerr=ab_dv_s, color="#2E7D32", capsize=2, label="α/β(A/B) dVal")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_ylabel("α/β(A/B) dVal (±SEM)", color="#2E7D32")
    ax.tick_params(axis="y", labelcolor="#2E7D32")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=7.8)
    ax3 = ax.twinx()
    ax3.bar(xb, g_ab, bw3, yerr=g_ab_s, color="#6A1B9A", capsize=2, alpha=0.84, label="γ(A/B) drate (Hz)")
    ax3.bar(xb + bw3, g_cd, bw3, yerr=g_cd_s, color="#00838F", capsize=2, alpha=0.84, label="γ(C/D) drate (Hz)")
    ax3.set_ylabel("γ drate (Hz, ±SEM)", color="#6A1B9A")
    ax3.tick_params(axis="y", labelcolor="#6A1B9A")
    ax.set_title("C. G_4_2b Unlocked Wake-2 Protection\n(η_ab=0.10 & i_ton=0.18 LEFT ON)", fontsize=10, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h3, l1 + l3, fontsize=7.2, loc="best")
    ax.grid(axis="y", alpha=0.25)

    v_a = "PASS" if res["gate_g_4_2"]["g42a_pass"] else "FAIL"
    v_b = "PASS" if res["gate_g_4_2"]["g42b_pass"] else "FAIL"
    fig.suptitle(
        f"Arc 4 Gate G_4_2 — Zero-Bypass DAN_αβ Consolidation & Unlocked Wake-2 (G_4_2a={v_a}, G_4_2b={v_b})",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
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

    # Disjoint E_gamma and E_ab
    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any()), "E_gamma and E_ab must be strictly disjoint!"
    base_keep = ~(e_gamma_mask | e_ab_mask)

    # DAN_ab_strict axonal vs dendritic edges
    dan_ab_m = np.zeros(N, dtype=bool); dan_ab_m[part["dan_ab_strict"]] = True
    ax_src_m = np.zeros(N, dtype=bool)
    ax_src_m[fw.kc_idx] = True
    ax_src_m[[fw.apl_l, fw.apl_r] + b1.DPM_V783] = True
    to_dan = dan_ab_m[fw.post_arr]
    e_ax = to_dan & ax_src_m[fw.pre_arr]
    e_de = to_dan & (~ax_src_m[fw.pre_arr])
    dan_t = torch.tensor(part["dan_ab_strict"], dtype=torch.int64, device=rtx.DEVICE)

    pg_pre = torch.from_numpy(fw.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(fw.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((fw.cnt_arr[e_gamma_mask] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)

    pa_pre_np = fw.pre_arr[e_ab_mask].astype(np.int64)
    pa_post_np = fw.post_arr[e_ab_mask].astype(np.int64)
    pa_w0_np = (fw.cnt_arr[e_ab_mask] * fw.w_syn).astype(np.float32)
    pa_pre = torch.from_numpy(pa_pre_np).to(rtx.DEVICE)
    pa_post = torch.from_numpy(pa_post_np).to(rtx.DEVICE)
    pa_w0 = torch.from_numpy(pa_w0_np).to(rtx.DEVICE)

    print(f"[Edges] E_gamma={int(e_gamma_mask.sum()):,} | E_ab={int(e_ab_mask.sum()):,} | DAN_ab ax={int(e_ax.sum()):,} de={int(e_de.sum()):,}")
    forbidden_sleep = sorted(set(part["dan_all"]) | set(fw.sugar_idx) | set(fw.bitter_idx) | set(b1.DPM_V783))

    N_ARM = 16
    is_clone1_16_list = [False] * 8 + [True] * 8
    is_clone1_16 = np.array(is_clone1_16_list, dtype=bool)
    c0_32 = list(range(0, 8)) + list(range(16, 24))
    c1_32 = list(range(8, 16)) + list(range(24, 32))

    # =========================================================================
    # STAGE 1: Wake 1 Conditioning (B=32, unmodified W_base_intact, E_gamma ONLY)
    # =========================================================================
    print("\n=== STAGE 1: Wake 1 Conditioning (B=32, W_base_intact, APL=0.0020, E_gamma ONLY, 4.6 s) ===")
    t1 = time.perf_counter()
    W_base_intact = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, base_keep, rtx.DEVICE)
    pe_g1 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32)
    pe_a1 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 32)
    plast1 = rtx.MBKeyedPlasticity(
        pe_g1, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 16 + ["keyed_local_mbon_pe"] * 16,
        eta=0.08, w_syn=fw.w_syn,
    )
    norm1 = rtx.SoftEINormBank(pe_g1, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 16 + [True] * 16)
    sim1 = rtx.LIFSimulator(N, 32, W_base_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g1, pe_a1), rtx.DEVICE, seed=42)
    apl1 = rtx.GradedAPLFeedback(N, 32, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, WAKE_APL, 5.0, 0.1, rtx.DEVICE)
    sim1.reset_state(); apl1.reset(); plast1.reset_traces()

    pia1, ppa1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, 32, [
        (odor_a, slice(0, 32), 150.0),
        (fw.sugar_idx, c0_32, 100.0), (part["pam_g_top40"], c0_32, 150.0),
        (fw.bitter_idx, c1_32, 100.0), (part["ppl1_g_strict"], c1_32, 150.0),
    ]), True)
    pib1, ppb1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, 32, [
        (odor_b, slice(0, 32), 150.0),
        (fw.bitter_idx, c0_32, 100.0), (part["ppl1_g_strict"], c0_32, 150.0),
        (fw.sugar_idx, c1_32, 100.0), (part["pam_g_top40"], c1_32, 150.0),
    ]), True)

    soff = 0
    for bout in (1, 2):
        b1._run_window(sim1, apl1, pia1, ppa1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"W1 B{bout} A")
        soff += 10000
        b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc=f"W1 B{bout} Wash1")
        soff += 2000
        b1._run_window(sim1, apl1, pib1, ppb1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"W1 B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc=f"W1 B{bout} Wash2")
            soff += 2000

    dw_g1 = (pe_g1.weights - pg_w0.unsqueeze(1)).abs()
    dw_g1_fr = float(dw_g1[:, 0:16].max().item())
    dw_g1_tr = float(dw_g1[:, 16:32].mean().item())
    dw_a1_max = float((pe_a1.weights - pa_w0.unsqueeze(1)).abs().max().item())
    assert dw_g1_fr == 0.0 and dw_g1_tr > 0.0 and dw_a1_max == 0.0
    assert torch.isfinite(pe_g1.weights).all()
    w_g_frozen = pe_g1.weights[:, 0:16].detach().clone()
    w_g_trained = pe_g1.weights[:, 16:32].detach().clone()
    stage1_info = {
        "wall_sec": float(time.perf_counter() - t1),
        "dw_gamma_frozen_max": dw_g1_fr,
        "dw_gamma_trained_mean": dw_g1_tr,
        "dw_ab_wake1_max": dw_a1_max,
    }
    print(f"  [Stage 1] dW_g Fr_max={dw_g1_fr:.6f} | Tr_mean={dw_g1_tr:.6f} | dW_ab={dw_a1_max:.6f} ({stage1_info['wall_sec']:.1f} s)")
    del W_base_intact, pe_g1, pe_a1, plast1, norm1, sim1, apl1
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Zero-Bypass DAN_ab-Routed Sleep Consolidation (R1_Comp_Mod, 6.0 s)
    # 12 x 0.5 s balanced ABBA ABBA ABBA (ZERO taste, ZERO external DAN/DPM Poisson!)
    # =========================================================================
    print("\n=== STAGE 2: Zero-Bypass DAN_ab Sleep Consolidation (R1_Comp_Mod, i_ton=0.18, APL=0.0005, 6.0 s) ===")
    t2 = time.perf_counter()
    W_r1_intact = a41._build_compartmental_csr(fw, base_keep, e_ax, e_de, G_AX, G_DE, rtx.DEVICE)
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    W_r1_no_mbg = a41._build_compartmental_csr(fw, base_keep & (~np.isin(fw.pre_arr, mbg_arr)), e_ax, e_de, G_AX, G_DE, rtx.DEVICE)

    abba_seq = ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]

    def _run_sleep_batch(W_csr, w_g_init, shuf_flags, seed: int, tag: str):
        B = w_g_init.shape[1]
        pe_gs = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B)
        pe_gs.weights.copy_(w_g_init)
        pe_as = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B)
        plast_ab = ZeroBypassDANAlphaBetaPlasticity(
            pe_as, N, part["pam_ab_strict"], part["ppl1_ab_strict"],
            part["mbon_ab_pam"], part["mbon_ab_ppl1"],
            etas_per_lane=[ETA_AB] * B, shuffled_lanes=shuf_flags,
        )
        norm_ab = rtx.SoftEINormBank(pe_as, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * B)
        sims = rtx.LIFSimulator(N, B, W_csr, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_gs, pe_as), rtx.DEVICE, seed=seed)
        apls = b1b.PerLaneGradedAPL(N, B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [SLEEP_APL] * B, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
        sims.reset_state(); apls.reset(); plast_ab.reset_traces()

        sa_i, sa_r = b1b._make_lane_poisson(N, B, [(odor_a, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_A")
        sb_i, sb_r = b1b._make_lane_poisson(N, B, [(odor_b, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_B")
        pias, ppas = sims.configure_poisson_inputs(sa_i, sa_r, True)
        pibs, ppbs = sims.configure_poisson_inputs(sb_i, sb_r, True)

        step_g = 0
        for si, lbl in enumerate(abba_seq):
            pi, pp = (pias, ppas) if lbl == "A" else (pibs, ppbs)
            with torch.no_grad():
                for _ in rtx._tqdm(range(5000), desc=f"{tag} S{si+1:02d}{lbl}", leave=False):
                    apls.inject_into_g(sims.g)
                    sims.g[dan_t, :] += I_TON
                    spk = sims.step(pi, pp)
                    apls.update(spk)
                    plast_ab.update(spk, plasticity_enabled=True)
                    norm_ab.mask_norm[0].copy_(plast_ab.ever_updated & (plast_ab.etas.squeeze(0) > 0.0))
                    step_g += 1
                    norm_ab.apply(step_g)

        dw_g_s = float((pe_gs.weights - w_g_init).abs().max().item())
        assert dw_g_s == 0.0, f"E_gamma mutated during Sleep ({tag}): {dw_g_s}"
        assert torch.isfinite(pe_as.weights).all(), f"Non-finite E_ab weights after Sleep ({tag})"
        pam_hz, ppl1_hz = plast_ab.telemetry()
        ever_upd = plast_ab.ever_updated.cpu().numpy().copy()
        w_ab_out = pe_as.weights.detach().clone()
        del pe_gs, pe_as, plast_ab, norm_ab, sims, apls
        torch.cuda.empty_cache()
        return w_ab_out, pam_hz, ppl1_hz, ever_upd

    # Batch 2A (B=48): [Sleep_Intact, Sleep_Frozen_Naive_g, Sleep_Shuffled_Locks]
    w_ab_2a, pam_2a, ppl1_2a, upd_2a = _run_sleep_batch(
        W_r1_intact,
        torch.cat([w_g_trained, w_g_frozen, w_g_trained], dim=1),
        [False] * 16 + [False] * 16 + [True] * 16,
        seed=142, tag="S2A",
    )
    # Batch 2B (B=16): [Sleep_NoMBONgOut]
    w_ab_mbg, pam_mbg, ppl1_mbg, upd_mbg = _run_sleep_batch(
        W_r1_no_mbg, w_g_trained, [False] * 16, seed=142, tag="S2B_NoMBg",
    )
    del W_r1_no_mbg
    torch.cuda.empty_cache()

    w_ab_naive = pa_w0.unsqueeze(1).expand(pa_w0.shape[0], 16).detach().clone()
    w_ab_dict = {
        "WakeOnly_NoSleep": w_ab_naive,
        "Sleep_Intact": w_ab_2a[:, 0:16].contiguous(),
        "Sleep_Frozen_Naive_g": w_ab_2a[:, 16:32].contiguous(),
        "Sleep_NoMBONgOut": w_ab_mbg,
        "Sleep_Shuffled_Locks": w_ab_2a[:, 32:48].contiguous(),
    }
    sleep_tel = {
        "WakeOnly_NoSleep": (np.zeros(16), np.zeros(16), np.zeros(16, dtype=bool)),
        "Sleep_Intact": (pam_2a[0:16], ppl1_2a[0:16], upd_2a[0:16]),
        "Sleep_Frozen_Naive_g": (pam_2a[16:32], ppl1_2a[16:32], upd_2a[16:32]),
        "Sleep_NoMBONgOut": (pam_mbg, ppl1_mbg, upd_mbg),
        "Sleep_Shuffled_Locks": (pam_2a[32:48], ppl1_2a[32:48], upd_2a[32:48]),
    }

    m_ab_post: dict[str, np.ndarray] = {}
    print(f"  [Stage 2 Summary] ({time.perf_counter() - t2:.1f} s)")
    for an in G42A_ARMS:
        mab, _ = b2._compute_m_ab_weight(w_ab_dict[an].cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_16_list)
        m_ab_post[an] = mab
        ph, lh, eu = sleep_tel[an]
        dw_mean = float((w_ab_dict[an] - w_ab_naive).abs().mean().item())
        print(f"    {an:22s} | M_ab={mab.mean():+.4f}±{mab.std(ddof=1):.4f} | |Δw_ab|={dw_mean:.5f} | PAM={ph.mean():5.2f}Hz PPL1={lh.mean():5.2f}Hz | upd={int(eu.sum())}/16")

    # =========================================================================
    # STAGE 3: Exact E_gamma Wipe + Clean Recall (G_4_2a, i_ton=0.0, APL=0.0005)
    # =========================================================================
    print("\n=== STAGE 3: Exact E_gamma Wipe + Clean Recall (G_4_2a, N=16/arm, seed=242) ===")
    t3 = time.perf_counter()
    w_g_wiped_16 = pg_w0.unsqueeze(1).expand(pg_w0.shape[0], 16).detach().clone()

    def _run_ab_recall_batch(w_g_b, w_ab_b, seed: int, tag: str) -> tuple[np.ndarray, np.ndarray]:
        B = w_g_b.shape[1]
        pe_gr = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B); pe_gr.weights.copy_(w_g_b)
        pe_ar = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B); pe_ar.weights.copy_(w_ab_b)
        hza, hzb = b2._run_recall_probe(
            N, B, W_r1_intact, b2.DualPlasticEdgeSet(pe_gr, pe_ar), fw, SLEEP_APL,
            *b1b._make_lane_poisson(N, B, [(odor_a, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_A"),
            *b1b._make_lane_poisson(N, B, [(odor_b, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_B"),
            seed, tag,
        )
        assert float((pe_gr.weights - w_g_b).abs().max().item()) == 0.0
        assert float((pe_ar.weights - w_ab_b).abs().max().item()) == 0.0
        del pe_gr, pe_ar
        torch.cuda.empty_cache()
        return hza, hzb

    # Batch 3A (B=48): WakeOnly, Sleep_Intact, Sleep_Frozen_Naive_g (all E_gamma wiped!)
    wg_3a = w_g_wiped_16.repeat(1, 3)
    assert float((wg_3a - pg_w0.unsqueeze(1)).abs().max().item()) == 0.0
    hza_3a, hzb_3a = _run_ab_recall_batch(
        wg_3a,
        torch.cat([w_ab_dict["WakeOnly_NoSleep"], w_ab_dict["Sleep_Intact"], w_ab_dict["Sleep_Frozen_Naive_g"]], dim=1),
        seed=242, tag="S3A_Wiped",
    )
    # Batch 3B (B=32): Sleep_NoMBONgOut, Sleep_Shuffled_Locks (all E_gamma wiped!)
    wg_3b = w_g_wiped_16.repeat(1, 2)
    assert float((wg_3b - pg_w0.unsqueeze(1)).abs().max().item()) == 0.0
    hza_3b, hzb_3b = _run_ab_recall_batch(
        wg_3b,
        torch.cat([w_ab_dict["Sleep_NoMBONgOut"], w_ab_dict["Sleep_Shuffled_Locks"]], dim=1),
        seed=242, tag="S3B_Wiped",
    )

    g42a_arms: dict[str, Any] = {}
    raw_rec_3a = [
        ("WakeOnly_NoSleep", hza_3a[:, 0:16], hzb_3a[:, 0:16]),
        ("Sleep_Intact", hza_3a[:, 16:32], hzb_3a[:, 16:32]),
        ("Sleep_Frozen_Naive_g", hza_3a[:, 32:48], hzb_3a[:, 32:48]),
        ("Sleep_NoMBONgOut", hza_3b[:, 0:16], hzb_3b[:, 0:16]),
        ("Sleep_Shuffled_Locks", hza_3b[:, 16:32], hzb_3b[:, 16:32]),
    ]
    for an, ha, hb in raw_rec_3a:
        v = b2._compute_recall_valence(ha, hb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_16_list)
        ph, lh, eu = sleep_tel[an]
        g42a_arms[an] = {
            "m_ab_mean": float(m_ab_post[an].mean()),
            "m_ab_sd": float(m_ab_post[an].std(ddof=1)),
            "m_ab_vals": m_ab_post[an].tolist(),
            "dw_ab_sleep_mean": float((w_ab_dict[an] - w_ab_naive).abs().mean().item()),
            "sleep_pam_hz_mean": float(ph.mean()),
            "sleep_ppl1_hz_mean": float(lh.mean()),
            "ever_updated_count": int(eu.sum()),
            "dval_mean": float(v["dval"].mean()),
            "dval_sd": float(v["dval"].std(ddof=1)),
            "dval_vals": v["dval"].tolist(),
            "drate_mean": float(v["drate"].mean()),
            "drate_sd": float(v["drate"].std(ddof=1)),
            "drate_vals": v["drate"].tolist(),
        }

    g42a_vs: dict[str, Any] = {}
    g42a_pass = True
    si_arm = g42a_arms["Sleep_Intact"]
    print(f"  [G_4_2a Post-Wipe Results] ({time.perf_counter() - t3:.1f} s)")
    for an in G42A_ARMS:
        a = g42a_arms[an]
        print(f"    {an:22s} | M_ab={a['m_ab_mean']:+.4f} | dVal={a['dval_mean']:+.4f}±{a['dval_sd']:.4f} | drate={a['drate_mean']:+6.2f}±{a['drate_sd']:.2f} Hz")
    for ctrl in G42A_CONTROLS:
        ca = g42a_arms[ctrl]
        st_dv = _compare_raw_and_cc(si_arm["dval_vals"], ca["dval_vals"], is_clone1_16)
        st_dr = _compare_raw_and_cc(si_arm["drate_vals"], ca["drate_vals"], is_clone1_16)
        st_mb = _compare_raw_and_cc(si_arm["m_ab_vals"], ca["m_ab_vals"], is_clone1_16)
        ok = (
            st_dv["raw"]["delta"] > 0.0 and st_dv["raw"]["p"] < 0.01 and abs(st_dv["raw"]["d"]) >= 0.8
            and st_dr["raw"]["delta"] > 0.0 and st_dr["raw"]["p"] < 0.01 and abs(st_dr["raw"]["d"]) >= 0.8
        )
        if not ok:
            g42a_pass = False
        g42a_vs[f"Intact_vs_{ctrl}"] = {"dval": st_dv, "drate": st_dr, "m_ab": st_mb, "pass": bool(ok)}
        print(
            f"    vs {ctrl:20s}: dVal Δ={st_dv['raw']['delta']:+.4f} d={st_dv['raw']['d']:+.2f} p={st_dv['raw']['p']:.2e} "
            f"(cc p={st_dv['cc']['p']:.2e}) | drate Δ={st_dr['raw']['delta']:+.2f} d={st_dr['raw']['d']:+.2f} p={st_dr['raw']['p']:.2e} "
            f"(cc p={st_dr['cc']['p']:.2e}) | {'PASS' if ok else 'FAIL'}"
        )

    # =========================================================================
    # STAGE 4: Unlocked Wake-2 (eta_ab=0.10 & i_ton=0.18 LEFT ON!) + 4-Odor Recall
    # =========================================================================
    print("\n=== STAGE 4: Unlocked Wake-2 C/D Interference & A/B Reversal (G_4_2b, B=48, seed=342) ===")
    t4 = time.perf_counter()
    w_ab_intact = w_ab_dict["Sleep_Intact"]
    pe_g2 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 48)
    pe_a2 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 48)
    pe_g2.weights.copy_(w_g_trained.repeat(1, 3))
    w_ab_48_init = torch.cat([w_ab_intact, w_ab_intact, w_ab_naive], dim=1)
    pe_a2.weights.copy_(w_ab_48_init)

    plast_g2 = rtx.MBKeyedPlasticity(
        pe_g2, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["keyed_local_mbon_pe"] * 48, eta=0.10, w_syn=fw.w_syn,
    )
    norm_g2 = rtx.SoftEINormBank(pe_g2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * 48)
    plast_a2 = ZeroBypassDANAlphaBetaPlasticity(
        pe_a2, N, part["pam_ab_strict"], part["ppl1_ab_strict"],
        part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[ETA_AB] * 48, shuffled_lanes=[False] * 48,
    )
    norm_a2 = rtx.SoftEINormBank(pe_a2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * 48)
    sim2 = rtx.LIFSimulator(N, 48, W_r1_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g2, pe_a2), rtx.DEVICE, seed=342)
    apl2 = rtx.GradedAPLFeedback(N, 48, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, WAKE_APL, 5.0, 0.1, rtx.DEVICE)
    sim2.reset_state(); apl2.reset(); plast_g2.reset_traces(); plast_a2.reset_traces()

    # Lanes 0..15 = Consol+CD, 16..31 = Consol+ABRev, 32..47 = NoSleep+ABRev
    cd_c0, cd_c1 = list(range(0, 8)), list(range(8, 16))
    rev_c0 = list(range(16, 24)) + list(range(32, 40))
    rev_c1 = list(range(24, 32)) + list(range(40, 48))

    pi_p1, pp_p1 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, 48, [
        (ODOR_C_V783, slice(0, 16), 150.0), (odor_a, slice(16, 48), 150.0),
        (fw.sugar_idx, cd_c0 + rev_c1, 100.0), (part["pam_g_top40"], cd_c0 + rev_c1, 150.0),
        (fw.bitter_idx, cd_c1 + rev_c0, 100.0), (part["ppl1_g_strict"], cd_c1 + rev_c0, 150.0),
    ]), True)
    pi_p2, pp_p2 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, 48, [
        (ODOR_D_V783, slice(0, 16), 150.0), (odor_b, slice(16, 48), 150.0),
        (fw.bitter_idx, cd_c0 + rev_c1, 100.0), (part["ppl1_g_strict"], cd_c0 + rev_c1, 150.0),
        (fw.sugar_idx, cd_c1 + rev_c0, 100.0), (part["pam_g_top40"], cd_c1 + rev_c0, 150.0),
    ]), True)

    def _run_w2_seg(pi, pp, ns: int, soff_in: int, desc: str) -> int:
        with torch.no_grad():
            for s in rtx._tqdm(range(ns), desc=desc, leave=False):
                apl2.inject_into_g(sim2.g)
                sim2.g[dan_t, :] += I_TON
                spk = sim2.step(pi, pp)
                apl2.update(spk)
                plast_g2.update(spk)
                plast_a2.update(spk, plasticity_enabled=True)
                sg = soff_in + s + 1
                norm_g2.apply(sg)
                norm_a2.mask_norm[0].copy_(plast_a2.ever_updated & (plast_a2.etas.squeeze(0) > 0.0))
                norm_a2.apply(sg)
        return soff_in + ns

    soff = 0
    for bout in (1, 2):
        soff = _run_w2_seg(pi_p1, pp_p1, 10000, soff, f"W2 B{bout} P1")
        soff = _run_w2_seg(None, None, 2000, soff, f"W2 B{bout} Wash1")
        soff = _run_w2_seg(pi_p2, pp_p2, 10000, soff, f"W2 B{bout} P2")
        if bout == 1:
            soff = _run_w2_seg(None, None, 2000, soff, f"W2 B{bout} Wash2")

    w2_pam_hz, w2_ppl1_hz = plast_a2.telemetry()
    w2_dw_ab = (pe_a2.weights - w_ab_48_init).abs().mean(dim=0).cpu().numpy()
    w2_upd = plast_a2.ever_updated.cpu().numpy().copy()
    w_g_48_post = pe_g2.weights.detach().clone()
    w_a_48_post = pe_a2.weights.detach().clone()
    del pe_g2, pe_a2, plast_g2, norm_g2, plast_a2, norm_a2, sim2, apl2
    torch.cuda.empty_cache()

    print(f"  [Wake-2 Drift] ({time.perf_counter() - t4:.1f} s)")
    for ai, lb in enumerate(["Consol_Wake2_CD_Unlocked", "Consol_Wake2_AB_Rev_Unlocked", "NoSleep_Wake2_AB_Rev_Unlocked"]):
        sl = slice(ai * 16, (ai + 1) * 16)
        print(f"    {lb:30s} | |Δw_ab|={w2_dw_ab[sl].mean():.5f} | PAM={w2_pam_hz[sl].mean():5.2f}Hz PPL1={w2_ppl1_hz[sl].mean():5.2f}Hz | upd={int(w2_upd[sl].sum())}/16")

    # Stage 4 Recall (APL=0.0005, i_ton=0.0, plasticity OFF, seed=442)
    hza_b1, hzb_b1 = _run_ab_recall_batch(
        torch.cat([w_g_trained, w_g_48_post[:, 0:16]], dim=1),
        torch.cat([w_ab_intact, w_a_48_post[:, 0:16]], dim=1),
        seed=442, tag="S4_AB_01",
    )
    hza_b2, hzb_b2 = _run_ab_recall_batch(
        w_g_48_post[:, 16:48], w_a_48_post[:, 16:48], seed=442, tag="S4_AB_23",
    )
    # C/D recall on Arms 0 & 1
    pe_gcd = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32)
    pe_acd = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 32)
    pe_gcd.weights.copy_(torch.cat([w_g_trained, w_g_48_post[:, 0:16]], dim=1))
    pe_acd.weights.copy_(torch.cat([w_ab_intact, w_a_48_post[:, 0:16]], dim=1))
    hzc_01, hzd_01 = b2._run_recall_probe(
        N, 32, W_r1_intact, b2.DualPlasticEdgeSet(pe_gcd, pe_acd), fw, SLEEP_APL,
        *b1b._make_lane_poisson(N, 32, [(ODOR_C_V783, slice(0, 32), 150.0)], forbidden=forbidden_sleep, tag="S4_RecC"),
        *b1b._make_lane_poisson(N, 32, [(ODOR_D_V783, slice(0, 32), 150.0)], forbidden=forbidden_sleep, tag="S4_RecD"),
        442, "S4_CD_01",
    )
    del pe_gcd, pe_acd, W_r1_intact
    torch.cuda.empty_cache()

    g42b_arms: dict[str, Any] = {}
    arm_pairs = [
        ("Consol_NoInterference", hza_b1[:, 0:16], hzb_b1[:, 0:16], hzc_01[:, 0:16], hzd_01[:, 0:16], w_ab_intact, None),
        ("Consol_Wake2_CD_Unlocked", hza_b1[:, 16:32], hzb_b1[:, 16:32], hzc_01[:, 16:32], hzd_01[:, 16:32], w_a_48_post[:, 0:16], slice(0, 16)),
        ("Consol_Wake2_AB_Rev_Unlocked", hza_b2[:, 0:16], hzb_b2[:, 0:16], None, None, w_a_48_post[:, 16:32], slice(16, 32)),
        ("NoSleep_Wake2_AB_Rev_Unlocked", hza_b2[:, 16:32], hzb_b2[:, 16:32], None, None, w_a_48_post[:, 32:48], slice(32, 48)),
    ]
    for an, ha, hb, hc, hd, wab_cur, wsl in arm_pairs:
        v_ab = b2._compute_recall_valence(ha, hb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_16_list)
        v_gab = b2._compute_recall_valence(ha, hb, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_16_list)
        mab_cur, _ = b2._compute_m_ab_weight(wab_cur.cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_16_list)
        entry: dict[str, Any] = {
            "m_ab_post_w2_mean": float(mab_cur.mean()),
            "m_ab_post_w2_sd": float(mab_cur.std(ddof=1)),
            "m_ab_post_w2_vals": mab_cur.tolist(),
            "wake2_dw_ab_mean": float(w2_dw_ab[wsl].mean()) if wsl is not None else 0.0,
            "wake2_pam_hz_mean": float(w2_pam_hz[wsl].mean()) if wsl is not None else 0.0,
            "wake2_ppl1_hz_mean": float(w2_ppl1_hz[wsl].mean()) if wsl is not None else 0.0,
            "wake2_ever_updated_count": int(w2_upd[wsl].sum()) if wsl is not None else 0,
            "ab_AB_dval_mean": float(v_ab["dval"].mean()),
            "ab_AB_dval_sd": float(v_ab["dval"].std(ddof=1)),
            "ab_AB_dval_vals": v_ab["dval"].tolist(),
            "ab_AB_drate_mean": float(v_ab["drate"].mean()),
            "ab_AB_drate_sd": float(v_ab["drate"].std(ddof=1)),
            "ab_AB_drate_vals": v_ab["drate"].tolist(),
            "gamma_AB_drate_mean": float(v_gab["drate"].mean()),
            "gamma_AB_drate_sd": float(v_gab["drate"].std(ddof=1)),
            "gamma_AB_drate_vals": v_gab["drate"].tolist(),
        }
        if hc is not None and hd is not None:
            v_gcd = b2._compute_recall_valence(hc, hd, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_16_list)
            entry["gamma_CD_drate_mean"] = float(v_gcd["drate"].mean())
            entry["gamma_CD_drate_sd"] = float(v_gcd["drate"].std(ddof=1))
            entry["gamma_CD_drate_vals"] = v_gcd["drate"].tolist()
        else:
            entry["gamma_CD_drate_mean"] = None
            entry["gamma_CD_drate_sd"] = None
            entry["gamma_CD_drate_vals"] = None
        g42b_arms[an] = entry

    a_ni = g42b_arms["Consol_NoInterference"]
    a_cd = g42b_arms["Consol_Wake2_CD_Unlocked"]
    a_rev = g42b_arms["Consol_Wake2_AB_Rev_Unlocked"]
    a_ns = g42b_arms["NoSleep_Wake2_AB_Rev_Unlocked"]

    c1_dv = _compare_raw_and_cc(a_cd["ab_AB_dval_vals"], a_ns["ab_AB_dval_vals"], is_clone1_16)
    c1_dr = _compare_raw_and_cc(a_cd["ab_AB_drate_vals"], a_ns["ab_AB_drate_vals"], is_clone1_16)
    c1_ok = bool(c1_dv["raw"]["delta"] > 0 and c1_dv["raw"]["p"] < 0.01 and abs(c1_dv["raw"]["d"]) >= 0.8 and c1_dr["raw"]["delta"] > 0 and c1_dr["raw"]["p"] < 0.01 and abs(c1_dr["raw"]["d"]) >= 0.8)

    c2_dr = _compare_raw_and_cc(a_cd["gamma_CD_drate_vals"], a_ni["gamma_CD_drate_vals"], is_clone1_16)
    c2_ok = bool(c2_dr["raw"]["delta"] > 0 and c2_dr["raw"]["p"] < 0.01 and abs(c2_dr["raw"]["d"]) >= 0.8)

    c3_dv = _compare_raw_and_cc(a_rev["ab_AB_dval_vals"], a_ns["ab_AB_dval_vals"], is_clone1_16)
    c3_dr = _compare_raw_and_cc(a_rev["ab_AB_drate_vals"], a_ns["ab_AB_drate_vals"], is_clone1_16)
    c3_ok = bool(c3_dv["raw"]["delta"] > 0 and c3_dv["raw"]["p"] < 0.01 and abs(c3_dv["raw"]["d"]) >= 0.8 and c3_dr["raw"]["delta"] > 0 and c3_dr["raw"]["p"] < 0.01 and abs(c3_dr["raw"]["d"]) >= 0.8)

    c4_dr = _compare_raw_and_cc(a_rev["gamma_AB_drate_vals"], a_ni["gamma_AB_drate_vals"], is_clone1_16)
    c4_ok = bool(c4_dr["raw"]["delta"] < 0 and c4_dr["raw"]["p"] < 0.01 and abs(c4_dr["raw"]["d"]) >= 0.8)

    g42b_pass = bool(c1_ok and c2_ok and c3_ok and c4_ok)
    g42_pass = bool(g42a_pass and g42b_pass)

    print("\n  [G_4_2b Unlocked Wake-2 Results]")
    for an in G42B_ARMS:
        e = g42b_arms[an]
        cd_s = f"{e['gamma_CD_drate_mean']:+5.2f}" if e["gamma_CD_drate_mean"] is not None else "  n/a"
        print(f"    {an:30s} | M_ab={e['m_ab_post_w2_mean']:+.4f} | ab_dVal={e['ab_AB_dval_mean']:+.4f} | ab_dr={e['ab_AB_drate_mean']:+6.2f} | g_AB={e['gamma_AB_drate_mean']:+6.2f} | g_CD={cd_s} | |Δw2|={e['wake2_dw_ab_mean']:.5f}")
    print(f"    1. CD retains α/β (dVal & drate): dVal p={c1_dv['raw']['p']:.2e} (d={c1_dv['raw']['d']:+.2f}), drate p={c1_dr['raw']['p']:.2e} (d={c1_dr['raw']['d']:+.2f}) -> {'PASS' if c1_ok else 'FAIL'}")
    print(f"    2. CD learns γ(C/D)             : drate Δ={c2_dr['raw']['delta']:+.2f} d={c2_dr['raw']['d']:+.2f} p={c2_dr['raw']['p']:.2e} -> {'PASS' if c2_ok else 'FAIL'}")
    print(f"    3. ABRev retains α/β (dVal&dr)  : dVal p={c3_dv['raw']['p']:.2e} (d={c3_dv['raw']['d']:+.2f}), drate p={c3_dr['raw']['p']:.2e} (d={c3_dr['raw']['d']:+.2f}) -> {'PASS' if c3_ok else 'FAIL'}")
    print(f"    4. ABRev flips γ(A/B)           : drate Δ={c4_dr['raw']['delta']:+.2f} d={c4_dr['raw']['d']:+.2f} p={c4_dr['raw']['p']:.2e} -> {'PASS' if c4_ok else 'FAIL'}")

    out = {
        "experiment": "exp_a4_02_zero_bypass_dan_consolidation",
        "gate": "G_4_2",
        "connectome": "flywire_v783",
        "params": {
            "g_ax": G_AX, "g_de": G_DE, "i_ton": I_TON,
            "sleep_apl": SLEEP_APL, "wake_apl": WAKE_APL,
            "eta_ab": ETA_AB, "beta_rec": BETA_REC,
            "tau_e_ms": TAU_E_MS, "tau_dan_ms": TAU_DAN_MS,
            "pam_base_hz": PAM_BASE_HZ, "pam_span_hz": PAM_SPAN_HZ,
            "ppl1_base_hz": PPL1_BASE_HZ, "ppl1_span_hz": PPL1_SPAN_HZ,
        },
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "stage1_wake1": stage1_info,
        "g42a": {"arms": g42a_arms, "comparisons": g42a_vs, "pass": bool(g42a_pass)},
        "g42b": {
            "arms": g42b_arms,
            "comparisons": {
                "CD_retains_ab_vs_NoSleep": {"dval": c1_dv, "drate": c1_dr, "pass": c1_ok},
                "CD_learns_gamma_CD_vs_NoIntf": {"drate": c2_dr, "pass": c2_ok},
                "ABRev_retains_ab_vs_NoSleep": {"dval": c3_dv, "drate": c3_dr, "pass": c3_ok},
                "ABRev_flips_gamma_AB_vs_NoIntf": {"drate": c4_dr, "pass": c4_ok},
            },
            "pass": g42b_pass,
        },
        "gate_g_4_2": {
            "g42a_pass": bool(g42a_pass),
            "g42b_pass": g42b_pass,
            "overall_pass": g42_pass,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out, OUT_PNG)
    print(f"\n[G_4_2 VERDICT] G_4_2a={g42a_pass} | G_4_2b={g42b_pass} | OVERALL={g42_pass}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
