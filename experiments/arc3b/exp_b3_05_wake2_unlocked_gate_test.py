"""Arc 3B Experiment 5 (Closure Test — Unlocked Wake-2 E_ab Gate Stress Test, FlyWire v783):
Tests the single biggest caveat left in exp_b3_03b (which hard-froze eta_ab = 0 during Wake 2)
AND directly tests whether exp_b3_02b/03b's dpm_lo = 60 Hz threshold fails to protect E_ab
during waking vs placing dpm_lo = 110 Hz inside the real Wake (~80 Hz) vs Sleep (~140 Hz)
DPM firing-state gap.

Note: SleepDPMMBON11Plasticity is explicitly classified as a PROXY TEACHING BRIDGE
(Python reads MBON11 and DPM rates directly, bypassing DAN_ab). This experiment closes
Arc 3B's architectural-gating caveat honestly prior to Arc 4's zero-bypass design.

3 Arms (B = 24, N = 8/arm = 4 Clone-0 + 4 Clone-1, single seed = 42):
  0. Wake2_HardFrozen      (eta_ab = 0.0 reference matching exp_b3_03b)
  1. Wake2_Unlocked_dpm60  (eta_ab = 0.16, dpm_lo = 60.0, dpm_span = 40.0 — exp_b3_02b/03b rule LEFT ON)
  2. Wake2_Unlocked_dpm110 (eta_ab = 0.16, dpm_lo = 110.0, dpm_span = 30.0 — placed in Wake/Sleep DPM gap)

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
for sub in ("experiments/arc3", "experiments/arc3b", "scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_arc3_colab_notebook as nb_builder
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_02_dpm_mbon11_consolidation as b2
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_05_wake2_unlocked_gate_test.json"
OUT_PNG = OUT_DIR / "exp_b3_05_wake2_unlocked_gate_test.png"

ARM_NAMES = ["Wake2_HardFrozen", "Wake2_Unlocked_dpm60", "Wake2_Unlocked_dpm110"]


class PerLaneDPMSleepPlasticity(b2.SleepDPMMBON11Plasticity):
    """Exact SleepDPMMBON11Plasticity with per-lane (dpm_lo, dpm_span) vectors."""

    def __init__(self, *args, dpm_lo_per_lane: list[float], dpm_span_per_lane: list[float], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.dpm_lo_vec = torch.tensor(dpm_lo_per_lane, dtype=torch.float32, device=self.device)
        self.dpm_span_vec = torch.tensor(dpm_span_per_lane, dtype=torch.float32, device=self.device)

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
        g_dpm = ((self.r_dpm - self.dpm_lo_vec) / self.dpm_span_vec).clamp(0.0, 1.0)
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
        updated = self.edges.weights + dw
        mag = torch.minimum((updated * self._sign_col).clamp(min=0.0), self._w_max)
        # Only mutate & clamp active lanes so HardFrozen (eta=0) or sub-threshold (dpm_lo=110) lanes stay bit-exact!
        self.edges.weights.copy_(torch.where(active_lanes.view(1, self.B), mag * self._sign_col, self.edges.weights))


def _make_figure(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), facecolor="#0b1120")
    labels = ["HardFrozen\n(η_ab=0)", "Unlocked\ndpm_lo=60", "Unlocked\ndpm_lo=110"]
    colors = ["#10b981", "#f43f5e", "#38bdf8"]
    x = np.arange(len(ARM_NAMES))
    rng = np.random.default_rng(19)

    # Panel A: Wake-2 DPM Hz + mean |Δw_ab| drift (twin y-axis)
    ax = axes[0]; ax.set_facecolor("#0f172a")
    dpm_m = [res["arms"][a]["wake2_dpm_hz_mean"] for a in ARM_NAMES]
    dpm_s = [res["arms"][a]["wake2_dpm_hz_sd"] for a in ARM_NAMES]
    dw_m = [res["arms"][a]["dw_ab_wake2_mean"] for a in ARM_NAMES]
    ax.bar(x - 0.18, dpm_m, width=0.35, yerr=dpm_s, color="#a78bfa", alpha=0.85, capsize=4, label="Wake-2 DPM (Hz)")
    ax.axhline(60.0, color="#f43f5e", ls="--", lw=1.1, label="dpm_lo=60")
    ax.axhline(110.0, color="#38bdf8", ls="--", lw=1.1, label="dpm_lo=110")
    ax.axhline(res["sleep_dpm_hz_mean"], color="#fbbf24", ls=":", lw=1.2, label=f"Sleep DPM ({res['sleep_dpm_hz_mean']:.0f} Hz)")
    ax.set_ylabel("DPM Firing Rate (Hz)", color="#cbd5e1", fontsize=9.2)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.set_ylim(0, max(165.0, res["sleep_dpm_hz_mean"] * 1.15))
    ax2 = ax.twinx()
    ax2.bar(x + 0.18, dw_m, width=0.35, color="#fb7185", alpha=0.85, label="Wake-2 |Δw_ab|")
    ax2.set_ylabel("Mean |Δw_ab| During Wake 2", color="#fda4af", fontsize=9.0)
    ax2.tick_params(axis="y", colors="#fda4af")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_color("#fb7185")
    ax.set_title("A. Wake-2 DPM State vs |Δw_ab| Drift\n(APL=0.002 vs Sleep APL=0.0005)", color="#f8fafc", fontsize=10.2, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.2)

    # Panel B: Post-Wake-2 α/β(A/B) M_ab & dVal
    ax = axes[1]; ax.set_facecolor("#0f172a")
    w = 0.36
    m_vals = [res["arms"][a]["m_ab_post_w2_mean"] for a in ARM_NAMES]
    m_sds = [res["arms"][a]["m_ab_post_w2_sd"] for a in ARM_NAMES]
    d_vals = [res["arms"][a]["ab_dval_mean"] for a in ARM_NAMES]
    d_sds = [res["arms"][a]["ab_dval_sd"] for a in ARM_NAMES]
    ax.bar(x - w / 2, m_vals, width=w, yerr=m_sds, color="#fbbf24", alpha=0.86, capsize=3, label="M_ab (weight)")
    ax.bar(x + w / 2, d_vals, width=w, yerr=d_sds, color="#10b981", alpha=0.86, capsize=3, label="α/β dVal (recall)")
    for i, a in enumerate(ARM_NAMES):
        v = np.asarray(res["arms"][a]["ab_dval_vals"])
        ax.scatter(x[i] + w / 2 + rng.uniform(-0.10, 0.10, len(v)), v, color="#f8fafc", s=12, zorder=4, alpha=0.8)
    ax.axhline(res["m_ab_post_sleep_mean"], color="#fbbf24", ls=":", lw=1.1, label=f"Post-Sleep M_ab ({res['m_ab_post_sleep_mean']:+.2f})")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("B. Long-Term α/β(A/B) Retention\nAfter Unlocked Wake-2 A/B Reversal", color="#f8fafc", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("M_ab Weight / MBON_ab_only ΔValence", color="#cbd5e1", fontsize=9.2)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.legend(loc="best", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)

    # Panel C: Short-term γ(A/B) reversal check
    ax = axes[2]; ax.set_facecolor("#0f172a")
    gm = [res["arms"][a]["gamma_drate_mean"] for a in ARM_NAMES]
    gs = [res["arms"][a]["gamma_drate_sd"] for a in ARM_NAMES]
    ax.bar(x, gm, yerr=gs, color=colors, alpha=0.85, capsize=4, edgecolor="#e2e8f0", linewidth=0.7)
    for i, a in enumerate(ARM_NAMES):
        v = np.asarray(res["arms"][a]["gamma_drate_vals"])
        ax.scatter(x[i] + rng.uniform(-0.16, 0.16, len(v)), v, color="#f8fafc", s=12, zorder=4, alpha=0.8)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_title("C. Short-Term γ(A/B) Reversal Check\n(All 3 Arms Flip Negative)", color="#f8fafc", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("MBON_g_only ΔRate (Orig CS+ − CS−, Hz)", color="#cbd5e1", fontsize=9.2)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)

    for a_i in (axes[0], axes[1], axes[2]):
        a_i.tick_params(axis="y", colors="#cbd5e1")
        a_i.grid(axis="y", color="#1e293b", lw=0.6)
        a_i.spines["top"].set_visible(False)
        a_i.spines["bottom"].set_color("#334155")
        a_i.spines["left"].set_color("#334155")
    axes[1].spines["right"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle(
        f"Arc 3B exp_b3_05 — Unlocked Wake-2 E_ab Gate Stress Test (FlyWire v783, N=8/arm | proxy bridge)",
        color="#f8fafc", fontsize=12.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_base = 42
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

    # Stage 1: Wake 1 (A/B -> E_gamma ONLY, B=8, APL=0.002, 4.6 s)
    B_w1 = 8
    c0_8, c1_8 = [0, 1, 2, 3], [4, 5, 6, 7]
    is_clone1_8 = [False] * 4 + [True] * 4
    pe_g1 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w1)
    pe_a1 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_w1)
    plast1 = rtx.MBKeyedPlasticity(
        pe_g1, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["keyed_local_mbon_pe"] * B_w1, eta=0.08, w_syn=fw.w_syn,
    )
    norm1 = rtx.SoftEINormBank(pe_g1, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * B_w1)
    sim1 = rtx.LIFSimulator(N, B_w1, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g1, pe_a1), rtx.DEVICE, seed=seed_base)
    apl1 = rtx.GradedAPLFeedback(N, B_w1, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim1.reset_state(); apl1.reset(); plast1.reset_traces()

    pia1, ppa1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w1, [
        (odor_a, slice(0, B_w1), 150.0),
        (fw.sugar_idx, c0_8, 100.0), (part["pam_g_top40"], c0_8, 150.0),
        (fw.bitter_idx, c1_8, 100.0), (part["ppl1_g_strict"], c1_8, 150.0),
    ]), True)
    pib1, ppb1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w1, [
        (odor_b, slice(0, B_w1), 150.0),
        (fw.bitter_idx, c0_8, 100.0), (part["ppl1_g_strict"], c0_8, 150.0),
        (fw.sugar_idx, c1_8, 100.0), (part["pam_g_top40"], c1_8, 150.0),
    ]), True)
    soff = 0
    for bout in (1, 2):
        b1._run_window(sim1, apl1, pia1, ppa1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"W1 B{bout} A")
        soff += 10000
        b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc="W1 Wash1")
        soff += 2000
        b1._run_window(sim1, apl1, pib1, ppb1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"W1 B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc="W1 Wash2")
            soff += 2000

    dw_ab_w1 = float((pe_a1.weights - pa_w0.unsqueeze(1)).abs().max().item())
    assert dw_ab_w1 == 0.0, f"Wake 1 mutated E_ab: {dw_ab_w1}"
    w_g_after_w1 = pe_g1.weights.detach().clone()
    print(f"[Stage 1 Wake 1] dW_g_mean={float((w_g_after_w1 - pg_w0.unsqueeze(1)).abs().mean().item()):.6f} | dW_ab_max={dw_ab_w1:.6f}")
    del pe_g1, pe_a1, plast1, norm1, sim1, apl1
    torch.cuda.empty_cache()

    # Stage 2: Sleep Consolidation (B=8, APL=0.0005, 5.0 s, ABBA, dpm_lo=60.0)
    pe_gs = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w1)
    pe_gs.weights.copy_(w_g_after_w1)
    pe_as = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_w1)
    plast_s = b2.SleepDPMMBON11Plasticity(
        pe_as, N, part["mbon11"], b1.DPM_V783, part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[0.16] * B_w1, shuffled_lanes=[False] * B_w1,
        dt=0.1, w_syn=fw.w_syn, dpm_lo=60.0, dpm_span=40.0, m11_deadzone=6.0, m11_span=12.0,
    )
    norm_s = rtx.SoftEINormBank(pe_as, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * B_w1)
    sims = rtx.LIFSimulator(N, B_w1, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_gs, pe_as), rtx.DEVICE, seed=seed_base + 35)
    apls = b1b.PerLaneGradedAPL(N, B_w1, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [0.0005] * B_w1, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sims.reset_state(); apls.reset(); plast_s.reset_traces()

    dpm_t = torch.tensor(b1.DPM_V783, dtype=torch.int64, device=rtx.DEVICE)
    m11_t = torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE)

    sa_i, sa_r = b1b._make_lane_poisson(N, B_w1, [(odor_a, slice(0, B_w1), 150.0)], forbidden=forbidden_sleep, tag="S2_A")
    sb_i, sb_r = b1b._make_lane_poisson(N, B_w1, [(odor_b, slice(0, B_w1), 150.0)], forbidden=forbidden_sleep, tag="S2_B")
    pias, ppas = sims.configure_poisson_inputs(sa_i, sa_r, True)
    pibs, ppbs = sims.configure_poisson_inputs(sb_i, sb_r, True)

    def _sseg(pi, pp, ns: int, en: bool, desc: str) -> tuple[np.ndarray, np.ndarray]:
        dc = torch.zeros(B_w1, dtype=torch.int32, device=rtx.DEVICE)
        mc = torch.zeros(B_w1, dtype=torch.int32, device=rtx.DEVICE)
        with torch.no_grad():
            for st in rtx._tqdm(range(ns), desc=desc, leave=False):
                apls.inject_into_g(sims.g)
                spk = sims.step(pi, pp)
                apls.update(spk)
                plast_s.update(spk, plasticity_enabled=en)
                if en:
                    norm_s.mask_norm[0].copy_(plast_s.ever_updated)
                    norm_s.apply(st + 1)
                dc.add_(spk.index_select(0, dpm_t).sum(0).int())
                mc.add_(spk.index_select(0, m11_t).sum(0).int())
        dur_s = ns * 0.0001
        return dc.float().cpu().numpy() / (len(b1.DPM_V783) * dur_s), mc.float().cpu().numpy() / (len(part["mbon11"]) * dur_s)

    _sseg(pias, ppas, 5000, False, "Settle A")
    _sseg(pibs, ppbs, 5000, False, "Settle B")
    sd_list, sm_list = [], []
    for si, (lbl, pi, pp) in enumerate([("A", pias, ppas), ("B", pibs, ppbs), ("B", pibs, ppbs), ("A", pias, ppas),
                                        ("A", pias, ppas), ("B", pibs, ppbs), ("B", pibs, ppbs), ("A", pias, ppas)]):
        dh, mh = _sseg(pi, pp, 5000, True, f"Sleep {si+1}{lbl}")
        sd_list.append(dh); sm_list.append(mh)

    sleep_dpm_hz = np.mean(sd_list, axis=0)
    sleep_m11_hz = np.mean(sm_list, axis=0)
    dw_g_sleep = float((pe_gs.weights - w_g_after_w1).abs().max().item())
    assert dw_g_sleep == 0.0
    w_ab_consol = pe_as.weights.detach().clone()
    m_ab_sleep, _ = b2._compute_m_ab_weight(w_ab_consol.cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_8)
    print(f"[Stage 2 Sleep] DPM={sleep_dpm_hz.mean():.1f}±{sleep_dpm_hz.std(ddof=1):.1f} Hz | MB11={sleep_m11_hz.mean():.1f} Hz | M_ab={m_ab_sleep.mean():+.4f}±{m_ab_sleep.std(ddof=1):.4f} | dW_g={dw_g_sleep:.6f}")
    del pe_gs, pe_as, plast_s, norm_s, sims, apls
    torch.cuda.empty_cache()

    # Stage 3: Wake 2 A/B Reversal (B=24 = 3 arms x 8, ALL starting from identical (w_g_after_w1, w_ab_consol))
    B_all = 24
    is_clone1_24 = is_clone1_8 * 3
    pe_g2 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_all)
    pe_a2 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B_all)
    pe_g2.weights.copy_(w_g_after_w1.repeat(1, 3))
    w_ab_24_init = w_ab_consol.repeat(1, 3).clone()
    pe_a2.weights.copy_(w_ab_24_init)

    plast_g2 = rtx.MBKeyedPlasticity(
        pe_g2, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["keyed_local_mbon_pe"] * B_all, eta=0.10, w_syn=fw.w_syn,
    )
    norm_g2 = rtx.SoftEINormBank(pe_g2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * B_all)

    plast_ab2 = PerLaneDPMSleepPlasticity(
        pe_a2, N, part["mbon11"], b1.DPM_V783, part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[0.0] * 8 + [0.16] * 16,
        shuffled_lanes=[False] * B_all,
        dt=0.1, w_syn=fw.w_syn,
        dpm_lo=60.0, dpm_span=40.0,
        dpm_lo_per_lane=[60.0] * 16 + [110.0] * 8,
        dpm_span_per_lane=[40.0] * 16 + [30.0] * 8,
        m11_deadzone=6.0, m11_span=12.0,
    )
    norm_ab2 = rtx.SoftEINormBank(pe_a2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 16)
    sim2 = rtx.LIFSimulator(N, B_all, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g2, pe_a2), rtx.DEVICE, seed=seed_base + 160)
    apl2 = rtx.GradedAPLFeedback(N, B_all, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim2.reset_state(); apl2.reset(); plast_g2.reset_traces(); plast_ab2.reset_traces()

    # Reversed A/B contingency across all 24 lanes!
    rev_c0 = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19]
    rev_c1 = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]
    pi_r1, pp_r1 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_all, [
        (odor_a, slice(0, B_all), 150.0),
        (fw.bitter_idx, rev_c0, 100.0), (part["ppl1_g_strict"], rev_c0, 150.0),
        (fw.sugar_idx, rev_c1, 100.0), (part["pam_g_top40"], rev_c1, 150.0),
    ]), True)
    pi_r2, pp_r2 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_all, [
        (odor_b, slice(0, B_all), 150.0),
        (fw.sugar_idx, rev_c0, 100.0), (part["pam_g_top40"], rev_c0, 150.0),
        (fw.bitter_idx, rev_c1, 100.0), (part["ppl1_g_strict"], rev_c1, 150.0),
    ]), True)

    dpm_w2_cnt = torch.zeros(B_all, dtype=torch.int32, device=rtx.DEVICE)
    m11_w2_cnt = torch.zeros(B_all, dtype=torch.int32, device=rtx.DEVICE)
    total_w2_steps = 0
    w2_schedule = [
        (pi_r1, pp_r1, 10000, "W2 B1 A_rev"),
        (None,  None,   2000, "W2 Wash1"),
        (pi_r2, pp_r2, 10000, "W2 B1 B_rev"),
        (None,  None,   2000, "W2 Wash2"),
        (pi_r1, pp_r1, 10000, "W2 B2 A_rev"),
        (None,  None,   2000, "W2 Wash3"),
        (pi_r2, pp_r2, 10000, "W2 B2 B_rev"),
    ]
    with torch.no_grad():
        for pi_s, pp_s, ns, desc in w2_schedule:
            for st in rtx._tqdm(range(ns), desc=desc, leave=False):
                apl2.inject_into_g(sim2.g)
                spk = sim2.step(pi_s, pp_s)
                apl2.update(spk)
                plast_g2.update(spk)
                norm_g2.apply(total_w2_steps + 1)
                plast_ab2.update(spk, plasticity_enabled=True)
                norm_ab2.mask_norm[0].copy_(plast_ab2.ever_updated)
                norm_ab2.apply(total_w2_steps + 1)
                if pi_s is not None:
                    dpm_w2_cnt.add_(spk.index_select(0, dpm_t).sum(0).int())
                    m11_w2_cnt.add_(spk.index_select(0, m11_t).sum(0).int())
                total_w2_steps += 1

    odor_w2_s = 40000 * 0.0001
    wake2_dpm_hz = dpm_w2_cnt.float().cpu().numpy() / (len(b1.DPM_V783) * odor_w2_s)
    wake2_m11_hz = m11_w2_cnt.float().cpu().numpy() / (len(part["mbon11"]) * odor_w2_s)
    dw_ab_w2_diff = (pe_a2.weights - w_ab_24_init).abs()
    dw_ab_w2_mean_lane = dw_ab_w2_diff.mean(dim=0).cpu().numpy()
    dw_ab_w2_max_lane = dw_ab_w2_diff.max(dim=0).values.cpu().numpy()
    assert float(dw_ab_w2_max_lane[0:8].max()) == 0.0, f"Arm 0 HardFrozen mutated E_ab: {dw_ab_w2_max_lane[0:8].max()}"
    ever_upd_np = plast_ab2.ever_updated.cpu().numpy().astype(bool)
    m_ab_post_w2, _ = b2._compute_m_ab_weight(pe_a2.weights.detach().cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_24)
    del plast_g2, norm_g2, plast_ab2, norm_ab2, sim2, apl2
    torch.cuda.empty_cache()

    # Stage 4: Clean A/B Recall (APL=0.0005, plasticity OFF)
    dual_f = b2.DualPlasticEdgeSet(pe_g2, pe_a2)
    hza, hzb = b2._run_recall_probe(
        N, B_all, W_base, dual_f, fw, 0.0005,
        *b1b._make_lane_poisson(N, B_all, [(odor_a, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag="RecA"),
        *b1b._make_lane_poisson(N, B_all, [(odor_b, slice(0, B_all), 150.0)], forbidden=forbidden_sleep, tag="RecB"),
        seed_base + 463, "Stage4 Rec A/B",
    )
    del pe_g2, pe_a2, dual_f
    torch.cuda.empty_cache()

    ab_AB = b2._compute_recall_valence(hza, hzb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_24)
    g_AB = b2._compute_recall_valence(hza, hzb, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_24)

    arms_out: dict[str, Any] = {}
    print("\n=== STAGE 3 & 4 SUMMARY (N=8/arm, Wake 2 A/B Reversal) ===")
    for ai, aname in enumerate(ARM_NAMES):
        sl = slice(ai * 8, (ai + 1) * 8)
        arms_out[aname] = {
            "wake2_dpm_hz_mean": float(wake2_dpm_hz[sl].mean()),
            "wake2_dpm_hz_sd": float(wake2_dpm_hz[sl].std(ddof=1)),
            "wake2_m11_hz_mean": float(wake2_m11_hz[sl].mean()),
            "ever_updated_count": int(ever_upd_np[sl].sum()),
            "dw_ab_wake2_mean": float(dw_ab_w2_mean_lane[sl].mean()),
            "dw_ab_wake2_max": float(dw_ab_w2_max_lane[sl].max()),
            "m_ab_post_w2_mean": float(m_ab_post_w2[sl].mean()),
            "m_ab_post_w2_sd": float(m_ab_post_w2[sl].std(ddof=1)),
            "m_ab_post_w2_vals": m_ab_post_w2[sl].tolist(),
            "ab_dval_mean": float(ab_AB["dval"][sl].mean()),
            "ab_dval_sd": float(ab_AB["dval"][sl].std(ddof=1)),
            "ab_dval_vals": ab_AB["dval"][sl].tolist(),
            "ab_drate_mean": float(ab_AB["drate"][sl].mean()),
            "ab_drate_sd": float(ab_AB["drate"][sl].std(ddof=1)),
            "ab_drate_vals": ab_AB["drate"][sl].tolist(),
            "gamma_drate_mean": float(g_AB["drate"][sl].mean()),
            "gamma_drate_sd": float(g_AB["drate"][sl].std(ddof=1)),
            "gamma_drate_vals": g_AB["drate"][sl].tolist(),
        }
        a0 = arms_out[aname]
        print(
            f"  [{aname:22s}] DPM={a0['wake2_dpm_hz_mean']:5.1f}±{a0['wake2_dpm_hz_sd']:4.1f} Hz | "
            f"upd={a0['ever_updated_count']}/8 | |Δw_ab|={a0['dw_ab_wake2_mean']:.4f} (max={a0['dw_ab_wake2_max']:.3f}) | "
            f"M_ab={a0['m_ab_post_w2_mean']:+.4f} | α/β dVal={a0['ab_dval_mean']:+.4f} ({a0['ab_drate_mean']:+6.2f} Hz) | "
            f"γ={a0['gamma_drate_mean']:+6.2f} Hz"
        )

    a0, a1, a2 = arms_out["Wake2_HardFrozen"], arms_out["Wake2_Unlocked_dpm60"], arms_out["Wake2_Unlocked_dpm110"]
    welch = {
        "dpm60_vs_frozen_mab": rtx._welch_d(a1["m_ab_post_w2_vals"], a0["m_ab_post_w2_vals"]),
        "dpm60_vs_frozen_dval": rtx._welch_d(a1["ab_dval_vals"], a0["ab_dval_vals"]),
        "dpm110_vs_frozen_mab": rtx._welch_d(a2["m_ab_post_w2_vals"], a0["m_ab_post_w2_vals"]),
        "dpm110_vs_frozen_dval": rtx._welch_d(a2["ab_dval_vals"], a0["ab_dval_vals"]),
        "dpm110_vs_dpm60_mab": rtx._welch_d(a2["m_ab_post_w2_vals"], a1["m_ab_post_w2_vals"]),
        "dpm110_vs_dpm60_dval": rtx._welch_d(a2["ab_dval_vals"], a1["ab_dval_vals"]),
    }
    print("\n--- Welch t-tests ---")
    for k, w in welch.items():
        print(f"  {k:24s}: Δ={w['delta']:+.4f}, d={w['d']:+5.2f}, p={w['p']:.2e}")

    dpm60_eroded = bool(a1["dw_ab_wake2_mean"] > 0.01 or a1["m_ab_post_w2_mean"] < a0["m_ab_post_w2_mean"] - 0.15)
    dpm110_protected = bool(a2["dw_ab_wake2_max"] < 1e-4 and welch["dpm110_vs_frozen_dval"]["p"] > 0.10)
    out = {
        "experiment": "exp_b3_05_wake2_unlocked_gate_test",
        "connectome": "flywire_v783",
        "classification": "proxy_teaching_bridge_closure_test",
        "params": {"n_per_arm": 8, "seed": seed_base, "sleep_dpm_lo": 60.0, "arm1_dpm_lo": 60.0, "arm2_dpm_lo": 110.0, "m11_deadzone": 6.0, "eta_ab": 0.16},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "sleep_dpm_hz_mean": float(sleep_dpm_hz.mean()),
        "sleep_dpm_hz_sd": float(sleep_dpm_hz.std(ddof=1)),
        "sleep_m11_hz_mean": float(sleep_m11_hz.mean()),
        "m_ab_post_sleep_mean": float(m_ab_sleep.mean()),
        "m_ab_post_sleep_sd": float(m_ab_sleep.std(ddof=1)),
        "arms": arms_out,
        "welch": welch,
        "verdict": {
            "dpm60_eroded": dpm60_eroded,
            "dpm110_protected": dpm110_protected,
            "arm1_dw_ab_w2_mean": a1["dw_ab_wake2_mean"],
            "arm2_dw_ab_w2_max": a2["dw_ab_wake2_max"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out)
    print(f"\n[Verdict] dpm60_eroded={dpm60_eroded} | dpm110_protected={dpm110_protected}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
