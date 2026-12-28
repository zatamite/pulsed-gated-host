"""Arc 4 Experiment 2c Mini-Probe (G_4_2a Deadzone Selection: dz=0.75 vs dz=1.00 Hz).

Tests Job 23's Budget operating point (PPL1_ab n=4, tau_fast=500 ms, bout=1000 ms,
inter-bout wash=250 ms, drifting tau_slow=4000 ms, eta_ab=0.04, F1_APL0003) head-to-head
at ppl1_deadzone_hz = 0.75 Hz vs 1.00 Hz in ONE paired B=64 run on FlyWire v783.

Strictly Zero-Bypass (@torch.no_grad() everywhere):
  - ZERO backprop, zero autograd, zero Python MBON11/DPM teaching bridge, zero odor oracle.
  - ZERO taste GRNs, zero external PAM/PPL1/DPM Poisson during Sleep & Recall.
  - Exact E_gamma wipe (max|ΔE_gamma| == 0.0) before Recall.

Saves:
  - results/arc4/exp_a4_02c_mini_probe.json
  - results/arc4/exp_a4_02c_mini_probe.png
"""

from __future__ import annotations

import json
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
import exp_a4_02b_phasic_dan_consolidation as a42b
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_02_dpm_mbon11_consolidation as b2
import riverbed_v4 as rv4
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_02c_mini_probe.json"
OUT_PNG = OUT_DIR / "exp_a4_02c_mini_probe.png"

G_AX = 0.15
G_DE = 3.0
I_TON = 0.18
WAKE_APL = 0.0008
SLEEP_APL = 0.0003
RECALL_APL = 0.0002

ETA_AB = 0.04
BETA_REC = 0.6
TAU_E_MS = 80.0
TAU_FAST_MS = 500.0
TAU_SLOW_MS = 4000.0
PAM_DEADZONE_HZ = 4.0
PAM_SPAN_HZ = 10.0
PPL1_SPAN_HZ = 5.0

SETTLE_STEPS = 5000   # 500 ms per odor (1.0 s total)
BOUT_STEPS = 10000    # 1000 ms per odor bout
WASH_STEPS = 2500     # 250 ms inter-bout wash (plasticity OFF)
ABBA_SEQ = ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]

ARMS = ["Intact_dz075", "Frozen_dz075", "Intact_dz100", "Frozen_dz100"]


def _make_figure(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=150)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)
    labels = ["Intact\ndz=0.75", "Frozen\ndz=0.75", "Intact\ndz=1.00", "Frozen\ndz=1.00"]
    cols = ["#2E7D32", "#1565C0", "#388E3C", "#1E88E5"]
    x = np.arange(len(ARMS))

    ax = axes[0]
    mm = [res["arms"][a]["m_ab_mean"] for a in ARMS]
    ms = [res["arms"][a]["m_ab_sd"] / np.sqrt(16.0) for a in ARMS]
    ax.bar(x, mm, yerr=ms, color=cols, capsize=3, alpha=0.88)
    for i, a in enumerate(ARMS):
        v = np.asarray(res["arms"][a]["m_ab_vals"])
        ax.scatter(x[i] + rng.uniform(-0.14, 0.14, len(v)), v, color="#111111", s=11, alpha=0.55, zorder=4)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("M_ab Fractional ΔW Index (CS+ − CS−)")
    ax.set_title("A. Post-Sleep E_αβ Weights (dz=0.75 vs 1.00)\nBudget Timing: tf=500ms, bout=1000ms, wash=250ms", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    bw = 0.36
    dm = [res["arms"][a]["dval_mean"] for a in ARMS]
    ds = [res["arms"][a]["dval_sd"] / np.sqrt(16.0) for a in ARMS]
    rm = [res["arms"][a]["drate_mean"] for a in ARMS]
    rs = [res["arms"][a]["drate_sd"] / np.sqrt(16.0) for a in ARMS]
    ax.bar(x - bw / 2, dm, bw, yerr=ds, color="#1565C0", capsize=2.5, label="α/β dVal (norm)")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_ylabel("α/β dVal (norm, ±SEM)", color="#1565C0")
    ax.tick_params(axis="y", labelcolor="#1565C0")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax2 = ax.twinx()
    ax2.bar(x + bw / 2, rm, bw, yerr=rs, color="#C62828", capsize=2.5, alpha=0.82, label="α/β drate (Hz)")
    ax2.set_ylabel("α/β drate (Hz, ±SEM)", color="#C62828")
    ax2.tick_params(axis="y", labelcolor="#C62828")
    ax.set_title("B. Post-Wipe Live Spiking Recall\n(max|ΔE_γ| == 0.0, Full APL=0.0002)", fontsize=10, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.25)

    rec = res["recommendation"]["selected_dz"]
    fig.suptitle(f"Arc 4 exp_a4_02c Mini-Probe — Deadzone Selection (Recommended dz={rec:.2f} Hz)", fontsize=11.5, fontweight="bold", y=1.01)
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
    sugar_clean, bitter_clean = rv4.resolve_clean_grns_v783(fw)
    print(f"[RT-H2 Verified] Clean Sugar={len(sugar_clean)} ACh | Clean Bitter={len(bitter_clean)} ACh")

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())
    base_keep = ~(e_gamma_mask | e_ab_mask)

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

    forbidden_sleep = sorted(set(part["dan_all"]) | set(sugar_clean) | set(bitter_clean) | set(b1.DPM_V783))
    is_clone1_16_list = [False] * 8 + [True] * 8
    is_clone1_16 = np.array(is_clone1_16_list, dtype=bool)
    c0_32 = list(range(0, 8)) + list(range(16, 24))
    c1_32 = list(range(8, 16)) + list(range(24, 32))

    # =========================================================================
    # STAGE 1: Wake 1 Conditioning (B=32, Clean GRNs, Full APL=0.0008, E_gamma ONLY)
    # =========================================================================
    print(f"\n=== STAGE 1: Wake 1 (B=32, Full APL={WAKE_APL:.4f}, E_gamma ONLY, 4.6 s) ===")
    t1 = time.perf_counter()
    W_base = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, base_keep, rtx.DEVICE)
    pe_g1 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32)
    pe_a1 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 32)
    plast1 = rtx.MBKeyedPlasticity(
        pe_g1, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 16 + ["keyed_local_mbon_pe"] * 16,
        eta=0.08, w_syn=fw.w_syn,
    )
    norm1 = rtx.SoftEINormBank(pe_g1, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 16 + [True] * 16)
    sim1 = rtx.LIFSimulator(N, 32, W_base, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g1, pe_a1), rtx.DEVICE, seed=42)
    apl1 = rv4.FullConnectomeGradedAPL(N, 32, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [WAKE_APL] * 32, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim1.reset_state(); apl1.reset(); plast1.reset_traces()

    pia1, ppa1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, 32, [
        (odor_a, slice(0, 32), 150.0),
        (sugar_clean, c0_32, 100.0), (part["pam_g_top40"], c0_32, 150.0),
        (bitter_clean, c1_32, 100.0), (part["ppl1_g_strict"], c1_32, 150.0),
    ]), True)
    pib1, ppb1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, 32, [
        (odor_b, slice(0, 32), 150.0),
        (bitter_clean, c0_32, 100.0), (part["ppl1_g_strict"], c0_32, 150.0),
        (sugar_clean, c1_32, 100.0), (part["pam_g_top40"], c1_32, 150.0),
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
    assert dw_g1_fr == 0.0 and dw_g1_tr > 0.05 and dw_a1_max == 0.0
    w_g_frozen = pe_g1.weights[:, 0:16].detach().clone()
    w_g_trained = pe_g1.weights[:, 16:32].detach().clone()
    stage1_info = {"wall_sec": float(time.perf_counter() - t1), "dw_gamma_frozen_max": dw_g1_fr, "dw_gamma_trained_mean": dw_g1_tr, "dw_ab_wake1_max": dw_a1_max}
    print(f"  [Stage 1] dW_g Fr_max={dw_g1_fr:.6f} | Tr_mean={dw_g1_tr:.6f} | dW_ab={dw_a1_max:.6f} ({stage1_info['wall_sec']:.1f} s)")
    del W_base, pe_g1, pe_a1, plast1, norm1, sim1, apl1
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Paired B=64 Sleep Probe (dz=0.75 vs dz=1.00 Hz, Budget Timing)
    # =========================================================================
    print(f"\n=== STAGE 2: Sleep Mini-Probe (B=64, tf={TAU_FAST_MS:.0f}ms, bout={BOUT_STEPS/10:.0f}ms, wash={WASH_STEPS/10:.0f}ms, dz=0.75 vs 1.00) ===")
    t2 = time.perf_counter()
    W_r1 = a41._build_compartmental_csr(fw, base_keep, e_ax, e_de, G_AX, G_DE, rtx.DEVICE)
    w_g_64 = torch.cat([w_g_trained, w_g_frozen, w_g_trained, w_g_frozen], dim=1)
    dz_64 = [0.75] * 32 + [1.00] * 32

    pe_gs = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 64); pe_gs.weights.copy_(w_g_64)
    pe_as = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 64)
    plast_ab = rv4.LocalPhasicDANPlasticity(
        pe_as, N, part["pam_ab_strict"], part["ppl1_ab_strict"],
        part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[ETA_AB] * 64, shuffled_lanes=[False] * 64,
        tau_e=TAU_E_MS, tau_fast=TAU_FAST_MS, tau_slow=TAU_SLOW_MS,
        pam_deadzone_hz=PAM_DEADZONE_HZ, ppl1_deadzone_hz=dz_64,
        pam_span_hz=PAM_SPAN_HZ, ppl1_span_hz=PPL1_SPAN_HZ, beta_rec=BETA_REC,
    )
    norm_ab = rtx.SoftEINormBank(pe_as, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * 64)
    sims = rtx.LIFSimulator(N, 64, W_r1, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_gs, pe_as), rtx.DEVICE, seed=142)
    apls = rv4.FullConnectomeGradedAPL(N, 64, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [SLEEP_APL] * 64, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sims.reset_state(); apls.reset(); plast_ab.reset_traces()

    sa_i, sa_r = b1b._make_lane_poisson(N, 64, [(odor_a, slice(0, 64), 150.0)], forbidden=forbidden_sleep, tag="MP_A")
    sb_i, sb_r = b1b._make_lane_poisson(N, 64, [(odor_b, slice(0, 64), 150.0)], forbidden=forbidden_sleep, tag="MP_B")
    pias, ppas = sims.configure_poisson_inputs(sa_i, sa_r, True)
    pibs, ppbs = sims.configure_poisson_inputs(sb_i, sb_r, True)

    for lbl, pi, pp in [("SettleA", pias, ppas), ("SettleB", pibs, ppbs)]:
        with torch.no_grad():
            for _ in rtx._tqdm(range(SETTLE_STEPS), desc=f"MP {lbl}", leave=False):
                apls.inject_into_g(sims.g)
                sims.g[dan_t, :] += I_TON
                spk = sims.step(pi, pp)
                apls.update(spk)
                plast_ab.update(spk, plasticity_enabled=False)
    plast_ab.lock_baseline_from_settle()
    base_pam = plast_ab.r_pam_slow.cpu().numpy().copy()
    base_ppl1 = plast_ab.r_ppl1_slow.cpu().numpy().copy()

    step_g = 0
    for si, lbl in enumerate(ABBA_SEQ):
        pi, pp = (pias, ppas) if lbl == "A" else (pibs, ppbs)
        with torch.no_grad():
            for _ in rtx._tqdm(range(BOUT_STEPS), desc=f"MP S{si+1:02d}{lbl}", leave=False):
                apls.inject_into_g(sims.g)
                sims.g[dan_t, :] += I_TON
                spk = sims.step(pi, pp)
                apls.update(spk)
                plast_ab.update(spk, plasticity_enabled=True)
                norm_ab.mask_norm[0].copy_(plast_ab.ever_updated & (plast_ab.etas.squeeze(0) > 0.0))
                step_g += 1
                norm_ab.apply(step_g)
        if si < len(ABBA_SEQ) - 1:
            with torch.no_grad():
                for _ in rtx._tqdm(range(WASH_STEPS), desc=f"MP W{si+1:02d}", leave=False):
                    apls.inject_into_g(sims.g)
                    sims.g[dan_t, :] += I_TON
                    spk = sims.step(None, None)
                    apls.update(spk)
                    plast_ab.update(spk, plasticity_enabled=False)

    assert float((pe_gs.weights - w_g_64).abs().max().item()) == 0.0
    assert torch.isfinite(pe_as.weights).all()
    pam_hz, ppl1_hz = plast_ab.telemetry()
    ever_upd = plast_ab.ever_updated.cpu().numpy().copy()
    w_ab_64 = pe_as.weights.detach().clone()
    w_ab_naive = pa_w0.unsqueeze(1).expand(pa_w0.shape[0], 16).detach().clone()
    stage2_sec = float(time.perf_counter() - t2)
    del pe_gs, pe_as, plast_ab, norm_ab, sims, apls
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: Exact E_gamma Wipe + Clean Recall (B=64, Full APL=0.0002, i_ton=0.0)
    # =========================================================================
    print(f"\n=== STAGE 3: Exact E_gamma Wipe + Clean Recall (B=64, Full APL={RECALL_APL:.4f}, seed=242) ===")
    t3 = time.perf_counter()
    wg_wiped_64 = pg_w0.unsqueeze(1).expand(pg_w0.shape[0], 64).detach().clone()
    assert float((wg_wiped_64 - pg_w0.unsqueeze(1)).abs().max().item()) == 0.0
    pe_gr = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 64); pe_gr.weights.copy_(wg_wiped_64)
    pe_ar = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 64); pe_ar.weights.copy_(w_ab_64)
    hza, hzb = a42b._run_recall_full_apl(
        N, 64, W_r1, b2.DualPlasticEdgeSet(pe_gr, pe_ar), fw, RECALL_APL,
        *b1b._make_lane_poisson(N, 64, [(odor_a, slice(0, 64), 150.0)], forbidden=forbidden_sleep, tag="MP_RecA"),
        *b1b._make_lane_poisson(N, 64, [(odor_b, slice(0, 64), 150.0)], forbidden=forbidden_sleep, tag="MP_RecB"),
        242, "MP_Wiped",
    )
    assert float((pe_gr.weights - wg_wiped_64).abs().max().item()) == 0.0
    assert float((pe_ar.weights - w_ab_64).abs().max().item()) == 0.0
    stage3_sec = float(time.perf_counter() - t3)
    del pe_gr, pe_ar, W_r1
    torch.cuda.empty_cache()

    arms_out: dict[str, Any] = {}
    for ai, name in enumerate(ARMS):
        sl = slice(ai * 16, (ai + 1) * 16)
        wab_sl = w_ab_64[:, sl]
        mab, _ = b2._compute_m_ab_weight(wab_sl.cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_16_list)
        v = b2._compute_recall_valence(hza[:, sl], hzb[:, sl], part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_16_list)
        arms_out[name] = {
            "m_ab_mean": float(mab.mean()), "m_ab_sd": float(mab.std(ddof=1)), "m_ab_vals": mab.tolist(),
            "m_ab_c0": float(mab[:8].mean()), "m_ab_c1": float(mab[8:].mean()),
            "dw_ab_sleep_mean": float((wab_sl - w_ab_naive).abs().mean().item()),
            "sleep_pam_hz_mean": float(pam_hz[sl].mean()), "sleep_ppl1_hz_mean": float(ppl1_hz[sl].mean()),
            "settle_pam_base_hz": float(base_pam[sl].mean()), "settle_ppl1_base_hz": float(base_ppl1[sl].mean()),
            "ever_updated_count": int(ever_upd[sl].sum()),
            "dval_mean": float(v["dval"].mean()), "dval_sd": float(v["dval"].std(ddof=1)), "dval_vals": v["dval"].tolist(),
            "dval_c0": float(v["dval"][:8].mean()), "dval_c1": float(v["dval"][8:].mean()),
            "drate_mean": float(v["drate"].mean()), "drate_sd": float(v["drate"].std(ddof=1)), "drate_vals": v["drate"].tolist(),
            "drate_c0": float(v["drate"][:8].mean()), "drate_c1": float(v["drate"][8:].mean()),
        }
        a = arms_out[name]
        print(f"  {name:14s} | M_ab={a['m_ab_mean']:+.4f}±{a['m_ab_sd']:.4f} (C0={a['m_ab_c0']:+.3f}/C1={a['m_ab_c1']:+.3f}) | |Δw|={a['dw_ab_sleep_mean']:.5f} | dVal={a['dval_mean']:+.4f} (C0={a['dval_c0']:+.3f}/C1={a['dval_c1']:+.3f}) | dr={a['drate_mean']:+6.2f}±{a['drate_sd']:.2f} | upd={a['ever_updated_count']}/16")

    comps: dict[str, Any] = {}
    for dz_tag, in_k, fr_k in [("dz075", "Intact_dz075", "Frozen_dz075"), ("dz100", "Intact_dz100", "Frozen_dz100")]:
        c_mb = a42b._compare_robust(arms_out[in_k]["m_ab_vals"], arms_out[fr_k]["m_ab_vals"], is_clone1_16)
        c_dv = a42b._compare_robust(arms_out[in_k]["dval_vals"], arms_out[fr_k]["dval_vals"], is_clone1_16)
        c_dr = a42b._compare_robust(arms_out[in_k]["drate_vals"], arms_out[fr_k]["drate_vals"], is_clone1_16)
        fr_dw = arms_out[fr_k]["dw_ab_sleep_mean"]
        c1_pos = bool(c_mb["c1_delta"] > 0.0 and c_dv["c1_delta"] > 0.0)
        comps[dz_tag] = {"m_ab": c_mb, "dval": c_dv, "drate": c_dr, "fr_dw_mean": fr_dw, "fr_dw_lt_012": bool(fr_dw < 0.12), "c1_pos_both": c1_pos}
        print(
            f"  [VS {dz_tag}] Fr|Δw|={fr_dw:.5f} | M_ab Δ={c_mb['raw']['delta']:+.4f} d={c_mb['raw']['d']:+.2f} r={c_mb['raw']['p']:.2e}/c={c_mb['cc']['p']:.2e} (C0={c_mb['c0_delta']:+.3f}/C1={c_mb['c1_delta']:+.3f}) | "
            f"dVal Δ={c_dv['raw']['delta']:+.4f} d={c_dv['raw']['d']:+.2f} r={c_dv['raw']['p']:.2e}/c={c_dv['cc']['p']:.2e} loo={c_dv['max_loo_p_raw']:.2e} (C0={c_dv['c0_delta']:+.3f}/C1={c_dv['c1_delta']:+.3f}) | "
            f"drate Δ={c_dr['raw']['delta']:+.2f} r={c_dr['raw']['p']:.2e}/c={c_dr['cc']['p']:.2e}"
        )

    # Auto-selection rule agreed in plan:
    # Prefer Fr|Δw| < 0.12 AND C1_delta > 0 on both M_ab & dVal, tiebreak by lower dVal max_loo_p_raw.
    # If both flatten C1 (or neither meets Fr|Δw|<0.12), pick lower dVal max_loo_p_raw (noting caveat).
    def _rank_key(tag: str) -> tuple[int, int, float]:
        c = comps[tag]
        return (0 if c["fr_dw_lt_012"] else 1, 0 if c["c1_pos_both"] else 1, float(c["dval"]["max_loo_p_raw"]))

    winner_tag = min(["dz075", "dz100"], key=_rank_key)
    winner_dz = 0.75 if winner_tag == "dz075" else 1.00
    wc = comps[winner_tag]
    caveat = None if (wc["fr_dw_lt_012"] and wc["c1_pos_both"]) else (
        f"fr_dw_lt_012={wc['fr_dw_lt_012']}, c1_pos_both={wc['c1_pos_both']} (Clone-1 innate cancellation / drift caveat)"
    )

    out = {
        "experiment": "exp_a4_02c_mini_probe",
        "gate": "G_4_2a_deadzone_selection",
        "connectome": "flywire_v783",
        "params": {
            "g_ax": G_AX, "g_de": G_DE, "i_ton": I_TON,
            "wake_apl": WAKE_APL, "sleep_apl": SLEEP_APL, "recall_apl": RECALL_APL,
            "eta_ab": ETA_AB, "beta_rec": BETA_REC,
            "tau_e_ms": TAU_E_MS, "tau_fast_ms": TAU_FAST_MS, "tau_slow_ms": TAU_SLOW_MS,
            "pam_deadzone_hz": PAM_DEADZONE_HZ, "pam_span_hz": PAM_SPAN_HZ, "ppl1_span_hz": PPL1_SPAN_HZ,
            "settle_steps_per_odor": SETTLE_STEPS, "bout_steps": BOUT_STEPS, "wash_steps": WASH_STEPS,
            "dz_tested_hz": [0.75, 1.00],
        },
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "stage_sec": {"stage1": stage1_info["wall_sec"], "stage2": stage2_sec, "stage3": stage3_sec},
        "stage1_wake1": stage1_info,
        "arms": arms_out,
        "comparisons": comps,
        "recommendation": {"selected_tag": winner_tag, "selected_dz": winner_dz, "caveat": caveat},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out, OUT_PNG)
    print(f"\n[RECOMMENDED] {winner_tag} (dz={winner_dz:.2f} Hz) | caveat={caveat}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
