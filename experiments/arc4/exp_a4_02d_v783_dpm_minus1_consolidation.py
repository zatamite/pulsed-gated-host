"""Arc 4 Experiment 2d (Gate G_4_2d, FlyWire v783 Real In Vivo DPM=-1 + SoftEINormBank Wake-2 Fix):
Zero-Bypass Bidirectional Phasic DAN_ab-Routed gamma -> alpha/beta Sleep Consolidation
+ Post-Sleep Baseline-Anchored SoftEINormBank in Unlocked Wake-2.

Upgrades from exp_a4_02c (Mac Jobs 25B & 26B verbatim):
  1. Corrects FlyWire v783 DPM annotation artifact (46609/L, 73972/R: known_nt='serotonin;
     amnesiac; gaba; gaba, serotonin' vs low-conf top_nt='dopamine') by flipping BOTH cnt_arr
     AND cnt_raw (4,604 outgoing edges, 15,716 syn incl. DPM->APL 1,738 syn; 0 overlap with
     plastic KC->MBON masks) BEFORE building any CSR or FullConnectomeGradedAPL.
  2. Stage 1.5 fast 3-point Sleep_APL pre-probe [0.00015, 0.00020, 0.00030] (Job 25B caveat)
     measuring PPL1_ab, PPL106, PAM_ab, DPM, MBON11, MBON_g_PAM under DPM=-1.
  3. Fixes SoftEINormBank Wake-2 drift bug (Job 25A-3 & 26B, ZERO edits to run_phase3_rtx.py):
       - Computes per-lane post-sleep S_exc0 shape (N, 48) from w_ab_48_init
       - Uses alpha_norm=0.02 (vs 0.50!)
       - Gates mask_norm[0] on current-10ms-window win_active (via plast_a2.last_active),
         NOT permanently latched ever_updated!

Saves:
  - results/arc4/exp_a4_02d_v783_dpm_minus1_consolidation.json
  - results/arc4/exp_a4_02d_v783_dpm_minus1_consolidation.png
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
import exp_b3_03_catastrophic_forgetting as b3
import riverbed_v4 as rv4
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_02d_v783_dpm_minus1_consolidation.json"
OUT_PNG = OUT_DIR / "exp_a4_02d_v783_dpm_minus1_consolidation.png"

G_AX = 0.15
G_DE = 3.0
I_TON = 0.18
WAKE_APL = 0.0008
SLEEP_APL_GRID = [0.00015, 0.00020, 0.00030]
RECALL_APL = 0.0002

ETA_AB_SLEEP = 0.03
ETA_AB_WAKE = 0.0012   # 25x slow-timescale separation (strictly > 0)
ALPHA_NORM_WAKE = 0.02
BETA_REC = 0.6
TAU_E_MS = 80.0
TAU_FAST_MS = 750.0
TAU_SLOW_MS = 4000.0
PAM_DEADZONE_HZ = 4.0
PPL1_DEADZONE_HZ = 0.85
PAM_SPAN_HZ = 10.0
PPL1_SPAN_HZ = 5.0

SETTLE_STEPS = 5000    # 500 ms per odor (1.0 s total, plasticity OFF)
BOUT_STEPS = 15000     # 1500 ms per bout, wash = 0 ms
ABBA_SEQ = ["A", "B", "B", "A", "A", "B", "B", "A"]  # ABBA x 2 = 12.0 s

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


def _make_figure(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=150)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(42)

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
    ax.set_xticks(xa); ax.set_xticklabels(a_labels, fontsize=8)
    ax.set_ylabel("M_ab Fractional ΔW Index (CS+ − CS−)")
    ax.set_title(f"A. G_4_2d Post-Sleep E_αβ Weights (DPM=−1)\n(APL={res['params']['sleep_apl']:.5f}, tf=750ms, dz=0.85)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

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
    ax.set_xticks(xa); ax.set_xticklabels(a_labels, fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(xa + bw / 2, dr_m, bw, yerr=dr_s, color="#C62828", capsize=2.5, alpha=0.82, label="α/β drate (Hz)")
    ax2.set_ylabel("α/β drate (Hz, ±SEM)", color="#C62828")
    ax2.tick_params(axis="y", labelcolor="#C62828")
    ax.set_title("B. G_4_2d Recall After Exact E_γ Wipe\n(DPM=−1, max|ΔE_γ| == 0.0, Full APL=0.0002)", fontsize=10, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="best")
    ax.grid(axis="y", alpha=0.25)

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
    ax.set_xticks(xb); ax.set_xticklabels(b_labels, fontsize=7.8)
    ax3 = ax.twinx()
    ax3.bar(xb, g_ab, bw3, yerr=g_ab_s, color="#6A1B9A", capsize=2, alpha=0.84, label="γ(A/B) drate (Hz)")
    ax3.bar(xb + bw3, g_cd, bw3, yerr=g_cd_s, color="#00838F", capsize=2, alpha=0.84, label="γ(C/D) drate (Hz)")
    ax3.set_ylabel("γ drate (Hz, ±SEM)", color="#6A1B9A")
    ax3.tick_params(axis="y", labelcolor="#6A1B9A")
    ax.set_title("C. G_4_2d Unlocked Wake-2 Protection\n(Fixed SoftEINorm: post-sleep S_exc0, α=0.02)", fontsize=10, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h3, l1 + l3, fontsize=7.2, loc="best")
    ax.grid(axis="y", alpha=0.25)

    v_a = "PASS" if res["gate_g_4_2"]["g42a_pass"] else "FAIL"
    v_b = "PASS" if res["gate_g_4_2"]["g42b_pass"] else "FAIL"
    fig.suptitle(
        f"Arc 4 exp_a4_02d — v783 DPM=−1 + SoftEINormBank Wake-2 Fix (G_4_2a={v_a}, G_4_2b={v_b})",
        fontsize=11.3, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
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

    # Job 26B verified DPM = -1 sign correction (BOTH cnt_arr AND cnt_raw BEFORE any CSR/APL build!)
    dpm_set_arr = np.array(b1.DPM_V783, dtype=np.int32)
    assert sorted(int(x) for x in dpm_set_arr) == [46609, 73972], f"Unexpected DPM indices: {dpm_set_arr}"
    m_dpm_arr = np.isin(fw.pre_arr, dpm_set_arr)
    m_dpm_raw = np.isin(fw.pre_raw, dpm_set_arr)
    assert int(m_dpm_arr.sum()) == 4604, f"Expected 4604 DPM edges in cnt_arr, got {int(m_dpm_arr.sum())}"
    assert int((fw.cnt_arr[m_dpm_arr] < 0).sum()) == 0 and int((fw.cnt_raw[m_dpm_raw] < 0).sum()) == 0
    assert not bool((m_dpm_arr & (e_gamma_mask | e_ab_mask)).any())
    if not fw.cnt_arr.flags.writeable:
        fw.cnt_arr = fw.cnt_arr.copy()
    if not fw.cnt_raw.flags.writeable:
        fw.cnt_raw = fw.cnt_raw.copy()
    fw.cnt_arr[m_dpm_arr] *= -1.0
    fw.cnt_raw[m_dpm_raw] *= -1.0
    dpm_syn_flipped = float(-fw.cnt_arr[m_dpm_arr].sum())
    dpm_apl_edges = int((m_dpm_raw & np.isin(fw.post_raw, np.array([fw.apl_l, fw.apl_r], dtype=np.int32))).sum())
    print(f"[DPM=-1 Verified] Flipped {int(m_dpm_arr.sum())} arr edges ({dpm_syn_flipped:.1f} syn) | raw={int(m_dpm_raw.sum())} incl. DPM->APL edges={dpm_apl_edges} | plastic_overlap=0")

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
    # STAGE 1: Wake 1 Conditioning (B=32, DPM=-1, Clean GRNs, Full APL=0.0008, E_gamma ONLY)
    # =========================================================================
    print(f"\n=== STAGE 1: Wake 1 Conditioning (B=32, DPM=-1, Full APL={WAKE_APL:.4f}, E_gamma ONLY, 4.6 s) ===")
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
    del W_base_intact, pe_g1, pe_a1, plast1, norm1, sim1, apl1
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 1.5: Fast 3-Point Sleep_APL Pre-Probe (DPM=-1, Job 25B caveat)
    # =========================================================================
    print(f"\n=== STAGE 1.5: Fast Sleep_APL Pre-Probe ({SLEEP_APL_GRID}, DPM=-1, seed=100, B=32) ===")
    t15 = time.perf_counter()
    W_r1_intact = a41._build_compartmental_csr(fw, base_keep, e_ax, e_de, G_AX, G_DE, rtx.DEVICE)
    ppl106_idx = [i for i in part["ppl1_ab_strict"] if "PPL106" in fw.id_to_ct.get(fw.ids[i], "")]
    mbon11_idx = [i for i in part["mbon_g_plastic_targets"] if "MBON11" in fw.id_to_ct.get(fw.ids[i], "")]
    probe_pops = {
        "PPL1_ab": part["ppl1_ab_strict"],
        "PPL106": ppl106_idx if ppl106_idx else part["ppl1_ab_strict"],
        "PAM_ab": part["pam_ab_strict"],
        "DPM": b1.DPM_V783,
        "MBON11": mbon11_idx if mbon11_idx else part["mbon_g_ppl1"],
        "MBON_g_PAM": part["mbon_g_pam"],
    }
    wg_32_p = torch.cat([w_g_frozen, w_g_trained], dim=1)
    wa_32_p = pa_w0.unsqueeze(1).expand(pa_w0.shape[0], 32).detach().clone()
    sa_i32, sa_r32 = b1b._make_lane_poisson(N, 32, [(odor_a, slice(0, 32), 150.0)], forbidden=forbidden_sleep, tag="S15_A")
    sb_i32, sb_r32 = b1b._make_lane_poisson(N, 32, [(odor_b, slice(0, 32), 150.0)], forbidden=forbidden_sleep, tag="S15_B")

    def _p15(ag: float) -> dict[str, Any]:
        pe_gp = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32); pe_gp.weights.copy_(wg_32_p)
        pe_ap = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 32); pe_ap.weights.copy_(wa_32_p)
        simp = rtx.LIFSimulator(N, 32, W_r1_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_gp, pe_ap), rtx.DEVICE, seed=100)
        aplp = rv4.FullConnectomeGradedAPL(N, 32, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [ag] * 32, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
        piap, ppap = simp.configure_poisson_inputs(sa_i32, sa_r32, True)
        pibp, ppbp = simp.configure_poisson_inputs(sb_i32, sb_r32, True)

        def _run_1s(pi, pp, desc: str) -> np.ndarray:
            sc = torch.zeros((N, 32), dtype=torch.int32, device=rtx.DEVICE)
            for _ in rtx._tqdm(range(10000), desc=desc, leave=False):
                aplp.inject_into_g(simp.g)
                simp.g[dan_t, :] += I_TON
                spk = simp.step(pi, pp)
                aplp.update(spk)
                sc.add_(spk.int())
            return sc.float().cpu().numpy()

        simp.reset_state(); aplp.reset()
        hza = _run_1s(piap, ppap, f"S15 APL={ag:.5f} A")
        simp.reset_state(); aplp.reset()
        hzb = _run_1s(pibp, ppbp, f"S15 APL={ag:.5f} B")
        assert float((pe_ap.weights - wa_32_p).abs().max().item()) == 0.0
        del pe_gp, pe_ap, simp, aplp
        torch.cuda.empty_cache()

        res_ag: dict[str, Any] = {}
        for pk, pidx in probe_pops.items():
            ra = hza[pidx, :].mean(0); rb = hzb[pidx, :].mean(0)
            dr_fr = np.where(is_clone1_16, rb[0:16] - ra[0:16], ra[0:16] - rb[0:16])
            dr_tr = np.where(is_clone1_16, rb[16:32] - ra[16:32], ra[16:32] - rb[16:32])
            comp = a42b._compare_robust(dr_tr.tolist(), dr_fr.tolist(), is_clone1_16)
            res_ag[pk] = {
                "n": len(pidx),
                "trained_mean_hz": float(0.5 * (ra[16:32] + rb[16:32]).mean()),
                "frozen_mean_hz": float(0.5 * (ra[0:16] + rb[0:16]).mean()),
                "trained_delta_mean": float(dr_tr.mean()),
                "frozen_delta_mean": float(dr_fr.mean()),
                "vs_frozen": comp,
            }
        return res_ag

    stage15_res: dict[str, Any] = {}
    best_cs: tuple[float, float] | None = None
    best_any: tuple[float, float] | None = None
    for ag in SLEEP_APL_GRID:
        rk = f"APL_{ag:.5f}"
        rp = _p15(ag)
        stage15_res[rk] = rp
        pl = rp["PPL1_ab"]; cmp_pl = pl["vs_frozen"]
        print(
            f"  [{rk}] PPL1_ab={pl['trained_mean_hz']:5.2f}Hz TrΔ={pl['trained_delta_mean']:+5.2f} FrΔ={pl['frozen_delta_mean']:+5.2f} "
            f"r={cmp_pl['raw']['p']:.2e} c={cmp_pl['cc']['p']:.2e} C0/C1={cmp_pl['c0_delta']:+5.2f}/{cmp_pl['c1_delta']:+5.2f} cs={cmp_pl['clone_same_sign']} | "
            f"DPM={rp['DPM']['trained_mean_hz']:.1f}Hz M11={rp['MBON11']['trained_mean_hz']:.1f}Hz MBg={rp['MBON_g_PAM']['trained_mean_hz']:.1f}Hz"
        )
        sc_p = max(cmp_pl["raw"]["p"], cmp_pl["cc"]["p"])
        if pl["trained_mean_hz"] >= 0.5 and cmp_pl["same_sign"]:
            if best_any is None or sc_p < best_any[0]:
                best_any = (sc_p, ag)
            if cmp_pl["clone_same_sign"] and (best_cs is None or sc_p < best_cs[0]):
                best_cs = (sc_p, ag)

    SLEEP_APL = best_cs[1] if best_cs is not None else (best_any[1] if best_any is not None else 0.00030)
    print(f"  [Selected Stage 1.5] SLEEP_APL={SLEEP_APL:.5f} ({time.perf_counter() - t15:.1f} s)")

    # =========================================================================
    # STAGE 2: Zero-Bypass Sleep (DPM=-1, selected SLEEP_APL, tf=750ms, bout=1500ms, dz=0.85, eta_s=0.03)
    # =========================================================================
    print(f"\n=== STAGE 2: Sleep Consolidation (DPM=-1, APL={SLEEP_APL:.5f}, tf={TAU_FAST_MS:.0f}ms, bout={BOUT_STEPS/10:.0f}ms, dz={PPL1_DEADZONE_HZ}, eta_s={ETA_AB_SLEEP}) ===")
    t2 = time.perf_counter()
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    W_r1_no_mbg = a41._build_compartmental_csr(fw, base_keep & (~np.isin(fw.pre_arr, mbg_arr)), e_ax, e_de, G_AX, G_DE, rtx.DEVICE)

    def _run_sleep_batch(W_csr, w_g_init, shuf_flags, seed: int, tag: str):
        B = w_g_init.shape[1]
        pe_gs = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B); pe_gs.weights.copy_(w_g_init)
        pe_as = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B)
        plast_ab = rv4.LocalPhasicDANPlasticity(
            pe_as, N, part["pam_ab_strict"], part["ppl1_ab_strict"],
            part["mbon_ab_pam"], part["mbon_ab_ppl1"],
            etas_per_lane=[ETA_AB_SLEEP] * B, shuffled_lanes=shuf_flags,
            tau_e=TAU_E_MS, tau_fast=TAU_FAST_MS, tau_slow=TAU_SLOW_MS,
            pam_deadzone_hz=PAM_DEADZONE_HZ, ppl1_deadzone_hz=PPL1_DEADZONE_HZ,
            pam_span_hz=PAM_SPAN_HZ, ppl1_span_hz=PPL1_SPAN_HZ, beta_rec=BETA_REC,
        )
        norm_ab = rtx.SoftEINormBank(pe_as, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * B)
        sims = rtx.LIFSimulator(N, B, W_csr, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_gs, pe_as), rtx.DEVICE, seed=seed)
        apls = rv4.FullConnectomeGradedAPL(N, B, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [SLEEP_APL] * B, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
        sims.reset_state(); apls.reset(); plast_ab.reset_traces()

        sa_i, sa_r = b1b._make_lane_poisson(N, B, [(odor_a, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_A")
        sb_i, sb_r = b1b._make_lane_poisson(N, B, [(odor_b, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_B")
        pias, ppas = sims.configure_poisson_inputs(sa_i, sa_r, True)
        pibs, ppbs = sims.configure_poisson_inputs(sb_i, sb_r, True)

        for lbl, pi, pp in [("SettleA", pias, ppas), ("SettleB", pibs, ppbs)]:
            for _ in rtx._tqdm(range(SETTLE_STEPS), desc=f"{tag} {lbl}", leave=False):
                apls.inject_into_g(sims.g)
                sims.g[dan_t, :] += I_TON
                spk = sims.step(pi, pp)
                apls.update(spk)
                plast_ab.update(spk, plasticity_enabled=False)
        plast_ab.lock_baseline_from_settle()
        base_pam = plast_ab.r_pam_slow.cpu().numpy().copy()
        base_ppl1 = plast_ab.r_ppl1_slow.cpu().numpy().copy()

        step_g = 0
        win_active = torch.zeros(B, dtype=torch.bool, device=rtx.DEVICE)
        for si, lbl in enumerate(ABBA_SEQ):
            pi, pp = (pias, ppas) if lbl == "A" else (pibs, ppbs)
            for _ in rtx._tqdm(range(BOUT_STEPS), desc=f"{tag} S{si+1:02d}{lbl}", leave=False):
                apls.inject_into_g(sims.g)
                sims.g[dan_t, :] += I_TON
                spk = sims.step(pi, pp)
                apls.update(spk)
                plast_ab.update(spk, plasticity_enabled=True)
                win_active |= plast_ab.last_active
                step_g += 1
                if step_g % norm_ab.interval_steps == 0:
                    norm_ab.mask_norm[0].copy_(win_active & (plast_ab.etas.squeeze(0) > 0.0))
                    norm_ab.apply(step_g)
                    win_active.zero_()

        assert float((pe_gs.weights - w_g_init).abs().max().item()) == 0.0
        assert torch.isfinite(pe_as.weights).all()
        pam_hz, ppl1_hz = plast_ab.telemetry()
        ever_upd = plast_ab.ever_updated.cpu().numpy().copy()
        w_ab_out = pe_as.weights.detach().clone()
        del pe_gs, pe_as, plast_ab, norm_ab, sims, apls
        torch.cuda.empty_cache()
        return w_ab_out, pam_hz, ppl1_hz, ever_upd, base_pam, base_ppl1

    w_ab_2a, pam_2a, ppl1_2a, upd_2a, bp_2a, bl_2a = _run_sleep_batch(
        W_r1_intact, torch.cat([w_g_trained, w_g_frozen, w_g_trained], dim=1),
        [False] * 16 + [False] * 16 + [True] * 16, seed=142, tag="S2A",
    )
    w_ab_mbg, pam_mbg, ppl1_mbg, upd_mbg, bp_mbg, bl_mbg = _run_sleep_batch(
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
        "WakeOnly_NoSleep": (np.zeros(16), np.zeros(16), np.zeros(16, dtype=bool), np.zeros(16), np.zeros(16)),
        "Sleep_Intact": (pam_2a[0:16], ppl1_2a[0:16], upd_2a[0:16], bp_2a[0:16], bl_2a[0:16]),
        "Sleep_Frozen_Naive_g": (pam_2a[16:32], ppl1_2a[16:32], upd_2a[16:32], bp_2a[16:32], bl_2a[16:32]),
        "Sleep_NoMBONgOut": (pam_mbg, ppl1_mbg, upd_mbg, bp_mbg, bl_mbg),
        "Sleep_Shuffled_Locks": (pam_2a[32:48], ppl1_2a[32:48], upd_2a[32:48], bp_2a[32:48], bl_2a[32:48]),
    }

    m_ab_post: dict[str, np.ndarray] = {}
    stage2_sec = float(time.perf_counter() - t2)
    print(f"  [Stage 2 Summary] ({stage2_sec:.1f} s)")
    for an in G42A_ARMS:
        mab, _ = b2._compute_m_ab_weight(w_ab_dict[an].cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_16_list)
        m_ab_post[an] = mab
        ph, lh, eu, bpm, blm = sleep_tel[an]
        dw_mean = float((w_ab_dict[an] - w_ab_naive).abs().mean().item())
        print(f"    {an:22s} | M_ab={mab.mean():+.4f}±{mab.std(ddof=1):.4f} (C0={mab[:8].mean():+.3f}/C1={mab[8:].mean():+.3f}) | |Δw|={dw_mean:.5f} | PAM={ph.mean():5.2f}(b{bpm.mean():4.1f}) PPL1={lh.mean():5.2f}(b{blm.mean():4.1f}) | upd={int(eu.sum())}/16")

    # =========================================================================
    # STAGE 3: Exact E_gamma Wipe + Clean Recall (G_4_2a, Full APL=0.0002, DPM=-1)
    # =========================================================================
    print(f"\n=== STAGE 3: Exact E_gamma Wipe + Clean Recall (G_4_2a, DPM=-1, Full APL={RECALL_APL:.4f}, N=16/arm, seed=242) ===")
    t3 = time.perf_counter()
    w_g_wiped_16 = pg_w0.unsqueeze(1).expand(pg_w0.shape[0], 16).detach().clone()

    def _run_ab_recall_batch(w_g_b, w_ab_b, seed: int, tag: str) -> tuple[np.ndarray, np.ndarray]:
        B = w_g_b.shape[1]
        pe_gr = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B); pe_gr.weights.copy_(w_g_b)
        pe_ar = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, B); pe_ar.weights.copy_(w_ab_b)
        hza, hzb = a42b._run_recall_full_apl(
            N, B, W_r1_intact, b2.DualPlasticEdgeSet(pe_gr, pe_ar), fw, RECALL_APL,
            *b1b._make_lane_poisson(N, B, [(odor_a, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_A"),
            *b1b._make_lane_poisson(N, B, [(odor_b, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_B"),
            seed, tag,
        )
        assert float((pe_gr.weights - w_g_b).abs().max().item()) == 0.0
        assert float((pe_ar.weights - w_ab_b).abs().max().item()) == 0.0
        del pe_gr, pe_ar
        torch.cuda.empty_cache()
        return hza, hzb

    wg_3a = w_g_wiped_16.repeat(1, 3)
    assert float((wg_3a - pg_w0.unsqueeze(1)).abs().max().item()) == 0.0
    hza_3a, hzb_3a = _run_ab_recall_batch(
        wg_3a, torch.cat([w_ab_dict["WakeOnly_NoSleep"], w_ab_dict["Sleep_Intact"], w_ab_dict["Sleep_Frozen_Naive_g"]], dim=1),
        seed=242, tag="S3A_Wiped",
    )
    wg_3b = w_g_wiped_16.repeat(1, 2)
    assert float((wg_3b - pg_w0.unsqueeze(1)).abs().max().item()) == 0.0
    hza_3b, hzb_3b = _run_ab_recall_batch(
        wg_3b, torch.cat([w_ab_dict["Sleep_NoMBONgOut"], w_ab_dict["Sleep_Shuffled_Locks"]], dim=1),
        seed=242, tag="S3B_Wiped",
    )

    g42a_arms: dict[str, Any] = {}
    for an, ha, hb in [
        ("WakeOnly_NoSleep", hza_3a[:, 0:16], hzb_3a[:, 0:16]),
        ("Sleep_Intact", hza_3a[:, 16:32], hzb_3a[:, 16:32]),
        ("Sleep_Frozen_Naive_g", hza_3a[:, 32:48], hzb_3a[:, 32:48]),
        ("Sleep_NoMBONgOut", hza_3b[:, 0:16], hzb_3b[:, 0:16]),
        ("Sleep_Shuffled_Locks", hza_3b[:, 16:32], hzb_3b[:, 16:32]),
    ]:
        v = b2._compute_recall_valence(ha, hb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_16_list)
        ph, lh, eu, bpm, blm = sleep_tel[an]
        g42a_arms[an] = {
            "m_ab_mean": float(m_ab_post[an].mean()), "m_ab_sd": float(m_ab_post[an].std(ddof=1)), "m_ab_vals": m_ab_post[an].tolist(),
            "m_ab_c0": float(m_ab_post[an][:8].mean()), "m_ab_c1": float(m_ab_post[an][8:].mean()),
            "dw_ab_sleep_mean": float((w_ab_dict[an] - w_ab_naive).abs().mean().item()),
            "sleep_pam_hz_mean": float(ph.mean()), "sleep_ppl1_hz_mean": float(lh.mean()),
            "settle_pam_base_hz": float(bpm.mean()), "settle_ppl1_base_hz": float(blm.mean()),
            "ever_updated_count": int(eu.sum()),
            "dval_mean": float(v["dval"].mean()), "dval_sd": float(v["dval"].std(ddof=1)), "dval_vals": v["dval"].tolist(),
            "dval_c0": float(v["dval"][:8].mean()), "dval_c1": float(v["dval"][8:].mean()),
            "drate_mean": float(v["drate"].mean()), "drate_sd": float(v["drate"].std(ddof=1)), "drate_vals": v["drate"].tolist(),
            "drate_c0": float(v["drate"][:8].mean()), "drate_c1": float(v["drate"][8:].mean()),
        }

    g42a_vs: dict[str, Any] = {}
    g42a_pass = True
    si_arm = g42a_arms["Sleep_Intact"]
    stage3_sec = float(time.perf_counter() - t3)
    print(f"  [G_4_2a Post-Wipe Results] ({stage3_sec:.1f} s)")
    for an in G42A_ARMS:
        a = g42a_arms[an]
        print(f"    {an:22s} | M_ab={a['m_ab_mean']:+.4f} (C0={a['m_ab_c0']:+.3f}/C1={a['m_ab_c1']:+.3f}) | dVal={a['dval_mean']:+.4f} (C0={a['dval_c0']:+.3f}/C1={a['dval_c1']:+.3f}) | drate={a['drate_mean']:+6.2f} (C0={a['drate_c0']:+5.1f}/C1={a['drate_c1']:+5.1f})")
    for ctrl in G42A_CONTROLS:
        ca = g42a_arms[ctrl]
        st_dv = a42b._compare_robust(si_arm["dval_vals"], ca["dval_vals"], is_clone1_16)
        st_dr = a42b._compare_robust(si_arm["drate_vals"], ca["drate_vals"], is_clone1_16)
        st_mb = a42b._compare_robust(si_arm["m_ab_vals"], ca["m_ab_vals"], is_clone1_16)
        ok = (
            st_dv["raw"]["delta"] > 0.0 and st_dv["raw"]["p"] < 0.01 and abs(st_dv["raw"]["d"]) >= 0.8
            and st_dr["raw"]["delta"] > 0.0 and st_dr["raw"]["p"] < 0.01 and abs(st_dr["raw"]["d"]) >= 0.8
        )
        if not ok:
            g42a_pass = False
        g42a_vs[f"Intact_vs_{ctrl}"] = {"dval": st_dv, "drate": st_dr, "m_ab": st_mb, "pass": bool(ok)}
        print(
            f"    vs {ctrl:20s}: M_ab Δ={st_mb['raw']['delta']:+.4f} (r={st_mb['raw']['p']:.2e},c={st_mb['cc']['p']:.2e},loo={st_mb['max_loo_p_raw']:.2e}) | "
            f"dVal Δ={st_dv['raw']['delta']:+.4f} d={st_dv['raw']['d']:+.2f} r={st_dv['raw']['p']:.2e}/c={st_dv['cc']['p']:.2e} loo={st_dv['max_loo_p_raw']:.2e} | "
            f"drate Δ={st_dr['raw']['delta']:+.2f} r={st_dr['raw']['p']:.2e}/c={st_dr['cc']['p']:.2e} | {'PASS' if ok else 'FAIL'}"
        )

    # =========================================================================
    # STAGE 4: Unlocked Wake-2 with Job 26B SoftEINormBank Fix (zero edits to run_phase3_rtx.py!)
    # =========================================================================
    print(f"\n=== STAGE 4: Unlocked Wake-2 (DPM=-1, eta_w={ETA_AB_WAKE}, Fixed SoftEINorm alpha={ALPHA_NORM_WAKE} post-sleep S_exc0, B=48) ===")
    t4 = time.perf_counter()
    w_ab_intact = w_ab_dict["Sleep_Intact"]
    pe_g2 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 48); pe_g2.weights.copy_(w_g_trained.repeat(1, 3))
    pe_a2 = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 48)
    w_ab_48_init = torch.cat([w_ab_intact, w_ab_intact, w_ab_naive], dim=1)
    pe_a2.weights.copy_(w_ab_48_init)

    plast_g2 = rtx.MBKeyedPlasticity(
        pe_g2, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["keyed_local_mbon_pe"] * 48, eta=0.10, w_syn=fw.w_syn,
    )
    norm_g2 = rtx.SoftEINormBank(pe_g2, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[True] * 48)
    plast_a2 = rv4.LocalPhasicDANPlasticity(
        pe_a2, N, part["pam_ab_strict"], part["ppl1_ab_strict"],
        part["mbon_ab_pam"], part["mbon_ab_ppl1"],
        etas_per_lane=[ETA_AB_WAKE] * 48, shuffled_lanes=[False] * 48,
        tau_e=TAU_E_MS, tau_fast=TAU_FAST_MS, tau_slow=TAU_SLOW_MS,
        pam_deadzone_hz=PAM_DEADZONE_HZ, ppl1_deadzone_hz=PPL1_DEADZONE_HZ,
        pam_span_hz=PAM_SPAN_HZ, ppl1_span_hz=PPL1_SPAN_HZ, beta_rec=BETA_REC,
    )
    # Job 26B fix: anchor SoftEINormBank to per-lane post-sleep S_exc0 (N, 48), alpha=0.02,
    # and gate mask_norm[0] strictly on current-10ms-window win_active!
    S_exc_post = torch.zeros((N, 48), dtype=torch.float32, device=rtx.DEVICE)
    S_exc_post.index_add_(0, pe_a2.post_idx, w_ab_48_init.abs() * (pe_a2.sign > 0.0).unsqueeze(1).to(torch.float32))
    norm_a2 = rtx.SoftEINormBank(pe_a2, N, alpha_norm=ALPHA_NORM_WAKE, dt=0.1, interval_ms=10.0, active_mask=[False] * 48)
    norm_a2.S_exc0 = S_exc_post
    norm_a2._has_exc0 = S_exc_post > 0.0

    sim2 = rtx.LIFSimulator(N, 48, W_r1_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), b2.DualPlasticEdgeSet(pe_g2, pe_a2), rtx.DEVICE, seed=342)
    apl2 = rv4.FullConnectomeGradedAPL(N, 48, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw, [WAKE_APL] * 48, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim2.reset_state(); apl2.reset(); plast_g2.reset_traces(); plast_a2.reset_traces()

    cd_c0, cd_c1 = list(range(0, 8)), list(range(8, 16))
    rev_c0 = list(range(16, 24)) + list(range(32, 40))
    rev_c1 = list(range(24, 32)) + list(range(40, 48))

    pi_p1, pp_p1 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, 48, [
        (ODOR_C_V783, slice(0, 16), 150.0), (odor_a, slice(16, 48), 150.0),
        (sugar_clean, cd_c0 + rev_c1, 100.0), (part["pam_g_top40"], cd_c0 + rev_c1, 150.0),
        (bitter_clean, cd_c1 + rev_c0, 100.0), (part["ppl1_g_strict"], cd_c1 + rev_c0, 150.0),
    ]), True)
    pi_p2, pp_p2 = sim2.configure_poisson_inputs(*b1b._make_lane_poisson(N, 48, [
        (ODOR_D_V783, slice(0, 16), 150.0), (odor_b, slice(16, 48), 150.0),
        (bitter_clean, cd_c0 + rev_c1, 100.0), (part["ppl1_g_strict"], cd_c0 + rev_c1, 150.0),
        (sugar_clean, cd_c1 + rev_c0, 100.0), (part["pam_g_top40"], cd_c1 + rev_c0, 150.0),
    ]), True)

    win_active_w2 = torch.zeros(48, dtype=torch.bool, device=rtx.DEVICE)

    def _run_w2_seg(pi, pp, ns: int, soff_in: int, desc: str) -> int:
        for s in rtx._tqdm(range(ns), desc=desc, leave=False):
            apl2.inject_into_g(sim2.g)
            sim2.g[dan_t, :] += I_TON
            spk = sim2.step(pi, pp)
            apl2.update(spk)
            plast_g2.update(spk)
            plast_a2.update(spk, plasticity_enabled=True)
            win_active_w2.logical_or_(plast_a2.last_active)
            sg = soff_in + s + 1
            norm_g2.apply(sg)
            if sg % norm_a2.interval_steps == 0:
                norm_a2.mask_norm[0].copy_(win_active_w2 & (plast_a2.etas.squeeze(0) > 0.0))
                norm_a2.apply(sg)
                win_active_w2.zero_()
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

    hza_b1, hzb_b1 = _run_ab_recall_batch(torch.cat([w_g_trained, w_g_48_post[:, 0:16]], dim=1), torch.cat([w_ab_intact, w_a_48_post[:, 0:16]], dim=1), seed=442, tag="S4_AB_01")
    hza_b2, hzb_b2 = _run_ab_recall_batch(w_g_48_post[:, 16:48], w_a_48_post[:, 16:48], seed=442, tag="S4_AB_23")
    pe_gcd = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32); pe_gcd.weights.copy_(torch.cat([w_g_trained, w_g_48_post[:, 0:16]], dim=1))
    pe_acd = rtx.PlasticEdgeSet(pa_pre, pa_post, pa_w0, 32); pe_acd.weights.copy_(torch.cat([w_ab_intact, w_a_48_post[:, 0:16]], dim=1))
    hzc_01, hzd_01 = a42b._run_recall_full_apl(
        N, 32, W_r1_intact, b2.DualPlasticEdgeSet(pe_gcd, pe_acd), fw, RECALL_APL,
        *b1b._make_lane_poisson(N, 32, [(ODOR_C_V783, slice(0, 32), 150.0)], forbidden=forbidden_sleep, tag="S4_RecC"),
        *b1b._make_lane_poisson(N, 32, [(ODOR_D_V783, slice(0, 32), 150.0)], forbidden=forbidden_sleep, tag="S4_RecD"),
        442, "S4_CD_01",
    )
    del pe_gcd, pe_acd, W_r1_intact
    torch.cuda.empty_cache()

    g42b_arms: dict[str, Any] = {}
    for an, ha, hb, hc, hd, wab_cur, wsl in [
        ("Consol_NoInterference", hza_b1[:, 0:16], hzb_b1[:, 0:16], hzc_01[:, 0:16], hzd_01[:, 0:16], w_ab_intact, None),
        ("Consol_Wake2_CD_Unlocked", hza_b1[:, 16:32], hzb_b1[:, 16:32], hzc_01[:, 16:32], hzd_01[:, 16:32], w_a_48_post[:, 0:16], slice(0, 16)),
        ("Consol_Wake2_AB_Rev_Unlocked", hza_b2[:, 0:16], hzb_b2[:, 0:16], None, None, w_a_48_post[:, 16:32], slice(16, 32)),
        ("NoSleep_Wake2_AB_Rev_Unlocked", hza_b2[:, 16:32], hzb_b2[:, 16:32], None, None, w_a_48_post[:, 32:48], slice(32, 48)),
    ]:
        v_ab = b2._compute_recall_valence(ha, hb, part["mbon_ab_pam"], part["mbon_ab_ppl1"], is_clone1_16_list)
        v_gab = b2._compute_recall_valence(ha, hb, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_16_list)
        mab_cur, _ = b2._compute_m_ab_weight(wab_cur.cpu().numpy(), pa_w0_np, pa_pre_np, pa_post_np, fw, part, odor_a, odor_b, is_clone1_16_list)
        entry: dict[str, Any] = {
            "m_ab_post_w2_mean": float(mab_cur.mean()), "m_ab_post_w2_sd": float(mab_cur.std(ddof=1)), "m_ab_post_w2_vals": mab_cur.tolist(),
            "m_ab_c0": float(mab_cur[:8].mean()), "m_ab_c1": float(mab_cur[8:].mean()),
            "wake2_dw_ab_mean": float(w2_dw_ab[wsl].mean()) if wsl is not None else 0.0,
            "wake2_pam_hz_mean": float(w2_pam_hz[wsl].mean()) if wsl is not None else 0.0,
            "wake2_ppl1_hz_mean": float(w2_ppl1_hz[wsl].mean()) if wsl is not None else 0.0,
            "wake2_ever_updated_count": int(w2_upd[wsl].sum()) if wsl is not None else 0,
            "ab_AB_dval_mean": float(v_ab["dval"].mean()), "ab_AB_dval_sd": float(v_ab["dval"].std(ddof=1)), "ab_AB_dval_vals": v_ab["dval"].tolist(),
            "ab_AB_dval_c0": float(v_ab["dval"][:8].mean()), "ab_AB_dval_c1": float(v_ab["dval"][8:].mean()),
            "ab_AB_drate_mean": float(v_ab["drate"].mean()), "ab_AB_drate_sd": float(v_ab["drate"].std(ddof=1)), "ab_AB_drate_vals": v_ab["drate"].tolist(),
            "gamma_AB_drate_mean": float(v_gab["drate"].mean()), "gamma_AB_drate_sd": float(v_gab["drate"].std(ddof=1)), "gamma_AB_drate_vals": v_gab["drate"].tolist(),
        }
        if hc is not None and hd is not None:
            v_gcd = b2._compute_recall_valence(hc, hd, part["mbon_g_pam"], part["mbon_g_ppl1_only"], is_clone1_16_list)
            entry["gamma_CD_drate_mean"] = float(v_gcd["drate"].mean())
            entry["gamma_CD_drate_sd"] = float(v_gcd["drate"].std(ddof=1))
            entry["gamma_CD_drate_vals"] = v_gcd["drate"].tolist()
        else:
            entry["gamma_CD_drate_mean"] = None; entry["gamma_CD_drate_sd"] = None; entry["gamma_CD_drate_vals"] = None
        g42b_arms[an] = entry

    a_ni, a_cd, a_rev, a_ns = (g42b_arms[k] for k in G42B_ARMS)
    c1_dv = a42b._compare_robust(a_cd["ab_AB_dval_vals"], a_ns["ab_AB_dval_vals"], is_clone1_16)
    c1_dr = a42b._compare_robust(a_cd["ab_AB_drate_vals"], a_ns["ab_AB_drate_vals"], is_clone1_16)
    c1_ok = bool(c1_dv["raw"]["delta"] > 0 and c1_dv["raw"]["p"] < 0.01 and abs(c1_dv["raw"]["d"]) >= 0.8 and c1_dr["raw"]["delta"] > 0 and c1_dr["raw"]["p"] < 0.01 and abs(c1_dr["raw"]["d"]) >= 0.8)
    c2_dr = a42b._compare_robust(a_cd["gamma_CD_drate_vals"], a_ni["gamma_CD_drate_vals"], is_clone1_16)
    c2_ok = bool(c2_dr["raw"]["delta"] > 0 and c2_dr["raw"]["p"] < 0.01 and abs(c2_dr["raw"]["d"]) >= 0.8)
    c3_dv = a42b._compare_robust(a_rev["ab_AB_dval_vals"], a_ns["ab_AB_dval_vals"], is_clone1_16)
    c3_dr = a42b._compare_robust(a_rev["ab_AB_drate_vals"], a_ns["ab_AB_drate_vals"], is_clone1_16)
    c3_ok = bool(c3_dv["raw"]["delta"] > 0 and c3_dv["raw"]["p"] < 0.01 and abs(c3_dv["raw"]["d"]) >= 0.8 and c3_dr["raw"]["delta"] > 0 and c3_dr["raw"]["p"] < 0.01 and abs(c3_dr["raw"]["d"]) >= 0.8)
    c4_dr = a42b._compare_robust(a_rev["gamma_AB_drate_vals"], a_ni["gamma_AB_drate_vals"], is_clone1_16)
    c4_ok = bool(c4_dr["raw"]["delta"] < 0 and c4_dr["raw"]["p"] < 0.01 and abs(c4_dr["raw"]["d"]) >= 0.8)
    g42b_pass = bool(c1_ok and c2_ok and c3_ok and c4_ok)
    g42_pass = bool(g42a_pass and g42b_pass)

    print("\n  [G_4_2b Unlocked Wake-2 Results — Fixed SoftEINormBank]")
    for an in G42B_ARMS:
        e = g42b_arms[an]
        cd_s = f"{e['gamma_CD_drate_mean']:+5.2f}" if e["gamma_CD_drate_mean"] is not None else "  n/a"
        print(f"    {an:30s} | M_ab={e['m_ab_post_w2_mean']:+.4f} (C0={e['m_ab_c0']:+.3f}/C1={e['m_ab_c1']:+.3f}) | ab_dVal={e['ab_AB_dval_mean']:+.4f} | ab_dr={e['ab_AB_drate_mean']:+6.2f} | g_AB={e['gamma_AB_drate_mean']:+6.2f} | g_CD={cd_s} | |Δw2|={e['wake2_dw_ab_mean']:.5f}")
    print(f"    1. CD retains α/β : dVal r={c1_dv['raw']['p']:.2e}(d={c1_dv['raw']['d']:+.2f})/c={c1_dv['cc']['p']:.2e}, drate r={c1_dr['raw']['p']:.2e}/c={c1_dr['cc']['p']:.2e} -> {'PASS' if c1_ok else 'FAIL'}")
    print(f"    2. CD learns γ(CD): drate Δ={c2_dr['raw']['delta']:+.2f} d={c2_dr['raw']['d']:+.2f} p={c2_dr['raw']['p']:.2e} -> {'PASS' if c2_ok else 'FAIL'}")
    print(f"    3. ABRev retains  : dVal r={c3_dv['raw']['p']:.2e}(d={c3_dv['raw']['d']:+.2f})/c={c3_dv['cc']['p']:.2e}, drate r={c3_dr['raw']['p']:.2e}/c={c3_dr['cc']['p']:.2e} -> {'PASS' if c3_ok else 'FAIL'}")
    print(f"    4. ABRev flips γ  : drate Δ={c4_dr['raw']['delta']:+.2f} d={c4_dr['raw']['d']:+.2f} p={c4_dr['raw']['p']:.2e} -> {'PASS' if c4_ok else 'FAIL'}")

    out = {
        "experiment": "exp_a4_02d_v783_dpm_minus1_consolidation",
        "gate": "G_4_2d_v783_dpm_minus1_softeinorm_fix",
        "connectome": "flywire_v783_dpm_neg",
        "fixes": [
            "DPM_minus1_4604_edges_cnt_arr_and_cnt_raw",
            "RT-H2_clean_20x20_ACh_GRNs",
            "RT-H3_FullConnectomeGradedAPL",
            "SoftEINormBank_post_sleep_Sexc0_alpha002_win_active",
            "Wake2_25x_timescale_sep",
        ],
        "params": {
            "dpm_sign": -1.0,
            "dpm_edges_flipped": int(m_dpm_arr.sum()),
            "dpm_syn_flipped": dpm_syn_flipped,
            "dpm_apl_edges_flipped": dpm_apl_edges,
            "g_ax": G_AX, "g_de": G_DE, "i_ton": I_TON,
            "wake_apl": WAKE_APL, "sleep_apl_grid": SLEEP_APL_GRID, "sleep_apl": SLEEP_APL, "recall_apl": RECALL_APL,
            "eta_ab_sleep": ETA_AB_SLEEP, "eta_ab_wake": ETA_AB_WAKE, "alpha_norm_wake": ALPHA_NORM_WAKE, "beta_rec": BETA_REC,
            "tau_e_ms": TAU_E_MS, "tau_fast_ms": TAU_FAST_MS, "tau_slow_ms": TAU_SLOW_MS,
            "pam_deadzone_hz": PAM_DEADZONE_HZ, "ppl1_deadzone_hz": PPL1_DEADZONE_HZ,
            "pam_span_hz": PAM_SPAN_HZ, "ppl1_span_hz": PPL1_SPAN_HZ,
            "settle_steps_per_odor": SETTLE_STEPS, "bout_steps": BOUT_STEPS, "wash_steps": 0, "abba_seq": ABBA_SEQ,
        },
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "stage1_wake1": stage1_info,
        "stage15_sleep_apl_probe": stage15_res,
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
        "gate_g_4_2": {"g42a_pass": bool(g42a_pass), "g42b_pass": g42b_pass, "overall_pass": g42_pass},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out, OUT_PNG)
    print(f"\n[G_4_2d VERDICT] G_4_2a={g42a_pass} | G_4_2b={g42b_pass} | OVERALL={g42_pass}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
