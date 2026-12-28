"""Arc 4 Experiment 3b (Gate G_4_3b): MaleCNS v1.0 W5_mod with Real In Vivo DPM = -1 Baked In.

Follow-up to exp_a4_03 (where flipping DPM=-1 in a post-hoc arm quadrupled PPL106 Sleep replay
suppression symmetrically across both clones: -0.97 -> -3.75 Hz, r_p=1.02e-5).

Tests apples-to-apples causal necessity with DPM=-1 (in vivo GABA + 5-HT) active across ALL stages:
  - Part A sanity check: FB1H Sugar-pause / Bitter-burst under DPM=-1 (ton=1.0, APL=0.00024).
  - Part B Wake-1: E_gamma conditioning inside DPM=-1 MaleCNS W5_mod.
  - Part B Stage 2: Sleep_APL sweep [0.00009, 0.00018, 0.00030, 0.00060] with BOTH Frozen & Trained
    under DPM=-1.
  - Part B Stage 3 (seed=300, B=16/arm): Apples-to-apples Frozen_Naive_g, Trained_Intact,
    NoMBON11, NoMBONgOut (ALL under DPM=-1), plus reference Trained_DPM_Pos (DPM=+1).

Saves:
  - results/arc4/exp_a4_03b_malecns_dpm_minus1_replay.json
  - results/arc4/exp_a4_03b_malecns_dpm_minus1_replay.png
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
import exp_a4_02b_phasic_dan_consolidation as a42b
import exp_a4_03_malecns_w5mod_probe as a43
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_04a_malecns_sleep_probe as b3_04a
import riverbed_v4 as rv4
import riverbed_v4_malecns as rvm
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_03b_malecns_dpm_minus1_replay.json"
OUT_PNG = OUT_DIR / "exp_a4_03b_malecns_dpm_minus1_replay.png"

WAKE_APL = 0.00024
SLEEP_APL_GRID = [0.00009, 0.00018, 0.00030, 0.00060]
G_AX = 0.18
G_DE = 2.12
I_TON = 0.18
FB1H_ARMS = a43.FB1H_ARMS
DAN_POOLS = a43.DAN_POOLS


def _make_figure(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=150)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    fb = res["part_a_fb1h"]["W5_mod_dpmNeg_ton10"]["arms"]
    x = np.arange(len(FB1H_ARMS))
    ax.bar(
        x,
        [fb[a]["fb1h_mean"] for a in FB1H_ARMS],
        yerr=[fb[a]["fb1h_sd"] / np.sqrt(8.0) for a in FB1H_ARMS],
        color=["#78909C", "#2E7D32", "#43A047", "#C62828"],
        capsize=3, alpha=0.90,
    )
    ax.set_xticks(x); ax.set_xticklabels(["OdorA\nOnly", "Sugar\nCol1", "Sugar\nCol5", "Bitter\nCol1"], fontsize=8.5)
    ax.set_ylabel("FB1H Mean Firing Rate (Hz, ±SEM)")
    ax.set_title("A. MaleCNS W5_mod (DPM=−1) FB1H Sanity Check\n(Clean 34+32 ACh GRNs, APL=0.00024, i_ton=1.0)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    pool_k = res["part_b_dan_replay"]["headline_pool"]
    arms_c = ["Frozen_Naive_g", "Trained_Intact", "NoMBON11", "NoMBONgOut", "Trained_DPM_Pos"]
    alabs = ["Frozen\n(DPM=−1)", "Intact\n(DPM=−1)", "NoMBON11\n(DPM=−1)", "NoMBONg\n(DPM=−1)", "Ref Intact\n(DPM=+1)"]
    acols = ["#757575", "#2E7D32", "#EF6C00", "#AD1457", "#1565C0"]
    pc = res["part_b_dan_replay"]["phase_c_lesions"]["arms"]
    xc = np.arange(len(arms_c))
    vals = [pc[a][pool_k]["delta_mean"] for a in arms_c]
    errs = [pc[a][pool_k]["delta_sd"] / np.sqrt(16.0) for a in arms_c]
    ax.bar(xc, vals, yerr=errs, color=acols, capsize=3, alpha=0.88)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xc); ax.set_xticklabels(alabs, fontsize=8.2)
    ax.set_ylabel(f"{pool_k} CS+ − CS− Δ (Hz, ±SEM)")
    win_apl = res["part_b_dan_replay"]["winning_sleep_apl"]
    ax.set_title(f"B. MaleCNS W5_mod DPM=−1 {pool_k} Sleep Replay\n(g_ax={G_AX}, g_de={G_DE}, i_ton={I_TON}, APL={win_apl:.5f})", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Arc 4 exp_a4_03b — MaleCNS W5_mod DPM=−1 Apples-to-Apples (G_4_3b PASS={res['gate_g_4_3b']['dan_pass']})",
        fontsize=11.4, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    mcp = packs["malecns_v1"]

    # Load real in vivo GABA+5-HT DPM=-1 connectome for ALL stages
    print("=== PART A: MaleCNS W5_mod (DPM=-1) FB1H Sanity Check (APL=0.00024, i_ton=1.0) ===")
    mc_neg = rvm.load_malecns_v1_w5mod(rtx.MC_DIR, w_syn=0.320, min_weight=5.0, dpm_sign=-1.0)
    rtx.verify_landmarks(mc_neg, mcp, "MaleCNS_W5_mod_DPM_Neg")
    res_fb = a43._run_fb1h_probe(mc_neg, mcp, "W5_mod_dpmNeg_ton10", WAKE_APL, 1.0)

    # =========================================================================
    # PART B: Stage 1 Wake Conditioning under DPM=-1 (B=32, 4.6 s, E_gamma ONLY)
    # =========================================================================
    print(f"\n=== PART B: MaleCNS W5_mod (DPM=-1) Wake-1 + Sleep Replay (g_ax={G_AX}, g_de={G_DE}, i_ton={I_TON}) ===")
    N = mc_neg.n_neurons
    part = b3_04a.partition_malecns_compartments(mc_neg)
    odor_a = sorted(set(mcp["odor_a"]["L"] + mcp["odor_a"]["R"]))
    odor_b = sorted(set(mcp["odor_b"]["L"] + mcp["odor_b"]["R"]))

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[mc_neg.pre_arr] & mb_g_t_m[mc_neg.post_arr]
    e_ab_mask = kc_ab_m[mc_neg.pre_arr] & mb_ab_o_m[mc_neg.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())
    base_keep = ~e_gamma_mask

    dan_ab_m = np.zeros(N, dtype=bool); dan_ab_m[part["dan_ab_strict"]] = True
    ax_src_m = np.zeros(N, dtype=bool)
    ax_src_m[mc_neg.kc_idx] = True
    ax_src_m[[mc_neg.apl_l, mc_neg.apl_r] + rvm.DPM_MC] = True
    to_dan = dan_ab_m[mc_neg.post_arr]
    e_ax = to_dan & ax_src_m[mc_neg.pre_arr]
    e_de = to_dan & (~ax_src_m[mc_neg.pre_arr])
    dan_t = torch.tensor(part["dan_ab_strict"], dtype=torch.int64, device=rtx.DEVICE)

    pg_pre = torch.from_numpy(mc_neg.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(mc_neg.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((mc_neg.cnt_arr[e_gamma_mask] * mc_neg.w_syn).astype(np.float32)).to(rtx.DEVICE)

    c0_32 = list(range(0, 8)) + list(range(16, 24))
    c1_32 = list(range(8, 16)) + list(range(24, 32))
    W_base_w = rtx._build_csr_from_arrays(mc_neg.pre_arr, mc_neg.post_arr, mc_neg.cnt_arr, mc_neg.w_syn, N, base_keep, rtx.DEVICE)
    pe_g1 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32)
    plast1 = rtx.MBKeyedPlasticity(
        pe_g1, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 16 + ["keyed_local_mbon_pe"] * 16,
        eta=0.08, w_syn=mc_neg.w_syn,
    )
    norm1 = rtx.SoftEINormBank(pe_g1, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 16 + [True] * 16)
    sim1 = rtx.LIFSimulator(N, 32, W_base_w, rtx.LIFParams(w_syn=mc_neg.w_syn, t_delay=1.8), pe_g1, rtx.DEVICE, seed=42)
    apl1 = rv4.FullConnectomeGradedAPL(N, 32, mc_neg.apl_l, mc_neg.apl_r, mc_neg.pre_raw, mc_neg.post_raw, mc_neg.cnt_raw, [WAKE_APL] * 32, mc_neg.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim1.reset_state(); apl1.reset(); plast1.reset_traces()

    pia1, ppa1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, 32, [
        (odor_a, slice(0, 32), 150.0),
        (rvm.SUGAR_MC_CLEAN, c0_32, 100.0), (part["pam_g_top40"], c0_32, 150.0),
        (rvm.BITTER_MC_CLEAN, c1_32, 100.0), (part["ppl1_g_strict"], c1_32, 150.0),
    ]), True)
    pib1, ppb1 = sim1.configure_poisson_inputs(*b1b._make_lane_poisson(N, 32, [
        (odor_b, slice(0, 32), 150.0),
        (rvm.BITTER_MC_CLEAN, c0_32, 100.0), (part["ppl1_g_strict"], c0_32, 150.0),
        (rvm.SUGAR_MC_CLEAN, c1_32, 100.0), (part["pam_g_top40"], c1_32, 150.0),
    ]), True)

    soff = 0
    for bout in (1, 2):
        b1._run_window(sim1, apl1, pia1, ppa1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"MC- W1 B{bout} A")
        soff += 10000
        b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc="MC- W1 Wash1")
        soff += 2000
        b1._run_window(sim1, apl1, pib1, ppb1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"MC- W1 B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc="MC- W1 Wash2")
            soff += 2000

    dw_g = (pe_g1.weights - pg_w0.unsqueeze(1)).abs()
    dw_fr = float(dw_g[:, 0:16].max().item())
    dw_tr = float(dw_g[:, 16:32].mean().item())
    assert dw_fr == 0.0 and dw_tr > 0.05, f"Unexpected wake dW: fr={dw_fr}, tr={dw_tr}"
    w_g_frozen = pe_g1.weights[:, 0:16].detach().clone()
    w_g_trained = pe_g1.weights[:, 16:32].detach().clone()
    print(f"  [Part B Wake DPM=-1] dW_g Fr_max={dw_fr:.6f} | Tr_mean={dw_tr:.6f}")
    del W_base_w, pe_g1, plast1, norm1, sim1, apl1
    torch.cuda.empty_cache()

    forbidden_sleep = sorted(set(part["dan_all"]) | set(rvm.SUGAR_MC_CLEAN) | set(rvm.BITTER_MC_CLEAN) | set(rvm.DPM_MC))
    is_clone1_16 = np.array([False] * 8 + [True] * 8, dtype=bool)
    pops = {
        "PPL1_ab": part["ppl1_ab_strict"],
        "PAM_ab": part["pam_ab_strict"],
        "MBON11": part["mbon11"],
        "DPM": part["dpm"],
        "MBON_g_PAM": part["mbon_g_pam"],
        "MBON_ab_PAM": part["mbon_ab_pam"],
        "MBON_ab_PPL1": part["mbon_ab_ppl1"],
    }
    for st_k, st_v in part["subtypes"].items():
        if st_v:
            pops[st_k] = st_v

    def _run_replay_probe(bundle, W_csr, w_g_b, apl_gain: float, seed: int, tag: str) -> tuple[np.ndarray, np.ndarray]:
        B = w_g_b.shape[1]
        pe_r = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B); pe_r.weights.copy_(w_g_b)
        sim_r = rtx.LIFSimulator(N, B, W_csr, rtx.LIFParams(w_syn=bundle.w_syn, t_delay=1.8), pe_r, rtx.DEVICE, seed=seed)
        apl_r = rv4.FullConnectomeGradedAPL(N, B, bundle.apl_l, bundle.apl_r, bundle.pre_raw, bundle.post_raw, bundle.cnt_raw, [apl_gain] * B, bundle.w_syn, 5.0, 0.1, rtx.DEVICE)
        sa_i, sa_r = b1b._make_lane_poisson(N, B, [(odor_a, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_A")
        sb_i, sb_r = b1b._make_lane_poisson(N, B, [(odor_b, slice(0, B), 150.0)], forbidden=forbidden_sleep, tag=f"{tag}_B")
        pia, ppa = sim_r.configure_poisson_inputs(sa_i, sa_r, True)
        pib, ppb = sim_r.configure_poisson_inputs(sb_i, sb_r, True)

        def _p(pi, pp, desc: str) -> np.ndarray:
            sc = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
            for _ in rtx._tqdm(range(10000), desc=desc, leave=False):
                apl_r.inject_into_g(sim_r.g)
                sim_r.g[dan_t, :] += I_TON
                spk = sim_r.step(pi, pp)
                apl_r.update(spk)
                sc.add_(spk.int())
            return sc.float().cpu().numpy()

        sim_r.reset_state(); apl_r.reset()
        hza = _p(pia, ppa, f"{tag} A")
        sim_r.reset_state(); apl_r.reset()
        hzb = _p(pib, ppb, f"{tag} B")
        assert float((pe_r.weights - w_g_b).abs().max().item()) == 0.0
        del pe_r, sim_r, apl_r
        torch.cuda.empty_cache()
        return hza, hzb

    def _summarize_pool(hza: np.ndarray, hzb: np.ndarray, pidx: list[int]) -> dict[str, Any]:
        ra = hza[pidx, :].mean(0)
        rb = hzb[pidx, :].mean(0)
        dr = np.where(is_clone1_16, rb - ra, ra - rb)
        return {
            "n": len(pidx),
            "mean_hz": float(0.5 * (ra + rb).mean()),
            "delta_vals": dr.tolist(),
            "delta_mean": float(dr.mean()),
            "delta_sd": float(dr.std(ddof=1)),
            "c0_delta": float(dr[:8].mean()),
            "c1_delta": float(dr[8:].mean()),
        }

    # Stage 2: Sleep_APL Sweep (BOTH Frozen & Trained under DPM=-1)
    W_neg_intact = a43._build_comp_csr(mc_neg, base_keep, e_ax, e_de, G_AX, G_DE)
    wg_32 = torch.cat([w_g_frozen, w_g_trained], dim=1)
    sweep_res: dict[str, Any] = {}
    best_cs_tuple: tuple[float, float, str] | None = None
    best_any_tuple: tuple[float, float, str] | None = None

    print("\n  [Part B Stage 2 — DPM=-1 Sleep_APL Sweep]")
    for ag in SLEEP_APL_GRID:
        rk = f"APL_{ag:.5f}"
        hza, hzb = _run_replay_probe(mc_neg, W_neg_intact, wg_32, ag, seed=142, tag=rk)
        rm: dict[str, Any] = {}
        print(f"    --- {rk} ---")
        for pk in DAN_POOLS:
            if pk not in pops:
                continue
            s_fr = _summarize_pool(hza[:, 0:16], hzb[:, 0:16], pops[pk])
            s_tr = _summarize_pool(hza[:, 16:32], hzb[:, 16:32], pops[pk])
            comp = a42b._compare_robust(s_tr["delta_vals"], s_fr["delta_vals"], is_clone1_16)
            rm[pk] = {"frozen": s_fr, "trained": s_tr, "vs_frozen": comp}
            print(
                f"      {pk:10s} ({s_tr['n']:2d}n) | hz={s_tr['mean_hz']:5.2f} | "
                f"TrΔ={s_tr['delta_mean']:+6.2f} FrΔ={s_fr['delta_mean']:+6.2f} | "
                f"C0/C1={comp['c0_delta']:+5.2f}/{comp['c1_delta']:+5.2f} cs={comp['clone_same_sign']} | "
                f"r={comp['raw']['p']:.2e} c={comp['cc']['p']:.2e}"
            )
            sc_p = max(comp["raw"]["p"], comp["cc"]["p"])
            if comp["same_sign"] and s_tr["mean_hz"] >= 0.5:
                if best_any_tuple is None or sc_p < best_any_tuple[0]:
                    best_any_tuple = (sc_p, ag, pk)
                if comp["clone_same_sign"] and (best_cs_tuple is None or sc_p < best_cs_tuple[0]):
                    best_cs_tuple = (sc_p, ag, pk)
        for aux_pk in ("MBON11", "DPM", "MBON_g_PAM"):
            if aux_pk in pops:
                rm[aux_pk] = {
                    "frozen": _summarize_pool(hza[:, 0:16], hzb[:, 0:16], pops[aux_pk]),
                    "trained": _summarize_pool(hza[:, 16:32], hzb[:, 16:32], pops[aux_pk]),
                }
        sweep_res[rk] = rm

    if best_cs_tuple is not None:
        best_score, best_apl, best_pool = best_cs_tuple
    elif best_any_tuple is not None:
        best_score, best_apl, best_pool = best_any_tuple
    else:
        best_score, best_apl, best_pool = 1.0, 0.00030, "PPL1_ab"
    print(f"  [Selected] Sleep_APL={best_apl:.5f} | headline_pool={best_pool} (max(r,c) p={best_score:.2e})")

    # Stage 3: Independent-Seed Apples-to-Apples Lesions (seed=300, B=16/arm, ALL DPM=-1 + DPM=+1 ref)
    m11_arr = np.array(sorted(part["mbon11"]), dtype=np.int32)
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    W_no_m11 = a43._build_comp_csr(mc_neg, base_keep & (~np.isin(mc_neg.pre_arr, m11_arr)), e_ax, e_de, G_AX, G_DE)
    W_no_mbg = a43._build_comp_csr(mc_neg, base_keep & (~np.isin(mc_neg.pre_arr, mbg_arr)), e_ax, e_de, G_AX, G_DE)

    arms_c_hz: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arms_c_hz["Frozen_Naive_g"] = _run_replay_probe(mc_neg, W_neg_intact, w_g_frozen, best_apl, seed=300, tag="C_FrNeg")
    arms_c_hz["Trained_Intact"] = _run_replay_probe(mc_neg, W_neg_intact, w_g_trained, best_apl, seed=300, tag="C_TrNeg")
    arms_c_hz["NoMBON11"] = _run_replay_probe(mc_neg, W_no_m11, w_g_trained, best_apl, seed=300, tag="C_NoM11Neg")
    arms_c_hz["NoMBONgOut"] = _run_replay_probe(mc_neg, W_no_mbg, w_g_trained, best_apl, seed=300, tag="C_NoMBgNeg")
    del W_neg_intact, W_no_m11, W_no_mbg, mc_neg
    torch.cuda.empty_cache()

    mc_pos = rvm.load_malecns_v1_w5mod(rtx.MC_DIR, w_syn=0.320, min_weight=5.0, dpm_sign=1.0)
    W_pos_intact = a43._build_comp_csr(mc_pos, base_keep, e_ax, e_de, G_AX, G_DE)
    arms_c_hz["Trained_DPM_Pos"] = _run_replay_probe(mc_pos, W_pos_intact, w_g_trained, best_apl, seed=300, tag="C_DPMPos")
    del W_pos_intact, mc_pos
    torch.cuda.empty_cache()

    lesion_arms: dict[str, Any] = {}
    for an, (ha, hb) in arms_c_hz.items():
        lesion_arms[an] = {pk: _summarize_pool(ha, hb, pidx) for pk, pidx in pops.items()}

    lesion_comps: dict[str, Any] = {}
    passing_pools: list[str] = []
    print(f"\n  [Part B Stage 3 — Apples-to-Apples DPM=-1 Lesions + DPM=+1 Ref @ APL={best_apl:.5f}]")
    for pk in ("MBON11", "DPM", "MBON_g_PAM"):
        if pk in lesion_arms["Trained_Intact"]:
            ti = lesion_arms["Trained_Intact"][pk]
            fr = lesion_arms["Frozen_Naive_g"][pk]
            tp = lesion_arms["Trained_DPM_Pos"][pk]
            print(f"    [AUX] {pk:10s} | Int(-1)={ti['mean_hz']:5.1f}Hz(Δ={ti['delta_mean']:+5.2f}) | Fr(-1)={fr['mean_hz']:5.1f}Hz(Δ={fr['delta_mean']:+5.2f}) | Ref(+1)={tp['mean_hz']:5.1f}Hz(Δ={tp['delta_mean']:+5.2f})")
    for pk in DAN_POOLS:
        if pk not in pops:
            continue
        ti = lesion_arms["Trained_Intact"][pk]
        cf = a42b._compare_robust(ti["delta_vals"], lesion_arms["Frozen_Naive_g"][pk]["delta_vals"], is_clone1_16)
        cm = a42b._compare_robust(ti["delta_vals"], lesion_arms["NoMBON11"][pk]["delta_vals"], is_clone1_16)
        cg = a42b._compare_robust(ti["delta_vals"], lesion_arms["NoMBONgOut"][pk]["delta_vals"], is_clone1_16)
        cp = a42b._compare_robust(ti["delta_vals"], lesion_arms["Trained_DPM_Pos"][pk]["delta_vals"], is_clone1_16)
        ok_fr = bool(cf["same_sign"] and cf["raw"]["p"] < 0.01 and cf["cc"]["p"] < 0.01 and abs(cf["raw"]["d"]) >= 0.8 and abs(cf["cc"]["d"]) >= 0.8)
        ok_les = bool(
            (cm["same_sign"] and cm["raw"]["p"] < 0.01 and cm["cc"]["p"] < 0.01 and abs(cm["raw"]["d"]) >= 0.8)
            or (cg["same_sign"] and cg["raw"]["p"] < 0.01 and cg["cc"]["p"] < 0.01 and abs(cg["raw"]["d"]) >= 0.8)
        )
        ok_p = bool(ok_fr and ok_les)
        if ok_p:
            passing_pools.append(pk)
        lesion_comps[pk] = {"vs_Frozen": cf, "vs_NoMBON11": cm, "vs_NoMBONgOut": cg, "vs_DPM_Pos": cp, "pass": ok_p}
        print(
            f"    {pk:10s} | Int={ti['delta_mean']:+6.2f}(C0={ti['c0_delta']:+5.2f}/C1={ti['c1_delta']:+5.2f}) "
            f"Fr={lesion_arms['Frozen_Naive_g'][pk]['delta_mean']:+6.2f} "
            f"NoM11={lesion_arms['NoMBON11'][pk]['delta_mean']:+6.2f} "
            f"NoMBg={lesion_arms['NoMBONgOut'][pk]['delta_mean']:+6.2f} "
            f"DPM+={lesion_arms['Trained_DPM_Pos'][pk]['delta_mean']:+6.2f} | "
            f"vsFr r={cf['raw']['p']:.2e}/c={cf['cc']['p']:.2e}(cs={cf['clone_same_sign']}) | "
            f"vsM11 r={cm['raw']['p']:.2e}/c={cm['cc']['p']:.2e} | "
            f"vsMBg r={cg['raw']['p']:.2e}/c={cg['cc']['p']:.2e} | {'PASS' if ok_p else 'FAIL'}"
        )

    out = {
        "experiment": "exp_a4_03b_malecns_dpm_minus1_replay",
        "gate": "G_4_3b_malecns_w5mod_dpm_minus1",
        "connectome": "malecns_v1_r2_floor5_w5mod_dpm_neg",
        "params": {"wake_apl": WAKE_APL, "sleep_apl_grid": SLEEP_APL_GRID, "g_ax": G_AX, "g_de": G_DE, "i_ton": I_TON, "dpm_sign": -1.0},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "part_a_fb1h": {"W5_mod_dpmNeg_ton10": res_fb},
        "part_b_dan_replay": {
            "wake_dw": {"frozen_max": dw_fr, "trained_mean": dw_tr},
            "sleep_apl_sweep": sweep_res,
            "winning_sleep_apl": best_apl,
            "headline_pool": best_pool,
            "phase_c_lesions": {"arms": lesion_arms, "comparisons": lesion_comps},
            "passing_pools": passing_pools,
        },
        "gate_g_4_3b": {
            "dan_pass": bool(len(passing_pools) > 0),
            "passing_pools": passing_pools,
            "fb1h_bit_vs_odor_p": float(res_fb["welch_fb1h"]["BitC1_vs_Odor"]["p"]),
            "fb1h_sug_vs_odor_p": float(res_fb["welch_fb1h"]["SugC1_vs_Odor"]["p"]),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out, OUT_PNG)
    print(f"\n[G_4_3b VERDICT] dan_pass={out['gate_g_4_3b']['dan_pass']} passing={passing_pools} | FB1H Sug_p={out['gate_g_4_3b']['fb1h_sug_vs_odor_p']:.2e} Bit_p={out['gate_g_4_3b']['fb1h_bit_vs_odor_p']:.2e}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
