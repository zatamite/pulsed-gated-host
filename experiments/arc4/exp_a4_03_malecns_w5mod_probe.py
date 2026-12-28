"""Arc 4 Experiment 3 (Gate G_4_3): MaleCNS v1.0 r2_floor5 W5_mod Cross-Sex Replication.

Tests BOTH cross-sex questions on the independent male connectome using Mac Jobs 22 & 24:
  - Part A: W5 vs W5_mod FB1H Sugar-pause / Bitter-burst probe (clean 34+32 ACh GRNs,
    FullConnectomeGradedAPL at Wake_APL=0.00024, uniform fb1h_i_ton sweep if base < 15 Hz).
  - Part B: MaleCNS W5_mod compartmental DAN_ab offline sleep-replay probe (G_4_1 cross-sex
    replication at g_ax=0.18, g_de=2.12, i_ton=0.18, Sleep_APL sweep [5e-5, 9e-5, 3e-4]),
    followed by independent-seed causal lesions + DPM=-1 biophysical sensitivity arm.

Strictly Zero-Bypass (@torch.no_grad() everywhere):
  - ZERO backprop, zero autograd, zero direct FB1H/FC2AB Poisson in Part A.
  - ZERO taste GRNs, zero external PAM/PPL1/DPM Poisson during Part B Sleep replay.
  - Reports raw, clone-centered, C0/C1 splits, and max_loo_p on every comparison.

Saves:
  - results/arc4/exp_a4_03_malecns_w5mod_probe.json
  - results/arc4/exp_a4_03_malecns_w5mod_probe.png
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
import exp_a3_11_fb1h_pause_burst_clean_cross_sex as a311
import exp_a4_01_compartmental_dan_probe as a41
import exp_a4_02b_phasic_dan_consolidation as a42b
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import exp_b3_04a_malecns_sleep_probe as b3_04a
import riverbed_v4 as rv4
import riverbed_v4_malecns as rvm
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_03_malecns_w5mod_probe.json"
OUT_PNG = OUT_DIR / "exp_a4_03_malecns_w5mod_probe.png"

WAKE_APL = 0.00024
SLEEP_APL_GRID = [0.00005, 0.00009, 0.0003]
G_AX = 0.18
G_DE = 2.12
I_TON = 0.18
FB1H_ARMS = ["OdorA_Only", "Sugar_Write_Col1", "Sugar_Write_Col5", "Bitter_Write_Col1"]
DAN_POOLS = ["PPL1_ab", "PPL106", "PPL105", "PAM_ab", "PAM10", "PAM11", "PAM04", "PAM09"]


def _build_comp_csr(bundle, keep_mask: np.ndarray, e_ax: np.ndarray, e_de: np.ndarray, g_ax: float, g_de: float):
    cnt_mod = bundle.cnt_arr.copy()
    if g_ax != 1.0:
        cnt_mod[e_ax] *= float(g_ax)
    if g_de != 1.0:
        cnt_mod[e_de] *= float(g_de)
    return rtx._build_csr_from_arrays(bundle.pre_arr, bundle.post_arr, cnt_mod, bundle.w_syn, bundle.n_neurons, keep_mask, rtx.DEVICE)


def _run_fb1h_probe(mc, mcp, label: str, apl_gain: float, fb1h_i_ton: float) -> dict[str, Any]:
    N, B, n_arm = mc.n_neurons, 32, 8
    mc_10c = mcp["m10c"]
    fb1h = mc_10c["fb1h"]["L"] + mc_10c["fb1h"]["R"]
    fb4m = [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "FB4M"]
    fb5h = [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "FB5H"]
    epg_cols = rtx.get_verified_malecns_epg_cols(mcp)
    hdb_cols = {int(k): v for k, v in mc_10c["hdeltab_cols"].items()}
    pfnd_cols = {int(k): v for k, v in mc_10c["pfnd_cols_pb"].items()}
    hdab_cols = {c: list(mcp["hdeltaj_cols"][str(c)]) + list(mcp["hdelta_hcg_cols"][str(c)]) for c in range(8)}
    fc2ab_cols = {c: list(mc_10c["fc2a_cols"][str(c)]) + list(mc_10c["fc2b_cols"][str(c)]) for c in range(8)}
    all_hd = sorted(set(i for v in hdab_cols.values() for i in v))
    all_fc = sorted(set(i for v in fc2ab_cols.values() for i in v))

    W_csr = rtx._build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N, np.ones(mc.pre_arr.shape[0], dtype=bool), rtx.DEVICE)
    p_w = torch.zeros((N, B), dtype=torch.float32, device=rtx.DEVICE)
    for i in (mcp["odor_a"]["L"] + mcp["odor_a"]["R"]):
        p_w[i, :] = 150.0
    for i in (mcp["vpn_vis_balanced_lr"]["L"] + mcp["vpn_vis_balanced_lr"]["R"]):
        p_w[i, :] = 100.0
    for i in (a311.IBSPSP_L_MC + a311.IBSPSP_R_MC):
        p_w[i, :] = 120.0
    for ai, col_t in enumerate([1, 1, 5, 1]):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        ang = col_t * 45.0
        for c in range(8):
            for i in epg_cols.get(c, []):
                p_w[i, sl] = rtx._cos_bump(c, ang, 140.0, 2.0)
            for i in pfnd_cols.get(c, []):
                p_w[i, sl] = rtx._cos_bump(c, ang, 160.0, 0.0)
            for i in hdb_cols.get(c, []):
                p_w[i, sl] = rtx._cos_bump(c, ang, 300.0, 0.0)
    for i in rvm.SUGAR_MC_CLEAN:
        p_w[i, 8:24] = 100.0
    for i in mc.pam_dan_top40:
        p_w[i, 8:24] = 150.0
    for i in rvm.BITTER_MC_CLEAN:
        p_w[i, 24:32] = 100.0
    for i in mc.ppl1_dan_idx:
        p_w[i, 24:32] = 150.0

    forbidden = sorted(set(fb1h + fb4m + fb5h + all_fc))
    assert float(p_w[torch.tensor(forbidden, device=rtx.DEVICE)].abs().sum().item()) == 0.0
    act_w = (p_w.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)

    sim = rtx.LIFSimulator(N, B, W_csr, rtx.LIFParams(w_syn=mc.w_syn, t_delay=1.8), None, rtx.DEVICE, seed=42)
    apl = rv4.FullConnectomeGradedAPL(N, B, mc.apl_l, mc.apl_r, mc.pre_raw, mc.post_raw, mc.cnt_raw, [apl_gain] * B, mc.w_syn, 5.0, 0.1, rtx.DEVICE)
    sim.reset_state(); apl.reset()
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_w[act_w].contiguous(), True)
    fb_t = torch.tensor(fb1h, dtype=torch.int64, device=rtx.DEVICE)
    sc = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    with torch.no_grad():
        for _ in rtx._tqdm(range(10000), desc=f"A {label}", leave=False):
            apl.inject_into_g(sim.g)
            if fb1h_i_ton != 0.0:
                sim.g[fb_t, :] += fb1h_i_ton
            spk = sim.step(pi_w, pp_w)
            apl.update(spk)
            sc.add_(spk.int())
    hz = sc.float().cpu().numpy()
    del W_csr, sim, apl
    torch.cuda.empty_cache()

    arms: dict[str, Any] = {}
    print(f"\n  [Part A — {label}] APL={apl_gain} fb1h_i_ton={fb1h_i_ton:.2f}")
    for ai, nm in enumerate(FB1H_ARMS):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        fb_v = hz[fb1h, sl].mean(0)
        arms[nm] = {
            "fb1h_vals": fb_v.tolist(),
            "fb1h_mean": float(fb_v.mean()), "fb1h_sd": float(fb_v.std(ddof=1)),
            "fb4m_mean": float(hz[fb4m, sl].mean()) if fb4m else 0.0,
            "fb5h_mean": float(hz[fb5h, sl].mean()) if fb5h else 0.0,
            "fc2ab_mean": float(hz[all_fc, sl].mean()),
            "hdelta_ab_mean": float(hz[all_hd, sl].mean()),
        }
        print(f"    {nm:18s} | FB1H={fb_v.mean():6.2f}±{fb_v.std(ddof=1):5.2f} | FB4M={arms[nm]['fb4m_mean']:5.2f} | FB5H={arms[nm]['fb5h_mean']:5.2f} | FC2={arms[nm]['fc2ab_mean']:5.2f} | hD={arms[nm]['hdelta_ab_mean']:5.2f}")

    tests = {}
    for tname, a_k, b_k in [
        ("SugC1_vs_Odor", "Sugar_Write_Col1", "OdorA_Only"),
        ("SugC5_vs_Odor", "Sugar_Write_Col5", "OdorA_Only"),
        ("BitC1_vs_Odor", "Bitter_Write_Col1", "OdorA_Only"),
        ("BitC1_vs_SugC1", "Bitter_Write_Col1", "Sugar_Write_Col1"),
    ]:
        w = rtx._welch_d(arms[a_k]["fb1h_vals"], arms[b_k]["fb1h_vals"])
        w["max_loo_p"] = rv4.max_loo_p(arms[a_k]["fb1h_vals"], arms[b_k]["fb1h_vals"])
        tests[tname] = w
        print(f"    {tname:16s}: Δ={w['delta']:+6.2f} Hz d={w['d']:+5.2f} p={w['p']:.2e} loo={w['max_loo_p']:.2e}")
    return {"label": label, "apl_gain": apl_gain, "fb1h_i_ton": fb1h_i_ton, "arms": arms, "welch_fb1h": tests}


def _make_figure(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel A: W5 vs W5_mod FB1H response
    ax = axes[0]
    w5 = res["part_a_fb1h"]["W5_legacy"]["arms"]
    best_mod_k = res["part_a_fb1h"]["best_w5mod_key"]
    wm = res["part_a_fb1h"][best_mod_k]["arms"]
    x = np.arange(len(FB1H_ARMS))
    bw = 0.36
    ax.bar(x - bw / 2, [w5[a]["fb1h_mean"] for a in FB1H_ARMS], bw, yerr=[w5[a]["fb1h_sd"] / np.sqrt(8) for a in FB1H_ARMS], color="#78909C", capsize=2.5, label="W5 legacy")
    ax.bar(x + bw / 2, [wm[a]["fb1h_mean"] for a in FB1H_ARMS], bw, yerr=[wm[a]["fb1h_sd"] / np.sqrt(8) for a in FB1H_ARMS], color="#1565C0", capsize=2.5, label=best_mod_k)
    ax.set_xticks(x); ax.set_xticklabels(["OdorA\nOnly", "Sugar\nCol1", "Sugar\nCol5", "Bitter\nCol1"], fontsize=8.5)
    ax.set_ylabel("FB1H Mean Firing Rate (Hz, ±SEM)")
    ax.set_title("A. MaleCNS W5 vs W5_mod FB1H Probe\n(Clean 34+32 ACh GRNs, Full APL=0.00024)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Part B Phase C Causal Lesions + DPM=-1 on best DAN_ab pool
    ax = axes[1]
    pool_k = res["part_b_dan_replay"]["headline_pool"]
    arms_c = ["Frozen_Naive_g", "Trained_Intact", "NoMBON11", "NoMBONgOut", "Trained_DPM_Inhib"]
    alabs = ["Frozen\nNaive γ", "Intact\n(DPM=+1)", "NoMBON11", "NoMBONg\nOut", "DPM=-1\n(Inhib)"]
    acols = ["#757575", "#2E7D32", "#EF6C00", "#AD1457", "#6A1B9A"]
    pc = res["part_b_dan_replay"]["phase_c_lesions"]["arms"]
    xc = np.arange(len(arms_c))
    vals = [pc[a][pool_k]["delta_mean"] for a in arms_c]
    errs = [pc[a][pool_k]["delta_sd"] / np.sqrt(16.0) for a in arms_c]
    ax.bar(xc, vals, yerr=errs, color=acols, capsize=3, alpha=0.88)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(xc); ax.set_xticklabels(alabs, fontsize=8.2)
    ax.set_ylabel(f"{pool_k} CS+ − CS− Δ (Hz, ±SEM)")
    win_apl = res["part_b_dan_replay"]["winning_sleep_apl"]
    ax.set_title(f"B. MaleCNS W5_mod {pool_k} Sleep Replay\n(g_ax={G_AX}, g_de={G_DE}, i_ton={I_TON}, APL={win_apl:.5f})", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Arc 4 exp_a4_03 — MaleCNS v1.0 W5_mod Cross-Sex Probe (G_4_3 DAN PASS={res['gate_g_4_3']['dan_pass']})",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    mcp = packs["malecns_v1"]

    # =========================================================================
    # PART A: W5 vs W5_mod FB1H Sugar-Pause / Bitter-Burst Probe
    # =========================================================================
    print("=== PART A: MaleCNS W5 vs W5_mod FB1H Probe (Clean 34+32 ACh GRNs, Full APL=0.00024) ===")
    mc_w5 = rtx.load_malecns_v1_r2_floor5(rtx.MC_DIR, w_syn=0.320, min_weight=5.0)
    rtx.verify_landmarks(mc_w5, mcp, "MaleCNS_W5")
    res_w5 = _run_fb1h_probe(mc_w5, mcp, "W5_legacy", WAKE_APL, 0.0)
    del mc_w5
    torch.cuda.empty_cache()

    mc_mod = rvm.load_malecns_v1_w5mod(rtx.MC_DIR, w_syn=0.320, min_weight=5.0, dpm_sign=1.0)
    rtx.verify_landmarks(mc_mod, mcp, "MaleCNS_W5_mod")
    part_a_res: dict[str, Any] = {"W5_legacy": res_w5}
    res_m0 = _run_fb1h_probe(mc_mod, mcp, "W5_mod_ton0", WAKE_APL, 0.0)
    part_a_res["W5_mod_ton0"] = res_m0
    best_mod_key = "W5_mod_ton0"

    if res_m0["arms"]["OdorA_Only"]["fb1h_mean"] < 15.0:
        print("  [Part A] W5_mod FB1H baseline < 15 Hz — running uniform fb1h_i_ton sweep [0.25, 0.50, 1.00]")
        best_p = min(res_m0["welch_fb1h"]["SugC1_vs_Odor"]["p"], res_m0["welch_fb1h"]["BitC1_vs_Odor"]["p"])
        for ton in [0.25, 0.50, 1.00]:
            k = f"W5_mod_ton{str(ton).replace('.', '')}"
            rk = _run_fb1h_probe(mc_mod, mcp, k, WAKE_APL, ton)
            part_a_res[k] = rk
            p_cur = min(rk["welch_fb1h"]["SugC1_vs_Odor"]["p"], rk["welch_fb1h"]["BitC1_vs_Odor"]["p"])
            if p_cur < best_p:
                best_p = p_cur
                best_mod_key = k
    part_a_res["best_w5mod_key"] = best_mod_key

    # =========================================================================
    # PART B: MaleCNS W5_mod Compartmental DAN_ab Sleep-Replay Probe + DPM=-1
    # =========================================================================
    print(f"\n=== PART B: MaleCNS W5_mod Compartmental DAN_ab Sleep-Replay Probe (g_ax={G_AX}, g_de={G_DE}, i_ton={I_TON}) ===")
    N = mc_mod.n_neurons
    part = b3_04a.partition_malecns_compartments(mc_mod)
    odor_a = sorted(set(mcp["odor_a"]["L"] + mcp["odor_a"]["R"]))
    odor_b = sorted(set(mcp["odor_b"]["L"] + mcp["odor_b"]["R"]))

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[mc_mod.pre_arr] & mb_g_t_m[mc_mod.post_arr]
    e_ab_mask = kc_ab_m[mc_mod.pre_arr] & mb_ab_o_m[mc_mod.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())
    base_keep = ~e_gamma_mask  # keep E_ab frozen inside W_csr

    dan_ab_m = np.zeros(N, dtype=bool); dan_ab_m[part["dan_ab_strict"]] = True
    ax_src_m = np.zeros(N, dtype=bool)
    ax_src_m[mc_mod.kc_idx] = True
    ax_src_m[[mc_mod.apl_l, mc_mod.apl_r] + rvm.DPM_MC] = True
    to_dan = dan_ab_m[mc_mod.post_arr]
    e_ax = to_dan & ax_src_m[mc_mod.pre_arr]
    e_de = to_dan & (~ax_src_m[mc_mod.pre_arr])
    dan_t = torch.tensor(part["dan_ab_strict"], dtype=torch.int64, device=rtx.DEVICE)

    pg_pre = torch.from_numpy(mc_mod.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(mc_mod.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((mc_mod.cnt_arr[e_gamma_mask] * mc_mod.w_syn).astype(np.float32)).to(rtx.DEVICE)

    # Stage 1 Wake (B=32, 4.6 s, E_gamma ONLY)
    c0_32 = list(range(0, 8)) + list(range(16, 24))
    c1_32 = list(range(8, 16)) + list(range(24, 32))
    W_base_w = rtx._build_csr_from_arrays(mc_mod.pre_arr, mc_mod.post_arr, mc_mod.cnt_arr, mc_mod.w_syn, N, base_keep, rtx.DEVICE)
    pe_g1 = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, 32)
    plast1 = rtx.MBKeyedPlasticity(
        pe_g1, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 16 + ["keyed_local_mbon_pe"] * 16,
        eta=0.08, w_syn=mc_mod.w_syn,
    )
    norm1 = rtx.SoftEINormBank(pe_g1, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 16 + [True] * 16)
    sim1 = rtx.LIFSimulator(N, 32, W_base_w, rtx.LIFParams(w_syn=mc_mod.w_syn, t_delay=1.8), pe_g1, rtx.DEVICE, seed=42)
    apl1 = rv4.FullConnectomeGradedAPL(N, 32, mc_mod.apl_l, mc_mod.apl_r, mc_mod.pre_raw, mc_mod.post_raw, mc_mod.cnt_raw, [WAKE_APL] * 32, mc_mod.w_syn, 5.0, 0.1, rtx.DEVICE)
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
        b1._run_window(sim1, apl1, pia1, ppa1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"MC W1 B{bout} A")
        soff += 10000
        b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc="MC W1 Wash1")
        soff += 2000
        b1._run_window(sim1, apl1, pib1, ppb1, 10000, plast=plast1, norm=norm1, step_offset=soff, desc=f"MC W1 B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim1, apl1, None, None, 2000, plast=plast1, norm=norm1, step_offset=soff, desc="MC W1 Wash2")
            soff += 2000

    dw_g = (pe_g1.weights - pg_w0.unsqueeze(1)).abs()
    dw_fr = float(dw_g[:, 0:16].max().item())
    dw_tr = float(dw_g[:, 16:32].mean().item())
    assert dw_fr == 0.0 and dw_tr > 0.05
    w_g_frozen = pe_g1.weights[:, 0:16].detach().clone()
    w_g_trained = pe_g1.weights[:, 16:32].detach().clone()
    print(f"  [Part B Wake] dW_g Fr_max={dw_fr:.6f} | Tr_mean={dw_tr:.6f}")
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
            with torch.no_grad():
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

    # Stage 2: Sleep_APL Sweep (B=32: 0:16 Frozen, 16:32 Trained)
    W_intact = _build_comp_csr(mc_mod, base_keep, e_ax, e_de, G_AX, G_DE)
    wg_32 = torch.cat([w_g_frozen, w_g_trained], dim=1)
    sweep_res: dict[str, Any] = {}
    best_apl, best_pool, best_score = SLEEP_APL_GRID[1], "PPL1_ab", 2.0

    print("\n  [Part B Stage 2 — Sleep_APL Sweep]")
    for ag in SLEEP_APL_GRID:
        rk = f"APL_{ag:.5f}"
        hza, hzb = _run_replay_probe(mc_mod, W_intact, wg_32, ag, seed=142, tag=rk)
        rm: dict[str, Any] = {}
        print(f"    --- {rk} ---")
        for pk in DAN_POOLS:
            if pk not in pops:
                continue
            s_fr = _summarize_pool(hza[:, 0:16], hzb[:, 0:16], pops[pk])
            s_tr = _summarize_pool(hza[:, 16:32], hzb[:, 16:32], pops[pk])
            comp = a42b._compare_robust(s_tr["delta_vals"], s_fr["delta_vals"], is_clone1_16)
            rm[pk] = {"frozen": s_fr, "trained": s_tr, "vs_frozen": comp}
            print(f"      {pk:10s} ({s_tr['n']:2d}n) | hz={s_tr['mean_hz']:5.2f} | TrΔ={s_tr['delta_mean']:+6.2f} FrΔ={s_fr['delta_mean']:+6.2f} | C0/C1={comp['c0_delta']:+5.2f}/{comp['c1_delta']:+5.2f} | r={comp['raw']['p']:.2e} c={comp['cc']['p']:.2e}")
            sc_p = max(comp["raw"]["p"], comp["cc"]["p"])
            if comp["same_sign"] and s_tr["mean_hz"] >= 0.5 and sc_p < best_score:
                best_score, best_apl, best_pool = sc_p, ag, pk
        sweep_res[rk] = rm

    print(f"  [Selected] Sleep_APL={best_apl:.5f} | headline_pool={best_pool} (max(r,c) p={best_score:.2e})")

    # Stage 3: Independent-Seed Causal Lesions + DPM=-1 Sensitivity (seed=300, B=16/arm)
    m11_arr = np.array(sorted(part["mbon11"]), dtype=np.int32)
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    W_no_m11 = _build_comp_csr(mc_mod, base_keep & (~np.isin(mc_mod.pre_arr, m11_arr)), e_ax, e_de, G_AX, G_DE)
    W_no_mbg = _build_comp_csr(mc_mod, base_keep & (~np.isin(mc_mod.pre_arr, mbg_arr)), e_ax, e_de, G_AX, G_DE)

    arms_c_hz: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arms_c_hz["Frozen_Naive_g"] = _run_replay_probe(mc_mod, W_intact, w_g_frozen, best_apl, seed=300, tag="C_Frozen")
    arms_c_hz["Trained_Intact"] = _run_replay_probe(mc_mod, W_intact, w_g_trained, best_apl, seed=300, tag="C_Intact")
    arms_c_hz["NoMBON11"] = _run_replay_probe(mc_mod, W_no_m11, w_g_trained, best_apl, seed=300, tag="C_NoM11")
    arms_c_hz["NoMBONgOut"] = _run_replay_probe(mc_mod, W_no_mbg, w_g_trained, best_apl, seed=300, tag="C_NoMBg")
    del W_intact, W_no_m11, W_no_mbg
    torch.cuda.empty_cache()

    mc_dpm_neg = rvm.load_malecns_v1_w5mod(rtx.MC_DIR, w_syn=0.320, min_weight=5.0, dpm_sign=-1.0)
    W_dpm_neg = _build_comp_csr(mc_dpm_neg, base_keep, e_ax, e_de, G_AX, G_DE)
    arms_c_hz["Trained_DPM_Inhib"] = _run_replay_probe(mc_dpm_neg, W_dpm_neg, w_g_trained, best_apl, seed=300, tag="C_DPMNeg")
    del W_dpm_neg, mc_dpm_neg
    torch.cuda.empty_cache()

    lesion_arms: dict[str, Any] = {}
    for an, (ha, hb) in arms_c_hz.items():
        lesion_arms[an] = {pk: _summarize_pool(ha, hb, pidx) for pk, pidx in pops.items()}

    lesion_comps: dict[str, Any] = {}
    passing_pools: list[str] = []
    print(f"\n  [Part B Stage 3 — Causal Lesions + DPM=-1 @ APL={best_apl:.5f}]")
    for pk in DAN_POOLS:
        if pk not in pops:
            continue
        ti = lesion_arms["Trained_Intact"][pk]
        cf = a42b._compare_robust(ti["delta_vals"], lesion_arms["Frozen_Naive_g"][pk]["delta_vals"], is_clone1_16)
        cm = a42b._compare_robust(ti["delta_vals"], lesion_arms["NoMBON11"][pk]["delta_vals"], is_clone1_16)
        cg = a42b._compare_robust(ti["delta_vals"], lesion_arms["NoMBONgOut"][pk]["delta_vals"], is_clone1_16)
        cd = a42b._compare_robust(ti["delta_vals"], lesion_arms["Trained_DPM_Inhib"][pk]["delta_vals"], is_clone1_16)
        ok_fr = bool(cf["same_sign"] and cf["raw"]["p"] < 0.01 and cf["cc"]["p"] < 0.01 and abs(cf["raw"]["d"]) >= 0.8 and abs(cf["cc"]["d"]) >= 0.8)
        ok_les = bool(
            (cm["same_sign"] and cm["raw"]["p"] < 0.01 and cm["cc"]["p"] < 0.01 and abs(cm["raw"]["d"]) >= 0.8)
            or (cg["same_sign"] and cg["raw"]["p"] < 0.01 and cg["cc"]["p"] < 0.01 and abs(cg["raw"]["d"]) >= 0.8)
        )
        ok_p = bool(ok_fr and ok_les)
        if ok_p:
            passing_pools.append(pk)
        lesion_comps[pk] = {"vs_Frozen": cf, "vs_NoMBON11": cm, "vs_NoMBONgOut": cg, "vs_DPM_Inhib": cd, "pass": ok_p}
        print(f"    {pk:10s} | Int={ti['delta_mean']:+6.2f} Fr={lesion_arms['Frozen_Naive_g'][pk]['delta_mean']:+6.2f} NoM11={lesion_arms['NoMBON11'][pk]['delta_mean']:+6.2f} NoMBg={lesion_arms['NoMBONgOut'][pk]['delta_mean']:+6.2f} DPM-={lesion_arms['Trained_DPM_Inhib'][pk]['delta_mean']:+6.2f} | vsFr r={cf['raw']['p']:.2e}/c={cf['cc']['p']:.2e} | vsMBg r={cg['raw']['p']:.2e}/c={cg['cc']['p']:.2e} | {'PASS' if ok_p else 'FAIL'}")

    out = {
        "experiment": "exp_a4_03_malecns_w5mod_probe",
        "gate": "G_4_3_malecns_w5mod",
        "connectome": "malecns_v1_r2_floor5_w5mod",
        "params": {"wake_apl": WAKE_APL, "sleep_apl_grid": SLEEP_APL_GRID, "g_ax": G_AX, "g_de": G_DE, "i_ton": I_TON},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "part_a_fb1h": part_a_res,
        "part_b_dan_replay": {
            "wake_dw": {"frozen_max": dw_fr, "trained_mean": dw_tr},
            "sleep_apl_sweep": sweep_res,
            "winning_sleep_apl": best_apl,
            "headline_pool": best_pool,
            "phase_c_lesions": {"arms": lesion_arms, "comparisons": lesion_comps},
            "passing_pools": passing_pools,
        },
        "gate_g_4_3": {
            "dan_pass": bool(len(passing_pools) > 0),
            "passing_pools": passing_pools,
            "best_fb1h_mod_key": best_mod_key,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_figure(out, OUT_PNG)
    print(f"\n[G_4_3 VERDICT] dan_pass={out['gate_g_4_3']['dan_pass']} passing={passing_pools} best_fb1h={best_mod_key}")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
