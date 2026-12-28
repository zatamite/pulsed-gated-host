"""Exp A3-10: Endogenous Sugar-Pause / Bitter-Burst FB1H Spatial Vector Writer (v783).

Tests the real live v783 spiking polarity discovered in exp_a3_08 (and confirmed in exp_a3_09):
  - Odor alone: FB1H ~43.5 Hz (62.6 Hz with IbSpsP 120 Hz)
  - Sugar contact (GRN+PAM): FB1H plunges to 0.1-1.6 Hz (p=1.21e-12 pause!)
  - Bitter contact (GRN+PPL1): FB1H bursts to 65.1 Hz (p=8.12e-19!)

ZERO direct Poisson on FB1H or FC2AB! @torch.no_grad() everywhere!
4 arms (B=32, N=8/arm):
  0: OdorA_Only          (Odor_A 150 + vis 100 + IbSpsP 120 + EPG/PFNd/hDeltaB @ Col 1 [+45°])
  1: Sugar_Write_Col1    (same + Sugar GRN 100 + PAM_DAN 150 @ Col 1 [+45°])
  2: Sugar_Write_Col5    (same + Sugar GRN 100 + PAM_DAN 150 @ Col 5 [-135°])
  3: Bitter_Write_Col1   (same + Bitter GRN 100 + PPL1_DAN 150 @ Col 1 [+45°])

Phase 1 (1,000 ms, plasticity OFF): Verify Sugar still pauses FB1H and Bitter bursts FB1H under live IbSpsP.
Phase 2 (1,000 ms write + 1,000 ms recall):
  Derive pause_th and burst_th cleanly from OdorA_Only baseline (deadzone around baseline):
    dg_rew = ((pause_th - r_da) / max(pause_th, 10.0)).clamp(0.0, 1.5)
    dg_pun = ((r_da - burst_th) / 25.0).clamp(0.0, 1.5)
    dg = dg_rew - dg_pun
  Apply exact 10C rule (pre_pos * post_c, global L1, lo=0.05x, hi=3.0x, eta=0.08) to 839 hDelta_ab -> FC2AB edges.
  Recall with neutral EPG @ Col 3 (+135°), tonic_g=2.2, zero odor/taste/direct FB1H/FC2AB.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import run_phase3_rtx as rtx

OUT_JSON = REPO_ROOT / "results" / "arc3" / "phase3_rtx" / "exp_a3_10_sugar_pause_fb1h_write.json"
ARMS = ["OdorA_Only", "Sugar_Write_Col1", "Sugar_Write_Col5", "Bitter_Write_Col1"]
TARGETS_DEG = {"OdorA_Only": 45.0, "Sugar_Write_Col1": 45.0, "Sugar_Write_Col5": -135.0, "Bitter_Write_Col1": 45.0}

# Verified 100% ACh IbSpsP wind/velocity drivers from Mac Job 15A (#531)
IBSPSP_L_V783 = [2434, 3057, 3192, 8835, 18722, 35832, 48314, 52612, 60383, 68035, 78374, 82965, 110802, 110869, 111522, 118822, 125890]
IBSPSP_R_V783 = [2136, 11149, 20016, 27363, 41041, 55992, 56714, 70424, 70602, 79643, 89324, 127486, 132595]


def main() -> None:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    rtx.verify_landmarks(fw, v7, "FlyWire_v783")

    N, B, n_arm = fw.n_neurons, 32, 8
    d2l, d2r = int(v7["dna02_l"]), int(v7["dna02_r"])
    v7_10c = v7["m10c"]
    fb1h = v7_10c["fb1h"]["L"] + v7_10c["fb1h"]["R"]
    fb4m = v7_10c["fb4m"]["L"] + v7_10c["fb4m"]["R"]
    fb5h = v7_10c["fb5h"]["L"] + v7_10c["fb5h"]["R"]
    epg_cols = {int(k): v for k, v in v7["epg_cols"].items()}
    hdb_cols = {int(k): v for k, v in v7_10c["hdeltab_cols"].items()}
    pfnd_cols = {int(k): v for k, v in v7_10c["pfnd_cols_pb"].items()}
    hdab_cols = {int(k): v for k, v in v7["hdelta"]["hDelta_ab_pool_cols"].items()}
    fc2ab_cols = {int(c): [i for i in v if fw.id_to_ct.get(fw.ids[i], "") in ("FC2A", "FC2B")] for c, v in v7["fc2_cols"].items()}
    p3l = [i for v in v7["pfl3_l_cols"].values() for i in v]
    p3r = [i for v in v7["pfl3_r_cols"].values() for i in v]
    all_hd = sorted(set(i for v in hdab_cols.values() for i in v))
    all_fc = sorted(set(i for v in fc2ab_cols.values() for i in v))
    odor_a = v7["odor_a"]["L"] + v7["odor_a"]["R"]
    vis = v7["vis_l"] + v7["vis_r"]

    # Plastic hDelta_ab -> FC2AB edges (839 real ACh edges)
    hd_m = np.zeros(N, dtype=bool); hd_m[all_hd] = True
    fc_m = np.zeros(N, dtype=bool); fc_m[all_fc] = True
    pm_hd = hd_m[fw.pre_arr] & fc_m[fw.post_arr]
    W_f = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~pm_hd, rtx.DEVICE)
    pe_hd = rtx.PlasticEdgeSet(
        torch.from_numpy(fw.pre_arr[pm_hd].astype(np.int64)).to(rtx.DEVICE),
        torch.from_numpy(fw.post_arr[pm_hd].astype(np.int64)).to(rtx.DEVICE),
        torch.from_numpy((fw.cnt_arr[pm_hd] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE),
        B,
    )
    assert float(pe_hd.w_init.min().item()) >= 0.0, "Expected all excitatory hDelta_ab -> FC2AB edges!"
    print(f"Plastic hDelta_ab -> FC2AB edges: {pe_hd.n_edges}")
    gbud = pe_hd.w_init.unsqueeze(1).expand(-1, B).sum(0, keepdim=True).clone()
    lo, hi = (0.05 * pe_hd.w_init).unsqueeze(1), (3.0 * pe_hd.w_init).unsqueeze(1)

    # Build Poisson stimulus matrix: ZERO direct Poisson on FB1H, FB4M, FB5H, or FC2AB!
    p_w = torch.zeros((N, B), dtype=torch.float32, device=rtx.DEVICE)
    for i in odor_a:
        p_w[i, :] = 150.0
    for i in vis:
        p_w[i, :] = 100.0
    for i in IBSPSP_L_V783 + IBSPSP_R_V783:
        p_w[i, :] = 120.0

    # Arms 0, 1, 3: EPG/PFNd/hDeltaB @ Col 1 (+45°); Arm 2: @ Col 5 (-135°)
    arm_cols = [1, 1, 5, 1]
    for ai, col_t in enumerate(arm_cols):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        ang = col_t * 45.0
        for c in range(8):
            for i in epg_cols.get(c, []):
                p_w[i, sl] = rtx._cos_bump(c, ang, 140.0, 2.0)
            for i in pfnd_cols.get(c, []):
                p_w[i, sl] = rtx._cos_bump(c, ang, 160.0, 0.0)
            for i in hdb_cols.get(c, []):
                p_w[i, sl] = rtx._cos_bump(c, ang, 300.0, 0.0)

    # Sugar + PAM on arms 1 & 2; Bitter + PPL1 on arm 3
    for i in fw.sugar_idx:
        p_w[i, 8:24] = 100.0
    for i in fw.pam_dan_top40:
        p_w[i, 8:24] = 150.0
    for i in fw.bitter_idx:
        p_w[i, 24:32] = 100.0
    for i in fw.ppl1_dan_idx:
        p_w[i, 24:32] = 150.0

    assert float(p_w[torch.tensor(sorted(set(fb1h + fb4m + fb5h + all_fc)), device=rtx.DEVICE)].abs().sum().item()) == 0.0, \
        "ZERO direct Poisson allowed on FB-DANs or FC2AB!"
    act_w = (p_w.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)

    sim = rtx.LIFSimulator(N, B, W_f, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_hd, rtx.DEVICE, seed=42)
    apl = rtx.GradedAPLFeedback(
        N, B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
        fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE,
    )

    hd_t = torch.tensor(all_hd, device=rtx.DEVICE)
    fc_t = torch.tensor(all_fc, device=rtx.DEVICE)
    fb_t = torch.tensor(fb1h, device=rtx.DEVICE)
    hd_p = {i: p for p, i in enumerate(all_hd)}
    fc_p = {i: p for p, i in enumerate(all_fc)}
    pe_pre_p = torch.tensor([hd_p[int(u)] for u in pe_hd.pre_idx.cpu().numpy()], device=rtx.DEVICE)
    pe_post_p = torch.tensor([fc_p[int(v)] for v in pe_hd.post_idx.cpu().numpy()], device=rtx.DEVICE)

    # --- Phase 1: Pure firing probe under live IbSpsP (1,000 ms, plasticity OFF) ---
    sim.reset_state(); apl.reset()
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_w[act_w].contiguous(), True)
    sc1 = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    with torch.no_grad():
        for _ in rtx._tqdm(range(10000), desc="Phase 1 Sugar-Pause Probe"):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi_w, pp_w)
            apl.update(spk)
            sc1.add_(spk.int())
    hz1 = sc1.float().cpu().numpy()

    print("\n=== PHASE 1: LIVE FB1H UNDER IbSpsP 120 Hz (ZERO DIRECT FB1H/FC2 POISSON) ===")
    p1_report = {}
    for ai, nm in enumerate(ARMS):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        fbv = hz1[fb1h, sl].mean(axis=0)
        f4v = hz1[fb4m, sl].mean(axis=0)
        f5v = hz1[fb5h, sl].mean(axis=0)
        mp = float(hz1[fw.pam_dom_idx, sl].mean())
        ml = float(hz1[fw.ppl1_dom_idx, sl].mean())
        fcv = float(hz1[all_fc, sl].mean())
        p1_report[nm] = {
            "fb1h_mean": float(fbv.mean()), "fb1h_sd": float(fbv.std(ddof=1)), "fb1h_vals": fbv.tolist(),
            "fb4m_mean": float(f4v.mean()), "fb5h_mean": float(f5v.mean()),
            "mbon_pam_hz": mp, "mbon_ppl1_hz": ml, "fc2ab_hz": fcv,
        }
        print(f"  {nm:18s} | FB1H={fbv.mean():5.1f}±{fbv.std(ddof=1):4.1f} | FB4M={f4v.mean():4.1f} | FB5H={f5v.mean():4.1f} | MB_PAM/L1={mp:4.1f}/{ml:4.1f} | FC2AB={fcv:4.1f} Hz")

    w_s1_o = rtx._welch_d(p1_report["Sugar_Write_Col1"]["fb1h_vals"], p1_report["OdorA_Only"]["fb1h_vals"])
    w_s5_o = rtx._welch_d(p1_report["Sugar_Write_Col5"]["fb1h_vals"], p1_report["OdorA_Only"]["fb1h_vals"])
    w_b1_o = rtx._welch_d(p1_report["Bitter_Write_Col1"]["fb1h_vals"], p1_report["OdorA_Only"]["fb1h_vals"])
    w_s1_b1 = rtx._welch_d(p1_report["Sugar_Write_Col1"]["fb1h_vals"], p1_report["Bitter_Write_Col1"]["fb1h_vals"])
    print(f"  [FB1H] SugC1-Odor={w_s1_o['delta']:+.2f} Hz (p={w_s1_o['p']:.2e}) | SugC5-Odor={w_s5_o['delta']:+.2f} (p={w_s5_o['p']:.2e}) | BitC1-Odor={w_b1_o['delta']:+.2f} (p={w_b1_o['p']:.2e}) | SugC1-BitC1={w_s1_b1['delta']:+.2f} (p={w_s1_b1['p']:.2e})")

    # Honest deadzone thresholds derived from OdorA_Only baseline
    fb_base = p1_report["OdorA_Only"]["fb1h_mean"]
    fb_sd = p1_report["OdorA_Only"]["fb1h_sd"]
    pause_th = float(max(15.0, min(30.0, fb_base - 4.0 * max(fb_sd, 2.0))))
    burst_th = float(fb_base + 4.0 * max(fb_sd, 2.0))
    sugar_paused = bool(p1_report["Sugar_Write_Col1"]["fb1h_mean"] < fb_base - 10.0)
    print(f"\n=== PHASE 2: ENDOGENOUS PAUSE/BURST WRITE (base={fb_base:.1f}±{fb_sd:.1f}, pause_th={pause_th:.1f}, burst_th={burst_th:.1f}, sugar_paused={sugar_paused}) ===")

    sim.rng.manual_seed(200); sim.reset_state(); apl.reset()
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_w[act_w].contiguous(), True)
    r_hd = torch.zeros((len(all_hd), B), device=rtx.DEVICE)
    r_fc = torch.zeros((len(all_fc), B), device=rtx.DEVICE)
    r_da = torch.zeros(B, device=rtx.DEVICE)
    alpha = 0.1 / 100.0; inv_dt = 1000.0 / 0.1
    eta = 0.08
    dg_rew_acc = torch.zeros(B, device=rtx.DEVICE)
    dg_pun_acc = torch.zeros(B, device=rtx.DEVICE)
    n_upd = 0
    with torch.no_grad():
        for s in rtx._tqdm(range(10000), desc="Phase 2 Pause/Burst Write"):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi_w, pp_w)
            apl.update(spk)
            r_hd.mul_(1 - alpha).add_(spk.index_select(0, hd_t).float(), alpha=alpha * inv_dt)
            r_fc.mul_(1 - alpha).add_(spk.index_select(0, fc_t).float(), alpha=alpha * inv_dt)
            r_da.mul_(1 - alpha).add_(spk.index_select(0, fb_t).float().mean(0), alpha=alpha * inv_dt)
            if (s + 1) % 100 == 0:
                n_upd += 1
                dg_rew = ((pause_th - r_da) / max(pause_th, 10.0)).clamp(0.0, 1.5)
                dg_pun = ((r_da - burst_th) / 25.0).clamp(0.0, 1.5)
                dg = dg_rew - dg_pun
                dg_rew_acc.add_(dg_rew)
                dg_pun_acc.add_(dg_pun)
                pv = r_hd.index_select(0, pe_pre_p)
                pm_v = r_hd.mean(0, keepdim=True).clamp(min=1.0)
                pp_v = (pv / (pm_v + 10.0)).clamp(min=0.0)
                fv = r_fc.index_select(0, pe_post_p)
                fm_v = r_fc.mean(0, keepdim=True).clamp(min=0.5)
                pc = (fv - fm_v) / (fm_v + 2.0)
                w = (pe_hd.weights + (eta * dg).unsqueeze(0) * (pp_v * pc) * pe_hd.w_init.unsqueeze(1) * 4.0).clamp(min=lo, max=hi)
                w = (w * (gbud / w.sum(0, keepdim=True).clamp(min=1e-9))).clamp(min=lo, max=hi)
                pe_hd.weights.copy_(w)

    dw_rel = (pe_hd.weights - pe_hd.w_init.unsqueeze(1)).abs() / pe_hd.w_init.unsqueeze(1).clamp(min=1e-6)
    dg_rew_mean = (dg_rew_acc / max(n_upd, 1)).cpu().numpy()
    dg_pun_mean = (dg_pun_acc / max(n_upd, 1)).cpu().numpy()

    # Recall with neutral EPG @ Col 3 (+135°) + tonic_g=2.2 (exact 10C Run 3 readout)
    p_r = torch.zeros((N, B), device=rtx.DEVICE)
    for c in range(8):
        for i in epg_cols.get(c, []):
            p_r[i, :] = rtx._cos_bump(c, 3 * 45.0, 140.0, 2.0)
    act_r = (p_r.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    sim.rng.manual_seed(542); sim.reset_state(); apl.reset()
    pi_r, pp_r = sim.configure_poisson_inputs(act_r, p_r[act_r].contiguous(), True)
    sc2 = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    with torch.no_grad():
        for _ in rtx._tqdm(range(10000), desc="Phase 2 Recall Readout"):
            apl.inject_into_g(sim.g)
            sim.g[hd_t, :] += 2.2
            spk = sim.step(pi_r, pp_r)
            apl.update(spk)
            sc2.add_(spk.int())
    hz2 = sc2.float().cpu().numpy()
    ang, R, fm = rtx._decode_col_rates(hz2, fc2ab_cols)
    d2 = hz2[d2l] - hz2[d2r]

    p2_report = {}
    for ai, nm in enumerate(ARMS):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        mu = rtx._circ_mean_deg(ang[sl])
        tgt = TARGETS_DEG[nm]
        p2_report[nm] = {
            "dW": float(dw_rel[:, sl].mean().item()),
            "dg_rew_mean": float(dg_rew_mean[sl].mean()),
            "dg_pun_mean": float(dg_pun_mean[sl].mean()),
            "circ_mean_deg": mu, "abs_err_deg": abs(rtx._wrap_err_deg(mu, tgt)),
            "mean_R": float(R[sl].mean()), "mean_hz": float(fm[sl].mean()),
            "pfl3_l": float(hz2[p3l, sl].mean()), "pfl3_r": float(hz2[p3r, sl].mean()),
            "dna02_diff": d2[sl].tolist(), "mean_d2": float(d2[sl].mean()),
        }
        print(f"  {nm:18s} | dW={p2_report[nm]['dW']:.3f} (dgR={p2_report[nm]['dg_rew_mean']:.2f}, dgP={p2_report[nm]['dg_pun_mean']:.2f}) | FC2={mu:+6.1f}° (err={p2_report[nm]['abs_err_deg']:4.1f}°, R={p2_report[nm]['mean_R']:.2f}) | PFL3={p2_report[nm]['pfl3_l']:.1f}/{p2_report[nm]['pfl3_r']:.1f} | DNa02={d2[sl].mean():+6.2f} Hz")

    w_d2_15 = rtx._welch_d(p2_report["Sugar_Write_Col1"]["dna02_diff"], p2_report["Sugar_Write_Col5"]["dna02_diff"])
    w_d2_1o = rtx._welch_d(p2_report["Sugar_Write_Col1"]["dna02_diff"], p2_report["OdorA_Only"]["dna02_diff"])
    w_d2_b1 = rtx._welch_d(p2_report["Bitter_Write_Col1"]["dna02_diff"], p2_report["Sugar_Write_Col1"]["dna02_diff"])
    sep_15 = abs(rtx._wrap_err_deg(p2_report["Sugar_Write_Col1"]["circ_mean_deg"], p2_report["Sugar_Write_Col5"]["circ_mean_deg"]))
    print(f"  [Sep C1-C5] {sep_15:.1f}° | [DNa02] Sug1-Sug5={w_d2_15['delta']:+.2f} Hz (d={w_d2_15['d']:+.2f}, p={w_d2_15['p']:.2e}) | Sug1-Odor={w_d2_1o['delta']:+.2f} (p={w_d2_1o['p']:.2e}) | Bit1-Sug1={w_d2_b1['delta']:+.2f} (p={w_d2_b1['p']:.2e})")

    out = {
        "experiment": "exp_a3_10_sugar_pause_fb1h_write",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        "sugar_paused_under_ibspsp": sugar_paused,
        "thresholds": {"fb_base": fb_base, "fb_sd": fb_sd, "pause_th": pause_th, "burst_th": burst_th},
        "phase1_fb1h_probe": p1_report,
        "phase1_welch": {"SugC1_vs_Odor": w_s1_o, "SugC5_vs_Odor": w_s5_o, "BitC1_vs_Odor": w_b1_o, "SugC1_vs_BitC1": w_s1_b1},
        "phase2_write_recall": p2_report,
        "phase2_sep_sug1_sug5_deg": sep_15,
        "phase2_welch_d2": {"Sug1_vs_Sug5": w_d2_15, "Sug1_vs_Odor": w_d2_1o, "Bit1_vs_Sug1": w_d2_b1},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s, peak {out['peak_vram_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
