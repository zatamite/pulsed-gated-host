"""Exp A3-12 (G_A3_4 Goal Memory): Zero-Bridge 2D Homing & Reversal Arena (FlyWire v783, B=32).

Closes the 2D closed-loop arena using the verified endogenous Sugar-pause / Bitter-burst FB1H
spatial goal writer (+28.12 Hz, p=1.04e-5 in exp_a3_11), replacing weak ~1-2 Hz bilateral
nostril sniffing (exp_a3_06).

Anti-cheating charter:
  - @torch.no_grad() everywhere (ZERO backpropagation).
  - steer_mbon = 0.0 (100% pure native DNa02 L-R steering during 2D homing!).
  - ZERO direct Poisson on FB1H or FC2AB during BOTH contact writing and homing recall!
  - ZERO heading lookup tables: each fly measures its own live pre-landing FB1H baseline
    r_da_base (100..300 ms pre-landing, per Mac 17A recommendation!).
  - Single identical scalar bias_cx (measured frozen across all 8 EPG headings) subtracted
    identically from all 4 arms.
  - Continuous overwrite from Stage 1 into Stage 2 (no weight reset!) to test genuine reversal.

4 arms (B=32, N=8/arm), counterbalanced Clone-0 (even local lanes) / Clone-1 (odd local lanes):
  0: Frozen                  (eta = 0.0)
  1: Odor_Only_NoTaste       (eta = 0.08, NO Sugar/Bitter GRNs or PAM/PPL1 — zero-leak deadzone control)
  2: FB1H_GoalWriter_Intact  (eta = 0.08, live endogenous heading-adaptive FB1H pause/burst gate)
  3: Shuffled_FC2_Cols       (eta = 0.08, live endogenous FB1H gate, per-fly random 8-col permutation on pc)

Stage 1 Acquisition: Clone-0 NE (+45°, Col 1)=Sugar / SW (-135°, Col 5)=Bitter; Clone-1 swapped.
Test 1 (10 s, us_on=False): Pure native DNa02 homing (EPG(theta) + flat uniform tonic_g=2.2 on hDelta_ab).
Stage 2 Reversal: Exact 180° swap! Continuous overwrite of Stage 1 weights!
Test 2 (10 s, us_on=False): Pure native DNa02 reversal homing.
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3" / "phase3_rtx"
OUT_JSON = OUT_DIR / "exp_a3_12_goal_memory_2d_arena.json"
OUT_PNG = OUT_DIR / "exp_a3_12_goal_memory_2d_arena.png"

AR_ARMS = ["Frozen", "Odor_Only_NoTaste", "FB1H_GoalWriter_Intact", "Shuffled_FC2_Cols"]

# Verified 100% ACh IbSpsP wind/velocity drivers from Mac Job 15A (#531)
IBSPSP_L_V783 = [2434, 3057, 3192, 8835, 18722, 35832, 48314, 52612, 60383, 68035, 78374, 82965, 110802, 110869, 111522, 118822, 125890]
IBSPSP_R_V783 = [2136, 11149, 20016, 27363, 41041, 55992, 56714, 70424, 70602, 79643, 89324, 127486, 132595]


def main() -> None:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    B, K_B = 32, 8
    print("=" * 96)
    print(f"EXP A3-12 (G_A3_4 GOAL MEMORY): ZERO-BRIDGE 2D HOMING ARENA (FlyWire v783, B={B}, N={K_B}/arm)")
    print("=" * 96)

    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    rtx.verify_landmarks(fw, v7, "FlyWire_v783")

    N = fw.n_neurons
    d2l, d2r = int(v7["dna02_l"]), int(v7["dna02_r"])
    v7_10c = v7["m10c"]
    fb1h = v7_10c["fb1h"]["L"] + v7_10c["fb1h"]["R"]
    epg_cols = {int(k): v for k, v in v7["epg_cols"].items()}
    hdb_cols = {int(k): v for k, v in v7_10c["hdeltab_cols"].items()}
    pfnd_cols = {int(k): v for k, v in v7_10c["pfnd_cols_pb"].items()}
    hdab_cols = {int(k): v for k, v in v7["hdelta"]["hDelta_ab_pool_cols"].items()}
    fc2ab_cols = {int(c): [i for i in v if fw.id_to_ct.get(fw.ids[i], "") in ("FC2A", "FC2B")] for c, v in v7["fc2_cols"].items()}
    all_hd = sorted(set(i for v in hdab_cols.values() for i in v))
    all_fc = sorted(set(i for v in fc2ab_cols.values() for i in v))
    odor_a = v7["odor_a"]["L"] + v7["odor_a"]["R"]
    vis = v7["vis_l"] + v7["vis_r"]

    # Split 839 real excitatory hDelta_ab -> FC2AB plastic synapses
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
    gbud = pe_hd.w_init.unsqueeze(1).expand(-1, B).sum(0, keepdim=True).clone()
    lo, hi = (0.05 * pe_hd.w_init).unsqueeze(1), (3.0 * pe_hd.w_init).unsqueeze(1)
    print(f"Plastic hDelta_ab -> FC2AB edges: {pe_hd.n_edges}")

    # Zero direct Poisson on FB1H or FC2AB!
    forbidden = set(fb1h + all_fc)
    sim = rtx.LIFSimulator(N, B, W_f, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_hd, rtx.DEVICE, seed=42)
    apl = rtx.GradedAPLFeedback(
        N, B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
        fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE,
    )

    hd_t = torch.tensor(all_hd, device=rtx.DEVICE)
    fc_t = torch.tensor(all_fc, device=rtx.DEVICE)
    fb_t = torch.tensor(fb1h, device=rtx.DEVICE)
    fwd_t = torch.tensor(rtx.FWD_DN_V783, dtype=torch.int64, device=rtx.DEVICE)
    hd_p = {i: p for p, i in enumerate(all_hd)}
    fc_p = {i: p for p, i in enumerate(all_fc)}
    pe_pre_p = torch.tensor([hd_p[int(u)] for u in pe_hd.pre_idx.cpu().numpy()], device=rtx.DEVICE)
    pe_post_p = torch.tensor([fc_p[int(v)] for v in pe_hd.post_idx.cpu().numpy()], device=rtx.DEVICE)

    # Build per-fly column-shuffled index map for Arm 3 (Shuffled_FC2_Cols, lanes 24..31)
    fc_col_of = {}
    for c, idxs in fc2ab_cols.items():
        for i in idxs:
            fc_col_of[i] = c
    fc_col_pos = {c: [fc_p[i] for i in idxs] for c, idxs in fc2ab_cols.items()}
    post_cols_np = np.array([fc_col_of[int(v)] for v in pe_hd.post_idx.cpu().numpy()], dtype=np.int32)
    shuf_col_map_t = torch.zeros((pe_hd.n_edges, K_B), dtype=torch.int64, device=rtx.DEVICE)
    for k in range(K_B):
        perm = np.random.default_rng(700 + k).permutation(8)
        shuf_col_map_t[:, k] = torch.from_numpy(perm[post_cols_np].astype(np.int64)).to(rtx.DEVICE)
    col_member_mask = torch.zeros((8, len(all_fc)), dtype=torch.float32, device=rtx.DEVICE)
    for c in range(8):
        for p in fc_col_pos[c]:
            col_member_mask[c, p] = 1.0
    col_counts = col_member_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    # Counterbalance Clone-0 (even local lanes: S1 NE=Sugar, SW=Bitter) vs Clone-1 (odd local lanes: S1 SW=Sugar, NE=Bitter)
    is_clone0 = torch.tensor([(b % K_B) % 2 == 0 for b in range(B)], dtype=torch.bool, device=rtx.DEVICE)
    eta_vec = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
    eta_vec[K_B:] = 0.08  # Arm 0 Frozen=0.0; Arms 1,2,3=0.08

    # Compact EPG Poisson indices for fast 2D arena loop
    all_epg = sorted(set(i for v in epg_cols.values() for i in v))
    assert len(set(all_epg) & forbidden) == 0
    epg_t = torch.tensor(all_epg, dtype=torch.int64, device=rtx.DEVICE)
    epg_pos = {i: p for p, i in enumerate(all_epg)}
    epg_pos_by_c = {c: torch.tensor([epg_pos[i] for i in epg_cols[c]], dtype=torch.int64, device=rtx.DEVICE) for c in range(8)}
    col_angles = torch.arange(8, dtype=torch.float32, device=rtx.DEVICE) * (math.pi / 4.0)
    ref_val_i = sim.params.ref_steps
    TONIC_G = 2.2

    # --- Step A: Transparent symmetric DNa02 baseline calibration (bias_cx) ---
    @torch.no_grad()
    def _calibrate_bias_cx() -> float:
        diffs = []
        rb = torch.zeros((len(all_epg), B), dtype=torch.float32, device=rtx.DEVICE)
        for c_h in range(8):
            sim.rng.manual_seed(900 + c_h); sim.reset_state(); apl.reset()
            ang_h = c_h * (math.pi / 4.0)
            for c in range(8):
                rb[epg_pos_by_c[c], :] = 2.0 + 138.0 * (0.5 * (1.0 + math.cos(float(col_angles[c].item()) - ang_h))) ** 2
            sim.ref_steps_nb.index_copy_(0, epg_t, torch.zeros((len(all_epg), B), dtype=torch.int32, device=rtx.DEVICE))
            prob = (rb * 0.0001).clamp(0.0, 1.0)
            cl = torch.zeros(B, device=rtx.DEVICE); cr = torch.zeros(B, device=rtx.DEVICE)
            for _ in range(5000):  # 500 ms per heading
                apl.inject_into_g(sim.g)
                sim.g[hd_t, :] += TONIC_G
                spk = sim.step(epg_t, prob); apl.update(spk)
                cl.add_(spk[d2l].float()); cr.add_(spk[d2r].float())
            diffs.append(float((cl - cr).mean().item() / 0.5))
        print(f"  bias_cx per heading (0..315°): {[round(x, 2) for x in diffs]}")
        return float(np.mean(diffs))

    bias_cx = _calibrate_bias_cx()
    print(f"Symmetric scalar bias_cx (8-heading mean, frozen, tonic_g={TONIC_G}): {bias_cx:+.2f} Hz")

    # --- Step B: Heading-adaptive endogenous FB1H contact bout (300ms pre + 1,000ms land) ---
    @torch.no_grad()
    def _run_contact_bout(col_idx: int, col_is_sugar_vec: torch.Tensor, seed_v: int, label: str) -> dict[str, Any]:
        ang_deg = col_idx * 45.0
        # Build pre-landing matrix (Odor_A + vis + IbSpsP + EPG/PFNd/hDeltaB @ col_idx, NO taste/DAN)
        p_pre = torch.zeros((N, B), dtype=torch.float32, device=rtx.DEVICE)
        for i in odor_a: p_pre[i, :] = 150.0
        for i in vis: p_pre[i, :] = 100.0
        for i in IBSPSP_L_V783 + IBSPSP_R_V783: p_pre[i, :] = 120.0
        for c in range(8):
            for i in epg_cols.get(c, []): p_pre[i, :] = rtx._cos_bump(c, ang_deg, 140.0, 2.0)
            for i in pfnd_cols.get(c, []): p_pre[i, :] = rtx._cos_bump(c, ang_deg, 160.0, 0.0)
            for i in hdb_cols.get(c, []): p_pre[i, :] = rtx._cos_bump(c, ang_deg, 300.0, 0.0)

        # Build landing matrix (adds Sugar+PAM or Bitter+PPL1 for Arms 0, 2, 3; Arm 1 stays Odor_Only!)
        p_land = p_pre.clone()
        sf = col_is_sugar_vec.float()
        bf = 1.0 - sf
        # Zero taste on Arm 1 (lanes 8..15: Odor_Only_NoTaste)
        sf_t = sf.clone(); sf_t[K_B:2 * K_B] = 0.0
        bf_t = bf.clone(); bf_t[K_B:2 * K_B] = 0.0
        for i in fw.sugar_idx: p_land[i, :] += sf_t * 100.0
        for i in fw.pam_dan_top40: p_land[i, :] += sf_t * 150.0
        for i in fw.bitter_idx: p_land[i, :] += bf_t * 100.0
        for i in fw.ppl1_dan_idx: p_land[i, :] += bf_t * 150.0

        assert float(p_land[torch.tensor(sorted(forbidden), device=rtx.DEVICE)].abs().sum().item()) == 0.0, \
            "ZERO direct Poisson allowed on FB1H or FC2AB!"

        act_pre = (p_pre.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
        act_land = (p_land.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)

        sim.rng.manual_seed(seed_v); sim.reset_state(); apl.reset()
        pi_pre, pp_pre = sim.configure_poisson_inputs(act_pre, p_pre[act_pre].contiguous(), True)
        r_da_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        for s in rtx._tqdm(range(3000), desc=f"{label} pre (300ms)", leave=False):
            apl.inject_into_g(sim.g); spk = sim.step(pi_pre, pp_pre); apl.update(spk)
            if s >= 1000:  # average 100..300 ms
                r_da_acc.add_(spk.index_select(0, fb_t).float().mean(0))
        r_da_base = r_da_acc * (1000.0 / 200.0)  # spikes / 0.2 s -> Hz!

        # Landing phase (1,000 ms, continuous state from pre-landing!)
        pi_land, pp_land = sim.configure_poisson_inputs(act_land, p_land[act_land].contiguous(), True)
        r_hd = torch.zeros((len(all_hd), B), dtype=torch.float32, device=rtx.DEVICE)
        r_fc = torch.zeros((len(all_fc), B), dtype=torch.float32, device=rtx.DEVICE)
        r_da_fast = r_da_base.clone()
        r_da_land_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        dg_r_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        dg_p_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        a_hc = 0.1 / 100.0
        a_da = 0.1 / 200.0
        inv_dt = 1000.0 / 0.1
        n_upd = 0

        for s in rtx._tqdm(range(10000), desc=f"{label} land (1s)", leave=False):
            apl.inject_into_g(sim.g); spk = sim.step(pi_land, pp_land); apl.update(spk)
            r_hd.mul_(1 - a_hc).add_(spk.index_select(0, hd_t).float(), alpha=a_hc * inv_dt)
            r_fc.mul_(1 - a_hc).add_(spk.index_select(0, fc_t).float(), alpha=a_hc * inv_dt)
            fb_now = spk.index_select(0, fb_t).float().mean(0)
            r_da_fast.mul_(1 - a_da).add_(fb_now, alpha=a_da * inv_dt)
            r_da_land_acc.add_(fb_now)
            if s >= 1000 and (s + 1) % 100 == 0:
                n_upd += 1
                delta_da = r_da_fast - r_da_base
                dg_rew = ((-delta_da - 15.0) / 30.0).clamp(0.0, 1.5)
                dg_pun = ((delta_da - 15.0) / 25.0).clamp(0.0, 1.5)
                dg = dg_rew - dg_pun
                dg_r_acc.add_(dg_rew); dg_p_acc.add_(dg_pun)

                pv = r_hd.index_select(0, pe_pre_p)
                pm_v = r_hd.mean(0, keepdim=True).clamp(min=1.0)
                pp_v = (pv / (pm_v + 10.0)).clamp(min=0.0)

                fv = r_fc.index_select(0, pe_post_p)
                fm_v = r_fc.mean(0, keepdim=True).clamp(min=0.5)
                pc = (fv - fm_v) / (fm_v + 2.0)

                # Arm 3 (Shuffled_FC2_Cols, lanes 24..31): scramble pc by per-fly column permutation
                col_means_s3 = (col_member_mask @ r_fc[:, 3 * K_B:4 * K_B]) / col_counts  # (8, K_B)
                fv_shuf = torch.gather(col_means_s3, 0, shuf_col_map_t)  # (n_edges, K_B)
                fm_s3 = fm_v[:, 3 * K_B:4 * K_B]
                pc[:, 3 * K_B:4 * K_B] = (fv_shuf - fm_s3) / (fm_s3 + 2.0)

                w = (pe_hd.weights + (eta_vec * dg).unsqueeze(0) * (pp_v * pc) * pe_hd.w_init.unsqueeze(1) * 4.0).clamp(min=lo, max=hi)
                w = (w * (gbud / w.sum(0, keepdim=True).clamp(min=1e-9))).clamp(min=lo, max=hi)
                pe_hd.weights.copy_(w)

        r_da_land_hz = (r_da_land_acc / 1.0).cpu().numpy()  # 10,000 * 0.1ms = 1.0s
        r_da_base_hz = r_da_base.cpu().numpy()
        dgr = (dg_r_acc / max(n_upd, 1)).cpu().numpy()
        dgp = (dg_p_acc / max(n_upd, 1)).cpu().numpy()
        print(f"  [{label}] FB1H base={r_da_base_hz[2*K_B:3*K_B].mean():.1f} Hz | land C0={r_da_land_hz[2*K_B:3*K_B:2].mean():.1f} C1={r_da_land_hz[2*K_B+1:3*K_B:2].mean():.1f} | dgR(A1/A2)={dgr[K_B:2*K_B].mean():.3f}/{dgr[2*K_B:3*K_B].mean():.2f} dgP(A1/A2)={dgp[K_B:2*K_B].mean():.3f}/{dgp[2*K_B:3*K_B].mean():.2f}")
        return {
            "fb1h_base_intact": r_da_base_hz[2 * K_B:3 * K_B].tolist(),
            "fb1h_land_intact": r_da_land_hz[2 * K_B:3 * K_B].tolist(),
            "dg_rew_mean_by_arm": [float(dgr[ai * K_B:(ai + 1) * K_B].mean()) for ai in range(4)],
            "dg_pun_mean_by_arm": [float(dgp[ai * K_B:(ai + 1) * K_B].mean()) for ai in range(4)],
        }

    # --- Step C: Clean 10 s zero-bridge 2D homing test (EPG(theta) + flat uniform tonic_g=2.2 on hDelta_ab) ---
    NE_XY = (28.28427, 28.28427)    # +45° (Col 1)
    SW_XY = (-28.28427, -28.28427)  # -135° (Col 5)
    AR_R, CORE_R = 85.0, 22.0
    CTRL_MS, CTRL_STEPS, DT_S = 20.0, 200, 0.020
    K_TURN, V_BASE, R_FWD_REF = 0.12, 22.0, 35.0
    DEC_DN, ALP_DN = math.exp(-0.1 / 100.0), 1000.0 / 100.0

    @torch.no_grad()
    def _run_homing_test(ne_is_sugar_vec: torch.Tensor, seed_v: int, label: str, dur_ms: float = 10000.0) -> dict[str, Any]:
        ar_rng = torch.Generator(device=rtx.DEVICE).manual_seed(seed_v)
        x = torch.zeros(B, device=rtx.DEVICE); y = torch.zeros(B, device=rtx.DEVICE)
        th_arm = torch.rand(K_B, generator=ar_rng, device=rtx.DEVICE) * (2.0 * math.pi) - math.pi
        theta = th_arm.repeat(4)
        tgt_rad = torch.where(ne_is_sugar_vec, torch.full((B,), math.radians(45.0), device=rtx.DEVICE), torch.full((B,), math.radians(-135.0), device=rtx.DEVICE))

        sim.rng.manual_seed(seed_v); sim.reset_state(); apl.reset()
        sim.ref_steps_nb.index_copy_(0, epg_t, torch.zeros((len(all_epg), B), dtype=torch.int32, device=rtx.DEVICE))
        rbuf = torch.zeros((len(all_epg), B), dtype=torch.float32, device=rtx.DEVICE)

        rL = torch.zeros(B, device=rtx.DEVICE); rR = torch.zeros(B, device=rtx.DEVICE); rF = torch.zeros(B, device=rtx.DEVICE)
        cntNE = torch.zeros(B, device=rtx.DEVICE); cntSW = torch.zeros(B, device=rtx.DEVICE)
        sum_dNE = torch.zeros(B, device=rtx.DEVICE); sum_dSW = torch.zeros(B, device=rtx.DEVICE)
        sum_hcos = torch.zeros(B, device=rtx.DEVICE)
        fc_sc = torch.zeros((len(all_fc), B), dtype=torch.int32, device=rtx.DEVICE)

        n_ctrl = int(round(dur_ms / CTRL_MS))
        xs_hist = np.zeros((n_ctrl + 1, B), dtype=np.float32)
        ys_hist = np.zeros((n_ctrl + 1, B), dtype=np.float32)

        for ci in rtx._tqdm(range(n_ctrl), desc=label, leave=False):
            dNE = torch.hypot(x - NE_XY[0], y - NE_XY[1])
            dSW = torch.hypot(x - SW_XY[0], y - SW_XY[1])
            cntNE.add_((dNE <= CORE_R).float())
            cntSW.add_((dSW <= CORE_R).float())
            sum_dNE.add_(dNE); sum_dSW.add_(dSW)
            sum_hcos.add_(torch.cos(theta - tgt_rad))

            for c in range(8):
                rbuf[epg_pos_by_c[c], :] = (2.0 + 138.0 * (0.5 * (1.0 + torch.cos(col_angles[c] - theta))) ** 2).unsqueeze(0)
            prob = (rbuf * 0.0001).clamp(0.0, 1.0)
            for _s in range(CTRL_STEPS):
                apl.inject_into_g(sim.g)
                sim.g[hd_t, :] += TONIC_G
                spk = sim.step(epg_t, prob); apl.update(spk)
                sf = spk.float()
                rL.mul_(DEC_DN).add_(sf[d2l], alpha=ALP_DN)
                rR.mul_(DEC_DN).add_(sf[d2r], alpha=ALP_DN)
                rF.mul_(DEC_DN).add_(sf.index_select(0, fwd_t).mean(0), alpha=ALP_DN)
                fc_sc.add_(spk.index_select(0, fc_t).int())

            # PURE NATIVE DNa02 (L - R) STEERING — ZERO READOUT BRIDGE!
            om = K_TURN * ((rL - rR) - bias_cx)
            spd = V_BASE * (0.35 + 0.65 * (rF / R_FWD_REF)).clamp(0.15, 1.8)
            n_arm = torch.randn(K_B, generator=ar_rng, device=rtx.DEVICE) * (0.30 * math.sqrt(DT_S))
            theta = theta + om * DT_S + n_arm.repeat(4)
            x = x + spd * torch.cos(theta) * DT_S; y = y + spd * torch.sin(theta) * DT_S
            rad = torch.hypot(x, y)
            hit = rad > AR_R
            if bool(hit.any().item()):
                x = torch.where(hit, x * (AR_R / rad.clamp(min=1e-6)), x)
                y = torch.where(hit, y * (AR_R / rad.clamp(min=1e-6)), y)
                theta = torch.where(hit, theta + math.pi, theta)
            xs_hist[ci + 1] = x.cpu().numpy(); ys_hist[ci + 1] = y.cpu().numpy()

        fNE = (cntNE / n_ctrl).cpu().numpy(); fSW = (cntSW / n_ctrl).cpu().numpy()
        mdNE = (sum_dNE / n_ctrl).cpu().numpy(); mdSW = (sum_dSW / n_ctrl).cpu().numpy()
        hcos = (sum_hcos / n_ctrl).cpu().numpy()
        ne_np = ne_is_sugar_vec.cpu().numpy()
        pi_dwell = np.where(ne_np, fNE - fSW, fSW - fNE) / (fNE + fSW + 1e-6)
        pi_dist = np.where(ne_np, mdSW - mdNE, mdNE - mdSW) / (mdNE + mdSW + 1e-6)

        # Decode FC2AB angle & R during the 10 s test
        hz_fc_full = np.zeros((N, B), dtype=np.float32)
        hz_fc_full[all_fc, :] = fc_sc.float().cpu().numpy() / (dur_ms / 1000.0)
        fc_ang, fc_R, fc_hz = rtx._decode_col_rates(hz_fc_full, fc2ab_cols)
        dw_rel = ((pe_hd.weights - pe_hd.w_init.unsqueeze(1)).abs() / pe_hd.w_init.unsqueeze(1).clamp(min=1e-6)).cpu().numpy()

        # Align FC2 decoded angle error to each fly's sugar target (+45° or -135°)
        tgt_np = np.where(ne_np, 45.0, -135.0)
        fc_cos = np.cos(np.radians(fc_ang - tgt_np))
        return {
            "pi_dwell": pi_dwell.tolist(), "pi_dist": pi_dist.tolist(), "heading_cos": hcos.tolist(),
            "fc2_ang": fc_ang.tolist(), "fc2_R": fc_R.tolist(), "fc2_hz": fc_hz.tolist(), "fc2_cos_tgt": fc_cos.tolist(),
            "dW_per_fly": dw_rel.mean(axis=0).tolist(),
            "x_hist": xs_hist, "y_hist": ys_hist,
        }

    # --- Execute Protocol ---
    print("\n--- Stage 1 Acquisition (Clone-0: NE=Sugar/SW=Bitter; Clone-1: SW=Sugar/NE=Bitter) ---")
    b1a = _run_contact_bout(1, is_clone0, 2001, "S1 BoutA Col1")
    b1b = _run_contact_bout(5, ~is_clone0, 2002, "S1 BoutB Col5")
    t1 = _run_homing_test(is_clone0, 2501, "Test 1 Zero-Bridge Homing (10s)", 10000.0)

    print("\n--- Stage 2 Reversal (Continuous overwrite, exact 180° swap!) ---")
    b2a = _run_contact_bout(1, ~is_clone0, 3001, "S2 BoutA Col1")
    b2b = _run_contact_bout(5, is_clone0, 3002, "S2 BoutB Col5")
    t2 = _run_homing_test(~is_clone0, 3501, "Test 2 Zero-Bridge Rev Homing (10s)", 10000.0)

    arms_out: dict[str, Any] = {}
    print(f"\n{'Arm (N=8, ZERO BRIDGE)':24s} | {'dW_S1':>5s} {'dW_S2':>5s} | {'HCos1':>6s} {'HCos2':>6s} | {'PI_ds1':>6s} {'PI_ds2':>6s} | {'PI_dw1':>6s} {'PI_dw2':>6s} | {'FC_c1':>6s} {'FC_c2':>6s}")
    for ai, nm in enumerate(AR_ARMS):
        sl = slice(ai * K_B, (ai + 1) * K_B)
        rec = {
            "dW_s1": float(np.mean(t1["dW_per_fly"][sl])), "dW_s2": float(np.mean(t2["dW_per_fly"][sl])),
            "heading_cos1": t1["heading_cos"][sl], "heading_cos2": t2["heading_cos"][sl],
            "pi_dist1": t1["pi_dist"][sl], "pi_dist2": t2["pi_dist"][sl],
            "pi_dwell1": t1["pi_dwell"][sl], "pi_dwell2": t2["pi_dwell"][sl],
            "fc2_cos1": t1["fc2_cos_tgt"][sl], "fc2_cos2": t2["fc2_cos_tgt"][sl],
            "fc2_R1_mean": float(np.mean(t1["fc2_R"][sl])), "fc2_R2_mean": float(np.mean(t2["fc2_R"][sl])),
            "hcos1_mean": float(np.mean(t1["heading_cos"][sl])), "hcos2_mean": float(np.mean(t2["heading_cos"][sl])),
            "pds1_mean": float(np.mean(t1["pi_dist"][sl])), "pds2_mean": float(np.mean(t2["pi_dist"][sl])),
            "pdw1_mean": float(np.mean(t1["pi_dwell"][sl])), "pdw2_mean": float(np.mean(t2["pi_dwell"][sl])),
            "fc_c1_mean": float(np.mean(t1["fc2_cos_tgt"][sl])), "fc_c2_mean": float(np.mean(t2["fc2_cos_tgt"][sl])),
        }
        arms_out[nm] = rec
        print(f"  {nm:22s} | {rec['dW_s1']:5.3f} {rec['dW_s2']:5.3f} | {rec['hcos1_mean']:+6.3f} {rec['hcos2_mean']:+6.3f} | {rec['pds1_mean']:+6.3f} {rec['pds2_mean']:+6.3f} | {rec['pdw1_mean']:+6.3f} {rec['pdw2_mean']:+6.3f} | {rec['fc_c1_mean']:+6.3f} {rec['fc_c2_mean']:+6.3f}")

    # Welch tests: Intact vs Frozen, Odor_Only_NoTaste, Shuffled_FC2_Cols
    stats: dict[str, Any] = {}
    intact = arms_out["FB1H_GoalWriter_Intact"]
    for ref in ("Frozen", "Odor_Only_NoTaste", "Shuffled_FC2_Cols"):
        r = arms_out[ref]
        stats[f"Intact_vs_{ref}"] = {
            "hcos1": rtx._welch_d(intact["heading_cos1"], r["heading_cos1"]),
            "hcos2": rtx._welch_d(intact["heading_cos2"], r["heading_cos2"]),
            "pi_dist1": rtx._welch_d(intact["pi_dist1"], r["pi_dist1"]),
            "pi_dist2": rtx._welch_d(intact["pi_dist2"], r["pi_dist2"]),
            "pi_dwell1": rtx._welch_d(intact["pi_dwell1"], r["pi_dwell1"]),
            "pi_dwell2": rtx._welch_d(intact["pi_dwell2"], r["pi_dwell2"]),
        }
        s = stats[f"Intact_vs_{ref}"]
        print(f"  [vs {ref:18s}] HCos1={s['hcos1']['delta']:+.3f}(p={s['hcos1']['p']:.2e}) HCos2={s['hcos2']['delta']:+.3f}(p={s['hcos2']['p']:.2e}) | ds1={s['pi_dist1']['delta']:+.3f}(p={s['pi_dist1']['p']:.2e}) ds2={s['pi_dist2']['delta']:+.3f}(p={s['pi_dist2']['p']:.2e})")

    vf, vs = stats["Intact_vs_Frozen"], stats["Intact_vs_Shuffled_FC2_Cols"]
    g_pass = bool(
        vf["hcos1"]["p"] < 0.01 and vf["hcos1"]["delta"] > 0
        and vf["hcos2"]["p"] < 0.01 and vf["hcos2"]["delta"] > 0
        and vs["hcos1"]["p"] < 0.01 and vs["hcos1"]["delta"] > 0
        and vs["hcos2"]["p"] < 0.01 and vs["hcos2"]["delta"] > 0
        and vf["pi_dist1"]["p"] < 0.01 and vf["pi_dist1"]["delta"] > 0
        and vf["pi_dist2"]["p"] < 0.01 and vf["pi_dist2"]["delta"] > 0
        and vs["pi_dist1"]["p"] < 0.01 and vs["pi_dist1"]["delta"] > 0
        and vs["pi_dist2"]["p"] < 0.01 and vs["pi_dist2"]["delta"] > 0
    )
    print(f"\n[G_A3_4_GoalMemory] {'PASS' if g_pass else 'FAIL'} | Odor_Only dW_S1={arms_out['Odor_Only_NoTaste']['dW_s1']:.4f}, dW_S2={arms_out['Odor_Only_NoTaste']['dW_s2']:.4f}")

    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    out = {
        "experiment": "exp_a3_12_goal_memory_2d_arena",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": peak_vram,
        "B": B, "N_per_arm": K_B, "steer_mbon_bridge": 0.0, "direct_fc2_poisson_hz": 0.0, "direct_fb1h_poisson_hz": 0.0,
        "bias_cx_hz": bias_cx, "tonic_g": TONIC_G,
        "bouts": {"S1A": b1a, "S1B": b1b, "S2A": b2a, "S2B": b2b},
        "arms": arms_out, "stats": stats,
        "gate_G_A3_4_GoalMemory": "PASS" if g_pass else "FAIL",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.5), dpi=140)
    fig.suptitle(f"Exp A3-12 (G_A3_4 Goal Memory, B={B}, N={K_B}/arm) — Zero-Bridge 2D Homing via Endogenous FB1H", fontsize=11.2, fontweight="bold")
    acol = {"Frozen": "#64748b", "Odor_Only_NoTaste": "#f59e0b", "FB1H_GoalWriter_Intact": "#059669", "Shuffled_FC2_Cols": "#dc2626"}

    def _draw_bg(ax_t, title_t, swapped=False):
        ax_t.add_patch(plt.Circle((0, 0), AR_R, fill=False, color="#111827", lw=1.4))
        cNE = "#dc2626" if swapped else "#059669"; cSW = "#059669" if swapped else "#dc2626"
        ax_t.add_patch(plt.Circle(NE_XY, CORE_R, color=cNE, alpha=0.16, label="NE +45° (Rew)" if not swapped else "NE +45° (Pun)"))
        ax_t.add_patch(plt.Circle(SW_XY, CORE_R, color=cSW, alpha=0.16, label="SW −135° (Pun)" if not swapped else "SW −135° (Rew)"))
        ax_t.set_xlim(-98, 98); ax_t.set_ylim(-98, 98); ax_t.set_aspect("equal")
        ax_t.set_title(title_t, fontsize=10); ax_t.set_xlabel("x (mm)"); ax_t.set_ylabel("y (mm)")

    _draw_bg(axes[0, 0], "Test 1 Homing (Clone-0: NE=Sugar, SW=Bitter)", False)
    _draw_bg(axes[0, 1], "Test 2 Reversal Homing (Clone-0: SW=NEW Sugar)", True)
    for ai, nm in enumerate(AR_ARMS):
        for off in range(0, K_B, 2):  # Clone-0 lanes
            bi = ai * K_B + off
            axes[0, 0].plot(t1["x_hist"][:, bi], t1["y_hist"][:, bi], color=acol[nm], lw=1.2, alpha=0.82, label=nm if off == 0 else None)
            axes[0, 1].plot(t2["x_hist"][:, bi], t2["y_hist"][:, bi], color=acol[nm], lw=1.2, alpha=0.82, label=nm if off == 0 else None)
    axes[0, 0].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 0].legend(fontsize=7.2, loc="upper left")
    axes[0, 1].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 1].legend(fontsize=7.2, loc="upper left")

    xl = np.arange(len(AR_ARMS))
    axes[1, 0].bar(xl - 0.18, [arms_out[a]["hcos1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="Test 1 Heading Cos")
    axes[1, 0].bar(xl + 0.18, [arms_out[a]["hcos2_mean"] for a in AR_ARMS], 0.36, color="#059669", label="Test 2 Heading Cos")
    axes[1, 0].axhline(0, color="#111", lw=0.8)
    axes[1, 0].set_xticks(xl); axes[1, 0].set_xticklabels([a.replace("_", "\n") for a in AR_ARMS], fontsize=8.0)
    axes[1, 0].set_ylabel("Mean cos(θ − target)"); axes[1, 0].set_title("Native DNa02 Heading Alignment (steer_mbon=0)"); axes[1, 0].legend(); axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(xl - 0.18, [arms_out[a]["pds1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="Test 1 PI_dist")
    axes[1, 1].bar(xl + 0.18, [arms_out[a]["pds2_mean"] for a in AR_ARMS], 0.36, color="#7c3aed", label="Test 2 PI_dist")
    axes[1, 1].axhline(0, color="#111", lw=0.8)
    axes[1, 1].set_xticks(xl); axes[1, 1].set_xticklabels([a.replace("_", "\n") for a in AR_ARMS], fontsize=8.0)
    axes[1, 1].set_ylabel("Continuous Distance PI"); axes[1, 1].set_title("Zero-Bridge Behavioral Distance PI"); axes[1, 1].legend(); axes[1, 1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)

    print(f"[DONE] {out['wall_sec']:.1f} s ({out['wall_sec']/60:.1f} min) | Peak VRAM={peak_vram:.1f} MB | Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
