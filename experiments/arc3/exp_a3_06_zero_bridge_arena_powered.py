"""Arc 3A Gate G_A3_4 (Powered): Zero-Bridge 2D Closed-Loop Arena (FlyWire v783, B=64).

Fixes the three power/design defects diagnosed in Suite B (run_phase3_rtx.py):
  1. Balanced olfactory-gustatory conditioning (just like Tully-Quinn T-maze):
     Every fly receives EXACTLY 3.0 s of Odor_A + US and 3.0 s of Odor_B + US
     (counterbalanced Clone-0/Clone-1, realistic 180L/40R or 110L/110R sensory
     plume + 100 Hz aMe12/26/20 visual VPNs + co-aligned EPG/hDelta), eliminating
     sparse-foraging luck where some flies barely touched Sugar/Bitter (which capped
     Suite B's MBON separation at ~0.06).
  2. Double statistical power: B=64 (N=16 flies/arm across all 4 plasticity policies;
     still < 1.2 GB VRAM on 12 GB RTX 5070 Ti!).
  3. Anti-capture behavioral readouts alongside classic dwell PI:
     Clean 10 s free-choice tests (us_on=False, plastic frozen, ZERO readout bridge
     steer_mbon=0.0, ZERO direct FC2 Poisson) report:
       - PI_dwell  = (f_CS+ - f_CS-) / (f_CS+ + f_CS- + 1e-6)
       - PI_dist   = (mean_d_CS- - mean_d_CS+) / (mean_d_CS- + mean_d_CS+ + 1e-6)
       - First-entry fraction (which core each fly reached first)
       - MBON Acq/Rev scores with sign aligned to exp_a3_04 (score = (r_ppl1-r_pam)/(r_ppl1+r_pam+1);
         positive Acq/Rev means CS+ > CS- matching PAM_dom↓ / PPL1_dom↑).

Anti-cheating charter: @torch.no_grad() everywhere, steer_mbon=0.0, direct_fc2_poisson_hz=0.0,
zero plume-coordinate leak, exact symmetric DNa02 baseline calibration subtracted identically
across all 4 arms.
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
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3" / "phase3_rtx"
AR_ARMS = ["frozen", "keyed_bidir_nogate", "keyed_valence_pe", "keyed_local_mbon_pe"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Arc 3A G_A3_4 Powered Zero-Bridge 2D Arena")
    ap.add_argument("--b-arena", type=int, default=64)
    ap.add_argument("--cond-ms", type=float, default=3000.0, help="Per-odor conditioning duration (ms)")
    ap.add_argument("--test-ms", type=float, default=10000.0, help="Free-choice test duration (ms)")
    ap.add_argument("--eta", type=float, default=4.5e-2)
    args = ap.parse_args()

    B = args.b_arena
    assert B % 4 == 0 and B >= 8
    K_B = B // 4
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print(f"EXP A3-06 (G_A3_4 POWERED): ZERO-BRIDGE 2D ARENA (FlyWire v783, B={B}, N={K_B}/arm)")
    print("=" * 96)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    rtx.verify_landmarks(fw, v7, "FlyWire_v783")

    N_fw = fw.n_neurons
    d2l_fw, d2r_fw = int(v7["dna02_l"]), int(v7["dna02_r"])
    epg_fw_cols = {int(k): v for k, v in v7["epg_cols"].items()}
    hj_fw = {int(k): v for k, v in v7["hdelta"]["hDeltaJ_cols"].items()}
    hcg_fw = {
        c: (
            list(v7["hdelta"]["hDeltaH_cols"].get(str(c), []))
            + list(v7["hdelta"]["hDeltaC_cols"].get(str(c), []))
            + list(v7["hdelta"]["hDeltaG_cols"].get(str(c), []))
        )
        for c in range(8)
    }
    all_fc2_fw = sorted(set(i for v in v7["fc2_cols"].values() for i in v))

    oA_L, oA_R = v7["odor_a"]["L"], v7["odor_a"]["R"]
    oB_L, oB_R = v7["odor_b"]["L"], v7["odor_b"]["R"]
    vis_L_fw, vis_R_fw = v7["vis_l"], v7["vis_r"]

    kc_m_fw = np.zeros(N_fw, dtype=bool); kc_m_fw[fw.kc_idx] = True
    mb_m_fw = np.zeros(N_fw, dtype=bool); mb_m_fw[fw.mbon_idx] = True
    pm_fw = kc_m_fw[fw.pre_arr] & mb_m_fw[fw.post_arr]
    W_f_fw = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N_fw, ~pm_fw, rtx.DEVICE)
    pe_fw = rtx.PlasticEdgeSet(
        torch.from_numpy(fw.pre_arr[pm_fw].astype(np.int64)).to(rtx.DEVICE),
        torch.from_numpy(fw.post_arr[pm_fw].astype(np.int64)).to(rtx.DEVICE),
        torch.from_numpy((fw.cnt_arr[pm_fw] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE),
        B,
    )

    all_epg_fw = sorted(set(i for v in epg_fw_cols.values() for i in v))
    all_hcg_fw = sorted(set(i for v in hcg_fw.values() for i in v))
    all_hj_fw = sorted(set(i for v in hj_fw.values() for i in v))
    all_poi_b = sorted(set(
        oA_L + oA_R + oB_L + oB_R + vis_L_fw + vis_R_fw
        + all_epg_fw + all_hcg_fw + all_hj_fw
        + fw.sugar_idx + fw.bitter_idx + fw.pam_dan_top40 + fw.ppl1_dan_idx
    ))
    assert len(set(all_poi_b) & set(all_fc2_fw)) == 0, "ZERO direct Poisson allowed on FC2!"
    bpos = {i: p for p, i in enumerate(all_poi_b)}
    poi_b_t = torch.tensor(all_poi_b, dtype=torch.int64, device=rtx.DEVICE)

    def _pt(lst):
        return torch.tensor([bpos[i] for i in lst], dtype=torch.int64, device=rtx.DEVICE)

    p_oAL, p_oAR, p_oBL, p_oBR = _pt(oA_L), _pt(oA_R), _pt(oB_L), _pt(oB_R)
    p_vis = _pt(vis_L_fw + vis_R_fw)
    p_sug, p_bit = _pt(fw.sugar_idx), _pt(fw.bitter_idx)
    p_pam, p_ppl1 = _pt(fw.pam_dan_top40), _pt(fw.ppl1_dan_idx)
    epg_pos_by_c = {c: _pt(epg_fw_cols[c]) for c in range(8)}
    hcg_pos_by_c = {c: _pt(hcg_fw[c]) for c in range(8) if hcg_fw[c]}
    hj_pos_by_c = {c: _pt(hj_fw[c]) for c in range(8) if hj_fw[c]}
    fwd_t_fw = torch.tensor(rtx.FWD_DN_V783, dtype=torch.int64, device=rtx.DEVICE)
    pam_dom_t = torch.tensor(fw.pam_dom_idx, dtype=torch.int64, device=rtx.DEVICE)
    ppl1_dom_t = torch.tensor(fw.ppl1_dom_idx, dtype=torch.int64, device=rtx.DEVICE)

    pol_b = [a for a in AR_ARMS for _ in range(K_B)]
    is_clone0 = torch.tensor([(b % K_B) % 2 == 0 for b in range(B)], dtype=torch.bool, device=rtx.DEVICE)

    sim_b = rtx.LIFSimulator(N_fw, B, W_f_fw, rtx.LIFParams(w_syn=0.275, t_delay=1.8), pe_fw, rtx.DEVICE, seed=42)
    apl_b = rtx.GradedAPLFeedback(
        N_fw, B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
        0.275, 0.002, 5.0, 0.1, rtx.DEVICE,
    )
    mb_b = rtx.MBKeyedPlasticity(
        pe_fw, N_fw, fw.pam_dan_top40, fw.ppl1_dan_idx, fw.pam_dom_idx, fw.ppl1_dom_idx,
        pol_b, eta=args.eta, d_pam_base=0.05, d_ppl1_base=0.10,
    )
    hom_b = rtx.SoftEINormBank(pe_fw, N_fw, alpha_norm=0.5, active_mask=[p != "frozen" for p in pol_b])

    col_angles = torch.arange(8, dtype=torch.float32, device=rtx.DEVICE) * (math.pi / 4.0)
    ref_val_i = sim_b.params.ref_steps

    def _fill_cx_coaligned(rbuf: torch.Tensor, theta_rad: torch.Tensor) -> None:
        for c in range(8):
            w_bump = (0.5 * (1.0 + torch.cos(col_angles[c] - theta_rad))) ** 2
            e_r = 2.0 + 138.0 * w_bump
            rbuf[epg_pos_by_c[c], :] = e_r.unsqueeze(0)
            if c in hcg_pos_by_c:
                rbuf[hcg_pos_by_c[c], :] = e_r.unsqueeze(0)
            if c in hj_pos_by_c:
                rbuf[hj_pos_by_c[c], :] = (20.0 * w_bump).unsqueeze(0)

    def _set_ref(rb: torch.Tensor) -> None:
        sim_b.ref_steps_nb.index_copy_(
            0, poi_b_t,
            torch.where(rb > 0.0, torch.zeros_like(rb, dtype=torch.int32), torch.full_like(rb, ref_val_i, dtype=torch.int32)),
        )

    @torch.no_grad()
    def _calib_b(pl, pr, sd: int) -> float:
        sim_b.reset_state(); apl_b.reset(); sim_b.rng.manual_seed(sd)
        rb = torch.zeros((len(all_poi_b), B), device=rtx.DEVICE)
        rb[pl, :] = 110.0; rb[pr, :] = 110.0; rb[p_vis, :] = 100.0
        _fill_cx_coaligned(rb, torch.zeros(B, device=rtx.DEVICE))
        _set_ref(rb)
        prob = (rb * 0.0001).clamp(0.0, 1.0)
        cl = torch.zeros(B, device=rtx.DEVICE); cr = torch.zeros(B, device=rtx.DEVICE)
        for _ in range(8000):
            apl_b.inject_into_g(sim_b.g); spk = sim_b.step(poi_b_t, prob); apl_b.update(spk)
            cl.add_(spk[d2l_fw].float()); cr.add_(spk[d2r_fw].float())
        return float((cl - cr).mean().item() / 0.8)

    @torch.no_grad()
    def _run_condition_bout(odor_name: str, pl, pr, odor_is_sugar_vec: torch.Tensor, dur_ms: float, sd: int, desc: str) -> None:
        """Tully-Quinn balanced paired odor + gustatory US conditioning (ZERO drift, 100% equal exposure)."""
        sim_b.reset_state(); apl_b.reset(); sim_b.rng.manual_seed(sd); mb_b.reset_traces()
        rb = torch.zeros((len(all_poi_b), B), device=rtx.DEVICE)
        rb[pl, :] = 150.0; rb[pr, :] = 150.0; rb[p_vis, :] = 100.0
        _fill_cx_coaligned(rb, torch.zeros(B, device=rtx.DEVICE))
        sf = odor_is_sugar_vec.float()
        bf = 1.0 - sf
        rb[p_sug, :] = sf * 100.0; rb[p_pam, :] = sf * 150.0
        rb[p_bit, :] = bf * 100.0; rb[p_ppl1, :] = bf * 150.0
        _set_ref(rb)
        prob = (rb * 0.0001).clamp(0.0, 1.0)
        n_steps = int(round(dur_ms / sim_b.params.dt))
        for sg in rtx._tqdm(range(1, n_steps + 1), desc=f"Cond {desc} ({odor_name})", leave=False):
            apl_b.inject_into_g(sim_b.g)
            spk = sim_b.step(poi_b_t, prob)
            apl_b.update(spk)
            mb_b.update(spk)
            hom_b.apply(sg)

    @torch.no_grad()
    def _run_mbon_probe(sd: int, dur_ms: float = 500.0) -> dict[str, list[float]]:
        """score = (r_ppl1 - r_pam)/(r_ppl1 + r_pam + 1). Matches exp_a3_04: Real_Reward -> PAM↓, PPL1↑ -> higher score."""
        n_steps = int(round(dur_ms / sim_b.params.dt))
        t_sec = dur_ms / 1000.0
        n_p, n_l = int(pam_dom_t.numel()), int(ppl1_dom_t.numel())
        scores: dict[str, list[float]] = {}
        for ci, (cname, pl, pr) in enumerate([("Odor_A", p_oAL, p_oAR), ("Odor_B", p_oBL, p_oBR)]):
            sim_b.reset_state(); apl_b.reset(); sim_b.rng.manual_seed(sd + 37 * ci)
            rb = torch.zeros((len(all_poi_b), B), device=rtx.DEVICE)
            rb[pl, :] = 110.0; rb[pr, :] = 110.0; rb[p_vis, :] = 100.0
            _fill_cx_coaligned(rb, torch.zeros(B, device=rtx.DEVICE))
            _set_ref(rb)
            prob = (rb * 0.0001).clamp(0.0, 1.0)
            cp = torch.zeros(B, device=rtx.DEVICE); cl = torch.zeros(B, device=rtx.DEVICE)
            for _ in range(n_steps):
                apl_b.inject_into_g(sim_b.g); spk = sim_b.step(poi_b_t, prob); apl_b.update(spk)
                sf = spk.float()
                cp.add_(sf.index_select(0, pam_dom_t).sum(0))
                cl.add_(sf.index_select(0, ppl1_dom_t).sum(0))
            rp = cp / (n_p * t_sec); rl = cl / (n_l * t_sec)
            scores[cname] = [float(x) for x in ((rl - rp) / (rl + rp + 1.0)).cpu().tolist()]
        return scores

    AR_R, SIGMA, CORE_R, ANT_SPAN, ANT_ANG = 85.0, 28.0, 24.0, 10.0, math.radians(45.0)
    CTRL_MS, CTRL_STEPS, DT_S = 20.0, 200, 0.020
    K_TURN, V_BASE, R_FWD_REF = 0.14, 24.0, 35.0
    DEC_DN, ALP_DN = math.exp(-0.1 / 100.0), 1000.0 / 100.0
    rbuf_b = torch.zeros((len(all_poi_b), B), device=rtx.DEVICE)

    @torch.no_grad()
    def _run_free_choice_test(dur_ms: float, a_is_sugar_vec: torch.Tensor, seed_v: int, desc: str) -> dict[str, Any]:
        """PURE ZERO-BRIDGE closed-loop free-choice test (us_on=False, plastic frozen, steer_mbon=0.0)."""
        ar_rng = torch.Generator(device=rtx.DEVICE).manual_seed(seed_v)
        x = torch.zeros(B, device=rtx.DEVICE); y = torch.zeros(B, device=rtx.DEVICE)
        # Share identical initial headings across the 4 arms (variance reduction, 100% fair!)
        th_arm = torch.rand(K_B, generator=ar_rng, device=rtx.DEVICE) * (2.0 * math.pi) - math.pi
        theta = th_arm.repeat(4)

        sim_b.reset_state(); apl_b.reset(); sim_b.rng.manual_seed(seed_v)
        rL = torch.zeros(B, device=rtx.DEVICE); rR = torch.zeros(B, device=rtx.DEVICE); rF = torch.zeros(B, device=rtx.DEVICE)
        cntA = torch.zeros(B, device=rtx.DEVICE); cntB = torch.zeros(B, device=rtx.DEVICE)
        sum_dA = torch.zeros(B, device=rtx.DEVICE); sum_dB = torch.zeros(B, device=rtx.DEVICE)
        first_entry = torch.zeros(B, dtype=torch.int8, device=rtx.DEVICE)  # +1=A first, -1=B first, 0=none

        n_ctrl = int(round(dur_ms / CTRL_MS))
        xs_hist = np.zeros((n_ctrl + 1, B), dtype=np.float32)
        ys_hist = np.zeros((n_ctrl + 1, B), dtype=np.float32)

        for ci in rtx._tqdm(range(n_ctrl), desc=desc, leave=False):
            lx = x + ANT_SPAN * torch.cos(theta + ANT_ANG); ly = y + ANT_SPAN * torch.sin(theta + ANT_ANG)
            rx = x + ANT_SPAN * torch.cos(theta - ANT_ANG); ry = y + ANT_SPAN * torch.sin(theta - ANT_ANG)
            cAL = torch.exp(-((lx + 35.0) ** 2 + ly ** 2) / (2.0 * SIGMA ** 2))
            cAR = torch.exp(-((rx + 35.0) ** 2 + ry ** 2) / (2.0 * SIGMA ** 2))
            cBL = torch.exp(-((lx - 35.0) ** 2 + ly ** 2) / (2.0 * SIGMA ** 2))
            cBR = torch.exp(-((rx - 35.0) ** 2 + ry ** 2) / (2.0 * SIGMA ** 2))
            dA = torch.hypot(x + 35.0, y); dB = torch.hypot(x - 35.0, y)
            inA = dA <= CORE_R; inB = dB <= CORE_R
            cntA.add_(inA.float()); cntB.add_(inB.float())
            sum_dA.add_(dA); sum_dB.add_(dB)
            none_yet = first_entry == 0
            first_entry = torch.where(none_yet & inA, torch.ones_like(first_entry), first_entry)
            first_entry = torch.where((first_entry == 0) & inB, -torch.ones_like(first_entry), first_entry)

            rbuf_b.zero_()
            rbuf_b[p_oAL, :] = cAL * 180.0; rbuf_b[p_oAR, :] = cAR * 180.0
            rbuf_b[p_oBL, :] = cBL * 180.0; rbuf_b[p_oBR, :] = cBR * 180.0
            rbuf_b[p_vis, :] = 100.0
            _fill_cx_coaligned(rbuf_b, theta)
            _set_ref(rbuf_b)
            prob = (rbuf_b * 0.0001).clamp(0.0, 1.0)
            for _s in range(CTRL_STEPS):
                apl_b.inject_into_g(sim_b.g); spk = sim_b.step(poi_b_t, prob); apl_b.update(spk)
                sf = spk.float()
                rL.mul_(DEC_DN).add_(sf[d2l_fw], alpha=ALP_DN)
                rR.mul_(DEC_DN).add_(sf[d2r_fw], alpha=ALP_DN)
                rF.mul_(DEC_DN).add_(sf.index_select(0, fwd_t_fw).mean(0), alpha=ALP_DN)

            # PURE NATIVE DNa02 (L - R) STEERING — ZERO READOUT BRIDGE!
            cAm = 0.5 * (cAL + cAR); cBm = 0.5 * (cBL + cBR); ctot = cAm + cBm + 1e-6
            b_off = (cAm * bias_oA + cBm * bias_oB) / ctot
            om = K_TURN * ((rL - rR) - b_off * ctot.clamp(0.0, 1.0))
            spd = V_BASE * (0.35 + 0.65 * (rF / R_FWD_REF)).clamp(0.15, 1.8)
            # Paired exploratory noise across arms for clean paired sensitivity
            n_arm = torch.randn(K_B, generator=ar_rng, device=rtx.DEVICE) * (0.35 * math.sqrt(DT_S))
            theta = theta + om * DT_S + n_arm.repeat(4)
            x = x + spd * torch.cos(theta) * DT_S; y = y + spd * torch.sin(theta) * DT_S
            rad = torch.hypot(x, y)
            hit = rad > AR_R
            if bool(hit.any().item()):
                x = torch.where(hit, x * (AR_R / rad.clamp(min=1e-6)), x)
                y = torch.where(hit, y * (AR_R / rad.clamp(min=1e-6)), y)
                theta = torch.where(hit, theta + math.pi, theta)
            xs_hist[ci + 1] = x.cpu().numpy()
            ys_hist[ci + 1] = y.cpu().numpy()

        fA = (cntA / n_ctrl).cpu().numpy(); fB = (cntB / n_ctrl).cpu().numpy()
        mdA = (sum_dA / n_ctrl).cpu().numpy(); mdB = (sum_dB / n_ctrl).cpu().numpy()
        a_np = a_is_sugar_vec.cpu().numpy()
        fe_np = first_entry.cpu().numpy()
        pi_dwell = np.where(a_np, fA - fB, fB - fA) / (fA + fB + 1e-6)
        pi_dist = np.where(a_np, mdB - mdA, mdA - mdB) / (mdA + mdB + 1e-6)
        fe_rew = np.where(fe_np == 0, 0.0, np.where(a_np, fe_np, -fe_np).astype(np.float64))
        return {
            "frac_A": fA.tolist(), "frac_B": fB.tolist(),
            "mean_dA": mdA.tolist(), "mean_dB": mdB.tolist(),
            "pi_dwell": pi_dwell.tolist(), "pi_dist": pi_dist.tolist(), "first_entry_rew": fe_rew.tolist(),
            "x_hist": xs_hist, "y_hist": ys_hist,
        }

    # --- Execute Protocol ---
    bias_oA = _calib_b(p_oAL, p_oAR, 801)
    bias_oB = _calib_b(p_oBL, p_oBR, 802)
    print(f"Symmetric DNa02 L-bias (110/110 + vis100 + co-aligned EPG/hDelta): Odor_A={bias_oA:+.2f} Hz | Odor_B={bias_oB:+.2f} Hz")

    # Stage 1 Acquisition (Balanced 3s Odor_A + 3s Odor_B, Clone-0: A=Sug/B=Bit, Clone-1: B=Sug/A=Bit)
    _run_condition_bout("Odor_A", p_oAL, p_oAR, is_clone0, args.cond_ms, 2001, "S1 Acq")
    _run_condition_bout("Odor_B", p_oBL, p_oBR, ~is_clone0, args.cond_ms, 2002, "S1 Acq")
    p1 = _run_mbon_probe(2501, 500.0)
    t1 = _run_free_choice_test(args.test_ms, is_clone0, 2801, f"Test 1 Free Choice ({args.test_ms/1000:.0f}s, US OFF)")

    # Stage 2 Reversal (Balanced 3s Odor_A + 3s Odor_B, SWAPPED!)
    _run_condition_bout("Odor_A", p_oAL, p_oAR, ~is_clone0, args.cond_ms, 3001, "S2 Rev")
    _run_condition_bout("Odor_B", p_oBL, p_oBR, is_clone0, args.cond_ms, 3002, "S2 Rev")
    p2 = _run_mbon_probe(3501, 500.0)
    t2 = _run_free_choice_test(args.test_ms, ~is_clone0, 3801, f"Test 2 Rev Choice ({args.test_ms/1000:.0f}s, US OFF)")

    # Corrected sign matching exp_a3_04: positive = CS+ > CS- (PAM↓, PPL1↑)
    c0_np = is_clone0.cpu().numpy()
    p1_A, p1_B = np.array(p1["Odor_A"]), np.array(p1["Odor_B"])
    p2_A, p2_B = np.array(p2["Odor_A"]), np.array(p2["Odor_B"])
    mbon_acq_all = np.where(c0_np, p1_A - p1_B, p1_B - p1_A)
    mbon_rev_all = np.where(~c0_np, p2_A - p2_B, p2_B - p2_A)

    arms_out = {}
    print(f"\n{'Arm (N='+str(K_B)+', ZERO BRIDGE)':24s} | {'PI_dw1':>7s} {'PI_dw2':>7s} | {'PI_ds1':>7s} {'PI_ds2':>7s} | {'FE1':>6s} {'FE2':>6s} | {'MB_Acq':>7s} {'MB_Rev':>7s}")
    for ai, nm in enumerate(AR_ARMS):
        sl = slice(ai * K_B, (ai + 1) * K_B)
        dw1, dw2 = np.array(t1["pi_dwell"][sl]), np.array(t2["pi_dwell"][sl])
        ds1, ds2 = np.array(t1["pi_dist"][sl]), np.array(t2["pi_dist"][sl])
        fe1, fe2 = np.array(t1["first_entry_rew"][sl]), np.array(t2["first_entry_rew"][sl])
        ma, mr = mbon_acq_all[sl], mbon_rev_all[sl]
        arms_out[nm] = {
            "pi_dwell1": dw1.tolist(), "pi_dwell2": dw2.tolist(),
            "pi_dist1": ds1.tolist(), "pi_dist2": ds2.tolist(),
            "first_entry1": fe1.tolist(), "first_entry2": fe2.tolist(),
            "mbon_acq": ma.tolist(), "mbon_rev": mr.tolist(),
            "pi_dwell1_mean": float(dw1.mean()), "pi_dwell2_mean": float(dw2.mean()),
            "pi_dist1_mean": float(ds1.mean()), "pi_dist2_mean": float(ds2.mean()),
            "fe1_mean": float(fe1.mean()), "fe2_mean": float(fe2.mean()),
            "mbon_acq_mean": float(ma.mean()), "mbon_rev_mean": float(mr.mean()),
        }
        print(f"  {nm:22s} | {dw1.mean():+7.3f} {dw2.mean():+7.3f} | {ds1.mean():+7.3f} {ds2.mean():+7.3f} | {fe1.mean():+6.2f} {fe2.mean():+6.2f} | {ma.mean():+7.3f} {mr.mean():+7.3f}")

    stats = {}
    for arm_nm in AR_ARMS[1:]:
        stats[arm_nm] = {
            "dwell1_vs_fr": rtx._welch_d(arms_out[arm_nm]["pi_dwell1"], arms_out["frozen"]["pi_dwell1"]),
            "dwell2_vs_fr": rtx._welch_d(arms_out[arm_nm]["pi_dwell2"], arms_out["frozen"]["pi_dwell2"]),
            "dist1_vs_fr": rtx._welch_d(arms_out[arm_nm]["pi_dist1"], arms_out["frozen"]["pi_dist1"]),
            "dist2_vs_fr": rtx._welch_d(arms_out[arm_nm]["pi_dist2"], arms_out["frozen"]["pi_dist2"]),
            "mbon_acq_vs_fr": rtx._welch_d(arms_out[arm_nm]["mbon_acq"], arms_out["frozen"]["mbon_acq"]),
            "mbon_rev_vs_fr": rtx._welch_d(arms_out[arm_nm]["mbon_rev"], arms_out["frozen"]["mbon_rev"]),
        }
        s = stats[arm_nm]
        print(f"  [vs frozen] {arm_nm:20s}: dw1={s['dwell1_vs_fr']['delta']:+.3f}(p={s['dwell1_vs_fr']['p']:.3g}) dw2={s['dwell2_vs_fr']['delta']:+.3f}(p={s['dwell2_vs_fr']['p']:.3g}) | ds1={s['dist1_vs_fr']['delta']:+.3f}(p={s['dist1_vs_fr']['p']:.3g}) ds2={s['dist2_vs_fr']['delta']:+.3f}(p={s['dist2_vs_fr']['p']:.3g}) | MB_A={s['mbon_acq_vs_fr']['delta']:+.3f}(p={s['mbon_acq_vs_fr']['p']:.2e}) MB_R={s['mbon_rev_vs_fr']['delta']:+.3f}(p={s['mbon_rev_vs_fr']['p']:.2e})")

    lm = stats["keyed_local_mbon_pe"]
    g_dwell = (lm["dwell1_vs_fr"]["p"] < 0.01 and lm["dwell1_vs_fr"]["delta"] > 0) and (lm["dwell2_vs_fr"]["p"] < 0.01 and lm["dwell2_vs_fr"]["delta"] > 0)
    g_dist = (lm["dist1_vs_fr"]["p"] < 0.01 and lm["dist1_vs_fr"]["delta"] > 0) and (lm["dist2_vs_fr"]["p"] < 0.01 and lm["dist2_vs_fr"]["delta"] > 0)
    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    out = {
        "experiment": "exp_a3_06_zero_bridge_arena_powered",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": peak_vram,
        "B": B, "N_per_arm": K_B, "cond_ms_per_odor": args.cond_ms, "test_ms": args.test_ms,
        "steer_mbon_bridge": 0.0, "direct_fc2_poisson_hz": 0.0,
        "bias_oA": bias_oA, "bias_oB": bias_oB,
        "mbon_score_convention": "(r_ppl1-r_pam)/(r_ppl1+r_pam+1); acq/rev = CS+ minus CS- (exp_a3_04 aligned)",
        "arms": arms_out, "stats_vs_frozen": stats,
        "gate_G_A3_4_dwell": "PASS" if g_dwell else "FAIL",
        "gate_G_A3_4_dist": "PASS" if g_dist else "FAIL",
    }
    json_path = OUT_DIR / "exp_a3_06_zero_bridge_arena_powered.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.5), dpi=140)
    fig.suptitle(f"Exp A3-06 (G_A3_4 Powered, B={B}, N={K_B}/arm) — Zero-Bridge 2D Arena After Balanced Conditioning", fontsize=11.5, fontweight="bold")
    acol = {"frozen": "#64748b", "keyed_bidir_nogate": "#f59e0b", "keyed_valence_pe": "#2563eb", "keyed_local_mbon_pe": "#059669"}
    def _draw_bg(ax_t, title_t, swapped=False):
        ax_t.add_patch(plt.Circle((0, 0), AR_R, fill=False, color="#111827", lw=1.4))
        cA = "#dc2626" if swapped else "#059669"; cB = "#059669" if swapped else "#dc2626"
        ax_t.add_patch(plt.Circle((-35, 0), CORE_R, color=cA, alpha=0.16, label="Odor A (Rew)" if not swapped else "Odor A (Pun)"))
        ax_t.add_patch(plt.Circle((35, 0), CORE_R, color=cB, alpha=0.16, label="Odor B (Pun)" if not swapped else "Odor B (Rew)"))
        ax_t.set_xlim(-98, 98); ax_t.set_ylim(-98, 98); ax_t.set_aspect("equal")
        ax_t.set_title(title_t, fontsize=10); ax_t.set_xlabel("x (mm)"); ax_t.set_ylabel("y (mm)")
    _draw_bg(axes[0, 0], "Test 1 Tracks (Clone-0: A=Rew, B=Pun)", False)
    _draw_bg(axes[0, 1], "Test 2 Tracks (Clone-0: B=NEW Rew, A=Pun)", True)
    for ai, nm in enumerate(AR_ARMS):
        for off in range(0, min(K_B, 8), 2):
            bi = ai * K_B + off
            axes[0, 0].plot(t1["x_hist"][:, bi], t1["y_hist"][:, bi], color=acol[nm], lw=1.1, alpha=0.78, label=nm if off == 0 else None)
            axes[0, 1].plot(t2["x_hist"][:, bi], t2["y_hist"][:, bi], color=acol[nm], lw=1.1, alpha=0.78, label=nm if off == 0 else None)
    axes[0, 0].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 0].legend(fontsize=7.2, loc="upper left")
    axes[0, 1].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 1].legend(fontsize=7.2, loc="upper left")
    xl = np.arange(len(AR_ARMS))
    axes[1, 0].bar(xl - 0.18, [arms_out[a]["pi_dist1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="Test 1 PI_dist")
    axes[1, 0].bar(xl + 0.18, [arms_out[a]["pi_dist2_mean"] for a in AR_ARMS], 0.36, color="#059669", label="Test 2 PI_dist")
    axes[1, 0].axhline(0, color="#111", lw=0.8)
    axes[1, 0].set_xticks(xl); axes[1, 0].set_xticklabels(AR_ARMS, fontsize=8.0, rotation=10)
    axes[1, 0].set_ylabel("Continuous Distance PI (CS− − CS+)"); axes[1, 0].set_title("Behavioral Distance PI (steer_mbon=0.0)"); axes[1, 0].legend(); axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 1].bar(xl - 0.18, [arms_out[a]["mbon_acq_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="MBON Acq (CS+ − CS−)")
    axes[1, 1].bar(xl + 0.18, [arms_out[a]["mbon_rev_mean"] for a in AR_ARMS], 0.36, color="#7c3aed", label="MBON Rev (CS+ − CS−)")
    axes[1, 1].axhline(0, color="#111", lw=0.8)
    axes[1, 1].set_xticks(xl); axes[1, 1].set_xticklabels(AR_ARMS, fontsize=8.0, rotation=10)
    axes[1, 1].set_ylabel("MBON Valence Score"); axes[1, 1].set_title("Underlying MBON Learning (Probes 1 & 2)"); axes[1, 1].legend(); axes[1, 1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    png_path = OUT_DIR / "exp_a3_06_zero_bridge_arena_powered.png"
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[DONE] {out['wall_sec']:.1f} s ({out['wall_sec']/60:.1f} min) | Peak VRAM={peak_vram:.1f} MB | G_dwell={out['gate_G_A3_4_dwell']} | G_dist={out['gate_G_A3_4_dist']}")
    print(f"  Saved {json_path} & {png_path}")


if __name__ == "__main__":
    main()
