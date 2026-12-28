"""Exp A4-04a (G_4_4 Stage-2 Continuous Goal-Memory Reversal Arena, FlyWire v783, B=64, N=16/arm).

Clean Arc 4 upgrade of legacy exp_a3_12_goal_memory_2d_arena.py (which is left untouched)
applying ALL Mac Job 23B + 24B fixes:
  1. B=64, K_B=16 (N=16/arm, counterbalanced Clone-0 even / Clone-1 odd local lanes).
  2. RT-H2 fix: rv4.resolve_clean_grns_v783(fw) (20+20 100%-ACh GRNs, zero 5-HT bitter cells).
  3. RT-H3 fix: rv4.FullConnectomeGradedAPL(..., [0.0008] * B, ...) (zero direct CX/FB1H edges).
  4. Symmetric ceiling-aware FB1H gate + bounded homeostatic decay (active lanes only!):
       dg_rew = ((-delta_da - 15.0) / 30.0).clamp(0.0, 1.0)
       dg_pun = (( delta_da -  7.0) / 15.0).clamp(0.0, 1.0)
       dg = dg_rew - dg_pun
       bounds = [0.10, 2.0] * w_init
       soft decay = -0.005 * (w - w_init) inside active = (dg.abs() > 0) & (eta_vec > 0)
  5. Stage-1 land_steps=10000 (1.0 s), Stage-2 land_steps=20000 (2.0 s).
  6. Persists sat_lo_pct, sat_hi_pct, dw_rel_mean, HCos1/2, PI_dist1/2, PI_dwell1/2,
     fc2_cos1/2, fc2_R1/2, C0/C1 splits, clone_same_sign, Welch t/d/p, and max_loo_p.

Zero-bypass charter:
  - @torch.no_grad() everywhere (ZERO backpropagation).
  - steer_mbon = 0.0 (100% pure native DNa02 L-R steering during 2D homing).
  - ZERO direct Poisson on FB1H or FC2AB during BOTH contact writing and homing recall.
  - ZERO heading lookup tables: live pre-landing FB1H baseline r_da_base (100..300 ms).
  - Single identical scalar bias_cx subtracted identically from all 4 arms.
  - Continuous overwrite from Stage 1 into Stage 2 (no weight reset!).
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
if str(REPO_ROOT / "experiments" / "arc4") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc4"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import riverbed_v4 as rv4
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc4"
OUT_JSON = OUT_DIR / "exp_a4_04a_stage2_reversal_arena.json"
OUT_PNG = OUT_DIR / "exp_a4_04a_stage2_reversal_arena.png"

AR_ARMS = ["Frozen", "Odor_Only_NoTaste", "FB1H_GoalWriter_Intact", "Shuffled_FC2_Cols"]

# Verified 100% ACh IbSpsP wind/velocity drivers from Mac Job 15A (#531)
IBSPSP_L_V783 = [
    2434, 3057, 3192, 8835, 18722, 35832, 48314, 52612, 60383,
    68035, 78374, 82965, 110802, 110869, 111522, 118822, 125890,
]
IBSPSP_R_V783 = [
    2136, 11149, 20016, 27363, 41041, 55992, 56714,
    70424, 70602, 79643, 89324, 127486, 132595,
]


def _stats_with_clones(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    """Welch t/d/p (raw & clone-midpoint-centered), C0/C1 splits (even/odd), and max_loo_p."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.size == b.size and a.size % 2 == 0
    c0m = 0.5 * (float(a[0::2].mean()) + float(b[0::2].mean()))
    c1m = 0.5 * (float(a[1::2].mean()) + float(b[1::2].mean()))
    ac = a.copy(); bc = b.copy()
    ac[0::2] -= c0m; bc[0::2] -= c0m
    ac[1::2] -= c1m; bc[1::2] -= c1m
    wr = rtx._welch_d(a.tolist(), b.tolist())
    wc = rtx._welch_d(ac.tolist(), bc.tolist())
    c0_d = float(a[0::2].mean() - b[0::2].mean())
    c1_d = float(a[1::2].mean() - b[1::2].mean())
    return {
        "raw": wr,
        "cc": wc,
        "max_loo_p_raw": float(rv4.max_loo_p(a, b)),
        "max_loo_p_cc": float(rv4.max_loo_p(ac, bc)),
        "c0_a": float(a[0::2].mean()),
        "c1_a": float(a[1::2].mean()),
        "c0_b": float(b[0::2].mean()),
        "c1_b": float(b[1::2].mean()),
        "c0_delta": c0_d,
        "c1_delta": c1_d,
        "clone_same_sign": bool(c0_d * c1_d > 0.0),
    }


def _sat_metrics(w_eb: torch.Tensor, lo_e1: torch.Tensor, hi_e1: torch.Tensor, w0_e1: torch.Tensor, k_b: int) -> dict[str, list[float]]:
    tol = 1e-6 * w0_e1.clamp(min=1e-6)
    at_lo = (w_eb <= lo_e1 + tol).float().mean(dim=0).cpu().numpy() * 100.0
    at_hi = (w_eb >= hi_e1 - tol).float().mean(dim=0).cpu().numpy() * 100.0
    dw_rel = ((w_eb - w0_e1).abs() / w0_e1.clamp(min=1e-6)).mean(dim=0).cpu().numpy()
    return {
        "sat_lo_pct_by_arm": [float(at_lo[ai * k_b:(ai + 1) * k_b].mean()) for ai in range(4)],
        "sat_hi_pct_by_arm": [float(at_hi[ai * k_b:(ai + 1) * k_b].mean()) for ai in range(4)],
        "dw_rel_mean_by_arm": [float(dw_rel[ai * k_b:(ai + 1) * k_b].mean()) for ai in range(4)],
        "sat_lo_pct_per_fly": at_lo.tolist(),
        "sat_hi_pct_per_fly": at_hi.tolist(),
        "dw_rel_per_fly": dw_rel.tolist(),
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    B, K_B = 64, 16
    APL_GAIN = 0.0008
    ETA_MAG = 0.08
    DECAY_LAM = 0.005
    LO_MULT, HI_MULT = 0.10, 2.0
    REW_DZ, REW_SPAN = 15.0, 30.0
    PUN_DZ, PUN_SPAN = 7.0, 15.0
    S1_LAND_STEPS, S2_LAND_STEPS = 10000, 20000
    TONIC_G = 2.2

    print("=" * 98)
    print(f"EXP A4-04a (G_4_4 STAGE-2 REVERSAL): CLEAN ZERO-BRIDGE 2D HOMING (v783, B={B}, N={K_B}/arm)")
    print(f"  APL=FullConnectomeGradedAPL({APL_GAIN}) | GRNs=Clean 20+20 ACh | Bounds=[{LO_MULT}, {HI_MULT}]x | Decay={DECAY_LAM}")
    print(f"  Gate: Rew dz={REW_DZ}/span={REW_SPAN} [0,1] | Pun dz={PUN_DZ}/span={PUN_SPAN} [0,1] | S1={S1_LAND_STEPS/10000:.1f}s S2={S2_LAND_STEPS/10000:.1f}s")
    print("=" * 98)

    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    rtx.verify_landmarks(fw, v7, "FlyWire_v783")

    # RT-H2 fix: clean 20+20 100%-ACh Sugar/Bitter GRNs
    sugar_clean, bitter_clean = rv4.resolve_clean_grns_v783(fw)
    print(f"Clean ACh GRNs verified: Sugar={len(sugar_clean)}, Bitter={len(bitter_clean)} (zero 5-HT!)")

    N = fw.n_neurons
    d2l, d2r = int(v7["dna02_l"]), int(v7["dna02_r"])
    v7_10c = v7["m10c"]
    fb1h = v7_10c["fb1h"]["L"] + v7_10c["fb1h"]["R"]
    epg_cols = {int(k): v for k, v in v7["epg_cols"].items()}
    hdb_cols = {int(k): v for k, v in v7_10c["hdeltab_cols"].items()}
    pfnd_cols = {int(k): v for k, v in v7_10c["pfnd_cols_pb"].items()}
    hdab_cols = {int(k): v for k, v in v7["hdelta"]["hDelta_ab_pool_cols"].items()}
    fc2ab_cols = {
        int(c): [i for i in v if fw.id_to_ct.get(fw.ids[i], "") in ("FC2A", "FC2B")]
        for c, v in v7["fc2_cols"].items()
    }
    all_hd = sorted(set(i for v in hdab_cols.values() for i in v))
    all_fc = sorted(set(i for v in fc2ab_cols.values() for i in v))
    odor_a = v7["odor_a"]["L"] + v7["odor_a"]["R"]
    vis = v7["vis_l"] + v7["vis_r"]

    # Split real excitatory hDelta_ab -> FC2AB plastic synapses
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
    w0_col = pe_hd.w_init.unsqueeze(1)
    gbud = w0_col.expand(-1, B).sum(0, keepdim=True).clone()
    lo = (LO_MULT * pe_hd.w_init).unsqueeze(1)
    hi = (HI_MULT * pe_hd.w_init).unsqueeze(1)
    print(f"Plastic hDelta_ab -> FC2AB edges: {pe_hd.n_edges}")

    # Zero direct Poisson on FB1H or FC2AB!
    forbidden = set(fb1h + all_fc)
    sim = rtx.LIFSimulator(N, B, W_f, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_hd, rtx.DEVICE, seed=42)
    # RT-H3 fix: FullConnectomeGradedAPL at recommended gain 0.0008
    apl = rv4.FullConnectomeGradedAPL(
        N, B, fw.apl_l, fw.apl_r, fw.pre_raw, fw.post_raw, fw.cnt_raw,
        [APL_GAIN] * B, fw.w_syn, 5.0, 0.1, rtx.DEVICE,
    )
    print(f"FullConnectomeGradedAPL edges: in={apl.in_edge_count}, out={apl.out_edge_count}, gain={APL_GAIN}")

    hd_t = torch.tensor(all_hd, device=rtx.DEVICE)
    fc_t = torch.tensor(all_fc, device=rtx.DEVICE)
    fb_t = torch.tensor(fb1h, device=rtx.DEVICE)
    fwd_t = torch.tensor(rtx.FWD_DN_V783, dtype=torch.int64, device=rtx.DEVICE)
    hd_p = {i: p for p, i in enumerate(all_hd)}
    fc_p = {i: p for p, i in enumerate(all_fc)}
    pe_pre_p = torch.tensor([hd_p[int(u)] for u in pe_hd.pre_idx.cpu().numpy()], device=rtx.DEVICE)
    pe_post_p = torch.tensor([fc_p[int(v)] for v in pe_hd.post_idx.cpu().numpy()], device=rtx.DEVICE)

    # Per-fly column-shuffled index map for Arm 3 (Shuffled_FC2_Cols, lanes 3*K_B..4*K_B)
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

    # Counterbalance Clone-0 (even local lanes: S1 NE=Sugar, SW=Bitter) vs Clone-1 (odd: S1 SW=Sugar, NE=Bitter)
    is_clone0 = torch.tensor([(b % K_B) % 2 == 0 for b in range(B)], dtype=torch.bool, device=rtx.DEVICE)
    eta_vec = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
    eta_vec[K_B:] = ETA_MAG  # Arm 0 Frozen=0.0; Arms 1,2,3=ETA_MAG

    # Compact EPG Poisson indices for fast 2D arena loop
    all_epg = sorted(set(i for v in epg_cols.values() for i in v))
    assert len(set(all_epg) & forbidden) == 0
    epg_t = torch.tensor(all_epg, dtype=torch.int64, device=rtx.DEVICE)
    epg_pos = {i: p for p, i in enumerate(all_epg)}
    epg_pos_by_c = {
        c: torch.tensor([epg_pos[i] for i in epg_cols[c]], dtype=torch.int64, device=rtx.DEVICE)
        for c in range(8)
    }
    col_angles = torch.arange(8, dtype=torch.float32, device=rtx.DEVICE) * (math.pi / 4.0)

    # --- Step A: Symmetric DNa02 baseline calibration (bias_cx) ---
    def _calibrate_bias_cx() -> tuple[float, list[float]]:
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
        return float(np.mean(diffs)), diffs

    bias_cx, bias_cx_per_heading = _calibrate_bias_cx()
    print(f"Symmetric scalar bias_cx (8-heading mean, frozen, tonic_g={TONIC_G}): {bias_cx:+.2f} Hz")

    # --- Step B: Heading-adaptive endogenous FB1H contact bout (300ms pre + land_steps*0.1ms land) ---
    def _run_contact_bout(col_idx: int, col_is_sugar_vec: torch.Tensor, seed_v: int, label: str, land_steps: int) -> dict[str, Any]:
        ang_deg = col_idx * 45.0
        p_pre = torch.zeros((N, B), dtype=torch.float32, device=rtx.DEVICE)
        for i in odor_a: p_pre[i, :] = 150.0
        for i in vis: p_pre[i, :] = 100.0
        for i in IBSPSP_L_V783 + IBSPSP_R_V783: p_pre[i, :] = 120.0
        for c in range(8):
            for i in epg_cols.get(c, []): p_pre[i, :] = rtx._cos_bump(c, ang_deg, 140.0, 2.0)
            for i in pfnd_cols.get(c, []): p_pre[i, :] = rtx._cos_bump(c, ang_deg, 160.0, 0.0)
            for i in hdb_cols.get(c, []): p_pre[i, :] = rtx._cos_bump(c, ang_deg, 300.0, 0.0)

        p_land = p_pre.clone()
        sf = col_is_sugar_vec.float()
        bf = 1.0 - sf
        sf_t = sf.clone(); sf_t[K_B:2 * K_B] = 0.0  # Arm 1 Odor_Only_NoTaste
        bf_t = bf.clone(); bf_t[K_B:2 * K_B] = 0.0
        for i in sugar_clean: p_land[i, :] += sf_t * 100.0
        for i in fw.pam_dan_top40: p_land[i, :] += sf_t * 150.0
        for i in bitter_clean: p_land[i, :] += bf_t * 100.0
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
            if s >= 1000:
                r_da_acc.add_(spk.index_select(0, fb_t).float().mean(0))
        r_da_base = r_da_acc * (1000.0 / 200.0)

        pi_land, pp_land = sim.configure_poisson_inputs(act_land, p_land[act_land].contiguous(), True)
        r_hd = torch.zeros((len(all_hd), B), dtype=torch.float32, device=rtx.DEVICE)
        r_fc = torch.zeros((len(all_fc), B), dtype=torch.float32, device=rtx.DEVICE)
        r_da_fast = r_da_base.clone()
        r_da_land_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        dg_r_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        dg_p_acc = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        act_cnt = torch.zeros(B, dtype=torch.float32, device=rtx.DEVICE)
        a_hc = 0.1 / 100.0
        a_da = 0.1 / 200.0
        inv_dt = 1000.0 / 0.1
        n_upd = 0

        for s in rtx._tqdm(range(land_steps), desc=f"{label} land ({land_steps/10000:.1f}s)", leave=False):
            apl.inject_into_g(sim.g); spk = sim.step(pi_land, pp_land); apl.update(spk)
            r_hd.mul_(1 - a_hc).add_(spk.index_select(0, hd_t).float(), alpha=a_hc * inv_dt)
            r_fc.mul_(1 - a_hc).add_(spk.index_select(0, fc_t).float(), alpha=a_hc * inv_dt)
            fb_now = spk.index_select(0, fb_t).float().mean(0)
            r_da_fast.mul_(1 - a_da).add_(fb_now, alpha=a_da * inv_dt)
            r_da_land_acc.add_(fb_now)
            if s >= 1000 and (s + 1) % 100 == 0:
                n_upd += 1
                delta_da = r_da_fast - r_da_base
                dg_rew = ((-delta_da - REW_DZ) / REW_SPAN).clamp(0.0, 1.0)
                dg_pun = ((delta_da - PUN_DZ) / PUN_SPAN).clamp(0.0, 1.0)
                dg = dg_rew - dg_pun
                active = (dg.abs() > 0.0) & (eta_vec > 0.0)
                dg_r_acc.add_(dg_rew); dg_p_acc.add_(dg_pun); act_cnt.add_(active.float())

                if bool(active.any().item()):
                    pv = r_hd.index_select(0, pe_pre_p)
                    pm_v = r_hd.mean(0, keepdim=True).clamp(min=1.0)
                    pp_v = (pv / (pm_v + 10.0)).clamp(min=0.0)

                    fv = r_fc.index_select(0, pe_post_p)
                    fm_v = r_fc.mean(0, keepdim=True).clamp(min=0.5)
                    pc = (fv - fm_v) / (fm_v + 2.0)

                    # Arm 3 (Shuffled_FC2_Cols, lanes 3*K_B..4*K_B)
                    col_means_s3 = (col_member_mask @ r_fc[:, 3 * K_B:4 * K_B]) / col_counts
                    fv_shuf = torch.gather(col_means_s3, 0, shuf_col_map_t)
                    fm_s3 = fm_v[:, 3 * K_B:4 * K_B]
                    pc[:, 3 * K_B:4 * K_B] = (fv_shuf - fm_s3) / (fm_s3 + 2.0)

                    w_upd = (
                        pe_hd.weights
                        + (eta_vec * dg).unsqueeze(0) * (pp_v * pc) * w0_col * 4.0
                        - DECAY_LAM * (pe_hd.weights - w0_col)
                    ).clamp(min=lo, max=hi)
                    w_upd = (w_upd * (gbud / w_upd.sum(0, keepdim=True).clamp(min=1e-9))).clamp(min=lo, max=hi)
                    pe_hd.weights.copy_(torch.where(active.unsqueeze(0), w_upd, pe_hd.weights))

        land_s = land_steps * 0.0001
        r_da_land_hz = (r_da_land_acc / land_s).cpu().numpy()
        r_da_base_hz = r_da_base.cpu().numpy()
        dgr = (dg_r_acc / max(n_upd, 1)).cpu().numpy()
        dgp = (dg_p_acc / max(n_upd, 1)).cpu().numpy()
        act_f = (act_cnt / max(n_upd, 1)).cpu().numpy()
        s_i = 2 * K_B; e_i = 3 * K_B
        print(
            f"  [{label}] land={land_s:.1f}s | FB1H base C0/C1={r_da_base_hz[s_i:e_i:2].mean():.1f}/{r_da_base_hz[s_i+1:e_i:2].mean():.1f} "
            f"land C0/C1={r_da_land_hz[s_i:e_i:2].mean():.1f}/{r_da_land_hz[s_i+1:e_i:2].mean():.1f} | "
            f"dgR(A1/A2)={dgr[K_B:2*K_B].mean():.3f}/{dgr[s_i:e_i].mean():.3f} (C0={dgr[s_i:e_i:2].mean():.3f},C1={dgr[s_i+1:e_i:2].mean():.3f}) | "
            f"dgP(A1/A2)={dgp[K_B:2*K_B].mean():.3f}/{dgp[s_i:e_i].mean():.3f} (C0={dgp[s_i:e_i:2].mean():.3f},C1={dgp[s_i+1:e_i:2].mean():.3f})"
        )
        return {
            "land_sec": land_s,
            "fb1h_base_intact": r_da_base_hz[s_i:e_i].tolist(),
            "fb1h_land_intact": r_da_land_hz[s_i:e_i].tolist(),
            "dg_rew_mean_by_arm": [float(dgr[ai * K_B:(ai + 1) * K_B].mean()) for ai in range(4)],
            "dg_pun_mean_by_arm": [float(dgp[ai * K_B:(ai + 1) * K_B].mean()) for ai in range(4)],
            "dg_rew_intact_c0_c1": [float(dgr[s_i:e_i:2].mean()), float(dgr[s_i + 1:e_i:2].mean())],
            "dg_pun_intact_c0_c1": [float(dgp[s_i:e_i:2].mean()), float(dgp[s_i + 1:e_i:2].mean())],
            "active_frac_by_arm": [float(act_f[ai * K_B:(ai + 1) * K_B].mean()) for ai in range(4)],
        }

    # --- Step C: Clean 10 s zero-bridge 2D homing test ---
    NE_XY = (28.28427, 28.28427)    # +45° (Col 1)
    SW_XY = (-28.28427, -28.28427)  # -135° (Col 5)
    AR_R, CORE_R = 85.0, 22.0
    CTRL_MS, CTRL_STEPS, DT_S = 20.0, 200, 0.020
    K_TURN, V_BASE, R_FWD_REF = 0.12, 22.0, 35.0
    DEC_DN, ALP_DN = math.exp(-0.1 / 100.0), 1000.0 / 100.0

    def _run_homing_test(ne_is_sugar_vec: torch.Tensor, seed_v: int, label: str, dur_ms: float = 10000.0) -> dict[str, Any]:
        ar_rng = torch.Generator(device=rtx.DEVICE).manual_seed(seed_v)
        x = torch.zeros(B, device=rtx.DEVICE); y = torch.zeros(B, device=rtx.DEVICE)
        th_arm = torch.rand(K_B, generator=ar_rng, device=rtx.DEVICE) * (2.0 * math.pi) - math.pi
        theta = th_arm.repeat(4)
        tgt_rad = torch.where(
            ne_is_sugar_vec,
            torch.full((B,), math.radians(45.0), device=rtx.DEVICE),
            torch.full((B,), math.radians(-135.0), device=rtx.DEVICE),
        )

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

        hz_fc_full = np.zeros((N, B), dtype=np.float32)
        hz_fc_full[all_fc, :] = fc_sc.float().cpu().numpy() / (dur_ms / 1000.0)
        fc_ang, fc_R, fc_hz = rtx._decode_col_rates(hz_fc_full, fc2ab_cols)
        tgt_np = np.where(ne_np, 45.0, -135.0)
        fc_cos = np.cos(np.radians(fc_ang - tgt_np))
        sat = _sat_metrics(pe_hd.weights, lo, hi, w0_col, K_B)
        return {
            "pi_dwell": pi_dwell.tolist(),
            "pi_dist": pi_dist.tolist(),
            "heading_cos": hcos.tolist(),
            "fc2_ang": fc_ang.tolist(),
            "fc2_R": fc_R.tolist(),
            "fc2_hz": fc_hz.tolist(),
            "fc2_cos_tgt": fc_cos.tolist(),
            "sat": sat,
            "x_hist": xs_hist,
            "y_hist": ys_hist,
        }

    # --- Execute Protocol ---
    print("\n--- Stage 1 Acquisition (1.0 s/bout; Clone-0: NE=Sugar/SW=Bitter; Clone-1 swapped) ---")
    b1a = _run_contact_bout(1, is_clone0, 2001, "S1 BoutA Col1", S1_LAND_STEPS)
    b1b = _run_contact_bout(5, ~is_clone0, 2002, "S1 BoutB Col5", S1_LAND_STEPS)
    t1 = _run_homing_test(is_clone0, 2501, "Test 1 Zero-Bridge Homing (10s)", 10000.0)

    print("\n--- Stage 2 Reversal (2.0 s/bout; Continuous overwrite, exact 180° swap!) ---")
    b2a = _run_contact_bout(1, ~is_clone0, 3001, "S2 BoutA Col1", S2_LAND_STEPS)
    b2b = _run_contact_bout(5, is_clone0, 3002, "S2 BoutB Col5", S2_LAND_STEPS)
    t2 = _run_homing_test(~is_clone0, 3501, "Test 2 Zero-Bridge Rev Homing (10s)", 10000.0)

    arms_out: dict[str, Any] = {}
    print(f"\n{'Arm (N=16, ZERO BRIDGE)':24s} | {'dW1':>5s} {'dW2':>5s} | {'SatL2/H2%':>9s} | {'HCos1':>6s} {'HCos2':>6s} | {'PI_ds1':>6s} {'PI_ds2':>6s} | {'PI_dw1':>6s} {'PI_dw2':>6s} | {'FC_c1':>6s} {'FC_c2':>6s} | {'R1->R2':>11s}")
    for ai, nm in enumerate(AR_ARMS):
        sl = slice(ai * K_B, (ai + 1) * K_B)
        rec = {
            "dW_s1": float(t1["sat"]["dw_rel_mean_by_arm"][ai]),
            "dW_s2": float(t2["sat"]["dw_rel_mean_by_arm"][ai]),
            "sat_lo_pct_s1": float(t1["sat"]["sat_lo_pct_by_arm"][ai]),
            "sat_hi_pct_s1": float(t1["sat"]["sat_hi_pct_by_arm"][ai]),
            "sat_lo_pct_s2": float(t2["sat"]["sat_lo_pct_by_arm"][ai]),
            "sat_hi_pct_s2": float(t2["sat"]["sat_hi_pct_by_arm"][ai]),
            "dw_rel_s1_per_fly": t1["sat"]["dw_rel_per_fly"][sl],
            "dw_rel_s2_per_fly": t2["sat"]["dw_rel_per_fly"][sl],
            "heading_cos1": t1["heading_cos"][sl],
            "heading_cos2": t2["heading_cos"][sl],
            "pi_dist1": t1["pi_dist"][sl],
            "pi_dist2": t2["pi_dist"][sl],
            "pi_dwell1": t1["pi_dwell"][sl],
            "pi_dwell2": t2["pi_dwell"][sl],
            "fc2_cos1": t1["fc2_cos_tgt"][sl],
            "fc2_cos2": t2["fc2_cos_tgt"][sl],
            "fc2_R1": t1["fc2_R"][sl],
            "fc2_R2": t2["fc2_R"][sl],
            "hcos1_mean": float(np.mean(t1["heading_cos"][sl])),
            "hcos2_mean": float(np.mean(t2["heading_cos"][sl])),
            "hcos1_c0_c1": [float(np.mean(t1["heading_cos"][sl][0::2])), float(np.mean(t1["heading_cos"][sl][1::2]))],
            "hcos2_c0_c1": [float(np.mean(t2["heading_cos"][sl][0::2])), float(np.mean(t2["heading_cos"][sl][1::2]))],
            "pds1_mean": float(np.mean(t1["pi_dist"][sl])),
            "pds2_mean": float(np.mean(t2["pi_dist"][sl])),
            "pdw1_mean": float(np.mean(t1["pi_dwell"][sl])),
            "pdw2_mean": float(np.mean(t2["pi_dwell"][sl])),
            "fc_c1_mean": float(np.mean(t1["fc2_cos_tgt"][sl])),
            "fc_c2_mean": float(np.mean(t2["fc2_cos_tgt"][sl])),
            "fc2_R1_mean": float(np.mean(t1["fc2_R"][sl])),
            "fc2_R2_mean": float(np.mean(t2["fc2_R"][sl])),
        }
        arms_out[nm] = rec
        print(
            f"  {nm:22s} | {rec['dW_s1']:5.3f} {rec['dW_s2']:5.3f} | {rec['sat_lo_pct_s2']:4.1f}/{rec['sat_hi_pct_s2']:4.1f} | "
            f"{rec['hcos1_mean']:+6.3f} {rec['hcos2_mean']:+6.3f} | {rec['pds1_mean']:+6.3f} {rec['pds2_mean']:+6.3f} | "
            f"{rec['pdw1_mean']:+6.3f} {rec['pdw2_mean']:+6.3f} | {rec['fc_c1_mean']:+6.3f} {rec['fc_c2_mean']:+6.3f} | "
            f"{rec['fc2_R1_mean']:.3f}->{rec['fc2_R2_mean']:.3f}"
        )

    stats: dict[str, Any] = {}
    intact = arms_out["FB1H_GoalWriter_Intact"]
    for ref in ("Frozen", "Odor_Only_NoTaste", "Shuffled_FC2_Cols"):
        r = arms_out[ref]
        stats[f"Intact_vs_{ref}"] = {
            "hcos1": _stats_with_clones(intact["heading_cos1"], r["heading_cos1"]),
            "hcos2": _stats_with_clones(intact["heading_cos2"], r["heading_cos2"]),
            "pi_dist1": _stats_with_clones(intact["pi_dist1"], r["pi_dist1"]),
            "pi_dist2": _stats_with_clones(intact["pi_dist2"], r["pi_dist2"]),
            "pi_dwell1": _stats_with_clones(intact["pi_dwell1"], r["pi_dwell1"]),
            "pi_dwell2": _stats_with_clones(intact["pi_dwell2"], r["pi_dwell2"]),
            "fc2_cos1": _stats_with_clones(intact["fc2_cos1"], r["fc2_cos1"]),
            "fc2_cos2": _stats_with_clones(intact["fc2_cos2"], r["fc2_cos2"]),
        }
        s = stats[f"Intact_vs_{ref}"]
        print(
            f"  [vs {ref:18s}] HCos1={s['hcos1']['raw']['delta']:+.3f}(p={s['hcos1']['raw']['p']:.2e},loo={s['hcos1']['max_loo_p_raw']:.2e},cs={s['hcos1']['clone_same_sign']}) "
            f"HCos2={s['hcos2']['raw']['delta']:+.3f}(p={s['hcos2']['raw']['p']:.2e},loo={s['hcos2']['max_loo_p_raw']:.2e},cs={s['hcos2']['clone_same_sign']}) | "
            f"ds1={s['pi_dist1']['raw']['delta']:+.3f}(p={s['pi_dist1']['raw']['p']:.2e}) ds2={s['pi_dist2']['raw']['delta']:+.3f}(p={s['pi_dist2']['raw']['p']:.2e}) | "
            f"dw2={s['pi_dwell2']['raw']['delta']:+.3f}(p={s['pi_dwell2']['raw']['p']:.2e}) fc2={s['fc2_cos2']['raw']['delta']:+.3f}(p={s['fc2_cos2']['raw']['p']:.2e})"
        )

    vf, vs, vo = (
        stats["Intact_vs_Frozen"],
        stats["Intact_vs_Shuffled_FC2_Cols"],
        stats["Intact_vs_Odor_Only_NoTaste"],
    )
    g_pass = bool(
        vf["hcos1"]["raw"]["p"] < 0.01 and vf["hcos1"]["raw"]["delta"] > 0
        and vf["hcos2"]["raw"]["p"] < 0.01 and vf["hcos2"]["raw"]["delta"] > 0
        and vs["hcos1"]["raw"]["p"] < 0.01 and vs["hcos1"]["raw"]["delta"] > 0
        and vs["hcos2"]["raw"]["p"] < 0.01 and vs["hcos2"]["raw"]["delta"] > 0
        and vf["pi_dist1"]["raw"]["p"] < 0.01 and vf["pi_dist1"]["raw"]["delta"] > 0
        and vf["pi_dist2"]["raw"]["p"] < 0.01 and vf["pi_dist2"]["raw"]["delta"] > 0
        and vs["pi_dist1"]["raw"]["p"] < 0.01 and vs["pi_dist1"]["raw"]["delta"] > 0
        and vs["pi_dist2"]["raw"]["p"] < 0.01 and vs["pi_dist2"]["raw"]["delta"] > 0
    )
    g_strict_all3 = bool(
        g_pass
        and vo["hcos2"]["raw"]["p"] < 0.01 and vo["hcos2"]["raw"]["delta"] > 0
        and vo["pi_dist2"]["raw"]["p"] < 0.01 and vo["pi_dist2"]["raw"]["delta"] > 0
        and vf["hcos2"]["clone_same_sign"] and vs["hcos2"]["clone_same_sign"]
        and vf["hcos2"]["max_loo_p_raw"] < 0.05 and vs["hcos2"]["max_loo_p_raw"] < 0.05
    )
    print(
        f"\n[G_4_4_Stage2_Reversal] {'PASS' if g_pass else 'FAIL'} (strict_all3_cs_loo={'PASS' if g_strict_all3 else 'FAIL'}) | "
        f"Odor_Only dW_S1={arms_out['Odor_Only_NoTaste']['dW_s1']:.4f}, dW_S2={arms_out['Odor_Only_NoTaste']['dW_s2']:.4f} | "
        f"Intact HCos2 C0/C1={[round(x, 3) for x in intact['hcos2_c0_c1']]}"
    )

    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    out = {
        "experiment": "exp_a4_04a_stage2_reversal_arena",
        "gate": "G_4_4_stage2_reversal",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": peak_vram,
        "B": B,
        "N_per_arm": K_B,
        "params": {
            "apl_class": "FullConnectomeGradedAPL",
            "apl_gain": APL_GAIN,
            "grns": "clean_20x20_ach_v783",
            "eta": ETA_MAG,
            "decay_lambda": DECAY_LAM,
            "bounds_mult": [LO_MULT, HI_MULT],
            "rew_dz_hz": REW_DZ,
            "rew_span_hz": REW_SPAN,
            "pun_dz_hz": PUN_DZ,
            "pun_span_hz": PUN_SPAN,
            "s1_land_steps": S1_LAND_STEPS,
            "s2_land_steps": S2_LAND_STEPS,
            "tonic_g": TONIC_G,
        },
        "steer_mbon_bridge": 0.0,
        "direct_fc2_poisson_hz": 0.0,
        "direct_fb1h_poisson_hz": 0.0,
        "bias_cx_hz": bias_cx,
        "bias_cx_per_heading_hz": bias_cx_per_heading,
        "bouts": {"S1A": b1a, "S1B": b1b, "S2A": b2a, "S2B": b2b},
        "arms": arms_out,
        "stats": stats,
        "gate_G_4_4": "PASS" if g_pass else "FAIL",
        "gate_G_4_4_strict_all3_cs_loo": "PASS" if g_strict_all3 else "FAIL",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2x3 diagnostic & publication figure
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.0), dpi=140)
    fig.suptitle(
        f"Exp A4-04a (G_4_4 Stage-2 Reversal, B={B}, N={K_B}/arm) — Clean 20+20 GRNs + FullConnectomeGradedAPL({APL_GAIN})",
        fontsize=11.5, fontweight="bold",
    )
    acol = {"Frozen": "#64748b", "Odor_Only_NoTaste": "#f59e0b", "FB1H_GoalWriter_Intact": "#059669", "Shuffled_FC2_Cols": "#dc2626"}

    def _draw_bg(ax_t, title_t, swapped=False):
        ax_t.add_patch(plt.Circle((0, 0), AR_R, fill=False, color="#111827", lw=1.4))
        cNE = "#dc2626" if swapped else "#059669"; cSW = "#059669" if swapped else "#dc2626"
        ax_t.add_patch(plt.Circle(NE_XY, CORE_R, color=cNE, alpha=0.16))
        ax_t.add_patch(plt.Circle(SW_XY, CORE_R, color=cSW, alpha=0.16))
        ax_t.set_xlim(-98, 98); ax_t.set_ylim(-98, 98); ax_t.set_aspect("equal")
        ax_t.set_title(title_t, fontsize=10); ax_t.set_xlabel("x (mm)"); ax_t.set_ylabel("y (mm)")

    _draw_bg(axes[0, 0], "Test 1 Homing (Clone-0: NE=Sugar)", False)
    _draw_bg(axes[0, 1], "Test 2 Reversal (Clone-0: SW=NEW Sugar)", True)
    for ai, nm in enumerate(AR_ARMS):
        for off in range(0, K_B, 4):  # sample 4 Clone-0 trajectories/arm for clarity
            bi = ai * K_B + off
            axes[0, 0].plot(t1["x_hist"][:, bi], t1["y_hist"][:, bi], color=acol[nm], lw=1.1, alpha=0.80, label=nm if off == 0 else None)
            axes[0, 1].plot(t2["x_hist"][:, bi], t2["y_hist"][:, bi], color=acol[nm], lw=1.1, alpha=0.80, label=nm if off == 0 else None)
    axes[0, 0].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 0].legend(fontsize=7.2, loc="upper left")
    axes[0, 1].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 1].legend(fontsize=7.2, loc="upper left")

    xl = np.arange(len(AR_ARMS))
    axes[0, 2].bar(xl - 0.18, [arms_out[a]["fc_c1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="FC2 cos1")
    axes[0, 2].bar(xl + 0.18, [arms_out[a]["fc_c2_mean"] for a in AR_ARMS], 0.36, color="#16a34a", label="FC2 cos2")
    axes[0, 2].axhline(0, color="#111", lw=0.8)
    axes[0, 2].set_xticks(xl); axes[0, 2].set_xticklabels([a.replace("_", "\n") for a in AR_ARMS], fontsize=7.5)
    axes[0, 2].set_ylabel("cos(FC2 − sugar target)"); axes[0, 2].set_title("FC2AB Goal Vector Alignment"); axes[0, 2].legend(fontsize=8); axes[0, 2].grid(axis="y", alpha=0.3)

    axes[1, 0].bar(xl - 0.18, [arms_out[a]["hcos1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="Test 1 HCos")
    axes[1, 0].bar(xl + 0.18, [arms_out[a]["hcos2_mean"] for a in AR_ARMS], 0.36, color="#059669", label="Test 2 HCos")
    axes[1, 0].axhline(0, color="#111", lw=0.8)
    axes[1, 0].set_xticks(xl); axes[1, 0].set_xticklabels([a.replace("_", "\n") for a in AR_ARMS], fontsize=7.5)
    axes[1, 0].set_ylabel("Mean cos(θ − target)"); axes[1, 0].set_title("Native DNa02 Heading Alignment"); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(xl - 0.18, [arms_out[a]["pds1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="Test 1 PI_dist")
    axes[1, 1].bar(xl + 0.18, [arms_out[a]["pds2_mean"] for a in AR_ARMS], 0.36, color="#7c3aed", label="Test 2 PI_dist")
    axes[1, 1].axhline(0, color="#111", lw=0.8)
    axes[1, 1].set_xticks(xl); axes[1, 1].set_xticklabels([a.replace("_", "\n") for a in AR_ARMS], fontsize=7.5)
    axes[1, 1].set_ylabel("Continuous Distance PI"); axes[1, 1].set_title("Zero-Bridge Behavioral Distance PI"); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis="y", alpha=0.3)

    axes[1, 2].bar(xl - 0.18, [arms_out[a]["sat_lo_pct_s2"] for a in AR_ARMS], 0.36, color="#0ea5e9", label="Sat Lo (0.10x) %")
    axes[1, 2].bar(xl + 0.18, [arms_out[a]["sat_hi_pct_s2"] for a in AR_ARMS], 0.36, color="#ef4444", label="Sat Hi (2.0x) %")
    axes[1, 2].set_xticks(xl); axes[1, 2].set_xticklabels([a.replace("_", "\n") for a in AR_ARMS], fontsize=7.5)
    axes[1, 2].set_ylabel("% of plastic edges"); axes[1, 2].set_title("Stage-2 Weight Saturation"); axes[1, 2].legend(fontsize=8); axes[1, 2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)

    print(f"[DONE] {out['wall_sec']:.1f} s ({out['wall_sec']/60:.1f} min) | Peak VRAM={peak_vram:.1f} MB | Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
