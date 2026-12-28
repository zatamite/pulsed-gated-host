"""Exp A3-09: Test Mac 15B prediction + Natural ZERO-Direct-Poisson FB1H Goal Write & Steer (v783).

Mac Job 15B predicted (pure anatomy) that:
  - Untrained MBON_PAM (MBON04 Glut) INHIBITS FB1H (-130 1h, -103k 2h)
  - MBON_PPL1 (MBON12/30) EXCITES FB1H (+36 1h, +122k 2h)
Therefore during PURE ODOR RECALL (NO Sugar/Bitter GRNs!), learned KC->MBON weights should flip FB1H:
  - RewW_NoUS (PAM↓, PPL1↑) -> FB1H DISINHIBITED UP (>> 43.5 Hz!)
  - ShkW_NoUS (PAM↑, PPL1↓) -> FB1H INHIBITED DOWN (<< 43.5 Hz!)

Phase 1 (1,000 ms, B=32, N=8/arm): Verify natural FB1H firing during pure odor recall
  + real IbSpsP wind/velocity drive (from Mac Job 15A, 100% ACh, 0 direct Poisson on FB1H or FC2AB!).
Phase 2 (1,000 ms write + 1,000 ms recall): Feed ONLY the live endogenous FB1H spike rate
  (zero direct Poisson on FB1H, zero direct Poisson on FC2AB!) into hDelta_ab -> FC2AB plasticity,
  writing Col 1 (+45°) on RewW vs Frozen / ShkW / OrthoW — then read out live FC2AB angle & DNa02 (L-R)!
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

OUT_JSON = REPO_ROOT / "results" / "arc3" / "phase3_rtx" / "exp_a3_09_natural_fb1h_write_and_steer.json"
ARMS = ["Frozen", "RewW_NoUS", "ShkW_NoUS", "OrthoW_NoUS"]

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

    # Split BOTH KC->MBON (fixed per-arm learned weights) AND hDelta_ab->FC2AB (live plastic!)
    kc_m = np.zeros(N, dtype=bool); kc_m[fw.kc_idx] = True
    mb_m = np.zeros(N, dtype=bool); mb_m[fw.mbon_idx] = True
    hd_m = np.zeros(N, dtype=bool); hd_m[all_hd] = True
    fc_m = np.zeros(N, dtype=bool); fc_m[all_fc] = True
    pm_mb = kc_m[fw.pre_arr] & mb_m[fw.post_arr]
    pm_hd = hd_m[fw.pre_arr] & fc_m[fw.post_arr]
    assert not bool((pm_mb & pm_hd).any())

    W_f = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~(pm_mb | pm_hd), rtx.DEVICE)

    # Fixed learned KC->MBON weights across 4 arms
    pre_mb, post_mb = fw.pre_arr[pm_mb], fw.post_arr[pm_mb]
    w0_mb = torch.from_numpy((fw.cnt_arr[pm_mb] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)
    pe_mb = rtx.PlasticEdgeSet(torch.from_numpy(pre_mb.astype(np.int64)).to(rtx.DEVICE), torch.from_numpy(post_mb.astype(np.int64)).to(rtx.DEVICE), w0_mb, B)
    pam_s, ppl1_s = set(fw.pam_dom_idx), set(fw.ppl1_dom_idx)
    is_pam = torch.tensor([int(v) in pam_s for v in post_mb], device=rtx.DEVICE)
    is_ppl1 = torch.tensor([int(v) in ppl1_s for v in post_mb], device=rtx.DEVICE)
    sens_kcs = set(int(k) for k in np.unique(fw.post_arr[np.isin(fw.pre_arr, odor_a + vis) & kc_m[fw.post_arr] & (fw.cnt_arr > 0)]))
    other_kcs = np.array([k for k in fw.kc_idx if k not in sens_kcs], dtype=np.int32)
    shuf_kcs = set(int(k) for k in np.random.default_rng(42).choice(other_kcs, size=min(len(sens_kcs), len(other_kcs)), replace=False))
    is_real = torch.tensor([int(u) in sens_kcs for u in pre_mb], device=rtx.DEVICE)
    is_shuf = torch.tensor([int(u) in shuf_kcs for u in pre_mb], device=rtx.DEVICE)

    pe_mb.weights[:, 0:8] = w0_mb.unsqueeze(1)
    pe_mb.weights[:, 8:16] = torch.where(is_real & is_pam, w0_mb * 0.05, torch.where(is_real & is_ppl1, w0_mb * 1.95, w0_mb)).unsqueeze(1)
    pe_mb.weights[:, 16:24] = torch.where(is_real & is_ppl1, w0_mb * 0.05, torch.where(is_real & is_pam, w0_mb * 1.95, w0_mb)).unsqueeze(1)
    pe_mb.weights[:, 24:32] = torch.where(is_shuf & is_pam, w0_mb * 0.05, torch.where(is_shuf & is_ppl1, w0_mb * 1.95, w0_mb)).unsqueeze(1)

    # Live plastic hDelta_ab -> FC2AB edges (all 4 arms enabled — only endogenous FB1H decides who writes!)
    pe_hd = rtx.PlasticEdgeSet(
        torch.from_numpy(fw.pre_arr[pm_hd].astype(np.int64)).to(rtx.DEVICE),
        torch.from_numpy(fw.post_arr[pm_hd].astype(np.int64)).to(rtx.DEVICE),
        torch.from_numpy((fw.cnt_arr[pm_hd] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE),
        B,
    )
    assert float(pe_hd.w_init.min().item()) >= 0.0
    gbud = pe_hd.w_init.unsqueeze(1).expand(-1, B).sum(0, keepdim=True).clone()
    lo, hi = (0.05 * pe_hd.w_init).unsqueeze(1), (3.0 * pe_hd.w_init).unsqueeze(1)

    # Combine both into a single lightweight wrapper for LIFSimulator
    class _DualPE:
        def __init__(self, a, b): self.a, self.b = a, b
        @torch.no_grad()
        def compute_current(self, spk, out=None):
            out = self.a.compute_current(spk, out=out)
            return self.b.compute_current(spk, out=out)

    # Zero direct Poisson on FB1H AND FC2AB!
    p_w = torch.zeros((N, B), dtype=torch.float32, device=rtx.DEVICE)
    for i in odor_a: p_w[i, :] = 150.0
    for i in vis: p_w[i, :] = 100.0
    # Real IbSpsP wind/velocity drive (Mac 15A, 100% ACh) + PFNd/hDeltaB at Col 1 (+45°)
    for i in IBSPSP_L_V783 + IBSPSP_R_V783: p_w[i, :] = 120.0
    for c in range(8):
        ang = 45.0
        for i in epg_cols.get(c, []): p_w[i, :] = rtx._cos_bump(c, ang, 140.0, 2.0)
        for i in pfnd_cols.get(c, []): p_w[i, :] = rtx._cos_bump(c, ang, 160.0, 0.0)
        for i in hdb_cols.get(c, []): p_w[i, :] = rtx._cos_bump(c, ang, 300.0, 0.0)
    assert float(p_w[torch.tensor(sorted(set(fb1h + all_fc)), device=rtx.DEVICE)].abs().sum().item()) == 0.0
    act_w = (p_w.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)

    sim = rtx.LIFSimulator(N, B, W_f, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), _DualPE(pe_mb, pe_hd), rtx.DEVICE, seed=42)
    apl = rtx.GradedAPLFeedback(N, B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)

    hd_t = torch.tensor(all_hd, device=rtx.DEVICE)
    fc_t = torch.tensor(all_fc, device=rtx.DEVICE)
    fb_t = torch.tensor(fb1h, device=rtx.DEVICE)
    hd_p = {i: p for p, i in enumerate(all_hd)}
    fc_p = {i: p for p, i in enumerate(all_fc)}
    pe_pre_p = torch.tensor([hd_p[int(u)] for u in pe_hd.pre_idx.cpu().numpy()], device=rtx.DEVICE)
    pe_post_p = torch.tensor([fc_p[int(v)] for v in pe_hd.post_idx.cpu().numpy()], device=rtx.DEVICE)

    # --- Phase 1: Pure Recall FB1H Probe (1,000 ms, plasticity OFF to measure pure endogenous FB1H rate) ---
    sim.reset_state(); apl.reset()
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_w[act_w].contiguous(), True)
    sc1 = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    with torch.no_grad():
        for _ in rtx._tqdm(range(10000), desc="Phase 1 Pure-Recall FB1H"):
            apl.inject_into_g(sim.g); spk = sim.step(pi_w, pp_w); apl.update(spk); sc1.add_(spk.int())
    hz1 = sc1.float().cpu().numpy()
    print("\n=== PHASE 1: PURE ODOR RECALL (ZERO US, ZERO DIRECT FB1H/FC2 POISSON) ===")
    p1_report = {}
    for ai, nm in enumerate(ARMS):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        fbv = hz1[fb1h, sl].mean(axis=0)
        mp = float(hz1[fw.pam_dom_idx, sl].mean())
        ml = float(hz1[fw.ppl1_dom_idx, sl].mean())
        fcv = float(hz1[all_fc, sl].mean())
        p1_report[nm] = {"fb1h_mean": float(fbv.mean()), "fb1h_sd": float(fbv.std(ddof=1)), "fb1h_vals": fbv.tolist(),
                         "mbon_pam_hz": mp, "mbon_ppl1_hz": ml, "fc2ab_hz": fcv}
        print(f"  {nm:12s} | FB1H={fbv.mean():5.1f}±{fbv.std(ddof=1):4.1f} Hz | MBON PAM/PPL1={mp:4.1f}/{ml:4.1f} | FC2AB={fcv:4.1f} Hz")
    w_r_fr = rtx._welch_d(p1_report["RewW_NoUS"]["fb1h_vals"], p1_report["Frozen"]["fb1h_vals"])
    w_r_sh = rtx._welch_d(p1_report["RewW_NoUS"]["fb1h_vals"], p1_report["ShkW_NoUS"]["fb1h_vals"])
    print(f"  [FB1H] RewW-Frozen={w_r_fr['delta']:+.2f} Hz (p={w_r_fr['p']:.2e}) | RewW-ShkW={w_r_sh['delta']:+.2f} Hz (p={w_r_sh['p']:.2e})")

    # --- Phase 2: Endogenous FB1H-Gated Vector Write (NO direct FB1H Poisson!) -> Recall Readout ---
    # Set honest gate threshold right at max(Frozen, Ortho) + 2*sd if RewW > Frozen, else log cleanly
    fb_rew = p1_report["RewW_NoUS"]["fb1h_mean"]
    fb_fr = p1_report["Frozen"]["fb1h_mean"]
    fb_sh = p1_report["ShkW_NoUS"]["fb1h_mean"]
    fb_or = p1_report["OrthoW_NoUS"]["fb1h_mean"]
    da_th = float(max(fb_fr, fb_or, fb_sh) + 5.0) if fb_rew > max(fb_fr, fb_sh) + 5.0 else 50.0
    print(f"\n=== PHASE 2: ENDOGENOUS FB1H-GATED WRITE (auto da_th={da_th:.1f} Hz, zero direct FB1H Poisson!) ===")

    sim.rng.manual_seed(200); sim.reset_state(); apl.reset()
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_w[act_w].contiguous(), True)
    r_hd = torch.zeros((len(all_hd), B), device=rtx.DEVICE)
    r_fc = torch.zeros((len(all_fc), B), device=rtx.DEVICE)
    r_da = torch.zeros(B, device=rtx.DEVICE)
    alpha = 0.1 / 100.0; inv_dt = 1000.0 / 0.1
    eta = 0.08
    with torch.no_grad():
        for s in rtx._tqdm(range(10000), desc="Phase 2 Endogenous Write"):
            apl.inject_into_g(sim.g); spk = sim.step(pi_w, pp_w); apl.update(spk)
            r_hd.mul_(1 - alpha).add_(spk.index_select(0, hd_t).float(), alpha=alpha * inv_dt)
            r_fc.mul_(1 - alpha).add_(spk.index_select(0, fc_t).float(), alpha=alpha * inv_dt)
            r_da.mul_(1 - alpha).add_(spk.index_select(0, fb_t).float().mean(0), alpha=alpha * inv_dt)
            if (s + 1) % 100 == 0:
                dg = ((r_da - da_th) / 40.0).clamp(0.0, 1.5)
                pv = r_hd.index_select(0, pe_pre_p); pm_v = r_hd.mean(0, keepdim=True).clamp(min=1.0)
                pp_v = (pv / (pm_v + 10.0)).clamp(min=0.0)
                fv = r_fc.index_select(0, pe_post_p); fm_v = r_fc.mean(0, keepdim=True).clamp(min=0.5)
                pc = (fv - fm_v) / (fm_v + 2.0)
                w = (pe_hd.weights + (eta * dg).unsqueeze(0) * (pp_v * pc) * pe_hd.w_init.unsqueeze(1) * 4.0).clamp(min=lo, max=hi)
                w = (w * (gbud / w.sum(0, keepdim=True).clamp(min=1e-9))).clamp(min=lo, max=hi)
                pe_hd.weights.copy_(w)
    dw_rel = (pe_hd.weights - pe_hd.w_init.unsqueeze(1)).abs() / pe_hd.w_init.unsqueeze(1).clamp(min=1e-6)

    # Recall with neutral EPG @ col 3 (+135°) + tonic_g=2.2 (exact 10C Run 3 readout)
    p_r = torch.zeros((N, B), device=rtx.DEVICE)
    for c in range(8):
        for i in epg_cols.get(c, []): p_r[i, :] = rtx._cos_bump(c, 3 * 45.0, 140.0, 2.0)
    act_r = (p_r.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    sim.rng.manual_seed(542); sim.reset_state(); apl.reset()
    pi_r, pp_r = sim.configure_poisson_inputs(act_r, p_r[act_r].contiguous(), True)
    sc2 = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    with torch.no_grad():
        for _ in rtx._tqdm(range(10000), desc="Phase 2 Recall Readout"):
            apl.inject_into_g(sim.g)
            sim.g[hd_t, :] += 2.2
            spk = sim.step(pi_r, pp_r); apl.update(spk); sc2.add_(spk.int())
    hz2 = sc2.float().cpu().numpy()
    ang, R, fm = rtx._decode_col_rates(hz2, fc2ab_cols)
    d2 = hz2[d2l] - hz2[d2r]
    p2_report = {}
    for ai, nm in enumerate(ARMS):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        mu = rtx._circ_mean_deg(ang[sl])
        p2_report[nm] = {
            "dW": float(dw_rel[:, sl].mean().item()),
            "circ_mean_deg": mu, "abs_err_45": abs(rtx._wrap_err_deg(mu, 45.0)),
            "mean_R": float(R[sl].mean()), "mean_hz": float(fm[sl].mean()),
            "pfl3_l": float(hz2[p3l, sl].mean()), "pfl3_r": float(hz2[p3r, sl].mean()),
            "dna02_diff": d2[sl].tolist(), "mean_d2": float(d2[sl].mean()),
        }
        print(f"  {nm:12s} | dW={p2_report[nm]['dW']:.3f} | FC2={mu:+6.1f}° (err={p2_report[nm]['abs_err_45']:4.1f}°, R={p2_report[nm]['mean_R']:.2f}) | PFL3={p2_report[nm]['pfl3_l']:.1f}/{p2_report[nm]['pfl3_r']:.1f} | DNa02={d2[sl].mean():+6.2f} Hz")
    w_d2_rf = rtx._welch_d(p2_report["RewW_NoUS"]["dna02_diff"], p2_report["Frozen"]["dna02_diff"])
    w_d2_rs = rtx._welch_d(p2_report["RewW_NoUS"]["dna02_diff"], p2_report["ShkW_NoUS"]["dna02_diff"])
    print(f"  [DNa02] RewW-Frozen={w_d2_rf['delta']:+.2f} Hz (d={w_d2_rf['d']:+.2f}, p={w_d2_rf['p']:.2e}) | RewW-ShkW={w_d2_rs['delta']:+.2f} Hz (d={w_d2_rs['d']:+.2f}, p={w_d2_rs['p']:.2e})")

    out = {
        "experiment": "exp_a3_09_natural_fb1h_write_and_steer",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        "da_th_auto_hz": da_th,
        "phase1_fb1h_recall": p1_report,
        "phase1_welch_rew_vs_fr": w_r_fr,
        "phase1_welch_rew_vs_shk": w_r_sh,
        "phase2_endogenous_write": p2_report,
        "phase2_welch_d2_rew_vs_fr": w_d2_rf,
        "phase2_welch_d2_rew_vs_shk": w_d2_rs,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s, peak {out['peak_vram_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
