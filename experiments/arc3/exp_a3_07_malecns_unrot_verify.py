"""Quick ~9-min MaleCNS v1.0 r2_floor5 verification applying Mac Jobs 14B/14C/14D fixes.

Verifies three exact predictions from Mac Jobs 14B-14D (#529):
  1. A1 Compass (epg_eb_cols UNROTATED, shift=0): Restores exact v783 chirality
     (peak @ -90° -> trough @ +90°, matching PFL3_L FC2-EPG=-85.65° / PFL3_R=+70.58°).
  2. 10B Visual Compass (epg_eb_cols UNROTATED, shift=0): Clamped analytical prediction
     moves Landmark B from +150° to -168.5° (err~11.5° -> PASS candidate!).
  3. 10C FB1H Goal Writer (tonic_g=3.8, overcoming 7.5x deeper FC2AB inh sink -88.77 ws/cell):
     Lifts FC2AB from ~26 Hz into the 45-55 Hz PFL3 steering band and tests live ΔDNa02 flip.
"""

from __future__ import annotations

import json
import math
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

OUT_JSON = REPO_ROOT / "results" / "arc3" / "phase3_rtx" / "exp_a3_07_malecns_unrot_verify.json"


def main() -> None:
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    packs = nb_builder._load_embedded_packs()
    mc_pack = packs["malecns_v1"]
    mc = rtx.load_malecns_v1_r2_floor5(rtx.MC_DIR, w_syn=0.320, min_weight=5.0)
    rtx.verify_landmarks(mc, mc_pack, "MaleCNS")

    epg_mc_cols = rtx.get_verified_malecns_epg_cols(mc_pack)  # shift=0 unrotated!
    fc2ab_mc_cols = {
        int(c): list(mc_pack["m10c"]["fc2a_cols"][str(c)]) + list(mc_pack["m10c"]["fc2b_cols"][str(c)])
        for c in range(8)
    }
    print("MaleCNS UNROTATED EPG col sizes:", [len(epg_mc_cols[c]) for c in range(8)])

    # 1. A1 Compass Sweep (unrotated, exact Suite A1 parameters)
    N_mc = mc.n_neurons
    d2l_mc, d2r_mc = int(mc_pack["dna02_l"]), int(mc_pack["dna02_r"])
    W_mc_full = rtx._build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N_mc, None, rtx.DEVICE)
    angles_a1 = [-180, -135, -90, -45, 0, 45, 90, 135]
    all_epg_mc = [i for c in range(8) for i in epg_mc_cols[c]]
    rng_a1 = np.random.default_rng(42)
    shuf_epg_mc = list(all_epg_mc); rng_a1.shuffle(shuf_epg_mc)
    epg_shuf_mc, pos_s = {}, 0
    for c in range(8):
        nc = len(epg_mc_cols[c]); epg_shuf_mc[c] = shuf_epg_mc[pos_s:pos_s + nc]; pos_s += nc
    p_a1 = torch.zeros((N_mc, 16), dtype=torch.float32, device=rtx.DEVICE)
    goal_deg_mc = 2 * 45.0
    for bi, ang_d in enumerate(angles_a1):
        for c in range(8):
            fr = rtx._cos_bump(c, goal_deg_mc, 140.0, 2.0)
            er = rtx._cos_bump(c, goal_deg_mc + float(ang_d), 140.0, 2.0)
            for idx in fc2ab_mc_cols[c]:
                p_a1[idx, bi] = fr; p_a1[idx, bi + 8] = fr
            for idx in epg_mc_cols[c]:
                p_a1[idx, bi] = er
            for idx in epg_shuf_mc[c]:
                p_a1[idx, bi + 8] = er
    act_a1 = (p_a1.sum(1) > 0).nonzero(as_tuple=False).squeeze(1)
    rates_a1 = p_a1[act_a1].contiguous()
    params_mc = rtx.LIFParams(dt=0.1, w_syn=mc.w_syn, t_delay=1.8)
    sim_a1 = rtx.LIFSimulator(N_mc, 16, W_mc_full, params_mc, None, rtx.DEVICE, seed=42)
    apl_a1 = rtx.GradedAPLFeedback(
        N_mc, 16, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw,
        mc.w_syn, 0.0005, 5.0, 0.1, rtx.DEVICE,
    )
    real_rep, shuf_rep = [[] for _ in angles_a1], [[] for _ in angles_a1]
    with torch.no_grad():
        for rep in rtx._tqdm(range(8), desc="A1 MC unrot"):
            sim_a1.rng.manual_seed(42 + rep * 100); sim_a1.reset_state(); apl_a1.reset()
            pi, pp = sim_a1.configure_poisson_inputs(act_a1, rates_a1, True)
            sc = torch.zeros((N_mc, 16), dtype=torch.int32, device=rtx.DEVICE)
            for _ in range(10000):
                apl_a1.inject_into_g(sim_a1.g); spk = sim_a1.step(pi, pp); apl_a1.update(spk); sc.add_(spk.int())
            diff = (sc[d2l_mc] - sc[d2r_mc]).float().cpu().numpy()
            for i in range(8):
                real_rep[i].append(float(diff[i])); shuf_rep[i].append(float(diff[i + 8]))
    mr_a1 = np.array([np.mean(x) for x in real_rep]); ms_a1 = np.array([np.mean(x) for x in shuf_rep])
    fit_r = rtx._fit_sinusoid(np.array(angles_a1, dtype=np.float64), mr_a1)
    fit_s = rtx._fit_sinusoid(np.array(angles_a1, dtype=np.float64), ms_a1)
    pk_i = int(np.argmax(np.abs(mr_a1)))
    w_a1 = rtx._welch_d(real_rep[pk_i], shuf_rep[pk_i])
    g_a1 = bool((abs(float(mr_a1[pk_i])) >= 20.0) and (fit_r["r2"] >= 0.70) and (w_a1["p"] < 1e-4))
    print(f"[A1 MC unrot] peak={mr_a1[pk_i]:+.2f} Hz (@{angles_a1[pk_i]:+d}°) | R²={fit_r['r2']:.3f} (shuf {fit_s['r2']:.3f}) | phase={fit_r['phase_deg']:+.1f}° | p={w_a1['p']:.2e} -> {'PASS' if g_a1 else 'FAIL'}")
    del W_mc_full, sim_a1, apl_a1; torch.cuda.empty_cache()

    # 2. 10B Visual Compass (unrotated)
    mc_10b, mc_10c = mc_pack["m10b"], mc_pack["m10c"]
    tb_mc = mc_10b["tubu"]
    lmA_mc = tb_mc["TuBu08"]["L"] + tb_mc["TuBu08"]["R"]
    lmB_mc = tb_mc["TuBu09"]["L"] + tb_mc["TuBu09"]["R"] + tb_mc["TuBu10"]["L"] + tb_mc["TuBu10"]["R"]
    c1_mc = rtx._run_10b(
        mc, lmA_mc, lmB_mc,
        mc_10b["er2"]["L"] + mc_10b["er2"]["R"], mc_10b["er4d"]["L"] + mc_10b["er4d"]["R"],
        mc_10b["er4m"]["L"] + mc_10b["er4m"]["R"], mc_10b["exr2"]["L"] + mc_10b["exr2"]["R"],
        epg_mc_cols, fc2ab_mc_cols, d2l_mc, d2r_mc, "MC_unrot",
    )

    # 3. 10C FB1H Goal Writer (unrotated, tonic_g=3.8 per Mac Job 14C)
    hdab_mc_cols = {c: list(mc_pack["hdeltaj_cols"][str(c)]) + list(mc_pack["hdelta_hcg_cols"][str(c)]) for c in range(8)}
    c2_mc = rtx._run_10c(
        mc, hdab_mc_cols, {int(k): v for k, v in mc_10c["hdeltab_cols"].items()},
        {int(k): v for k, v in mc_10c["pfnd_cols_pb"].items()}, fc2ab_mc_cols, epg_mc_cols,
        mc_10c["fb1h"]["L"] + mc_10c["fb1h"]["R"], d2l_mc, d2r_mc, "MC_tg38", tonic_g=3.8,
    )

    out = {
        "experiment": "exp_a3_07_malecns_unrot_verify",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        "epg_mapping": "malecns_epg_eb_cols_unrotated_shift0",
        "A1_compass": {
            "angles": angles_a1, "real_mean": mr_a1.tolist(), "shuf_mean": ms_a1.tolist(),
            "fit_real": fit_r, "fit_shuf": fit_s, "peak_vs_shuf": w_a1, "gate_G_A3_1_MC": "PASS" if g_a1 else "FAIL",
        },
        "10B_MaleCNS_unrot": c1_mc,
        "10C_MaleCNS_unrot_tg38": c2_mc,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s, peak {out['peak_vram_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
