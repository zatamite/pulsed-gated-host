"""Verify the MaleCNS v1.0 r2_floor5 4th bypass valve found after Suite A2.

In Suite A2 (suite_a_malecns_arc3a_replication.json), ablating Routes A+B+C reduced
Rew - Shk from +11.62 Hz (p=1.82e-5) to +6.75 Hz (p=4.59e-4) — a 42% drop, leaving
an unablated bypass pathway unlike v783 (-0.25 Hz, p=0.929).

CPU bypass ranking identified three exact candidates:
  1. Direct asymmetric MBON -> DNa02 edges (MBON31/32/26; DNa02_L=-77, DNa02_R=-154 -> +77 L-R)
  2. LAL171,LAL172 (4 neurons, 2-hop MBON -> X -> DNa02/DNa03 abs=674,148, net L-R=+54,130)
  3. Non-canonical CX tangential bypasses: FB4P,FB4Q (2n), FB4P_b (2n), CB.FB5F1 (3n)

Runs 4 surgical causal lesion regimes on GPU (~4 min total, B=32, exact Suite A2 seeds/inputs).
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

OUT_JSON = REPO_ROOT / "results" / "arc3" / "phase3_rtx" / "exp_a3_05_malecns_bypass_lesion.json"


def main() -> None:
    t0 = time.perf_counter()
    packs = nb_builder._load_embedded_packs()
    mc_pack = packs["malecns_v1"]
    mc = rtx.load_malecns_v1_r2_floor5(rtx.MC_DIR, w_syn=0.320, min_weight=5.0)
    rtx.verify_landmarks(mc, mc_pack, "MaleCNS")

    N_mc = mc.n_neurons
    d2l_mc, d2r_mc = int(mc_pack["dna02_l"]), int(mc_pack["dna02_r"])
    fc2ab_mc_cols = {
        int(c): list(mc_pack["m10c"]["fc2a_cols"][str(c)]) + list(mc_pack["m10c"]["fc2b_cols"][str(c)])
        for c in range(8)
    }
    epg_mc_cols = rtx.get_verified_malecns_epg_cols(mc_pack)
    hj_mc = {int(k): v for k, v in mc_pack["hdeltaj_cols"].items()}
    hcg_mc = {int(k): v for k, v in mc_pack["hdelta_hcg_cols"].items()}
    all_fc2ab_mc = sorted(set(i for v in fc2ab_mc_cols.values() for i in v))

    # Original ablation sets
    route_a_mc = set(int(x) for x in mc_pack["ablation_sets"]["route_a_full4"])
    route_b_mc = set((int(u), int(v)) for u, v in mc_pack["ablation_sets"]["route_b_mbon_to_dna03_edges"])
    route_c_mc = set(int(x) for x in mc_pack["ablation_sets"]["route_c_hubs"])

    # New candidate bypass sets (by exact cell type)
    mbon_set = set(mc.mbon_idx)
    direct_mbon_d2_edges = {
        (int(u), int(v))
        for u, v in zip(mc.pre_arr, mc.post_arr)
        if int(u) in mbon_set and int(v) in (d2l_mc, d2r_mc)
    }
    lal171_172 = {i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") in ("LAL171,LAL172", "LAL171", "LAL172")}
    cx_bypass = {i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") in ("FB4P,FB4Q", "FB4P_b", "CB.FB5F1")}
    print(f"New lesion sets: direct_mbon_d2_edges={len(direct_mbon_d2_edges)}, lal171_172={sorted(lal171_172)} ({len(lal171_172)}), cx_bypass={sorted(cx_bypass)} ({len(cx_bypass)})")

    kc_m_mc = np.zeros(N_mc, dtype=bool); kc_m_mc[mc.kc_idx] = True
    mb_m_mc = np.zeros(N_mc, dtype=bool); mb_m_mc[mc.mbon_idx] = True
    pm_mc = kc_m_mc[mc.pre_arr] & mb_m_mc[mc.post_arr]

    odor_L_mc, odor_R_mc = mc_pack["alpn_exc"]["L"], mc_pack["alpn_exc"]["R"]
    vis_L_mc, vis_R_mc = mc_pack["vpn_vis_balanced_lr"]["L"], mc_pack["vpn_vis_balanced_lr"]["R"]

    pe_pre_mc = torch.from_numpy(mc.pre_arr[pm_mc].astype(np.int64)).to(rtx.DEVICE)
    pe_post_mc = torch.from_numpy(mc.post_arr[pm_mc].astype(np.int64)).to(rtx.DEVICE)
    pe_w0_mc = torch.from_numpy((mc.cnt_arr[pm_mc] * mc.w_syn).astype(np.float32)).to(rtx.DEVICE)
    pe_mc = rtx.PlasticEdgeSet(pe_pre_mc, pe_post_mc, pe_w0_mc, 32)
    pre_np_mc, post_np_mc = mc.pre_arr[pm_mc], mc.post_arr[pm_mc]
    pam_s_mc, ppl1_s_mc = set(mc.pam_dom_idx), set(mc.ppl1_dom_idx)
    is_pam_mc = torch.tensor([int(v) in pam_s_mc for v in post_np_mc], device=rtx.DEVICE)
    is_ppl1_mc = torch.tensor([int(v) in ppl1_s_mc for v in post_np_mc], device=rtx.DEVICE)
    sens_mc = odor_L_mc + odor_R_mc + vis_L_mc + vis_R_mc
    sens_kcs_mc = np.unique(mc.post_arr[np.isin(mc.pre_arr, sens_mc) & kc_m_mc[mc.post_arr] & (mc.cnt_arr > 0)])
    real_kc_s_mc = set(int(k) for k in sens_kcs_mc)
    other_kcs_mc = np.array([k for k in mc.kc_idx if k not in real_kc_s_mc], dtype=np.int32)
    shuf_kcs_mc = np.random.default_rng(42).choice(other_kcs_mc, size=min(len(sens_kcs_mc), len(other_kcs_mc)), replace=False)
    is_real_mc = torch.tensor([int(u) in real_kc_s_mc for u in pre_np_mc], device=rtx.DEVICE)
    is_shuf_mc = torch.tensor([int(u) in set(int(k) for k in shuf_kcs_mc) for u in pre_np_mc], device=rtx.DEVICE)

    w_arm_mc = torch.empty((pe_w0_mc.shape[0], 32), dtype=torch.float32, device=rtx.DEVICE)
    w_arm_mc[:, 0:8] = pe_w0_mc.unsqueeze(1)
    w_arm_mc[:, 8:16] = torch.where(is_real_mc & is_ppl1_mc, pe_w0_mc * 0.05, torch.where(is_real_mc & is_pam_mc, pe_w0_mc * 1.95, pe_w0_mc)).unsqueeze(1)
    w_arm_mc[:, 16:24] = torch.where(is_real_mc & is_pam_mc, pe_w0_mc * 0.05, torch.where(is_real_mc & is_ppl1_mc, pe_w0_mc * 1.95, pe_w0_mc)).unsqueeze(1)
    w_arm_mc[:, 24:32] = torch.where(is_shuf_mc & is_pam_mc, pe_w0_mc * 0.05, torch.where(is_shuf_mc & is_ppl1_mc, pe_w0_mc * 1.95, pe_w0_mc)).unsqueeze(1)

    p_a2 = torch.zeros(N_mc, dtype=torch.float32, device=rtx.DEVICE)
    for i in odor_L_mc: p_a2[i] = 180.0
    for i in odor_R_mc: p_a2[i] = 40.0
    for i in vis_L_mc + vis_R_mc: p_a2[i] = 100.0
    goal_deg_mc = 2 * 45.0
    for c in range(8):
        er = rtx._cos_bump(c, goal_deg_mc - 90.0, 140.0, 2.0)
        hr = rtx._cos_bump(c, goal_deg_mc, 140.0, 2.0)
        jr = rtx._cos_bump(c, goal_deg_mc, 20.0, 0.0)
        for i in epg_mc_cols[c]: p_a2[i] = er
        for i in hcg_mc[c]: p_a2[i] = hr
        for i in hj_mc[c]: p_a2[i] = jr
    assert float(p_a2[torch.tensor(all_fc2ab_mc, device=rtx.DEVICE)].abs().sum().item()) == 0.0
    act_a2 = (p_a2 > 0).nonzero(as_tuple=False).squeeze(1)
    rates_a2 = p_a2[act_a2].unsqueeze(1).expand(-1, 32).contiguous()
    params_mc = rtx.LIFParams(dt=0.1, w_syn=mc.w_syn, t_delay=1.8)

    abc_nodes = route_a_mc | route_c_mc
    regimes = [
        ("LAL171_172_Only_Lesion", lal171_172, set()),
        ("ABC_Plus_Direct_DNa02", abc_nodes, route_b_mc | direct_mbon_d2_edges),
        ("ABC_D2_Plus_LAL171_172", abc_nodes | lal171_172, route_b_mc | direct_mbon_d2_edges),
        ("ABC_D2_LAL171_Plus_CXBypass", abc_nodes | lal171_172 | cx_bypass, route_b_mc | direct_mbon_d2_edges),
    ]

    report = {}
    with torch.no_grad():
        for ri, (rname, zp, ze) in enumerate(regimes):
            tr = time.perf_counter()
            keep_r = ~pm_mc
            if zp:
                keep_r = keep_r & (~np.isin(mc.pre_arr, list(zp)))
            if ze:
                z_e = np.fromiter(((int(u), int(v)) in ze for u, v in zip(mc.pre_arr, mc.post_arr)), dtype=bool, count=mc.pre_arr.size)
                keep_r = keep_r & (~z_e)
            W_r = rtx._build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N_mc, keep_r, rtx.DEVICE)
            pe_mc.weights.copy_(w_arm_mc)
            sim_r = rtx.LIFSimulator(N_mc, 32, W_r, params_mc, pe_mc, rtx.DEVICE, seed=320 + ri * 55)
            apl_r = rtx.GradedAPLFeedback(N_mc, 32, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw, mc.w_syn, 0.0005, 5.0, 0.1, rtx.DEVICE)
            sim_r.reset_state(); apl_r.reset()
            pi, pp = sim_r.configure_poisson_inputs(act_a2, rates_a2, True)
            sc = torch.zeros((N_mc, 32), dtype=torch.int32, device=rtx.DEVICE)
            for _ in rtx._tqdm(range(10000), desc=rname, leave=False):
                apl_r.inject_into_g(sim_r.g); spk = sim_r.step(pi, pp); apl_r.update(spk); sc.add_(spk.int())
            hz = sc.float().cpu().numpy()
            d2 = hz[d2l_mc] - hz[d2r_mc]
            arms_d = {nm: d2[ai * 8:(ai + 1) * 8].tolist() for ai, nm in enumerate(["Frozen", "Real_Shock", "Real_Reward", "Ortho_Shuf_Reward"])}
            rvs = rtx._welch_d(arms_d["Real_Reward"], arms_d["Real_Shock"])
            rvo = rtx._welch_d(arms_d["Real_Reward"], arms_d["Ortho_Shuf_Reward"])
            collapsed = (rvs["p"] > 0.05)
            report[rname] = {
                "dna02_diff": arms_d, "rew_vs_shk": rvs, "rew_vs_ortho": rvo,
                "fc2ab_shk_rew": [float(hz[all_fc2ab_mc, 8:16].mean()), float(hz[all_fc2ab_mc, 16:24].mean())],
                "wall_sec": float(time.perf_counter() - tr),
                "collapsed_zero_leak": bool(collapsed),
            }
            print(f"  [{rname:28s}] Rew-Shk={rvs['delta']:+6.2f} Hz (d={rvs['d']:+.2f}, p={rvs['p']:.2e}) | Rew-Ortho={rvo['delta']:+6.2f} | {time.perf_counter()-tr:.1f}s | {'ZERO_LEAK' if collapsed else 'STILL_LEAKS'}")
            del W_r, sim_r, apl_r
            torch.cuda.empty_cache()

    out = {
        "experiment": "exp_a3_05_malecns_bypass_lesion",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "direct_mbon_d2_edges": sorted([list(e) for e in direct_mbon_d2_edges]),
        "lal171_172": sorted(lal171_172),
        "cx_bypass": sorted(cx_bypass),
        "regimes": report,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
