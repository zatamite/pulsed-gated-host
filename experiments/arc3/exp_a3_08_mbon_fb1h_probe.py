"""Fast ~5-min GPU probe: Can real odor + Sugar GRN + PAM/PPL1 naturally fire FB1H/FB4M/FB1C/FB5H?

Zero direct Poisson on FB1H / FB4M / FB1C / FB5H / FC2AB.
Tests BOTH FlyWire v783 AND MaleCNS v1.0 r2_floor5 across 4 conditions (B=32, N=8/arm):
  0. Baseline_OdorA_Only   (Odor_A 150 Hz + vis 100 Hz + EPG/PFNd/hDeltaB)
  1. OdorA_Plus_Sugar_PAM  (+ Sugar GRN 100 Hz + PAM_DAN 150 Hz, Frozen MB)
  2. OdorA_Plus_Sugar_RewW (+ Sugar GRN 100 Hz + PAM_DAN 150 Hz, Real_Reward KC->MBON weights 0.05/1.95)
  3. OdorA_Plus_Bitter_Shk (+ Bitter GRN 100 Hz + PPL1_DAN 150 Hz, Real_Shock KC->MBON weights 1.95/0.05)

Also measures live FC2AB, hDelta_ab, hDeltaB, PFNd, PFL3_L/R, MBON_PAM/PPL1, and DNa02_L/R firing rates
so we know immediately which FB-DAN fires most cleanly and what firing threshold separates reward vs baseline/punish!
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

OUT_JSON = REPO_ROOT / "results" / "arc3" / "phase3_rtx" / "exp_a3_08_mbon_fb1h_probe.json"
ARMS = ["OdorA_Only", "OdorA_Sugar_Frozen", "OdorA_Sugar_RewW", "OdorA_Bitter_ShkW"]


def _probe_one(bundle, pack: dict, label: str, apl_gain: float, fb_dans: dict[str, list[int]],
               odor_a: list[int], vis: list[int], epg_cols: dict[int, list[int]],
               hdb_cols: dict[int, list[int]], pfnd_cols: dict[int, list[int]],
               hdab_cols: dict[int, list[int]], fc2ab_cols: dict[int, list[int]],
               p3l: list[int], p3r: list[int], d2l: int, d2r: int, is_v783: bool) -> dict:
    t0 = time.perf_counter()
    N, B = bundle.n_neurons, 32
    kc_m = np.zeros(N, dtype=bool); kc_m[bundle.kc_idx] = True
    mb_m = np.zeros(N, dtype=bool); mb_m[bundle.mbon_idx] = True
    pm = kc_m[bundle.pre_arr] & mb_m[bundle.post_arr]
    W_f = rtx._build_csr_from_arrays(bundle.pre_arr, bundle.post_arr, bundle.cnt_arr, bundle.w_syn, N, ~pm, rtx.DEVICE)
    pe_pre = torch.from_numpy(bundle.pre_arr[pm].astype(np.int64)).to(rtx.DEVICE)
    pe_post = torch.from_numpy(bundle.post_arr[pm].astype(np.int64)).to(rtx.DEVICE)
    pe_w0 = torch.from_numpy((bundle.cnt_arr[pm] * bundle.w_syn).astype(np.float32)).to(rtx.DEVICE)
    pe = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B)

    pre_np, post_np = bundle.pre_arr[pm], bundle.post_arr[pm]
    pam_s, ppl1_s = set(bundle.pam_dom_idx), set(bundle.ppl1_dom_idx)
    is_pam = torch.tensor([int(v) in pam_s for v in post_np], device=rtx.DEVICE)
    is_ppl1 = torch.tensor([int(v) in ppl1_s for v in post_np], device=rtx.DEVICE)
    sens = odor_a + vis
    sens_kcs = set(int(k) for k in np.unique(bundle.post_arr[np.isin(bundle.pre_arr, sens) & kc_m[bundle.post_arr] & (bundle.cnt_arr > 0)]))
    is_real = torch.tensor([int(u) in sens_kcs for u in pre_np], device=rtx.DEVICE)

    w_arm = torch.empty((pe_w0.shape[0], B), dtype=torch.float32, device=rtx.DEVICE)
    w_arm[:, 0:16] = pe_w0.unsqueeze(1)
    w_arm[:, 16:24] = torch.where(is_real & is_pam, pe_w0 * 0.05, torch.where(is_real & is_ppl1, pe_w0 * 1.95, pe_w0)).unsqueeze(1)
    w_arm[:, 24:32] = torch.where(is_real & is_ppl1, pe_w0 * 0.05, torch.where(is_real & is_pam, pe_w0 * 1.95, pe_w0)).unsqueeze(1)
    pe.weights.copy_(w_arm)

    # Zero direct Poisson on FB-DANs and FC2AB!
    all_fbd = set(i for v in fb_dans.values() for i in v)
    all_fc2 = set(i for v in fc2ab_cols.values() for i in v)
    all_hdab = sorted(set(i for v in hdab_cols.values() for i in v))
    all_hdb = sorted(set(i for v in hdb_cols.values() for i in v))
    all_pfnd = sorted(set(i for v in pfnd_cols.values() for i in v))

    p_m = torch.zeros((N, B), dtype=torch.float32, device=rtx.DEVICE)
    for i in odor_a:
        p_m[i, :] = 150.0
    for i in vis:
        p_m[i, :] = 100.0
    # Wind/traveling-direction bump at col 1 (45°) via PFNd + hDeltaB + EPG (0° offset)
    for c in range(8):
        ang = 45.0
        for i in epg_cols.get(c, []):
            p_m[i, :] = rtx._cos_bump(c, ang, 140.0, 2.0)
        for i in pfnd_cols.get(c, []):
            p_m[i, :] = rtx._cos_bump(c, ang, 140.0, 0.0)
        for i in hdb_cols.get(c, []):
            p_m[i, :] = rtx._cos_bump(c, ang, 200.0, 0.0)
    # Sugar/PAM on arms 1 & 2; Bitter/PPL1 on arm 3
    if is_v783:
        for i in bundle.sugar_idx:
            p_m[i, 8:24] = 100.0
        for i in bundle.bitter_idx:
            p_m[i, 24:32] = 100.0
    for i in bundle.pam_dan_top40:
        p_m[i, 8:24] = 150.0
    for i in bundle.ppl1_dan_idx:
        p_m[i, 24:32] = 150.0

    assert float(p_m[torch.tensor(sorted(all_fbd | all_fc2), device=rtx.DEVICE)].abs().sum().item()) == 0.0, "Zero direct Poisson on FB-DANs/FC2!"
    act = (p_m.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    rates = p_m[act].contiguous()

    sim = rtx.LIFSimulator(N, B, W_f, rtx.LIFParams(w_syn=bundle.w_syn, t_delay=1.8), pe, rtx.DEVICE, seed=42)
    apl = rtx.GradedAPLFeedback(N, B, bundle.apl_l, bundle.apl_r, bundle.kc_idx, bundle.pre_raw, bundle.post_raw, bundle.cnt_raw, bundle.w_syn, apl_gain, 5.0, 0.1, rtx.DEVICE)
    sim.reset_state(); apl.reset()
    pi, pp = sim.configure_poisson_inputs(act, rates, True)
    sc = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    with torch.no_grad():
        for _ in rtx._tqdm(range(10000), desc=f"Probe {label}", leave=False):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            sc.add_(spk.int())
    hz = sc.float().cpu().numpy()

    def _mean_arm(idxs: list[int], ai: int) -> tuple[float, float]:
        if not idxs:
            return 0.0, 0.0
        vals = hz[idxs, ai * 8:(ai + 1) * 8].mean(axis=0)
        return float(vals.mean()), float(vals.std(ddof=1))

    res = {"label": label, "wall_sec": float(time.perf_counter() - t0), "n_sens_kcs": len(sens_kcs), "arms": {}}
    print(f"\n=== {label} (sens_KCs={len(sens_kcs)}, {res['wall_sec']:.1f} s) ===")
    hdr = f"  {'Arm':20s} | " + " | ".join(f"{k:>10s}" for k in fb_dans.keys()) + " | {'MB_PAM/L1':>11s} | {'FC2/hDa':>9s} | {'DNa02':>7s}"
    print(hdr)
    for ai, nm in enumerate(ARMS):
        entry = {}
        fbd_s = []
        for k, idxs in fb_dans.items():
            mu, sd = _mean_arm(idxs, ai)
            entry[k] = {"mean": mu, "sd": sd, "vals": hz[idxs, ai * 8:(ai + 1) * 8].mean(axis=0).tolist() if idxs else []}
            fbd_s.append(f"{mu:5.1f}±{sd:4.1f}")
        mp, _ = _mean_arm(bundle.pam_dom_idx, ai)
        ml, _ = _mean_arm(bundle.ppl1_dom_idx, ai)
        fc, _ = _mean_arm(sorted(all_fc2), ai)
        hd, _ = _mean_arm(all_hdab, ai)
        d2 = (hz[d2l, ai * 8:(ai + 1) * 8] - hz[d2r, ai * 8:(ai + 1) * 8])
        entry["mbon_pam_hz"] = mp; entry["mbon_ppl1_hz"] = ml
        entry["fc2ab_hz"] = fc; entry["hdab_hz"] = hd
        entry["hdb_hz"] = _mean_arm(all_hdb, ai)[0]
        entry["pfnd_hz"] = _mean_arm(all_pfnd, ai)[0]
        entry["pfl3_l_hz"] = _mean_arm(p3l, ai)[0]
        entry["pfl3_r_hz"] = _mean_arm(p3r, ai)[0]
        entry["dna02_diff_mean"] = float(d2.mean()); entry["dna02_diff_sd"] = float(d2.std(ddof=1))
        res["arms"][nm] = entry
        print(f"  {nm:20s} | " + " | ".join(fbd_s) + f" | {mp:5.1f}/{ml:5.1f} | {fc:4.1f}/{hd:4.1f} | {d2.mean():+7.1f}")

    # Report RewW vs OdorA_Only and RewW vs ShkW Welch tests on each FB-DAN
    res["welch"] = {}
    for k in fb_dans.keys():
        if not fb_dans[k]:
            continue
        w_r_o = rtx._welch_d(res["arms"]["OdorA_Sugar_RewW"][k]["vals"], res["arms"]["OdorA_Only"][k]["vals"])
        w_r_s = rtx._welch_d(res["arms"]["OdorA_Sugar_RewW"][k]["vals"], res["arms"]["OdorA_Bitter_ShkW"][k]["vals"])
        w_f_o = rtx._welch_d(res["arms"]["OdorA_Sugar_Frozen"][k]["vals"], res["arms"]["OdorA_Only"][k]["vals"])
        res["welch"][k] = {"RewW_vs_Odor": w_r_o, "RewW_vs_ShkW": w_r_s, "SugFr_vs_Odor": w_f_o}
        print(f"  [{k:5s}] SugFr-Odor={w_f_o['delta']:+6.2f} Hz (p={w_f_o['p']:.2e}) | RewW-Odor={w_r_o['delta']:+6.2f} Hz (p={w_r_o['p']:.2e}) | RewW-ShkW={w_r_s['delta']:+6.2f} Hz (p={w_r_s['p']:.2e})")

    del W_f, pe, sim, apl
    torch.cuda.empty_cache()
    return res


def main() -> None:
    t0 = time.perf_counter()
    packs = nb_builder._load_embedded_packs()
    v7, mc_pack = packs["v783"], packs["malecns_v1"]

    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    v7_10c = v7["m10c"]
    fb_v7 = {
        "FB1H": v7_10c["fb1h"]["L"] + v7_10c["fb1h"]["R"],
        "FB4M": v7_10c["fb4m"]["L"] + v7_10c["fb4m"]["R"],
        "FB1C": v7_10c["fb1c"]["L"] + v7_10c["fb1c"]["R"],
        "FB5H": v7_10c["fb5h"]["L"] + v7_10c["fb5h"]["R"],
    }
    fc2ab_v7 = {int(c): [i for i in v if fw.id_to_ct.get(fw.ids[i], "") in ("FC2A", "FC2B")] for c, v in v7["fc2_cols"].items()}
    p3l_v7 = [i for v in v7["pfl3_l_cols"].values() for i in v]
    p3r_v7 = [i for v in v7["pfl3_r_cols"].values() for i in v]
    r_v7 = _probe_one(
        fw, v7, "FlyWire_v783", 0.002, fb_v7,
        v7["odor_a"]["L"] + v7["odor_a"]["R"], v7["vis_l"] + v7["vis_r"],
        {int(k): v for k, v in v7["epg_cols"].items()},
        {int(k): v for k, v in v7_10c["hdeltab_cols"].items()},
        {int(k): v for k, v in v7_10c["pfnd_cols_pb"].items()},
        {int(k): v for k, v in v7["hdelta"]["hDelta_ab_pool_cols"].items()},
        fc2ab_v7, p3l_v7, p3r_v7, int(v7["dna02_l"]), int(v7["dna02_r"]), True,
    )
    del fw

    mc = rtx.load_malecns_v1_r2_floor5(rtx.MC_DIR, w_syn=0.320, min_weight=5.0)
    mc_10c = mc_pack["m10c"]
    # Grab FB4M/FB1C/FB5H by cell type on MaleCNS too
    fb_mc = {
        "FB1H": mc_10c["fb1h"]["L"] + mc_10c["fb1h"]["R"],
        "FB4M": [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "FB4M"],
        "FB1C": [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "FB1C"],
        "FB5H": [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "FB5H"],
    }
    fc2ab_mc = {int(c): list(mc_10c["fc2a_cols"][str(c)]) + list(mc_10c["fc2b_cols"][str(c)]) for c in range(8)}
    hdab_mc = {c: list(mc_pack["hdeltaj_cols"][str(c)]) + list(mc_pack["hdelta_hcg_cols"][str(c)]) for c in range(8)}
    p3l_mc = [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "PFL3" and mc.id_to_side.get(b, "") == "left"]
    p3r_mc = [i for i, b in enumerate(mc.ids) if mc.id_to_ct.get(b, "") == "PFL3" and mc.id_to_side.get(b, "") == "right"]
    r_mc = _probe_one(
        mc, mc_pack, "MaleCNS_r2_floor5", 0.0005, fb_mc,
        mc_pack["odor_a"]["L"] + mc_pack["odor_a"]["R"],
        mc_pack["vpn_vis_balanced_lr"]["L"] + mc_pack["vpn_vis_balanced_lr"]["R"],
        rtx.get_verified_malecns_epg_cols(mc_pack),
        {int(k): v for k, v in mc_10c["hdeltab_cols"].items()},
        {int(k): v for k, v in mc_10c["pfnd_cols_pb"].items()},
        hdab_mc, fc2ab_mc, p3l_mc, p3r_mc, int(mc_pack["dna02_l"]), int(mc_pack["dna02_r"]), False,
    )

    out = {
        "experiment": "exp_a3_08_mbon_fb1h_probe",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "v783": r_v7, "malecns": r_mc,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
