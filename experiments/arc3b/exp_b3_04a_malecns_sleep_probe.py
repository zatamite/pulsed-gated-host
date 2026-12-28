"""Arc 3B Experiment 4a (Cross-Sex G_B1 Probe): MaleCNS v1.0 r2_floor5
Offline Sleep Replay & DPM / MBON11 / DAN_ab Firing Calibration Probe.

Purpose:
  1. Build the strict MaleCNS v1.0 compartment partition (using raw weight >= 5.0
     for DAN_gamma vs DAN_ab assignment because W5 mutes outgoing DAN->KC & DPM edges).
  2. Explicitly document MaleCNS W5 DPM IN/OUT signed vs raw edges.
  3. Measure live spiking rates & counterbalanced CS+ - CS- shifts during clean
     unlabeled replay (ZERO taste GRNs, ZERO external DAN/DPM Poisson) across
     APL = [0.0020, 0.0005, 0.0000] so exp_b3_04b consolidation parameters are
     empirically grounded rather than blindly copied from FlyWire v783.

Anti-cheating: @torch.no_grad() everywhere, zero taste GRNs / zero external DAN or DPM
Poisson during Phase B replay, strict E_gamma-only Wake (dW_ab == 0.0).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("experiments/arc3", "experiments/arc3b", "scripts"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_arc3_colab_notebook as nb_builder
import exp_a3_11_fb1h_pause_burst_clean_cross_sex as a311
import exp_b3_01_sleep_replay_dan_probe as b1
import exp_b3_01b_sleep_replay_apl_dpm_probe as b1b
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_04a_malecns_sleep_probe.json"

# Mac Job 18A-2 verified orthogonal MaleCNS Odor_C / Odor_D (100% ACh)
ODOR_C_MC = [710, 57056, 132255, 179, 128568, 130825]
ODOR_D_MC = [394, 2539, 7237, 12209, 126016, 126538, 129158, 129678]
DPM_MC = [1618, 2403]
MBON11_MC = [655, 1306]
MC_AB_SUBTYPES = ["PAM04", "PAM11", "PAM10", "PAM09", "PPL106", "PPL105"]


def partition_malecns_compartments(mc) -> dict[str, Any]:
    """Strict γ vs α/β partition on MaleCNS v1.0 r2_floor5.

    Uses raw feather weights (>= 5.0) strictly for DAN subtype dominance labeling
    because W5 sets outgoing dopamine (DAN->KC, DPM->all) signed weight to 0.0.
    All spiking dynamics still run strictly on W5 signed mc.pre_arr/post_arr/cnt_arr.
    """
    ann = pd.read_feather(rtx.MC_DIR / rtx.MC_ANN_FILE)
    wt = pd.read_feather(rtx.MC_DIR / rtx.MC_WT_FILE)
    active = np.array([int(b) for b in mc.ids], dtype=np.int64)
    ann_sub = ann[ann["bodyId"].isin(active)]
    t_map = {str(int(b)): ("" if pd.isna(t) else str(t)) for b, t in zip(ann_sub["bodyId"], ann_sub["type"])}
    hb_map = {str(int(b)): ("" if pd.isna(t) else str(t)) for b, t in zip(ann_sub["bodyId"], ann_sub["hemibrainType"])}
    fw_map = {str(int(b)): ("" if pd.isna(t) else str(t)) for b, t in zip(ann_sub["bodyId"], ann_sub["flywireType"])}

    def _tokens(i: int) -> list[str]:
        b = mc.ids[i]
        return [fw_map.get(b, ""), t_map.get(b, ""), hb_map.get(b, "")]

    dpm = sorted(i for i in range(mc.n_neurons) if "DPM" in _tokens(i))
    mbon11 = sorted(i for i in range(mc.n_neurons) if "MBON11" in _tokens(i))
    assert dpm == sorted(DPM_MC), f"DPM mismatch: {dpm} vs {DPM_MC}"
    assert mbon11 == sorted(MBON11_MC), f"MBON11 mismatch: {mbon11} vs {MBON11_MC}"

    kc_g = sorted(i for i in mc.kc_idx if any(x.startswith("KCg") for x in _tokens(i)))
    kc_ab = sorted(i for i in mc.kc_idx if any(x.startswith("KCab") for x in _tokens(i)))
    kc_g_s, kc_ab_s = set(kc_g), set(kc_ab)
    mbon_s = set(mc.mbon_idx)
    pam_dom_s, ppl1_dom_s = set(mc.pam_dom_idx), set(mc.ppl1_dom_idx)

    # MBON lobe assignment on signed excitatory KC->MBON edges
    m_to_mb = np.isin(mc.post_raw, np.array(sorted(mbon_s), dtype=np.int32)) & (mc.cnt_raw > 0)
    sg, sab = Counter(), Counter()
    for u, v, w in zip(mc.pre_raw[m_to_mb], mc.post_raw[m_to_mb], mc.cnt_raw[m_to_mb]):
        ui, vi = int(u), int(v)
        if ui in kc_g_s:
            sg[vi] += float(w)
        if ui in kc_ab_s:
            sab[vi] += float(w)

    mbon_g_only, mbon_ab_only, mbon_both = [], [], []
    for m in sorted(mc.mbon_idx):
        if sg[m] >= 50.0 and sab[m] >= 50.0:
            mbon_both.append(m)
        elif sg[m] >= 50.0:
            mbon_g_only.append(m)
        elif sab[m] >= 50.0:
            mbon_ab_only.append(m)

    mbon_g_set, mbon_ab_set = set(mbon_g_only), set(mbon_ab_only)
    assert mbon_g_set.isdisjoint(mbon_ab_set)
    assert set(mbon11).isdisjoint(mbon_ab_set)

    mbon_g_pam = sorted(m for m in mbon_g_only if m in pam_dom_s)
    mbon_g_ppl1_only = sorted(m for m in mbon_g_only if m in ppl1_dom_s)
    mbon_g_ppl1 = sorted(set(mbon_g_ppl1_only) | set(mbon11))
    mbon_ab_pam = sorted(m for m in mbon_ab_only if m in pam_dom_s)
    mbon_ab_ppl1 = sorted(m for m in mbon_ab_only if m in ppl1_dom_s)

    # Raw feather weights >= 5.0 strictly for DAN assignment & W5 muting audit
    pre_all = np.searchsorted(active, wt["body_pre"].to_numpy(np.int64)).astype(np.int32)
    post_all = np.searchsorted(active, wt["body_post"].to_numpy(np.int64)).astype(np.int32)
    rw = wt["weight"].to_numpy(np.float32)

    dpm_in_raw = np.isin(post_all, dpm) & (rw >= 5.0)
    dpm_out_raw = np.isin(pre_all, dpm) & (rw >= 5.0)
    w5_audit = {
        "dpm_in_raw_edges": int(dpm_in_raw.sum()),
        "dpm_in_raw_syn": float(rw[dpm_in_raw].sum()),
        "dpm_in_signed_edges": int(np.isin(mc.post_arr, dpm).sum()),
        "dpm_out_raw_edges": int(dpm_out_raw.sum()),
        "dpm_out_raw_syn": float(rw[dpm_out_raw].sum()),
        "dpm_out_signed_edges": int(np.isin(mc.pre_arr, dpm).sum()),
    }

    dan_all = sorted(i for i in range(mc.n_neurons) if any(x.startswith(("PAM", "PPL1")) for x in _tokens(i)))
    dan_g, dan_ab = Counter(), Counter()
    m_d = np.isin(pre_all, dan_all) & (rw >= 5.0)
    for u, v, w in zip(pre_all[m_d], post_all[m_d], rw[m_d]):
        ui, vi = int(u), int(v)
        if vi in kc_g_s or vi in mbon_g_set:
            dan_g[ui] += float(w)
        if vi in kc_ab_s or vi in mbon_ab_set:
            dan_ab[ui] += float(w)

    dan_g_strict = sorted(i for i in dan_all if dan_g[i] >= 10.0 and dan_g[i] > dan_ab[i])
    dan_ab_strict = sorted(i for i in dan_all if dan_ab[i] >= 10.0 and dan_ab[i] > dan_g[i])
    assert set(dan_g_strict).isdisjoint(dan_ab_strict)

    pam_g_all = [i for i in dan_g_strict if any(x.startswith("PAM") for x in _tokens(i))]
    pam_g_top40 = sorted(sorted(pam_g_all, key=lambda i: dan_g[i], reverse=True)[:40])
    ppl1_g_strict = sorted(i for i in dan_g_strict if any(x.startswith("PPL1") for x in _tokens(i)))
    pam_ab_strict = sorted(i for i in dan_ab_strict if any(x.startswith("PAM") for x in _tokens(i)))
    ppl1_ab_strict = sorted(i for i in dan_ab_strict if any(x.startswith("PPL1") for x in _tokens(i)))
    subtypes = {
        st: sorted(i for i in dan_ab_strict if mc.id_to_ct.get(mc.ids[i], "") == st or t_map.get(mc.ids[i], "") == st)
        for st in MC_AB_SUBTYPES
    }

    print(
        f"[MaleCNS Partition] KC_g={len(kc_g)} KC_ab={len(kc_ab)} | "
        f"MBON_g_only={len(mbon_g_only)} (PAM={len(mbon_g_pam)}/PPL1={len(mbon_g_ppl1_only)}) + MBON11={mbon11} | "
        f"MBON_ab_only={len(mbon_ab_only)} (PAM={len(mbon_ab_pam)}/PPL1={len(mbon_ab_ppl1)}) | "
        f"DAN_g_strict={len(dan_g_strict)} (PAM_top40={len(pam_g_top40)}/PPL1={len(ppl1_g_strict)}) | "
        f"DAN_ab_strict={len(dan_ab_strict)} (PAM={len(pam_ab_strict)}/PPL1={len(ppl1_ab_strict)})"
    )
    print(f"  [W5 DPM Audit] IN raw={w5_audit['dpm_in_raw_edges']} ({w5_audit['dpm_in_raw_syn']:.0f} syn) / signed={w5_audit['dpm_in_signed_edges']} | OUT raw={w5_audit['dpm_out_raw_edges']} ({w5_audit['dpm_out_raw_syn']:.0f} syn) / signed={w5_audit['dpm_out_signed_edges']}")
    print("  DAN_ab subtypes:", {k: len(v) for k, v in subtypes.items()})

    return {
        "kc_g": kc_g,
        "kc_ab": kc_ab,
        "mbon_g_only": mbon_g_only,
        "mbon_g_pam": mbon_g_pam,
        "mbon_g_ppl1_only": mbon_g_ppl1_only,
        "mbon_g_ppl1": mbon_g_ppl1,
        "mbon_g_plastic_targets": sorted(mbon_g_set | set(mbon11)),
        "mbon_ab_only": mbon_ab_only,
        "mbon_ab_pam": mbon_ab_pam,
        "mbon_ab_ppl1": mbon_ab_ppl1,
        "mbon_both": mbon_both,
        "mbon11": mbon11,
        "dpm": dpm,
        "dan_all": dan_all,
        "dan_g_strict": dan_g_strict,
        "pam_g_top40": pam_g_top40,
        "ppl1_g_strict": ppl1_g_strict,
        "dan_ab_strict": dan_ab_strict,
        "pam_ab_strict": pam_ab_strict,
        "ppl1_ab_strict": ppl1_ab_strict,
        "subtypes": subtypes,
        "w5_audit": w5_audit,
    }


def _clone_center(tr_vals: np.ndarray, fr_vals: np.ndarray, c1_flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(tr_vals, dtype=np.float64)
    f = np.asarray(fr_vals, dtype=np.float64)
    m0, m1 = ~c1_flags, c1_flags
    t_cc, f_cc = np.empty_like(t), np.empty_like(f)
    t_cc[m0], f_cc[m0] = t[m0] - f[m0].mean(), f[m0] - f[m0].mean()
    t_cc[m1], f_cc[m1] = t[m1] - f[m1].mean(), f[m1] - f[m1].mean()
    return t_cc, f_cc


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    mcp = packs["malecns_v1"]
    odor_a = sorted(set(mcp["odor_a"]["L"] + mcp["odor_a"]["R"]))
    odor_b = sorted(set(mcp["odor_b"]["L"] + mcp["odor_b"]["R"]))

    mc = rtx.load_malecns_v1_r2_floor5(rtx.MC_DIR, w_syn=0.320, min_weight=5.0)
    rtx.verify_landmarks(mc, mcp, "MaleCNS")
    N = mc.n_neurons
    part = partition_malecns_compartments(mc)

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[mc.pre_arr] & mb_g_t_m[mc.post_arr]
    e_ab_mask = kc_ab_m[mc.pre_arr] & mb_ab_o_m[mc.post_arr]

    W_base = rtx._build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N, ~e_gamma_mask, rtx.DEVICE)
    pg_pre = torch.from_numpy(mc.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_post = torch.from_numpy(mc.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pg_w0 = torch.from_numpy((mc.cnt_arr[e_gamma_mask] * mc.w_syn).astype(np.float32)).to(rtx.DEVICE)
    print(f"[Edges] E_gamma={int(e_gamma_mask.sum())} | E_ab={int(e_ab_mask.sum())} (frozen in W_base)")

    # Phase A: Counterbalanced Wake (B=16, 4.6 s, E_gamma ONLY)
    B_w = 16
    c0_w = [0, 1, 2, 3, 8, 9, 10, 11]
    c1_w = [4, 5, 6, 7, 12, 13, 14, 15]
    pe_g = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w)
    plast = rtx.MBKeyedPlasticity(
        pe_g, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 8,
        eta=0.08, w_syn=mc.w_syn,
    )
    norm = rtx.SoftEINormBank(pe_g, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 8)
    sim = rtx.LIFSimulator(N, B_w, W_base, rtx.LIFParams(w_syn=mc.w_syn, t_delay=1.8), pe_g, rtx.DEVICE, seed=42)
    apl = rtx.GradedAPLFeedback(N, B_w, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw, mc.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim.reset_state(); apl.reset(); plast.reset_traces()

    pi_a, pp_a = sim.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w, [
        (odor_a, slice(0, B_w), 150.0),
        (a311.SUGAR_MC, c0_w, 100.0), (part["pam_g_top40"], c0_w, 150.0),
        (a311.BITTER_MC, c1_w, 100.0), (part["ppl1_g_strict"], c1_w, 150.0),
    ]), True)
    pi_b, pp_b = sim.configure_poisson_inputs(*b1b._make_lane_poisson(N, B_w, [
        (odor_b, slice(0, B_w), 150.0),
        (a311.BITTER_MC, c0_w, 100.0), (part["ppl1_g_strict"], c0_w, 150.0),
        (a311.SUGAR_MC, c1_w, 100.0), (part["pam_g_top40"], c1_w, 150.0),
    ]), True)

    soff = 0
    for bout in (1, 2):
        b1._run_window(sim, apl, pi_a, pp_a, 10000, plast=plast, norm=norm, step_offset=soff, desc=f"MC Wake B{bout} A")
        soff += 10000
        b1._run_window(sim, apl, None, None, 2000, plast=plast, norm=norm, step_offset=soff, desc="MC Wash1")
        soff += 2000
        b1._run_window(sim, apl, pi_b, pp_b, 10000, plast=plast, norm=norm, step_offset=soff, desc=f"MC Wake B{bout} B")
        soff += 10000
        if bout == 1:
            b1._run_window(sim, apl, None, None, 2000, plast=plast, norm=norm, step_offset=soff, desc="MC Wash2")
            soff += 2000

    dw = (pe_g.weights - pg_w0.unsqueeze(1)).abs()
    dw_fr = float(dw[:, 0:8].max().item())
    dw_tr = float(dw[:, 8:16].mean().item())
    assert dw_fr == 0.0 and dw_tr > 0.0
    print(f"[Phase A Wake] dW_g Frozen_max={dw_fr:.6f} | Trained_mean={dw_tr:.6f}")
    w_fr = pe_g.weights[:, 0:8].detach().clone()
    w_tr = pe_g.weights[:, 8:16].detach().clone()
    del plast, norm, sim, apl
    torch.cuda.empty_cache()

    # Phase B: 3-Regime Clean Offline Replay Probe (ZERO taste GRNs, ZERO external DAN/DPM Poisson)
    forbidden = sorted(set(part["dan_all"]) | set(a311.SUGAR_MC) | set(a311.BITTER_MC) | set(part["dpm"]))
    regimes = [("Wake_APL_0.0020", 0.0020), ("Sleep_APL_0.0005", 0.0005), ("DeepSleep_APL_0.0000", 0.0000)]
    c1_b = np.array([False] * 4 + [True] * 4, dtype=bool)
    pops = {
        "KC_g": part["kc_g"],
        "KC_ab": part["kc_ab"],
        "DPM": part["dpm"],
        "MBON11": part["mbon11"],
        "MBON_g_PAM": part["mbon_g_pam"],
        "MBON_g_PPL1_only": part["mbon_g_ppl1_only"],
        "MBON_ab_PAM": part["mbon_ab_pam"],
        "MBON_ab_PPL1": part["mbon_ab_ppl1"],
        "PAM_ab": part["pam_ab_strict"],
        "PPL1_ab": part["ppl1_ab_strict"],
    }
    for st_k, st_v in part["subtypes"].items():
        if st_v:
            pops[st_k] = st_v

    pe_r = rtx.PlasticEdgeSet(pg_pre, pg_post, pg_w0, B_w)
    pe_r.weights.copy_(torch.cat([w_fr, w_tr], dim=1))
    sa_i, sa_r = b1b._make_lane_poisson(N, B_w, [(odor_a, slice(0, B_w), 150.0)], forbidden=forbidden, tag="MC_Sleep_A")
    sb_i, sb_r = b1b._make_lane_poisson(N, B_w, [(odor_b, slice(0, B_w), 150.0)], forbidden=forbidden, tag="MC_Sleep_B")

    results_regimes: dict[str, Any] = {}
    for rname, apl_g in regimes:
        sim_r = rtx.LIFSimulator(N, B_w, W_base, rtx.LIFParams(w_syn=mc.w_syn, t_delay=1.8), pe_r, rtx.DEVICE, seed=142)
        apl_r = b1b.PerLaneGradedAPL(N, B_w, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw, [apl_g] * B_w, mc.w_syn, 5.0, 0.1, rtx.DEVICE)
        sim_r.reset_state(); apl_r.reset()
        pia, ppa = sim_r.configure_poisson_inputs(sa_i, sa_r, True)
        pib, ppb = sim_r.configure_poisson_inputs(sb_i, sb_r, True)

        def _probe(pi, pp, desc: str) -> np.ndarray:
            sc = torch.zeros((N, B_w), dtype=torch.int32, device=rtx.DEVICE)
            with torch.no_grad():
                for _ in rtx._tqdm(range(10000), desc=desc, leave=False):
                    apl_r.inject_into_g(sim_r.g)
                    spk = sim_r.step(pi, pp)
                    apl_r.update(spk)
                    sc.add_(spk.int())
            return sc.float().cpu().numpy()  # 1.0 s -> Hz

        hza = _probe(pia, ppa, f"MC {rname} OdorA")
        hzb = _probe(pib, ppb, f"MC {rname} OdorB")
        del sim_r, apl_r
        torch.cuda.empty_cache()

        rm: dict[str, Any] = {}
        print(f"\n--- Regime: {rname} (CS+ / CS− / clone-centered Δ Hz) ---")
        for pk, pidx in pops.items():
            ra = hza[pidx, :].mean(0)
            rb = hzb[pidx, :].mean(0)
            dr_cs = np.where(np.tile(c1_b, 2), rb - ra, ra - rb)
            fr_dr, tr_dr = dr_cs[0:8], dr_cs[8:16]
            t_cc, f_cc = _clone_center(tr_dr, fr_dr, c1_b)
            w_raw = rtx._welch_d(tr_dr.tolist(), fr_dr.tolist())
            w_cc = rtx._welch_d(t_cc.tolist(), f_cc.tolist())
            tr_cs_p = float(np.where(c1_b, rb[8:16], ra[8:16]).mean())
            tr_cs_m = float(np.where(c1_b, ra[8:16], rb[8:16]).mean())
            rm[pk] = {
                "n": len(pidx),
                "tr_mean_hz": float((tr_cs_p + tr_cs_m) * 0.5),
                "tr_cs_plus_hz": tr_cs_p,
                "tr_cs_minus_hz": tr_cs_m,
                "tr_delta_hz": float(tr_dr.mean()),
                "fr_delta_hz": float(fr_dr.mean()),
                "raw_welch": w_raw,
                "cc_welch": w_cc,
            }
            print(f"  {pk:18s} ({len(pidx):4d}n) | Tr={tr_cs_p:6.2f}/{tr_cs_m:6.2f} (Δ={tr_dr.mean():+6.2f}) | Fr Δ={fr_dr.mean():+6.2f} | ccΔ={w_cc['delta']:+6.2f} d={w_cc['d']:+5.2f} p={w_cc['p']:.2e}")
        results_regimes[rname] = rm

    out = {
        "experiment": "exp_b3_04a_malecns_sleep_probe",
        "connectome": "malecns_v1_r2_floor5",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "w5_audit": part["w5_audit"],
        "partition_counts": {k: len(v) for k, v in part.items() if isinstance(v, list)},
        "wake_dw": {"frozen_max": dw_fr, "trained_mean": dw_tr},
        "regimes": results_regimes,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
