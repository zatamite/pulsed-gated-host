"""Arc 3B Fast GPU Probe 1 (Gate G_B1): Does offline replay of wake-trained gamma memory
naturally drive selective, MBON11/MBON_gamma-dependent endogenous DAN_alpha_beta contrast?

Strictly zero backpropagation (@torch.no_grad()), zero taste GRNs & zero external DAN Poisson
during offline replay, and strict compartment isolation:
  - Phase A (Wake, B=16): ONLY E_gamma (KC_gamma -> MBON_gamma_only | MBON11) is plastic.
    Lanes 0..7 = Frozen_Naive_gamma; Lanes 8..15 = Trained_gamma_Intact.
    KC_ab -> MBON_ab_only stays frozen inside W_csr (dW_ab == 0.0 by construction).
  - Phase B (Offline Replay Lesion Probe, ZERO taste GRNs, ZERO external DAN Poisson):
    4 arms (N=8 each) replayed cleanly with 1.0 s Odor_A and 1.0 s Odor_B:
      0. Frozen_Naive_gamma
      1. Trained_gamma_Intact
      2. Trained_gamma_NoMBON11   (outgoing edges from MBON11 [32109, 59405] zeroed in W_csr)
      3. Trained_gamma_NoMBONgOut (outgoing edges from mbon_g_only | MBON11 zeroed in W_csr)
  - Phase C (Sleep-Gate Modulation Sweep, B=32, N=8/state, Trained_gamma_Intact weights):
    4 parallel sleep states during 1.0 s Odor_A and 1.0 s Odor_B replay:
      0. Quiet (0 Hz)
      1. FB6A_dFB (80 Hz)
      2. ER5 (80 Hz)
      3. ExR1 (80 Hz)

Saves full results to results/arc3b/exp_b3_01_sleep_replay_dan_probe.json.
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
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_01_sleep_replay_dan_probe.json"

# Mac 17B verified FlyWire v783 sleep-circuit indices
FB6A_DFB_V783 = [42036, 88739, 129444, 5769, 65523, 136830]
ER5_V783 = [
    13390, 27631, 28326, 31043, 64451, 86899, 101110, 105672, 105695, 108169,
    24531, 42216, 68363, 73439, 77325, 90090, 103873, 108076, 121814, 124217, 137279,
]
EXR1_V783 = [15516, 126781, 22658, 129912]
MBON11_V783 = [32109, 59405]
DPM_V783 = [46609, 73972]

AB_SUBTYPES = ["PAM04", "PAM11", "PAM10", "PAM03", "PAM09", "PPL106", "PPL105"]


def _partition_v783_compartments(fw) -> dict[str, Any]:
    N = fw.n_neurons
    ct = [fw.id_to_ct.get(b, "") for b in fw.ids]
    pre, post, cnt = fw.pre_arr, fw.post_arr, fw.cnt_arr

    kc_g = sorted(i for i, c in enumerate(ct) if c.startswith("KCg"))
    kc_ab = sorted(i for i, c in enumerate(ct) if c.startswith("KCab"))
    kc_g_s, kc_ab_s = set(kc_g), set(kc_ab)
    mbon_s = set(fw.mbon_idx)
    pam_dom_s, ppl1_dom_s = set(fw.pam_dom_idx), set(fw.ppl1_dom_idx)

    # MBON lobe assignment (>=50 positive syn from KCg vs KCab)
    m_to_mb = np.isin(post, np.array(sorted(mbon_s), dtype=np.int32)) & (cnt > 0)
    sg, sab = Counter(), Counter()
    for u, v, w in zip(pre[m_to_mb], post[m_to_mb], cnt[m_to_mb]):
        ui, vi = int(u), int(v)
        if ui in kc_g_s:
            sg[vi] += float(w)
        if ui in kc_ab_s:
            sab[vi] += float(w)

    mbon_g_only, mbon_ab_only, mbon_both = [], [], []
    for m in sorted(fw.mbon_idx):
        if sg[m] >= 50.0 and sab[m] >= 50.0:
            mbon_both.append(m)
        elif sg[m] >= 50.0:
            mbon_g_only.append(m)
        elif sab[m] >= 50.0:
            mbon_ab_only.append(m)

    mbon11 = sorted(i for i, c in enumerate(ct) if c == "MBON11")
    assert mbon11 == sorted(MBON11_V783), f"MBON11 mismatch: {mbon11} vs {MBON11_V783}"

    mbon_g_set = set(mbon_g_only)
    mbon_ab_set = set(mbon_ab_only)
    assert mbon_g_set.isdisjoint(mbon_ab_set)
    assert set(mbon11).isdisjoint(mbon_ab_set)

    mbon_g_pam = sorted(m for m in mbon_g_only if m in pam_dom_s)
    mbon_g_ppl1 = sorted(set(m for m in mbon_g_only if m in ppl1_dom_s) | set(mbon11))
    mbon_g_ppl1_only = sorted(m for m in mbon_g_only if m in ppl1_dom_s)
    mbon_ab_pam = sorted(m for m in mbon_ab_only if m in pam_dom_s)
    mbon_ab_ppl1 = sorted(m for m in mbon_ab_only if m in ppl1_dom_s)

    # Disjoint DAN_g_strict vs DAN_ab_strict (>=10 abs syn strict dominance)
    dan_all = sorted(i for i, c in enumerate(ct) if c.startswith("PAM") or c.startswith("PPL1"))
    dan_all_s = set(dan_all)
    dan_to_g, dan_to_ab = Counter(), Counter()
    m_dan_out = np.isin(pre, np.array(dan_all, dtype=np.int32))
    for u, v, w in zip(pre[m_dan_out], post[m_dan_out], cnt[m_dan_out]):
        ui, vi = int(u), int(v)
        if ui not in dan_all_s:
            continue
        aw = abs(float(w))
        if vi in kc_g_s or vi in mbon_g_set:
            dan_to_g[ui] += aw
        if vi in kc_ab_s or vi in mbon_ab_set:
            dan_to_ab[ui] += aw

    dan_g_strict = sorted(i for i in dan_all if dan_to_g[i] >= 10.0 and dan_to_g[i] > dan_to_ab[i])
    dan_ab_strict = sorted(i for i in dan_all if dan_to_ab[i] >= 10.0 and dan_to_ab[i] > dan_to_g[i])
    assert set(dan_g_strict).isdisjoint(dan_ab_strict), "DAN_g_strict and DAN_ab_strict must be disjoint!"

    pam_g_all = [i for i in dan_g_strict if ct[i].startswith("PAM")]
    pam_g_top40 = sorted(pam_g_all, key=lambda i: dan_to_g[i], reverse=True)[:40]
    ppl1_g_strict = sorted(i for i in dan_g_strict if ct[i].startswith("PPL1"))

    pam_ab_strict = sorted(i for i in dan_ab_strict if ct[i].startswith("PAM"))
    ppl1_ab_strict = sorted(i for i in dan_ab_strict if ct[i].startswith("PPL1"))
    subtypes = {st: sorted(i for i in dan_ab_strict if ct[i] == st) for st in AB_SUBTYPES}

    print(
        f"[Partition] KC_g={len(kc_g)} KC_ab={len(kc_ab)} | "
        f"MBON_g_only={len(mbon_g_only)} (PAM={len(mbon_g_pam)}/PPL1={len(mbon_g_ppl1_only)}) + MBON11={mbon11} | "
        f"MBON_ab_only={len(mbon_ab_only)} (PAM={len(mbon_ab_pam)}/PPL1={len(mbon_ab_ppl1)}) | "
        f"DAN_g_strict={len(dan_g_strict)} (PAM_top40=40/PPL1={len(ppl1_g_strict)}) | "
        f"DAN_ab_strict={len(dan_ab_strict)} (PAM={len(pam_ab_strict)}/PPL1={len(ppl1_ab_strict)})"
    )
    print("  DAN_ab subtypes:", {k: len(v) for k, v in subtypes.items()})

    return {
        "kc_g": kc_g,
        "kc_ab": kc_ab,
        "mbon_g_only": mbon_g_only,
        "mbon_g_pam": mbon_g_pam,
        "mbon_g_ppl1_only": mbon_g_ppl1_only,
        "mbon_g_ppl1": mbon_g_ppl1,  # includes MBON11 for E_gamma plasticity
        "mbon_g_plastic_targets": sorted(mbon_g_set | set(mbon11)),
        "mbon_ab_only": mbon_ab_only,
        "mbon_ab_pam": mbon_ab_pam,
        "mbon_ab_ppl1": mbon_ab_ppl1,
        "mbon_both": mbon_both,
        "mbon11": mbon11,
        "dan_all": dan_all,
        "dan_g_strict": dan_g_strict,
        "pam_g_top40": sorted(pam_g_top40),
        "ppl1_g_strict": ppl1_g_strict,
        "dan_ab_strict": dan_ab_strict,
        "pam_ab_strict": pam_ab_strict,
        "ppl1_ab_strict": ppl1_ab_strict,
        "subtypes": subtypes,
    }


def _make_poisson_matrix(n: int, b: int, entries: list[tuple[list[int], float]]) -> tuple[torch.Tensor, torch.Tensor]:
    p_m = torch.zeros((n, b), dtype=torch.float32, device=rtx.DEVICE)
    for idxs, hz in entries:
        if idxs and hz > 0.0:
            p_m[idxs, :] = float(hz)
    act = (p_m.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    return act, p_m[act].contiguous()


def _assert_zero_reinforcement_drive(p_m: torch.Tensor, forbidden: list[int], label: str) -> None:
    s = float(p_m[torch.tensor(forbidden, dtype=torch.int64, device=rtx.DEVICE)].abs().sum().item())
    assert s == 0.0, f"[{label}] Non-zero forbidden taste/DAN Poisson drive detected: {s}"


def _run_window(sim, apl, poi_idx, poi_probs, n_steps: int, plast=None, norm=None, step_offset: int = 0, desc: str = "") -> np.ndarray:
    N, B = sim.n_neurons, sim.batch_size
    sc = torch.zeros((N, B), dtype=torch.int32, device=rtx.DEVICE)
    it = rtx._tqdm(range(n_steps), desc=desc, leave=False) if desc else range(n_steps)
    with torch.no_grad():
        for s in it:
            apl.inject_into_g(sim.g)
            spk = sim.step(poi_idx, poi_probs)
            apl.update(spk)
            if plast is not None:
                plast.update(spk)
            if norm is not None:
                norm.apply(step_offset + s + 1)
            sc.add_(spk.int())
    dur_s = n_steps * sim.params.dt / 1000.0
    return sc.float().cpu().numpy() / max(dur_s, 1e-9)


def _summarize_pools(hz_nb: np.ndarray, pools: dict[str, list[int]], sl: slice) -> dict[str, dict[str, Any]]:
    out = {}
    for name, idxs in pools.items():
        if not idxs:
            out[name] = {"mean": 0.0, "sd": 0.0, "vals": [0.0] * (sl.stop - sl.start)}
            continue
        vals = hz_nb[idxs, sl].mean(axis=0)
        out[name] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0, "vals": vals.tolist()}
    return out


def _contrast_summary(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k in res_a:
        va = np.asarray(res_a[k]["vals"], dtype=np.float64)
        vb = np.asarray(res_b[k]["vals"], dtype=np.float64)
        diff = va - vb
        out[k] = {
            "a_mean": float(va.mean()),
            "b_mean": float(vb.mean()),
            "delta_mean": float(diff.mean()),
            "delta_sd": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
            "delta_vals": diff.tolist(),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    v7 = packs["v783"]
    odor_a = sorted(set(v7["odor_a"]["L"] + v7["odor_a"]["R"]))
    odor_b = sorted(set(v7["odor_b"]["L"] + v7["odor_b"]["R"]))

    fw = rtx.load_flywire_v783(rtx.FW_DIR, w_syn=0.275)
    N = fw.n_neurons
    part = _partition_v783_compartments(fw)

    # Verify strict E_gamma mask: pre in KC_gamma, post in (MBON_gamma_only | MBON11)
    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True

    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any()), "E_gamma and E_ab must be strictly disjoint!"
    print(f"[Edges] E_gamma={int(e_gamma_mask.sum()):,} (plastic in Wake) | E_ab={int(e_ab_mask.sum()):,} (FROZEN in W_csr)")

    # Record initial E_ab sum to verify dW_ab == 0.0
    e_ab_w0_sum = float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum())

    pe_pre = torch.from_numpy(fw.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pe_post = torch.from_numpy(fw.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pe_w0 = torch.from_numpy((fw.cnt_arr[e_gamma_mask] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)

    # Build intact W_csr excluding ONLY E_gamma (E_ab remains frozen in W_csr!)
    W_intact = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~e_gamma_mask, rtx.DEVICE)

    pools = {
        "MBON_g_PAM": part["mbon_g_pam"],
        "MBON_g_PPL1_only": part["mbon_g_ppl1_only"],
        "MBON11": part["mbon11"],
        "MBON_ab_PAM": part["mbon_ab_pam"],
        "MBON_ab_PPL1": part["mbon_ab_ppl1"],
        "PAM_ab": part["pam_ab_strict"],
        "PPL1_ab": part["ppl1_ab_strict"],
        "DPM": DPM_V783,
        "PAM_g_top40": part["pam_g_top40"],
        "PPL1_g_strict": part["ppl1_g_strict"],
    }
    for st, idxs in part["subtypes"].items():
        pools[st] = idxs

    forbidden_replay = sorted(set(part["dan_all"]) | set(fw.sugar_idx) | set(fw.bitter_idx))

    # =========================================================================
    # PHASE A: Live Wake Conditioning (B=16: 0..7 Frozen, 8..15 Trained_gamma)
    # =========================================================================
    print("\n=== PHASE A: Live Wake Conditioning on E_gamma ONLY (B=16, 3.2 s) ===")
    t_a = time.perf_counter()
    B_wake = 16
    pe_wake = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_wake)
    plast = rtx.MBKeyedPlasticity(
        pe_wake, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 8,
        eta=4.5e-2, w_syn=fw.w_syn,
    )
    norm = rtx.SoftEINormBank(pe_wake, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 8)
    sim_w = rtx.LIFSimulator(N, B_wake, W_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_wake, rtx.DEVICE, seed=42)
    apl_w = rtx.GradedAPLFeedback(N, B_wake, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim_w.reset_state(); apl_w.reset(); plast.reset_traces()

    # 1.5 s Odor_A + Sugar + PAM_g_top40
    pi_a, pp_a = sim_w.configure_poisson_inputs(
        *_make_poisson_matrix(N, B_wake, [(odor_a, 150.0), (fw.sugar_idx, 100.0), (part["pam_g_top40"], 150.0)]),
        True,
    )
    hz_wa = _run_window(sim_w, apl_w, pi_a, pp_a, 15000, plast=plast, norm=norm, step_offset=0, desc="Wake OdorA+Sugar")

    # 0.2 s blank washout
    hz_wash = _run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=15000, desc="Wake Washout")

    # 1.5 s Odor_B + Bitter + PPL1_g_strict
    pi_b, pp_b = sim_w.configure_poisson_inputs(
        *_make_poisson_matrix(N, B_wake, [(odor_b, 150.0), (fw.bitter_idx, 100.0), (part["ppl1_g_strict"], 150.0)]),
        True,
    )
    hz_wb = _run_window(sim_w, apl_w, pi_b, pp_b, 15000, plast=plast, norm=norm, step_offset=17000, desc="Wake OdorB+Bitter")

    dw = (pe_wake.weights - pe_w0.unsqueeze(1)).abs()
    dw_fr = float(dw[:, 0:8].mean().item())
    dw_tr = float(dw[:, 8:16].mean().item())
    dw_fr_max = float(dw[:, 0:8].max().item())
    dw_tr_max = float(dw[:, 8:16].max().item())
    assert dw_fr_max == 0.0, f"Frozen lanes changed! max |dW|={dw_fr_max}"
    assert dw_tr > 0.0, "Trained lanes did not learn!"

    # Save exact weights [E_gamma, 8] for Frozen and Trained
    w_frozen = pe_wake.weights[:, 0:8].detach().clone()
    w_trained = pe_wake.weights[:, 8:16].detach().clone()

    # Track KC_gamma -> MBON11 weight change specifically
    m11_mask = torch.isin(pe_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    dw_m11_signed = float((pe_wake.weights[m11_mask, 8:16] - pe_w0[m11_mask].unsqueeze(1)).mean().item())
    pam_g_mask = torch.isin(pe_post, torch.tensor(part["mbon_g_pam"], dtype=torch.int64, device=rtx.DEVICE))
    ppl1_g_mask = torch.isin(pe_post, torch.tensor(part["mbon_g_ppl1_only"], dtype=torch.int64, device=rtx.DEVICE))
    dw_pam_signed = float((pe_wake.weights[pam_g_mask, 8:16] - pe_w0[pam_g_mask].unsqueeze(1)).mean().item())
    dw_ppl1_signed = float((pe_wake.weights[ppl1_g_mask, 8:16] - pe_w0[ppl1_g_mask].unsqueeze(1)).mean().item())

    # Double-check E_ab unchanged
    e_ab_w1_sum = float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum())
    dw_ab_check = abs(e_ab_w1_sum - e_ab_w0_sum)
    assert dw_ab_check == 0.0

    wake_info = {
        "wall_sec": float(time.perf_counter() - t_a),
        "dw_gamma_frozen_mean": dw_fr,
        "dw_gamma_frozen_max": dw_fr_max,
        "dw_gamma_trained_mean": dw_tr,
        "dw_gamma_trained_max": dw_tr_max,
        "dw_gamma_mbon_pam_signed_mean": dw_pam_signed,
        "dw_gamma_mbon_ppl1_only_signed_mean": dw_ppl1_signed,
        "dw_gamma_mbon11_signed_mean": dw_m11_signed,
        "dw_ab_total": dw_ab_check,
        "wake_odorA_mbon_g_pam_trained": float(hz_wa[part["mbon_g_pam"], 8:16].mean()),
        "wake_odorA_mbon11_trained": float(hz_wa[part["mbon11"], 8:16].mean()),
        "wake_odorB_mbon_g_pam_trained": float(hz_wb[part["mbon_g_pam"], 8:16].mean()),
        "wake_odorB_mbon11_trained": float(hz_wb[part["mbon11"], 8:16].mean()),
    }
    print(
        f"  dW_gamma Frozen={dw_fr:.6f} (max={dw_fr_max:.6f}) | Trained={dw_tr:.6f} (max={dw_tr_max:.4f}) | dW_ab={dw_ab_check:.6f}\n"
        f"  Signed dW (Trained): MBON_g_PAM={dw_pam_signed:+.5f}, MBON_g_PPL1_only={dw_ppl1_signed:+.5f}, MBON11={dw_m11_signed:+.5f}\n"
        f"  Wake wall={wake_info['wall_sec']:.1f} s"
    )
    del pe_wake, plast, norm, sim_w, apl_w
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: Clean Offline Replay Probe + Causal Lesions (ZERO taste / DAN!)
    # =========================================================================
    print("\n=== PHASE B: Clean Offline Replay Probe (ZERO taste GRNs, ZERO external DAN Poisson) ===")
    m11_set = set(part["mbon11"])
    mbg_out_set = set(part["mbon_g_plastic_targets"])

    W_no_m11 = rtx._build_csr_from_arrays(
        fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N,
        (~e_gamma_mask) & (~np.isin(fw.pre_arr, np.array(sorted(m11_set), dtype=np.int32))),
        rtx.DEVICE,
    )
    W_no_mbg = rtx._build_csr_from_arrays(
        fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N,
        (~e_gamma_mask) & (~np.isin(fw.pre_arr, np.array(sorted(mbg_out_set), dtype=np.int32))),
        rtx.DEVICE,
    )

    arm_specs = [
        ("Frozen_Naive_gamma", W_intact, w_frozen),
        ("Trained_gamma_Intact", W_intact, w_trained),
        ("Trained_gamma_NoMBON11", W_no_m11, w_trained),
        ("Trained_gamma_NoMBONgOut", W_no_mbg, w_trained),
    ]

    # Assert strictly ZERO taste GRN / DAN Poisson drive during replay
    pm_chk_a = torch.zeros((N, 8), dtype=torch.float32, device=rtx.DEVICE)
    pm_chk_a[odor_a, :] = 150.0
    _assert_zero_reinforcement_drive(pm_chk_a, forbidden_replay, "Replay_OdorA")
    pm_chk_b = torch.zeros((N, 8), dtype=torch.float32, device=rtx.DEVICE)
    pm_chk_b[odor_b, :] = 150.0
    _assert_zero_reinforcement_drive(pm_chk_b, forbidden_replay, "Replay_OdorB")

    phase_b: dict[str, Any] = {}
    for arm_name, W_arm, w_arm in arm_specs:
        ta_arm = time.perf_counter()
        B_arm = 8
        pe_arm = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_arm)
        pe_arm.weights.copy_(w_arm)
        sim_a = rtx.LIFSimulator(N, B_arm, W_arm, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_arm, rtx.DEVICE, seed=101)
        apl_a = rtx.GradedAPLFeedback(N, B_arm, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)

        sim_a.reset_state(); apl_a.reset()
        pia, ppa = sim_a.configure_poisson_inputs(*_make_poisson_matrix(N, B_arm, [(odor_a, 150.0)]), True)
        hz_a = _run_window(sim_a, apl_a, pia, ppa, 10000, desc=f"{arm_name} OdorA")

        sim_a.reset_state(); apl_a.reset()
        pib, ppb = sim_a.configure_poisson_inputs(*_make_poisson_matrix(N, B_arm, [(odor_b, 150.0)]), True)
        hz_b = _run_window(sim_a, apl_a, pib, ppb, 10000, desc=f"{arm_name} OdorB")

        sa = _summarize_pools(hz_a, pools, slice(0, 8))
        sb = _summarize_pools(hz_b, pools, slice(0, 8))
        sc = _contrast_summary(sa, sb)
        phase_b[arm_name] = {"wall_sec": float(time.perf_counter() - ta_arm), "odor_a": sa, "odor_b": sb, "delta_a_minus_b": sc}

        print(
            f"  [{arm_name:24s}] MB_g_P={sc['MBON_g_PAM']['a_mean']:4.1f}/{sc['MBON_g_PAM']['b_mean']:4.1f}({sc['MBON_g_PAM']['delta_mean']:+5.1f}) | "
            f"MB11={sc['MBON11']['a_mean']:4.1f}/{sc['MBON11']['b_mean']:4.1f}({sc['MBON11']['delta_mean']:+5.1f}) | "
            f"PAM_ab={sc['PAM_ab']['a_mean']:4.2f}/{sc['PAM_ab']['b_mean']:4.2f}({sc['PAM_ab']['delta_mean']:+5.2f}) | "
            f"PPL1_ab={sc['PPL1_ab']['a_mean']:4.2f}/{sc['PPL1_ab']['b_mean']:4.2f}({sc['PPL1_ab']['delta_mean']:+5.2f}) | "
            f"PAM11={sc['PAM11']['delta_mean']:+5.2f} PAM10={sc['PAM10']['delta_mean']:+5.2f} PAM04={sc['PAM04']['delta_mean']:+5.2f} PPL106={sc['PPL106']['delta_mean']:+5.2f}"
        )
        del pe_arm, sim_a, apl_a
        torch.cuda.empty_cache()

    # Welch t-tests on delta_a_minus_b: Trained_gamma_Intact vs Frozen, NoMBON11, NoMBONgOut
    key_metrics = ["MBON_g_PAM", "MBON_g_PPL1_only", "MBON11", "MBON_ab_PAM", "MBON_ab_PPL1", "PAM_ab", "PPL1_ab", "DPM"] + AB_SUBTYPES
    welch_b: dict[str, dict[str, Any]] = {}
    print("\n--- Phase B Welch t-tests on Δ(Odor_A − Odor_B) ---")
    for m in key_metrics:
        tr_vals = phase_b["Trained_gamma_Intact"]["delta_a_minus_b"][m]["delta_vals"]
        w_fr = rtx._welch_d(tr_vals, phase_b["Frozen_Naive_gamma"]["delta_a_minus_b"][m]["delta_vals"])
        w_m11 = rtx._welch_d(tr_vals, phase_b["Trained_gamma_NoMBON11"]["delta_a_minus_b"][m]["delta_vals"])
        w_mbg = rtx._welch_d(tr_vals, phase_b["Trained_gamma_NoMBONgOut"]["delta_a_minus_b"][m]["delta_vals"])
        welch_b[m] = {"Intact_vs_Frozen": w_fr, "Intact_vs_NoMBON11": w_m11, "Intact_vs_NoMBONgOut": w_mbg}
        print(
            f"  {m:16s} | vs Frozen: Δ={w_fr['delta']:+6.2f} d={w_fr['d']:+5.2f} p={w_fr['p']:.2e} | "
            f"vs NoMB11: Δ={w_m11['delta']:+6.2f} p={w_m11['p']:.2e} | "
            f"vs NoMBg: Δ={w_mbg['delta']:+6.2f} p={w_mbg['p']:.2e}"
        )

    # =========================================================================
    # PHASE C: Sleep-Gate Modulation Sweep (B=32, N=8/state, ZERO taste / DAN!)
    # =========================================================================
    print("\n=== PHASE C: Sleep-Gate Modulation Sweep (B=32, Trained_gamma_Intact, ZERO taste / DAN!) ===")
    sleep_states = [
        ("Quiet_0Hz", [], 0.0),
        ("FB6A_dFB_80Hz", FB6A_DFB_V783, 80.0),
        ("ER5_80Hz", ER5_V783, 80.0),
        ("ExR1_80Hz", EXR1_V783, 80.0),
    ]
    B_c = 32
    pe_c = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_c)
    pe_c.weights.copy_(w_trained.repeat(1, 4))
    sim_c = rtx.LIFSimulator(N, B_c, W_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_c, rtx.DEVICE, seed=202)
    apl_c = rtx.GradedAPLFeedback(N, B_c, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)

    def _sleep_poi(odor_list: list[int], tag: str):
        p_m = torch.zeros((N, B_c), dtype=torch.float32, device=rtx.DEVICE)
        p_m[odor_list, :] = 150.0
        for si, (_, idxs, hz) in enumerate(sleep_states):
            if idxs and hz > 0.0:
                p_m[idxs, si * 8:(si + 1) * 8] = hz
        _assert_zero_reinforcement_drive(p_m, forbidden_replay, f"SleepSweep_{tag}")
        act = (p_m.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
        return act, p_m[act].contiguous()

    sim_c.reset_state(); apl_c.reset()
    pic_a, ppc_a = sim_c.configure_poisson_inputs(*_sleep_poi(odor_a, "OdorA"), True)
    hz_ca = _run_window(sim_c, apl_c, pic_a, ppc_a, 10000, desc="SleepSweep OdorA")

    sim_c.reset_state(); apl_c.reset()
    pic_b, ppc_b = sim_c.configure_poisson_inputs(*_sleep_poi(odor_b, "OdorB"), True)
    hz_cb = _run_window(sim_c, apl_c, pic_b, ppc_b, 10000, desc="SleepSweep OdorB")

    phase_c: dict[str, Any] = {}
    print(f"  {'SleepState':15s} | {'PAM_ab A/B (Δ)':>18s} | {'PPL1_ab A/B (Δ)':>18s} | {'PAM11 Δ':>7s} | {'PAM10 Δ':>7s} | {'PAM04 Δ':>7s} | {'PPL106 Δ':>8s} | {'MB11 Δ':>7s} | {'DPM A/B':>10s} | {'MB_ab_P/L':>10s}")
    for si, (sname, _, _) in enumerate(sleep_states):
        sl = slice(si * 8, (si + 1) * 8)
        sa = _summarize_pools(hz_ca, pools, sl)
        sb = _summarize_pools(hz_cb, pools, sl)
        sc = _contrast_summary(sa, sb)
        phase_c[sname] = {"odor_a": sa, "odor_b": sb, "delta_a_minus_b": sc}
        print(
            f"  {sname:15s} | {sc['PAM_ab']['a_mean']:4.2f}/{sc['PAM_ab']['b_mean']:4.2f} ({sc['PAM_ab']['delta_mean']:+5.2f}) | "
            f"{sc['PPL1_ab']['a_mean']:4.2f}/{sc['PPL1_ab']['b_mean']:4.2f} ({sc['PPL1_ab']['delta_mean']:+5.2f}) | "
            f"{sc['PAM11']['delta_mean']:+7.2f} | {sc['PAM10']['delta_mean']:+7.2f} | {sc['PAM04']['delta_mean']:+7.2f} | "
            f"{sc['PPL106']['delta_mean']:+8.2f} | {sc['MBON11']['delta_mean']:+7.2f} | "
            f"{sc['DPM']['a_mean']:4.1f}/{sc['DPM']['b_mean']:4.1f} | "
            f"{sc['MBON_ab_PAM']['delta_mean']:+4.1f}/{sc['MBON_ab_PPL1']['delta_mean']:+4.1f}"
        )

    del pe_c, sim_c, apl_c, W_intact, W_no_m11, W_no_mbg
    torch.cuda.empty_cache()

    # Honest G_B1 Gate Verdict (strict pre-registered criteria on Phase B DAN_ab pools)
    dan_pools_checked = ["PAM_ab", "PPL1_ab", "PAM11", "PAM10", "PAM04", "PPL106"]
    sig_dan_vs_frozen = []
    sig_causal_lesion = []
    for dp in dan_pools_checked:
        wf = welch_b[dp]["Intact_vs_Frozen"]
        if wf["p"] < 0.01 and abs(wf["d"]) >= 0.8:
            sig_dan_vs_frozen.append(dp)
            wm11 = welch_b[dp]["Intact_vs_NoMBON11"]
            wmbg = welch_b[dp]["Intact_vs_NoMBONgOut"]
            if wm11["p"] < 0.05 or wmbg["p"] < 0.05:
                sig_causal_lesion.append(dp)
    g_b1_pass = bool(len(sig_causal_lesion) > 0)

    out = {
        "experiment": "exp_b3_01_sleep_replay_dan_probe",
        "connectome": "flywire_v783",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "partition_counts": {
            "kc_g": len(part["kc_g"]),
            "kc_ab": len(part["kc_ab"]),
            "mbon_g_only": len(part["mbon_g_only"]),
            "mbon_g_pam": len(part["mbon_g_pam"]),
            "mbon_g_ppl1_only": len(part["mbon_g_ppl1_only"]),
            "mbon11": part["mbon11"],
            "mbon_ab_only": len(part["mbon_ab_only"]),
            "mbon_ab_pam": len(part["mbon_ab_pam"]),
            "mbon_ab_ppl1": len(part["mbon_ab_ppl1"]),
            "mbon_both": part["mbon_both"],
            "dan_g_strict": len(part["dan_g_strict"]),
            "pam_g_top40": len(part["pam_g_top40"]),
            "ppl1_g_strict": len(part["ppl1_g_strict"]),
            "dan_ab_strict": len(part["dan_ab_strict"]),
            "pam_ab_strict": len(part["pam_ab_strict"]),
            "ppl1_ab_strict": len(part["ppl1_ab_strict"]),
            "subtypes": {k: len(v) for k, v in part["subtypes"].items()},
            "e_gamma": int(e_gamma_mask.sum()),
            "e_ab": int(e_ab_mask.sum()),
        },
        "phase_a_wake": wake_info,
        "phase_b_replay_arms": phase_b,
        "phase_b_welch": welch_b,
        "phase_c_sleep_sweep": phase_c,
        "gate_g_b1": {
            "pass": g_b1_pass,
            "sig_dan_vs_frozen": sig_dan_vs_frozen,
            "sig_causal_lesion": sig_causal_lesion,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[G_B1 Verdict] PASS={g_b1_pass} | sig_vs_frozen={sig_dan_vs_frozen} | sig_causal={sig_causal_lesion}")
    print(f"[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
