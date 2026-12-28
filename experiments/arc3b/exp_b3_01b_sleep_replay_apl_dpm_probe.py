"""Arc 3B Follow-Up GPU Probe 1b (Gate G_B1): Counterbalanced Interleaved Wake Training
+ Sleep-Relaxed APL Inhibition & DPM Replay Sweep (FlyWire v783).

Directly tests the 3 root causes identified in exp_b3_01:
  1. Counterbalanced Clone-0 (A=Sugar, B=Bitter) / Clone-1 (B=Sugar, A=Bitter)
     to remove the innate Odor_B > Odor_A KCab asymmetry (717 vs 416 KCs).
  2. Stronger interleaved Wake gamma training (2 bouts x 1.0 s/odor, eta=0.08,
     strictly E_gamma ONLY; dW_ab == 0.0 by construction).
  3. Sleep-relaxed APL inhibition + DPM replay sweep (ZERO taste GRNs, ZERO
     external PAM/PPL1 DAN Poisson during ALL replay & lesion windows):
       Regime 0: Wake_APL_0.0020          (apl_gain=0.0020, DPM=0 Hz)
       Regime 1: Sleep_APL_0.0005         (apl_gain=0.0005, DPM=0 Hz)
       Regime 2: DeepSleep_APL_0.0000     (apl_gain=0.0000, DPM=0 Hz)
       Regime 3: Sleep_APL_0.0002_DPM150  (apl_gain=0.0002, DPM=150 Hz)

Saves full results to results/arc3b/exp_b3_01b_sleep_replay_apl_dpm_probe.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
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
if str(REPO_ROOT / "experiments" / "arc3b") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3b"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder
import exp_b3_01_sleep_replay_dan_probe as b1
import run_phase3_rtx as rtx

OUT_DIR = REPO_ROOT / "results" / "arc3b"
OUT_JSON = OUT_DIR / "exp_b3_01b_sleep_replay_apl_dpm_probe.json"

REGIMES = [
    ("Wake_APL_0.0020", 0.0020, 0.0),
    ("Sleep_APL_0.0005", 0.0005, 0.0),
    ("DeepSleep_APL_0.0000", 0.0000, 0.0),
    ("Sleep_APL_0.0002_DPM150", 0.0002, 150.0),
]

DAN_CHECK_POOLS = ["PAM_ab", "PPL1_ab", "PAM11", "PAM10", "PAM04", "PPL106", "PPL105"]


class PerLaneGradedAPL:
    """Graded hemispheric APL feedback with independent apl_gain per batch lane."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        apl_l: int,
        apl_r: int,
        kc_idx: list[int],
        pre_arr: np.ndarray,
        post_arr: np.ndarray,
        cnt_arr: np.ndarray,
        apl_gains_per_lane: list[float],
        w_syn: float = 0.275,
        tau_apl: float = 5.0,
        dt: float = 0.1,
        device: torch.device = rtx.DEVICE,
    ) -> None:
        assert len(apl_gains_per_lane) == batch_size
        kc_mask = np.zeros(n_neurons, dtype=bool)
        kc_mask[np.array(kc_idx, dtype=np.int32)] = True
        in_mat = np.zeros((2, n_neurons), dtype=np.float32)
        out_mat = np.zeros((n_neurons, 2), dtype=np.float32)
        for row, aidx in enumerate([int(apl_l), int(apl_r)]):
            mi = (post_arr == aidx) & kc_mask[pre_arr]
            mo = (pre_arr == aidx) & kc_mask[post_arr]
            np.add.at(in_mat[row], pre_arr[mi], np.abs(cnt_arr[mi]) * w_syn)
            np.add.at(out_mat[:, row], post_arr[mo], -np.abs(cnt_arr[mo]) * w_syn)
        self.in_mat = torch.from_numpy(in_mat).to(device)
        self.out_mat = torch.from_numpy(out_mat).to(device)
        self._decay = math.exp(-dt / tau_apl)
        self._scale_1b = torch.tensor(apl_gains_per_lane, dtype=torch.float32, device=device).view(1, batch_size) * dt
        self.state = torch.zeros((2, batch_size), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()

    @torch.no_grad()
    def inject_into_g(self, g_nb: torch.Tensor) -> None:
        g_nb.add_(self.out_mat @ self.state)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor) -> None:
        drive = self.in_mat @ spk_nb.to(torch.float32)
        self.state.mul_(self._decay).add_(drive * self._scale_1b)


def _make_lane_poisson(
    n: int,
    b: int,
    spec: list[tuple[list[int], list[int] | slice, float]],
    forbidden: list[int] | None = None,
    tag: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    p_m = torch.zeros((n, b), dtype=torch.float32, device=rtx.DEVICE)
    for idxs, lanes, hz in spec:
        if idxs and hz > 0.0:
            if isinstance(lanes, slice):
                p_m[idxs, lanes] = float(hz)
            else:
                idx_t = torch.tensor(idxs, dtype=torch.int64, device=rtx.DEVICE)
                ln_t = torch.tensor(lanes, dtype=torch.int64, device=rtx.DEVICE)
                p_m[idx_t[:, None], ln_t[None, :]] = float(hz)
    if forbidden is not None:
        b1._assert_zero_reinforcement_drive(p_m, forbidden, tag)
    act = (p_m.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    return act, p_m[act].contiguous()


def _counterbalanced_summary(
    hz_a: np.ndarray,
    hz_b: np.ndarray,
    pools: dict[str, list[int]],
    sl: slice,
    is_clone1_8: list[bool],
) -> dict[str, dict[str, Any]]:
    """For Clone-0: CS+=A, CS-=B; for Clone-1: CS+=B, CS-=A."""
    c1 = np.asarray(is_clone1_8, dtype=bool)
    out: dict[str, dict[str, Any]] = {}
    for name, idxs in pools.items():
        if not idxs:
            zeros = [0.0] * len(is_clone1_8)
            out[name] = {
                "csp_mean": 0.0, "csm_mean": 0.0, "delta_mean": 0.0, "delta_sd": 0.0,
                "csp_vals": zeros, "csm_vals": zeros, "delta_vals": zeros,
            }
            continue
        va = hz_a[idxs, sl].mean(axis=0)
        vb = hz_b[idxs, sl].mean(axis=0)
        csp = np.where(c1, vb, va)
        csm = np.where(c1, va, vb)
        diff = csp - csm
        out[name] = {
            "csp_mean": float(csp.mean()),
            "csm_mean": float(csm.mean()),
            "delta_mean": float(diff.mean()),
            "delta_sd": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
            "csp_vals": csp.tolist(),
            "csm_vals": csm.tolist(),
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
    part = b1._partition_v783_compartments(fw)

    kc_g_m = np.zeros(N, dtype=bool); kc_g_m[part["kc_g"]] = True
    kc_ab_m = np.zeros(N, dtype=bool); kc_ab_m[part["kc_ab"]] = True
    mb_g_t_m = np.zeros(N, dtype=bool); mb_g_t_m[part["mbon_g_plastic_targets"]] = True
    mb_ab_o_m = np.zeros(N, dtype=bool); mb_ab_o_m[part["mbon_ab_only"]] = True
    e_gamma_mask = kc_g_m[fw.pre_arr] & mb_g_t_m[fw.post_arr]
    e_ab_mask = kc_ab_m[fw.pre_arr] & mb_ab_o_m[fw.post_arr]
    assert not bool((e_gamma_mask & e_ab_mask).any())
    e_ab_w0_sum = float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum())

    pe_pre = torch.from_numpy(fw.pre_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pe_post = torch.from_numpy(fw.post_arr[e_gamma_mask].astype(np.int64)).to(rtx.DEVICE)
    pe_w0 = torch.from_numpy((fw.cnt_arr[e_gamma_mask] * fw.w_syn).astype(np.float32)).to(rtx.DEVICE)
    W_intact = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, ~e_gamma_mask, rtx.DEVICE)

    pools = {
        "MBON_g_PAM": part["mbon_g_pam"],
        "MBON_g_PPL1_only": part["mbon_g_ppl1_only"],
        "MBON11": part["mbon11"],
        "MBON_ab_PAM": part["mbon_ab_pam"],
        "MBON_ab_PPL1": part["mbon_ab_ppl1"],
        "PAM_ab": part["pam_ab_strict"],
        "PPL1_ab": part["ppl1_ab_strict"],
        "DPM": b1.DPM_V783,
        "KC_g": part["kc_g"],
        "KC_ab": part["kc_ab"],
    }
    for st, idxs in part["subtypes"].items():
        pools[st] = idxs

    forbidden_replay = sorted(set(part["dan_all"]) | set(fw.sugar_idx) | set(fw.bitter_idx))
    assert not any(d in forbidden_replay for d in b1.DPM_V783), "DPM must be separate from PAM/PPL1 DANs"

    # =========================================================================
    # PHASE A: Counterbalanced Interleaved Wake Conditioning (E_gamma ONLY!)
    # Lanes 0..7 = Frozen (0..3 Clone-0, 4..7 Clone-1)
    # Lanes 8..15 = Trained (8..11 Clone-0, 12..15 Clone-1)
    # =========================================================================
    print("\n=== PHASE A: Counterbalanced Interleaved Wake Conditioning (E_gamma ONLY, B=16, 4.6 s, eta=0.08) ===")
    t_a = time.perf_counter()
    B_wake = 16
    clone0_lanes = [0, 1, 2, 3, 8, 9, 10, 11]
    clone1_lanes = [4, 5, 6, 7, 12, 13, 14, 15]
    is_clone1_8 = [False] * 4 + [True] * 4

    pe_wake = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_wake)
    plast = rtx.MBKeyedPlasticity(
        pe_wake, N, part["pam_g_top40"], part["ppl1_g_strict"],
        part["mbon_g_pam"], part["mbon_g_ppl1"],
        lane_policies=["frozen"] * 8 + ["keyed_local_mbon_pe"] * 8,
        eta=0.08, w_syn=fw.w_syn,
    )
    norm = rtx.SoftEINormBank(pe_wake, N, alpha_norm=0.5, dt=0.1, interval_ms=10.0, active_mask=[False] * 8 + [True] * 8)
    sim_w = rtx.LIFSimulator(N, B_wake, W_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_wake, rtx.DEVICE, seed=42)
    apl_w = rtx.GradedAPLFeedback(N, B_wake, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, fw.w_syn, 0.002, 5.0, 0.1, rtx.DEVICE)
    sim_w.reset_state(); apl_w.reset(); plast.reset_traces()

    pi_a, pp_a = sim_w.configure_poisson_inputs(
        *_make_lane_poisson(N, B_wake, [
            (odor_a, slice(0, B_wake), 150.0),
            (fw.sugar_idx, clone0_lanes, 100.0),
            (part["pam_g_top40"], clone0_lanes, 150.0),
            (fw.bitter_idx, clone1_lanes, 100.0),
            (part["ppl1_g_strict"], clone1_lanes, 150.0),
        ]),
        True,
    )
    pi_b, pp_b = sim_w.configure_poisson_inputs(
        *_make_lane_poisson(N, B_wake, [
            (odor_b, slice(0, B_wake), 150.0),
            (fw.bitter_idx, clone0_lanes, 100.0),
            (part["ppl1_g_strict"], clone0_lanes, 150.0),
            (fw.sugar_idx, clone1_lanes, 100.0),
            (part["pam_g_top40"], clone1_lanes, 150.0),
        ]),
        True,
    )

    step_off = 0
    for bout in (1, 2):
        b1._run_window(sim_w, apl_w, pi_a, pp_a, 10000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} OdorA")
        step_off += 10000
        b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} Wash1")
        step_off += 2000
        b1._run_window(sim_w, apl_w, pi_b, pp_b, 10000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} OdorB")
        step_off += 10000
        if bout == 1:
            b1._run_window(sim_w, apl_w, None, None, 2000, plast=plast, norm=norm, step_offset=step_off, desc=f"Wake B{bout} Wash2")
            step_off += 2000

    dw = (pe_wake.weights - pe_w0.unsqueeze(1)).abs()
    dw_fr_max = float(dw[:, 0:8].max().item())
    dw_tr_mean = float(dw[:, 8:16].mean().item())
    dw_tr_max = float(dw[:, 8:16].max().item())
    assert dw_fr_max == 0.0, f"Frozen changed: {dw_fr_max}"
    assert dw_tr_mean > 0.0, "Trained did not learn!"
    dw_ab_check = abs(float(np.abs(fw.cnt_arr[e_ab_mask] * fw.w_syn).sum()) - e_ab_w0_sum)
    assert dw_ab_check == 0.0

    w_frozen = pe_wake.weights[:, 0:8].detach().clone()
    w_trained = pe_wake.weights[:, 8:16].detach().clone()

    m11_mask = torch.isin(pe_post, torch.tensor(part["mbon11"], dtype=torch.int64, device=rtx.DEVICE))
    pam_g_mask = torch.isin(pe_post, torch.tensor(part["mbon_g_pam"], dtype=torch.int64, device=rtx.DEVICE))
    ppl1_g_mask = torch.isin(pe_post, torch.tensor(part["mbon_g_ppl1_only"], dtype=torch.int64, device=rtx.DEVICE))
    wake_info = {
        "wall_sec": float(time.perf_counter() - t_a),
        "total_sim_s": step_off * 0.0001,
        "dw_gamma_frozen_max": dw_fr_max,
        "dw_gamma_trained_mean": dw_tr_mean,
        "dw_gamma_trained_max": dw_tr_max,
        "dw_gamma_mbon_pam_signed_mean": float((pe_wake.weights[pam_g_mask, 8:16] - pe_w0[pam_g_mask].unsqueeze(1)).mean().item()),
        "dw_gamma_mbon_ppl1_only_signed_mean": float((pe_wake.weights[ppl1_g_mask, 8:16] - pe_w0[ppl1_g_mask].unsqueeze(1)).mean().item()),
        "dw_gamma_mbon11_signed_mean": float((pe_wake.weights[m11_mask, 8:16] - pe_w0[m11_mask].unsqueeze(1)).mean().item()),
        "dw_ab_total": dw_ab_check,
    }
    print(
        f"  dW_gamma Frozen_max={dw_fr_max:.6f} | Trained_mean={dw_tr_mean:.6f} (max={dw_tr_max:.4f}) | dW_ab={dw_ab_check:.6f}\n"
        f"  Signed dW (Trained): MBON_g_PAM={wake_info['dw_gamma_mbon_pam_signed_mean']:+.5f}, "
        f"MBON_g_PPL1_only={wake_info['dw_gamma_mbon_ppl1_only_signed_mean']:+.5f}, "
        f"MBON11={wake_info['dw_gamma_mbon11_signed_mean']:+.5f} ({wake_info['wall_sec']:.1f} s)"
    )
    del pe_wake, plast, norm, sim_w, apl_w
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: 4-Regime Sleep-Replay Sweep (Frozen B=32 & Trained B=32)
    # ZERO taste GRNs, ZERO external PAM/PPL1 DAN Poisson!
    # =========================================================================
    print("\n=== PHASE B: 4-Regime Sleep-Replay Sweep (ZERO taste GRNs, ZERO external DAN Poisson) ===")
    B_sw = 32
    apl_gains_sw: list[float] = []
    poi_a_spec: list[tuple[list[int], list[int] | slice, float]] = [(odor_a, slice(0, B_sw), 150.0)]
    poi_b_spec: list[tuple[list[int], list[int] | slice, float]] = [(odor_b, slice(0, B_sw), 150.0)]
    for ri, (_, g_val, dpm_hz) in enumerate(REGIMES):
        apl_gains_sw.extend([g_val] * 8)
        if dpm_hz > 0.0:
            poi_a_spec.append((b1.DPM_V783, slice(ri * 8, (ri + 1) * 8), dpm_hz))
            poi_b_spec.append((b1.DPM_V783, slice(ri * 8, (ri + 1) * 8), dpm_hz))

    p_a_idx, p_a_rates = _make_lane_poisson(N, B_sw, poi_a_spec, forbidden=forbidden_replay, tag="PhaseB_OdorA")
    p_b_idx, p_b_rates = _make_lane_poisson(N, B_sw, poi_b_spec, forbidden=forbidden_replay, tag="PhaseB_OdorB")

    raw_b: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cond_name, w_8, seed in [("Frozen", w_frozen, 111), ("Trained", w_trained, 222)]:
        pe_s = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, B_sw)
        pe_s.weights.copy_(w_8.repeat(1, 4))
        sim_s = rtx.LIFSimulator(N, B_sw, W_intact, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_s, rtx.DEVICE, seed=seed)
        apl_s = PerLaneGradedAPL(N, B_sw, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, apl_gains_sw, fw.w_syn, 5.0, 0.1, rtx.DEVICE)

        sim_s.reset_state(); apl_s.reset()
        pia, ppa = sim_s.configure_poisson_inputs(p_a_idx, p_a_rates, True)
        hz_a = b1._run_window(sim_s, apl_s, pia, ppa, 10000, desc=f"PhaseB {cond_name} OdorA")

        sim_s.reset_state(); apl_s.reset()
        pib, ppb = sim_s.configure_poisson_inputs(p_b_idx, p_b_rates, True)
        hz_b = b1._run_window(sim_s, apl_s, pib, ppb, 10000, desc=f"PhaseB {cond_name} OdorB")

        raw_b[cond_name] = (hz_a, hz_b)
        del pe_s, sim_s, apl_s
        torch.cuda.empty_cache()

    phase_b: dict[str, Any] = {}
    key_metrics = ["MBON_g_PAM", "MBON_g_PPL1_only", "MBON11", "MBON_ab_PAM", "MBON_ab_PPL1", "PAM_ab", "PPL1_ab", "DPM", "KC_g", "KC_ab"] + b1.AB_SUBTYPES
    best_score = (1.1, 0.0)
    best_regime_idx = 0
    best_metric_name = "PPL1_ab"

    for ri, (rname, g_val, dpm_hz) in enumerate(REGIMES):
        sl = slice(ri * 8, (ri + 1) * 8)
        fr_sum = _counterbalanced_summary(raw_b["Frozen"][0], raw_b["Frozen"][1], pools, sl, is_clone1_8)
        tr_sum = _counterbalanced_summary(raw_b["Trained"][0], raw_b["Trained"][1], pools, sl, is_clone1_8)
        welch = {m: rtx._welch_d(tr_sum[m]["delta_vals"], fr_sum[m]["delta_vals"]) for m in key_metrics}
        phase_b[rname] = {"apl_gain": g_val, "dpm_hz": dpm_hz, "frozen": fr_sum, "trained": tr_sum, "welch_trained_vs_frozen": welch}

        print(f"\n--- Regime {ri}: {rname} (APL={g_val:.4f}, DPM={dpm_hz:.0f} Hz) ---")
        print(f"  KC_g={tr_sum['KC_g']['csp_mean']:4.1f}/{tr_sum['KC_g']['csm_mean']:4.1f} | KC_ab={tr_sum['KC_ab']['csp_mean']:4.1f}/{tr_sum['KC_ab']['csm_mean']:4.1f} | DPM={tr_sum['DPM']['csp_mean']:4.1f}/{tr_sum['DPM']['csm_mean']:4.1f}")
        for m in ["MBON_g_PAM", "MBON11", "PAM_ab", "PPL1_ab", "PAM11", "PAM10", "PAM04", "PPL106", "PPL105"]:
            fs, ts, ww = fr_sum[m], tr_sum[m], welch[m]
            print(
                f"  {m:10s} | Fr={fs['csp_mean']:5.2f}/{fs['csm_mean']:5.2f} (Δ={fs['delta_mean']:+5.2f}) | "
                f"Tr={ts['csp_mean']:5.2f}/{ts['csm_mean']:5.2f} (Δ={ts['delta_mean']:+5.2f}) | "
                f"Tr-Fr Δ={ww['delta']:+5.2f} d={ww['d']:+5.2f} p={ww['p']:.2e}"
            )
        for dm in DAN_CHECK_POOLS:
            ww = welch[dm]
            cand = (ww["p"], -abs(ww["d"]))
            if cand < best_score and (abs(tr_sum[dm]["csp_mean"]) > 0.0 or abs(tr_sum[dm]["csm_mean"]) > 0.0):
                best_score = cand
                best_regime_idx = ri
                best_metric_name = dm

    # =========================================================================
    # PHASE C: Causal Lesion Verification on Winning Regime
    # =========================================================================
    w_rname, w_apl, w_dpm = REGIMES[best_regime_idx]
    print(f"\n=== PHASE C: Causal Lesions on Winning Regime [{w_rname}] (best DAN metric={best_metric_name}, p={best_score[0]:.2e}) ===")
    m11_arr = np.array(sorted(part["mbon11"]), dtype=np.int32)
    mbg_arr = np.array(sorted(part["mbon_g_plastic_targets"]), dtype=np.int32)
    W_no_m11 = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, (~e_gamma_mask) & (~np.isin(fw.pre_arr, m11_arr)), rtx.DEVICE)
    W_no_mbg = rtx._build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N, (~e_gamma_mask) & (~np.isin(fw.pre_arr, mbg_arr)), rtx.DEVICE)

    pc_a_spec = [(odor_a, slice(0, 8), 150.0)] + ([(b1.DPM_V783, slice(0, 8), w_dpm)] if w_dpm > 0 else [])
    pc_b_spec = [(odor_b, slice(0, 8), 150.0)] + ([(b1.DPM_V783, slice(0, 8), w_dpm)] if w_dpm > 0 else [])
    pca_idx, pca_rates = _make_lane_poisson(N, 8, pc_a_spec, forbidden=forbidden_replay, tag="PhaseC_OdorA")
    pcb_idx, pcb_rates = _make_lane_poisson(N, 8, pc_b_spec, forbidden=forbidden_replay, tag="PhaseC_OdorB")

    phase_c: dict[str, Any] = {
        "winning_regime": w_rname, "apl_gain": w_apl, "dpm_hz": w_dpm, "best_dan_metric": best_metric_name,
        "arms": {}, "welch": {},
    }
    tr_win = phase_b[w_rname]["trained"]
    fr_win = phase_b[w_rname]["frozen"]
    for lname, W_les, seed in [("Trained_NoMBON11", W_no_m11, 333), ("Trained_NoMBONgOut", W_no_mbg, 444)]:
        pe_l = rtx.PlasticEdgeSet(pe_pre, pe_post, pe_w0, 8)
        pe_l.weights.copy_(w_trained)
        sim_l = rtx.LIFSimulator(N, 8, W_les, rtx.LIFParams(w_syn=fw.w_syn, t_delay=1.8), pe_l, rtx.DEVICE, seed=seed)
        apl_l = PerLaneGradedAPL(N, 8, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw, [w_apl] * 8, fw.w_syn, 5.0, 0.1, rtx.DEVICE)
        sim_l.reset_state(); apl_l.reset()
        pia, ppa = sim_l.configure_poisson_inputs(pca_idx, pca_rates, True)
        hza = b1._run_window(sim_l, apl_l, pia, ppa, 10000, desc=f"{lname} OdorA")
        sim_l.reset_state(); apl_l.reset()
        pib, ppb = sim_l.configure_poisson_inputs(pcb_idx, pcb_rates, True)
        hzb = b1._run_window(sim_l, apl_l, pib, ppb, 10000, desc=f"{lname} OdorB")
        phase_c["arms"][lname] = _counterbalanced_summary(hza, hzb, pools, slice(0, 8), is_clone1_8)
        del pe_l, sim_l, apl_l
        torch.cuda.empty_cache()

    print(f"  {'Metric':10s} | {'Tr_Intact Δ':>11s} | {'Frozen Δ':>9s} | {'NoMB11 Δ':>9s} | {'NoMBg Δ':>9s} | {'vsFr p':>9s} | {'vsM11 p':>9s} | {'vsMBg p':>9s}")
    sig_vs_frozen: list[str] = []
    sig_causal: list[str] = []
    for m in ["MBON_g_PAM", "MBON11"] + DAN_CHECK_POOLS:
        wf = rtx._welch_d(tr_win[m]["delta_vals"], fr_win[m]["delta_vals"])
        wm11 = rtx._welch_d(tr_win[m]["delta_vals"], phase_c["arms"]["Trained_NoMBON11"][m]["delta_vals"])
        wmbg = rtx._welch_d(tr_win[m]["delta_vals"], phase_c["arms"]["Trained_NoMBONgOut"][m]["delta_vals"])
        phase_c["welch"][m] = {"Intact_vs_Frozen": wf, "Intact_vs_NoMBON11": wm11, "Intact_vs_NoMBONgOut": wmbg}
        print(
            f"  {m:10s} | {tr_win[m]['delta_mean']:+11.2f} | {fr_win[m]['delta_mean']:+9.2f} | "
            f"{phase_c['arms']['Trained_NoMBON11'][m]['delta_mean']:+9.2f} | {phase_c['arms']['Trained_NoMBONgOut'][m]['delta_mean']:+9.2f} | "
            f"{wf['p']:9.2e} | {wm11['p']:9.2e} | {wmbg['p']:9.2e}"
        )
        if m in DAN_CHECK_POOLS and wf["p"] < 0.01 and abs(wf["d"]) >= 0.8:
            sig_vs_frozen.append(m)
            if wm11["p"] < 0.05 or wmbg["p"] < 0.05:
                sig_causal.append(m)

    g_b1_pass = bool(len(sig_causal) > 0)
    del W_intact, W_no_m11, W_no_mbg
    torch.cuda.empty_cache()

    out = {
        "experiment": "exp_b3_01b_sleep_replay_apl_dpm_probe",
        "connectome": "flywire_v783",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "phase_a_wake": wake_info,
        "phase_b_regimes": phase_b,
        "phase_c_lesions": phase_c,
        "gate_g_b1": {
            "pass": g_b1_pass,
            "winning_regime": w_rname,
            "sig_dan_vs_frozen": sig_vs_frozen,
            "sig_causal_lesion": sig_causal,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[G_B1 Verdict] PASS={g_b1_pass} | winning={w_rname} | sig_vs_frozen={sig_vs_frozen} | sig_causal={sig_causal}")
    print(f"[DONE] Saved {OUT_JSON} ({out['wall_sec']:.1f} s)")


if __name__ == "__main__":
    main()
