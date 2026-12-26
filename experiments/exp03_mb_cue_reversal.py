"""Phase 3.0 (v3.0): Keyed-Channel Mushroom Body Cue Reversal & Falsification Suite.

Freezes the entire 14.69M-edge FlyWire v630 connectome EXCEPT the 51,172 verified
kc_to_mbon edges from data/flywire/mb_circuit_v630.json.

Stage 0: Pre-flight sensory separability & bimodal KC overlap audit (Odor A, B, C, Light V).
         Aborts cleanly if mean active KCs < 50 or Jaccard(A, B) > 0.70 even at 200 Hz.
Block 1: Acquisition (2,400 ms; 4 alternating trials of A/B with counterbalanced PAM/PPL1).
Probe 1: Frozen A/B/C valence probe (3 x 500 ms).
Block 2: Neutral identity-persistence wash (2,000 ms; Odor C + 5 Hz ALPN noise, zero DAN).
Probe 2: Frozen A/B/C valence probe (3 x 500 ms) -> Retention Ratio & Odor C anchor drift.
Block 3: Cue reversal (2,400 ms; 4 alternating trials with flipped PAM/PPL1 contingencies).
Probe 3: Frozen A/B/C valence probe (3 x 500 ms) -> Reversal Score & final drift.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_connectome, load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import ARM_NAMES, GradedAPLFeedback, MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3.0 / 3.0b: Keyed-Channel MB Cue Reversal")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device")
    ap.add_argument("--version", type=str, default="v783", choices=["630", "783", "v630", "v783"], help="FlyWire materialization")
    ap.add_argument("--w-syn", type=float, default=0.275, help="Unit synaptic weight (mV)")
    ap.add_argument("--t-delay", type=float, default=1.8, help="Synaptic delay (ms)")
    ap.add_argument("--eta", type=float, default=6e-3, help="Primary KC->MBON learning rate")
    ap.add_argument("--tau-e", type=float, default=80.0, help="Presynaptic KC eligibility trace tau_e (ms)")
    ap.add_argument("--iti-ms", type=float, default=500.0, help="Inter-trial rest interval in B1/B3 (ms)")
    ap.add_argument("--n-cycles", type=int, default=2, help="Number of A/B trial cycles in B1 and B3")
    ap.add_argument("--odor-hz", type=float, default=150.0, help="Primary odor ALPN drive (Hz)")
    ap.add_argument("--beta-rec", type=float, default=0.6, help="Opposing-valence recovery ratio")
    ap.add_argument("--bound-mult", type=float, default=2.5, help="Soft upper bound multiplier")
    ap.add_argument("--alpha-norm", type=float, default=0.5, help="Per-MBON norm homeo alpha")
    ap.add_argument("--apl-gain", type=float, default=0.002, help="Graded non-spiking APL gain (0 disables)")
    ap.add_argument("--tau-apl", type=float, default=5.0, help="Graded APL decay time constant (ms)")
    ap.add_argument("--probe-ms", type=float, default=1000.0, help="Frozen probe duration per cue (ms)")
    ap.add_argument("--dan-hz", type=float, default=150.0, help="Reinforcement DAN Poisson rate (Hz)")
    ap.add_argument("--wash-noise-hz", type=float, default=5.0, help="Background ALPN noise during B2 wash (Hz)")
    ap.add_argument("--cue-selection", type=str, default="glomerulus", choices=["glomerulus", "top_ranked"], help="ALPN cue ensemble selection rule")
    ap.add_argument("--repair-al-nt-signs", action="store_true", help="Fix mislabeled GABA/Glu signs and mute ALLN 5-HT/DA/OA fast EPSPs")
    ap.add_argument("--max-jaccard-gate", type=float, default=0.25, help="Stage 0 max pairwise KC Jaccard gate")
    ap.add_argument("--tau-fast", type=float, default=150.0, help="SplitPE tau_fast (ms)")
    ap.add_argument("--tau-pred", type=float, default=600.0, help="SplitPE tau_pred (ms)")
    ap.add_argument("--pe-thresh", type=float, default=0.55, help="SplitPE surprise threshold")
    ap.add_argument("--k-pe", type=float, default=10.0, help="SplitPE sharpness")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out-prefix", type=str, default="exp03", help="Output filename prefix (e.g. exp03b)")
    ap.add_argument("--tag", type=str, default="", help="Optional output filename tag")
    return ap.parse_args()


def _select_top_pam_dans(mb_meta: dict[str, Any], con_path: Path, k: int = 40) -> list[int]:
    """Deterministically select top-K real pam_dan neurons by outgoing MBON+KC synapse count."""
    pam_set = set(mb_meta["groups"]["pam_dan"]["indices"])
    target_set = set(mb_meta["groups"]["mbon"]["indices"]) | set(mb_meta["groups"]["kenyon_cell"]["indices"])
    df_con = pd.read_parquet(con_path)
    m = df_con["Presynaptic_Index"].isin(pam_set) & df_con["Postsynaptic_Index"].isin(target_set)
    agg = (
        df_con.loc[m]
        .assign(abs_syn=lambda d: d["Excitatory x Connectivity"].abs())
        .groupby("Presynaptic_Index")["abs_syn"]
        .sum()
        .sort_values(ascending=False)
    )
    top = [int(i) for i in agg.index[:k].tolist()]
    if len(top) < k:
        for idx in sorted(pam_set):
            if idx not in top:
                top.append(idx)
            if len(top) >= k:
                break
    return top[:k]


@torch.no_grad()
def run_stage0_audit(
    W_csr: torch.Tensor,
    n_neurons: int,
    ensembles: dict[str, list[int]],
    kc_idx: list[int],
    pam_dom_idx: list[int],
    ppl1_dom_idx: list[int],
    pam_dan_idx: list[int],
    ppl1_dan_idx: list[int],
    shuf_pam_idx: list[int],
    shuf_ppl1_idx: list[int],
    idx_to_meta: dict[int, dict[str, Any]],
    params: LIFParams,
    device: torch.device,
    seed: int,
    apl_by_side: dict[str, dict[str, Any]] | None = None,
    apl_fb: GradedAPLFeedback | None = None,
    probe_ms: float = 1000.0,
    dan_norm_hz: float = 150.0,
    primary_odor_hz: float = 150.0,
    max_jaccard_gate: float = 0.25,
) -> tuple[dict[str, Any], float, bool]:
    """Frozen sensory separability, endogenous DAN & bimodal KC overlap audit."""
    cue_names = ["odor_a", "odor_b", "odor_c", "light_v"]
    all_poi = sorted(set(i for name in cue_names for i in ensembles[name]))
    pos_map = {i: p for p, i in enumerate(all_poi)}
    kc_t = torch.tensor(kc_idx, dtype=torch.int64, device=device)
    pam_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    pam_dan_t = torch.tensor(pam_dan_idx, dtype=torch.int64, device=device)
    ppl1_dan_t = torch.tensor(ppl1_dan_idx, dtype=torch.int64, device=device)
    sp_pam_t = torch.tensor(shuf_pam_idx, dtype=torch.int64, device=device)
    sp_ppl1_t = torch.tensor(shuf_ppl1_idx, dtype=torch.int64, device=device)
    apl_l_idx = apl_by_side["apl_left"]["idx"] if (apl_by_side and "apl_left" in apl_by_side) else None
    apl_r_idx = apl_by_side["apl_right"]["idx"] if (apl_by_side and "apl_right" in apl_by_side) else None

    sweep_hz = [primary_odor_hz]
    for h in (100.0, 150.0, 200.0):
        if h not in sweep_hz and h >= primary_odor_hz:
            sweep_hz.append(h)

    tested: list[dict[str, Any]] = []
    chosen_hz = primary_odor_hz
    chosen_report: dict[str, Any] | None = None
    n_steps = int(round(probe_ms / params.dt))
    t_sec = probe_ms / 1000.0

    for hz in sweep_hz:
        sim = LIFSimulator(n_neurons=n_neurons, batch_size=4, W_csr=W_csr, params=params, device=device, seed=seed)
        if apl_fb is not None:
            apl_fb.reset()
        rates = torch.zeros((len(all_poi), 4), dtype=torch.float32, device=device)
        for lane, cname in enumerate(cue_names):
            for idx in ensembles[cname]:
                rates[pos_map[idx], lane] = hz
        p_idx, p_probs = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)

        kc_spk = torch.zeros((len(kc_idx), 4), dtype=torch.float32, device=device)
        pam_spk = torch.zeros((len(pam_dom_idx), 4), dtype=torch.float32, device=device)
        ppl1_spk = torch.zeros((len(ppl1_dom_idx), 4), dtype=torch.float32, device=device)
        sp_pam_spk = torch.zeros((len(shuf_pam_idx), 4), dtype=torch.float32, device=device)
        sp_ppl1_spk = torch.zeros((len(shuf_ppl1_idx), 4), dtype=torch.float32, device=device)
        pam_d_spk = torch.zeros((len(pam_dan_idx), 4), dtype=torch.float32, device=device)
        ppl1_d_spk = torch.zeros((len(ppl1_dan_idx), 4), dtype=torch.float32, device=device)
        apl_l_spk = torch.zeros(4, dtype=torch.float32, device=device)
        apl_r_spk = torch.zeros(4, dtype=torch.float32, device=device)
        apl_g_sum = torch.zeros((2, 4), dtype=torch.float32, device=device)
        for _ in range(n_steps):
            if apl_fb is not None:
                apl_fb.inject_into_g(sim.g)
            spk = sim.step(p_idx, p_probs)
            if apl_fb is not None:
                apl_fb.update(spk)
                apl_g_sum.add_(apl_fb.state)
            spk_f = spk.to(torch.float32)
            kc_spk.add_(spk_f.index_select(0, kc_t))
            pam_spk.add_(spk_f.index_select(0, pam_t))
            ppl1_spk.add_(spk_f.index_select(0, ppl1_t))
            sp_pam_spk.add_(spk_f.index_select(0, sp_pam_t))
            sp_ppl1_spk.add_(spk_f.index_select(0, sp_ppl1_t))
            pam_d_spk.add_(spk_f.index_select(0, pam_dan_t))
            ppl1_d_spk.add_(spk_f.index_select(0, ppl1_dan_t))
            if apl_l_idx is not None:
                apl_l_spk.add_(spk_f[apl_l_idx])
            if apl_r_idx is not None:
                apl_r_spk.add_(spk_f[apl_r_idx])

        kc_rates = (kc_spk / t_sec).cpu().numpy()
        pam_rates = (pam_spk / t_sec).cpu().numpy()
        ppl1_rates = (ppl1_spk / t_sec).cpu().numpy()
        sp_pam_rates = (sp_pam_spk / t_sec).cpu().numpy()
        sp_ppl1_rates = (sp_ppl1_spk / t_sec).cpu().numpy()
        pam_d_rates = (pam_d_spk / t_sec).cpu().numpy()
        ppl1_d_rates = (ppl1_d_spk / t_sec).cpu().numpy()
        active_sets: dict[str, set[int]] = {}
        active_counts: dict[str, int] = {}
        r_pam: dict[str, float] = {}
        r_ppl1: dict[str, float] = {}
        r_pam_dan_hz: dict[str, float] = {}
        r_ppl1_dan_hz: dict[str, float] = {}
        d_pam_raw: dict[str, float] = {}
        d_ppl1_raw: dict[str, float] = {}
        act_pam_mbons: dict[str, int] = {}
        act_ppl1_mbons: dict[str, int] = {}
        v_pre: dict[str, float] = {}
        v_pre_shuf: dict[str, float] = {}
        apl_l_hz: dict[str, float] = {}
        apl_r_hz: dict[str, float] = {}
        apl_l_g: dict[str, float] = {}
        apl_r_g: dict[str, float] = {}
        for lane, cname in enumerate(cue_names):
            act = set(np.flatnonzero(kc_rates[:, lane] >= 2.0).tolist())
            active_sets[cname] = act
            active_counts[cname] = len(act)
            rp = float(pam_rates[:, lane].mean())
            rl = float(ppl1_rates[:, lane].mean())
            srp = float(sp_pam_rates[:, lane].mean())
            srl = float(sp_ppl1_rates[:, lane].mean())
            dp_hz = float(pam_d_rates[:, lane].mean())
            dl_hz = float(ppl1_d_rates[:, lane].mean())
            r_pam[cname] = rp
            r_ppl1[cname] = rl
            r_pam_dan_hz[cname] = dp_hz
            r_ppl1_dan_hz[cname] = dl_hz
            d_pam_raw[cname] = float(min(1.0, dp_hz / max(dan_norm_hz, 1.0)))
            d_ppl1_raw[cname] = float(min(1.0, dl_hz / max(dan_norm_hz, 1.0)))
            act_pam_mbons[cname] = int((pam_rates[:, lane] >= 2.0).sum())
            act_ppl1_mbons[cname] = int((ppl1_rates[:, lane] >= 2.0).sum())
            v_pre[cname] = float((rl - rp) / (rl + rp + 1.0))
            v_pre_shuf[cname] = float((srl - srp) / (srl + srp + 1.0))
            apl_l_hz[cname] = float(apl_l_spk[lane].item() / t_sec) if apl_l_idx is not None else 0.0
            apl_r_hz[cname] = float(apl_r_spk[lane].item() / t_sec) if apl_r_idx is not None else 0.0
            apl_l_g[cname] = float(apl_g_sum[0, lane].item() / n_steps) if apl_fb is not None else 0.0
            apl_r_g[cname] = float(apl_g_sum[1, lane].item() / n_steps) if apl_fb is not None else 0.0

        # Top firing individual PPL1 neurons (mean across Odors A/B/C at US=0)
        ppl1_mean_abc = ppl1_d_rates[:, :3].mean(axis=1)
        top_ppl1_order = np.argsort(-ppl1_mean_abc)[:10]
        top_ppl1_us0: list[dict[str, Any]] = []
        for rank_i in top_ppl1_order:
            gidx = int(ppl1_dan_idx[int(rank_i)])
            m = idx_to_meta.get(gidx, {})
            top_ppl1_us0.append({
                "idx": gidx,
                "root_id": m.get("root_id", ""),
                "cell_type": m.get("cell_type", "?"),
                "side": m.get("side", ""),
                "mean_hz_abc": float(ppl1_mean_abc[int(rank_i)]),
                "odor_a_hz": float(ppl1_d_rates[int(rank_i), 0]),
                "odor_b_hz": float(ppl1_d_rates[int(rank_i), 1]),
                "odor_c_hz": float(ppl1_d_rates[int(rank_i), 2]),
            })

        def _jacc(s1: set[int], s2: set[int]) -> float:
            u = len(s1 | s2)
            return float(len(s1 & s2) / u) if u else 0.0

        jab = _jacc(active_sets["odor_a"], active_sets["odor_b"])
        jac = _jacc(active_sets["odor_a"], active_sets["odor_c"])
        jbc = _jacc(active_sets["odor_b"], active_sets["odor_c"])
        max_j = float(max(jab, jac, jbc))
        any_odor = active_sets["odor_a"] | active_sets["odor_b"] | active_sets["odor_c"]
        rep = {
            "drive_hz": float(hz),
            "probe_ms": float(probe_ms),
            "active_kc_counts": active_counts,
            "mean_odor_active_kc": float(np.mean([active_counts["odor_a"], active_counts["odor_b"], active_counts["odor_c"]])),
            "min_odor_active_kc": int(min(active_counts["odor_a"], active_counts["odor_b"], active_counts["odor_c"])),
            "jaccard_ab": jab,
            "jaccard_ac": jac,
            "jaccard_bc": jbc,
            "max_jaccard": max_j,
            "bimodal_overlap_a_v": int(len(active_sets["odor_a"] & active_sets["light_v"])),
            "bimodal_overlap_any_odor_v": int(len(any_odor & active_sets["light_v"])),
            "r_pam_dom_hz": r_pam,
            "r_ppl1_dom_hz": r_ppl1,
            "r_pam_dan_hz": r_pam_dan_hz,
            "r_ppl1_dan_hz": r_ppl1_dan_hz,
            "d_pam_raw": d_pam_raw,
            "d_ppl1_raw": d_ppl1_raw,
            "top_endogenous_ppl1_us0": top_ppl1_us0,
            "active_pam_dom_mbons_ge2hz": act_pam_mbons,
            "active_ppl1_dom_mbons_ge2hz": act_ppl1_mbons,
            "apl_left_hz": apl_l_hz,
            "apl_right_hz": apl_r_hz,
            "apl_left_graded_mean": apl_l_g,
            "apl_right_graded_mean": apl_r_g,
            "v_pre": v_pre,
            "v_pre_shuf": v_pre_shuf,
        }
        tested.append(rep)
        print(
            f"  [Stage 0 @ {hz:5.0f} Hz] active KC: A={active_counts['odor_a']}, B={active_counts['odor_b']}, "
            f"C={active_counts['odor_c']}, V={active_counts['light_v']} | J(A,B/A,C/B,C)={jab:.3f}/{jac:.3f}/{jbc:.3f} (max={max_j:.3f}) | "
            f"|A∩V|={rep['bimodal_overlap_a_v']}, |anyO∩V|={rep['bimodal_overlap_any_odor_v']}"
        )
        for cn in cue_names:
            print(
                f"      {cn:7s}: R_pam={r_pam[cn]:5.2f} Hz ({act_pam_mbons[cn]:2d}/{len(pam_dom_idx)}>=2Hz) | "
                f"R_ppl1={r_ppl1[cn]:5.2f} Hz ({act_ppl1_mbons[cn]:2d}/{len(ppl1_dom_idx)}>=2Hz) | "
                f"V_pre={v_pre[cn]:+.3f} | DAN(PAM/PPL1)={r_pam_dan_hz[cn]:5.2f}/{r_ppl1_dan_hz[cn]:5.2f} Hz | "
                f"APL_g(L/R)={apl_l_g[cn]:.2f}/{apl_r_g[cn]:.2f}"
            )
        print("      Top endogenous PPL1 (US=0, mean Hz A/B/C): " + ", ".join(
            f"{x['cell_type']} {x['side']}={x['mean_hz_abc']:.1f}Hz" for x in top_ppl1_us0[:6]
        ))
        if rep["min_odor_active_kc"] >= 50 and chosen_report is None:
            chosen_hz = hz
            chosen_report = rep
            break

    if chosen_report is None:
        chosen_hz = sweep_hz[-1]
        chosen_report = tested[-1]

    min_mbon_abc = float(min(
        min(chosen_report["r_pam_dom_hz"][c], chosen_report["r_ppl1_dom_hz"][c])
        for c in ("odor_a", "odor_b", "odor_c")
    ))
    aborted = bool(
        chosen_report["min_odor_active_kc"] < 50
        or chosen_report["max_jaccard"] > 0.70
        or min_mbon_abc < 2.0
    )
    audit = {
        "tested_drives": tested,
        "selected_drive_hz": float(chosen_hz),
        "selected": chosen_report,
        "aborted": aborted,
        "max_jaccard_gate": float(max_jaccard_gate),
        "gate_active_kc_ge_50": bool(chosen_report["min_odor_active_kc"] >= 50),
        "gate_jaccard_ab_le_050": bool(chosen_report["jaccard_ab"] <= 0.50),
        "gate_max_jaccard_ok": bool(chosen_report["max_jaccard"] <= max_jaccard_gate),
        "gate_mbon_base_ge_2hz": bool(min_mbon_abc >= 2.0),
    }
    return audit, chosen_hz, aborted


@torch.no_grad()
def run_frozen_probe(
    sim: LIFSimulator,
    ensembles: dict[str, list[int]],
    odor_hz: float,
    pam_dom_t: torch.Tensor,
    ppl1_dom_t: torch.Tensor,
    shuf_pam_t: torch.Tensor,
    shuf_ppl1_t: torch.Tensor,
    probe_ms: float,
    seed: int,
    label: str,
    apl_fb: GradedAPLFeedback | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Run frozen 3-cue probe (Odor A, B, C) accumulating BOTH real and shuffled MBON axes."""
    n_steps = int(round(probe_ms / sim.params.dt))
    t_sec = probe_ms / 1000.0
    n_pam = int(pam_dom_t.numel())
    n_ppl1 = int(ppl1_dom_t.numel())
    n_sp = int(shuf_pam_t.numel())
    n_sl = int(shuf_ppl1_t.numel())
    out: dict[str, dict[str, list[float]]] = {}

    for ci, cname in enumerate(["odor_a", "odor_b", "odor_c"]):
        sim.reset_state()
        if apl_fb is not None:
            apl_fb.reset()
        sim.rng.manual_seed(seed + 17 * ci)
        idx_list = ensembles[cname]
        rates = torch.full((len(idx_list), 16), odor_hz, dtype=torch.float32, device=sim.device)
        p_idx, p_probs = sim.configure_poisson_inputs(idx_list, rates, zero_refractory_on_active=True)

        pam_cnt = torch.zeros(16, dtype=torch.float32, device=sim.device)
        ppl1_cnt = torch.zeros(16, dtype=torch.float32, device=sim.device)
        sp_cnt = torch.zeros(16, dtype=torch.float32, device=sim.device)
        sl_cnt = torch.zeros(16, dtype=torch.float32, device=sim.device)
        for _ in range(n_steps):
            if apl_fb is not None:
                apl_fb.inject_into_g(sim.g)
            spk = sim.step(p_idx, p_probs)
            if apl_fb is not None:
                apl_fb.update(spk)
            spk_f = spk.to(torch.float32)
            pam_cnt.add_(spk_f.index_select(0, pam_dom_t).sum(dim=0))
            ppl1_cnt.add_(spk_f.index_select(0, ppl1_dom_t).sum(dim=0))
            sp_cnt.add_(spk_f.index_select(0, shuf_pam_t).sum(dim=0))
            sl_cnt.add_(spk_f.index_select(0, shuf_ppl1_t).sum(dim=0))

        r_pam = pam_cnt / (n_pam * t_sec)
        r_ppl1 = ppl1_cnt / (n_ppl1 * t_sec)
        val = (r_ppl1 - r_pam) / (r_ppl1 + r_pam + 1.0)
        r_sp = sp_cnt / (n_sp * t_sec)
        r_sl = sl_cnt / (n_sl * t_sec)
        val_own = (r_sl - r_sp) / (r_sl + r_sp + 1.0)
        out[cname] = {
            "r_pam": [float(x) for x in r_pam.cpu().tolist()],
            "r_ppl1": [float(x) for x in r_ppl1.cpu().tolist()],
            "valence": [float(x) for x in val.cpu().tolist()],
            "valence_shuf": [float(x) for x in val_own.cpu().tolist()],
        }
    return out


def _score_probe(
    probe: dict[str, dict[str, list[float]]],
    v_pre: dict[str, float],
    reversed_phase: bool = False,
    key: str = "valence",
) -> dict[str, list[float]]:
    dA = [probe["odor_a"][key][b] - v_pre["odor_a"] for b in range(16)]
    dB = [probe["odor_b"][key][b] - v_pre["odor_b"] for b in range(16)]
    dC = [probe["odor_c"][key][b] - v_pre["odor_c"] for b in range(16)]
    scores: list[float] = []
    for b in range(16):
        is_clone1 = (b % 2) == 1
        s_acq = (dB[b] - dA[b]) if is_clone1 else (dA[b] - dB[b])
        scores.append(-s_acq if reversed_phase else s_acq)
    return {"dVal_A": dA, "dVal_B": dB, "dVal_C": dC, "score": scores}


def make_plot(
    audit: dict[str, Any],
    arm_summaries: list[dict[str, Any]],
    out_path: Path,
    version_label: str = "flywire_v783",
    n_mb_edges: int = 0,
    phase_label: str = "Phase 3.0 (v3.0)",
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    fig.suptitle(
        f"{phase_label}: Keyed-Channel Mushroom Body Cue Reversal ({version_label}, {n_mb_edges:,} KC→MBON edges)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Stage 0 KC Separability & Bimodal Overlap
    ax = axes[0, 0]
    sel = audit["selected"]
    cats = ["Odor A", "Odor B", "Odor C", "Light V", "A∩V", "AnyO∩V"]
    vals = [
        sel["active_kc_counts"]["odor_a"],
        sel["active_kc_counts"]["odor_b"],
        sel["active_kc_counts"]["odor_c"],
        sel["active_kc_counts"]["light_v"],
        sel["bimodal_overlap_a_v"],
        sel["bimodal_overlap_any_odor_v"],
    ]
    bars = ax.bar(cats, vals, color=["#2563eb", "#dc2626", "#6b7280", "#f59e0b", "#7c3aed", "#059669"])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 5, f"{v}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(50, color="#111827", ls="--", lw=1.0, alpha=0.7, label="50 KC floor")
    ax.set_ylabel("Active KCs (>=2 Hz)")
    ax.set_title(f"Stage 0 Audit @ {audit['selected_drive_hz']:.0f} Hz (max J={sel.get('max_jaccard', sel['jaccard_ab']):.3f})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Acquisition -> Retention -> Reversal Score (Twin-Averaged)
    ax = axes[0, 1]
    xs = np.array([0, 1, 2])
    cmap = plt.get_cmap("tab10")
    for ai, rec in enumerate(arm_summaries):
        ys = [rec["acq_score_mean"], rec["retained_score_mean"], rec["rev_score_mean"]]
        ax.plot(xs, ys, "o-", lw=2.0, color=cmap(ai % 10), label=rec["arm"])
        if rec["arm"] == "shuffled_locks" and "rev_score_own_mean" in rec:
            ys_own = [rec["acq_score_own_mean"], rec["retained_score_own_mean"], rec["rev_score_own_mean"]]
            ax.plot(xs, ys_own, "o--", lw=1.4, color=cmap(ai % 10), alpha=0.8, label="shuffled_locks (V_own)")
    ax.axhline(0.15, color="#059669", ls="--", lw=1.1, label="+0.15 Pass Gate")
    ax.axhline(0.0, color="#111827", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Probe 1\n(Acquisition)", "Probe 2\n(After Wash)", "Probe 3\n(Reversal)"])
    ax.set_ylabel("Valence Contingency Score")
    ax.set_title("8-Arm Twin-Averaged Learning Trajectory")
    ax.legend(fontsize=6.8, loc="best", ncol=2)
    ax.grid(alpha=0.3)

    # Panel C: Twin Weight Divergence (P1 -> P2 -> P3)
    ax = axes[1, 0]
    for ai, rec in enumerate(arm_summaries):
        ys = [rec["twin_cos_dist_p1"], rec["twin_cos_dist_p2"], rec["twin_cos_dist_p3"]]
        ax.plot(xs, ys, "s-", lw=1.8, color=cmap(ai % 10), label=rec["arm"])
    ax.axhline(0.005, color="#dc2626", ls="--", lw=1.0, label="0.005 Identity Floor")
    ax.set_xticks(xs)
    ax.set_xticklabels(["P1 (Acq)", "P2 (Post-Wash)", "P3 (Rev)"])
    ax.set_ylabel("Twin Weight Cos Dist (1 - cos)")
    ax.set_title("Counterbalanced Twin Identity Divergence")
    ax.legend(fontsize=7.0, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)

    # Panel D: Neutral Odor C Anchor Drift |dVal_C| at P2 and P3
    ax = axes[1, 1]
    arm_labels = [r["arm"].replace("keyed_", "k_") for r in arm_summaries]
    x = np.arange(len(arm_summaries))
    w = 0.36
    c_p2 = [r["abs_dval_c_p2_mean"] for r in arm_summaries]
    c_p3 = [r["abs_dval_c_p3_mean"] for r in arm_summaries]
    ax.bar(x - w / 2, c_p2, width=w, color="#60a5fa", label="|dVal_C| P2 (Wash)")
    ax.bar(x + w / 2, c_p3, width=w, color="#1d4ed8", label="|dVal_C| P3 (Rev)")
    ax.axhline(0.08, color="#d97706", ls="--", lw=1.0, label="0.08 P2 Limit")
    ax.axhline(0.10, color="#dc2626", ls=":", lw=1.0, label="0.10 P3 Limit")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=7.5, rotation=22, ha="right")
    ax.set_ylabel("|dVal_C|")
    ax.set_title("Neutral Anchor Odor C Drift")
    ax.legend(fontsize=7.8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    _pfx_suf = args.out_prefix[5:] if args.out_prefix.startswith("exp03") else ""
    phase_label = f"Phase 3.0{_pfx_suf} (v3.0{_pfx_suf})"
    print("=" * 84)
    print(f"{phase_label.upper()}: KEYED-CHANNEL MUSHROOM BODY CUE REVERSAL [8 ARMS x 2 TWINS, B=16]")
    print("=" * 84)

    ver = args.version.lstrip("v")
    data_dir = REPO_ROOT / "data" / "flywire"
    mb_path = data_dir / f"mb_circuit_v{ver}.json"
    mb = json.loads(mb_path.read_text(encoding="utf-8"))
    apl_by_side = mb.get("apl_by_side", {})
    use_graded_apl = bool(args.apl_gain > 0.0 and "apl_left" in apl_by_side and "apl_right" in apl_by_side)
    zero_apl_pre = [apl_by_side["apl_left"]["idx"], apl_by_side["apl_right"]["idx"]] if use_graded_apl else None
    conn = load_flywire_version(
        data_dir,
        version=ver,
        w_syn=args.w_syn,
        device=device,
        zero_out_pre_indices=zero_apl_pre,
        repair_al_nt_signs=args.repair_al_nt_signs,
    )
    con_path = data_dir / conn.metadata["connectivity_file"]
    comp_path = data_dir / conn.metadata["completeness_file"]
    df_comp_idx = pd.read_csv(comp_path, index_col=0)
    idx_to_rid = df_comp_idx.index.astype(str).tolist()
    tsv_meta = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False)
    rid_to_row = {
        str(r.root_id): {
            "root_id": str(r.root_id),
            "cell_type": str(r.cell_type) if pd.notna(r.cell_type) else "",
            "side": str(r.side) if pd.notna(r.side) else "",
            "top_nt": str(r.top_nt).lower() if pd.notna(r.top_nt) else "",
        }
        for r in tsv_meta.itertuples(index=False)
    }
    idx_to_meta = {i: rid_to_row.get(r, {"root_id": r, "cell_type": "", "side": "", "top_nt": ""}) for i, r in enumerate(idx_to_rid)}
    if args.repair_al_nt_signs:
        rep_m = conn.metadata["nt_sign_repair"]
        print(
            f"AL NT-sign repair ENABLED: flipped {rep_m['n_inh_flipped_edges']:,} GABA/Glu edges ({rep_m['n_inh_flipped_syn']:,.0f} syn) -> -1 | "
            f"muted {rep_m['n_alln_mod_muted_edges']:,} ALLN 5-HT/DA/OA edges ({rep_m['n_alln_mod_muted_syn']:,.0f} syn) -> 0"
        )

    # Verified MB groups
    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    pam_dan_top40 = _select_top_pam_dans(mb, con_path, k=40)

    # Deterministic permuted partition matching Arm 7 (shuffled_locks) exactly
    rng_shuf = np.random.default_rng(args.seed)
    perm_mbons = rng_shuf.permutation(np.array(sorted(mbon_all_idx), dtype=np.int64))
    shuf_pam_idx = perm_mbons[: len(pam_dom_idx)].tolist()
    shuf_ppl1_idx = perm_mbons[len(pam_dom_idx) : len(pam_dom_idx) + len(ppl1_dom_idx)].tolist()

    alpn_ranked = mb["mb_afferents"]["alpn_to_kc"]["indices"]
    vpn_ranked = mb["mb_afferents"]["vpn_to_kc"]["indices"]
    cue_meta: dict[str, Any] = {"mode": args.cue_selection}
    if args.cue_selection == "glomerulus":
        glom_to_idxs: dict[str, list[int]] = {}
        for idx in alpn_ranked:
            ct_s = idx_to_meta.get(int(idx), {}).get("cell_type", "")
            g_name = ct_s.split("_")[0] if "_" in ct_s else ct_s
            glom_to_idxs.setdefault(g_name, []).append(int(idx))
        bundles = {
            "odor_a": ["DL2v", "DC2", "DP1l"],
            "odor_b": ["DM6", "VL2a", "VA1d"],
            "odor_c": ["VC5", "DL2d", "VA6"],
        }
        ensembles = {
            k: sorted(set(i for g in gloms for i in glom_to_idxs.get(g, [])))
            for k, gloms in bundles.items()
        }
        ensembles["light_v"] = vpn_ranked[0:25]
        cue_meta["bundles"] = bundles
        cue_meta["cell_types"] = {
            k: sorted(set(idx_to_meta[i]["cell_type"] for i in ensembles[k]))
            for k in ("odor_a", "odor_b", "odor_c")
        }
        cue_meta["counts"] = {k: len(v) for k, v in ensembles.items()}
        print(f"Glomerulus cue ensembles: A={bundles['odor_a']} ({len(ensembles['odor_a'])}), "
              f"B={bundles['odor_b']} ({len(ensembles['odor_b'])}), C={bundles['odor_c']} ({len(ensembles['odor_c'])})")
    else:
        ensembles = {
            "odor_a": alpn_ranked[0:20],
            "odor_b": alpn_ranked[20:40],
            "odor_c": alpn_ranked[40:60],
            "light_v": vpn_ranked[0:25],
        }
        cue_meta["counts"] = {k: len(v) for k, v in ensembles.items()}

    used_abc = set(ensembles["odor_a"] + ensembles["odor_b"] + ensembles["odor_c"])
    bg_alpn = [i for i in alpn_ranked if i not in used_abc]

    # Build exact KC->MBON plastic mask
    kc_mask_n = np.zeros(conn.n_neurons, dtype=bool)
    mbon_mask_n = np.zeros(conn.n_neurons, dtype=bool)
    kc_mask_n[np.array(kc_idx, dtype=np.int32)] = True
    mbon_mask_n[np.array(mbon_all_idx, dtype=np.int32)] = True
    plastic_mask = kc_mask_n[conn.csr_pre] & mbon_mask_n[conn.csr_post]
    n_mb_edges = int(plastic_mask.sum())
    expected_mb = mb["pathways"]["kc_to_mbon"]["n_edges"]
    print(f"Plastic KC->MBON edges: {n_mb_edges:,} (mb_circuit_v{ver}: {expected_mb:,}) | "
          f"top PAM DANs: {len(pam_dan_top40)} | PPL1 DANs: {len(ppl1_dan_idx)}")
    print(f"MBON locks: pam_dom={len(pam_dom_idx)}, ppl1_dom={len(ppl1_dom_idx)}, all_mbon={len(mbon_all_idx)}")

    # Optional hemispheric graded non-spiking APL feedback (zero double-counting!)
    lif_params = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    apl_fb_s0: GradedAPLFeedback | None = None
    apl_fb_16: GradedAPLFeedback | None = None
    bio_ext: dict[str, Any] = {"graded_nonspiking_apl": False}
    if use_graded_apl:
        df_con_raw = pd.read_parquet(con_path)
        pre_r = df_con_raw["Presynaptic_Index"].to_numpy(dtype=np.int32)
        post_r = df_con_raw["Postsynaptic_Index"].to_numpy(dtype=np.int32)
        cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
        if args.repair_al_nt_signs:
            edge_nt_r = np.array([idx_to_meta.get(int(i), {}).get("top_nt", "") for i in pre_r], dtype=object)
            cnt_r = np.where(((edge_nt_r == "gaba") | (edge_nt_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)
        apl_fb_s0 = GradedAPLFeedback(
            conn.n_neurons, 4, apl_by_side["apl_left"]["idx"], apl_by_side["apl_right"]["idx"],
            kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device,
        )
        apl_fb_16 = GradedAPLFeedback(
            conn.n_neurons, 16, apl_by_side["apl_left"]["idx"], apl_by_side["apl_right"]["idx"],
            kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device,
        )
        bio_ext = {
            "graded_nonspiking_apl": True,
            "apl_gain": float(args.apl_gain),
            "tau_apl_ms": float(args.tau_apl),
            "hemispheric_independent_states": True,
            "spiking_apl_outgoing_zeroed_in_w_csr": int(conn.metadata.get("n_zeroed_out_edges", 0)),
            "apl_hemisphere_stats": apl_fb_16.hemi_stats,
        }
        print(f"Biophysical extension: Graded non-spiking APL (gain={args.apl_gain}, tau_apl={args.tau_apl} ms, "
              f"independent L/R, zeroed {bio_ext['spiking_apl_outgoing_zeroed_in_w_csr']} spiking APL edges in W_csr)")

    # =========================================================================
    # STAGE 0 — Pre-Flight Sensory Separability, Endogenous DAN & Bimodal Audit
    # =========================================================================
    print(f"\n--- Stage 0: Pre-Flight Sensory Separability & Endogenous DAN Audit ({args.probe_ms:.0f} ms) ---")
    audit, odor_hz, aborted = run_stage0_audit(
        conn.W_csr, conn.n_neurons, ensembles, kc_idx, pam_dom_idx, ppl1_dom_idx,
        pam_dan_top40, ppl1_dan_idx, shuf_pam_idx, shuf_ppl1_idx, idx_to_meta,
        lif_params, device, args.seed,
        apl_by_side=apl_by_side,
        apl_fb=apl_fb_s0,
        probe_ms=args.probe_ms,
        dan_norm_hz=args.dan_hz,
        primary_odor_hz=args.odor_hz,
        max_jaccard_gate=args.max_jaccard_gate,
    )
    del apl_fb_s0

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    metrics_path = results_dir / f"{args.out_prefix}_metrics{suffix}.json"
    plot_path = results_dir / f"{args.out_prefix}_mb_cue_reversal{suffix}.png"

    if aborted:
        print("\n[ABORT] Stage 0 Pre-Flight Gate FAILED (active KCs < 50, max Jaccard > 0.70, or MBON pool < 2.0 Hz).")
        metrics_path.write_text(json.dumps({
            "connectome_version": conn.version,
            "nt_sign_repair": conn.metadata.get("nt_sign_repair", {"enabled": False}),
            "cue_ensembles": cue_meta,
            "n_neurons": conn.n_neurons,
            "n_plastic_kc_mbon_edges": n_mb_edges,
            "apl_by_side": apl_by_side,
            "stage0_aborted": True,
            "stage0": audit,
        }, indent=2), encoding="utf-8")
        sys.exit(0)

    sel0 = audit["selected"]
    print(f"[OK] Stage 0 selected odor drive = {odor_hz:.0f} Hz | max J={sel0['max_jaccard']:.3f} (gate <= {args.max_jaccard_gate:.2f})")
    v_pre = sel0["v_pre"]
    v_pre_shuf = sel0["v_pre_shuf"]

    # Phasic DAN baseline calibration from Stage 0 (US=0 max across A/B/C + 0.05 margin)
    d_pam_base = float(min(0.90, max(sel0["d_pam_raw"][c] for c in ("odor_a", "odor_b", "odor_c")) + 0.05))
    d_ppl1_base = float(min(0.90, max(sel0["d_ppl1_raw"][c] for c in ("odor_a", "odor_b", "odor_c")) + 0.05))
    print(f"Phasic DAN baselines (Stage 0 max+0.05): d_pam_base={d_pam_base:.4f}, d_ppl1_base={d_ppl1_base:.4f}")

    # Split connectome on exact KC->MBON mask
    W_frozen_csr, plastic_edges = split_connectome(conn, plastic_mask, batch_size=16, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, plastic_edges, conn.n_neurons, batch_size=16, device=device)
    print(f"Split equivalence check PASSED: max_abs_diff = {max_diff:.3e} mV")
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(conn.n_neurons, batch_size=16, W_csr=W_frozen_csr, params=lif_params, plastic_edges=plastic_edges, device=device, seed=args.seed)
    mb_params = MBPlasticityParams(
        dt=lif_params.dt,
        tau_e=args.tau_e,
        eta=args.eta,
        beta_rec=args.beta_rec,
        bound_mult=args.bound_mult,
        w_syn=args.w_syn,
        dan_norm_hz=args.dan_hz,
        tau_fast=args.tau_fast,
        tau_pred=args.tau_pred,
        pe_thresh=args.pe_thresh,
        k_pe=args.k_pe,
        shuffle_seed=args.seed,
        d_pam_base=d_pam_base,
        d_ppl1_base=d_ppl1_base,
    )
    mb_plast = MBKeyedPlasticity(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        pam_dan_idx=pam_dan_top40,
        ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx,
        mbon_pam_dom_idx=pam_dom_idx,
        mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=mb_params,
    )
    shuf_pam_t = mb_plast.mbon_pam_shuf_t
    shuf_ppl1_t = mb_plast.mbon_ppl1_shuf_t
    print(f"Eligibility tau_e={args.tau_e:.1f} ms | ITI={args.iti_ms:.1f} ms (bleed={np.exp(-args.iti_ms/args.tau_e):.4f})")
    # Apply per-MBON soft norm homeostasis to all plastic arms (lanes 2..15)
    homeo = HomeostaticBank(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        lane_modes=["none", "none"] + ["norm"] * 14,
        params=HomeostasisParams(dt=lif_params.dt, alpha_norm=args.alpha_norm, homeo_interval_ms=10.0),
    )
    print(f"Oscillatory duty cycle d_osc={mb_plast.d_osc:.4f} | eta_arm6={args.eta/mb_plast.d_osc:.5f}")

    pam_dom_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_dom_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    all_poi_train = sorted(set(ensembles["odor_a"] + ensembles["odor_b"] + ensembles["odor_c"] + bg_alpn + pam_dan_top40 + ppl1_dan_idx))
    pos = {i: p for p, i in enumerate(all_poi_train)}

    def _make_trial_probs(odor_key: str | None, c0_reinf: str | None) -> tuple[torch.Tensor, torch.Tensor]:
        rates = torch.zeros((len(all_poi_train), 16), dtype=torch.float32, device=device)
        if odor_key is not None:
            for i in ensembles[odor_key]:
                rates[pos[i], :] = odor_hz
        if c0_reinf is not None:
            c1_reinf = "ppl1" if c0_reinf == "pam" else "pam"
            for b in range(16):
                r_type = c1_reinf if (b % 2 == 1) else c0_reinf
                d_list = pam_dan_top40 if r_type == "pam" else ppl1_dan_idx
                for i in d_list:
                    rates[pos[i], b] = args.dan_hz
        return sim.configure_poisson_inputs(all_poi_train, rates, zero_refractory_on_active=True)

    # Pre-configure trial schedules (exact mirror twins: Clone 0 even, Clone 1 odd)
    p_A_pam = _make_trial_probs("odor_a", "pam")
    p_B_ppl1 = _make_trial_probs("odor_b", "ppl1")
    p_A_ppl1 = _make_trial_probs("odor_a", "ppl1")
    p_B_pam = _make_trial_probs("odor_b", "pam")
    p_rest = _make_trial_probs(None, None)

    wash_rates = torch.zeros((len(all_poi_train), 16), dtype=torch.float32, device=device)
    for i in ensembles["odor_c"]:
        wash_rates[pos[i], :] = odor_hz
    for i in bg_alpn:
        wash_rates[pos[i], :] = args.wash_noise_hz
    p_wash = sim.configure_poisson_inputs(all_poi_train, wash_rates, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    gate_sum = torch.zeros(16, dtype=torch.float32, device=device)
    gate_cnt = 0
    dan_pam_b1_eff_max = 0.0
    dan_ppl1_b1_eff_max = 0.0
    dan_pam_b1_raw_max = 0.0
    dan_ppl1_b1_raw_max = 0.0
    dan_pam_b2_eff_sum = 0.0
    dan_ppl1_b2_eff_sum = 0.0
    dan_pam_b2_raw_sum = 0.0
    dan_ppl1_b2_raw_sum = 0.0
    b2_steps = 0

    def _run_block(schedule: list[tuple[tuple[torch.Tensor, torch.Tensor], float]], desc: str, is_b2: bool = False) -> None:
        nonlocal gate_cnt, dan_pam_b1_eff_max, dan_ppl1_b1_eff_max, dan_pam_b1_raw_max, dan_ppl1_b1_raw_max
        nonlocal dan_pam_b2_eff_sum, dan_ppl1_b2_eff_sum, dan_pam_b2_raw_sum, dan_ppl1_b2_raw_sum, b2_steps
        sim.reset_state()
        if apl_fb_16 is not None:
            apl_fb_16.reset()
        mb_plast.reset_traces()
        total_s = sum(int(round(ms / lif_params.dt)) for _, ms in schedule)
        step_g = 0
        with tqdm(total=total_s, desc=desc, unit="step", leave=False) as pbar:
            for (pi, pp), dur_ms in schedule:
                n_s = int(round(dur_ms / lif_params.dt))
                for _ in range(n_s):
                    step_g += 1
                    t_ms = step_g * lif_params.dt
                    if apl_fb_16 is not None:
                        apl_fb_16.inject_into_g(sim.g)
                    spk = sim.step(pi, pp)
                    if apl_fb_16 is not None:
                        apl_fb_16.update(spk)
                    g_m, dp_eff, dl_eff, dp_raw, dl_raw = mb_plast.update(spk, t_ms=t_ms)
                    homeo.apply(step_g)
                    gate_sum.add_(g_m)
                    gate_cnt += 1
                    if is_b2:
                        dan_pam_b2_eff_sum += float(dp_eff.mean().item())
                        dan_ppl1_b2_eff_sum += float(dl_eff.mean().item())
                        dan_pam_b2_raw_sum += float(dp_raw.mean().item())
                        dan_ppl1_b2_raw_sum += float(dl_raw.mean().item())
                        b2_steps += 1
                    else:
                        dan_pam_b1_eff_max = max(dan_pam_b1_eff_max, float(dp_eff.max().item()))
                        dan_ppl1_b1_eff_max = max(dan_ppl1_b1_eff_max, float(dl_eff.max().item()))
                        dan_pam_b1_raw_max = max(dan_pam_b1_raw_max, float(dp_raw.max().item()))
                        dan_ppl1_b1_raw_max = max(dan_ppl1_b1_raw_max, float(dl_raw.max().item()))
                pbar.update(n_s)

    # BLOCK 1 — Acquisition (n_cycles x 2 trials x (400 ms + ITI))
    b1_sched = [(p_A_pam, 400.0), (p_rest, args.iti_ms), (p_B_ppl1, 400.0), (p_rest, args.iti_ms)] * args.n_cycles
    _run_block(b1_sched, "Block 1 Acquisition")
    st_p1 = mb_plast.stats()
    probe1 = run_frozen_probe(sim, ensembles, odor_hz, pam_dom_t, ppl1_dom_t, shuf_pam_t, shuf_ppl1_t, args.probe_ms, args.seed + 100, "P1", apl_fb=apl_fb_16)
    sc1 = _score_probe(probe1, v_pre, reversed_phase=False, key="valence")
    sc1_own = _score_probe(probe1, v_pre_shuf, reversed_phase=False, key="valence_shuf")

    # BLOCK 2 — Neutral Identity-Persistence Wash (2,000 ms)
    _run_block([(p_wash, 2000.0)], "Block 2 Neutral Wash", is_b2=True)
    st_p2 = mb_plast.stats()
    probe2 = run_frozen_probe(sim, ensembles, odor_hz, pam_dom_t, ppl1_dom_t, shuf_pam_t, shuf_ppl1_t, args.probe_ms, args.seed + 200, "P2", apl_fb=apl_fb_16)
    sc2 = _score_probe(probe2, v_pre, reversed_phase=False, key="valence")
    sc2_own = _score_probe(probe2, v_pre_shuf, reversed_phase=False, key="valence_shuf")

    # BLOCK 3 — Cue Reversal (n_cycles x 2 trials x (400 ms + ITI), flipped contingencies)
    b3_sched = [(p_A_ppl1, 400.0), (p_rest, args.iti_ms), (p_B_pam, 400.0), (p_rest, args.iti_ms)] * args.n_cycles
    _run_block(b3_sched, "Block 3 Reversal")
    st_p3 = mb_plast.stats()
    probe3 = run_frozen_probe(sim, ensembles, odor_hz, pam_dom_t, ppl1_dom_t, shuf_pam_t, shuf_ppl1_t, args.probe_ms, args.seed + 300, "P3", apl_fb=apl_fb_16)
    sc3 = _score_probe(probe3, v_pre, reversed_phase=True, key="valence")
    sc3_own = _score_probe(probe3, v_pre_shuf, reversed_phase=True, key="valence_shuf")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    g_tot = (gate_sum / max(gate_cnt, 1)).cpu().tolist()

    # Build per-arm summary table (both twin-averaged and per-twin values stored!)
    print(f"\nLive DAN check (RAW): B1/B3 peak D_pam={dan_pam_b1_raw_max:.3f}, D_ppl1={dan_ppl1_b1_raw_max:.3f} | "
          f"B2 wash mean D_pam={dan_pam_b2_raw_sum/max(b2_steps,1):.4f}, D_ppl1={dan_ppl1_b2_raw_sum/max(b2_steps,1):.4f}")
    print(f"Live DAN check (EFF): B1/B3 peak D_pam={dan_pam_b1_eff_max:.3f}, D_ppl1={dan_ppl1_b1_eff_max:.3f} | "
          f"B2 wash mean D_pam={dan_pam_b2_eff_sum/max(b2_steps,1):.4f}, D_ppl1={dan_ppl1_b2_eff_sum/max(b2_steps,1):.4f}")
    print(f"Wall={wall_sec:.1f} s | Peak VRAM={peak_bytes/(1024**2):.1f} MB ({peak_bytes/(1024**3):.3f} GB)")
    print(f"\n{'Arm':>19} | {'AcqP1':>6} {'RetP2':>6} {'Ret%':>5} {'RevP3':>6} | {'|dC|P2':>6} {'|dC|P3':>6} | "
          f"{'Drift':>6} {'Max|w|':>6} {'G_Tot':>5} | {'TwD1':>6} {'TwD2':>6} {'TwD3':>6}")
    print("-" * 124)

    arm_summaries: list[dict[str, Any]] = []
    for ai, name in enumerate(ARM_NAMES):
        b0, b1 = 2 * ai, 2 * ai + 1
        acq_m = 0.5 * (sc1["score"][b0] + sc1["score"][b1])
        ret_m = 0.5 * (sc2["score"][b0] + sc2["score"][b1])
        rev_m = 0.5 * (sc3["score"][b0] + sc3["score"][b1])
        ret_ratio = (ret_m / acq_m) if abs(acq_m) > 1e-6 else 0.0
        dc_p2 = 0.5 * (abs(sc2["dVal_C"][b0]) + abs(sc2["dVal_C"][b1]))
        dc_p3 = 0.5 * (abs(sc3["dVal_C"][b0]) + abs(sc3["dVal_C"][b1]))
        drift_m = 0.5 * (st_p3["rel_l2_drift"][b0] + st_p3["rel_l2_drift"][b1])
        maxw_m = max(st_p3["max_abs_w"][b0], st_p3["max_abs_w"][b1])
        gtot_m = 0.5 * (g_tot[b0] + g_tot[b1])

        rec = {
            "arm": name,
            "lanes": [b0, b1],
            "acq_score_twins": [sc1["score"][b0], sc1["score"][b1]],
            "acq_score_mean": acq_m,
            "retained_score_twins": [sc2["score"][b0], sc2["score"][b1]],
            "retained_score_mean": ret_m,
            "retention_ratio": ret_ratio,
            "rev_score_twins": [sc3["score"][b0], sc3["score"][b1]],
            "rev_score_mean": rev_m,
            "dval_c_p2_twins": [sc2["dVal_C"][b0], sc2["dVal_C"][b1]],
            "abs_dval_c_p2_mean": dc_p2,
            "dval_c_p3_twins": [sc3["dVal_C"][b0], sc3["dVal_C"][b1]],
            "abs_dval_c_p3_mean": dc_p3,
            "drift_p3_mean": drift_m,
            "max_abs_w_p3": maxw_m,
            "mean_gate_total": gtot_m,
            "twin_cos_dist_p1": st_p1["twin_cos_dist"][ai],
            "twin_cos_dist_p2": st_p2["twin_cos_dist"][ai],
            "twin_cos_dist_p3": st_p3["twin_cos_dist"][ai],
            "dval_a_p1": [sc1["dVal_A"][b0], sc1["dVal_A"][b1]],
            "dval_b_p1": [sc1["dVal_B"][b0], sc1["dVal_B"][b1]],
            "dval_c_p1": [sc1["dVal_C"][b0], sc1["dVal_C"][b1]],
            "dval_a_p2": [sc2["dVal_A"][b0], sc2["dVal_A"][b1]],
            "dval_b_p2": [sc2["dVal_B"][b0], sc2["dVal_B"][b1]],
            "dval_a_p3": [sc3["dVal_A"][b0], sc3["dVal_A"][b1]],
            "dval_b_p3": [sc3["dVal_B"][b0], sc3["dVal_B"][b1]],
        }
        if name == "shuffled_locks":
            acq_own = 0.5 * (sc1_own["score"][b0] + sc1_own["score"][b1])
            ret_own = 0.5 * (sc2_own["score"][b0] + sc2_own["score"][b1])
            rev_own = 0.5 * (sc3_own["score"][b0] + sc3_own["score"][b1])
            rec.update({
                "acq_score_own_twins": [sc1_own["score"][b0], sc1_own["score"][b1]],
                "acq_score_own_mean": acq_own,
                "retained_score_own_twins": [sc2_own["score"][b0], sc2_own["score"][b1]],
                "retained_score_own_mean": ret_own,
                "rev_score_own_twins": [sc3_own["score"][b0], sc3_own["score"][b1]],
                "rev_score_own_mean": rev_own,
                "dval_c_p2_own_mean": 0.5 * (abs(sc2_own["dVal_C"][b0]) + abs(sc2_own["dVal_C"][b1])),
                "dval_c_p3_own_mean": 0.5 * (abs(sc3_own["dVal_C"][b0]) + abs(sc3_own["dVal_C"][b1])),
                "dval_a_p1_own": [sc1_own["dVal_A"][b0], sc1_own["dVal_A"][b1]],
                "dval_b_p1_own": [sc1_own["dVal_B"][b0], sc1_own["dVal_B"][b1]],
                "dval_a_p3_own": [sc3_own["dVal_A"][b0], sc3_own["dVal_A"][b1]],
                "dval_b_p3_own": [sc3_own["dVal_B"][b0], sc3_own["dVal_B"][b1]],
            })
        arm_summaries.append(rec)
        print(
            f"{name:>19s} | {acq_m:+6.3f} {ret_m:+6.3f} {ret_ratio*100:4.0f}% {rev_m:+6.3f} | "
            f"{dc_p2:6.3f} {dc_p3:6.3f} | {drift_m:6.3f} {maxw_m:6.1f} {gtot_m:5.3f} | "
            f"{rec['twin_cos_dist_p1']:6.4f} {rec['twin_cos_dist_p2']:6.4f} {rec['twin_cos_dist_p3']:6.4f}"
        )
        if name == "shuffled_locks":
            print(
                f"{'  └─(V_own axis)':>19s} | {rec['acq_score_own_mean']:+6.3f} {rec['retained_score_own_mean']:+6.3f} "
                f"{(rec['retained_score_own_mean']/rec['acq_score_own_mean']*100 if abs(rec['acq_score_own_mean'])>1e-6 else 0):4.0f}% "
                f"{rec['rev_score_own_mean']:+6.3f} | {rec['dval_c_p2_own_mean']:6.3f} {rec['dval_c_p3_own_mean']:6.3f} |"
            )

    by_arm = {r["arm"]: r for r in arm_summaries}
    ctrl = by_arm["frozen_ctrl"]
    glob = by_arm["unkeyed_global"]
    g_stage0 = bool(audit["gate_active_kc_ge_50"] and audit["gate_max_jaccard_ok"] and audit["gate_mbon_base_ge_2hz"])
    g_ctrl = bool(abs(ctrl["acq_score_mean"]) < 0.03 and abs(ctrl["rev_score_mean"]) < 0.03 and ctrl["drift_p3_mean"] == 0.0)

    arm_gates: dict[str, dict[str, bool]] = {}
    for name in ARM_NAMES[1:]:
        r = by_arm[name]
        g_acq = bool(min(r["acq_score_twins"]) >= 0.15 and r["acq_score_mean"] > glob["acq_score_mean"] if name != "unkeyed_global" else min(r["acq_score_twins"]) >= 0.15)
        g_pers = bool(r["retention_ratio"] >= 0.70 and r["twin_cos_dist_p2"] > 0.005 and r["abs_dval_c_p2_mean"] <= 0.08)
        g_rev = bool(min(r["rev_score_twins"]) >= 0.15 and r["abs_dval_c_p3_mean"] <= 0.10 and r["max_abs_w_p3"] < 500.0)
        arm_gates[name] = {
            "stage0": g_stage0,
            "control": g_ctrl,
            "acquisition": g_acq,
            "persistence_anchor": g_pers,
            "reversal": g_rev,
            "pass_all": bool(g_stage0 and g_ctrl and g_acq and g_pers and g_rev),
        }

    # 4 Comparative Theory Diagnostics
    diagnostics = {
        "homeostasis_only_reversal": {
            "compare": "keyed_ltd_norm vs keyed_bidir_nogate",
            "ltd_norm_rev": by_arm["keyed_ltd_norm"]["rev_score_mean"],
            "bidir_nogate_rev": by_arm["keyed_bidir_nogate"]["rev_score_mean"],
            "delta_rev": by_arm["keyed_bidir_nogate"]["rev_score_mean"] - by_arm["keyed_ltd_norm"]["rev_score_mean"],
        },
        "reversal_rigidity_trap": {
            "compare": "keyed_local_pe vs keyed_valence_pe",
            "local_pe_rev": by_arm["keyed_local_pe"]["rev_score_mean"],
            "valence_pe_rev": by_arm["keyed_valence_pe"]["rev_score_mean"],
            "delta_rev": by_arm["keyed_valence_pe"]["rev_score_mean"] - by_arm["keyed_local_pe"]["rev_score_mean"],
        },
        "layer3_rhythmic_pulse_value": {
            "compare": "keyed_valence_pe vs keyed_pulsed_norm",
            "val_pe_rev": by_arm["keyed_valence_pe"]["rev_score_mean"],
            "val_pe_drift": by_arm["keyed_valence_pe"]["drift_p3_mean"],
            "pulsed_rev": by_arm["keyed_pulsed_norm"]["rev_score_mean"],
            "pulsed_drift": by_arm["keyed_pulsed_norm"]["drift_p3_mean"],
            "delta_rev": by_arm["keyed_pulsed_norm"]["rev_score_mean"] - by_arm["keyed_valence_pe"]["rev_score_mean"],
        },
        "anatomical_specificity": {
            "compare": "keyed_valence_pe (V_real) vs shuffled_locks (V_real & V_own)",
            "real_locks_acq": by_arm["keyed_valence_pe"]["acq_score_mean"],
            "real_locks_rev": by_arm["keyed_valence_pe"]["rev_score_mean"],
            "shuffled_acq_v_real": by_arm["shuffled_locks"]["acq_score_mean"],
            "shuffled_rev_v_real": by_arm["shuffled_locks"]["rev_score_mean"],
            "shuffled_acq_v_own": by_arm["shuffled_locks"]["acq_score_own_mean"],
            "shuffled_rev_v_own": by_arm["shuffled_locks"]["rev_score_own_mean"],
            "delta_rev_vs_v_real": by_arm["keyed_valence_pe"]["rev_score_mean"] - by_arm["shuffled_locks"]["rev_score_mean"],
            "delta_rev_vs_v_own": by_arm["keyed_valence_pe"]["rev_score_mean"] - by_arm["shuffled_locks"]["rev_score_own_mean"],
        },
    }

    print(f"\n--- {phase_label} Pass Gates ---")
    print(f"  Stage 0 Separability (max J<={args.max_jaccard_gate:.2f}): {'PASS' if g_stage0 else 'FAIL'} | Control Integrity: {'PASS' if g_ctrl else 'FAIL'}")
    for name, gv in arm_gates.items():
        print(f"  {name:>19s}: Acq={'P' if gv['acquisition'] else 'F'} | Pers={'P' if gv['persistence_anchor'] else 'F'} | "
              f"Rev={'P' if gv['reversal'] else 'F'} -> {'PASS' if gv['pass_all'] else 'FAIL'}")

    print("\n--- 4 Comparative Theory Diagnostics ---")
    for dk, dv in diagnostics.items():
        print(f"  [{dk}] {dv['compare']}: {dv}")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": conn.version,
        "nt_sign_repair": conn.metadata.get("nt_sign_repair", {"enabled": False}),
        "cue_ensembles": cue_meta,
        "biophysical_extension": bio_ext,
        "static_bimodal_anatomy": {k: v for k, v in mb.get("static_bimodal_anatomy", {}).items() if not k.endswith("_indices")},
        "n_neurons": conn.n_neurons,
        "n_plastic_kc_mbon_edges": n_mb_edges,
        "split_max_abs_diff_mV": max_diff,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "wall_sec": float(wall_sec),
        "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
        "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        "d_osc": mb_plast.d_osc,
        "dan_baselines": {"d_pam_base": d_pam_base, "d_ppl1_base": d_ppl1_base},
        "dan_telemetry": {
            "b1_b3_peak_d_pam_raw": dan_pam_b1_raw_max,
            "b1_b3_peak_d_ppl1_raw": dan_ppl1_b1_raw_max,
            "b1_b3_peak_d_pam_eff": dan_pam_b1_eff_max,
            "b1_b3_peak_d_ppl1_eff": dan_ppl1_b1_eff_max,
            "b2_wash_mean_d_pam_raw": dan_pam_b2_raw_sum / max(b2_steps, 1),
            "b2_wash_mean_d_ppl1_raw": dan_ppl1_b2_raw_sum / max(b2_steps, 1),
            "b2_wash_mean_d_pam_eff": dan_pam_b2_eff_sum / max(b2_steps, 1),
            "b2_wash_mean_d_ppl1_eff": dan_ppl1_b2_eff_sum / max(b2_steps, 1),
        },
        "params": vars(args),
        "stage0_aborted": False,
        "stage0": audit,
        "arm_summaries": arm_summaries,
        "gates": {"stage0": g_stage0, "control": g_ctrl, "by_arm": arm_gates},
        "pass_gate": bool(any(v["pass_all"] for k, v in arm_gates.items() if k in ("keyed_valence_pe", "keyed_pulsed_norm"))),
        "diagnostics": diagnostics,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(audit, arm_summaries, plot_path, version_label=conn.version, n_mb_edges=n_mb_edges, phase_label=phase_label)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
