"""Phase 3.1 (v3.1): 3-Arm Cross-Modal Binding (H0 vs. H0b vs. H1) on FlyWire v783.

Tests whether Layer 3 nested theta/gamma rhythmic pulsing (6/40 Hz) improves
cross-modal olfactory + visual associative binding, zero-shot unimodal transfer,
and incongruent cue resolution over unpulsed coincident gating (H0b) and
negative/temporal controls (H0) on the repaired FlyWire v783 connectome.

8-Arm x 2-Twin (B=16) Matrix:
  Lanes  0/ 1: frozen_ctrl          (frozen baseline, eta=0)
  Lanes  2/ 3: H0_unkeyed_global    (unkeyed scalar global wash, coincident)
  Lanes  4/ 5: H0_async_temporal    (keyed_pulsed_norm, Light shifted 650 ms earlier!)
  Lanes  6/ 7: H0b_coinc_nogate     (keyed_bidir_nogate, coincident)
  Lanes  8/ 9: H0b_coinc_local_pe   (keyed_local_pe, coincident)
  Lanes 10/11: H0b_coinc_val_pe     (keyed_valence_pe, coincident -- primary H0b)
  Lanes 12/13: H1_pulsed_inphase    (keyed_pulsed_norm, coincident -- primary H1)
  Lanes 14/15: H1_pulsed_antiphase  (keyed_pulsed_norm, Light ONLY during W_osc==0 troughs)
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

from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.gating import oscillatory_window
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import GradedAPLFeedback, MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

V31_ARM_NAMES = [
    "frozen_ctrl",
    "H0_unkeyed_global",
    "H0_async_temporal",
    "H0b_coinc_nogate",
    "H0b_coinc_local_pe",
    "H0b_coinc_val_pe",
    "H1_pulsed_inphase",
    "H1_pulsed_antiphase",
]

V31_LANE_POLICIES = [
    "frozen", "frozen",
    "unkeyed_global", "unkeyed_global",
    "keyed_pulsed_norm", "keyed_pulsed_norm",
    "keyed_bidir_nogate", "keyed_bidir_nogate",
    "keyed_local_pe", "keyed_local_pe",
    "keyed_valence_pe", "keyed_valence_pe",
    "keyed_pulsed_norm", "keyed_pulsed_norm",
    "keyed_pulsed_norm", "keyed_pulsed_norm",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3.1 (v3.1): Cross-Modal Binding H0 vs H0b vs H1")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--eta", type=float, default=4.5e-2)
    ap.add_argument("--tau-e", type=float, default=80.0)
    ap.add_argument("--n-cycles", type=int, default=3)
    ap.add_argument("--odor-hz", type=float, default=150.0)
    ap.add_argument("--vis-hz", type=float, default=200.0)
    ap.add_argument("--dan-hz", type=float, default=150.0)
    ap.add_argument("--wash-alpn-hz", type=float, default=5.0)
    ap.add_argument("--wash-vpn-hz", type=float, default=20.0)
    ap.add_argument("--beta-rec", type=float, default=0.6)
    ap.add_argument("--bound-mult", type=float, default=2.5)
    ap.add_argument("--alpha-norm", type=float, default=0.5)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--stage0-ms", type=float, default=1000.0)
    ap.add_argument("--probe-ms", type=float, default=800.0)
    ap.add_argument("--max-jaccard-gate", type=float, default=0.25)
    ap.add_argument("--tau-fast", type=float, default=150.0)
    ap.add_argument("--tau-pred", type=float, default=600.0)
    ap.add_argument("--pe-thresh", type=float, default=0.55)
    ap.add_argument("--k-pe", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="v783")
    return ap.parse_args()


def _select_top_pam_dans(mb_meta: dict[str, Any], con_path: Path, k: int = 40) -> list[int]:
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
def run_stage0_cross_modal(
    W_csr: torch.Tensor,
    n_neurons: int,
    cues: dict[str, list[tuple[int, float]]],
    kc_idx: list[int],
    pam_dom_idx: list[int],
    ppl1_dom_idx: list[int],
    pam_dan_idx: list[int],
    ppl1_dan_idx: list[int],
    params: LIFParams,
    device: torch.device,
    seed: int,
    apl_fb: GradedAPLFeedback,
    probe_ms: float = 1000.0,
    dan_norm_hz: float = 150.0,
    max_jaccard_gate: float = 0.25,
) -> tuple[dict[str, Any], bool]:
    cue_names = [
        "odor_a", "odor_b", "odor_c",
        "light_v1", "light_v2",
        "comp_av1", "comp_bv2",
        "incong_av2", "incong_bv1",
    ]
    B = len(cue_names)
    all_poi = sorted(set(idx for cn in cue_names for idx, _ in cues[cn]))
    pos = {idx: p for p, idx in enumerate(all_poi)}
    rates = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    for b, cn in enumerate(cue_names):
        for idx, hz in cues[cn]:
            rates[pos[idx], b] = hz

    sim = LIFSimulator(n_neurons=n_neurons, batch_size=B, W_csr=W_csr, params=params, device=device, seed=seed)
    apl_fb.reset()
    p_idx, p_probs = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)

    kc_t = torch.tensor(kc_idx, dtype=torch.int64, device=device)
    pam_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    pam_dan_t = torch.tensor(pam_dan_idx, dtype=torch.int64, device=device)
    ppl1_dan_t = torch.tensor(ppl1_dan_idx, dtype=torch.int64, device=device)

    kc_spk = torch.zeros((len(kc_idx), B), dtype=torch.float32, device=device)
    pam_spk = torch.zeros((len(pam_dom_idx), B), dtype=torch.float32, device=device)
    ppl1_spk = torch.zeros((len(ppl1_dom_idx), B), dtype=torch.float32, device=device)
    pam_d_spk = torch.zeros((len(pam_dan_idx), B), dtype=torch.float32, device=device)
    ppl1_d_spk = torch.zeros((len(ppl1_dan_idx), B), dtype=torch.float32, device=device)

    n_steps = int(round(probe_ms / params.dt))
    t_sec = probe_ms / 1000.0
    for _ in range(n_steps):
        apl_fb.inject_into_g(sim.g)
        spk = sim.step(p_idx, p_probs)
        apl_fb.update(spk)
        sf = spk.to(torch.float32)
        kc_spk.add_(sf.index_select(0, kc_t))
        pam_spk.add_(sf.index_select(0, pam_t))
        ppl1_spk.add_(sf.index_select(0, ppl1_t))
        pam_d_spk.add_(sf.index_select(0, pam_dan_t))
        ppl1_d_spk.add_(sf.index_select(0, ppl1_dan_t))

    kc_r = (kc_spk / t_sec).cpu().numpy()
    pam_r = (pam_spk / t_sec).cpu().numpy()
    ppl1_r = (ppl1_spk / t_sec).cpu().numpy()
    pam_d_r = (pam_d_spk / t_sec).cpu().numpy()
    ppl1_d_r = (ppl1_d_spk / t_sec).cpu().numpy()

    sets: dict[str, set[int]] = {}
    per_cue: dict[str, dict[str, Any]] = {}
    v_pre: dict[str, float] = {}
    for b, cn in enumerate(cue_names):
        act = set(np.flatnonzero(kc_r[:, b] >= 2.0).tolist())
        sets[cn] = act
        rp = float(pam_r[:, b].mean())
        rl = float(ppl1_r[:, b].mean())
        dp_hz = float(pam_d_r[:, b].mean())
        dl_hz = float(ppl1_d_r[:, b].mean())
        vp = float((rl - rp) / (rl + rp + 1.0))
        v_pre[cn] = vp
        per_cue[cn] = {
            "active_kcs": len(act),
            "r_pam_hz": rp,
            "r_ppl1_hz": rl,
            "active_pam_mbons_ge2hz": int((pam_r[:, b] >= 2.0).sum()),
            "active_ppl1_mbons_ge2hz": int((ppl1_r[:, b] >= 2.0).sum()),
            "v_pre": vp,
            "r_pam_dan_hz": dp_hz,
            "r_ppl1_dan_hz": dl_hz,
            "d_pam_raw": float(min(1.0, dp_hz / max(dan_norm_hz, 1.0))),
            "d_ppl1_raw": float(min(1.0, dl_hz / max(dan_norm_hz, 1.0))),
        }
        print(
            f"  [Stage 0] {cn:10s} | KC={len(act):3d} | R_pam={rp:5.2f} ({per_cue[cn]['active_pam_mbons_ge2hz']:2d}/38) | "
            f"R_ppl1={rl:5.2f} ({per_cue[cn]['active_ppl1_mbons_ge2hz']:2d}/53) | V_pre={vp:+.3f} | "
            f"DAN(PAM/PPL1)={dp_hz:4.2f}/{dl_hz:5.2f} Hz"
        )

    def _jacc(a: str, b: str) -> float:
        u = len(sets[a] | sets[b])
        return float(len(sets[a] & sets[b]) / u) if u else 0.0

    jaccards = {
        "odor_ab": _jacc("odor_a", "odor_b"),
        "odor_ac": _jacc("odor_a", "odor_c"),
        "odor_bc": _jacc("odor_b", "odor_c"),
        "vis_v1v2": _jacc("light_v1", "light_v2"),
        "comp_av1_bv2": _jacc("comp_av1", "comp_bv2"),
        "odor_a_v1": _jacc("odor_a", "light_v1"),
        "odor_b_v2": _jacc("odor_b", "light_v2"),
    }
    max_j = float(max(jaccards.values()))

    em_av1 = len(sets["comp_av1"] - (sets["odor_a"] | sets["light_v1"]))
    em_bv2 = len(sets["comp_bv2"] - (sets["odor_b"] | sets["light_v2"]))
    coinc = {
        "comp_av1_emergent_kcs": int(em_av1),
        "comp_av1_retained_a": int(len(sets["odor_a"] & sets["comp_av1"])),
        "comp_av1_retained_v1": int(len(sets["light_v1"] & sets["comp_av1"])),
        "comp_bv2_emergent_kcs": int(em_bv2),
        "comp_bv2_retained_b": int(len(sets["odor_b"] & sets["comp_bv2"])),
        "comp_bv2_retained_v2": int(len(sets["light_v2"] & sets["comp_bv2"])),
    }
    print(f"  Jaccards: { {k: round(v, 3) for k, v in jaccards.items()} } (max={max_j:.3f}, gate<={max_jaccard_gate:.2f})")
    print(f"  Emergent coincidence KCs: A+V1={em_av1} (ret A={coinc['comp_av1_retained_a']}/{per_cue['odor_a']['active_kcs']}, "
          f"V1={coinc['comp_av1_retained_v1']}/{per_cue['light_v1']['active_kcs']}) | "
          f"B+V2={em_bv2} (ret B={coinc['comp_bv2_retained_b']}/{per_cue['odor_b']['active_kcs']}, "
          f"V2={coinc['comp_bv2_retained_v2']}/{per_cue['light_v2']['active_kcs']})")

    unimodal = ["odor_a", "odor_b", "odor_c", "light_v1", "light_v2"]
    min_kc = min(per_cue[c]["active_kcs"] for c in unimodal)
    min_mbon = min(min(per_cue[c]["r_pam_hz"], per_cue[c]["r_ppl1_hz"]) for c in unimodal)
    aborted = bool(min_kc < 50 or max_j > max_jaccard_gate or min_mbon < 2.0)

    report = {
        "probe_ms": float(probe_ms),
        "per_cue": per_cue,
        "v_pre": v_pre,
        "jaccards": jaccards,
        "max_jaccard": max_j,
        "coincidence": coinc,
        "min_unimodal_kc": int(min_kc),
        "min_unimodal_mbon_hz": float(min_mbon),
        "gate_kc_ge_50": bool(min_kc >= 50),
        "gate_max_j_ok": bool(max_j <= max_jaccard_gate),
        "gate_mbon_ge_2hz": bool(min_mbon >= 2.0),
        "aborted": aborted,
    }
    return report, aborted


@torch.no_grad()
def run_frozen_probe(
    sim: LIFSimulator,
    cues: dict[str, list[tuple[int, float]]],
    cue_list: list[str],
    pam_dom_t: torch.Tensor,
    ppl1_dom_t: torch.Tensor,
    probe_ms: float,
    seed: int,
    apl_fb: GradedAPLFeedback,
) -> dict[str, dict[str, list[float]]]:
    n_steps = int(round(probe_ms / sim.params.dt))
    t_sec = probe_ms / 1000.0
    n_pam = int(pam_dom_t.numel())
    n_ppl1 = int(ppl1_dom_t.numel())
    out: dict[str, dict[str, list[float]]] = {}

    for ci, cn in enumerate(cue_list):
        sim.reset_state()
        apl_fb.reset()
        sim.rng.manual_seed(seed + 19 * ci)
        entries = cues[cn]
        idx_list = [idx for idx, _ in entries]
        rates = torch.zeros((len(idx_list), 16), dtype=torch.float32, device=sim.device)
        for row_i, (_, hz) in enumerate(entries):
            rates[row_i, :] = hz
        p_idx, p_probs = sim.configure_poisson_inputs(idx_list, rates, zero_refractory_on_active=True)

        pam_cnt = torch.zeros(16, dtype=torch.float32, device=sim.device)
        ppl1_cnt = torch.zeros(16, dtype=torch.float32, device=sim.device)
        for _ in range(n_steps):
            apl_fb.inject_into_g(sim.g)
            spk = sim.step(p_idx, p_probs)
            apl_fb.update(spk)
            sf = spk.to(torch.float32)
            pam_cnt.add_(sf.index_select(0, pam_dom_t).sum(dim=0))
            ppl1_cnt.add_(sf.index_select(0, ppl1_dom_t).sum(dim=0))

        rp = pam_cnt / (n_pam * t_sec)
        rl = ppl1_cnt / (n_ppl1 * t_sec)
        val = (rl - rp) / (rl + rp + 1.0)
        out[cn] = {
            "r_pam": [float(x) for x in rp.cpu().tolist()],
            "r_ppl1": [float(x) for x in rl.cpu().tolist()],
            "valence": [float(x) for x in val.cpu().tolist()],
        }
    return out


def _pair_score(
    probe: dict[str, dict[str, list[float]]],
    v_pre: dict[str, float],
    cue_pos_c0: str,
    cue_neg_c0: str,
    reversed_phase: bool = False,
) -> tuple[list[float], list[float], list[float]]:
    dp = [probe[cue_pos_c0]["valence"][b] - v_pre[cue_pos_c0] for b in range(16)]
    dn = [probe[cue_neg_c0]["valence"][b] - v_pre[cue_neg_c0] for b in range(16)]
    sc: list[float] = []
    for b in range(16):
        is_c1 = (b % 2) == 1
        s = (dn[b] - dp[b]) if is_c1 else (dp[b] - dn[b])
        sc.append(-s if reversed_phase else s)
    return sc, dp, dn


def make_plot(s0: dict[str, Any], arm_summaries: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=140)
    fig.suptitle(
        "Phase 3.1 (v3.1): Cross-Modal Binding — H0 vs. H0b vs. H1 (Repaired FlyWire v783, 62,261 KC→MBON edges)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Stage 0 KCs & Emergent Coincidence Counts
    ax = axes[0, 0]
    cats = ["Odor A", "Odor B", "Odor C", "Light V1", "Light V2", "A+V1", "B+V2", "Em\nA+V1", "Em\nB+V2"]
    pc = s0["per_cue"]
    co = s0["coincidence"]
    vals = [
        pc["odor_a"]["active_kcs"], pc["odor_b"]["active_kcs"], pc["odor_c"]["active_kcs"],
        pc["light_v1"]["active_kcs"], pc["light_v2"]["active_kcs"],
        pc["comp_av1"]["active_kcs"], pc["comp_bv2"]["active_kcs"],
        co["comp_av1_emergent_kcs"], co["comp_bv2_emergent_kcs"],
    ]
    colors = ["#2563eb", "#dc2626", "#6b7280", "#f59e0b", "#d97706", "#7c3aed", "#9333ea", "#059669", "#10b981"]
    bars = ax.bar(cats, vals, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(50, color="#111827", ls="--", lw=1.0, alpha=0.7, label="50 KC floor")
    ax.set_ylabel("Active KCs (>=2 Hz)")
    ax.set_title(f"Stage 0 Cross-Modal Audit (max J={s0['max_jaccard']:.3f})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Compound Acquisition -> Retention -> Reversal
    ax = axes[0, 1]
    xs = np.array([0, 1, 2])
    cmap = plt.get_cmap("tab10")
    for ai, r in enumerate(arm_summaries):
        ys = [r["comp_acq_mean"], r["comp_ret_mean"], r["comp_rev_mean"]]
        ls = "--" if r["arm"].startswith("H0_") or r["arm"] == "H1_pulsed_antiphase" else "-"
        ax.plot(xs, ys, marker="o", ls=ls, lw=2.0, color=cmap(ai % 10), label=r["arm"])
    ax.axhline(0.15, color="#059669", ls="--", lw=1.0, label="+0.15 Pass Gate")
    ax.axhline(0.0, color="#111827", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["P1\n(Acq)", "P2\n(Post-Wash)", "P3\n(Rev)"])
    ax.set_ylabel("Compound Contingency Score (A+V1 vs B+V2)")
    ax.set_title("8-Arm Compound Learning Trajectory")
    ax.legend(fontsize=7.0, ncol=2, loc="best")
    ax.grid(alpha=0.3)

    # Panel C: Zero-Shot Unimodal Olfactory vs Visual Transfer at P1 & P3
    ax = axes[1, 0]
    x = np.arange(len(arm_summaries))
    w = 0.20
    lbls = [r["arm"].replace("H0b_coinc_", "H0b_").replace("H1_pulsed_", "H1_") for r in arm_summaries]
    ax.bar(x - 1.5 * w, [r["olf_acq_mean"] for r in arm_summaries], w, color="#2563eb", label="Olf P1")
    ax.bar(x - 0.5 * w, [r["vis_acq_mean"] for r in arm_summaries], w, color="#f59e0b", label="Vis P1")
    ax.bar(x + 0.5 * w, [r["olf_rev_mean"] for r in arm_summaries], w, color="#1d4ed8", alpha=0.75, hatch="//", label="Olf P3")
    ax.bar(x + 1.5 * w, [r["vis_rev_mean"] for r in arm_summaries], w, color="#d97706", alpha=0.75, hatch="//", label="Vis P3")
    ax.axhline(0.06, color="#059669", ls="--", lw=0.9, label="+0.06 Vis Gate")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.2, rotation=24, ha="right")
    ax.set_ylabel("Zero-Shot Unimodal Score")
    ax.set_title("Zero-Shot Olfactory vs. Visual Transfer (P1 & P3)")
    ax.legend(fontsize=7.2, ncol=3, loc="best")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Incongruent Resolution & Neutral Odor C Drift
    ax = axes[1, 1]
    ax.bar(x - w, [r["incong_p1_mean"] for r in arm_summaries], w, color="#7c3aed", label="Incong P1 (+Odor/-Vis)")
    ax.bar(x, [r["incong_p3_mean"] for r in arm_summaries], w, color="#a855f7", label="Incong P3 (+Odor/-Vis)")
    ax.bar(x + w, [r["abs_dval_c_p2_mean"] for r in arm_summaries], w, color="#64748b", label="|dVal_C| P2")
    ax.axhline(0.08, color="#dc2626", ls="--", lw=0.9, label="0.08 |dC| Limit")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.2, rotation=24, ha="right")
    ax.set_ylabel("Score / |dVal_C|")
    ax.set_title("Incongruent Cue Conflict & Neutral Anchor Drift")
    ax.legend(fontsize=7.2, loc="best")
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
        raise RuntimeError("CUDA requested but unavailable.")

    print("=" * 88)
    print("PHASE 3.1 (v3.1): 3-ARM CROSS-MODAL BINDING [H0 vs H0b vs H1, 8 ARMS x 2 TWINS, B=16]")
    print("=" * 88)

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_by_side = mb["apl_by_side"]
    apl_l, apl_r = apl_by_side["apl_left"]["idx"], apl_by_side["apl_right"]["idx"]

    conn = load_flywire_version(
        data_dir, version="783", w_syn=args.w_syn, device=device,
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    con_path = data_dir / conn.metadata["connectivity_file"]
    comp_path = data_dir / conn.metadata["completeness_file"]
    df_comp = pd.read_csv(comp_path, index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    rep_m = conn.metadata["nt_sign_repair"]
    print(f"AL NT-sign repair ENABLED: flipped {rep_m['n_inh_flipped_edges']:,} GABA/Glu edges | muted {rep_m['n_alln_mod_muted_edges']:,} ALLN 5-HT/DA/OA edges")

    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    pam_dan_top40 = _select_top_pam_dans(mb, con_path, k=40)

    # Disjoint glomerulus odor bundles (verified v3.0d) & serpentine-balanced visual VPNs
    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    vpn_ranked = [int(x) for x in mb["mb_afferents"]["vpn_to_kc"]["indices"]]
    glom_to_idxs: dict[str, list[int]] = {}
    for idx in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[idx], "")
        glom_to_idxs.setdefault(ct.split("_")[0] if "_" in ct else ct, []).append(idx)
    odor_a = sorted(set(i for g in ["DL2v", "DC2", "DP1l"] for i in glom_to_idxs.get(g, [])))
    odor_b = sorted(set(i for g in ["DM6", "VL2a", "VA1d"] for i in glom_to_idxs.get(g, [])))
    odor_c = sorted(set(i for g in ["VC5", "DL2d", "VA6"] for i in glom_to_idxs.get(g, [])))
    light_v1 = [vpn_ranked[i] for i in range(60) if (i % 4) in (0, 3)]
    light_v2 = [vpn_ranked[i] for i in range(60) if (i % 4) in (1, 2)]
    used_abc = set(odor_a + odor_b + odor_c)
    bg_alpn = [i for i in alpn_ranked if i not in used_abc]
    bg_vpn = vpn_ranked[60:90]

    print(f"Ensembles: Odor A={len(odor_a)}, B={len(odor_b)}, C={len(odor_c)} (@{args.odor_hz:.0f} Hz) | "
          f"Light V1={len(light_v1)}, V2={len(light_v2)} (@{args.vis_hz:.0f} Hz) | wash bg={len(bg_alpn)} ALPN / {len(bg_vpn)} VPN")

    cues: dict[str, list[tuple[int, float]]] = {
        "odor_a": [(i, args.odor_hz) for i in odor_a],
        "odor_b": [(i, args.odor_hz) for i in odor_b],
        "odor_c": [(i, args.odor_hz) for i in odor_c],
        "light_v1": [(i, args.vis_hz) for i in light_v1],
        "light_v2": [(i, args.vis_hz) for i in light_v2],
        "comp_av1": [(i, args.odor_hz) for i in odor_a] + [(i, args.vis_hz) for i in light_v1],
        "comp_bv2": [(i, args.odor_hz) for i in odor_b] + [(i, args.vis_hz) for i in light_v2],
        "incong_av2": [(i, args.odor_hz) for i in odor_a] + [(i, args.vis_hz) for i in light_v2],
        "incong_bv1": [(i, args.odor_hz) for i in odor_b] + [(i, args.vis_hz) for i in light_v1],
    }

    # Exact repaired counts for hemispheric graded non-spiking APL
    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    edge_nt_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((edge_nt_r == "gaba") | (edge_nt_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif_params = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    apl_s0 = GradedAPLFeedback(conn.n_neurons, 9, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device)

    print(f"\n--- Stage 0: Cross-Modal Pre-Flight Audit ({args.stage0_ms:.0f} ms, B=9) ---")
    s0, aborted = run_stage0_cross_modal(
        conn.W_csr, conn.n_neurons, cues, kc_idx, pam_dom_idx, ppl1_dom_idx,
        pam_dan_top40, ppl1_dan_idx, lif_params, device, args.seed,
        apl_fb=apl_s0, probe_ms=args.stage0_ms, dan_norm_hz=args.dan_hz, max_jaccard_gate=args.max_jaccard_gate,
    )
    del apl_s0

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"exp03_1_metrics_{args.tag}.json"
    plot_path = results_dir / f"exp03_1_cross_modal_binding_{args.tag}.png"

    if aborted:
        print("\n[ABORT] Stage 0 Cross-Modal Gate FAILED.")
        metrics_path.write_text(json.dumps({"stage0_aborted": True, "stage0": s0}, indent=2), encoding="utf-8")
        sys.exit(0)

    v_pre = s0["v_pre"]
    d_pam_base = float(min(0.90, max(v["d_pam_raw"] for v in s0["per_cue"].values()) + 0.05))
    d_ppl1_base = float(min(0.90, max(v["d_ppl1_raw"] for v in s0["per_cue"].values()) + 0.05))
    print(f"Phasic DAN baselines (all-9-cue max+0.05): d_pam_base={d_pam_base:.4f}, d_ppl1_base={d_ppl1_base:.4f}")

    # Split exact KC->MBON plastic mask
    kc_mask_n = np.zeros(conn.n_neurons, dtype=bool)
    mbon_mask_n = np.zeros(conn.n_neurons, dtype=bool)
    kc_mask_n[np.array(kc_idx, dtype=np.int32)] = True
    mbon_mask_n[np.array(mbon_all_idx, dtype=np.int32)] = True
    plastic_mask = kc_mask_n[conn.csr_pre] & mbon_mask_n[conn.csr_post]
    n_mb_edges = int(plastic_mask.sum())
    W_frozen_csr, plastic_edges = split_connectome(conn, plastic_mask, batch_size=16, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_frozen_csr, plastic_edges, conn.n_neurons, batch_size=16, device=device)
    print(f"Plastic KC->MBON edges: {n_mb_edges:,} | Split max_abs_diff = {max_diff:.3e} mV")
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(conn.n_neurons, 16, W_frozen_csr, params=lif_params, plastic_edges=plastic_edges, device=device, seed=args.seed)
    apl_16 = GradedAPLFeedback(conn.n_neurons, 16, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif_params.dt, device=device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=plastic_edges,
        n_neurons=conn.n_neurons,
        pam_dan_idx=pam_dan_top40,
        ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx,
        mbon_pam_dom_idx=pam_dom_idx,
        mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=MBPlasticityParams(
            dt=lif_params.dt, tau_e=args.tau_e, eta=args.eta, beta_rec=args.beta_rec,
            bound_mult=args.bound_mult, w_syn=args.w_syn, dan_norm_hz=args.dan_hz,
            tau_fast=args.tau_fast, tau_pred=args.tau_pred, pe_thresh=args.pe_thresh,
            k_pe=args.k_pe, shuffle_seed=args.seed, d_pam_base=d_pam_base, d_ppl1_base=d_ppl1_base,
        ),
        lane_policy_override=V31_LANE_POLICIES,
    )
    homeo = HomeostaticBank(
        plastic_edges=plastic_edges, n_neurons=conn.n_neurons,
        lane_modes=["none", "none"] + ["norm"] * 14,
        params=HomeostasisParams(dt=lif_params.dt, alpha_norm=args.alpha_norm, homeo_interval_ms=10.0),
    )
    d_osc = mb_plast.d_osc
    antiphase_vis_hz = float(args.vis_hz / max(1.0 - d_osc, 1e-6))
    print(f"d_osc={d_osc:.4f} | eta_pulsed={args.eta/d_osc:.5f} | antiphase_vis_hz (trough-matched)={antiphase_vis_hz:.1f} Hz")

    pam_dom_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_dom_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)

    all_poi_train = sorted(set(odor_a + odor_b + odor_c + light_v1 + light_v2 + bg_alpn + bg_vpn + pam_dan_top40 + ppl1_dan_idx))
    pos = {i: p for p, i in enumerate(all_poi_train)}

    def _make_probs_fn(odor_list: list[int], vis_list: list[int], c0_reinf: str | None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        def _pack(mode: str) -> tuple[torch.Tensor, torch.Tensor]:
            rates = torch.zeros((len(all_poi_train), 16), dtype=torch.float32, device=device)
            if mode == "async_light":
                # Only lanes 4/5 receive Light 650 ms earlier
                for i in vis_list:
                    rates[pos[i], 4:6] = args.vis_hz
            elif mode in ("active_osc_on", "active_osc_off"):
                # Odor + DAN for ALL 16 lanes
                for i in odor_list:
                    rates[pos[i], :] = args.odor_hz
                c1_reinf = "ppl1" if c0_reinf == "pam" else "pam"
                for b in range(16):
                    r_type = c1_reinf if (b % 2 == 1) else c0_reinf
                    d_list = pam_dan_top40 if r_type == "pam" else ppl1_dan_idx
                    for i in d_list:
                        rates[pos[i], b] = args.dan_hz
                # Coincident Light for lanes 0..3 and 6..13
                for i in vis_list:
                    rates[pos[i], 0:4] = args.vis_hz
                    rates[pos[i], 6:14] = args.vis_hz
                # Anti-phase Light for lanes 14/15 ONLY when osc window is OFF (troughs)
                if mode == "active_osc_off":
                    for i in vis_list:
                        rates[pos[i], 14:16] = antiphase_vis_hz
            return sim.configure_poisson_inputs(all_poi_train, rates, zero_refractory_on_active=True)

        return {
            "async_light": _pack("async_light"),
            "active_osc_on": _pack("active_osc_on"),
            "active_osc_off": _pack("active_osc_off"),
            "rest": _pack("rest"),
        }

    t_A1_pam = _make_probs_fn(odor_a, light_v1, "pam")
    t_B2_ppl1 = _make_probs_fn(odor_b, light_v2, "ppl1")
    t_A1_ppl1 = _make_probs_fn(odor_a, light_v1, "ppl1")
    t_B2_pam = _make_probs_fn(odor_b, light_v2, "pam")

    wash_rates = torch.zeros((len(all_poi_train), 16), dtype=torch.float32, device=device)
    for i in odor_c:
        wash_rates[pos[i], :] = args.odor_hz
    for i in bg_alpn:
        wash_rates[pos[i], :] = args.wash_alpn_hz
    for i in bg_vpn:
        wash_rates[pos[i], :] = args.wash_vpn_hz
    p_wash = sim.configure_poisson_inputs(all_poi_train, wash_rates, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    gate_sum = torch.zeros(16, dtype=torch.float32, device=device)
    gate_cnt = 0
    dan_tel = {
        "b1_b3_peak_pam_raw": 0.0, "b1_b3_peak_ppl1_raw": 0.0,
        "b1_b3_peak_pam_eff": 0.0, "b1_b3_peak_ppl1_eff": 0.0,
        "b2_sum_pam_raw": 0.0, "b2_sum_ppl1_raw": 0.0,
        "b2_sum_pam_eff": 0.0, "b2_sum_ppl1_eff": 0.0, "b2_steps": 0,
    }

    def _run_trials(trials: list[dict[str, tuple[torch.Tensor, torch.Tensor]]], desc: str) -> None:
        nonlocal gate_cnt
        sim.reset_state()
        apl_16.reset()
        mb_plast.reset_traces()
        segs = [("async_light", 400.0), ("rest", 250.0), ("active", 400.0), ("rest", 150.0)]
        total_steps = len(trials) * int(round(1200.0 / lif_params.dt))
        step_g = 0
        with tqdm(total=total_steps, desc=desc, unit="step", leave=False) as pbar:
            for tr in trials:
                for seg_name, dur_ms in segs:
                    n_s = int(round(dur_ms / lif_params.dt))
                    for _ in range(n_s):
                        step_g += 1
                        t_ms = step_g * lif_params.dt
                        if seg_name == "active":
                            pi, pp = tr["active_osc_on"] if oscillatory_window(t_ms) > 0.0 else tr["active_osc_off"]
                        else:
                            pi, pp = tr[seg_name]
                        apl_16.inject_into_g(sim.g)
                        spk = sim.step(pi, pp)
                        apl_16.update(spk)
                        g_m, dp_eff, dl_eff, dp_raw, dl_raw = mb_plast.update(spk, t_ms=t_ms)
                        homeo.apply(step_g)
                        gate_sum.add_(g_m)
                        gate_cnt += 1
                        dan_tel["b1_b3_peak_pam_raw"] = max(dan_tel["b1_b3_peak_pam_raw"], float(dp_raw.max().item()))
                        dan_tel["b1_b3_peak_ppl1_raw"] = max(dan_tel["b1_b3_peak_ppl1_raw"], float(dl_raw.max().item()))
                        dan_tel["b1_b3_peak_pam_eff"] = max(dan_tel["b1_b3_peak_pam_eff"], float(dp_eff.max().item()))
                        dan_tel["b1_b3_peak_ppl1_eff"] = max(dan_tel["b1_b3_peak_ppl1_eff"], float(dl_eff.max().item()))
                    pbar.update(n_s)

    def _run_wash(dur_ms: float) -> None:
        nonlocal gate_cnt
        sim.reset_state()
        apl_16.reset()
        mb_plast.reset_traces()
        n_s = int(round(dur_ms / lif_params.dt))
        pi, pp = p_wash
        with tqdm(total=n_s, desc="Block 2 Multimodal Wash", unit="step", leave=False) as pbar:
            for step_g in range(1, n_s + 1):
                t_ms = step_g * lif_params.dt
                apl_16.inject_into_g(sim.g)
                spk = sim.step(pi, pp)
                apl_16.update(spk)
                g_m, dp_eff, dl_eff, dp_raw, dl_raw = mb_plast.update(spk, t_ms=t_ms)
                homeo.apply(step_g)
                gate_sum.add_(g_m)
                gate_cnt += 1
                dan_tel["b2_sum_pam_raw"] += float(dp_raw.mean().item())
                dan_tel["b2_sum_ppl1_raw"] += float(dl_raw.mean().item())
                dan_tel["b2_sum_pam_eff"] += float(dp_eff.mean().item())
                dan_tel["b2_sum_ppl1_eff"] += float(dl_eff.mean().item())
                dan_tel["b2_steps"] += 1
                if step_g % 1000 == 0:
                    pbar.update(1000)

    p1_cues = ["comp_av1", "comp_bv2", "odor_a", "odor_b", "light_v1", "light_v2", "incong_av2", "incong_bv1", "odor_c"]
    p2_cues = ["comp_av1", "comp_bv2", "odor_a", "odor_b", "light_v1", "light_v2", "odor_c"]

    # BLOCK 1 — Cross-Modal Acquisition
    _run_trials([t_A1_pam, t_B2_ppl1] * args.n_cycles, "Block 1 Cross-Modal Acq")
    st_p1 = mb_plast.stats()
    p1 = run_frozen_probe(sim, cues, p1_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, args.seed + 100, apl_16)

    # BLOCK 2 — Unreinforced Multimodal Wash
    _run_wash(2000.0)
    st_p2 = mb_plast.stats()
    p2 = run_frozen_probe(sim, cues, p2_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, args.seed + 200, apl_16)

    # BLOCK 3 — Cross-Modal Reversal
    _run_trials([t_A1_ppl1, t_B2_pam] * args.n_cycles, "Block 3 Cross-Modal Rev")
    st_p3 = mb_plast.stats()
    p3 = run_frozen_probe(sim, cues, p1_cues, pam_dom_t, ppl1_dom_t, args.probe_ms, args.seed + 300, apl_16)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    g_tot = (gate_sum / max(gate_cnt, 1)).cpu().tolist()

    # Score all probes
    comp1, c1_av1, c1_bv2 = _pair_score(p1, v_pre, "comp_av1", "comp_bv2", False)
    olf1, o1_a, o1_b = _pair_score(p1, v_pre, "odor_a", "odor_b", False)
    vis1, v1_1, v1_2 = _pair_score(p1, v_pre, "light_v1", "light_v2", False)
    inc1, i1_av2, i1_bv1 = _pair_score(p1, v_pre, "incong_av2", "incong_bv1", False)
    dc1 = [p1["odor_c"]["valence"][b] - v_pre["odor_c"] for b in range(16)]

    comp2, _, _ = _pair_score(p2, v_pre, "comp_av1", "comp_bv2", False)
    olf2, _, _ = _pair_score(p2, v_pre, "odor_a", "odor_b", False)
    vis2, _, _ = _pair_score(p2, v_pre, "light_v1", "light_v2", False)
    dc2 = [p2["odor_c"]["valence"][b] - v_pre["odor_c"] for b in range(16)]

    comp3, c3_av1, c3_bv2 = _pair_score(p3, v_pre, "comp_av1", "comp_bv2", True)
    olf3, o3_a, o3_b = _pair_score(p3, v_pre, "odor_a", "odor_b", True)
    vis3, v3_1, v3_2 = _pair_score(p3, v_pre, "light_v1", "light_v2", True)
    inc3, i3_av2, i3_bv1 = _pair_score(p3, v_pre, "incong_av2", "incong_bv1", True)
    dc3 = [p3["odor_c"]["valence"][b] - v_pre["odor_c"] for b in range(16)]

    b2s = max(dan_tel["b2_steps"], 1)
    print(f"\nLive DAN RAW: B1/B3 peak={dan_tel['b1_b3_peak_pam_raw']:.3f}/{dan_tel['b1_b3_peak_ppl1_raw']:.3f} | "
          f"B2 mean={dan_tel['b2_sum_pam_raw']/b2s:.4f}/{dan_tel['b2_sum_ppl1_raw']/b2s:.4f}")
    print(f"Live DAN EFF: B1/B3 peak={dan_tel['b1_b3_peak_pam_eff']:.3f}/{dan_tel['b1_b3_peak_ppl1_eff']:.3f} | "
          f"B2 mean={dan_tel['b2_sum_pam_eff']/b2s:.4f}/{dan_tel['b2_sum_ppl1_eff']/b2s:.4f}")
    print(f"Wall={wall_sec:.1f} s | Peak VRAM={peak_bytes/(1024**2):.1f} MB ({peak_bytes/(1024**3):.3f} GB)")

    print(
        f"\n{'Arm':>20} | {'CpP1':>6} {'CpP2':>6} {'CpP3':>6} | {'OlfP1':>6} {'OlfP3':>6} | "
        f"{'VisP1':>6} {'VisP3':>6} | {'IncP1':>6} {'IncP3':>6} | {'|dC|P2':>6} {'Drift':>5} {'G_Tot':>5} | {'TwD1':>6} {'TwD2':>6}"
    )
    print("-" * 144)

    arm_summaries: list[dict[str, Any]] = []
    for ai, name in enumerate(V31_ARM_NAMES):
        b0, b1 = 2 * ai, 2 * ai + 1
        rec = {
            "arm": name,
            "lanes": [b0, b1],
            "comp_acq_twins": [comp1[b0], comp1[b1]],
            "comp_acq_mean": 0.5 * (comp1[b0] + comp1[b1]),
            "comp_ret_twins": [comp2[b0], comp2[b1]],
            "comp_ret_mean": 0.5 * (comp2[b0] + comp2[b1]),
            "comp_rev_twins": [comp3[b0], comp3[b1]],
            "comp_rev_mean": 0.5 * (comp3[b0] + comp3[b1]),
            "olf_acq_twins": [olf1[b0], olf1[b1]],
            "olf_acq_mean": 0.5 * (olf1[b0] + olf1[b1]),
            "olf_ret_mean": 0.5 * (olf2[b0] + olf2[b1]),
            "olf_rev_twins": [olf3[b0], olf3[b1]],
            "olf_rev_mean": 0.5 * (olf3[b0] + olf3[b1]),
            "vis_acq_twins": [vis1[b0], vis1[b1]],
            "vis_acq_mean": 0.5 * (vis1[b0] + vis1[b1]),
            "vis_ret_mean": 0.5 * (vis2[b0] + vis2[b1]),
            "vis_rev_twins": [vis3[b0], vis3[b1]],
            "vis_rev_mean": 0.5 * (vis3[b0] + vis3[b1]),
            "incong_p1_twins": [inc1[b0], inc1[b1]],
            "incong_p1_mean": 0.5 * (inc1[b0] + inc1[b1]),
            "incong_p3_twins": [inc3[b0], inc3[b1]],
            "incong_p3_mean": 0.5 * (inc3[b0] + inc3[b1]),
            "abs_dval_c_p2_mean": 0.5 * (abs(dc2[b0]) + abs(dc2[b1])),
            "abs_dval_c_p3_mean": 0.5 * (abs(dc3[b0]) + abs(dc3[b1])),
            "drift_p3_mean": 0.5 * (st_p3["rel_l2_drift"][b0] + st_p3["rel_l2_drift"][b1]),
            "max_abs_w_p3": max(st_p3["max_abs_w"][b0], st_p3["max_abs_w"][b1]),
            "mean_gate_total": 0.5 * (g_tot[b0] + g_tot[b1]),
            "twin_cos_dist_p1": st_p1["twin_cos_dist"][ai],
            "twin_cos_dist_p2": st_p2["twin_cos_dist"][ai],
            "twin_cos_dist_p3": st_p3["twin_cos_dist"][ai],
            "dval_detail_p1": {
                "comp_av1": [c1_av1[b0], c1_av1[b1]], "comp_bv2": [c1_bv2[b0], c1_bv2[b1]],
                "odor_a": [o1_a[b0], o1_a[b1]], "odor_b": [o1_b[b0], o1_b[b1]],
                "light_v1": [v1_1[b0], v1_1[b1]], "light_v2": [v1_2[b0], v1_2[b1]],
                "incong_av2": [i1_av2[b0], i1_av2[b1]], "incong_bv1": [i1_bv1[b0], i1_bv1[b1]],
                "odor_c": [dc1[b0], dc1[b1]],
            },
            "dval_detail_p3": {
                "comp_av1": [c3_av1[b0], c3_av1[b1]], "comp_bv2": [c3_bv2[b0], c3_bv2[b1]],
                "odor_a": [o3_a[b0], o3_a[b1]], "odor_b": [o3_b[b0], o3_b[b1]],
                "light_v1": [v3_1[b0], v3_1[b1]], "light_v2": [v3_2[b0], v3_2[b1]],
                "incong_av2": [i3_av2[b0], i3_av2[b1]], "incong_bv1": [i3_bv1[b0], i3_bv1[b1]],
                "odor_c": [dc3[b0], dc3[b1]],
            },
        }
        arm_summaries.append(rec)
        print(
            f"{name:>20s} | {rec['comp_acq_mean']:+6.3f} {rec['comp_ret_mean']:+6.3f} {rec['comp_rev_mean']:+6.3f} | "
            f"{rec['olf_acq_mean']:+6.3f} {rec['olf_rev_mean']:+6.3f} | {rec['vis_acq_mean']:+6.3f} {rec['vis_rev_mean']:+6.3f} | "
            f"{rec['incong_p1_mean']:+6.3f} {rec['incong_p3_mean']:+6.3f} | {rec['abs_dval_c_p2_mean']:6.3f} "
            f"{rec['drift_p3_mean']:5.3f} {rec['mean_gate_total']:5.3f} | {rec['twin_cos_dist_p1']:6.4f} {rec['twin_cos_dist_p2']:6.4f}"
        )

    by = {r["arm"]: r for r in arm_summaries}
    ctrl = by["frozen_ctrl"]
    h1 = by["H1_pulsed_inphase"]
    h1a = by["H1_pulsed_antiphase"]
    h0b = by["H0b_coinc_val_pe"]
    h0b_loc = by["H0b_coinc_local_pe"]
    h0_asy = by["H0_async_temporal"]
    h0_glob = by["H0_unkeyed_global"]

    gates = {
        "stage0_separability": bool(not aborted),
        "control_integrity": bool(abs(ctrl["comp_acq_mean"]) < 0.05 and abs(ctrl["comp_rev_mean"]) < 0.05 and ctrl["drift_p3_mean"] == 0.0),
        "h1_compound_binding_pass": bool(
            min(h1["comp_acq_twins"]) >= 0.15
            and min(h1["comp_rev_twins"]) >= 0.15
            and h1["abs_dval_c_p2_mean"] <= 0.08
            and h1["twin_cos_dist_p2"] > 0.005
        ),
        "h1_zeroshot_bimodal_transfer": bool(
            h1["olf_acq_mean"] >= 0.08 and h1["vis_acq_mean"] >= 0.06
            and h1["olf_rev_mean"] >= 0.08 and h1["vis_rev_mean"] >= 0.06
        ),
        "h1_beats_h0_temporal_and_global": bool(
            h1["vis_acq_mean"] > h0_asy["vis_acq_mean"] + 0.03
            and h1["comp_rev_mean"] > h0_glob["comp_rev_mean"] + 0.10
        ),
        "h1_inphase_beats_antiphase_vis": bool(
            h1["vis_acq_mean"] > h1a["vis_acq_mean"] + 0.03
            or h1["vis_rev_mean"] > h1a["vis_rev_mean"] + 0.03
        ),
    }

    diagnostics = {
        "H1_vs_H0b_matched_drift": {
            "h1_comp_acq": h1["comp_acq_mean"], "h0b_comp_acq": h0b["comp_acq_mean"],
            "h1_comp_rev": h1["comp_rev_mean"], "h0b_comp_rev": h0b["comp_rev_mean"],
            "h1_vis_acq": h1["vis_acq_mean"], "h0b_vis_acq": h0b["vis_acq_mean"],
            "h1_vis_rev": h1["vis_rev_mean"], "h0b_vis_rev": h0b["vis_rev_mean"],
            "h1_drift": h1["drift_p3_mean"], "h0b_drift": h0b["drift_p3_mean"],
            "delta_comp_rev": h1["comp_rev_mean"] - h0b["comp_rev_mean"],
            "delta_vis_rev": h1["vis_rev_mean"] - h0b["vis_rev_mean"],
        },
        "H1_inphase_vs_antiphase": {
            "inphase_vis_acq": h1["vis_acq_mean"], "antiphase_vis_acq": h1a["vis_acq_mean"],
            "inphase_vis_rev": h1["vis_rev_mean"], "antiphase_vis_rev": h1a["vis_rev_mean"],
            "inphase_comp_rev": h1["comp_rev_mean"], "antiphase_comp_rev": h1a["comp_rev_mean"],
            "delta_vis_acq": h1["vis_acq_mean"] - h1a["vis_acq_mean"],
            "delta_vis_rev": h1["vis_rev_mean"] - h1a["vis_rev_mean"],
        },
        "H0b_local_pe_vs_val_pe": {
            "local_pe_comp_acq": h0b_loc["comp_acq_mean"], "local_pe_comp_rev": h0b_loc["comp_rev_mean"],
            "val_pe_comp_acq": h0b["comp_acq_mean"], "val_pe_comp_rev": h0b["comp_rev_mean"],
            "delta_comp_rev": h0b["comp_rev_mean"] - h0b_loc["comp_rev_mean"],
        },
    }

    print("\n--- Phase 3.1 (v3.1) Pass Gates ---")
    for gk, gv in gates.items():
        print(f"  {gk:>32s}: {'PASS' if gv else 'FAIL'}")
    print("\n--- 3 Comparative Theory Diagnostics ---")
    for dk, dv in diagnostics.items():
        print(f"  [{dk}] {dv}")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": conn.version,
        "nt_sign_repair": conn.metadata["nt_sign_repair"],
        "ensembles": {
            "odor_a": odor_a, "odor_b": odor_b, "odor_c": odor_c,
            "light_v1": light_v1, "light_v2": light_v2,
            "n_bg_alpn": len(bg_alpn), "n_bg_vpn": len(bg_vpn),
        },
        "n_neurons": conn.n_neurons,
        "n_plastic_kc_mbon_edges": n_mb_edges,
        "split_max_abs_diff_mV": max_diff,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "wall_sec": float(wall_sec),
        "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
        "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
        "d_osc": d_osc,
        "antiphase_vis_hz": antiphase_vis_hz,
        "dan_baselines": {"d_pam_base": d_pam_base, "d_ppl1_base": d_ppl1_base},
        "dan_telemetry": {
            "b1_b3_peak_pam_raw": dan_tel["b1_b3_peak_pam_raw"],
            "b1_b3_peak_ppl1_raw": dan_tel["b1_b3_peak_ppl1_raw"],
            "b1_b3_peak_pam_eff": dan_tel["b1_b3_peak_pam_eff"],
            "b1_b3_peak_ppl1_eff": dan_tel["b1_b3_peak_ppl1_eff"],
            "b2_wash_mean_pam_raw": dan_tel["b2_sum_pam_raw"] / b2s,
            "b2_wash_mean_ppl1_raw": dan_tel["b2_sum_ppl1_raw"] / b2s,
            "b2_wash_mean_pam_eff": dan_tel["b2_sum_pam_eff"] / b2s,
            "b2_wash_mean_ppl1_eff": dan_tel["b2_sum_ppl1_eff"] / b2s,
        },
        "params": vars(args),
        "stage0_aborted": False,
        "stage0": s0,
        "arm_summaries": arm_summaries,
        "gates": gates,
        "pass_gate": bool(all(gates.values())),
        "diagnostics": diagnostics,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(s0, arm_summaries, plot_path)
    print(f"\n[OK] Saved metrics: {metrics_path}")
    print(f"[OK] Saved plot:    {plot_path}")


if __name__ == "__main__":
    main()
