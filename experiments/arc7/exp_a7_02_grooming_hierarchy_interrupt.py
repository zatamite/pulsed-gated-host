"""Arc 7B (G_7B): Whole-Brain Grooming Winner-Take-All Hierarchy & Looming Interrupt.

Strict discipline:
  - 138,639 neurons (FlyWire v783, zero per-edge weight edits, min_w=1)
  - Bit-exact Shiu et al. (2024) LIFSimulator (@torch.no_grad(), zero backprop)
  - NT_HYGIENE (mute_fc2_5ht=False) for real GABA/Glut inhibitory cross-suppression
  - Uses exact Mac Job 38 verified rosters (JO_antennal_groom_core, BM_InOm, BM_vOcci_vPoOr,
    aDN1=DNg62, aDN2=DNge078, DNg11, DNg12_all, DNg110, DNg111, putative aBN top5,
    top_cross_inh_ant_to_eye, top_cross_inh_eye_to_ant, top_loom_to_groom_inh).
  - Ablation is strictly in-loop silent clamping (zero edits to W_csr!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.arc6.cx_utils import DATA_FLYWIRE, save_json_finite, welch_or_exact
from experiments.arc6_5.cx_biophysics import build_nt_hygiene_v783
from src.neurons import LIFParams, LIFSimulator

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ARC7 = REPO_ROOT / "results" / "arc7"
BLUEPRINT_JSON = RESULTS_ARC7 / "audit_arc7_7a_7b_7c_blueprint_mac.json"


def _idx(rosters: dict[str, Any], key: str) -> list[int]:
    return [int(r["idx"]) for r in rosters[key]["neurons"]]


@torch.no_grad()
def _run_groom_batch(
    W_csr: torch.Tensor,
    n_neurons: int,
    poi_indices: list[int],
    rates_hz: np.ndarray,
    readouts: dict[str, list[int]],
    params: LIFParams,
    device: torch.device,
    seed: int,
    ablate_idx: list[int] | None = None,
    total_ms: float = 1000.0,
    readout_start_ms: float = 200.0,
) -> dict[str, np.ndarray]:
    B = rates_hz.shape[1]
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)
    pi, pp = sim.configure_poisson_inputs(poi_indices, torch.from_numpy(rates_hz).to(device))
    rt = {k: torch.tensor(v, dtype=torch.int64, device=device) for k, v in readouts.items()}
    ab_t = torch.tensor(ablate_idx, dtype=torch.int64, device=device) if ablate_idx else None

    total_steps = int(round(total_ms / params.dt))
    start_step = int(round(readout_start_ms / params.dt))
    dur_s = (total_ms - readout_start_ms) * 1e-3
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=device) for k in readouts}

    for st in range(total_steps):
        if ab_t is not None:
            sim.delay_buf[sim.delay_ptr, ab_t, :] = False
        spk = sim.step(pi, pp)
        if ab_t is not None:
            spk[ab_t, :] = False
            sim.v[ab_t, :] = params.v_rest
            sim.g[ab_t, :] = 0.0
            sim.delay_buf[(sim.delay_ptr - 1) % params.delay_steps, ab_t, :] = False
        if st >= start_step:
            sf = spk.to(torch.float32)
            for k, t in rt.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))
    return {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bp = json.loads(BLUEPRINT_JSON.read_text(encoding="utf-8"))
    r7b = bp["section_7b_grooming_hierarchy_looming"]["v783"]["rosters"]
    rec = bp["go_nogo_per_subsystem"]["7B_grooming_hierarchy_looming"]["recommended_readouts_v783"]

    jo_core = _idx(r7b, "JO_antennal_groom_core")
    bm_eye = _idx(r7b, "BM_InOm")
    bm_head = _idx(r7b, "BM_vOcci_vPoOr")
    lplc2 = _idx(r7b, "LPLC2")
    lc4 = _idx(r7b, "LC4")
    loom = sorted(set(lplc2 + lc4))

    readouts = {
        "aDN1_DNg62": _idx(r7b, "aDN1_DNg62"),
        "aDN2_DNge078": _idx(r7b, "aDN2_DNge078"),
        "DNg11": _idx(r7b, "DNg11"),
        "DNg12_all": _idx(r7b, "DNg12_all"),
        "DNg110": _idx(r7b, "DNg110"),
        "DNg111": _idx(r7b, "DNg111"),
        "putative_aBN": list(rec["putative_aBN_top5"]),
        "DNp01": _idx(r7b, "DNp01"),
        "DNp04": _idx(r7b, "DNp04"),
    }
    cross_inh = sorted(set(list(rec["top_cross_inh_ant_to_eye"]) + list(rec["top_cross_inh_eye_to_ant"])))
    loom_inh = sorted(set(list(rec["top_loom_to_groom_inh"])))

    params = LIFParams()
    W_hyg, _, meta = build_nt_hygiene_v783(DATA_FLYWIRE, w_syn=params.w_syn, device=device, min_w=1, mute_fc2_5ht=False)
    assert meta["n_neurons"] == 138639

    n_seeds = 8
    # Part 1: Single-site vs Baseline (5 conds x 8 seeds = B=40)
    conds1 = [
        ("Baseline_0Hz", {}),
        ("Antenna_JO_120Hz", {"jo": 120.0}),
        ("Eye_BM_InOm_120Hz", {"eye": 120.0}),
        ("Head_Bristles_120Hz", {"head": 120.0}),
        ("Antenna_Plus_Eye_120Hz", {"jo": 120.0, "eye": 120.0}),
    ]
    poi1 = sorted(set(jo_core + bm_eye + bm_head))
    pm1 = {i: k for k, i in enumerate(poi1)}
    r1 = np.zeros((len(poi1), len(conds1) * n_seeds), dtype=np.float32)
    gmap = {"jo": jo_core, "eye": bm_eye, "head": bm_head}
    for ci, (_, st) in enumerate(conds1):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        for gn, hz in st.items():
            for i in gmap[gn]:
                r1[pm1[i], sl] = hz

    t1 = time.perf_counter()
    res1_raw = _run_groom_batch(W_hyg, meta["n_neurons"], poi1, r1, readouts, params, device, seed=7201)
    w1 = round(time.perf_counter() - t1, 2)
    part1: dict[str, Any] = {}
    for ci, (cname, _) in enumerate(conds1):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        part1[cname] = {k: {"mean_hz": float(v[sl].mean()), "sd_hz": float(v[sl].std(ddof=1))} for k, v in res1_raw.items()}
        print(f"[7B {cname:22s}] aDN1={part1[cname]['aDN1_DNg62']['mean_hz']:5.1f} aDN2={part1[cname]['aDN2_DNge078']['mean_hz']:5.1f} DNg11={part1[cname]['DNg11']['mean_hz']:4.1f} DNg12={part1[cname]['DNg12_all']['mean_hz']:4.1f} DNg111={part1[cname]['DNg111']['mean_hz']:4.1f}")

    # Part 2: Causal cross-inhibitory ablation on Antenna+Eye (B=8 ablated vs Part 1 intact Ant+Eye)
    r_ae = r1[:, 4 * n_seeds:5 * n_seeds].copy()
    t2 = time.perf_counter()
    res2_ab = _run_groom_batch(W_hyg, meta["n_neurons"], poi1, r_ae, readouts, params, device, seed=7202, ablate_idx=cross_inh)
    w2 = round(time.perf_counter() - t2, 2)
    sl_ae = slice(4 * n_seeds, 5 * n_seeds)
    part2: dict[str, Any] = {}
    for k in readouts:
        intact = res1_raw[k][sl_ae]
        abl = res2_ab[k]
        part2[k] = {
            "intact_mean_hz": float(intact.mean()),
            "ablated_mean_hz": float(abl.mean()),
            "diff_abl_minus_intact_hz": float(abl.mean() - intact.mean()),
            "stats": welch_or_exact(abl, intact),
        }
    print(
        f"[7B CrossInh Abl ({len(cross_inh)}n)] aDN1 {part2['aDN1_DNg62']['intact_mean_hz']:.1f}->{part2['aDN1_DNg62']['ablated_mean_hz']:.1f} (p={part2['aDN1_DNg62']['stats']['p']:.2e}) | "
        f"aDN2 {part2['aDN2_DNge078']['intact_mean_hz']:.1f}->{part2['aDN2_DNge078']['ablated_mean_hz']:.1f} (p={part2['aDN2_DNge078']['stats']['p']:.2e}) | "
        f"DNg12 {part2['DNg12_all']['intact_mean_hz']:.1f}->{part2['DNg12_all']['ablated_mean_hz']:.1f} (p={part2['DNg12_all']['stats']['p']:.2e})"
    )

    # Part 3: Looming interrupt of active Antenna_JO grooming (B=24: 8 intact+shadow, 8 noshadow, 8 loom_inh_ablated+shadow)
    poi3 = sorted(set(jo_core + loom))
    pm3 = {i: k for k, i in enumerate(poi3)}
    r3 = np.zeros((len(poi3), 3 * n_seeds), dtype=np.float32)
    for i in jo_core:
        r3[pm3[i], :] = 120.0
    for i in loom:
        r3[pm3[i], :n_seeds] = 150.0
        r3[pm3[i], 2 * n_seeds:] = 150.0
    t3 = time.perf_counter()
    res3_sh_ns = _run_groom_batch(W_hyg, meta["n_neurons"], poi3, r3[:, :2 * n_seeds], readouts, params, device, seed=7203)
    res3_ab = _run_groom_batch(W_hyg, meta["n_neurons"], poi3, r3[:, 2 * n_seeds:], readouts, params, device, seed=7204, ablate_idx=loom_inh)
    w3 = round(time.perf_counter() - t3, 2)
    part3: dict[str, Any] = {}
    for k in readouts:
        sh = res3_sh_ns[k][:n_seeds]
        ns = res3_sh_ns[k][n_seeds:]
        ab = res3_ab[k]
        part3[k] = {
            "shadow_mean_hz": float(sh.mean()),
            "noshadow_mean_hz": float(ns.mean()),
            "shadow_loom_inh_abl_mean_hz": float(ab.mean()),
            "shadow_vs_noshadow": welch_or_exact(sh, ns),
            "abl_vs_shadow": welch_or_exact(ab, sh),
        }
    print(
        f"[7B LoomInterrupt] DNp01={part3['DNp01']['shadow_mean_hz']:.1f} DNp04={part3['DNp04']['shadow_mean_hz']:.1f} | "
        f"aDN1 sh={part3['aDN1_DNg62']['shadow_mean_hz']:.1f} vs ns={part3['aDN1_DNg62']['noshadow_mean_hz']:.1f} (p={part3['aDN1_DNg62']['shadow_vs_noshadow']['p']:.2e}) | "
        f"DNg12 sh={part3['DNg12_all']['shadow_mean_hz']:.1f} vs ns={part3['DNg12_all']['noshadow_mean_hz']:.1f} (p={part3['DNg12_all']['shadow_vs_noshadow']['p']:.2e}) | "
        f"DNg111 sh={part3['DNg111']['shadow_mean_hz']:.1f} vs ns={part3['DNg111']['noshadow_mean_hz']:.1f} abl={part3['DNg111']['shadow_loom_inh_abl_mean_hz']:.1f}"
    )

    checks = {
        "distinct_jo_vs_eye_recruitment": bool(
            part1["Antenna_JO_120Hz"]["aDN1_DNg62"]["mean_hz"] > part1["Eye_BM_InOm_120Hz"]["aDN1_DNg62"]["mean_hz"] + 5.0
            and part1["Antenna_JO_120Hz"]["aDN2_DNge078"]["mean_hz"] > part1["Baseline_0Hz"]["aDN2_DNge078"]["mean_hz"] + 5.0
        ),
        "cross_inh_ablation_disinhibits_p_lt_0_01": bool(
            (part2["aDN1_DNg62"]["stats"]["p"] < 0.01 and part2["aDN1_DNg62"]["diff_abl_minus_intact_hz"] > 0)
            or (part2["DNg12_all"]["stats"]["p"] < 0.01 and part2["DNg12_all"]["diff_abl_minus_intact_hz"] > 0)
        ),
        "looming_escape_fires_during_grooming": bool(
            part3["DNp01"]["shadow_mean_hz"] > 50.0 and part3["DNp04"]["shadow_mean_hz"] > 50.0
        ),
        "looming_suppresses_any_grooming_dn_p_lt_0_05": bool(any(
            part3[k]["shadow_vs_noshadow"]["p"] < 0.05 and part3[k]["shadow_mean_hz"] < part3[k]["noshadow_mean_hz"]
            for k in ("aDN1_DNg62", "aDN2_DNge078", "DNg11", "DNg12_all", "DNg110", "DNg111")
        )),
    }
    verdict = "PASS" if all(checks.values()) else ("PARTIAL" if (checks["distinct_jo_vs_eye_recruitment"] and checks["cross_inh_ablation_disinhibits_p_lt_0_01"]) else "FAIL")
    total_wall = round(time.perf_counter() - t0, 2)
    out = {
        "schema_version": "arc7b_v1",
        "gate": "G_7B",
        "verdict": verdict,
        "gate_checks": checks,
        "wall_sec": {"part1": w1, "part2": w2, "part3": w3, "total": total_wall},
        "nt_hygiene_meta": meta,
        "counts": {
            "JO_antennal_groom_core": len(jo_core), "BM_InOm": len(bm_eye), "BM_vOcci_vPoOr": len(bm_head),
            "cross_inh_ablated": len(cross_inh), "loom_inh_ablated": len(loom_inh), "loom_LPLC2_LC4": len(loom),
        },
        "part1_single_site_and_combined": part1,
        "part2_cross_inh_ablation": part2,
        "part3_looming_interrupt": part3,
    }
    out_path = RESULTS_ARC7 / "exp_a7_02_grooming_hierarchy_interrupt.json"
    save_json_finite(out, out_path)
    print(f"[Arc 7B] Saved {out_path} | verdict={verdict} | total_wall={total_wall:.2f}s")


if __name__ == "__main__":
    main()
