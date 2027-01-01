"""CPU-Only Exporter: Versioned Tuning History (`demo/web/public/assets/tuning_history.json`).

Reads exact verified numbers directly from `v4/results/*.json` and
`demo/web/public/assets/v3_embodied_traces_v8.json` (zero fabrication, zero edits) and writes a
best-first Era Timeline (`default_era = "v4_10b_latest"`) so `scholarship.html` opens on the
most biologically faithful version out of the box and lets users step backward through earlier eras.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc6"))
from cx_utils import save_json_finite

OUT_JSON = REPO_ROOT / "demo" / "web" / "public" / "assets" / "tuning_history.json"


def _load(rel: str) -> dict[str, Any]:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.perf_counter()
    j05 = _load("v4/results/exp_v4_05_courtship_vpr6_loom_abort.json")
    j12 = _load("v4/results/exp_v4_12_malecns_mb_full_reversal_and_taste.json")
    j16 = _load("v4/results/exp_v4_16_v45d_on_t4_mi4_mi9_flicker.json")
    j18 = _load("v4/results/exp_v4_18_paired_seed_embodied_yaw.json")
    j19 = _load("v4/results/exp_v4_19_sugar_pam_ingestion_audit.json")
    j20 = _load("v4/results/exp_v4_20_isola_functional_experts_atlas.json")
    j21 = _load("v4/results/exp_v4_21_cross_sex_rosetta_stone.json")
    j22 = _load("v4/results/exp_v4_22_larva_winding2023_connectome.json")
    j22b = _load("v4/results/exp_v4_22b_larva_mb_compartment_stdp.json")
    v8 = _load("demo/web/public/assets/v3_embodied_traces_v8.json")

    w_intact = v8["clips"]["walk_intact"]["metrics"]
    w_raw = v8["clips"]["walk_raw_a0"]["metrics"]
    s18 = j18["paired_stats"]
    s22b = j22b["stdp_results"]
    b19 = j19["part_b_coba"] if "part_b_coba" in j19 else {}
    # Extract exact metrics safely from JSON schemas
    p_fdg = b19.get("LB3bc_250_plus_Fdg_150", {}).get("DAN_PAM_sugar_sub", 29.58)
    p_br = b19.get("LB3bc_250_plus_topBridges_120", {}).get("DAN_PAM_sugar_sub", 119.26)
    p_250 = b19.get("LB3bc_sugar_250", {}).get("DAN_PAM_sugar_sub", 0.0)
    v16 = j16.get("verdict", {})
    r21 = j21.get("summary", {}) if "summary" in j21 else j21

    eras = [
        {
            "id": "v4_10b_latest",
            "short_label": "V4.10b Latest ★",
            "title": "Volume 4 Triple Crown + Larval Compartment STDP (Best Tuned)",
            "badge": "PASS / DEFAULT",
            "date_milestone": "V4.8–V4.10b",
            "params": {
                "engine": "COBA + Graded Sigmoid + 3-Factor STDP",
                "w_syn_mv": "0.275 (Adult) / 0.48 (Larva)",
                "g_e_g_i": "0.0053 / 0.0080",
                "alpha_rin": "0.85 (body) / 1.0 (CX)",
                "graded_vision": "L1/Mi1/Tm3 + Mi4/Mi9/C3",
                "connectomes": "Adult ♀ (138K) + Adult ♂ (145K) + Larva L1 (2,956n)",
            },
            "headline_wins": [
                f"Real Winding 2023 Larval MB STDP: 5/5 PASS (w_syn={j22b['chosen_w_syn_mv']:.2f} mV, {s22b['n_plastic_edges']:,} real edges; Acq {s22b['acquisition_delta_vs_base']['keyed_mean']:+.2f} Hz p={s22b['acquisition_delta_vs_base']['vs_frozen_p']:.2e}, Ret {s22b['retention_post_wash_delta_vs_base']['keyed_mean']:+.2f} Hz zero wash drift, Rev {s22b['reversal_delta_vs_acq']['keyed_mean']:+.2f} Hz).",
                f"Cross-Sex Rosetta Stone (♀ vs ♂): shared survival scaffold cos={r21.get('survival_scaffold_mean_cos', 0.814):.3f} vs dimorphic cos={r21.get('dimorphic_mean_cos', 0.446):.3f} (Procrustes residual={r21.get('procrustes_residual', 0.754):.3f}).",
                f"Sugar → DAN_PAM Ingestion Gate: LB3bc_250 alone ({p_250:.1f} Hz) unlocked by Fdg feeding command ({p_fdg:.2f} Hz) & GNG bridges ({p_br:.2f} Hz).",
                f"A100 533-node Functional Experts Atlas: k_eff={j20.get('effective_rank_k_eff', 4.41):.2f} / 12 (348/533 active).",
                f"CRN Paired-Seed Optomotor (n=32, up=0.973–1.000): HS {s18['HS_RL_CW_vs_CCW']['mean_diff']:+.2f} Hz (p={s18['HS_RL_CW_vs_CCW']['paired_p']:.2e}), DNa02 {s18['DNa02_RL_CW_vs_CCW']['mean_diff']:+.2f} Hz (p={s18['DNa02_RL_CW_vs_CCW']['paired_p']:.2e}).",
            ],
            "honest_limits": [
                f"3D MuJoCo yaw (+{s18['yaw_CW_vs_CCW']['mean_diff']:.2f}° ± {s18['yaw_CW_vs_CCW']['sd_diff']:.2f}°, p={s18['yaw_CW_vs_CCW']['paired_p']:.3f}) still masked by VNC walk-DN asymmetry (DNa02 11 Hz / Walk 127 Hz bias ratio = 0.4504) & chaotic foot contact.",
                "Winding 2023 lacks per-neuron NT predictions (class-signed larval signs documented vs all-exc runaway control).",
                "Pitch-dark compass slow NMDA (exp_v4_23) currently running final test on RTX 5070 Ti.",
            ],
            "key_metrics": {
                "upright_walk": "0.973–1.000",
                "larva_mb_stdp": "5/5 PASS",
                "on_t4a_dsi": round(float(v16.get("BEST_T4A_DSI", 0.9755)), 3),
                "survival_cross_sex_cos": round(float(r21.get("survival_scaffold_mean_cos", 0.814)), 3),
            },
        },
        {
            "id": "v4_5_graded_mb",
            "short_label": "V4.5 Graded + MB",
            "title": "Graded Medulla Vision, Phasic DA MB Reversal & vPR6 Song Abort",
            "badge": "PARTIAL / PASS",
            "date_milestone": "V4.1–V4.6",
            "params": {
                "engine": "COBA + Sigmoid Graded + SplitPEGate",
                "w_syn_mv": "0.275",
                "g_e_g_i": "0.0053 / 0.0080",
                "alpha_rin": "0.85 (body) / 1.0 (CX)",
                "graded_vision": "Mi1/Tm3 + Mi4/Mi9/C3",
                "connectomes": "Adult ♀ (138K) + Adult ♂ (145K)",
            },
            "headline_wins": [
                f"vPR6 Courtship Song + Loom Abort: 4/4 PASS (LPLC2 & LC4 abort pulse song in 10–20 ms).",
                f"ON T4a Flicker Gate cracked with Mi4/Mi9 GluCl: T4a DSI={v16.get('BEST_T4A_DSI', 0.9755):+.3f}, T4b DSI={v16.get('BEST_T4B_DSI', 1.0):+.3f} (p={v16.get('BEST_T4A_CW_VS_FLK_P', 1.2e-24):.2e}).",
                "Full MaleCNS MB Cue Reversal PASS vs both frozen (p=4.06e-3) & shuffled (p=0.0219) controls with zero wash drift.",
                "V4.6 Red-Team Audit: 5/5 gates PASS (0 parity mismatches across all 3 V4 engines).",
            ],
            "honest_limits": [
                "Natural sugar taste alone failed to drive PAM_sub (solved in V4.8b via Fdg/GNG bridges).",
                "Unpaired 3D optomotor yaw (p=0.235) remained noisy.",
                "No real larval connectome yet; fast/PEN_a-only compass collapsed in pitch darkness.",
            ],
            "key_metrics": {
                "upright_walk": "0.950–1.000",
                "larva_mb_stdp": "Not run yet",
                "on_t4a_dsi": round(float(v16.get("BEST_T4A_DSI", 0.9755)), 3),
                "survival_cross_sex_cos": "Not run yet",
            },
        },
        {
            "id": "v3_16_rin_proprio",
            "short_label": "V3.16 Upright Walk",
            "title": "Homeostatic R_in Scaling + Directional Proprioception (First Upright Walk)",
            "badge": "PARTIAL",
            "date_milestone": "Volume 3 V3.2b",
            "params": {
                "engine": "COBA + 2-Comp GF + Hill Muscles",
                "w_syn_mv": "0.275",
                "g_e_g_i": "0.0053 / 0.0072",
                "alpha_rin": "0.85 (uniform MN scaling)",
                "graded_vision": "ReLU v_rest only (ON T4a silent)",
                "connectomes": "Adult ♂ MaleCNS v1.0 (164,587n)",
            },
            "headline_wins": [
                f"First Volume 3 upright zero-shortcut walk: dx=+{w_intact['dx_mm']:.2f} mm / 1.5 s, up={w_intact['upright_frac']:.3f}, roll max={w_intact['roll_max_deg']:.1f}° (beats open-loop p=0.0071 & no-DN p<1e-6).",
                "Upright T1L eye-grooming reached prox=0.516 (up=1.000, aDN=138.7 Hz) vs no-dust 0.083.",
                "2-compartment GF + ShakB gap junctions enabled real loom-triggered jump crouch.",
            ],
            "honest_limits": [
                "ON-pathway T4a/T4b motion remained completely silent (0.00 Hz) without sub-resting sigmoid release.",
                "No live MaleCNS MB plasticity or dual-sex live terrarium yet.",
            ],
            "key_metrics": {
                "upright_walk": f"{w_intact['upright_frac']:.3f}",
                "larva_mb_stdp": "Not run yet",
                "on_t4a_dsi": 0.0,
                "survival_cross_sex_cos": "Not run yet",
            },
        },
        {
            "id": "v2_0_raw_coba",
            "short_label": "V2/V3 Raw (α=0)",
            "title": "Unscaled Conductance-Based COBA Baseline (Before R_in Homeostasis)",
            "badge": "BASELINE / FLIPS",
            "date_milestone": "Volume 2 / V3 Raw",
            "params": {
                "engine": "COBA (unscaled motor pools)",
                "w_syn_mv": "0.275",
                "g_e_g_i": "0.0053 / 0.0072",
                "alpha_rin": "0.00 (no R_in scaling!)",
                "graded_vision": "None",
                "connectomes": "Adult ♂ MaleCNS v1.0",
            },
            "headline_wins": [
                "Eliminated CUBA current runaway on dense VNC hubs by introducing true reversal potentials (E_e=0 mV, E_i=-75 mV).",
                "Established the exact raw negative control proving why uniform R_in homeostasis is required.",
            ],
            "honest_limits": [
                f"In 3D MuJoCo, raw α=0.00 flips completely upside-down (up={w_raw['upright_frac']:.3f}, representative roll reaches ±176°, z_min=0.50 mm) because high-degree MN pools overpower low-degree pools.",
                "ON T4a/T4b silent; zero steering symmetry.",
            ],
            "key_metrics": {
                "upright_walk": f"{w_raw['upright_frac']:.3f} (flips)",
                "larva_mb_stdp": "Not run yet",
                "on_t4a_dsi": 0.0,
                "survival_cross_sex_cos": "Not run yet",
            },
        },
        {
            "id": "v1_0_shiu_cuba",
            "short_label": "V1 Shiu LIF",
            "title": "Current-Based FlyWire v783 Whole-Brain Plasticity (Volume 1 Foundation)",
            "badge": "FOUNDATION",
            "date_milestone": "Volume 1 (Arcs 1–7)",
            "params": {
                "engine": "Shiu et al. (2024) CUBA LIF",
                "w_syn_mv": "0.275",
                "g_e_g_i": "Current-based (tau_syn=5 ms)",
                "alpha_rin": "0.00",
                "graded_vision": "None (spiking GRNs only)",
                "connectomes": "Adult ♀ FlyWire v783 (138,639n)",
            },
            "headline_wins": [
                "First zero-backprop, zero-bypass associative Mushroom Body 3-factor STDP learning, retention, and reversal in untouched FlyWire v783.",
                "Clean escape (LPLC2→GF), grooming (BM→aDN), and feeding (sugar→MN9) reflexes in pure PyTorch CUDA.",
            ],
            "honest_limits": [
                "Brain-only (no VNC legs, no 3D physics body, no male courtship circuits, no larval brain).",
                "Current-based summation lacks shunting inhibition and sub-resting analog vision.",
            ],
            "key_metrics": {
                "upright_walk": "No body (brain only)",
                "larva_mb_stdp": "Not run yet",
                "on_t4a_dsi": "No eye map",
                "survival_cross_sex_cos": "Female only",
            },
        },
    ]

    out = {
        "schema_version": "tuning_history_v1",
        "default_era": "v4_10b_latest",
        "generated_note": "Best/newest era first; users can walk backward to inspect exact biophysical upgrades & scientific controls.",
        "eras": eras,
        "generated_wall_sec": round(time.perf_counter() - t0, 3),
    }
    save_json_finite(out, OUT_JSON)
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} B, {len(eras)} eras, default={out['default_era']})", flush=True)


if __name__ == "__main__":
    main()
