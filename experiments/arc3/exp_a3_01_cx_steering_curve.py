"""Arc 3A Experiment 01 (G_A3_1): 8-Column EPG/FC2 Compass Steering Curve on FlyWire v783.

Pure PyTorch CUDA sparse LIF simulation (@torch.no_grad(), zero backpropagation, B=16).
Loads the verified 8-column CX phase atlas (from Mac Job 6A) at:
  results/arc3/cx_column_atlas_v783.json

Tests whether sweeping an 8-column cosine EPG heading bump [-180 deg .. +135 deg] against
a fixed FC2 goal column (col 0) drives a clean sinusoidal native DNa02 (L - R) steering
curve (|peak| >= 20 Hz, R^2 >= 0.70, p < 1e-4 vs shuffled-column negative control).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version
from src.mb_plasticity import GradedAPLFeedback
from src.neurons import LIFParams, LIFSimulator

DATA_DIR = REPO_ROOT / "data" / "flywire"
DEFAULT_ATLAS = REPO_ROOT / "results" / "arc3" / "cx_column_atlas_v783.json"
DEFAULT_OUT = REPO_ROOT / "results" / "arc3" / "exp_a3_01_cx_steering_curve.json"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Arc 3A G_A3_1: 8-Column CX Steering Curve")
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--probe-ms", type=float, default=1000.0)
    ap.add_argument("--drives", type=str, default="40,65,95", help="Comma-separated peak Hz for EPG/FC2 bumps")
    ap.add_argument("--goal-col", type=int, default=0, help="Fixed FC2 goal column (0..7)")
    ap.add_argument("--n-rep", type=int, default=8, help="Replicates per angle (8 angles * 2 = 16 lanes)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _cos_bump_rates(col: int, center_deg: float, peak_hz: float, base_hz: float = 5.0) -> float:
    ang_deg = col * 45.0
    rad = math.radians(ang_deg - center_deg)
    val = 0.5 * (1.0 + math.cos(rad))
    return float(base_hz + (peak_hz - base_hz) * (val ** 2))


def _fit_sinusoid(angles_deg: np.ndarray, y: np.ndarray) -> dict[str, float]:
    th = np.radians(angles_deg)
    X = np.column_stack([np.ones_like(th), np.sin(th), np.cos(th)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
    amp = float(math.hypot(beta[1], beta[2]))
    phase_deg = float(math.degrees(math.atan2(beta[2], beta[1])))
    return {"r2": r2, "amp_hz": amp, "offset_hz": float(beta[0]), "phase_deg": phase_deg}


def _welch_p(a: list[float], b: list[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.size < 2 or bb.size < 2:
        return 1.0
    if aa.var(ddof=1) < 1e-18 and bb.var(ddof=1) < 1e-18:
        return 1.0 if abs(aa.mean() - bb.mean()) < 1e-12 else 0.0
    return float(sp_stats.ttest_ind(aa, bb, equal_var=False).pvalue)


def main() -> None:
    args = parse_args()
    if not args.atlas.exists():
        raise FileNotFoundError(
            f"Missing Mac Job 6A atlas: {args.atlas}\n"
            "Save cx_column_atlas_v783.json from agent-bridge first."
        )
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    v_atlas = atlas.get("v783_atlas", atlas)

    epg_cols = {int(k): [int(i) for i in v] for k, v in v_atlas["epg_cols"].items()}
    fc2_cols = {int(k): [int(i) for i in v] for k, v in v_atlas["fc2_cols"].items()}
    pfl3_l = [int(i) for c in v_atlas["pfl3_l_cols"].values() for i in c]
    pfl3_r = [int(i) for c in v_atlas["pfl3_r_cols"].values() for i in c]
    pfl2 = [int(i) for c in v_atlas.get("pfl2_cols", {}).values() for i in c]
    dna03_l = [int(i) for i in v_atlas.get("dna03_l", [])]
    dna03_r = [int(i) for i in v_atlas.get("dna03_r", [])]
    dna02_l = int(v_atlas.get("dna02_l", 92992))
    dna02_r = int(v_atlas.get("dna02_r", 904))

    # Build shuffled-column EPG negative control (exact same neurons, random column labels)
    rng = np.random.default_rng(args.seed)
    all_epg = [i for c in range(8) for i in epg_cols.get(c, [])]
    shuf_epg = list(all_epg)
    rng.shuffle(shuf_epg)
    epg_shuf_cols: dict[int, list[int]] = {}
    pos = 0
    for c in range(8):
        n_c = len(epg_cols.get(c, []))
        epg_shuf_cols[c] = shuf_epg[pos : pos + n_c]
        pos += n_c

    mb = json.loads((DATA_DIR / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])
    kc_idx = sorted(int(i) for i in mb["groups"]["kenyon_cell"]["indices"])

    t0 = time.perf_counter()
    conn = load_flywire_version(
        DATA_DIR, version="783", w_syn=args.w_syn, device=args.device,
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    conn_raw = load_flywire_version(
        DATA_DIR, version="783", w_syn=args.w_syn, device="cpu",
        zero_out_pre_indices=None, repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    angles = [-180, -135, -90, -45, 0, 45, 90, 135]
    B = len(angles) * 2  # 0..7 real atlas, 8..15 shuffled EPG negative control
    params = LIFParams(dt=0.1, w_syn=args.w_syn, t_delay=args.t_delay)
    sim = LIFSimulator(N, B, conn.W_csr, params=params, device=args.device, seed=args.seed)
    apl = GradedAPLFeedback(
        N, B, apl_l, apl_r, kc_idx, conn_raw.csr_pre, conn_raw.csr_post, conn_raw.csr_counts,
        w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=params.dt, device=args.device,
    )
    n_steps = int(round(args.probe_ms / params.dt))
    sec = args.probe_ms / 1000.0
    drives = [float(x.strip()) for x in args.drives.split(",") if x.strip()]

    results_by_drive: dict[str, Any] = {}
    print(f"=== Arc 3A exp_a3_01 (G_A3_1): EPG x FC2 Steering Curve (B={B}, probe={args.probe_ms:.0f} ms) ===")
    with torch.no_grad():
        for peak_hz in drives:
            real_diff_rep: list[list[float]] = [[] for _ in angles]
            shuf_diff_rep: list[list[float]] = [[] for _ in angles]
            detail_mean: list[dict[str, float]] = []

            # Build per-lane Poisson rate matrix [N, B]
            goal_deg = args.goal_col * 45.0
            p_mat = torch.zeros((N, B), dtype=torch.float32, device=args.device)
            for b_ang, ang_deg in enumerate(angles):
                for c in range(8):
                    fc_rate = _cos_bump_rates(c, goal_deg, peak_hz, base_hz=2.0)
                    ep_rate = _cos_bump_rates(c, goal_deg + float(ang_deg), peak_hz, base_hz=2.0)
                    for idx in fc2_cols.get(c, []):
                        p_mat[idx, b_ang] = fc_rate
                        p_mat[idx, b_ang + 8] = fc_rate
                    for idx in epg_cols.get(c, []):
                        p_mat[idx, b_ang] = ep_rate
                    for idx in epg_shuf_cols.get(c, []):
                        p_mat[idx, b_ang + 8] = ep_rate

            # Identify sparse active input mask once
            active_in = (p_mat.sum(dim=1) > 0).nonzero(as_tuple=False).squeeze(1)
            rates_kb = p_mat[active_in]

            for rep in range(args.n_rep):
                sim.rng.manual_seed(args.seed + rep * 100 + int(peak_hz))
                sim.reset_state()
                apl.reset()
                poi_idx, poi_probs = sim.configure_poisson_inputs(active_in, rates_kb, zero_refractory_on_active=True)
                spk_counts = torch.zeros((N, B), dtype=torch.int32, device=args.device)
                for _ in range(n_steps):
                    apl.inject_into_g(sim.g)
                    spk = sim.step(poi_idx, poi_probs)
                    apl.update(spk)
                    spk_counts.add_(spk.int())

                dl = spk_counts[dna02_l].float().cpu().numpy() / sec
                dr = spk_counts[dna02_r].float().cpu().numpy() / sec
                diff = dl - dr
                for i in range(len(angles)):
                    real_diff_rep[i].append(float(diff[i]))
                    shuf_diff_rep[i].append(float(diff[i + 8]))

            mean_real = np.array([np.mean(x) for x in real_diff_rep], dtype=np.float64)
            mean_shuf = np.array([np.mean(x) for x in shuf_diff_rep], dtype=np.float64)
            fit_real = _fit_sinusoid(np.array(angles, dtype=np.float64), mean_real)
            fit_shuf = _fit_sinusoid(np.array(angles, dtype=np.float64), mean_shuf)
            peak_i = int(np.argmax(np.abs(mean_real)))
            p_peak_vs_shuf = _welch_p(real_diff_rep[peak_i], shuf_diff_rep[peak_i])
            passed = (abs(float(mean_real[peak_i])) >= 20.0) and (fit_real["r2"] >= 0.70) and (p_peak_vs_shuf < 1e-4)

            for i, ang in enumerate(angles):
                detail_mean.append({
                    "angle_deg": float(ang),
                    "real_dna02_diff_mean": float(mean_real[i]),
                    "real_dna02_diff_sd": float(np.std(real_diff_rep[i], ddof=1)) if args.n_rep > 1 else 0.0,
                    "shuf_dna02_diff_mean": float(mean_shuf[i]),
                    "shuf_dna02_diff_sd": float(np.std(shuf_diff_rep[i], ddof=1)) if args.n_rep > 1 else 0.0,
                })

            print(
                f"  peak={peak_hz:4.0f} Hz | real_peak={mean_real[peak_i]:+6.1f} Hz (@{angles[peak_i]:+4d}°) "
                f"| R²={fit_real['r2']:.3f} (shuf {fit_shuf['r2']:.3f}) | p={p_peak_vs_shuf:.2e} | {'PASS' if passed else 'FAIL'}"
            )
            results_by_drive[f"{int(peak_hz)}Hz"] = {
                "peak_hz": peak_hz,
                "fit_real": fit_real,
                "fit_shuf": fit_shuf,
                "peak_angle_deg": float(angles[peak_i]),
                "peak_diff_hz": float(mean_real[peak_i]),
                "p_peak_vs_shuf": p_peak_vs_shuf,
                "gate_G_A3_1": "PASS" if passed else "FAIL",
                "curve": detail_mean,
            }

    out_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "connectome_version": "flywire_v783",
        "atlas_path": str(args.atlas),
        "wall_sec": time.perf_counter() - t0,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "n_rep": args.n_rep,
        "goal_col": args.goal_col,
        "probe_ms": args.probe_ms,
        "drives": results_by_drive,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {args.out} ({out_payload['wall_sec']:.1f}s, {out_payload['peak_vram_mb']:.0f} MB VRAM)")


if __name__ == "__main__":
    main()
