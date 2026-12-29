"""Arc 5 Stage 2b & 3a (Gates G_5_3a & G_5_3b): Full Pixel-to-Escape Looming & l/v Curve.

COMPLETELY UNPLUGS the Stage 1 VPN shortcut. Every visual stimulus enters strictly through
the left-eye L2 + L3 pixel array and propagates through 100% real published FlyWire v783
connectome wiring (min_w=1 intact, zero backprop, zero hand-wired shortcuts, isotropic
ColumnLocalCT1, FullConnectomeGradedAPL, Biophysical cell-type tau_m).

Part A — Predator vs. Passing Cloud Control (G_5_3a, 1.2 s, N=8 replicates/arm):
  1. Expanding_Loom:    l/v = 30 ms centered at (0, 0), collision near t = 1.05 s.
  2. Passing_Cloud:     EXACT luminance-matched full-field darkening (every 20 ms frame sets
                        uniform darkness = mean(darkness_loom(t)) across all L2/L3 pixels).
  3. Shrinking_Shadow:  Exact time-reversal of Expanding_Loom.
  4. Quiet_Baseline:    Zero visual drive.

Part B — Approach Speed Sweep / l/v Curve (G_5_3b, 1.2 s, N=8 replicates/speed):
  Sweeps l/v in [10, 20, 40, 80] ms. Records peak firing rates, mean firing rates, and
  first-spike latency / time-before-collision (TTC) for LPLC2_L, LC4_L, DNp01_L, DNp04_L,
  DNp06_R, and DNp09_L.

Saves:
  - results/arc5/exp_a5_03_pixel_looming_and_lv.json
  - results/arc5/exp_a5_03_pixel_looming_and_lv.png
"""

from __future__ import annotations

import json
import math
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
from scipy import stats as sp_stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("", "experiments/arc3", "experiments/arc4", "experiments/arc5"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import ct1_local
import riverbed_v4 as rv4
from src.connectome import load_flywire_version
from src.neurons import LIFParams, LIFSimulator

OUT_DIR = REPO_ROOT / "results" / "arc5"
AUDIT_JSON = OUT_DIR / "audit_optic_lobe_foundation.json"
OUT_JSON = OUT_DIR / "exp_a5_03_pixel_looming_and_lv.json"
OUT_PNG = OUT_DIR / "exp_a5_03_pixel_looming_and_lv.png"

T5_TYPES = ct1_local.T5_TYPES
PART_A_CONDS = ["Quiet_Baseline", "Passing_Cloud", "Shrinking_Shadow", "Expanding_Loom"]
LV_MS_LIST = [10.0, 20.0, 40.0, 80.0]

DUR_MS = 1200.0
T_COLL_S = 1.05          # collision time inside 1.2 s window
CHUNK_STEPS = 200        # 20 ms per stimulus frame update
DRIVE_HZ_L2 = ct1_local.L2_SUST_HZ
L2_EDGE_GAIN = ct1_local.L2_EDGE_GAIN
DRIVE_HZ_L3 = ct1_local.L3_HZ
CT1_GAIN = ct1_local.CT1_GAIN_LOCKED


def _welch(a_vals, b_vals) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 0.0))
    diff = ma - mb
    if psd < 1e-12:
        return {"a_mean": ma, "b_mean": mb, "diff": diff, "p": 1.0 if abs(diff) < 1e-12 else 0.0, "d": 0.0}
    return {"a_mean": ma, "b_mean": mb, "diff": diff, "p": float(sp_stats.ttest_ind(a, b, equal_var=False).pvalue), "d": diff / psd}


def _loom_radius(t_s: float, l_over_v_ms: float, t_coll_s: float = T_COLL_S) -> float:
    l_over_v_s = l_over_v_ms / 1000.0
    t_ttc = max(t_coll_s - t_s, 0.015)
    return float(min(1.3, 0.08 + 0.14 * math.tan(min(1.42, math.atan(l_over_v_s / t_ttc)))))


def _build_frame_sequence(
    cond: str,
    l_over_v_ms: float,
    l2_r: np.ndarray,
    l3_r: np.ndarray,
    n_frames: int,
    chunk_dt_s: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-frame (dark2, dark3) arrays with exact luminance matching for Passing_Cloud."""
    loom_d2: list[np.ndarray] = []
    loom_d3: list[np.ndarray] = []
    for fi in range(n_frames):
        t_s = (fi + 0.5) * chunk_dt_s
        if t_s < 0.05:
            d2 = np.zeros_like(l2_r, dtype=np.float32)
            d3 = np.zeros_like(l3_r, dtype=np.float32)
        else:
            rad = _loom_radius(t_s, l_over_v_ms, T_COLL_S)
            d2 = (l2_r <= rad).astype(np.float32)
            d3 = (l3_r <= rad).astype(np.float32)
        loom_d2.append(d2)
        loom_d3.append(d3)

    if cond == "Quiet_Baseline":
        return [np.zeros_like(l2_r, dtype=np.float32) for _ in range(n_frames)], [
            np.zeros_like(l3_r, dtype=np.float32) for _ in range(n_frames)
        ]
    if cond == "Expanding_Loom":
        return loom_d2, loom_d3
    if cond == "Shrinking_Shadow":
        return list(reversed(loom_d2)), list(reversed(loom_d3))
    if cond == "Passing_Cloud":
        # Exact millisecond-by-millisecond luminance matching to Expanding_Loom
        pc_d2 = [np.full_like(l2_r, float(d2.mean()), dtype=np.float32) for d2 in loom_d2]
        pc_d3 = [np.full_like(l3_r, float(d3.mean()), dtype=np.float32) for d3 in loom_d3]
        return pc_d2, pc_d3
    raise ValueError(f"Unknown condition: {cond}")


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=140)
    fig.patch.set_facecolor("white")

    # Panel A: Part A Loom vs Cloud vs Shrinking vs Quiet (VPN layer)
    ax = axes[0, 0]
    x = np.arange(len(PART_A_CONDS))
    w = 0.20
    for j, (key, lbl, col) in enumerate([
        ("LPLC2_L", "LPLC2_L", "#2563eb"),
        ("LC4_L", "LC4_L", "#0d9488"),
        ("LC6_L", "LC6_L", "#f59e0b"),
        ("LC9_L", "LC9_L", "#7c3aed"),
    ]):
        vals = [res["part_a"]["arms"][c][key]["mean_hz"]["mean"] for c in PART_A_CONDS]
        errs = [res["part_a"]["arms"][c][key]["mean_hz"]["sd"] for c in PART_A_CONDS]
        ax.bar(x + (j - 1.5) * w, vals, w, yerr=errs, capsize=2, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(["Quiet", "Passing\nCloud", "Shrinking\nShadow", "Expanding\nLoom"])
    ax.set_ylabel("Mean Firing Rate (Hz ± SD)")
    ax.set_title("A. Pixel-to-VPN Selectivity (Exact Luminance-Matched Cloud)", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel B: Part A Downstream Escape / Freeze DNs
    ax = axes[0, 1]
    for j, (key, lbl, col) in enumerate([
        ("DNp01_L", "DNp01_L (GF)", "#dc2626"),
        ("DNp04_L", "DNp04_L", "#ea580c"),
        ("DNp06_R", "DNp06_R (contra)", "#059669"),
        ("DNp09_L", "DNp09_L (Freeze)", "#2563eb"),
    ]):
        vals = [res["part_a"]["arms"][c][key]["mean_hz"]["mean"] for c in PART_A_CONDS]
        errs = [res["part_a"]["arms"][c][key]["mean_hz"]["sd"] for c in PART_A_CONDS]
        ax.bar(x + (j - 1.5) * w, vals, w, yerr=errs, capsize=2, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(["Quiet", "Passing\nCloud", "Shrinking\nShadow", "Expanding\nLoom"])
    ax.set_ylabel("Mean Firing Rate (Hz ± SD)")
    ax.set_title("B. Zero-Bypass Downstream DNs from L2/L3 Pixels Only", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel C: Part B l/v Speed Sweep (Peak Hz)
    ax = axes[1, 0]
    lvs = [str(int(v)) for v in LV_MS_LIST]
    xl = np.arange(len(LV_MS_LIST))
    for key, lbl, col in [
        ("LPLC2_L", "LPLC2_L", "#2563eb"),
        ("LC4_L", "LC4_L", "#0d9488"),
        ("DNp01_L", "DNp01_L (GF)", "#dc2626"),
        ("DNp04_L", "DNp04_L", "#ea580c"),
        ("DNp06_R", "DNp06_R", "#059669"),
        ("DNp09_L", "DNp09_L (Freeze)", "#7c3aed"),
    ]:
        vals = [res["part_b"]["lv_arms"][lv][key]["peak_hz"]["mean"] for lv in lvs]
        errs = [res["part_b"]["lv_arms"][lv][key]["peak_hz"]["sd"] for lv in lvs]
        ax.errorbar(xl, vals, yerr=errs, marker="o", lw=1.9, capsize=2.5, color=col, label=lbl)
    ax.set_xticks(xl); ax.set_xticklabels([f"{int(v)} ms" for v in LV_MS_LIST])
    ax.set_xlabel("Approach Parameter l/v (Fast → Slow)")
    ax.set_ylabel("Peak 20ms-Bin Rate (Hz ± SD)")
    ax.set_title("C. l/v Speed Curve: Peak Visual & DN Responses", fontweight="bold")
    ax.legend(fontsize=7.4); ax.grid(alpha=0.25)

    # Panel D: Expanding Loom 20ms PSTH (LPLC2_L, LC4_L, DNp01_L, DNp04_L, DNp06_R)
    ax = axes[1, 1]
    t_ms = np.asarray(res["part_a"]["psth_time_ms"])
    for key, lbl, col in [
        ("LPLC2_L", "LPLC2_L", "#2563eb"),
        ("LC4_L", "LC4_L", "#0d9488"),
        ("DNp01_L", "DNp01_L (GF)", "#dc2626"),
        ("DNp04_L", "DNp04_L", "#ea580c"),
        ("DNp06_R", "DNp06_R", "#059669"),
    ]:
        ax.plot(t_ms, res["part_a"]["arms"]["Expanding_Loom"][key]["psth_hz"], lw=1.8, color=col, label=lbl)
    ax.axvline(T_COLL_S * 1000.0, color="#111827", ls="--", lw=1.1, label="Collision (1050 ms)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Population Rate (Hz)")
    ax.set_title("D. Expanding Loom (l/v = 30 ms) Temporal Cascade", fontweight="bold")
    ax.legend(fontsize=7.4); ax.grid(alpha=0.25)

    g = res["gates"]
    fig.suptitle(
        f"Arc 5 Stage 2b & 3a (exp_a5_03) — Pure Pixel-to-Escape Looming | "
        f"G_5_3a={g['G_5_3a_pass']} | LPLC2 Loom/Cloud/Shrink={g['lplc2_loom_vs_cloud_p']:.2e}/{g['lplc2_loom_vs_shrink_p']:.2e}",
        fontsize=10.8, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _run_stimulus(
    sim: LIFSimulator,
    apl,
    ct1: ct1_local.ColumnLocalCT1,
    l2_idx: np.ndarray,
    l3_idx: np.ndarray,
    d2_frames: list[np.ndarray],
    d3_frames: list[np.ndarray],
    track_tensors: dict[str, torch.Tensor],
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    B = sim.batch_size
    dt = sim.params.dt
    ns = int(round(DUR_MS / dt))
    n_frames = len(d2_frames)
    poi_l2 = torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64)
    poi_l3 = torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64)
    poi_all = torch.cat([poi_l2, poi_l3], dim=0)
    n2, n3 = len(l2_idx), len(l3_idx)

    sim.reset_state(); apl.reset(); ct1.reset(); sim.rng.manual_seed(seed)
    prev_d2 = np.zeros(n2, dtype=np.float32)

    psth = {k: np.zeros((n_frames, B), dtype=np.float32) for k in track_tensors}
    first_spk_ms = {k: np.full(B, np.nan, dtype=np.float32) for k in track_tensors}
    t_bin_s = (CHUNK_STEPS * dt) / 1000.0
    t_frame_ms = (np.arange(n_frames) + 0.5) * (CHUNK_STEPS * dt)

    for fi in range(n_frames):
        d2 = d2_frames[fi]
        d3 = d3_frames[fi]
        edge_on = np.clip(d2 - prev_d2, 0.0, 1.0)
        prev_d2 = d2
        r2 = DRIVE_HZ_L2 * (1.0 * d2 + L2_EDGE_GAIN * edge_on)
        r3 = DRIVE_HZ_L3 * d3
        r_vec = np.concatenate([r2, r3], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (n2 + n3, B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        bin_cnt = {k: torch.zeros(B, device=sim.device) for k in track_tensors}
        bin_any = {k: torch.zeros(B, dtype=torch.bool, device=sim.device) for k in track_tensors}
        for _ in range(CHUNK_STEPS):
            apl.inject_into_g(sim.g)
            ct1.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            ct1.update(spk)
            sf = spk.to(torch.float32)
            for k, t_i in track_tensors.items():
                sub = sf.index_select(0, t_i)
                m = sub.mean(0)
                bin_cnt[k].add_(m)
                bin_any[k] |= (m > 0.0)
        for k in track_tensors:
            psth[k][fi] = (bin_cnt[k] / t_bin_s).cpu().numpy()
            hit = bin_any[k].cpu().numpy()
            upd = np.isnan(first_spk_ms[k]) & hit
            first_spk_ms[k][upd] = t_frame_ms[fi]

    out: dict[str, Any] = {}
    for k in track_tensors:
        mean_vals = psth[k].mean(axis=0)
        peak_vals = psth[k].max(axis=0)
        lat_vals = first_spk_ms[k]
        valid_lat = lat_vals[np.isfinite(lat_vals)]
        ttc_vals = (T_COLL_S * 1000.0) - valid_lat
        out[k] = {
            "mean_hz": {"mean": float(mean_vals.mean()), "sd": float(mean_vals.std(ddof=1)), "vals": mean_vals.tolist()},
            "peak_hz": {"mean": float(peak_vals.mean()), "sd": float(peak_vals.std(ddof=1)), "vals": peak_vals.tolist()},
            "first_spk_ms": {
                "n_fired": int(valid_lat.size),
                "mean": float(valid_lat.mean()) if valid_lat.size else None,
                "ttc_mean_ms": float(ttc_vals.mean()) if ttc_vals.size else None,
                "vals": [float(v) if np.isfinite(v) else None for v in lat_vals.tolist()],
            },
            "psth_hz": psth[k].mean(axis=1).tolist(),
        }
    return out, t_frame_ms


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Stage 2b & 3a (exp_a5_03): Pure Pixel-to-Escape Looming & l/v Curve ({device}) ===")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    inv = audit["v783_inventory"]
    ret = audit["v783_left_eye_retinotopy"]
    l2_arr = np.asarray(ret["l2_left_uv"], dtype=np.float64)
    l3_arr = np.asarray(ret["l3_left_uv"], dtype=np.float64)
    l2_idx, l2_u, l2_v = l2_arr[:, 0].astype(np.int64), l2_arr[:, 1], l2_arr[:, 2]
    l3_idx, l3_u, l3_v = l3_arr[:, 0].astype(np.int64), l3_arr[:, 1], l3_arr[:, 2]
    l2_r = np.sqrt(l2_u * l2_u + l2_v * l2_v)
    l3_r = np.sqrt(l3_u * l3_u + l3_v * l3_v)

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l, apl_r = mb["apl_by_side"]["apl_left"]["idx"], mb["apl_by_side"]["apl_right"]["idx"]
    conn = load_flywire_version(
        data_dir,
        version="783",
        w_syn=0.275,
        device=device,
        zero_out_pre_indices=[apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX],
        repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(
        data_dir / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "side", "top_nt"],
        low_memory=False,
    )
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    tm_uv = ct1_local.build_left_eye_tm_uv(pre_r, post_r, cnt_r, idx_to_rid, id_to_ct, id_to_side, l2_arr, l3_arr)
    tau_vec, _ = ct1_local.build_biophysical_tau_vec(idx_to_rid, id_to_ct, device)

    track_groups: dict[str, list[int]] = {
        **{st: [int(r[0]) for r in ret["t5_left_uv"][st]] for st in T5_TYPES},
        "LPLC2_L": list(inv["LPLC2"]["left_idx"]),
        "LC4_L": list(inv["LC4"]["left_idx"]),
        "LC6_L": list(inv["LC6"]["left_idx"]),
        "LC9_L": list(inv["LC9"]["left_idx"]),
        "DNp01_L": list(inv["DNp01"]["left_idx"]),
        "DNp04_L": list(inv["DNp04"]["left_idx"]),
        "DNp06_L": list(inv["DNp06"]["left_idx"]),
        "DNp06_R": list(inv["DNp06"]["right_idx"]),
        "DNp09_L": list(inv["DNp09"]["left_idx"]),
        "DNa02_L": list(inv["DNa02"]["left_idx"]),
        "DNa02_R": list(inv["DNa02"]["right_idx"]),
    }
    track_tensors = {k: torch.tensor(v, dtype=torch.int64, device=device) for k, v in track_groups.items()}

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    B = 8
    n_frames = int(round(DUR_MS / lif.dt)) // CHUNK_STEPS
    chunk_dt_s = (CHUNK_STEPS * lif.dt) / 1000.0

    sim = LIFSimulator(N, B, conn.W_csr, params=lif, device=device, seed=801, tau_m_vec=tau_vec)
    apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    ct1 = ct1_local.ColumnLocalCT1(
        B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
        w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
        sigma=0.08, r_col=0.16, ct1_gain=CT1_GAIN, device=device,
    )
    print("  ColumnLocalCT1 stats:", json.dumps(ct1.stats))

    # --- PART A: Predator vs Passing Cloud vs Shrinking vs Quiet (l/v = 30 ms) ---
    print("\n--- Part A: Pixel-to-Escape Selectivity (l/v = 30 ms, exact luminance-matched Cloud) ---")
    part_a_arms: dict[str, Any] = {}
    t_frame_ms = np.array([])
    for ci, cond in enumerate(PART_A_CONDS):
        d2_f, d3_f = _build_frame_sequence(cond, 30.0, l2_r, l3_r, n_frames, chunk_dt_s)
        res_c, t_frame_ms = _run_stimulus(sim, apl, ct1, l2_idx, l3_idx, d2_f, d3_f, track_tensors, 810 + ci)
        # Derived DNa02(L-R)
        dl = np.asarray(res_c["DNa02_L"]["mean_hz"]["vals"])
        dr = np.asarray(res_c["DNa02_R"]["mean_hz"]["vals"])
        dlr = dl - dr
        res_c["DNa02_L_minus_R"] = {"mean": float(dlr.mean()), "sd": float(dlr.std(ddof=1)), "vals": dlr.tolist()}
        part_a_arms[cond] = res_c
        print(
            f"  {cond:18s} | T5a={res_c['T5a']['mean_hz']['mean']:5.2f} LPLC2={res_c['LPLC2_L']['mean_hz']['mean']:5.2f} "
            f"LC4={res_c['LC4_L']['mean_hz']['mean']:5.2f} | DNp01_L={res_c['DNp01_L']['mean_hz']['mean']:5.2f} "
            f"DNp04_L={res_c['DNp04_L']['mean_hz']['mean']:5.2f} DNp06_R={res_c['DNp06_R']['mean_hz']['mean']:5.2f} "
            f"DNp09_L={res_c['DNp09_L']['mean_hz']['mean']:5.2f} | DNa02(L-R)={dlr.mean():+5.2f}"
        )

    # --- PART B: Approach Speed Sweep (l/v curve) ---
    print("\n--- Part B: Approach Speed Sweep (l/v = [10, 20, 40, 80] ms) ---")
    lv_arms: dict[str, Any] = {}
    for li, lv in enumerate(LV_MS_LIST):
        d2_f, d3_f = _build_frame_sequence("Expanding_Loom", lv, l2_r, l3_r, n_frames, chunk_dt_s)
        res_lv, _ = _run_stimulus(sim, apl, ct1, l2_idx, l3_idx, d2_f, d3_f, track_tensors, 850 + li)
        lv_arms[str(int(lv))] = res_lv
        print(
            f"  l/v={int(lv):2d} ms | LPLC2 peak={res_lv['LPLC2_L']['peak_hz']['mean']:5.1f}Hz (TTC={res_lv['LPLC2_L']['first_spk_ms']['ttc_mean_ms']}) | "
            f"LC4 peak={res_lv['LC4_L']['peak_hz']['mean']:5.1f} | DNp01_L peak={res_lv['DNp01_L']['peak_hz']['mean']:5.1f} "
            f"DNp04_L peak={res_lv['DNp04_L']['peak_hz']['mean']:5.1f} DNp06_R peak={res_lv['DNp06_R']['peak_hz']['mean']:5.1f} "
            f"DNp09_L peak={res_lv['DNp09_L']['peak_hz']['mean']:5.1f}"
        )

    # Pre-registered Gate G_5_3a
    lp_vc = _welch(part_a_arms["Expanding_Loom"]["LPLC2_L"]["mean_hz"]["vals"], part_a_arms["Passing_Cloud"]["LPLC2_L"]["mean_hz"]["vals"])
    lp_vs = _welch(part_a_arms["Expanding_Loom"]["LPLC2_L"]["mean_hz"]["vals"], part_a_arms["Shrinking_Shadow"]["LPLC2_L"]["mean_hz"]["vals"])
    dn_tests = {}
    any_dn_beats_both = False
    for dn in ("DNp01_L", "DNp04_L", "DNp06_R"):
        vc = _welch(part_a_arms["Expanding_Loom"][dn]["mean_hz"]["vals"], part_a_arms["Passing_Cloud"][dn]["mean_hz"]["vals"])
        vs = _welch(part_a_arms["Expanding_Loom"][dn]["mean_hz"]["vals"], part_a_arms["Shrinking_Shadow"][dn]["mean_hz"]["vals"])
        dn_tests[dn] = {"loom_vs_cloud": vc, "loom_vs_shrink": vs}
        if vc["diff"] > 0 and vc["p"] < 0.01 and vs["diff"] > 0 and vs["p"] < 0.01:
            any_dn_beats_both = True

    lplc2_ok = bool(lp_vc["diff"] > 0 and lp_vc["p"] < 0.01 and lp_vs["diff"] > 0 and lp_vs["p"] < 0.01)
    g_5_3a = bool(lplc2_ok and any_dn_beats_both)

    out = {
        "experiment": "exp_a5_03_pixel_looming_and_lv",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "stimulus": {"dur_ms": DUR_MS, "t_coll_s": T_COLL_S, "chunk_steps": CHUNK_STEPS, "drive_hz_l2": DRIVE_HZ_L2, "l2_edge_gain": L2_EDGE_GAIN, "drive_hz_l3": DRIVE_HZ_L3},
        "front_door_calibration": ct1_local.FRONT_DOOR_CALIBRATION,
        "ct1_geometry": ct1.stats,
        "part_a": {
            "psth_time_ms": t_frame_ms.tolist(),
            "arms": part_a_arms,
            "tests": {"LPLC2_loom_vs_cloud": lp_vc, "LPLC2_loom_vs_shrink": lp_vs, "downstream_dns": dn_tests},
        },
        "part_b": {"lv_ms_list": LV_MS_LIST, "lv_arms": lv_arms},
        "gates": {
            "lplc2_selective": lplc2_ok,
            "downstream_dn_selective": any_dn_beats_both,
            "G_5_3a_pass": g_5_3a,
            "lplc2_loom_vs_cloud_p": lp_vc["p"],
            "lplc2_loom_vs_shrink_p": lp_vs["p"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_3a VERDICT] pass={g_5_3a} (LPLC2={lplc2_ok}, DN={any_dn_beats_both}) | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
