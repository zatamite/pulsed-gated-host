"""Arc 5.5 Stage 2 (Gates G_5_5_2a & G_5_5_2b): Adapting-L2 + Shunting T5 Pixel Looming & l/v Curve.

ZERO VPN shortcuts, W_csr 100% untouched (min_w=1, @torch.no_grad()), true-to-Drosophila:
  - Adapting high-pass L2 OFF (Clark et al. 2011; Silies et al. 2013) + sustained slow L3
  - T5 GABA/GluCla conductance shunting + dendritic Ca2+ amplification (Groschner et al. 2022)
  - All other 132,634 neurons untouched bit-exact Shiu LIF!

Part A (300 ms pre-adapt + 1.2 s scored motion window, 2 ms frames, B=8/arm):
  - Passing_Cloud_PreAdapted (exact luminance-matched)
  - Shrinking_Shadow_PreAdapted
  - Expanding_Loom_PreAdapted (l/v=30 ms)

Part B (2 ms-frame l/v Speed Sweep [10, 20, 40, 80] ms, N=8/speed):
  Checks BOTH whether adapting high-pass L2 flips LC4 to biological velocity tuning
  (stronger for faster looms!) AND whether canonical TTC proportional to l/v holds.

Saves:
  - results/arc5_5/exp_a5_5_02_shunting_pixel_looming.json
  - results/arc5_5/exp_a5_5_02_shunting_pixel_looming.png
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
for sub in ("", "experiments/arc3", "experiments/arc4", "experiments/arc5", "experiments/arc5_5"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import ct1_local
import riverbed_v4 as rv4
import t5_shunting_engine as t5e
from src.neurons import LIFParams

OUT_DIR = REPO_ROOT / "results" / "arc5_5"
AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"
OUT_JSON = OUT_DIR / "exp_a5_5_02_shunting_pixel_looming.json"
OUT_PNG = OUT_DIR / "exp_a5_5_02_shunting_pixel_looming.png"

T5_TYPES = ct1_local.T5_TYPES
CONDS = ["Passing_Cloud_PreAdapted", "Shrinking_Shadow_PreAdapted", "Expanding_Loom_PreAdapted"]
LV_MS_LIST = [10.0, 20.0, 40.0, 80.0]

PRE_ADAPT_MS = 300.0
MOTION_MS = 1200.0
T_COLL_MOTION_S = 1.05
CHUNK_STEPS = 20          # 2.0 ms frames
BIN_FRAMES = 10           # 20 ms display bins
TAU_L3_FILTER_MS = 45.0
DRIVE_HZ_L3 = ct1_local.L3_HZ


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


def _loom_radius(t_s: float, lv_ms: float = 30.0) -> float:
    t_ttc = max(T_COLL_MOTION_S - t_s, 0.015)
    return float(min(1.3, 0.08 + 0.14 * math.tan(min(1.42, math.atan((lv_ms / 1000.0) / t_ttc)))))


def _build_frames(cond: str, lv_ms: float, l2_r: np.ndarray, l3_r: np.ndarray, n_pre: int, n_mot: int, frame_dt_s: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    loom_d2, loom_d3 = [], []
    for fi in range(n_mot):
        rad = _loom_radius((fi + 0.5) * frame_dt_s, lv_ms)
        loom_d2.append((l2_r <= rad).astype(np.float32))
        loom_d3.append((l3_r <= rad).astype(np.float32))
    z2 = [np.zeros_like(l2_r, dtype=np.float32) for _ in range(n_pre)]
    z3 = [np.zeros_like(l3_r, dtype=np.float32) for _ in range(n_pre)]
    if cond == "Expanding_Loom_PreAdapted":
        return z2 + loom_d2, z3 + loom_d3
    if cond == "Passing_Cloud_PreAdapted":
        return z2 + [np.full_like(l2_r, float(d.mean())) for d in loom_d2], z3 + [np.full_like(l3_r, float(d.mean())) for d in loom_d3]
    sh2, sh3 = list(reversed(loom_d2)), list(reversed(loom_d3))
    return [sh2[0].copy() for _ in range(n_pre)] + sh2, [sh3[0].copy() for _ in range(n_pre)] + sh3


@torch.no_grad()
def _run_seq(
    sim: t5e.T5ShuntingSimulator,
    apl,
    ct1: t5e.ColumnLocalCT1T5Split,
    l2_idx: np.ndarray,
    l3_idx: np.ndarray,
    d2_f: list[np.ndarray],
    d3_f: list[np.ndarray],
    n_pre: int,
    n_mot: int,
    track_t: dict[str, torch.Tensor],
    seed: int,
) -> dict[str, Any]:
    B = sim.batch_size
    dt = sim.params.dt
    frame_dt_s = (CHUNK_STEPS * dt) / 1000.0
    n_bins = n_mot // BIN_FRAMES
    bin_dt_s = BIN_FRAMES * frame_dt_s
    t_bin_ms = (np.arange(n_bins) + 0.5) * (bin_dt_s * 1000.0)
    alpha_l3 = 1.0 - math.exp(-(CHUNK_STEPS * dt) / TAU_L3_FILTER_MS)
    l2_flt = t5e.AdaptingL2Filter(len(l2_idx), frame_ms=CHUNK_STEPS * dt)
    l3_filt = np.zeros(len(l3_idx), dtype=np.float32)

    poi_all = torch.cat([
        torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64),
        torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64),
    ], dim=0)
    sim.reset_state(); apl.reset(); ct1.reset(); l2_flt.reset(); sim.rng.manual_seed(seed)
    psth = {k: np.zeros((n_bins, B), dtype=np.float32) for k in track_t}
    first_ms = {k: np.full(B, np.nan, dtype=np.float32) for k in track_t}
    bin_cnt = {k: torch.zeros(B, device=sim.device) for k in track_t}

    for fi in range(n_pre + n_mot):
        r2 = l2_flt.step(d2_f[fi])
        l3_filt = l3_filt + alpha_l3 * (d3_f[fi] - l3_filt)
        r3 = DRIVE_HZ_L3 * l3_filt
        r_vec = np.concatenate([r2, r3], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (len(l2_idx) + len(l3_idx), B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        score = fi >= n_pre
        mi = fi - n_pre
        t_cur_ms = (mi + 0.5) * (frame_dt_s * 1000.0) if score else 0.0
        for _ in range(CHUNK_STEPS):
            apl.inject_into_g(sim.g)
            ct1.apply_to_sim(sim)
            spk = sim.step(pi, pp)
            apl.update(spk)
            ct1.update(spk)
            if score:
                sf = spk.to(torch.float32)
                for k, t_i in track_t.items():
                    m = sf.index_select(0, t_i).mean(0)
                    bin_cnt[k].add_(m)
                    hit = (m > 0.0).cpu().numpy()
                    upd = np.isnan(first_ms[k]) & hit
                    first_ms[k][upd] = t_cur_ms
        if score and ((mi + 1) % BIN_FRAMES == 0):
            bi = mi // BIN_FRAMES
            for k in track_t:
                psth[k][bi] = (bin_cnt[k] / bin_dt_s).cpu().numpy()
                bin_cnt[k].zero_()

    rec: dict[str, Any] = {}
    for k in track_t:
        mv = psth[k].mean(axis=0)
        pv = psth[k].max(axis=0)
        lv = first_ms[k][np.isfinite(first_ms[k])]
        ttc = (T_COLL_MOTION_S * 1000.0) - lv
        rec[k] = {
            "mean_hz": {"mean": float(mv.mean()), "sd": float(mv.std(ddof=1)), "vals": mv.tolist()},
            "peak_hz": {"mean": float(pv.mean()), "sd": float(pv.std(ddof=1)), "vals": pv.tolist()},
            "first_spk_ms": {"n_fired": int(lv.size), "mean": float(lv.mean()) if lv.size else None, "ttc_mean_ms": float(ttc.mean()) if ttc.size else None},
            "psth_hz": psth[k].mean(axis=1).tolist(),
        }
    dlr = np.asarray(rec["DNa02_L"]["mean_hz"]["vals"]) - np.asarray(rec["DNa02_R"]["mean_hz"]["vals"])
    rec["DNa02_L_minus_R"] = {"mean": float(dlr.mean()), "sd": float(dlr.std(ddof=1)), "vals": dlr.tolist()}
    rec["_t_bin_ms"] = t_bin_ms.tolist()
    return rec


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=140)
    fig.patch.set_facecolor("white")
    x = np.arange(3)
    lbls = ["Passing\nCloud", "Shrinking\n(Pre-Adapt)", "Expanding\nLoom"]
    w = 0.20

    ax = axes[0, 0]
    for j, (k, l, c) in enumerate([("T5a", "T5a", "#f59e0b"), ("LPLC2_L", "LPLC2_L", "#2563eb"), ("LC4_L", "LC4_L", "#0d9488"), ("DNp09_L", "DNp09_L", "#7c3aed")]):
        m = [res["part_a"]["arms"][cn][k]["mean_hz"]["mean"] for cn in CONDS]
        s = [res["part_a"]["arms"][cn][k]["mean_hz"]["sd"] for cn in CONDS]
        ax.bar(x + (j - 1.5) * w, m, w, yerr=s, capsize=2, color=c, label=l)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Mean Rate (Hz ± SD)")
    ax.set_title("A. Adapting-L2 + Shunting T5: Visual Selectivity", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    for j, (k, l, c) in enumerate([("DNp01_L", "DNp01_L (GF)", "#dc2626"), ("DNp04_L", "DNp04_L", "#ea580c"), ("DNp06_R", "DNp06_R", "#059669"), ("DNa02_L_minus_R", "DNa02(L−R)", "#64748b")]):
        m = [res["part_a"]["arms"][cn][k]["mean_hz"]["mean"] if k != "DNa02_L_minus_R" else res["part_a"]["arms"][cn][k]["mean"] for cn in CONDS]
        s = [res["part_a"]["arms"][cn][k]["mean_hz"]["sd"] if k != "DNa02_L_minus_R" else res["part_a"]["arms"][cn][k]["sd"] for cn in CONDS]
        ax.bar(x + (j - 1.5) * w, m, w, yerr=s, capsize=2, color=c, label=l)
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Hz")
    ax.set_title("B. Downstream Escape & Steering DNs", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    xl = np.arange(len(LV_MS_LIST))
    lvs = [str(int(v)) for v in LV_MS_LIST]
    for k, l, c in [("LPLC2_L", "LPLC2_L", "#2563eb"), ("LC4_L", "LC4_L", "#0d9488"), ("DNp01_L", "DNp01_L (GF)", "#dc2626"), ("DNp04_L", "DNp04_L", "#ea580c"), ("DNp06_R", "DNp06_R", "#059669")]:
        m = [res["part_b"]["lv_arms"][lv][k]["peak_hz"]["mean"] for lv in lvs]
        s = [res["part_b"]["lv_arms"][lv][k]["peak_hz"]["sd"] for lv in lvs]
        ax.errorbar(xl, m, yerr=s, marker="o", lw=1.9, capsize=2.5, color=c, label=l)
    ax.set_xticks(xl); ax.set_xticklabels([f"{int(v)} ms" for v in LV_MS_LIST])
    ax.set_xlabel("Approach Parameter l/v (Fast → Slow)")
    ax.set_ylabel("Mean Per-Lane Peak 20ms-Bin Rate (Hz ± SD)")
    ax.set_title("C. Adapting-L2 l/v Velocity Curve (Check LC4 Flip!)", fontweight="bold")
    ax.legend(fontsize=7.4); ax.grid(alpha=0.25)

    ax = axes[1, 1]
    for k, l, c in [("LPLC2_L", "LPLC2_L TTC", "#2563eb"), ("LC4_L", "LC4_L TTC", "#0d9488"), ("DNp01_L", "DNp01_L TTC", "#dc2626"), ("DNp04_L", "DNp04_L TTC", "#ea580c")]:
        ys = [res["part_b"]["lv_arms"][lv][k]["first_spk_ms"]["ttc_mean_ms"] for lv in lvs]
        valid = [(xi, y) for xi, y in zip(LV_MS_LIST, ys) if y is not None]
        if valid:
            ax.plot([p[0] for p in valid], [p[1] for p in valid], marker="s", lw=2.0, color=c, label=l)
    ax.axhline(0.0, color="#111827", ls="--", lw=1.0, label="Collision (TTC=0)")
    ax.set_xlabel("Approach Parameter l/v (ms)")
    ax.set_ylabel("First-Spike Time Before Collision (ms)")
    ax.set_title("D. Collision Timing Scaling (TTC ∝ l/v)", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(alpha=0.25)

    g = res["gates"]
    fig.suptitle(
        f"Arc 5.5 Stage 2 (exp_a5_5_02) — Adapting-L2 + {res['config']['mode']} (bshift={res['config']['bouton_shift']}) | "
        f"G_5_5_2a(LPLC2)={g['G_5_5_2a_lplc2_pass']} (ratio={g['lplc2_exp_over_shrink']:.2f}x) | G_5_5_2b(DN)={g['G_5_5_2b_dn_pass']}",
        fontsize=10.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["additive", "shunting", "shunting_ca"], default="shunting_ca")
    ap.add_argument("--g-exc-scale", type=float, default=1.0)
    ap.add_argument("--g-inh-scale", type=float, default=1.0)
    ap.add_argument("--k-ca", type=float, default=1.5)
    ap.add_argument("--v-half", type=float, default=-48.0)
    ap.add_argument("--v-slope", type=float, default=2.0)
    ap.add_argument("--ct1-gain", type=float, default=0.45)
    ap.add_argument("--bouton-shift", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5.5 Stage 2 (exp_a5_5_02): Adapting-L2 + {args.mode} Looming ({device}) ===")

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
    df_comp = pd.read_csv(data_dir / "Completeness_783.csv", index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    all_t5_idx = sorted(i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") in T5_TYPES)
    df_con = pd.read_parquet(data_dir / "Connectivity_783.parquet")
    pre_r = df_con["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con["Excitatory x Connectivity"].to_numpy(np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    base_zero = [apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX]
    W_non_t5, W_t5_exc, W_t5_inh, split_stats = t5e.build_split_t5_matrices(
        pre_r, post_r, cnt_r, len(idx_to_rid), all_t5_idx, lif.w_syn, base_zero, device
    )
    tm_uv = ct1_local.build_left_eye_tm_uv(pre_r, post_r, cnt_r, idx_to_rid, id_to_ct, id_to_side, l2_arr, l3_arr)
    track_groups = {
        **{st: [int(r[0]) for r in ret["t5_left_uv"][st]] for st in T5_TYPES},
        "LPLC2_L": list(inv["LPLC2"]["left_idx"]),
        "LC4_L": list(inv["LC4"]["left_idx"]),
        "DNp01_L": list(inv["DNp01"]["left_idx"]),
        "DNp04_L": list(inv["DNp04"]["left_idx"]),
        "DNp06_L": list(inv["DNp06"]["left_idx"]),
        "DNp06_R": list(inv["DNp06"]["right_idx"]),
        "DNp09_L": list(inv["DNp09"]["left_idx"]),
        "DNa02_L": list(inv["DNa02"]["left_idx"]),
        "DNa02_R": list(inv["DNa02"]["right_idx"]),
    }
    track_t = {k: torch.tensor(v, dtype=torch.int64, device=device) for k, v in track_groups.items()}
    B = 8
    n_pre = int(round(PRE_ADAPT_MS / lif.dt)) // CHUNK_STEPS
    n_mot = int(round(MOTION_MS / lif.dt)) // CHUNK_STEPS
    frame_dt_s = (CHUNK_STEPS * lif.dt) / 1000.0

    sim = t5e.T5ShuntingSimulator(
        len(idx_to_rid), B, W_non_t5, W_t5_exc, W_t5_inh, all_t5_idx,
        mode=args.mode, params=lif, e_exc=0.0, e_inh=-58.0,
        g_exc_scale=args.g_exc_scale, g_inh_scale=args.g_inh_scale,
        k_ca=args.k_ca, v_half=args.v_half, v_slope=args.v_slope,
        device=device, seed=1301,
    )
    apl = rv4.FullConnectomeGradedAPL(len(idx_to_rid), B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    ct1 = t5e.ColumnLocalCT1T5Split(
        B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"], all_t5_idx,
        w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, sigma=0.08, r_col=0.16,
        ct1_gain=args.ct1_gain, bouton_shift=args.bouton_shift, device=device,
    )

    print("\n--- Part A: Cloud vs Shrinking vs Expanding (l/v = 30 ms, 2 ms frames) ---")
    part_a_arms = {}
    for ci, cond in enumerate(CONDS):
        d2_f, d3_f = _build_frames(cond, 30.0, l2_r, l3_r, n_pre, n_mot, frame_dt_s)
        rec = _run_seq(sim, apl, ct1, l2_idx, l3_idx, d2_f, d3_f, n_pre, n_mot, track_t, 1310 + ci)
        part_a_arms[cond] = rec
        print(
            f"  {cond:28s} | T5a={rec['T5a']['mean_hz']['mean']:5.2f} LPLC2={rec['LPLC2_L']['mean_hz']['mean']:5.2f} "
            f"LC4={rec['LC4_L']['mean_hz']['mean']:5.2f} | DNp01={rec['DNp01_L']['mean_hz']['mean']:5.2f} "
            f"DNp04={rec['DNp04_L']['mean_hz']['mean']:5.2f} DNp06_R={rec['DNp06_R']['mean_hz']['mean']:5.2f} "
            f"| DNa02(L-R)={rec['DNa02_L_minus_R']['mean']:+5.2f}"
        )

    print("\n--- Part B: 2 ms-Frame l/v Speed Sweep (Adapting L2 + Shunting T5) ---")
    lv_arms = {}
    for li, lv in enumerate(LV_MS_LIST):
        d2_f, d3_f = _build_frames("Expanding_Loom_PreAdapted", lv, l2_r, l3_r, n_pre, n_mot, frame_dt_s)
        rec = _run_seq(sim, apl, ct1, l2_idx, l3_idx, d2_f, d3_f, n_pre, n_mot, track_t, 1350 + li)
        lv_arms[str(int(lv))] = rec
        print(
            f"  l/v={int(lv):2d} ms | LPLC2 pk={rec['LPLC2_L']['peak_hz']['mean']:4.1f} (TTC={rec['LPLC2_L']['first_spk_ms']['ttc_mean_ms']}) | "
            f"LC4 pk={rec['LC4_L']['peak_hz']['mean']:4.1f} | DNp01 pk={rec['DNp01_L']['peak_hz']['mean']:4.1f} (TTC={rec['DNp01_L']['first_spk_ms']['ttc_mean_ms']}) | "
            f"DNp04 pk={rec['DNp04_L']['peak_hz']['mean']:5.1f}"
        )

    lp_vc = _welch(part_a_arms["Expanding_Loom_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"], part_a_arms["Passing_Cloud_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"])
    lp_vs = _welch(part_a_arms["Expanding_Loom_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"], part_a_arms["Shrinking_Shadow_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"])
    lp_ratio = float(lp_vs["a_mean"] / max(lp_vs["b_mean"], 1e-6))
    g_2a = bool(lp_vc["diff"] > 0 and lp_vc["p"] < 0.01 and lp_vs["diff"] > 0 and lp_vs["p"] < 0.01 and lp_ratio >= 1.5)

    dn_tests = {}
    g_2b = False
    for dn in ("DNp01_L", "DNp04_L", "DNp06_R"):
        vc = _welch(part_a_arms["Expanding_Loom_PreAdapted"][dn]["mean_hz"]["vals"], part_a_arms["Passing_Cloud_PreAdapted"][dn]["mean_hz"]["vals"])
        vs = _welch(part_a_arms["Expanding_Loom_PreAdapted"][dn]["mean_hz"]["vals"], part_a_arms["Shrinking_Shadow_PreAdapted"][dn]["mean_hz"]["vals"])
        dn_tests[dn] = {"loom_vs_cloud": vc, "loom_vs_shrink": vs}
        if vc["diff"] > 0 and vc["p"] < 0.01 and vs["diff"] > 0 and vs["p"] < 0.01:
            g_2b = True

    out = {
        "experiment": "exp_a5_5_02_shunting_pixel_looming",
        "connectome": "flywire_v783_minw1_W_csr_UNTOUCHED",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "config": vars(args),
        "front_door_disclosure": {
            "l2_filter": "AdaptingL2Filter (high-pass transient OFF, Clark et al. 2011 / Silies et al. 2013)",
            "l2_peak_hz": t5e.L2_PEAK_HZ,
            "l2_tonic_hz": t5e.L2_TONIC_HZ,
            "l2_tau_adapt_ms": t5e.L2_TAU_ADAPT_MS,
            "l3_hz": DRIVE_HZ_L3,
            "l3_tau_filter_ms": TAU_L3_FILTER_MS,
            "w_csr_modified": False,
        },
        "t5_split_conservation": split_stats,
        "ct1_stats": ct1.stats,
        "part_a": {"arms": part_a_arms, "tests": {"LPLC2_loom_vs_cloud": lp_vc, "LPLC2_loom_vs_shrink": lp_vs, "downstream_dns": dn_tests}},
        "part_b": {"lv_ms_list": LV_MS_LIST, "lv_arms": lv_arms},
        "gates": {"G_5_5_2a_lplc2_pass": g_2a, "lplc2_exp_over_shrink": lp_ratio, "G_5_5_2b_dn_pass": g_2b},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_5_2 VERDICT] {json.dumps(out['gates'])} | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
