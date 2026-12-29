"""Arc 5 Option 1 Step B (exp_a5_03c): 2ms-Frame Pixel Looming, PVLP011 Check & l/v Curve.

Uses 2 ms stimulus frame updates (CHUNK_STEPS=20) — 10x finer than exp_a5_03/03b — and
tests whether giant reciprocal inhibitor PVLP011 (idx 125852 right, 130068 left; 4,892 GABA
syn onto left LPLC2) was muting LPLC2_L (0.21 Hz) and hiding Expanding > Shrinking selectivity.

Part A (300 ms pre-adaptation hold + 1.2 s scored motion window, B=8/arm):
  - Passing_Cloud_PreAdapted, Shrinking_Shadow_PreAdapted, Expanding_Loom_PreAdapted (l/v=30 ms)
  - Tested under BOTH:
      * Intact_PVLP011
      * PVLP011_Zeroed (causal check only!)

Part B (2 ms-frame l/v speed sweep [10, 20, 40, 80] ms, N=8/speed):
  Checks whether 2 ms framing restores fast-loom LC4 peak scaling (l/v=10 ms) while preserving
  monotonic TTC proportional to l/v.

Saves:
  - results/arc5/exp_a5_03c_fine_looming_and_pvlp011_check.json
  - results/arc5/exp_a5_03c_fine_looming_and_pvlp011_check.png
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
OUT_JSON = OUT_DIR / "exp_a5_03c_fine_looming_and_pvlp011_check.json"
OUT_PNG = OUT_DIR / "exp_a5_03c_fine_looming_and_pvlp011_check.png"

T5_TYPES = ct1_local.T5_TYPES
CONDS = ["Passing_Cloud_PreAdapted", "Shrinking_Shadow_PreAdapted", "Expanding_Loom_PreAdapted"]
LV_MS_LIST = [10.0, 20.0, 40.0, 80.0]

LT33_IDXS = [47410, 103357]
PVLP011_IDXS = [125852, 130068]

PRE_ADAPT_MS = 300.0
MOTION_MS = 1200.0
T_COLL_MOTION_S = 1.05
CHUNK_STEPS = 20          # 2.0 ms frames!
BIN_FRAMES = 10           # aggregate PSTH into 20 ms display bins (10 x 2 ms)
TAU_L3_FILTER_MS = 45.0
DRIVE_HZ_L2 = ct1_local.L2_SUST_HZ
L2_EDGE_GAIN = ct1_local.L2_EDGE_GAIN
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


def _loom_radius(t_s: float, l_over_v_ms: float = 30.0, t_coll_s: float = T_COLL_MOTION_S) -> float:
    l_over_v_s = l_over_v_ms / 1000.0
    t_ttc = max(t_coll_s - t_s, 0.015)
    return float(min(1.3, 0.08 + 0.14 * math.tan(min(1.42, math.atan(l_over_v_s / t_ttc)))))


def _build_frames(cond: str, lv_ms: float, l2_r: np.ndarray, l3_r: np.ndarray, n_pre: int, n_mot: int, frame_dt_s: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    loom_d2, loom_d3 = [], []
    for fi in range(n_mot):
        t_s = (fi + 0.5) * frame_dt_s
        rad = _loom_radius(t_s, lv_ms)
        loom_d2.append((l2_r <= rad).astype(np.float32))
        loom_d3.append((l3_r <= rad).astype(np.float32))

    zero2 = [np.zeros_like(l2_r, dtype=np.float32) for _ in range(n_pre)]
    zero3 = [np.zeros_like(l3_r, dtype=np.float32) for _ in range(n_pre)]

    if cond == "Expanding_Loom_PreAdapted":
        return zero2 + loom_d2, zero3 + loom_d3
    if cond == "Passing_Cloud_PreAdapted":
        pc2 = [np.full_like(l2_r, float(d.mean()), dtype=np.float32) for d in loom_d2]
        pc3 = [np.full_like(l3_r, float(d.mean()), dtype=np.float32) for d in loom_d3]
        return zero2 + pc2, zero3 + pc3
    if cond == "Shrinking_Shadow_PreAdapted":
        sh2 = list(reversed(loom_d2))
        sh3 = list(reversed(loom_d3))
        hold2 = [sh2[0].copy() for _ in range(n_pre)]
        hold3 = [sh3[0].copy() for _ in range(n_pre)]
        return hold2 + sh2, hold3 + sh3
    raise ValueError(cond)


@torch.no_grad()
def _run_seq(
    sim: LIFSimulator,
    apl,
    ct1: ct1_local.ColumnLocalCT1,
    l2_idx: np.ndarray,
    l3_idx: np.ndarray,
    d2_f: list[np.ndarray],
    d3_f: list[np.ndarray],
    n_pre: int,
    n_mot: int,
    track_t: dict[str, torch.Tensor],
    slow_l3: bool,
    seed: int,
) -> dict[str, Any]:
    B = sim.batch_size
    dt = sim.params.dt
    frame_dt_s = (CHUNK_STEPS * dt) / 1000.0
    n_bins = n_mot // BIN_FRAMES
    bin_dt_s = BIN_FRAMES * frame_dt_s
    t_bin_ms = (np.arange(n_bins) + 0.5) * (bin_dt_s * 1000.0)
    alpha_l3 = 1.0 - math.exp(-(CHUNK_STEPS * dt) / TAU_L3_FILTER_MS)

    poi_all = torch.cat([
        torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64),
        torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64),
    ], dim=0)
    sim.reset_state(); apl.reset(); ct1.reset(); sim.rng.manual_seed(seed)
    prev_d2 = np.zeros(len(l2_idx), dtype=np.float32)
    l3_filt = np.zeros(len(l3_idx), dtype=np.float32)

    psth = {k: np.zeros((n_bins, B), dtype=np.float32) for k in track_t}
    first_ms = {k: np.full(B, np.nan, dtype=np.float32) for k in track_t}
    bin_cnt = {k: torch.zeros(B, device=sim.device) for k in track_t}

    for fi in range(n_pre + n_mot):
        d2, d3 = d2_f[fi], d3_f[fi]
        edge_on = np.clip(d2 - prev_d2, 0.0, 1.0)
        prev_d2 = d2
        if slow_l3:
            l3_filt = l3_filt + alpha_l3 * (d3 - l3_filt)
            d3_eff = l3_filt
        else:
            d3_eff = d3
        r2 = DRIVE_HZ_L2 * (1.0 * d2 + L2_EDGE_GAIN * edge_on)
        r3 = DRIVE_HZ_L3 * d3_eff
        r_vec = np.concatenate([r2, r3], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (len(l2_idx) + len(l3_idx), B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        score = fi >= n_pre
        mi = fi - n_pre
        t_cur_ms = (mi + 0.5) * (frame_dt_s * 1000.0) if score else 0.0
        for _ in range(CHUNK_STEPS):
            apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk); ct1.update(spk)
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
    w = 0.25

    # Panel A: LPLC2_L intact vs PVLP011 zeroed
    ax = axes[0, 0]
    for j, (cname, col, lbl) in enumerate([("Intact_PVLP011", "#2563eb", "Intact PVLP011"), ("PVLP011_Zeroed", "#dc2626", "PVLP011 Zeroed")]):
        m = [res["part_a"][cname]["arms"][c]["LPLC2_L"]["mean_hz"]["mean"] for c in CONDS]
        s = [res["part_a"][cname]["arms"][c]["LPLC2_L"]["mean_hz"]["sd"] for c in CONDS]
        ax.bar(x + (j - 0.5) * 0.34, m, 0.32, yerr=s, capsize=3, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Mean LPLC2_L Rate (Hz ± SD)")
    ax.set_title("A. Causal PVLP011 Check on LPLC2_L (2 ms Frames)", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    # Panel B: DNp01_L & DNp04_L (Intact vs PVLP011 Zeroed)
    ax = axes[0, 1]
    for j, (cname, dn, col, lbl) in enumerate([
        ("Intact_PVLP011", "DNp01_L", "#f59e0b", "DNp01 (Intact)"),
        ("PVLP011_Zeroed", "DNp01_L", "#dc2626", "DNp01 (No PVLP011)"),
        ("Intact_PVLP011", "DNp04_L", "#0ea5e9", "DNp04 (Intact)"),
        ("PVLP011_Zeroed", "DNp04_L", "#059669", "DNp04 (No PVLP011)"),
    ]):
        m = [res["part_a"][cname]["arms"][c][dn]["mean_hz"]["mean"] for c in CONDS]
        s = [res["part_a"][cname]["arms"][c][dn]["mean_hz"]["sd"] for c in CONDS]
        ax.bar(x + (j - 1.5) * 0.20, m, 0.19, yerr=s, capsize=2, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Mean DN Rate (Hz ± SD)")
    ax.set_title("B. Escape DNs: Cloud vs Shrinking vs Expanding", fontweight="bold")
    ax.legend(fontsize=7.3); ax.grid(axis="y", alpha=0.25)

    # Panel C: 2 ms l/v Curve (Peak Hz)
    ax = axes[1, 0]
    xl = np.arange(len(LV_MS_LIST))
    lvs = [str(int(v)) for v in LV_MS_LIST]
    for k, lbl, c in [("LPLC2_L", "LPLC2_L", "#2563eb"), ("LC4_L", "LC4_L", "#0d9488"), ("DNp01_L", "DNp01_L (GF)", "#dc2626"), ("DNp04_L", "DNp04_L", "#ea580c"), ("DNp06_R", "DNp06_R", "#059669")]:
        m = [res["part_b"]["lv_arms"][lv][k]["peak_hz"]["mean"] for lv in lvs]
        s = [res["part_b"]["lv_arms"][lv][k]["peak_hz"]["sd"] for lv in lvs]
        ax.errorbar(xl, m, yerr=s, marker="o", lw=1.9, capsize=2.5, color=c, label=lbl)
    ax.set_xticks(xl); ax.set_xticklabels([f"{int(v)} ms" for v in LV_MS_LIST])
    ax.set_xlabel("Approach Parameter l/v (Fast → Slow)")
    ax.set_ylabel("Peak 20ms-Bin Rate (Hz ± SD)")
    ax.set_title(f"C. 2 ms-Frame l/v Curve ({res['part_b']['condition_used']})", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(alpha=0.25)

    # Panel D: TTC vs l/v
    ax = axes[1, 1]
    for k, lbl, c in [("LPLC2_L", "LPLC2_L TTC", "#2563eb"), ("DNp01_L", "DNp01_L (GF) TTC", "#dc2626"), ("DNp04_L", "DNp04_L TTC", "#ea580c")]:
        ys = [res["part_b"]["lv_arms"][lv][k]["first_spk_ms"]["ttc_mean_ms"] for lv in lvs]
        valid = [(xi, y) for xi, y in zip(LV_MS_LIST, ys) if y is not None]
        if valid:
            ax.plot([p[0] for p in valid], [p[1] for p in valid], marker="s", lw=2.0, color=c, label=lbl)
    ax.axhline(0.0, color="#111827", ls="--", lw=1.0, label="Collision (TTC=0)")
    ax.set_xlabel("Approach Parameter l/v (ms)")
    ax.set_ylabel("First-Spike Time Before Collision (ms)")
    ax.set_title("D. Collision Timing Scaling (TTC ∝ l/v)", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(alpha=0.25)

    g = res["gates"]
    fig.suptitle(
        f"Arc 5 Option 1 Step B (exp_a5_03c) — 2 ms Looming & PVLP011 Causal Check | "
        f"Intact PASS={g['Intact_PVLP011_pass']} | NoPVLP011 PASS={g['PVLP011_Zeroed_pass']}",
        fontsize=10.8, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow-l3", action="store_true")
    ap.add_argument("--ct1-gain", type=float, default=0.25)
    ap.add_argument("--drop-lt33", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Option 1 Step B (exp_a5_03c): 2ms Looming & PVLP011 ({device}) | slow_l3={args.slow_l3} ct1_gain={args.ct1_gain} drop_lt33={args.drop_lt33} ===")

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

    df_con_raw = pd.read_parquet(data_dir / "Connectivity_783.parquet")
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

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

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    B = 8
    n_pre = int(round(PRE_ADAPT_MS / lif.dt)) // CHUNK_STEPS
    n_mot = int(round(MOTION_MS / lif.dt)) // CHUNK_STEPS
    frame_dt_s = (CHUNK_STEPS * lif.dt) / 1000.0
    base_zero = [apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX] + (LT33_IDXS if args.drop_lt33 else [])

    part_a_res: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for cname, extra_zero in [("Intact_PVLP011", []), ("PVLP011_Zeroed", PVLP011_IDXS)]:
        print(f"\n--- Part A: {cname} (2 ms frames, 300 ms pre-adapt + 1.2 s motion) ---")
        conn = load_flywire_version(data_dir, version="783", w_syn=0.275, device=device, zero_out_pre_indices=base_zero + extra_zero, repair_al_nt_signs=True)
        sim = LIFSimulator(conn.n_neurons, B, conn.W_csr, params=lif, device=device, seed=1101, tau_m_vec=None)
        apl = rv4.FullConnectomeGradedAPL(conn.n_neurons, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
        ct1 = ct1_local.ColumnLocalCT1(
            B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
            w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
            sigma=0.08, r_col=0.16, ct1_gain=args.ct1_gain, device=device,
        )
        arms_c = {}
        for ci, cond in enumerate(CONDS):
            d2_f, d3_f = _build_frames(cond, 30.0, l2_r, l3_r, n_pre, n_mot, frame_dt_s)
            rec = _run_seq(sim, apl, ct1, l2_idx, l3_idx, d2_f, d3_f, n_pre, n_mot, track_t, args.slow_l3, 1110 + ci)
            arms_c[cond] = rec
            print(
                f"  {cond:28s} | T5a={rec['T5a']['mean_hz']['mean']:4.2f} LPLC2={rec['LPLC2_L']['mean_hz']['mean']:4.2f} "
                f"LC4={rec['LC4_L']['mean_hz']['mean']:4.2f} | DNp01={rec['DNp01_L']['mean_hz']['mean']:4.2f} "
                f"DNp04={rec['DNp04_L']['mean_hz']['mean']:4.2f} DNp06_R={rec['DNp06_R']['mean_hz']['mean']:4.2f}"
            )
        lp_vc = _welch(arms_c["Expanding_Loom_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"], arms_c["Passing_Cloud_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"])
        lp_vs = _welch(arms_c["Expanding_Loom_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"], arms_c["Shrinking_Shadow_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"])
        dn_tests = {}
        dn_ok = False
        for dn in ("DNp01_L", "DNp04_L", "DNp06_R"):
            vc = _welch(arms_c["Expanding_Loom_PreAdapted"][dn]["mean_hz"]["vals"], arms_c["Passing_Cloud_PreAdapted"][dn]["mean_hz"]["vals"])
            vs = _welch(arms_c["Expanding_Loom_PreAdapted"][dn]["mean_hz"]["vals"], arms_c["Shrinking_Shadow_PreAdapted"][dn]["mean_hz"]["vals"])
            dn_tests[dn] = {"loom_vs_cloud": vc, "loom_vs_shrink": vs}
            if vc["diff"] > 0 and vc["p"] < 0.01 and vs["diff"] > 0 and vs["p"] < 0.01:
                dn_ok = True
        lp_ok = bool(lp_vc["diff"] > 0 and lp_vc["p"] < 0.01 and lp_vs["diff"] > 0 and lp_vs["p"] < 0.01)
        part_a_res[cname] = {"arms": arms_c, "tests": {"LPLC2_loom_vs_cloud": lp_vc, "LPLC2_loom_vs_shrink": lp_vs, "downstream_dns": dn_tests}, "lplc2_selective": lp_ok, "dn_selective": dn_ok}
        gates[f"{cname}_pass"] = bool(lp_ok and dn_ok)
        del sim, apl, ct1, conn
        torch.cuda.empty_cache()

    # Part B: 2 ms-frame l/v curve using PVLP011_Zeroed if it passed else Intact_PVLP011
    part_b_cond = "PVLP011_Zeroed" if (gates["PVLP011_Zeroed_pass"] and not gates["Intact_PVLP011_pass"]) else "Intact_PVLP011"
    extra_b = PVLP011_IDXS if part_b_cond == "PVLP011_Zeroed" else []
    print(f"\n--- Part B: 2 ms-Frame l/v Speed Sweep ({part_b_cond}) ---")
    conn_b = load_flywire_version(data_dir, version="783", w_syn=0.275, device=device, zero_out_pre_indices=base_zero + extra_b, repair_al_nt_signs=True)
    sim_b = LIFSimulator(conn_b.n_neurons, B, conn_b.W_csr, params=lif, device=device, seed=1151, tau_m_vec=None)
    apl_b = rv4.FullConnectomeGradedAPL(conn_b.n_neurons, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    ct1_b = ct1_local.ColumnLocalCT1(
        B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
        w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
        sigma=0.08, r_col=0.16, ct1_gain=args.ct1_gain, device=device,
    )
    lv_arms = {}
    for li, lv in enumerate(LV_MS_LIST):
        d2_f, d3_f = _build_frames("Expanding_Loom_PreAdapted", lv, l2_r, l3_r, n_pre, n_mot, frame_dt_s)
        rec = _run_seq(sim_b, apl_b, ct1_b, l2_idx, l3_idx, d2_f, d3_f, n_pre, n_mot, track_t, args.slow_l3, 1160 + li)
        lv_arms[str(int(lv))] = rec
        print(
            f"  l/v={int(lv):2d} ms | LPLC2 pk={rec['LPLC2_L']['peak_hz']['mean']:4.1f} (TTC={rec['LPLC2_L']['first_spk_ms']['ttc_mean_ms']}) | "
            f"LC4 pk={rec['LC4_L']['peak_hz']['mean']:4.1f} | DNp01 pk={rec['DNp01_L']['peak_hz']['mean']:4.1f} (TTC={rec['DNp01_L']['first_spk_ms']['ttc_mean_ms']}) | "
            f"DNp04 pk={rec['DNp04_L']['peak_hz']['mean']:5.1f}"
        )

    out = {
        "experiment": "exp_a5_03c_fine_looming_and_pvlp011_check",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "config": {"slow_l3": bool(args.slow_l3), "ct1_gain": float(args.ct1_gain), "drop_lt33": bool(args.drop_lt33), "chunk_steps": CHUNK_STEPS, "frame_ms": CHUNK_STEPS * 0.1},
        "front_door_calibration": ct1_local.FRONT_DOOR_CALIBRATION,
        "part_a": part_a_res,
        "part_b": {"condition_used": part_b_cond, "lv_ms_list": LV_MS_LIST, "lv_arms": lv_arms},
        "gates": gates,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_3a_opt1 VERDICT] {json.dumps(gates)} | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
