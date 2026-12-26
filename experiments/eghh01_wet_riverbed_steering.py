"""EGHH Milestone A (eghh01): Wet Riverbed & FDR-Controlled MBON->DN Steering (FlyWire v783).

Tests 6 arousal regimes on the repaired FlyWire v783 connectome (ZERO autograd,
@torch.no_grad(), zero edits to Arc 1 THEORY.md or PGHH_Master_Lab_Log.md):
  - dry_0.00 : sigma=0.00 (dry riverbed control)
  - wb_0.35  : whole-brain sigma=0.35 mV/sqrt(ms)
  - wb_0.50  : whole-brain sigma=0.50 mV/sqrt(ms)
  - wb_0.65  : whole-brain sigma=0.65 mV/sqrt(ms)
  - ds_0.50  : downstream-only sigma=0.50 (excludes KC & MBON)
  - ds_0.70  : downstream-only sigma=0.70 (excludes KC & MBON)

Per regime:
  1. Spontaneous flow stability (B=1, 1,000 ms, ZERO sensory input)
  2. Realistic N=8 MBON->DN/MN steering (B=32 = 4 arms x 8 flies, Odor A 150 Hz, x0.5/x1.5 carving)
     with Benjamini-Hochberg FDR (q<0.05) + split-half CV population DN projection
  3. Innate Sugar/Bitter MN9_L reflex check (B=2, 1,000 ms)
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version, split_connectome
from src.mb_plasticity import GradedAPLFeedback
from src.neurons import LIFParams, LIFSimulator

REGIMES = [
    ("dry_0.00", 0.00, "all"),
    ("wb_0.35", 0.35, "all"),
    ("wb_0.50", 0.50, "all"),
    ("wb_0.65", 0.65, "all"),
    ("ds_0.50", 0.50, "downstream"),
    ("ds_0.70", 0.70, "downstream"),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EGHH Milestone A (eghh01): Wet Riverbed & DN Steering")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--odor-hz", type=float, default=150.0)
    ap.add_argument("--dep-scale", type=float, default=0.5)
    ap.add_argument("--pot-scale", type=float, default=1.5)
    ap.add_argument("--sim-ms", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="v783")
    return ap.parse_args()


def _welch_p_d(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    ma, mb = float(a.mean()), float(b.mean())
    diff = ma - mb
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 0.0))
    if psd < 1e-12:
        return (1.0 if abs(diff) < 1e-12 else 0.0), (0.0 if abs(diff) < 1e-12 else (float("inf") if diff > 0 else float("-inf"))), diff
    # Avoid scipy catastrophic cancellation when both arrays are nearly constant
    if va < 1e-18 and vb < 1e-18:
        return (1.0 if abs(diff) < 1e-12 else 0.0), diff / psd, diff
    res = sp_stats.ttest_ind(a, b, equal_var=False)
    p = float(res.pvalue) if math.isfinite(float(res.pvalue)) else (1.0 if abs(diff) < 1e-12 else 0.0)
    return p, diff / psd, diff


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m, 0, -1):
        i = int(order[rank - 1])
        val = min(prev, pvals[i] * m / rank)
        q[i] = val
        prev = val
    return [float(x) for x in q.tolist()]


def _analyze_pool(
    arr: np.ndarray,
    idxs: list[int],
    idx_to_rid: list[str],
    id_to_ct: dict[str, str],
    id_to_side: dict[str, str],
) -> dict[str, Any]:
    # Lanes: 0..7 Real_Shock | 8..15 Real_Reward | 16..23 Shuf_Shock | 24..31 Shuf_Reward
    active_k: list[int] = []
    p_rs_list: list[float] = []
    p_shf_list: list[float] = []
    p_rvs_list: list[float] = []
    meta: list[dict[str, Any]] = []

    for k, nidx in enumerate(idxs):
        s_sh = arr[k, 0:8]
        s_rw = arr[k, 8:16]
        s_ss = arr[k, 16:24]
        s_sr = arr[k, 24:32]
        if max(float(s_sh.mean()), float(s_rw.mean()), float(s_ss.mean()), float(s_sr.mean())) < 1.0:
            continue
        active_k.append(k)
        p_rs, d_rs, dr_rs = _welch_p_d(s_rw, s_sh)
        p_shf, d_shf, dr_shf = _welch_p_d(s_sr, s_ss)
        p_rvs, d_rvs, dr_rvs = _welch_p_d(s_rw, s_sr)
        rid = idx_to_rid[nidx]
        p_rs_list.append(p_rs)
        p_shf_list.append(p_shf)
        p_rvs_list.append(p_rvs)
        meta.append({
            "idx": int(nidx),
            "cell_type": id_to_ct.get(rid, "?"),
            "side": id_to_side.get(rid, "?"),
            "shk_mean": float(s_sh.mean()), "shk_sd": float(s_sh.std(ddof=1)),
            "rew_mean": float(s_rw.mean()), "rew_sd": float(s_rw.std(ddof=1)),
            "shf_shk_mean": float(s_ss.mean()), "shf_shk_sd": float(s_ss.std(ddof=1)),
            "shf_rew_mean": float(s_sr.mean()), "shf_rew_sd": float(s_sr.std(ddof=1)),
            "dr_real": float(dr_rs), "p_real": float(p_rs), "d_real": float(d_rs),
            "dr_shuf": float(dr_shf), "p_shuf": float(p_shf), "d_shuf": float(d_shf),
            "dr_rew_vs_shf": float(dr_rvs), "p_rew_vs_shf": float(p_rvs), "d_rew_vs_shf": float(d_rvs),
        })

    q_rs = _bh_fdr(p_rs_list)
    q_shf = _bh_fdr(p_shf_list)
    q_rvs = _bh_fdr(p_rvs_list)
    for m, qr, qs, qv in zip(meta, q_rs, q_shf, q_rvs):
        m["q_real"] = qr
        m["q_shuf"] = qs
        m["q_rew_vs_shf"] = qv

    real_fdr05 = [m for m in meta if m["q_real"] < 0.05 and abs(m["dr_real"]) >= 2.0]
    real_fdr01 = [m for m in meta if m["q_real"] < 0.01 and abs(m["dr_real"]) >= 2.0]
    shuf_fdr05 = [m for m in meta if m["q_shuf"] < 0.05 and abs(m["dr_shuf"]) >= 2.0]
    real_fdr_vs_shf_p01 = [m for m in real_fdr05 if m["p_rew_vs_shf"] < 0.01]
    real_fdr_any_rate = [m for m in meta if m["q_real"] < 0.05]

    # Bilateral same-direction pairs (left & right of same cell_type both p<0.01 or both q<0.05)
    by_ct: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for m in meta:
        sd = m["side"].lower()
        if sd in ("left", "right"):
            by_ct.setdefault(m["cell_type"], {}).setdefault(sd, []).append(m)
    bilateral_p01: list[str] = []
    bilateral_fdr05: list[str] = []
    for ct, sides in by_ct.items():
        if "left" in sides and "right" in sides:
            bl = max(sides["left"], key=lambda x: abs(x["dr_real"]))
            br = max(sides["right"], key=lambda x: abs(x["dr_real"]))
            same_sign = (bl["dr_real"] * br["dr_real"]) > 0.0
            if same_sign and bl["p_real"] < 0.01 and br["p_real"] < 0.01:
                bilateral_p01.append(ct)
            if same_sign and bl["q_real"] < 0.05 and br["q_real"] < 0.05:
                bilateral_fdr05.append(ct)

    meta_sorted = sorted(meta, key=lambda x: (x["q_real"], x["p_real"], -abs(x["dr_real"])))

    # Split-half CV population projection (average across both folds [0:4]->[4:8] and [4:8]->[0:4])
    split_cv = {"real_vs_shock_p": 1.0, "real_vs_shock_d": 0.0, "real_vs_shuf_p": 1.0, "real_vs_shuf_d": 0.0,
                "proj_shk_mean": 0.0, "proj_rew_mean": 0.0, "proj_shf_shk_mean": 0.0, "proj_shf_rew_mean": 0.0}
    if len(active_k) >= 5:
        X = arr[active_k, :]  # [A, 32]
        # Store held-out projections per arm across all 8 flies
        proj_shk = np.zeros(8, dtype=np.float64)
        proj_rew = np.zeros(8, dtype=np.float64)
        proj_ss = np.zeros(8, dtype=np.float64)
        proj_sr = np.zeros(8, dtype=np.float64)
        for tr, te in ((slice(0, 4), slice(4, 8)), (slice(4, 8), slice(0, 4))):
            mu_sh = X[:, 0:8][:, tr].mean(axis=1)
            mu_rw = X[:, 8:16][:, tr].mean(axis=1)
            w = mu_rw - mu_sh
            nrm = float(np.linalg.norm(w))
            if nrm > 1e-12:
                w = w / nrm
            center = 0.5 * (mu_rw + mu_sh)
            proj_shk[te] = w @ (X[:, 0:8][:, te] - center[:, None])
            proj_rew[te] = w @ (X[:, 8:16][:, te] - center[:, None])
            proj_ss[te] = w @ (X[:, 16:24][:, te] - center[:, None])
            proj_sr[te] = w @ (X[:, 24:32][:, te] - center[:, None])
        p_rs_cv, d_rs_cv, _ = _welch_p_d(proj_rew, proj_shk)
        p_rv_cv, d_rv_cv, _ = _welch_p_d(proj_rew, proj_sr)
        split_cv = {
            "real_vs_shock_p": float(p_rs_cv),
            "real_vs_shock_d": float(d_rs_cv),
            "real_vs_shuf_p": float(p_rv_cv),
            "real_vs_shuf_d": float(d_rv_cv),
            "proj_shk_mean": float(proj_shk.mean()), "proj_shk_sd": float(proj_shk.std(ddof=1)),
            "proj_rew_mean": float(proj_rew.mean()), "proj_rew_sd": float(proj_rew.std(ddof=1)),
            "proj_shf_shk_mean": float(proj_ss.mean()), "proj_shf_shk_sd": float(proj_ss.std(ddof=1)),
            "proj_shf_rew_mean": float(proj_sr.mean()), "proj_shf_rew_sd": float(proj_sr.std(ddof=1)),
        }

    return {
        "n_active_ge1hz": len(active_k),
        "n_real_fdr05_any": len(real_fdr_any_rate),
        "n_real_fdr05_ge2hz": len(real_fdr05),
        "n_real_fdr01_ge2hz": len(real_fdr01),
        "n_shuf_fdr05_ge2hz": len(shuf_fdr05),
        "n_real_fdr_vs_shf_p01": len(real_fdr_vs_shf_p01),
        "bilateral_p01_types": sorted(bilateral_p01),
        "bilateral_fdr05_types": sorted(bilateral_fdr05),
        "split_half_cv": split_cv,
        "top_15": meta_sorted[:15],
    }


def make_plot(results: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), dpi=140)
    fig.suptitle(
        "EGHH Milestone A (eghh01): Wet Riverbed Stability & FDR-Controlled MBON→DN Steering (Repaired v783, N=8 flies/arm)",
        fontsize=12.4,
        fontweight="bold",
    )
    names = [r["regime"] for r in results]
    x = np.arange(len(names))

    # Panel A: Spontaneous flow (WB / MBON / DN Hz)
    ax = axes[0, 0]
    w = 0.25
    ax.bar(x - w, [r["stage1_spont"]["wb_hz"] for r in results], w, color="#2563eb", label="Whole-Brain Hz")
    ax.bar(x, [r["stage1_spont"]["mbon_hz"] for r in results], w, color="#7c3aed", label="MBON Hz")
    ax.bar(x + w, [r["stage1_spont"]["dn_hz"] for r in results], w, color="#059669", label="DN Hz")
    for xi, r in zip(x, results):
        hr = r["stage1_spont"]["h2_over_h1"]
        mx_y = max(r["stage1_spont"]["wb_hz"], r["stage1_spont"]["mbon_hz"], r["stage1_spont"]["dn_hz"])
        if r["sigma"] > 0:
            ax.text(xi, mx_y + 0.35, f"H2/H1\n{hr:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylabel("Spontaneous Firing Rate (Hz)")
    ax.set_title("Stage 1: Spontaneous Flow (Zero Sensory Input, 1,000 ms)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: FDR q<0.05 & |dR|>=2 Hz DN counts (Real vs Shuffled)
    ax = axes[0, 1]
    w2 = 0.28
    b_real = ax.bar(x - w2 / 2, [r["dn_stats"]["n_real_fdr05_ge2hz"] for r in results], w2, color="#2563eb", label="Real Locks (FDR q<0.05, |dR|>=2)")
    b_shuf = ax.bar(x + w2 / 2, [r["dn_stats"]["n_shuf_fdr05_ge2hz"] for r in results], w2, color="#f59e0b", label="Shuffled Locks (FDR q<0.05, |dR|>=2)")
    for b in list(b_real) + list(b_shuf):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.3, f"{int(h)}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(5, color="#059669", ls="--", lw=1.0, label="Gate G_A2 (>=5 DNs)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylabel("FDR-Significant DNs (|ΔR| >= 2 Hz)")
    ax.set_title("Stage 2: FDR-Controlled DN Steering (Real vs Shuffled)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Top 12 FDR DNs in best regime (most Real FDR DNs, tie-break smallest CV p)
    ax = axes[1, 0]
    best = max(results, key=lambda r: (r["dn_stats"]["n_real_fdr05_ge2hz"], -r["dn_stats"]["split_half_cv"]["real_vs_shock_p"]))
    top12 = best["dn_stats"]["top_15"][:12]
    if top12:
        y = np.arange(len(top12))
        lbls = [f"{m['cell_type']} {m['side'][0].upper()} (q={m['q_real']:.3g})" for m in top12]
        bh = 0.21
        ax.barh(y - 1.5 * bh, [m["shk_mean"] for m in top12], bh, xerr=[m["shk_sd"] for m in top12], color="#dc2626", label="Real Shock")
        ax.barh(y - 0.5 * bh, [m["rew_mean"] for m in top12], bh, xerr=[m["rew_sd"] for m in top12], color="#059669", label="Real Reward")
        ax.barh(y + 0.5 * bh, [m["shf_shk_mean"] for m in top12], bh, xerr=[m["shf_shk_sd"] for m in top12], color="#fbbf24", alpha=0.8, label="Shuf Shock")
        ax.barh(y + 1.5 * bh, [m["shf_rew_mean"] for m in top12], bh, xerr=[m["shf_rew_sd"] for m in top12], color="#64748b", alpha=0.8, label="Shuf Reward")
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=7.0)
        ax.invert_yaxis()
        ax.set_xlabel("Firing Rate (Hz, Mean ± SD, N=8)")
        ax.set_title(f"Top 12 DNs in Best Regime: {best['regime']}")
        ax.legend(fontsize=7.2, loc="lower right")
        ax.grid(axis="x", alpha=0.3)

    # Panel D: Held-out split-half DN projection (Real_Rew vs Real_Shk vs Shuf_Rew) & Stage 3 Reflex
    ax = axes[1, 1]
    w3 = 0.24
    ax.bar(x - w3, [r["dn_stats"]["split_half_cv"]["proj_shk_mean"] for r in results], w3,
           yerr=[r["dn_stats"]["split_half_cv"].get("proj_shk_sd", 0.0) for r in results], capsize=2, color="#dc2626", label="Proj Real Shock")
    ax.bar(x, [r["dn_stats"]["split_half_cv"]["proj_rew_mean"] for r in results], w3,
           yerr=[r["dn_stats"]["split_half_cv"].get("proj_rew_sd", 0.0) for r in results], capsize=2, color="#059669", label="Proj Real Reward")
    ax.bar(x + w3, [r["dn_stats"]["split_half_cv"]["proj_shf_rew_mean"] for r in results], w3,
           yerr=[r["dn_stats"]["split_half_cv"].get("proj_shf_rew_sd", 0.0) for r in results], capsize=2, color="#64748b", label="Proj Shuf Reward")
    ax.axhline(0.0, color="#111827", lw=0.8)
    for xi, r in zip(x, results):
        supp = r["stage3_reflex"]["bitter_suppression_pct"]
        sug = r["stage3_reflex"]["sugar_hz"]
        ax.text(xi, ax.get_ylim()[0] if ax.get_ylim()[0] < -2 else -1.0, f"MN9\n{sug:.0f}/{supp:.0f}%",
                ha="center", va="bottom", fontsize=6.6, color="#111827")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylabel("Held-Out Split-Half DN Projection (Hz)")
    ax.set_title("Cross-Validated DN Population Steering (MN9_S / Supp% annotated)")
    ax.legend(fontsize=7.3, loc="upper left")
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

    t0_all = time.perf_counter()
    print("=" * 96)
    print("EGHH MILESTONE A (eghh01): WET RIVERBED & FDR-CONTROLLED MBON->DN STEERING (REPAIRED v783)")
    print("=" * 96)

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    ver_ids = json.loads((data_dir / "verified_ids.json").read_text(encoding="utf-8"))
    apl_l = mb["apl_by_side"]["apl_left"]["idx"]
    apl_r = mb["apl_by_side"]["apl_right"]["idx"]

    conn = load_flywire_version(
        data_dir, version="783", w_syn=args.w_syn, device=device,
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
    tsv = pd.read_csv(
        data_dir / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t", usecols=["root_id", "super_class", "cell_type", "side", "top_nt"], low_memory=False,
    )
    id_to_sc = dict(zip(tsv["root_id"].astype(str), tsv["super_class"].fillna("").astype(str)))
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_idx = mb["groups"]["mbon"]["indices"]
    pam_dom = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    dn_idx = [i for i, r in enumerate(idx_to_rid) if id_to_sc.get(r, "") == "descending"]
    mn_idx = [i for i, r in enumerate(idx_to_rid) if id_to_sc.get(r, "") == "motor"]

    vg = ver_ids["groups"]
    sugar_idx = [rid_to_idx[str(r)] for r in vg["sugar_grn_right"]["root_ids"] if str(r) in rid_to_idx]
    bitter_idx = [rid_to_idx[str(r)] for r in vg["bitter_grn"]["root_ids"] if str(r) in rid_to_idx]
    mn9_idx = [rid_to_idx[str(r)] for r in vg["mn9_left"]["root_ids"] if str(r) in rid_to_idx]

    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    glom: dict[str, list[int]] = {}
    for idx in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[idx], "")
        glom.setdefault(ct.split("_")[0] if "_" in ct else ct, []).append(idx)
    odor_a = sorted(set(i for g in ["DL2v", "DC2", "DP1l"] for i in glom.get(g, [])))

    rng_sh = np.random.default_rng(args.seed)
    perm = rng_sh.permutation(np.array(sorted(mbon_idx), dtype=np.int64))
    shuf_pam = set(int(x) for x in perm[: len(pam_dom)])
    shuf_ppl1 = set(int(x) for x in perm[len(pam_dom) : len(pam_dom) + len(ppl1_dom)])

    df_con = pd.read_parquet(con_path)
    pre_r = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    sqrt_dt = math.sqrt(lif.dt)
    n_steps = int(round(args.sim_ms / lif.dt))
    t_sec = args.sim_ms / 1000.0

    kc_t = torch.tensor(kc_idx, dtype=torch.int64, device=device)
    mb_t = torch.tensor(mbon_idx, dtype=torch.int64, device=device)
    pam_m_t = torch.tensor(pam_dom, dtype=torch.int64, device=device)
    ppl1_m_t = torch.tensor(ppl1_dom, dtype=torch.int64, device=device)
    dn_t = torch.tensor(dn_idx, dtype=torch.int64, device=device)
    mn_t = torch.tensor(mn_idx, dtype=torch.int64, device=device)
    mn9_t = torch.tensor(mn9_idx, dtype=torch.int64, device=device)

    ds_mask_np = np.ones(conn.n_neurons, dtype=np.float32)
    ds_mask_np[np.array(kc_idx, dtype=np.int32)] = 0.0
    ds_mask_np[np.array(mbon_idx, dtype=np.int32)] = 0.0
    ds_mask_t = torch.from_numpy(ds_mask_np).to(device=device).view(conn.n_neurons, 1)

    # Split KC->MBON once at B=32 for Stage 2
    B2 = 32
    kc_m = np.zeros(conn.n_neurons, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(conn.n_neurons, dtype=bool); mb_m[mbon_idx] = True
    pm = kc_m[conn.csr_pre] & mb_m[conn.csr_post]
    W_f32, pe32 = split_connectome(conn, pm, batch_size=B2, device=device)
    pam_s, ppl1_s = set(pam_dom), set(ppl1_dom)
    post_np = pe32.post_idx.cpu().numpy()
    is_pam = torch.tensor([int(p) in pam_s for p in post_np], dtype=torch.bool, device=device)
    is_ppl1 = torch.tensor([int(p) in ppl1_s for p in post_np], dtype=torch.bool, device=device)
    is_spam = torch.tensor([int(p) in shuf_pam for p in post_np], dtype=torch.bool, device=device)
    is_sppl1 = torch.tensor([int(p) in shuf_ppl1 for p in post_np], dtype=torch.bool, device=device)

    # Realistic v4.0-scale carving:
    # 0..7 Real_Shock | 8..15 Real_Reward | 16..23 Shuf_Shock | 24..31 Shuf_Reward
    pe32.weights[is_ppl1, 0:8] *= args.dep_scale;   pe32.weights[is_pam, 0:8] *= args.pot_scale
    pe32.weights[is_pam, 8:16] *= args.dep_scale;   pe32.weights[is_ppl1, 8:16] *= args.pot_scale
    pe32.weights[is_sppl1, 16:24] *= args.dep_scale; pe32.weights[is_spam, 16:24] *= args.pot_scale
    pe32.weights[is_spam, 24:32] *= args.dep_scale; pe32.weights[is_sppl1, 24:32] *= args.pot_scale

    # Reusable simulators & APL modules
    sim_s1 = LIFSimulator(conn.n_neurons, 1, conn.W_csr, params=lif, device=device, seed=args.seed + 1)
    apl_s1 = GradedAPLFeedback(conn.n_neurons, 1, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif.dt, device=device)

    sim_s2 = LIFSimulator(conn.n_neurons, B2, W_f32, params=lif, plastic_edges=pe32, device=device, seed=args.seed + 2)
    apl_s2 = GradedAPLFeedback(conn.n_neurons, B2, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif.dt, device=device)
    p_idx2, p_probs2 = sim_s2.configure_poisson_inputs(odor_a, torch.full((len(odor_a), B2), args.odor_hz, dtype=torch.float32, device=device), zero_refractory_on_active=True)

    sim_s3 = LIFSimulator(conn.n_neurons, 2, conn.W_csr, params=lif, device=device, seed=args.seed + 3)
    apl_s3 = GradedAPLFeedback(conn.n_neurons, 2, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif.dt, device=device)
    all_r_poi = sorted(set(sugar_idx + bitter_idx))
    r_pos = {i: p for p, i in enumerate(all_r_poi)}
    r_rates = torch.zeros((len(all_r_poi), 2), dtype=torch.float32, device=device)
    for i in sugar_idx:
        r_rates[r_pos[i], 0] = 100.0
        r_rates[r_pos[i], 1] = 100.0
    for i in bitter_idx:
        r_rates[r_pos[i], 1] = 100.0
    p_idx3, p_probs3 = sim_s3.configure_poisson_inputs(all_r_poi, r_rates, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    results: list[dict[str, Any]] = []
    for ri, (name, sigma, scope) in enumerate(REGIMES):
        tr0 = time.perf_counter()
        sig_step = sigma * sqrt_dt
        use_noise = sigma > 0.0
        mask_col = ds_mask_t if scope == "downstream" else None

        # Stage 1: Spontaneous flow (B=1, zero sensory input)
        sim_s1.reset_state(); apl_s1.reset()
        rng1 = torch.Generator(device=device).manual_seed(args.seed + 100 + ri)
        c1_h1 = torch.zeros((conn.n_neurons, 1), dtype=torch.float32, device=device)
        c1_h2 = torch.zeros((conn.n_neurons, 1), dtype=torch.float32, device=device)
        for s in range(n_steps):
            if use_noise:
                nz = torch.randn((conn.n_neurons, 1), generator=rng1, device=device, dtype=torch.float32) * sig_step
                if mask_col is not None:
                    nz.mul_(mask_col)
                sim_s1.v.add_(nz * (sim_s1.ref_counter <= 0).to(torch.float32))
            apl_s1.inject_into_g(sim_s1.g)
            spk = sim_s1.step(None, None)
            apl_s1.update(spk)
            (c1_h1 if s < n_steps // 2 else c1_h2).add_(spk.to(torch.float32))
        tot1 = (c1_h1 + c1_h2) / t_sec
        h1_m = float((c1_h1 * 2.0 / t_sec).mean().item())
        h2_m = float((c1_h2 * 2.0 / t_sec).mean().item())
        s1_rec = {
            "wb_hz": float(tot1.mean().item()),
            "h1_hz": h1_m,
            "h2_hz": h2_m,
            "h2_over_h1": float(h2_m / h1_m) if h1_m > 1e-6 else 0.0,
            "pct_ge_1hz": float(100.0 * (tot1 >= 1.0).float().mean().item()),
            "max_hz": float(tot1.max().item()),
            "kc_hz": float(tot1.index_select(0, kc_t).mean().item()),
            "mbon_hz": float(tot1.index_select(0, mb_t).mean().item()),
            "dn_hz": float(tot1.index_select(0, dn_t).mean().item()),
            "mn_hz": float(tot1.index_select(0, mn_t).mean().item()),
            "mn9_l_hz": float(tot1.index_select(0, mn9_t).mean().item()),
        }

        # Stage 2: Realistic N=8 MBON->DN/MN steering (B=32, Odor A 150 Hz)
        sim_s2.reset_state(); apl_s2.reset()
        sim_s2.rng.manual_seed(args.seed + 200 + ri)
        rng2 = torch.Generator(device=device).manual_seed(args.seed + 300 + ri)
        cnt_dn = torch.zeros((len(dn_idx), B2), dtype=torch.float32, device=device)
        cnt_mn = torch.zeros((len(mn_idx), B2), dtype=torch.float32, device=device)
        cnt_mn9 = torch.zeros(B2, dtype=torch.float32, device=device)
        cnt_pam_m = torch.zeros(B2, dtype=torch.float32, device=device)
        cnt_ppl1_m = torch.zeros(B2, dtype=torch.float32, device=device)
        for _ in range(n_steps):
            if use_noise:
                nz = torch.randn((conn.n_neurons, B2), generator=rng2, device=device, dtype=torch.float32) * sig_step
                if mask_col is not None:
                    nz.mul_(mask_col)
                sim_s2.v.add_(nz * (sim_s2.ref_counter <= 0).to(torch.float32))
            apl_s2.inject_into_g(sim_s2.g)
            spk = sim_s2.step(p_idx2, p_probs2)
            apl_s2.update(spk)
            sf = spk.to(torch.float32)
            cnt_dn.add_(sf.index_select(0, dn_t))
            cnt_mn.add_(sf.index_select(0, mn_t))
            cnt_mn9.add_(sf.index_select(0, mn9_t).mean(dim=0))
            cnt_pam_m.add_(sf.index_select(0, pam_m_t).mean(dim=0))
            cnt_ppl1_m.add_(sf.index_select(0, ppl1_m_t).mean(dim=0))

        dn_np = (cnt_dn / t_sec).cpu().numpy()
        mn_np = (cnt_mn / t_sec).cpu().numpy()
        mn9_np = (cnt_mn9 / t_sec).cpu().numpy()
        rpm_np = (cnt_pam_m / t_sec).cpu().numpy()
        rlm_np = (cnt_ppl1_m / t_sec).cpu().numpy()
        val_np = (rlm_np - rpm_np) / (rlm_np + rpm_np + 1.0)

        dn_stats = _analyze_pool(dn_np, dn_idx, idx_to_rid, id_to_ct, id_to_side)
        mn_stats = _analyze_pool(mn_np, mn_idx, idx_to_rid, id_to_ct, id_to_side)
        mbon_arms = {
            an: {
                "r_pam_hz": float(rpm_np[8*i:8*(i+1)].mean()),
                "r_ppl1_hz": float(rlm_np[8*i:8*(i+1)].mean()),
                "val_mean": float(val_np[8*i:8*(i+1)].mean()),
                "val_sd": float(val_np[8*i:8*(i+1)].std(ddof=1)),
                "mn9_mean": float(mn9_np[8*i:8*(i+1)].mean()),
                "mn9_sd": float(mn9_np[8*i:8*(i+1)].std(ddof=1)),
            }
            for i, an in enumerate(("real_shock", "real_reward", "shuf_shock", "shuf_reward"))
        }

        # Stage 3: Innate Sugar/Bitter reflex under wet arousal (B=2)
        sim_s3.reset_state(); apl_s3.reset()
        sim_s3.rng.manual_seed(args.seed + 400 + ri)
        rng3 = torch.Generator(device=device).manual_seed(args.seed + 500 + ri)
        c3 = torch.zeros(2, dtype=torch.float32, device=device)
        for _ in range(n_steps):
            if use_noise:
                nz = torch.randn((conn.n_neurons, 2), generator=rng3, device=device, dtype=torch.float32) * sig_step
                if mask_col is not None:
                    nz.mul_(mask_col)
                sim_s3.v.add_(nz * (sim_s3.ref_counter <= 0).to(torch.float32))
            apl_s3.inject_into_g(sim_s3.g)
            spk = sim_s3.step(p_idx3, p_probs3)
            apl_s3.update(spk)
            c3.add_(spk.index_select(0, mn9_t).to(torch.float32).mean(dim=0))
        sug_hz = float((c3[0] / t_sec).item())
        sb_hz = float((c3[1] / t_sec).item())
        supp_pct = float(100.0 * (1.0 - sb_hz / max(sug_hz, 1e-6))) if sug_hz > 0.0 else 0.0
        s3_rec = {"sugar_hz": sug_hz, "sugar_bitter_hz": sb_hz, "bitter_suppression_pct": supp_pct}

        # Pre-registered Milestone A gates
        g_a1 = bool(sigma > 0.0 and 0.1 <= s1_rec["wb_hz"] <= 4.0 and s1_rec["h2_over_h1"] <= 1.50 and sug_hz >= 40.0 and supp_pct >= 80.0)
        g_a2 = bool(dn_stats["n_real_fdr05_ge2hz"] >= 5)
        cv = dn_stats["split_half_cv"]
        g_a3 = bool((cv["real_vs_shock_p"] < 0.01 and cv["real_vs_shuf_p"] < 0.01) or dn_stats["n_real_fdr_vs_shf_p01"] >= 3)
        gates = {"G_A1_wet_stable_reflex": g_a1, "G_A2_fdr_dn_steering": g_a2, "G_A3_real_vs_shuf_dn_sep": g_a3, "ALL_PASS": bool(g_a1 and g_a2 and g_a3)}

        rec = {
            "regime": name, "sigma": sigma, "scope": scope, "wall_sec": float(time.perf_counter() - tr0),
            "stage1_spont": s1_rec, "mbon_arms": mbon_arms,
            "dn_stats": dn_stats, "mn_stats": mn_stats, "stage3_reflex": s3_rec, "gates": gates,
        }
        results.append(rec)
        print(
            f"[{name:8s}] WB={s1_rec['wb_hz']:5.3f} (H2/H1={s1_rec['h2_over_h1']:4.2f}) MB={s1_rec['mbon_hz']:5.2f} DN={s1_rec['dn_hz']:4.2f} | "
            f"DN_act={dn_stats['n_active_ge1hz']:4d} FDR05(Real/Shf)={dn_stats['n_real_fdr05_ge2hz']:2d}/{dn_stats['n_shuf_fdr05_ge2hz']:2d} "
            f"vsShf={dn_stats['n_real_fdr_vs_shf_p01']:2d} | CV p(R/S)={cv['real_vs_shock_p']:.2e} p(R/Shf)={cv['real_vs_shuf_p']:.2e} | "
            f"MN9={sug_hz:4.1f}/{supp_pct:5.1f}% | A1/A2/A3={'P' if g_a1 else 'F'}/{'P' if g_a2 else 'F'}/{'P' if g_a3 else 'F'} ({rec['wall_sec']:.1f}s)"
        )

    wall_total = time.perf_counter() - t0_all
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    print(f"\nTotal wall={wall_total:.1f} s | Peak VRAM={peak_mb:.1f} MB ({peak_mb/1024:.3f} GB)")

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"eghh01_metrics_{args.tag}.json"
    png_path = out_dir / f"eghh01_wet_riverbed_steering_{args.tag}.png"
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": conn.version,
        "n_neurons": conn.n_neurons,
        "n_dns": len(dn_idx),
        "n_mns": len(mn_idx),
        "n_plastic_kc_mbon_edges": int(pm.sum()),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "wall_sec": float(wall_total),
        "peak_vram_mb": peak_mb,
        "params": vars(args),
        "regimes": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(results, png_path)
    print(f"[OK] Saved metrics: {json_path}")
    print(f"[OK] Saved plot:    {png_path}")


if __name__ == "__main__":
    main()
