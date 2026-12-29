"""Arc 5.5 Stage 1 (Gate G_5_5_1): Adapting-L2 + Shunting & Dendritic Ca2+ Moving-Stripe Gate.

Head-to-head 4-arm comparison on 100% real untouched FlyWire v783 wiring (min_w=1, w_syn=0.275,
@torch.no_grad(), ZERO hardcoded T5 subtype labels) with real adapting high-pass L2 OFF
(Clark et al. 2011; Silies et al. 2013) + sustained slow L3 (tau=45 ms), 2 ms frames, narrow
bar (half_w=0.05, speed=0.45) across ["+u", "-u", "+v", "-v", "cloud_dim"] (B=8/arm):

  - Arm 0 (Additive_LIF_Baseline):     Additive point-LIF T5 + isotropic CT1 (gain=0.45)
  - Arm 1 (Shunting_IsotropicCT1):     GABA/GluCla shunting (k_ca=0) + isotropic CT1
  - Arm 2 (Shunting_Ca_IsotropicCT1):  Shunting + dendritic Ca2+ boost + isotropic CT1
  - Arm 3 (Shunting_Ca_BoutonCT1):     Shunting + dendritic Ca2+ + per-cell auto-inferred CT1 bouton

Saves:
  - results/arc5_5/exp_a5_5_01_shunting_moving_stripe.json
  - results/arc5_5/exp_a5_5_01_shunting_moving_stripe.png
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
from src.connectome import load_flywire_version
from src.neurons import LIFParams

OUT_DIR = REPO_ROOT / "results" / "arc5_5"
AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"
OUT_JSON = OUT_DIR / "exp_a5_5_01_shunting_moving_stripe.json"
OUT_PNG = OUT_DIR / "exp_a5_5_01_shunting_moving_stripe.png"

STIM_CONDS = ["+u", "-u", "+v", "-v", "cloud_dim"]
T5_TYPES = ct1_local.T5_TYPES
TM_TYPES = ["Tm1", "Tm2", "Tm4", "Tm9"]

BAR_HALF_W = 0.05
BAR_SPEED = 0.45
DUR_MS = 1500.0
CHUNK_STEPS = 20          # 2.0 ms frames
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


@torch.no_grad()
def _run_condition(
    sim: t5e.T5ShuntingSimulator,
    apl,
    ct1: t5e.ColumnLocalCT1T5Split,
    l2_idx: np.ndarray,
    l2_u: np.ndarray,
    l2_v: np.ndarray,
    l3_idx: np.ndarray,
    l3_u: np.ndarray,
    l3_v: np.ndarray,
    t5_t: dict[str, torch.Tensor],
    tm_t: dict[str, torch.Tensor],
    lplc2_t: torch.Tensor,
    cond: str,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    B = sim.batch_size
    dt = sim.params.dt
    ns = int(round(DUR_MS / dt))
    n2, n3 = len(l2_idx), len(l3_idx)
    poi_all = torch.cat([
        torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64),
        torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64),
    ], dim=0)
    alpha_l3 = 1.0 - math.exp(-(CHUNK_STEPS * dt) / TAU_L3_FILTER_MS)
    l2_flt = t5e.AdaptingL2Filter(n2, frame_ms=CHUNK_STEPS * dt)
    l3_filt = np.zeros(n3, dtype=np.float32)

    sim.reset_state(); apl.reset(); ct1.reset(); l2_flt.reset(); sim.rng.manual_seed(seed)
    t5_cnt = {st: torch.zeros(B, device=sim.device) for st in T5_TYPES}
    tm_cnt = {tm: torch.zeros(B, device=sim.device) for tm in TM_TYPES}
    lp_cnt = torch.zeros(B, device=sim.device)

    for c0 in range(0, ns, CHUNK_STEPS):
        t_s = ((c0 + CHUNK_STEPS * 0.5) * dt) / 1000.0
        if cond == "cloud_dim":
            lvl = 1.0 if (0.20 <= t_s <= 1.20) else 0.0
            d2 = np.full(n2, lvl, dtype=np.float32)
            d3 = np.full(n3, lvl, dtype=np.float32)
        else:
            pos = -0.3375 + BAR_SPEED * t_s
            if cond == "+u":
                d2 = (np.abs(l2_u - pos) < BAR_HALF_W).astype(np.float32)
                d3 = (np.abs(l3_u - pos) < BAR_HALF_W).astype(np.float32)
            elif cond == "-u":
                d2 = (np.abs(l2_u - (-pos)) < BAR_HALF_W).astype(np.float32)
                d3 = (np.abs(l3_u - (-pos)) < BAR_HALF_W).astype(np.float32)
            elif cond == "+v":
                d2 = (np.abs(l2_v - pos) < BAR_HALF_W).astype(np.float32)
                d3 = (np.abs(l3_v - pos) < BAR_HALF_W).astype(np.float32)
            else:
                d2 = (np.abs(l2_v - (-pos)) < BAR_HALF_W).astype(np.float32)
                d3 = (np.abs(l3_v - (-pos)) < BAR_HALF_W).astype(np.float32)

        r2 = l2_flt.step(d2)
        l3_filt = l3_filt + alpha_l3 * (d3 - l3_filt)
        r3 = DRIVE_HZ_L3 * l3_filt
        r_vec = np.concatenate([r2, r3], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (n2 + n3, B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        for _ in range(min(CHUNK_STEPS, ns - c0)):
            apl.inject_into_g(sim.g)
            ct1.apply_to_sim(sim)
            spk = sim.step(pi, pp)
            apl.update(spk)
            ct1.update(spk)
            sf = spk.to(torch.float32)
            for st in T5_TYPES:
                t5_cnt[st].add_(sf.index_select(0, t5_t[st]).mean(0))
            for tm in TM_TYPES:
                tm_cnt[tm].add_(sf.index_select(0, tm_t[tm]).mean(0))
            lp_cnt.add_(sf.index_select(0, lplc2_t).mean(0))

    t_sec = DUR_MS / 1000.0
    return (
        {st: (v / t_sec).cpu().numpy() for st, v in t5_cnt.items()},
        {tm: (v / t_sec).cpu().numpy() for tm, v in tm_cnt.items()},
        (lp_cnt / t_sec).cpu().numpy(),
    )


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    arm_names = list(res["arms"].keys())
    short_lbls = ["Arm 0:\nAdditive LIF", "Arm 1:\nShunting Iso", "Arm 2:\nShunt+Ca²⁺ Iso", "Arm 3:\nShunt+Ca²⁺ Bouton"]
    cols = ["#64748b", "#0ea5e9", "#059669", "#dc2626"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=140)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    x = np.arange(4)
    w = 0.19
    for j, an in enumerate(arm_names):
        vals = [abs(res["arms"][an]["subtypes"][st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]
        errs = [res["arms"][an]["subtypes"][st]["best_axis_dsi"]["sd"] for st in T5_TYPES]
        ax.bar(x + (j - 1.5) * w, vals, w, yerr=errs, capsize=2, color=cols[j], alpha=0.9, label=short_lbls[j].replace("\n", " "))
    ax.axhline(0.20, color="#111827", ls="--", lw=1.2, label="|DSI| ≥ 0.20 Gate")
    ax.set_xticks(x); ax.set_xticklabels(T5_TYPES)
    ax.set_ylabel("|DSI| = |R_pref − R_null| / (R_pref + R_null)")
    ax.set_title("A. Direction Selectivity (Adapting L2 + Shunting T5)", fontweight="bold")
    ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    for j, an in enumerate(arm_names):
        vals = [res["arms"][an]["mean_hz"][st]["+u"]["mean"] for st in T5_TYPES]
        ax.bar(x + (j - 1.5) * w, vals, w, color=cols[j], alpha=0.9, label=short_lbls[j].replace("\n", " "))
    ax.set_xticks(x); ax.set_xticklabels(T5_TYPES)
    ax.set_ylabel("Mean T5 Firing Rate on +u (Hz)")
    ax.set_title("B. T5a–d Firing Rates Across Physics Arms", fontweight="bold")
    ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    xa = np.arange(len(arm_names))
    bar_m = [float(np.mean([res["arms"][an]["mean_hz"][st]["+u"]["mean"] for st in T5_TYPES])) for an in arm_names]
    cld_m = [float(np.mean([res["arms"][an]["mean_hz"][st]["cloud_dim"]["mean"] for st in T5_TYPES])) for an in arm_names]
    ax.bar(xa - 0.17, bar_m, 0.32, color="#2563eb", label="Narrow Bar (+u)")
    ax.bar(xa + 0.17, cld_m, 0.32, color="#f59e0b", label="Cloud Dim (Adapting L2)")
    ax.set_xticks(xa); ax.set_xticklabels(["Arm 0", "Arm 1", "Arm 2", "Arm 3"])
    ax.set_ylabel("Mean T5 Rate (Hz)")
    ax.set_title("C. Bar vs. Full-Field Cloud Under Adapting L2", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    g = res["gate"]
    fig.suptitle(
        f"Arc 5.5 Stage 1 (exp_a5_5_01) — Adapting-L2 + Shunting & Dendritic Ca²⁺ | "
        f"Best={g['best_arm']} (≥0.20: {g['best_arm_n_pass']}/4, mean|DSI|={g['best_arm_mean_abs_dsi']:.3f}) | "
        f"G_5_5_1={g['G_5_5_1_pass']}",
        fontsize=10.6, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-exc-scale", type=float, default=1.0)
    ap.add_argument("--g-inh-scale", type=float, default=1.0)
    ap.add_argument("--k-ca", type=float, default=1.5)
    ap.add_argument("--v-half", type=float, default=-48.0)
    ap.add_argument("--v-slope", type=float, default=2.0)
    ap.add_argument("--ct1-gain", type=float, default=0.45)
    ap.add_argument("--bouton-shift", type=float, default=0.04)
    ap.add_argument("--sanity-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5.5 Stage 1 (exp_a5_5_01): Adapting-L2 + Shunting/Ca2+ ({device}) ===")
    print(f"  params: g_exc={args.g_exc_scale} g_inh={args.g_inh_scale} k_ca={args.k_ca} v_half={args.v_half} v_slope={args.v_slope} ct1_gain={args.ct1_gain} bouton_shift={args.bouton_shift}")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    ret = audit["v783_left_eye_retinotopy"]
    l2_arr = np.asarray(ret["l2_left_uv"], dtype=np.float64)
    l3_arr = np.asarray(ret["l3_left_uv"], dtype=np.float64)
    l2_idx, l2_u, l2_v = l2_arr[:, 0].astype(np.int64), l2_arr[:, 1], l2_arr[:, 2]
    l3_idx, l3_u, l3_v = l3_arr[:, 0].astype(np.int64), l3_arr[:, 1], l3_arr[:, 2]
    lplc2_l = list(audit["v783_inventory"]["LPLC2"]["left_idx"])

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l, apl_r = mb["apl_by_side"]["apl_left"]["idx"], mb["apl_by_side"]["apl_right"]["idx"]
    df_comp = pd.read_csv(data_dir / "Completeness_783.csv", index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    # All T5a-d indices (both eyes) for split conductance engine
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
    print("  T5 split conservation:", json.dumps(split_stats))
    assert split_stats["split_net_diff_mV"] < 1e-1, "Split conservation mismatch!"

    tm_uv = ct1_local.build_left_eye_tm_uv(pre_r, post_r, cnt_r, idx_to_rid, id_to_ct, id_to_side, l2_arr, l3_arr, tuple(TM_TYPES))
    t5_t = {st: torch.tensor([int(r[0]) for r in ret["t5_left_uv"][st]], dtype=torch.int64, device=device) for st in T5_TYPES}
    tm_t = {tm: torch.tensor(tm_uv[tm]["idx"], dtype=torch.int64, device=device) for tm in TM_TYPES}
    lplc2_t = torch.tensor(lplc2_l, dtype=torch.int64, device=device)
    B = 8

    arm_specs = [
        ("Additive_LIF_Baseline", "additive", 0.0),
        ("Shunting_IsotropicCT1", "shunting", 0.0),
        ("Shunting_Ca_IsotropicCT1", "shunting_ca", 0.0),
        ("Shunting_Ca_BoutonCT1", "shunting_ca", args.bouton_shift),
    ]
    if args.sanity_only:
        arm_specs = [("Shunting_Ca_IsotropicCT1", "shunting_ca", 0.0)]

    arm_results: dict[str, Any] = {}
    for arm_name, mode, bshift in arm_specs:
        print(f"\n--- {arm_name} (mode={mode}, bouton_shift={bshift}) ---")
        sim = t5e.T5ShuntingSimulator(
            len(idx_to_rid), B, W_non_t5, W_t5_exc, W_t5_inh, all_t5_idx,
            mode=mode, params=lif, e_exc=0.0, e_inh=-58.0,
            g_exc_scale=args.g_exc_scale, g_inh_scale=args.g_inh_scale,
            k_ca=args.k_ca, v_half=args.v_half, v_slope=args.v_slope,
            device=device, seed=1201,
        )
        apl = rv4.FullConnectomeGradedAPL(len(idx_to_rid), B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
        ct1 = t5e.ColumnLocalCT1T5Split(
            B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"], all_t5_idx,
            w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, sigma=0.08, r_col=0.16,
            ct1_gain=args.ct1_gain, bouton_shift=bshift, device=device,
        )
        print("  CT1 stats:", json.dumps(ct1.stats))
        conds_run = ["+u", "-u"] if args.sanity_only else STIM_CONDS
        mean_hz = {st: {} for st in T5_TYPES}
        tm_hz = {tm: {} for tm in TM_TYPES}
        lp_hz = {}
        for ci, cond in enumerate(conds_run):
            t5_out, tm_out, lp_out = _run_condition(
                sim, apl, ct1, l2_idx, l2_u, l2_v, l3_idx, l3_u, l3_v,
                t5_t, tm_t, lplc2_t, cond, 1210 + ci,
            )
            for st in T5_TYPES:
                mean_hz[st][cond] = {"mean": float(t5_out[st].mean()), "sd": float(t5_out[st].std(ddof=1)), "vals": t5_out[st].tolist()}
            for tm in TM_TYPES:
                tm_hz[tm][cond] = {"mean": float(tm_out[tm].mean()), "sd": float(tm_out[tm].std(ddof=1)), "vals": tm_out[tm].tolist()}
            lp_hz[cond] = {"mean": float(lp_out.mean()), "sd": float(lp_out.std(ddof=1)), "vals": lp_out.tolist()}
            print(
                f"  {cond:9s} | Tm1={tm_out['Tm1'].mean():5.1f} Tm9={tm_out['Tm9'].mean():5.1f} | "
                f"T5a={t5_out['T5a'].mean():5.2f} T5b={t5_out['T5b'].mean():5.2f} T5c={t5_out['T5c'].mean():5.2f} T5d={t5_out['T5d'].mean():5.2f} | "
                f"LPLC2={lp_out.mean():5.2f}"
            )
        if args.sanity_only:
            print("[SANITY DONE]")
            return

        sub_info = {}
        n_pass = 0
        for st in T5_TYPES:
            pu = np.asarray(mean_hz[st]["+u"]["vals"]); nu = np.asarray(mean_hz[st]["-u"]["vals"])
            pv = np.asarray(mean_hz[st]["+v"]["vals"]); nv = np.asarray(mean_hz[st]["-v"]["vals"])
            dsi_u = (pu - nu) / (pu + nu + 1e-6)
            dsi_v = (pv - nv) / (pv + nv + 1e-6)
            if abs(dsi_u.mean()) >= abs(dsi_v.mean()):
                ax_n, bd, p_pn = "u", dsi_u, _welch(pu, nu)["p"]
            else:
                ax_n, bd, p_pn = "v", dsi_v, _welch(pv, nv)["p"]
            ok = bool(abs(bd.mean()) >= 0.20 and p_pn < 0.01)
            if ok:
                n_pass += 1
            sub_info[st] = {
                "dsi_u": {"mean": float(dsi_u.mean()), "sd": float(dsi_u.std(ddof=1)), "vals": dsi_u.tolist()},
                "dsi_v": {"mean": float(dsi_v.mean()), "sd": float(dsi_v.std(ddof=1)), "vals": dsi_v.tolist()},
                "best_axis": ax_n,
                "best_axis_dsi": {"mean": float(bd.mean()), "sd": float(bd.std(ddof=1)), "vals": bd.tolist()},
                "pref_vs_null_p": p_pn,
                "pass_020": ok,
            }
            print(f"    -> {st} best={ax_n} DSI={bd.mean():+.4f} (p={p_pn:.2e}) pass={ok}")
        mean_abs_dsi = float(np.mean([abs(sub_info[st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]))
        arm_results[arm_name] = {
            "mode": mode, "bouton_shift": bshift, "ct1_stats": ct1.stats,
            "mean_hz": mean_hz, "tm_hz": tm_hz, "lplc2_hz": lp_hz,
            "subtypes": sub_info, "n_subtypes_pass": n_pass, "mean_abs_dsi": mean_abs_dsi,
        }
        del sim, apl, ct1
        torch.cuda.empty_cache()

    shunt_names = [k for k in arm_results if k != "Additive_LIF_Baseline"]
    best_arm = max(shunt_names, key=lambda k: (arm_results[k]["n_subtypes_pass"], arm_results[k]["mean_abs_dsi"]))
    best_n = arm_results[best_arm]["n_subtypes_pass"]
    beats_arm0_n = 0
    vs_arm0 = {}
    for st in T5_TYPES:
        wt = _welch(
            np.abs(arm_results[best_arm]["subtypes"][st]["best_axis_dsi"]["vals"]),
            np.abs(arm_results["Additive_LIF_Baseline"]["subtypes"][st]["best_axis_dsi"]["vals"]),
        )
        vs_arm0[st] = wt
        if wt["diff"] > 0 and wt["p"] < 0.01:
            beats_arm0_n += 1
    g_pass = bool(best_n >= 3 and beats_arm0_n >= 3)

    out = {
        "experiment": "exp_a5_5_01_shunting_moving_stripe",
        "connectome": "flywire_v783_minw1_W_csr_UNTOUCHED",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "physics_params": vars(args),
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
        "arms": arm_results,
        "best_vs_arm0_abs_dsi": vs_arm0,
        "gate": {
            "best_arm": best_arm,
            "best_arm_n_pass": best_n,
            "best_arm_beats_arm0_n": beats_arm0_n,
            "best_arm_mean_abs_dsi": arm_results[best_arm]["mean_abs_dsi"],
            "G_5_5_1_pass": g_pass,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_5_1 VERDICT] pass={g_pass} | best={best_arm} (≥0.20: {best_n}/4, >Arm0: {beats_arm0_n}/4, mean|DSI|={arm_results[best_arm]['mean_abs_dsi']:.4f}) | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
