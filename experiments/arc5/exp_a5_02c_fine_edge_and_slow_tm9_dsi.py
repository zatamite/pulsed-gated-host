"""Arc 5 Option 1 Step A (exp_a5_02c): Fine-Edge, 2ms-Frame, Graded Slow-L3 & LT33 DSI Test.

Tests whether the weak T5 |DSI| (0.004-0.043) in exp_a5_02b was caused by:
  1. Coarse stimulus framing (20 ms -> 2 ms frames, CHUNK_STEPS=20),
  2. Overly wide moving bar (half_w=0.18 -> half_w=0.05, ~2-3 eye columns wide),
  3. Uniform tau_m=20 ms on Tm9 + graded lamina low-pass L3 filter (tau_L3=45 ms)
     instead of tau_m=65 ms (which halved Tm9 firing rate against tau_syn=5 ms pulses),
  4. Giant global hub LT33 (idx 47410 left, 103357 right; 11,065 GABA syn onto T5a-d),
  5. Stronger isotropic ColumnLocalCT1 gain (0.25 -> 0.45).

ZERO connectome weight edits (except causal LT33 zero-out in Arm C only). ZERO hand-wired
directionality. @torch.no_grad() everywhere.

4 Arms (B=8 replicates/arm, 4 cardinal directions ["+u", "-u", "+v", "-v"], DUR_MS=1500.0):
  - Arm A: Uniform20_RawL3_LocalCT1_025
  - Arm B: Uniform20_SlowL3_LocalCT1_025
  - Arm C: Uniform20_SlowL3_LocalCT1_025_NoLT33
  - Arm D: Uniform20_SlowL3_LocalCT1_045

Saves:
  - results/arc5/exp_a5_02c_fine_edge_and_slow_tm9_dsi.json
  - results/arc5/exp_a5_02c_fine_edge_and_slow_tm9_dsi.png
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
OUT_JSON = OUT_DIR / "exp_a5_02c_fine_edge_and_slow_tm9_dsi.json"
OUT_PNG = OUT_DIR / "exp_a5_02c_fine_edge_and_slow_tm9_dsi.png"

STIM_CONDS = ["+u", "-u", "+v", "-v"]
T5_TYPES = ct1_local.T5_TYPES
TM_TYPES = ["Tm1", "Tm2", "Tm4", "Tm9"]

LT33_IDXS = [47410, 103357]   # left=47410, right=103357 (11,065 GABA syn onto T5a-d)
BAR_HALF_W = 0.05
BAR_SPEED = 0.45              # sweep [-0.34, +0.34] across 1.5 s
DUR_MS = 1500.0
CHUNK_STEPS = 20              # 2.0 ms stimulus frame updates!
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


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    arm_names = list(res["arms"].keys())
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=140)
    fig.patch.set_facecolor("white")

    # Panel A: Best |DSI| per T5 subtype across 4 arms
    ax = axes[0]
    x = np.arange(4)
    w = 0.19
    cols = ["#64748b", "#059669", "#2563eb", "#d97706"]
    short_lbls = ["A: RawL3\nCT1=0.25", "B: SlowL3\nCT1=0.25", "C: SlowL3\nNoLT33", "D: SlowL3\nCT1=0.45"]
    for j, an in enumerate(arm_names):
        vals = [abs(res["arms"][an]["subtypes"][st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]
        errs = [res["arms"][an]["subtypes"][st]["best_axis_dsi"]["sd"] for st in T5_TYPES]
        ax.bar(x + (j - 1.5) * w, vals, w, yerr=errs, capsize=2, color=cols[j], alpha=0.9, label=short_lbls[j])
    ax.axhline(0.20, color="#dc2626", ls="--", lw=1.2, label="|DSI| ≥ 0.20 Gate")
    ax.set_xticks(x); ax.set_xticklabels(T5_TYPES)
    ax.set_ylabel("|DSI| = |R_pref − R_null| / (R_pref + R_null)")
    ax.set_title("A. Fine-Edge (2 ms) |DSI| Across 4 Arms", fontweight="bold")
    ax.legend(fontsize=7.3); ax.grid(axis="y", alpha=0.25)

    # Panel B: Mean T5 firing rates (+u) across 4 arms
    ax = axes[1]
    for j, an in enumerate(arm_names):
        vals = [res["arms"][an]["mean_hz"][st]["+u"]["mean"] for st in T5_TYPES]
        ax.bar(x + (j - 1.5) * w, vals, w, color=cols[j], alpha=0.9, label=short_lbls[j].replace("\n", " "))
    ax.set_xticks(x); ax.set_xticklabels(T5_TYPES)
    ax.set_ylabel("Mean Firing Rate on +u (Hz)")
    ax.set_title("B. T5a–d Rate vs. LT33 & CT1 Gain", fontweight="bold")
    ax.legend(fontsize=7.3); ax.grid(axis="y", alpha=0.25)

    # Panel C: Tm1/Tm2/Tm4/Tm9 (+u) comparing RawL3 vs SlowL3
    ax = axes[2]
    xt = np.arange(len(TM_TYPES))
    for j, (an, lbl, c) in enumerate([
        (arm_names[0], "Arm A (RawL3)", "#64748b"),
        (arm_names[1], "Arm B (SlowL3 τ=45ms)", "#059669"),
        (arm_names[2], "Arm C (SlowL3 NoLT33)", "#2563eb"),
    ]):
        vals = [res["arms"][an]["tm_hz"][tm]["+u"]["mean"] for tm in TM_TYPES]
        ax.bar(xt + (j - 1) * 0.25, vals, 0.24, color=c, alpha=0.9, label=lbl)
    ax.set_xticks(xt); ax.set_xticklabels(TM_TYPES)
    ax.set_ylabel("Mean Firing Rate on +u (Hz)")
    ax.set_title("C. Transmedullary Relays (Tm9 Preserved @ τ_m=20ms)", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    g = res["gate"]
    fig.suptitle(
        f"Arc 5 Option 1 Step A (exp_a5_02c) — 2 ms Fine-Edge + Graded Slow-L3 + LT33 Check | "
        f"Best Arm={g['best_arm']} (≥0.20: {g['best_arm_n_pass']}/4) | G_5_2a_opt1={g['G_5_2a_opt1_pass']}",
        fontsize=10.6, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _run_condition(
    sim: LIFSimulator,
    apl,
    ct1: ct1_local.ColumnLocalCT1,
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
    slow_l3: bool,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, float]:
    B = sim.batch_size
    dt = sim.params.dt
    ns = int(round(DUR_MS / dt))
    n2, n3 = len(l2_idx), len(l3_idx)
    poi_all = torch.cat([
        torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64),
        torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64),
    ], dim=0)
    alpha_l3 = 1.0 - math.exp(-(CHUNK_STEPS * dt) / TAU_L3_FILTER_MS)

    sim.reset_state(); apl.reset(); ct1.reset(); sim.rng.manual_seed(seed)
    prev_d2 = np.zeros(n2, dtype=np.float32)
    l3_filt = np.zeros(n3, dtype=np.float32)
    t5_cnt = {st: torch.zeros(B, device=sim.device) for st in T5_TYPES}
    tm_cnt = {tm: torch.zeros(B, device=sim.device) for tm in TM_TYPES}
    lp_cnt = torch.zeros(B, device=sim.device)
    g_t5_acc = 0.0

    for c0 in range(0, ns, CHUNK_STEPS):
        t_s = ((c0 + CHUNK_STEPS * 0.5) * dt) / 1000.0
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
        rates = torch.from_numpy(np.broadcast_to(r_vec, (n2 + n3, B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        n_c = min(CHUNK_STEPS, ns - c0)
        for _ in range(n_c):
            apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk); ct1.update(spk)
            sf = spk.to(torch.float32)
            for st in T5_TYPES:
                t5_cnt[st].add_(sf.index_select(0, t5_t[st]).mean(0))
            for tm in TM_TYPES:
                tm_cnt[tm].add_(sf.index_select(0, tm_t[tm]).mean(0))
            lp_cnt.add_(sf.index_select(0, lplc2_t).mean(0))
        g_t5_acc += float(ct1.g_eq[ct1.tgt_is_t5_t].mean().item()) * n_c

    t_sec = DUR_MS / 1000.0
    return (
        {st: (v / t_sec).cpu().numpy() for st, v in t5_cnt.items()},
        {tm: (v / t_sec).cpu().numpy() for tm, v in tm_cnt.items()},
        (lp_cnt / t_sec).cpu().numpy(),
        g_t5_acc / ns,
    )


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Option 1 Step A (exp_a5_02c): 2ms Fine-Edge + Graded Slow-L3 + LT33 ({device}) ===")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    ret = audit["v783_left_eye_retinotopy"]
    l2_arr = np.asarray(ret["l2_left_uv"], dtype=np.float64)
    l3_arr = np.asarray(ret["l3_left_uv"], dtype=np.float64)
    l2_idx, l2_u, l2_v = l2_arr[:, 0].astype(np.int64), l2_arr[:, 1], l2_arr[:, 2]
    l3_idx, l3_u, l3_v = l3_arr[:, 0].astype(np.int64), l3_arr[:, 1], l3_arr[:, 2]
    t5_idx = {st: [int(r[0]) for r in ret["t5_left_uv"][st]] for st in T5_TYPES}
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

    df_con_raw = pd.read_parquet(data_dir / "Connectivity_783.parquet")
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    tm_uv = ct1_local.build_left_eye_tm_uv(pre_r, post_r, cnt_r, idx_to_rid, id_to_ct, id_to_side, l2_arr, l3_arr, tuple(TM_TYPES))
    t5_t = {st: torch.tensor(t5_idx[st], dtype=torch.int64, device=device) for st in T5_TYPES}
    tm_t = {tm: torch.tensor(tm_uv[tm]["idx"], dtype=torch.int64, device=device) for tm in TM_TYPES}
    lplc2_t = torch.tensor(lplc2_l, dtype=torch.int64, device=device)
    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    B = 8

    # Load W_csr once for intact arms, and once for NoLT33 arm
    base_zero = [apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX]
    conn_intact = load_flywire_version(data_dir, version="783", w_syn=0.275, device=device, zero_out_pre_indices=base_zero, repair_al_nt_signs=True)
    N = conn_intact.n_neurons

    arm_specs = [
        ("Uniform20_RawL3_LocalCT1_025", False, False, 0.25),
        ("Uniform20_SlowL3_LocalCT1_025", True, False, 0.25),
        ("Uniform20_SlowL3_LocalCT1_025_NoLT33", True, True, 0.25),
        ("Uniform20_SlowL3_LocalCT1_045", True, False, 0.45),
    ]

    conn_nolt33 = None
    arm_results: dict[str, Any] = {}
    for arm_name, slow_l3, drop_lt33, gain in arm_specs:
        print(f"\n--- {arm_name} (slow_l3={slow_l3}, drop_lt33={drop_lt33}, ct1_gain={gain}) ---")
        if drop_lt33:
            if conn_nolt33 is None:
                conn_nolt33 = load_flywire_version(data_dir, version="783", w_syn=0.275, device=device, zero_out_pre_indices=base_zero + LT33_IDXS, repair_al_nt_signs=True)
            W_use = conn_nolt33.W_csr
        else:
            W_use = conn_intact.W_csr

        sim = LIFSimulator(N, B, W_use, params=lif, device=device, seed=1001, tau_m_vec=None)
        apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
        ct1 = ct1_local.ColumnLocalCT1(
            B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
            w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
            sigma=0.08, r_col=0.16, ct1_gain=gain, device=device,
        )

        mean_hz = {st: {} for st in T5_TYPES}
        tm_hz = {tm: {} for tm in TM_TYPES}
        lp_hz = {}
        g_log = {}
        for ci, cond in enumerate(STIM_CONDS):
            t5_out, tm_out, lp_out, g_t5 = _run_condition(
                sim, apl, ct1, l2_idx, l2_u, l2_v, l3_idx, l3_u, l3_v,
                t5_t, tm_t, lplc2_t, cond, slow_l3, 1010 + ci,
            )
            for st in T5_TYPES:
                mean_hz[st][cond] = {"mean": float(t5_out[st].mean()), "sd": float(t5_out[st].std(ddof=1)), "vals": t5_out[st].tolist()}
            for tm in TM_TYPES:
                tm_hz[tm][cond] = {"mean": float(tm_out[tm].mean()), "sd": float(tm_out[tm].std(ddof=1)), "vals": tm_out[tm].tolist()}
            lp_hz[cond] = {"mean": float(lp_out.mean()), "sd": float(lp_out.std(ddof=1)), "vals": lp_out.tolist()}
            g_log[cond] = float(g_t5)
            print(
                f"  {cond:4s} | Tm1={tm_out['Tm1'].mean():5.1f} Tm9={tm_out['Tm9'].mean():5.1f} | "
                f"T5a={t5_out['T5a'].mean():4.2f} T5b={t5_out['T5b'].mean():4.2f} T5c={t5_out['T5c'].mean():4.2f} T5d={t5_out['T5d'].mean():4.2f} | "
                f"LPLC2={lp_out.mean():4.2f} | gCT1_T5={g_t5:+.2f} mV"
            )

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
            print(f"    -> {st} best_axis={ax_n} DSI={bd.mean():+.4f} (p={p_pn:.2e}) pass={ok}")
        mean_abs_dsi = float(np.mean([abs(sub_info[st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]))
        arm_results[arm_name] = {
            "slow_l3": slow_l3,
            "drop_lt33": drop_lt33,
            "ct1_gain": gain,
            "mean_hz": mean_hz,
            "tm_hz": tm_hz,
            "lplc2_hz": lp_hz,
            "g_ct1_t5_mV": g_log,
            "subtypes": sub_info,
            "n_subtypes_pass": n_pass,
            "mean_abs_dsi": mean_abs_dsi,
        }
        del sim, apl, ct1
        torch.cuda.empty_cache()

    best_arm = max(arm_results.keys(), key=lambda k: (arm_results[k]["n_subtypes_pass"], arm_results[k]["mean_abs_dsi"]))
    best_n = arm_results[best_arm]["n_subtypes_pass"]
    out = {
        "experiment": "exp_a5_02c_fine_edge_and_slow_tm9_dsi",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "stimulus": {"bar_half_w": BAR_HALF_W, "bar_speed": BAR_SPEED, "dur_ms": DUR_MS, "chunk_steps": CHUNK_STEPS, "frame_ms": CHUNK_STEPS * 0.1, "tau_l3_filter_ms": TAU_L3_FILTER_MS},
        "front_door_calibration": ct1_local.FRONT_DOOR_CALIBRATION,
        "arms": arm_results,
        "gate": {
            "best_arm": best_arm,
            "best_arm_n_pass": best_n,
            "best_arm_mean_abs_dsi": arm_results[best_arm]["mean_abs_dsi"],
            "G_5_2a_opt1_pass": bool(best_n >= 3),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_2a_opt1 VERDICT] pass={out['gate']['G_5_2a_opt1_pass']} | best={best_arm} (≥0.20: {best_n}/4, mean|DSI|={arm_results[best_arm]['mean_abs_dsi']:.4f}) | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
