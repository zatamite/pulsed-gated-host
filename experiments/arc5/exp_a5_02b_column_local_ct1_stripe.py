"""Arc 5 Stage 2a-bis (Gate G_5_2a_bis): Column-Local CT1 + Moving-Stripe DSI Gate.

Replaces the global point-LIF soma of CT1 (idx 90883 innervates left optic lobe, 79529 right) — which pooled 10k+
synapses across the entire eye and blacked out T5a-d (-7,972.7 vs +3,697.6 Tm) — with
strictly isotropic (direction-blind) ColumnLocalCT1 pooling local left-eye Tm1+Tm9 spikes
and multiplying by real FlyWire v783 CT1 -> left-eye T5/Tm9 GABAergic outgoing weights.

Runs 3 parallel arms (B=8 replicates/arm) across ["+u", "-u", "+v", "-v", "cloud_dim"]
with slower, biologically realistic bar speed (0.75 units/s, 2.0 s sweep, half-width 0.18):
  - Arm A: Uniform_20ms + ColumnLocalCT1 (ct1_gain=0.25)
  - Arm B: Biophysical_Tau + ColumnLocalCT1 (ct1_gain=0.25)
  - Arm C: Biophysical_Tau + CT1_Ablated (ct1_gain=0.0)   [causal cloud-suppression check]

Logs Tm1/Tm2/Tm4/Tm9, T5a-d, LPLC2_L firing rates and mean local CT1 conductance (mV).
Saves:
  - results/arc5/exp_a5_02b_column_local_ct1_stripe.json
  - results/arc5/exp_a5_02b_column_local_ct1_stripe.png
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
OUT_JSON = OUT_DIR / "exp_a5_02b_column_local_ct1_stripe.json"
OUT_PNG = OUT_DIR / "exp_a5_02b_column_local_ct1_stripe.png"

STIM_CONDS = ["+u", "-u", "+v", "-v", "cloud_dim"]
T5_TYPES = ct1_local.T5_TYPES
TM_TYPES = ["Tm1", "Tm2", "Tm4", "Tm9"]

BAR_HALF_W = 0.18
BAR_SPEED = 0.75       # normalized units / sec (2.0 s covers [-0.75, +0.75] cleanly)
DUR_MS = 2000.0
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


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=140)
    fig.patch.set_facecolor("white")

    # Panel A: Best |DSI| per T5 subtype across 3 arms
    ax = axes[0, 0]
    x = np.arange(4)
    w = 0.25
    for j, (an, col, lbl) in enumerate([
        ("Uniform_20ms_LocalCT1", "#64748b", "Arm A: Uniform τ + Local CT1"),
        ("Biophysical_Tau_LocalCT1", "#059669", "Arm B: Bio τ + Local CT1"),
        ("Biophysical_Tau_CT1Ablated", "#d97706", "Arm C: Bio τ + CT1 Ablated"),
    ]):
        vals = [abs(res["arms"][an]["subtypes"][st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]
        errs = [res["arms"][an]["subtypes"][st]["best_axis_dsi"]["sd"] for st in T5_TYPES]
        ax.bar(x + (j - 1) * w, vals, w, yerr=errs, capsize=2.5, color=col, alpha=0.9, label=lbl)
    ax.axhline(0.20, color="#dc2626", ls="--", lw=1.2, label="|DSI| ≥ 0.20 Gate")
    ax.set_xticks(x); ax.set_xticklabels(T5_TYPES)
    ax.set_ylabel("|DSI| = |R_pref − R_null| / (R_pref + R_null)")
    ax.set_title("A. Direction Selectivity (Real v783 T5a–d)", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    # Panel B: Arm B T5a-d directional tuning vs Cloud Dim
    ax = axes[0, 1]
    xc = np.arange(len(STIM_CONDS))
    cols = ["#2563eb", "#0d9488", "#f59e0b", "#dc2626"]
    for i, st in enumerate(T5_TYPES):
        vals = [res["arms"]["Biophysical_Tau_LocalCT1"]["mean_hz"][st][c]["mean"] for c in STIM_CONDS]
        errs = [res["arms"]["Biophysical_Tau_LocalCT1"]["mean_hz"][st][c]["sd"] for c in STIM_CONDS]
        ax.errorbar(xc, vals, yerr=errs, marker="o", lw=2.0, capsize=2.5, color=cols[i], label=st)
    ax.set_xticks(xc); ax.set_xticklabels(["+u", "−u", "+v", "−v", "Cloud\nDim"])
    ax.set_ylabel("Mean T5 Firing Rate (Hz ± SD)")
    ax.set_title("B. Arm B (Bio τ + Local CT1) Tuning vs. Cloud Dim", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # Panel C: Tm1/Tm2/Tm4/Tm9 firing rates (Arm B vs Arm C on +u and cloud_dim)
    ax = axes[1, 0]
    xt = np.arange(len(TM_TYPES))
    wt = 0.20
    for j, (an, cond, col, lbl) in enumerate([
        ("Biophysical_Tau_LocalCT1", "+u", "#059669", "Arm B (+u)"),
        ("Biophysical_Tau_LocalCT1", "cloud_dim", "#0ea5e9", "Arm B (cloud)"),
        ("Biophysical_Tau_CT1Ablated", "+u", "#d97706", "Arm C (+u, no CT1)"),
        ("Biophysical_Tau_CT1Ablated", "cloud_dim", "#dc2626", "Arm C (cloud, no CT1)"),
    ]):
        vals = [res["arms"][an]["tm_hz"][tm][cond]["mean"] for tm in TM_TYPES]
        ax.bar(xt + (j - 1.5) * wt, vals, wt, color=col, alpha=0.88, label=lbl)
    ax.set_xticks(xt); ax.set_xticklabels(TM_TYPES)
    ax.set_ylabel("Mean Firing Rate (Hz)")
    ax.set_title("C. Transmedullary Relays (Tm9 Wake-Up Check)", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    # Panel D: Cloud Dim Suppression (T5 mean across subtypes + LPLC2_L)
    ax = axes[1, 1]
    t5_b = [float(np.mean([res["arms"]["Biophysical_Tau_LocalCT1"]["mean_hz"][st][c]["mean"] for st in T5_TYPES])) for c in STIM_CONDS]
    t5_c = [float(np.mean([res["arms"]["Biophysical_Tau_CT1Ablated"]["mean_hz"][st][c]["mean"] for st in T5_TYPES])) for c in STIM_CONDS]
    lp_b = [res["arms"]["Biophysical_Tau_LocalCT1"]["lplc2_hz"][c]["mean"] for c in STIM_CONDS]
    lp_c = [res["arms"]["Biophysical_Tau_CT1Ablated"]["lplc2_hz"][c]["mean"] for c in STIM_CONDS]
    ax.bar(xc - 0.27, t5_b, 0.18, color="#059669", label="T5 mean (Local CT1)")
    ax.bar(xc - 0.09, t5_c, 0.18, color="#d97706", label="T5 mean (CT1 Ablated)")
    ax.bar(xc + 0.09, lp_b, 0.18, color="#2563eb", label="LPLC2_L (Local CT1)")
    ax.bar(xc + 0.27, lp_c, 0.18, color="#7c3aed", label="LPLC2_L (CT1 Ablated)")
    ax.set_xticks(xc); ax.set_xticklabels(["+u", "−u", "+v", "−v", "Cloud\nDim"])
    ax.set_ylabel("Mean Firing Rate (Hz)")
    ax.set_title("D. Causal CT1 Effect: Bar vs. Full-Field Cloud Dim", fontweight="bold")
    ax.legend(fontsize=7.4); ax.grid(axis="y", alpha=0.25)

    g = res["gate"]
    fig.suptitle(
        f"Arc 5 Stage 2a-bis (exp_a5_02b) — Column-Local CT1 Moving-Stripe Gate | "
        f"G_5_2a_bis={g['G_5_2a_pass']} (B≥0.20: {g['arm_b_n_subtypes_pass']}/4, B>A: {g['arm_b_beats_uniform_n']}/4, "
        f"CloudSupp: {g['cloud_supp_pct_b_vs_c']:.1f}%)",
        fontsize=10.8, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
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
    t5_tensors: dict[str, torch.Tensor],
    tm_tensors: dict[str, torch.Tensor],
    lplc2_t: torch.Tensor,
    cond: str,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, float, float]:
    B = sim.batch_size
    dt = sim.params.dt
    ns = int(round(DUR_MS / dt))
    chunk = 200  # update stimulus position every 20 ms
    poi_l2 = torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64)
    poi_l3 = torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64)
    poi_all = torch.cat([poi_l2, poi_l3], dim=0)
    n2, n3 = len(l2_idx), len(l3_idx)

    sim.reset_state(); apl.reset(); ct1.reset(); sim.rng.manual_seed(seed)
    prev_dark_l2 = np.zeros(n2, dtype=np.float32)
    t5_cnt = {st: torch.zeros(B, device=sim.device) for st in T5_TYPES}
    tm_cnt = {tm: torch.zeros(B, device=sim.device) for tm in TM_TYPES}
    lp_cnt = torch.zeros(B, device=sim.device)
    g_t5_acc = 0.0
    g_tm9_acc = 0.0

    for c0 in range(0, ns, chunk):
        t_s = ((c0 + chunk * 0.5) * dt) / 1000.0
        if cond == "cloud_dim":
            lvl = 1.0 if (0.30 <= t_s <= 1.70) else 0.0
            dark2 = np.full(n2, lvl, dtype=np.float32)
            dark3 = np.full(n3, lvl, dtype=np.float32)
        else:
            pos = -0.75 + BAR_SPEED * t_s
            if cond == "+u":
                d2 = np.abs(l2_u - pos) < BAR_HALF_W
                d3 = np.abs(l3_u - pos) < BAR_HALF_W
            elif cond == "-u":
                d2 = np.abs(l2_u - (-pos)) < BAR_HALF_W
                d3 = np.abs(l3_u - (-pos)) < BAR_HALF_W
            elif cond == "+v":
                d2 = np.abs(l2_v - pos) < BAR_HALF_W
                d3 = np.abs(l3_v - pos) < BAR_HALF_W
            else:
                d2 = np.abs(l2_v - (-pos)) < BAR_HALF_W
                d3 = np.abs(l3_v - (-pos)) < BAR_HALF_W
            dark2 = d2.astype(np.float32)
            dark3 = d3.astype(np.float32)

        edge_on = np.clip(dark2 - prev_dark_l2, 0.0, 1.0)
        prev_dark_l2 = dark2
        r2 = DRIVE_HZ_L2 * (1.0 * dark2 + L2_EDGE_GAIN * edge_on)
        r3 = DRIVE_HZ_L3 * dark3
        r_vec = np.concatenate([r2, r3], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (n2 + n3, B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        n_c = min(chunk, ns - c0)
        for _ in range(n_c):
            apl.inject_into_g(sim.g)
            ct1.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            ct1.update(spk)
            sf = spk.to(torch.float32)
            for st in T5_TYPES:
                t5_cnt[st].add_(sf.index_select(0, t5_tensors[st]).mean(0))
            for tm in TM_TYPES:
                tm_cnt[tm].add_(sf.index_select(0, tm_tensors[tm]).mean(0))
            lp_cnt.add_(sf.index_select(0, lplc2_t).mean(0))
        g_t5_acc += float(ct1.g_eq[ct1.tgt_is_t5_t].mean().item()) * n_c
        g_tm9_acc += float(ct1.g_eq[ct1.tgt_is_tm9_t].mean().item()) * n_c

    t_sec = DUR_MS / 1000.0
    return (
        {st: (v / t_sec).cpu().numpy() for st, v in t5_cnt.items()},
        {tm: (v / t_sec).cpu().numpy() for tm, v in tm_cnt.items()},
        (lp_cnt / t_sec).cpu().numpy(),
        g_t5_acc / ns,
        g_tm9_acc / ns,
    )


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Stage 2a-bis (exp_a5_02b): Column-Local CT1 Moving-Stripe Gate ({device}) ===")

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
    conn = load_flywire_version(
        data_dir,
        version="783",
        w_syn=0.275,
        device=device,
        zero_out_pre_indices=[apl_l, apl_r, ct1_local.CT1_LEFT_IDX, ct1_local.CT1_RIGHT_IDX],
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

    # Propagate left-eye Tm1/Tm2/Tm4/Tm9 (u, v) coordinates from real L2/L3 synapses
    tm_uv = ct1_local.build_left_eye_tm_uv(
        pre_r, post_r, cnt_r, idx_to_rid, id_to_ct, id_to_side, l2_arr, l3_arr, tuple(TM_TYPES)
    )
    print("  Propagated left-eye Tm coords:", {k: len(v["idx"]) for k, v in tm_uv.items()})

    tau_vec, ct_counts = ct1_local.build_biophysical_tau_vec(idx_to_rid, id_to_ct, device)
    print("  Biophysical tau_m overrides:", ct_counts)

    t5_tensors = {st: torch.tensor(t5_idx[st], dtype=torch.int64, device=device) for st in T5_TYPES}
    tm_tensors = {tm: torch.tensor(tm_uv[tm]["idx"], dtype=torch.int64, device=device) for tm in TM_TYPES}
    lplc2_t = torch.tensor(lplc2_l, dtype=torch.int64, device=device)
    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    B = 8

    arm_specs = [
        ("Uniform_20ms_LocalCT1", None, CT1_GAIN),
        ("Biophysical_Tau_LocalCT1", tau_vec, CT1_GAIN),
        ("Biophysical_Tau_CT1Ablated", tau_vec, 0.0),
    ]

    arm_results: dict[str, Any] = {}
    ct1_stats: dict[str, Any] = {}
    for arm_name, tvec, gain in arm_specs:
        print(f"\n--- Running {arm_name} (B={B}, ct1_gain={gain}, speed={BAR_SPEED}, dur={DUR_MS} ms) ---")
        sim = LIFSimulator(N, B, conn.W_csr, params=lif, device=device, seed=601, tau_m_vec=tvec)
        apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
        ct1 = ct1_local.ColumnLocalCT1(
            B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
            w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
            sigma=0.08, r_col=0.16, ct1_gain=gain, device=device,
        )
        if not ct1_stats:
            ct1_stats = ct1.stats
            print("  ColumnLocalCT1 geometry:", json.dumps(ct1_stats))

        mean_hz = {st: {} for st in T5_TYPES}
        tm_hz = {tm: {} for tm in TM_TYPES}
        lp_hz = {}
        g_ct1_log = {}

        for ci, cond in enumerate(STIM_CONDS):
            t5_out, tm_out, lp_out, g_t5, g_tm9 = _run_condition(
                sim, apl, ct1, l2_idx, l2_u, l2_v, l3_idx, l3_u, l3_v,
                t5_tensors, tm_tensors, lplc2_t, cond, 700 + ci,
            )
            for st in T5_TYPES:
                mean_hz[st][cond] = {"mean": float(t5_out[st].mean()), "sd": float(t5_out[st].std(ddof=1)), "vals": t5_out[st].tolist()}
            for tm in TM_TYPES:
                tm_hz[tm][cond] = {"mean": float(tm_out[tm].mean()), "sd": float(tm_out[tm].std(ddof=1)), "vals": tm_out[tm].tolist()}
            lp_hz[cond] = {"mean": float(lp_out.mean()), "sd": float(lp_out.std(ddof=1)), "vals": lp_out.tolist()}
            g_ct1_log[cond] = {"mean_g_t5_mV": float(g_t5), "mean_g_tm9_mV": float(g_tm9)}
            print(
                f"  {cond:10s} | Tm1={tm_out['Tm1'].mean():5.1f} Tm2={tm_out['Tm2'].mean():5.1f} Tm4={tm_out['Tm4'].mean():5.1f} Tm9={tm_out['Tm9'].mean():5.1f} | "
                f"T5a={t5_out['T5a'].mean():5.2f} T5b={t5_out['T5b'].mean():5.2f} T5c={t5_out['T5c'].mean():5.2f} T5d={t5_out['T5d'].mean():5.2f} | "
                f"LPLC2={lp_out.mean():5.2f} | gCT1(T5/Tm9)={g_t5:+.2f}/{g_tm9:+.2f} mV"
            )

        sub_info = {}
        for st in T5_TYPES:
            pu = np.asarray(mean_hz[st]["+u"]["vals"]); nu = np.asarray(mean_hz[st]["-u"]["vals"])
            pv = np.asarray(mean_hz[st]["+v"]["vals"]); nv = np.asarray(mean_hz[st]["-v"]["vals"])
            dsi_u = (pu - nu) / (pu + nu + 1e-6)
            dsi_v = (pv - nv) / (pv + nv + 1e-6)
            if abs(dsi_u.mean()) >= abs(dsi_v.mean()):
                best_axis, best_dsi, p_pn = "u", dsi_u, _welch(pu, nu)["p"]
            else:
                best_axis, best_dsi, p_pn = "v", dsi_v, _welch(pv, nv)["p"]
            sub_info[st] = {
                "dsi_u": {"mean": float(dsi_u.mean()), "sd": float(dsi_u.std(ddof=1)), "vals": dsi_u.tolist()},
                "dsi_v": {"mean": float(dsi_v.mean()), "sd": float(dsi_v.std(ddof=1)), "vals": dsi_v.tolist()},
                "best_axis": best_axis,
                "best_axis_dsi": {"mean": float(best_dsi.mean()), "sd": float(best_dsi.std(ddof=1)), "vals": best_dsi.tolist()},
                "pref_vs_null_p": p_pn,
            }
            print(f"    -> {st} best_axis={best_axis} DSI={best_dsi.mean():+.3f} (p={p_pn:.2e})")

        arm_results[arm_name] = {
            "ct1_gain": float(gain),
            "mean_hz": mean_hz,
            "tm_hz": tm_hz,
            "lplc2_hz": lp_hz,
            "g_ct1_mV": g_ct1_log,
            "subtypes": sub_info,
        }
        del sim, apl, ct1
        torch.cuda.empty_cache()

    # Gates & comparisons
    n_pass_b = 0
    n_beats_a = 0
    arm_b_vs_a = {}
    arm_b_vs_c = {}
    for st in T5_TYPES:
        sb = arm_results["Biophysical_Tau_LocalCT1"]["subtypes"][st]
        sa = arm_results["Uniform_20ms_LocalCT1"]["subtypes"][st]
        sc = arm_results["Biophysical_Tau_CT1Ablated"]["subtypes"][st]
        if abs(sb["best_axis_dsi"]["mean"]) >= 0.20 and sb["pref_vs_null_p"] < 0.01:
            n_pass_b += 1
        wt_ba = _welch(np.abs(sb["best_axis_dsi"]["vals"]), np.abs(sa["best_axis_dsi"]["vals"]))
        if wt_ba["diff"] > 0 and wt_ba["p"] < 0.01:
            n_beats_a += 1
        arm_b_vs_a[st] = wt_ba
        arm_b_vs_c[st] = _welch(np.abs(sb["best_axis_dsi"]["vals"]), np.abs(sc["best_axis_dsi"]["vals"]))

    # Causal cloud suppression: T5 mean across subtypes on cloud_dim (Arm B vs Arm C)
    cloud_b_vals = np.mean([arm_results["Biophysical_Tau_LocalCT1"]["mean_hz"][st]["cloud_dim"]["vals"] for st in T5_TYPES], axis=0)
    cloud_c_vals = np.mean([arm_results["Biophysical_Tau_CT1Ablated"]["mean_hz"][st]["cloud_dim"]["vals"] for st in T5_TYPES], axis=0)
    cloud_supp_test = _welch(cloud_b_vals, cloud_c_vals)
    cloud_supp_pct = 100.0 * (1.0 - float(cloud_b_vals.mean()) / max(float(cloud_c_vals.mean()), 1e-6))

    g_pass = bool(n_pass_b >= 3 and n_beats_a >= 3)
    out = {
        "experiment": "exp_a5_02b_column_local_ct1_stripe",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "stimulus": {"bar_half_w": BAR_HALF_W, "bar_speed": BAR_SPEED, "dur_ms": DUR_MS, "drive_hz_l2": DRIVE_HZ_L2, "l2_edge_gain": L2_EDGE_GAIN, "drive_hz_l3": DRIVE_HZ_L3},
        "front_door_calibration": ct1_local.FRONT_DOOR_CALIBRATION,
        "tau_map_ms": ct1_local.TAU_MAP_MS,
        "ct1_geometry": ct1_stats,
        "arms": arm_results,
        "arm_b_vs_a_abs_dsi": arm_b_vs_a,
        "arm_b_vs_c_abs_dsi": arm_b_vs_c,
        "cloud_dim_t5_b_vs_c": cloud_supp_test,
        "gate": {
            "arm_b_n_subtypes_pass": n_pass_b,
            "arm_b_beats_uniform_n": n_beats_a,
            "cloud_supp_pct_b_vs_c": float(cloud_supp_pct),
            "G_5_2a_pass": g_pass,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_2a_bis VERDICT] pass={g_pass} (B≥0.20: {n_pass_b}/4, B>A: {n_beats_a}/4, CloudSupp: {cloud_supp_pct:.1f}%) | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
