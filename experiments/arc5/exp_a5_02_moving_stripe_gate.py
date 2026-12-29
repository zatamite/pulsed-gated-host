"""Arc 5 Stage 2a (Gate G_5_2a): Moving-Stripe Direction-Selectivity Gate on Real v783 T5a-d.

Enters cleanly at the graded OFF lamina front door (L2 fast transient darkening + L3 sustained OFF;
explicitly documents broken raw v783 R1-6 ACh labels in place of histamine -1) while keeping ALL
L2/L3 -> Tm1/2/4/9 -> T5a-d and CT1 -> T5a-d pathways 100% real published FlyWire v783 wiring
(min_w=1 intact, zero backprop, zero hand-wired shortcuts).

Pits two parallel arms (B=16, N=8 replicates/arm) across 4 cardinal bar directions (+u, -u, +v, -v)
plus a Full-Field Dimming ("Passing Cloud") control:
  - Arm A (Uniform_Shiu_LIF):       tau_m = 20.0 ms on all 138,639 neurons.
  - Arm B (Biophysical_CellType_Tau): L2=10, L3=45, Tm1/Tm2/Tm4=12, Tm9=65, CT1=10 ms, rest=20 ms.

Saves:
  - results/arc5/exp_a5_02_moving_stripe_gate.json
  - results/arc5/exp_a5_02_moving_stripe_gate.png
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
for sub in ("", "experiments/arc3", "experiments/arc4"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import riverbed_v4 as rv4
from src.connectome import load_flywire_version
from src.neurons import LIFParams, LIFSimulator

OUT_DIR = REPO_ROOT / "results" / "arc5"
AUDIT_JSON = OUT_DIR / "audit_optic_lobe_foundation.json"
OUT_JSON = OUT_DIR / "exp_a5_02_moving_stripe_gate.json"
OUT_PNG = OUT_DIR / "exp_a5_02_moving_stripe_gate.png"

STIM_CONDS = ["+u", "-u", "+v", "-v", "cloud_dim"]
T5_TYPES = ["T5a", "T5b", "T5c", "T5d"]
BAR_HALF_W = 0.22
BAR_SPEED = 2.0        # normalized units / sec across [-1.3, +1.3]
DUR_MS = 1000.0        # 1.0 s sweep
DRIVE_HZ_L2 = 220.0    # fast transient OFF darkening peak onto L2
DRIVE_HZ_L3 = 180.0    # sustained OFF darkening onto L3
TAU_MAP_MS = {
    "L2": 10.0,
    "L3": 45.0,
    "Tm1": 12.0,
    "Tm2": 12.0,
    "Tm4": 12.0,
    "Tm9": 65.0,
    "CT1": 10.0,
}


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
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=140)
    fig.patch.set_facecolor("white")

    # Panel A: Best |DSI| per T5 subtype (Uniform vs Biophysical tau_m)
    ax = axes[0]
    x = np.arange(4)
    w = 0.34
    ua = [abs(res["arms"]["Uniform_Shiu_LIF"]["subtypes"][st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]
    us = [res["arms"]["Uniform_Shiu_LIF"]["subtypes"][st]["best_axis_dsi"]["sd"] for st in T5_TYPES]
    ba = [abs(res["arms"]["Biophysical_CellType_Tau"]["subtypes"][st]["best_axis_dsi"]["mean"]) for st in T5_TYPES]
    bs = [res["arms"]["Biophysical_CellType_Tau"]["subtypes"][st]["best_axis_dsi"]["sd"] for st in T5_TYPES]
    ax.bar(x - w/2, ua, w, yerr=us, capsize=3, color="#64748b", label="Arm A: Uniform τ=20ms")
    ax.bar(x + w/2, ba, w, yerr=bs, capsize=3, color="#059669", label="Arm B: Cell-Type τ_m")
    ax.axhline(0.20, color="#dc2626", ls="--", lw=1.2, label="|DSI| ≥ 0.20 Gate")
    ax.set_xticks(x); ax.set_xticklabels(T5_TYPES)
    ax.set_ylabel("|DSI| = |R_pref − R_null| / (R_pref + R_null)")
    ax.set_title("A. Direction Selectivity Across Real v783 T5a–d", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel B: Arm B mean firing rates across 4 directions + Cloud Dim
    ax = axes[1]
    xc = np.arange(len(STIM_CONDS))
    cols = ["#2563eb", "#0d9488", "#f59e0b", "#dc2626"]
    for i, st in enumerate(T5_TYPES):
        vals = [res["arms"]["Biophysical_CellType_Tau"]["mean_hz"][st][c]["mean"] for c in STIM_CONDS]
        ax.plot(xc, vals, marker="o", lw=2.0, color=cols[i], label=st)
    ax.set_xticks(xc); ax.set_xticklabels(["+u", "−u", "+v", "−v", "Cloud\nDim"])
    ax.set_ylabel("Mean T5 Firing Rate (Hz)")
    ax.set_title("B. Arm B Directional Tuning vs. Passing Cloud", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # Panel C: LPLC2_L response to Moving Bar vs Full-Field Cloud Dim
    ax = axes[2]
    u_lp = [res["arms"]["Uniform_Shiu_LIF"]["lplc2_hz"][c]["mean"] for c in STIM_CONDS]
    b_lp = [res["arms"]["Biophysical_CellType_Tau"]["lplc2_hz"][c]["mean"] for c in STIM_CONDS]
    ax.bar(xc - w/2, u_lp, w, color="#64748b", label="Arm A: Uniform τ")
    ax.bar(xc + w/2, b_lp, w, color="#2563eb", label="Arm B: Cell-Type τ")
    ax.set_xticks(xc); ax.set_xticklabels(["+u", "−u", "+v", "−v", "Cloud\nDim"])
    ax.set_ylabel("Mean LPLC2_L Firing Rate (Hz)")
    ax.set_title("C. Downstream LPLC2_L (Moving Bar vs Cloud)", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Arc 5 Stage 2a (exp_a5_02) — Moving-Stripe Gate | G_5_2a={res['gate']['G_5_2a_pass']} "
        f"(Arm B subtypes ≥0.20: {res['gate']['arm_b_n_subtypes_pass']}/4)",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _run_condition(
    sim: LIFSimulator, apl, l2_idx: np.ndarray, l2_u: np.ndarray, l2_v: np.ndarray,
    l3_idx: np.ndarray, l3_u: np.ndarray, l3_v: np.ndarray,
    t5_tensors: dict[str, torch.Tensor], lplc2_t: torch.Tensor,
    cond: str, seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    B = sim.batch_size
    dt = sim.params.dt
    ns = int(round(DUR_MS / dt))
    chunk = 200  # update stimulus bar position every 20 ms (smooth relative to tau_m/syn)
    poi_l2 = torch.from_numpy(l2_idx).to(device=sim.device, dtype=torch.int64)
    poi_l3 = torch.from_numpy(l3_idx).to(device=sim.device, dtype=torch.int64)
    poi_all = torch.cat([poi_l2, poi_l3], dim=0)
    n2, n3 = len(l2_idx), len(l3_idx)

    sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed)
    prev_dark_l2 = np.zeros(n2, dtype=np.float32)
    t5_cnt = {st: torch.zeros(B, device=sim.device) for st in T5_TYPES}
    lp_cnt = torch.zeros(B, device=sim.device)

    for c0 in range(0, ns, chunk):
        t_s = ((c0 + chunk * 0.5) * dt) / 1000.0
        if cond == "cloud_dim":
            # Full-field sudden darkening ramp over 0.2..0.7s
            lvl = 1.0 if (0.20 <= t_s <= 0.70) else 0.0
            dark2 = np.full(n2, lvl, dtype=np.float32)
            dark3 = np.full(n3, lvl, dtype=np.float32)
        else:
            pos = -1.0 + BAR_SPEED * t_s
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

        # L2 transient OFF (sustained + strong leading-edge derivative) + L3 sustained OFF
        edge_on = np.clip(dark2 - prev_dark_l2, 0.0, 1.0)
        prev_dark_l2 = dark2
        r2 = DRIVE_HZ_L2 * (0.45 * dark2 + 1.00 * edge_on)
        r3 = DRIVE_HZ_L3 * dark3
        r_vec = np.concatenate([r2, r3], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (n2 + n3, B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)
        for _ in range(min(chunk, ns - c0)):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            sf = spk.to(torch.float32)
            for st in T5_TYPES:
                t5_cnt[st].add_(sf.index_select(0, t5_tensors[st]).mean(0))
            lp_cnt.add_(sf.index_select(0, lplc2_t).mean(0))

    t_sec = DUR_MS / 1000.0
    return {st: (v / t_sec).cpu().numpy() for st, v in t5_cnt.items()}, (lp_cnt / t_sec).cpu().numpy()


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Stage 2a (exp_a5_02): Moving-Stripe DSI Gate ({device}) ===")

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
    conn = load_flywire_version(data_dir, version="783", w_syn=0.275, device=device, zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True)
    N = conn.n_neurons
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    # Build biophysical per-neuron tau_m vector for Arm B
    tau_vec = torch.full((N,), 20.0, dtype=torch.float32, device=device)
    ct_counts = {}
    for i, rid in enumerate(idx_to_rid):
        ct = id_to_ct.get(rid, "")
        if ct in TAU_MAP_MS:
            tau_vec[i] = TAU_MAP_MS[ct]
            ct_counts[ct] = ct_counts.get(ct, 0) + 1
    print("  Arm B cell-type tau_m overrides:", ct_counts)

    t5_tensors = {st: torch.tensor(t5_idx[st], dtype=torch.int64, device=device) for st in T5_TYPES}
    lplc2_t = torch.tensor(lplc2_l, dtype=torch.int64, device=device)
    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    B = 8  # N=8 replicates per arm, run Arm A then Arm B with identical RNG seeds

    arm_results: dict[str, Any] = {}
    for arm_name, tvec in [("Uniform_Shiu_LIF", None), ("Biophysical_CellType_Tau", tau_vec)]:
        print(f"\n--- Running {arm_name} (B={B}, 5 stimulus conditions) ---")
        sim = LIFSimulator(N, B, conn.W_csr, params=lif, device=device, seed=601, tau_m_vec=tvec)
        apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
        mean_hz = {st: {} for st in T5_TYPES}
        lp_hz = {}
        for ci, cond in enumerate(STIM_CONDS):
            t5_out, lp_out = _run_condition(sim, apl, l2_idx, l2_u, l2_v, l3_idx, l3_u, l3_v, t5_tensors, lplc2_t, cond, 700 + ci)
            for st in T5_TYPES:
                mean_hz[st][cond] = {"mean": float(t5_out[st].mean()), "sd": float(t5_out[st].std(ddof=1)), "vals": t5_out[st].tolist()}
            lp_hz[cond] = {"mean": float(lp_out.mean()), "sd": float(lp_out.std(ddof=1)), "vals": lp_out.tolist()}
            print(
                f"  {cond:10s} | T5a={t5_out['T5a'].mean():5.2f} T5b={t5_out['T5b'].mean():5.2f} "
                f"T5c={t5_out['T5c'].mean():5.2f} T5d={t5_out['T5d'].mean():5.2f} | LPLC2_L={lp_out.mean():5.2f}"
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
        arm_results[arm_name] = {"mean_hz": mean_hz, "lplc2_hz": lp_hz, "subtypes": sub_info}
        del sim, apl
        torch.cuda.empty_cache()

    # Pre-registered gate G_5_2a
    n_pass_b = 0
    n_beats_a = 0
    arm_b_vs_a = {}
    for st in T5_TYPES:
        sb = arm_results["Biophysical_CellType_Tau"]["subtypes"][st]
        sa = arm_results["Uniform_Shiu_LIF"]["subtypes"][st]
        ok_b = abs(sb["best_axis_dsi"]["mean"]) >= 0.20 and sb["pref_vs_null_p"] < 0.01
        if ok_b:
            n_pass_b += 1
        wt = _welch(np.abs(sb["best_axis_dsi"]["vals"]), np.abs(sa["best_axis_dsi"]["vals"]))
        if wt["diff"] > 0 and wt["p"] < 0.01:
            n_beats_a += 1
        arm_b_vs_a[st] = wt

    g_pass = bool(n_pass_b >= 3 and n_beats_a >= 3)
    out = {
        "experiment": "exp_a5_02_moving_stripe_gate",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "tau_map_ms": TAU_MAP_MS,
        "arms": arm_results,
        "arm_b_vs_a_abs_dsi": arm_b_vs_a,
        "gate": {
            "arm_b_n_subtypes_pass": n_pass_b,
            "arm_b_beats_uniform_n": n_beats_a,
            "G_5_2a_pass": g_pass,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_2a VERDICT] pass={g_pass} (B≥0.20: {n_pass_b}/4, B>A: {n_beats_a}/4) | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
