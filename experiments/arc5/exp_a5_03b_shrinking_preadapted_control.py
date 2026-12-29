"""Arc 5 Follow-Up (exp_a5_03b): Pre-Adapted Shrinking-Shadow Control.

Isolates pure shrinking-edge motion from the t=0 onset-flash artifact caught in exp_a5_03
(where time-reversing Expanding_Loom flashed a full-eye dark disk ON instantaneously at t=0,
driving Shrinking_Shadow's entire peak at t=30 ms). Keeps exp_a5_03_pixel_looming_and_lv.json
(G_5_3a=FAIL) completely untouched and logged verbatim.

Uses the EXACT same locked FlyWire v783 riverbed (min_w=1, W_csr untouched, ColumnLocalCT1
ct1_gain=0.25, Biophysical_Tau, FullConnectomeGradedAPL, L2_SUST=550 + 0.8x edge, L3=1500, B=8):
  - Pre-adaptation hold (300 ms, t=0..300 ms, NOT scored):
      * Expanding_Loom_PreAdapted:   steady bright (dark=0)
      * Passing_Cloud_PreAdapted:    steady bright (dark=0)
      * Shrinking_Shadow_PreAdapted: steady full dark disk (r=r_max) so onset flash decays!
  - Scored 1.2 s motion window (t=300..1500 ms):
      * Expanding_Loom_PreAdapted:   l/v=30 ms expanding disk (collision at t=1350 ms)
      * Passing_Cloud_PreAdapted:    exact luminance-matched uniform darkening
      * Shrinking_Shadow_PreAdapted: smooth shrinking disk (r_max -> 0, exact reverse radius)

Saves:
  - results/arc5/exp_a5_03b_shrinking_preadapted_control.json
  - results/arc5/exp_a5_03b_shrinking_preadapted_control.png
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
OUT_JSON = OUT_DIR / "exp_a5_03b_shrinking_preadapted_control.json"
OUT_PNG = OUT_DIR / "exp_a5_03b_shrinking_preadapted_control.png"

T5_TYPES = ct1_local.T5_TYPES
CONDS = ["Passing_Cloud_PreAdapted", "Shrinking_Shadow_PreAdapted", "Expanding_Loom_PreAdapted"]

PRE_ADAPT_MS = 300.0
MOTION_MS = 1200.0
T_COLL_MOTION_S = 1.05
CHUNK_STEPS = 200          # 20 ms frames
LV_MS = 30.0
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


def _loom_radius(t_s: float, l_over_v_ms: float = LV_MS, t_coll_s: float = T_COLL_MOTION_S) -> float:
    l_over_v_s = l_over_v_ms / 1000.0
    t_ttc = max(t_coll_s - t_s, 0.015)
    return float(min(1.3, 0.08 + 0.14 * math.tan(min(1.42, math.atan(l_over_v_s / t_ttc)))))


def _build_frames(cond: str, l2_r: np.ndarray, l3_r: np.ndarray, n_pre: int, n_mot: int, chunk_dt_s: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    loom_d2, loom_d3 = [], []
    for fi in range(n_mot):
        t_s = (fi + 0.5) * chunk_dt_s
        rad = _loom_radius(t_s)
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


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=140)
    fig.patch.set_facecolor("white")

    x = np.arange(len(CONDS))
    lbls = ["Passing\nCloud", "Shrinking\n(Pre-Adapted)", "Expanding\nLoom"]
    w = 0.20

    # Panel A: VPNs
    ax = axes[0]
    for j, (k, l, c) in enumerate([("LPLC2_L", "LPLC2_L", "#2563eb"), ("LC4_L", "LC4_L", "#0d9488"), ("T5a", "T5a", "#f59e0b"), ("LC9_L", "LC9_L", "#7c3aed")]):
        m = [res["arms"][cn][k]["mean_hz"]["mean"] for cn in CONDS]
        s = [res["arms"][cn][k]["mean_hz"]["sd"] for cn in CONDS]
        ax.bar(x + (j - 1.5) * w, m, w, yerr=s, capsize=2, color=c, label=l)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Motion-Window Mean Rate (Hz ± SD)")
    ax.set_title("A. Pre-Adapted Motion Window: Visual Cells", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel B: Escape / Freeze DNs
    ax = axes[1]
    for j, (k, l, c) in enumerate([("DNp01_L", "DNp01_L (GF)", "#dc2626"), ("DNp04_L", "DNp04_L", "#ea580c"), ("DNp06_R", "DNp06_R", "#059669"), ("DNp09_L", "DNp09_L", "#2563eb")]):
        m = [res["arms"][cn][k]["mean_hz"]["mean"] for cn in CONDS]
        s = [res["arms"][cn][k]["mean_hz"]["sd"] for cn in CONDS]
        ax.bar(x + (j - 1.5) * w, m, w, yerr=s, capsize=2, color=c, label=l)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Motion-Window Mean Rate (Hz ± SD)")
    ax.set_title("B. Pre-Adapted Motion Window: Downstream DNs", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel C: PSTH comparison of DNp04_L & LPLC2_L across motion window (0..1200 ms)
    ax = axes[2]
    tm = np.asarray(res["motion_psth_time_ms"])
    for cn, c, ls in [("Expanding_Loom_PreAdapted", "#dc2626", "-"), ("Shrinking_Shadow_PreAdapted", "#2563eb", "--"), ("Passing_Cloud_PreAdapted", "#64748b", ":")]:
        ax.plot(tm, res["arms"][cn]["DNp04_L"]["psth_hz"], color=c, ls=ls, lw=1.9, label=f"DNp04: {cn.split('_')[0]}")
    ax.axvline(T_COLL_MOTION_S * 1000.0, color="#111827", ls="-.", lw=1.0, label="Loom Collision (1050 ms)")
    ax.set_xlabel("Motion-Window Time (ms, after 300 ms pre-adapt)")
    ax.set_ylabel("DNp04_L Rate (Hz)")
    ax.set_title("C. Pure Motion PSTH (Onset Flash Removed)", fontweight="bold")
    ax.legend(fontsize=7.4); ax.grid(alpha=0.25)

    g = res["gates"]
    fig.suptitle(
        f"Arc 5 Follow-Up (exp_a5_03b) — Pre-Adapted Shrinking-Shadow Control | "
        f"G_5_3a_preadapted={g['G_5_3a_preadapted_pass']} "
        f"(LPLC2={g['lplc2_selective']}, DN={g['downstream_dn_selective']})",
        fontsize=11.0, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Follow-Up (exp_a5_03b): Pre-Adapted Shrinking-Shadow Control ({device}) ===")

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
        data_dir, version="783", w_syn=0.275, device=device,
        zero_out_pre_indices=[apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX],
        repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False)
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

    track_groups = {
        **{st: [int(r[0]) for r in ret["t5_left_uv"][st]] for st in T5_TYPES},
        "LPLC2_L": list(inv["LPLC2"]["left_idx"]),
        "LC4_L": list(inv["LC4"]["left_idx"]),
        "LC9_L": list(inv["LC9"]["left_idx"]),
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
    chunk_dt_s = (CHUNK_STEPS * lif.dt) / 1000.0
    t_mot_ms = (np.arange(n_mot) + 0.5) * (CHUNK_STEPS * lif.dt)
    poi_all = torch.cat([
        torch.from_numpy(l2_idx).to(device=device, dtype=torch.int64),
        torch.from_numpy(l3_idx).to(device=device, dtype=torch.int64),
    ], dim=0)

    sim = LIFSimulator(N, B, conn.W_csr, params=lif, device=device, seed=951, tau_m_vec=tau_vec)
    apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    ct1 = ct1_local.ColumnLocalCT1(
        B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
        w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
        sigma=0.08, r_col=0.16, ct1_gain=CT1_GAIN, device=device,
    )

    arms_out: dict[str, Any] = {}
    for ci, cond in enumerate(CONDS):
        d2_f, d3_f = _build_frames(cond, l2_r, l3_r, n_pre, n_mot, chunk_dt_s)
        sim.reset_state(); apl.reset(); ct1.reset(); sim.rng.manual_seed(960 + ci)
        prev_d2 = np.zeros(len(l2_idx), dtype=np.float32)
        psth = {k: np.zeros((n_mot, B), dtype=np.float32) for k in track_t}
        first_ms = {k: np.full(B, np.nan, dtype=np.float32) for k in track_t}

        for fi in range(n_pre + n_mot):
            d2, d3 = d2_f[fi], d3_f[fi]
            edge_on = np.clip(d2 - prev_d2, 0.0, 1.0)
            prev_d2 = d2
            r2 = DRIVE_HZ_L2 * (1.0 * d2 + L2_EDGE_GAIN * edge_on)
            r3 = DRIVE_HZ_L3 * d3
            r_vec = np.concatenate([r2, r3], axis=0)[:, None]
            rates = torch.from_numpy(np.broadcast_to(r_vec, (len(l2_idx) + len(l3_idx), B)).copy()).to(device)
            pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

            score = fi >= n_pre
            mi = fi - n_pre
            bc = {k: torch.zeros(B, device=device) for k in track_t} if score else None
            ba = {k: torch.zeros(B, dtype=torch.bool, device=device) for k in track_t} if score else None
            for _ in range(CHUNK_STEPS):
                apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g)
                spk = sim.step(pi, pp)
                apl.update(spk); ct1.update(spk)
                if score:
                    sf = spk.to(torch.float32)
                    for k, t_i in track_t.items():
                        m = sf.index_select(0, t_i).mean(0)
                        bc[k].add_(m)
                        ba[k] |= (m > 0.0)
            if score:
                for k in track_t:
                    psth[k][mi] = (bc[k] / chunk_dt_s).cpu().numpy()
                    hit = ba[k].cpu().numpy()
                    upd = np.isnan(first_ms[k]) & hit
                    first_ms[k][upd] = t_mot_ms[mi]

        rec: dict[str, Any] = {}
        for k in track_t:
            mv = psth[k].mean(axis=0)
            pv = psth[k].max(axis=0)
            lv = first_ms[k][np.isfinite(first_ms[k])]
            rec[k] = {
                "mean_hz": {"mean": float(mv.mean()), "sd": float(mv.std(ddof=1)), "vals": mv.tolist()},
                "peak_hz": {"mean": float(pv.mean()), "sd": float(pv.std(ddof=1)), "vals": pv.tolist()},
                "first_spk_motion_ms": float(lv.mean()) if lv.size else None,
                "psth_hz": psth[k].mean(axis=1).tolist(),
            }
        dlr = np.asarray(rec["DNa02_L"]["mean_hz"]["vals"]) - np.asarray(rec["DNa02_R"]["mean_hz"]["vals"])
        rec["DNa02_L_minus_R"] = {"mean": float(dlr.mean()), "sd": float(dlr.std(ddof=1)), "vals": dlr.tolist()}
        arms_out[cond] = rec
        print(
            f"  {cond:28s} | T5a={rec['T5a']['mean_hz']['mean']:5.2f} LPLC2={rec['LPLC2_L']['mean_hz']['mean']:5.2f} "
            f"LC4={rec['LC4_L']['mean_hz']['mean']:5.2f} | DNp01_L={rec['DNp01_L']['mean_hz']['mean']:5.2f} "
            f"DNp04_L={rec['DNp04_L']['mean_hz']['mean']:5.2f} DNp06_R={rec['DNp06_R']['mean_hz']['mean']:5.2f} "
            f"DNp09_L={rec['DNp09_L']['mean_hz']['mean']:5.2f} | DNa02(L-R)={dlr.mean():+5.2f}"
        )

    lp_vc = _welch(arms_out["Expanding_Loom_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"], arms_out["Passing_Cloud_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"])
    lp_vs = _welch(arms_out["Expanding_Loom_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"], arms_out["Shrinking_Shadow_PreAdapted"]["LPLC2_L"]["mean_hz"]["vals"])
    dn_tests = {}
    dn_ok = False
    for dn in ("DNp01_L", "DNp04_L", "DNp06_R"):
        vc = _welch(arms_out["Expanding_Loom_PreAdapted"][dn]["mean_hz"]["vals"], arms_out["Passing_Cloud_PreAdapted"][dn]["mean_hz"]["vals"])
        vs = _welch(arms_out["Expanding_Loom_PreAdapted"][dn]["mean_hz"]["vals"], arms_out["Shrinking_Shadow_PreAdapted"][dn]["mean_hz"]["vals"])
        dn_tests[dn] = {"loom_vs_cloud": vc, "loom_vs_shrink": vs}
        if vc["diff"] > 0 and vc["p"] < 0.01 and vs["diff"] > 0 and vs["p"] < 0.01:
            dn_ok = True
    lp_ok = bool(lp_vc["diff"] > 0 and lp_vc["p"] < 0.01 and lp_vs["diff"] > 0 and lp_vs["p"] < 0.01)
    g_pass = bool(lp_ok and dn_ok)

    out = {
        "experiment": "exp_a5_03b_shrinking_preadapted_control",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "protocol": {"pre_adapt_ms": PRE_ADAPT_MS, "motion_ms": MOTION_MS, "t_coll_motion_s": T_COLL_MOTION_S, "lv_ms": LV_MS},
        "front_door_calibration": ct1_local.FRONT_DOOR_CALIBRATION,
        "motion_psth_time_ms": t_mot_ms.tolist(),
        "arms": arms_out,
        "tests": {"LPLC2_loom_vs_cloud": lp_vc, "LPLC2_loom_vs_shrink": lp_vs, "downstream_dns": dn_tests},
        "gates": {"lplc2_selective": lp_ok, "downstream_dn_selective": dn_ok, "G_5_3a_preadapted_pass": g_pass},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_3a_preadapted VERDICT] pass={g_pass} (LPLC2={lp_ok}, DN={dn_ok}) | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
