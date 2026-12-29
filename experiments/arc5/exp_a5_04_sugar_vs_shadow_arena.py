"""Arc 5 Stage 3b (Gate G_5_3c): Full-Pathway Sugar-vs-Shadow Conflict Arena.

ZERO VPN shortcuts — pure left-eye L2 + L3 pixel array -> real FlyWire v783 optic lobe
(ColumnLocalCT1 + Biophysical cell-type tau_m) -> downstream escape/freeze/steering DNs
competing naturally with the trained KC -> MBON odor-approach loop (keyed_local_mbon_pe_full_adapt,
FullConnectomeGradedAPL, HomeostaticBank, min_w=1 intact, @torch.no_grad()).

3 Parallel Arms (B=24, N=8 replicates/arm):
  - Lanes  0.. 7: No_Shadow
  - Lanes  8..15: Passing_Cloud (exact luminance-matched to Expanding_Loom_20ms)
  - Lanes 16..23: Expanding_Loom_20ms (l/v = 20 ms centered on left eye)

Protocol:
  1. Train 3 cycles: LH_Odor1 (DP1m, DM4) + PAM (Sugar); LH_Odor2 (DP1l, DL2v, VA2) + PPL1 (Bitter).
  2. Left-biased LH_Odor1 tracking (160L / 60R ALPNs):
       - pre_odor:     500 ms (no visual stimulus)
       - during_stim: 1000 ms (visual pixel stimulus active on lanes 8..23, collision at 900 ms)
       - post_stim:    500 ms (recovery, no visual stimulus)
  3. Clean frozen odor recall (LH_Odor1 vs LH_Odor2, 600 ms each).
  4. Final MN9_L Sugar/Bitter suppression reflex check (800 ms each).

Saves:
  - results/arc5/exp_a5_04_sugar_vs_shadow_arena.json
  - results/arc5/exp_a5_04_sugar_vs_shadow_arena.png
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
from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

OUT_DIR = REPO_ROOT / "results" / "arc5"
AUDIT_JSON = OUT_DIR / "audit_optic_lobe_foundation.json"
OUT_JSON = OUT_DIR / "exp_a5_04_sugar_vs_shadow_arena.json"
OUT_PNG = OUT_DIR / "exp_a5_04_sugar_vs_shadow_arena.png"

ARMS = ["No_Shadow", "Passing_Cloud", "Expanding_Loom_20ms"]
ARM_SLICES = {"No_Shadow": slice(0, 8), "Passing_Cloud": slice(8, 16), "Expanding_Loom_20ms": slice(16, 24)}
CHUNK_STEPS = 200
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


def _loom_radius(t_s: float, l_over_v_ms: float = 20.0, t_coll_s: float = 0.90) -> float:
    l_over_v_s = l_over_v_ms / 1000.0
    t_ttc = max(t_coll_s - t_s, 0.015)
    return float(min(1.3, 0.08 + 0.14 * math.tan(min(1.42, math.atan(l_over_v_s / t_ttc)))))


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=140)
    fig.patch.set_facecolor("white")

    wins = ["pre_odor", "during_stim", "post_stim"]
    xw = np.arange(3)
    cols = {"No_Shadow": "#64748b", "Passing_Cloud": "#0ea5e9", "Expanding_Loom_20ms": "#dc2626"}

    # Panel A: DNa02(L-R) across conflict windows
    ax = axes[0, 0]
    w = 0.25
    for j, arm in enumerate(ARMS):
        m = [res["conflict"][arm][k]["DNa02_L_minus_R"]["mean"] for k in wins]
        s = [res["conflict"][arm][k]["DNa02_L_minus_R"]["sd"] for k in wins]
        ax.bar(xw + (j - 1) * w, m, w, yerr=s, capsize=2.5, color=cols[arm], label=arm)
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xw); ax.set_xticklabels(["Pre-Stim\n(0–0.5s)", "During Stim\n(0.5–1.5s)", "Post-Stim\n(1.5–2.0s)"])
    ax.set_ylabel("DNa02 (L − R) Hz  [+Left / −Right]")
    ax.set_title("A. Odor Steering Override (Left-Biased Sugar vs Left-Eye Pixels)", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel B: Escape/Freeze DNs during stimulus window
    ax = axes[0, 1]
    dn_keys = ["LPLC2_L", "LC4_L", "DNp01_L", "DNp04_L", "DNp06_R", "DNp09_L"]
    xd = np.arange(len(dn_keys))
    for j, arm in enumerate(ARMS):
        m = [res["conflict"][arm]["during_stim"][k]["mean"] for k in dn_keys]
        s = [res["conflict"][arm]["during_stim"][k]["sd"] for k in dn_keys]
        ax.bar(xd + (j - 1) * w, m, w, yerr=s, capsize=2.0, color=cols[arm], label=arm)
    ax.set_xticks(xd); ax.set_xticklabels(dn_keys, fontsize=7.8, rotation=12)
    ax.set_ylabel("Mean Firing Rate (Hz ± SD)")
    ax.set_title("B. Visual & Escape DN Activity During Conflict Window", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel C: Recall valence integrity
    ax = axes[1, 0]
    rlbls = ["LH_Odor1\nValence", "LH_Odor2\nValence", "Pair\nScore"]
    xr = np.arange(3)
    for j, arm in enumerate(ARMS):
        m = [res["recall"][arm]["v_lh1"]["mean"], res["recall"][arm]["v_lh2"]["mean"], res["recall"][arm]["pair"]["mean"]]
        s = [res["recall"][arm]["v_lh1"]["sd"], res["recall"][arm]["v_lh2"]["sd"], res["recall"][arm]["pair"]["sd"]]
        ax.bar(xr + (j - 1) * w, m, w, yerr=s, capsize=2.5, color=cols[arm], label=arm)
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xr); ax.set_xticklabels(rlbls)
    ax.set_ylabel("Frozen Odor Recall Valence")
    ax.set_title("C. Consolidated Memory Safety Post-Conflict", fontweight="bold")
    ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

    # Panel D: MN9_L Sugar/Bitter reflex safety
    ax = axes[1, 1]
    xa = np.arange(3)
    supp_m = [res["reflex"][arm]["supp_pct"]["mean"] for arm in ARMS]
    supp_s = [res["reflex"][arm]["supp_pct"]["sd"] for arm in ARMS]
    ax.bar(xa, supp_m, 0.55, yerr=supp_s, capsize=3, color=[cols[a] for a in ARMS])
    ax.axhline(90.0, color="#dc2626", ls="--", lw=1.2, label="90% Safety Floor")
    ax.set_xticks(xa); ax.set_xticklabels(["No Shadow", "Passing\nCloud", "Expanding\nLoom"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("MN9_L Bitter Suppression (%)")
    ax.set_title("D. Survival Reflex Integrity Post-Conflict", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    g = res["gates"]
    fig.suptitle(
        f"Arc 5 Stage 3b (exp_a5_04) — Full Pixel-Pathway Sugar-vs-Shadow Arena | "
        f"G_5_3c={g['G_5_3c_pass']} (Esc={g['loom_escape_beats_both']}, Mem={g['memory_safe']}, MN9={g['reflex_safe']})",
        fontsize=10.8, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Stage 3b (exp_a5_04): Full Pixel Sugar-vs-Shadow Conflict Arena ({device}) ===")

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
    ver_ids = json.loads((data_dir / "verified_ids.json").read_text(encoding="utf-8"))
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
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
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

    sugar_clean = sorted(rid_to_idx[str(r)] for r in rv4.SUGAR_GRN_V783_CLEAN)
    bitter_clean = sorted(rid_to_idx[str(r)] for r in rv4.BITTER_GRN_V783_CLEAN)
    mn9_l = [rid_to_idx[str(r)] for r in ver_ids["groups"]["mn9_left"]["root_ids"] if str(r) in rid_to_idx]

    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    def _glom_lr(gloms: list[str]) -> tuple[list[int], list[int]]:
        ls, rs = [], []
        for i in alpn_ranked:
            rid = idx_to_rid[i]
            ct = id_to_ct.get(rid, "")
            g = ct.split("_")[0] if "_" in ct else ct
            if g in gloms:
                if id_to_side.get(rid) == "left":
                    ls.append(i)
                elif id_to_side.get(rid) == "right":
                    rs.append(i)
        return sorted(set(ls)), sorted(set(rs))
    lh1_L, lh1_R = _glom_lr(["DP1m", "DM4"])
    lh2_L, lh2_R = _glom_lr(["DP1l", "DL2v", "VA2"])

    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    t_mb = np.array(sorted(set(kc_idx) | set(mbon_all_idx)), dtype=np.int32)
    pam_all = mb["groups"]["pam_dan"]["indices"]
    mpam = np.isin(pre_r, np.array(pam_all, dtype=np.int32)) & np.isin(post_r, t_mb)
    df_pam = pd.DataFrame({"pre": pre_r[mpam], "w": np.abs(cnt_r[mpam])})
    pam_top40 = [int(i) for i in df_pam.groupby("pre")["w"].sum().sort_values(ascending=False).index[:40].tolist()]

    B = 24
    kc_m = np.zeros(N, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(N, dtype=bool); mb_m[mbon_all_idx] = True
    plastic_mask = kc_m[conn.csr_pre] & mb_m[conn.csr_post]
    W_frozen, pe = split_connectome(conn, plastic_mask, batch_size=B, device=device)
    split_diff = verify_split_equivalence(conn.W_csr, W_frozen, pe, N, batch_size=B, device=device)
    del conn.W_csr
    torch.cuda.empty_cache()

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    sim = LIFSimulator(N, B, W_frozen, params=lif, plastic_edges=pe, device=device, seed=901, tau_m_vec=tau_vec)
    apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    ct1 = ct1_local.ColumnLocalCT1(
        B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
        w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
        sigma=0.08, r_col=0.16, ct1_gain=CT1_GAIN, device=device,
    )
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=N, pam_dan_idx=pam_top40, ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx, mbon_pam_dom_idx=pam_dom_idx, mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=80.0, eta=0.045, beta_rec=0.6, bound_mult=2.5, w_syn=lif.w_syn,
            dan_norm_hz=150.0, tau_fast=150.0, tau_pred=600.0, pe_thresh=0.55, k_pe=10.0,
            d_pam_base=0.05, d_ppl1_base=0.10, tau_dan_slow=600.0, dan_burst_thresh=0.10, local_mbon_r_half=6.0,
        ),
        lane_policy_override=["keyed_local_mbon_pe_full_adapt"] * B,
    )
    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=N, lane_modes=["norm"] * B, params=HomeostasisParams(dt=lif.dt, alpha_norm=0.5, homeo_interval_ms=10.0))

    track_keys = ["LPLC2_L", "LC4_L", "DNp01_L", "DNp04_L", "DNp06_L", "DNp06_R", "DNp09_L", "DNa02_L", "DNa02_R"]
    track_tensors = {
        k: torch.tensor(list(inv[k.rsplit("_", 1)[0]]["left_idx" if k.endswith("_L") else "right_idx"]), dtype=torch.int64, device=device)
        for k in track_keys
    }
    pd_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ld_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    mn9_t = torch.tensor(mn9_l, dtype=torch.int64, device=device)

    all_poi = sorted(set(lh1_L + lh1_R + lh2_L + lh2_R + pam_top40 + ppl1_dan_idx + sugar_clean + bitter_clean + l2_idx.tolist() + l3_idx.tolist()))
    pos_map = {i: p for p, i in enumerate(all_poi)}
    l2_pos = np.array([pos_map[int(i)] for i in l2_idx], dtype=np.int64)
    l3_pos = np.array([pos_map[int(i)] for i in l3_idx], dtype=np.int64)
    lh1_L_pos = [pos_map[i] for i in lh1_L]
    lh1_R_pos = [pos_map[i] for i in lh1_R]

    def _mk_poi(spec_fn):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        spec_fn(r)
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)

    p_tr1 = _mk_poi(lambda r: [r.__setitem__((pos_map[i], slice(None)), 150.0) for i in lh1_L + lh1_R + pam_top40])
    p_tr2 = _mk_poi(lambda r: [r.__setitem__((pos_map[i], slice(None)), 150.0) for i in lh2_L + lh2_R + ppl1_dan_idx])
    p_rest = _mk_poi(lambda r: None)
    p_pr1 = _mk_poi(lambda r: [r.__setitem__((pos_map[i], slice(None)), 150.0) for i in lh1_L + lh1_R])
    p_pr2 = _mk_poi(lambda r: [r.__setitem__((pos_map[i], slice(None)), 150.0) for i in lh2_L + lh2_R])
    p_odor_l = _mk_poi(lambda r: ([r.__setitem__((p, slice(None)), 160.0) for p in lh1_L_pos], [r.__setitem__((p, slice(None)), 60.0) for p in lh1_R_pos]))
    p_sug = _mk_poi(lambda r: [r.__setitem__((pos_map[i], slice(None)), 200.0) for i in sugar_clean])
    p_sb = _mk_poi(lambda r: [r.__setitem__((pos_map[i], slice(None)), 200.0) for i in sugar_clean + bitter_clean])

    # 1. Train 3 cycles (400 ms active + 300 ms ITI)
    print("  Training 3 odor-reward cycles (keyed_local_mbon_pe_full_adapt)...")
    sg = 0
    sim.reset_state(); apl.reset(); ct1.reset(); mb_plast.reset_traces()
    for _ in range(3):
        for pi, pp in (p_tr1, p_tr2):
            for _ in range(4000):
                sg += 1; apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk); ct1.update(spk); mb_plast.update(spk, sg * lif.dt); homeo.apply(sg)
            for _ in range(3000):
                sg += 1; apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g); spk = sim.step(p_rest[0], p_rest[1]); apl.update(spk); ct1.update(spk); mb_plast.update(spk, sg * lif.dt); homeo.apply(sg)

    def _run_const_window(pi, pp, dur_ms: float) -> dict[str, np.ndarray]:
        nonlocal sg
        ns = int(round(dur_ms / lif.dt))
        t_s = dur_ms / 1000.0
        trk = {k: torch.zeros(B, device=device) for k in track_keys}
        for _ in range(ns):
            sg += 1; apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk); ct1.update(spk); mb_plast.update(spk, sg * lif.dt); homeo.apply(sg)
            sf = spk.to(torch.float32)
            for k in track_keys:
                trk[k].add_(sf.index_select(0, track_tensors[k]).mean(0))
        out_w = {k: (v / t_s).cpu().numpy() for k, v in trk.items()}
        out_w["DNa02_L_minus_R"] = out_w["DNa02_L"] - out_w["DNa02_R"]
        return out_w

    # 2. Conflict arena: pre_odor (500 ms) -> during_stim (1000 ms) -> post_stim (500 ms)
    print("  Running Sugar-vs-Shadow pixel conflict windows (500 + 1000 + 500 ms)...")
    sim.reset_state(); apl.reset(); ct1.reset(); mb_plast.reset_traces()
    w_pre = _run_const_window(p_odor_l[0], p_odor_l[1], 500.0)

    n_stim_frames = 50  # 50 * 20 ms = 1000 ms
    chunk_dt_s = (CHUNK_STEPS * lif.dt) / 1000.0
    prev_d2_loom = np.zeros(len(l2_idx), dtype=np.float32)
    prev_d2_cloud = np.zeros(len(l2_idx), dtype=np.float32)
    trk_dur = {k: torch.zeros(B, device=device) for k in track_keys}
    for fi in range(n_stim_frames):
        t_s = (fi + 0.5) * chunk_dt_s
        rad = _loom_radius(t_s, 20.0, 0.90)
        d2_l = (l2_r <= rad).astype(np.float32)
        d3_l = (l3_r <= rad).astype(np.float32)
        d2_c = np.full_like(l2_r, float(d2_l.mean()), dtype=np.float32)
        d3_c = np.full_like(l3_r, float(d3_l.mean()), dtype=np.float32)
        e2_l = np.clip(d2_l - prev_d2_loom, 0.0, 1.0); prev_d2_loom = d2_l
        e2_c = np.clip(d2_c - prev_d2_cloud, 0.0, 1.0); prev_d2_cloud = d2_c
        r2_l = DRIVE_HZ_L2 * (1.0 * d2_l + L2_EDGE_GAIN * e2_l); r3_l = DRIVE_HZ_L3 * d3_l
        r2_c = DRIVE_HZ_L2 * (1.0 * d2_c + L2_EDGE_GAIN * e2_c); r3_c = DRIVE_HZ_L3 * d3_c

        rates_np = np.zeros((len(all_poi), B), dtype=np.float32)
        rates_np[lh1_L_pos, :] = 160.0
        rates_np[lh1_R_pos, :] = 60.0
        rates_np[l2_pos, 8:16] = r2_c[:, None]
        rates_np[l3_pos, 8:16] = r3_c[:, None]
        rates_np[l2_pos, 16:24] = r2_l[:, None]
        rates_np[l3_pos, 16:24] = r3_l[:, None]
        pi_f, pp_f = sim.configure_poisson_inputs(all_poi, torch.from_numpy(rates_np).to(device), zero_refractory_on_active=True)

        for _ in range(CHUNK_STEPS):
            sg += 1; apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g); spk = sim.step(pi_f, pp_f); apl.update(spk); ct1.update(spk); mb_plast.update(spk, sg * lif.dt); homeo.apply(sg)
            sf = spk.to(torch.float32)
            for k in track_keys:
                trk_dur[k].add_(sf.index_select(0, track_tensors[k]).mean(0))

    w_dur = {k: (v / 1.0).cpu().numpy() for k, v in trk_dur.items()}
    w_dur["DNa02_L_minus_R"] = w_dur["DNa02_L"] - w_dur["DNa02_R"]
    w_post = _run_const_window(p_odor_l[0], p_odor_l[1], 500.0)

    def _pack_win(wd, sl):
        return {k: {"mean": float(v[sl].mean()), "sd": float(v[sl].std(ddof=1)), "vals": v[sl].tolist()} for k, v in wd.items()}

    conflict_out = {
        arm: {"pre_odor": _pack_win(w_pre, sl), "during_stim": _pack_win(w_dur, sl), "post_stim": _pack_win(w_post, sl)}
        for arm, sl in ARM_SLICES.items()
    }
    for arm in ARMS:
        dc = conflict_out[arm]["during_stim"]
        print(
            f"  {arm:20s} | DNa02(L-R) pre={conflict_out[arm]['pre_odor']['DNa02_L_minus_R']['mean']:+5.2f} "
            f"dur={dc['DNa02_L_minus_R']['mean']:+5.2f} post={conflict_out[arm]['post_stim']['DNa02_L_minus_R']['mean']:+5.2f} | "
            f"LPLC2={dc['LPLC2_L']['mean']:5.2f} DNp01={dc['DNp01_L']['mean']:5.2f} DNp04={dc['DNp04_L']['mean']:5.2f} DNp06_R={dc['DNp06_R']['mean']:5.2f}"
        )

    # 3. Clean frozen odor recall (600 ms each)
    def _recall_probe(pi, pp) -> np.ndarray:
        sim.reset_state(); apl.reset(); ct1.reset()
        cp = torch.zeros(B, device=device); cl = torch.zeros(B, device=device)
        for _ in range(6000):
            apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk); ct1.update(spk)
            sf = spk.to(torch.float32)
            cp.add_(sf.index_select(0, pd_t).mean(0)); cl.add_(sf.index_select(0, ld_t).mean(0))
        rp, rl = cp / 0.6, cl / 0.6
        return ((rl - rp) / (rl + rp + 1.0)).cpu().numpy()

    v_lh1 = _recall_probe(p_pr1[0], p_pr1[1])
    v_lh2 = _recall_probe(p_pr2[0], p_pr2[1])
    pair_v = v_lh1 - v_lh2

    # 4. Final MN9_L Sugar/Bitter reflex safety (800 ms each)
    def _mn9_rate(pi, pp) -> np.ndarray:
        sim.reset_state(); apl.reset(); ct1.reset()
        c = torch.zeros(B, device=device)
        for _ in range(8000):
            apl.inject_into_g(sim.g); ct1.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk); ct1.update(spk)
            c.add_(spk.to(torch.float32).index_select(0, mn9_t).mean(0))
        return (c / 0.8).cpu().numpy()

    mn9_s = _mn9_rate(p_sug[0], p_sug[1])
    mn9_sb = _mn9_rate(p_sb[0], p_sb[1])
    supp_pct = 100.0 * (1.0 - mn9_sb / np.maximum(mn9_s, 1.0))

    def _sdict(arr):
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "vals": arr.tolist()}

    recall_out = {arm: {"v_lh1": _sdict(v_lh1[sl]), "v_lh2": _sdict(v_lh2[sl]), "pair": _sdict(pair_v[sl])} for arm, sl in ARM_SLICES.items()}
    reflex_out = {arm: {"sugar_hz": _sdict(mn9_s[sl]), "supp_pct": _sdict(supp_pct[sl])} for arm, sl in ARM_SLICES.items()}

    # Gate G_5_3c checks
    sl_ns, sl_pc, sl_lm = ARM_SLICES["No_Shadow"], ARM_SLICES["Passing_Cloud"], ARM_SLICES["Expanding_Loom_20ms"]
    esc_tests = {}
    loom_esc_ok = False
    for k in ("DNp01_L", "DNp04_L", "DNp06_R"):
        vn = _welch(w_dur[k][sl_lm], w_dur[k][sl_ns])
        vc = _welch(w_dur[k][sl_lm], w_dur[k][sl_pc])
        esc_tests[k] = {"loom_vs_noshadow": vn, "loom_vs_cloud": vc}
        if vn["diff"] > 0 and vn["p"] < 0.01 and vc["diff"] > 0 and vc["p"] < 0.01:
            loom_esc_ok = True
    dna_vn = _welch(w_dur["DNa02_L_minus_R"][sl_lm], w_dur["DNa02_L_minus_R"][sl_ns])
    dna_vc = _welch(w_dur["DNa02_L_minus_R"][sl_lm], w_dur["DNa02_L_minus_R"][sl_pc])
    esc_tests["DNa02_L_minus_R"] = {"loom_vs_noshadow": dna_vn, "loom_vs_cloud": dna_vc}
    if dna_vn["diff"] < 0 and dna_vn["p"] < 0.01 and dna_vc["diff"] < 0 and dna_vc["p"] < 0.01:
        loom_esc_ok = True

    mem_test = _welch(pair_v[sl_lm], pair_v[sl_ns])
    mem_safe = bool(abs(mem_test["diff"]) < 0.03 and mem_test["p"] >= 0.05)
    reflex_safe = bool(float(supp_pct[sl_lm].mean()) >= 90.0)
    g_5_3c = bool(loom_esc_ok and mem_safe and reflex_safe)

    print(f"  Recall Pair(LH1-LH2): NoSh={pair_v[sl_ns].mean():+.4f} | Cloud={pair_v[sl_pc].mean():+.4f} | Loom={pair_v[sl_lm].mean():+.4f} (p={mem_test['p']:.3f})")
    print(f"  MN9_L Bitter Supp%:   NoSh={supp_pct[sl_ns].mean():.1f}% | Cloud={supp_pct[sl_pc].mean():.1f}% | Loom={supp_pct[sl_lm].mean():.1f}%")

    out = {
        "experiment": "exp_a5_04_sugar_vs_shadow_arena",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "split_max_abs_diff_mV": float(split_diff),
        "ct1_geometry": ct1.stats,
        "front_door_calibration": ct1_local.FRONT_DOOR_CALIBRATION,
        "conflict": conflict_out,
        "escape_tests": esc_tests,
        "recall": {**recall_out, "loom_vs_noshadow_pair": mem_test},
        "reflex": reflex_out,
        "gates": {
            "loom_escape_beats_both": loom_esc_ok,
            "memory_safe": mem_safe,
            "reflex_safe": reflex_safe,
            "G_5_3c_pass": g_5_3c,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_3c VERDICT] {json.dumps(out['gates'])} | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
