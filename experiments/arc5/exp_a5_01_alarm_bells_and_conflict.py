"""Arc 5 Stage 1 (Gates G_5_1a-d): Downstream Looming "Alarm Bells" & Odor-vs-Shadow Conflict.

Runs strictly zero-backprop (@torch.no_grad()) on real published FlyWire v783 (min_w=1 intact,
FullConnectomeGradedAPL, clean 20+20 ACh GRNs). Tests real downstream escape/freeze/turn circuits
before wiring full optic-lobe pixels in Stage 2:

  Part A — Individual & Combined Looming Alarm Channels (1.0 s windows, N=8 replicates/arm):
    0. Baseline (quiet)
    1. LPLC2_L only (150 Hz)         -> size detector -> DNp01 (GF) / DNp04 / DNp06
    2. LC4_L only (150 Hz)           -> velocity detector -> DNp01 / DNp04 / DNp02 / DNp11
    3. LPLC2_L + LC4_L (150 Hz)      -> Ache et al. (2019) / von Reyn et al. (2017) summation
    4. LC9_L + LC31a_L (150 Hz)      -> verified #1/#2 direct DNp09 (Freeze) inputs
    5. Full Left-Eye Loom Bundle     -> LPLC2_L + LC4_L + LC6_L + LC9_L + LC31a_L (150 Hz)

  Part B — Odor-vs-Shadow Sensory Conflict & Trained Memory Safety (N=16: 8 NoShadow vs 8 Shadow):
    - Trains KC -> MBON on LH_Odor1 (Sugar) vs LH_Odor2 (Bitter) using keyed_local_mbon_pe_full_adapt.
    - Presents left-biased LH_Odor1 (160L / 60R ALPNs -> leftward DNa02 L > R attraction).
    - Mid-tracking (500 ms), sweeps the Full Left-Eye Loom Bundle (500 ms) over the left eye,
      then removes shadow (500 ms post-shadow recovery).
    - Tests clean frozen odor recall (LH_Odor1 vs LH_Odor2) + final MN9_L Sugar/Bitter suppression.

Saves:
  - results/arc5/exp_a5_01_alarm_bells_and_conflict.json
  - results/arc5/exp_a5_01_alarm_bells_and_conflict.png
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
from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

OUT_DIR = REPO_ROOT / "results" / "arc5"
OUT_JSON = OUT_DIR / "exp_a5_01_alarm_bells_and_conflict.json"
OUT_PNG = OUT_DIR / "exp_a5_01_alarm_bells_and_conflict.png"

AUDIT_JSON = OUT_DIR / "audit_optic_lobe_foundation.json"
PART_A_ARMS = [
    "Baseline",
    "LPLC2_L",
    "LC4_L",
    "LPLC2_L+LC4_L",
    "LC9_L+LC31a_L",
    "Full_Loom_L",
]
TRACK_DNS = ["DNp01", "DNp09", "DNp06", "DNp04", "DNp02", "DNp11", "DNa02", "MDN"]


def _welch(a_vals: list[float] | np.ndarray, b_vals: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 0.0))
    diff = ma - mb
    if psd < 1e-12:
        d = 0.0 if abs(diff) < 1e-12 else math.copysign(1e6, diff)
        p = 1.0 if abs(diff) < 1e-12 else 0.0
    else:
        d = diff / psd
        p = float(sp_stats.ttest_ind(a, b, equal_var=False).pvalue)
    return {"a_mean": ma, "b_mean": mb, "diff": diff, "p": p, "d": d}


def _make_plot(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=140)
    fig.patch.set_facecolor("white")

    # Panel A: Takeoff & Freeze DNs across Part A arms
    ax = axes[0, 0]
    x = np.arange(len(PART_A_ARMS))
    w = 0.20
    for j, (label, key, col) in enumerate([
        ("DNp01_L (GF)", "DNp01_L", "#dc2626"),
        ("DNp09_L (Freeze)", "DNp09_L", "#2563eb"),
        ("DNp04_L", "DNp04_L", "#f59e0b"),
        ("DNp06_L", "DNp06_L", "#059669"),
    ]):
        vals = [res["part_a"]["arms"][a][key]["mean"] for a in PART_A_ARMS]
        errs = [res["part_a"]["arms"][a][key]["sd"] for a in PART_A_ARMS]
        ax.bar(x + (j - 1.5) * w, vals, w, yerr=errs, capsize=2, color=col, alpha=0.88, label=label)
    ax.set_xticks(x); ax.set_xticklabels(PART_A_ARMS, fontsize=7.6, rotation=12)
    ax.set_ylabel("Mean Firing Rate (Hz ± SD)")
    ax.set_title("A. Stage 1 Chemical-Only Alarm Channels (150 Hz VPNs)", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    # Panel B: Bilateral DNp06 & DNa02 asymmetry
    ax = axes[0, 1]
    w2 = 0.26
    d6_l = [res["part_a"]["arms"][a]["DNp06_L"]["mean"] for a in PART_A_ARMS]
    d6_r = [res["part_a"]["arms"][a]["DNp06_R"]["mean"] for a in PART_A_ARMS]
    da_lr = [res["part_a"]["arms"][a]["DNa02_L_minus_R"]["mean"] for a in PART_A_ARMS]
    ax.bar(x - w2, d6_l, w2, color="#0d9488", label="DNp06_L (ipsi)")
    ax.bar(x, d6_r, w2, color="#7c3aed", label="DNp06_R (contra)")
    ax.bar(x + w2, da_lr, w2, color="#ea580c", label="DNa02 (L − R)")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(PART_A_ARMS, fontsize=7.6, rotation=12)
    ax.set_ylabel("Hz")
    ax.set_title("B. Bilateral Steering / Escape Symmetry (Left-Eye Drive)", fontweight="bold")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    # Panel C: Part B Sensory Conflict — Left-Biased Odor vs Left-Eye Loom
    ax = axes[1, 0]
    wins = ["pre_odor", "during_shadow", "post_shadow"]
    xw = np.arange(3)
    ns_m = [res["part_b"]["no_shadow"][k]["DNa02_L_minus_R"]["mean"] for k in wins]
    ns_s = [res["part_b"]["no_shadow"][k]["DNa02_L_minus_R"]["sd"] for k in wins]
    sh_m = [res["part_b"]["shadow_override"][k]["DNa02_L_minus_R"]["mean"] for k in wins]
    sh_s = [res["part_b"]["shadow_override"][k]["DNa02_L_minus_R"]["sd"] for k in wins]
    ax.bar(xw - 0.18, ns_m, 0.34, yerr=ns_s, capsize=3, color="#2563eb", label="Odor Only (No Shadow)")
    ax.bar(xw + 0.18, sh_m, 0.34, yerr=sh_s, capsize=3, color="#dc2626", label="Odor + Left-Eye Loom")
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(xw); ax.set_xticklabels(["Pre-Shadow\n(0–0.5s)", "During Shadow\n(0.5–1.0s)", "Post-Shadow\n(1.0–1.5s)"])
    ax.set_ylabel("DNa02 (L − R) Hz  [+Left / −Right]")
    ax.set_title("C. Sensory Conflict: Left-Biased Odor vs Left-Eye Loom", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    # Panel D: Memory & Reflex Integrity Post-Shadow
    ax = axes[1, 1]
    labels_d = ["LH_Odor1\nValence", "LH_Odor2\nValence", "Pair\nScore", "MN9_L Bitter\nSupp (×0.01)"]
    xd = np.arange(4)
    ns_d = [
        res["part_b"]["recall"]["no_shadow"]["v_lh1"]["mean"],
        res["part_b"]["recall"]["no_shadow"]["v_lh2"]["mean"],
        res["part_b"]["recall"]["no_shadow"]["pair"]["mean"],
        res["part_b"]["reflex"]["no_shadow"]["supp_pct"]["mean"] / 100.0,
    ]
    sh_d = [
        res["part_b"]["recall"]["shadow_override"]["v_lh1"]["mean"],
        res["part_b"]["recall"]["shadow_override"]["v_lh2"]["mean"],
        res["part_b"]["recall"]["shadow_override"]["pair"]["mean"],
        res["part_b"]["reflex"]["shadow_override"]["supp_pct"]["mean"] / 100.0,
    ]
    ax.bar(xd - 0.18, ns_d, 0.34, color="#2563eb", label="No Shadow")
    ax.bar(xd + 0.18, sh_d, 0.34, color="#059669", label="After Loom Overrides")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xd); ax.set_xticklabels(labels_d, fontsize=8.3)
    ax.set_ylabel("Valence / Normalized Supp")
    ax.set_title("D. Memory & Survival Reflex Safety Post-Shadow", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    g = res["gates"]
    fig.suptitle(
        f"Arc 5 Stage 1 (exp_a5_01) — Downstream Looming & Conflict | "
        f"G_5_1a={g['G_5_1a_takeoff_chem']} G_5_1b={g['G_5_1b_freeze']} G_5_1c={g['G_5_1c_conflict_override']} G_5_1d={g['G_5_1d_memory_safe']}",
        fontsize=11.0, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Stage 1 (exp_a5_01): Downstream Alarm Bells & Conflict ({device}) ===")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    inv = audit["v783_inventory"]

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    ver_ids = json.loads((data_dir / "verified_ids.json").read_text(encoding="utf-8"))
    apl_l, apl_r = mb["apl_by_side"]["apl_left"]["idx"], mb["apl_by_side"]["apl_right"]["idx"]

    conn = load_flywire_version(
        data_dir, version="783", w_syn=0.275, device=device,
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(np.float32)
    edge_nt_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((edge_nt_r == "gaba") | (edge_nt_r == "glutamate") | (edge_nt_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    # Clean 20+20 ACh GRNs (RT-H2)
    sugar_clean = sorted(rid_to_idx[str(r)] for r in rv4.SUGAR_GRN_V783_CLEAN)
    bitter_clean = sorted(rid_to_idx[str(r)] for r in rv4.BITTER_GRN_V783_CLEAN)
    mn9_l = [rid_to_idx[str(r)] for r in ver_ids["groups"]["mn9_left"]["root_ids"] if str(r) in rid_to_idx]

    # Left/Right Looming VPNs & Target DNs
    vpns_l = {nm: list(inv[nm]["left_idx"]) for nm in ("LPLC2", "LC4", "LC6", "LC9", "LC31a")}
    dn_idx = {}
    for dn in TRACK_DNS:
        dn_idx[f"{dn}_L"] = list(inv[dn]["left_idx"])
        dn_idx[f"{dn}_R"] = list(inv[dn]["right_idx"])
    print("  VPN_L counts:", {k: len(v) for k, v in vpns_l.items()})

    # Verified LH_Odor1 (DP1m, DM4) and LH_Odor2 (DP1l, DL2v, VA2)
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
    print(f"  LH_Odor1: {len(lh1_L)}L/{len(lh1_R)}R | LH_Odor2: {len(lh2_L)}L/{len(lh2_R)}R")

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    apl_gain = 0.002

    # =========================================================================
    # PART A — Individual & Combined Looming Alarm Channels (B=48, N=8/arm)
    # =========================================================================
    print("\n--- Part A: Downstream Alarm Channels (B=48, N=8/arm, 1.0 s) ---")
    BA = 48
    sim_a = LIFSimulator(N, BA, conn.W_csr, params=lif, device=device, seed=501)
    apl_a = rv4.FullConnectomeGradedAPL(N, BA, apl_l, apl_r, pre_r, post_r, cnt_r, [apl_gain] * BA, lif.w_syn, 5.0, lif.dt, device)
    all_vpn_l = sorted(set(i for v in vpns_l.values() for i in v))
    vpos = {i: p for p, i in enumerate(all_vpn_l)}
    rates_a = torch.zeros((len(all_vpn_l), BA), dtype=torch.float32, device=device)
    arm_sets = {
        "Baseline": [],
        "LPLC2_L": vpns_l["LPLC2"],
        "LC4_L": vpns_l["LC4"],
        "LPLC2_L+LC4_L": vpns_l["LPLC2"] + vpns_l["LC4"],
        "LC9_L+LC31a_L": vpns_l["LC9"] + vpns_l["LC31a"],
        "Full_Loom_L": all_vpn_l,
    }
    for ai, an in enumerate(PART_A_ARMS):
        sl = slice(ai * 8, (ai + 1) * 8)
        for i in arm_sets[an]:
            rates_a[vpos[i], sl] = 150.0
    pi_a, pp_a = sim_a.configure_poisson_inputs(all_vpn_l, rates_a, zero_refractory_on_active=True)

    dn_tensors = {k: torch.tensor(v, dtype=torch.int64, device=device) for k, v in dn_idx.items()}
    counts_a = {k: torch.zeros(BA, device=device) for k in dn_tensors}
    n_steps_a = int(round(1000.0 / lif.dt))
    sim_a.reset_state(); apl_a.reset()
    for _ in range(n_steps_a):
        apl_a.inject_into_g(sim_a.g)
        spk = sim_a.step(pi_a, pp_a)
        apl_a.update(spk)
        sf = spk.to(torch.float32)
        for k, t_i in dn_tensors.items():
            counts_a[k].add_(sf.index_select(0, t_i).mean(0))

    part_a_arms: dict[str, Any] = {}
    for ai, an in enumerate(PART_A_ARMS):
        sl = slice(ai * 8, (ai + 1) * 8)
        rec = {}
        for k in dn_tensors:
            v = counts_a[k][sl].cpu().numpy()
            rec[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "vals": v.tolist()}
        da_lr = (counts_a["DNa02_L"][sl] - counts_a["DNa02_R"][sl]).cpu().numpy()
        rec["DNa02_L_minus_R"] = {"mean": float(da_lr.mean()), "sd": float(da_lr.std(ddof=1)), "vals": da_lr.tolist()}
        part_a_arms[an] = rec
        print(
            f"  {an:16s} | DNp01_L={rec['DNp01_L']['mean']:5.1f} | DNp09_L={rec['DNp09_L']['mean']:5.1f} | "
            f"DNp04_L={rec['DNp04_L']['mean']:5.1f} | DNp06_L/R={rec['DNp06_L']['mean']:4.1f}/{rec['DNp06_R']['mean']:4.1f} | "
            f"DNa02(L-R)={rec['DNa02_L_minus_R']['mean']:+5.1f} | MDN_R={rec['MDN_R']['mean']:4.1f}"
        )

    del sim_a, apl_a
    torch.cuda.empty_cache()

    # =========================================================================
    # PART B — Odor-vs-Shadow Conflict & Trained Memory Safety (B=16, N=8/arm)
    # =========================================================================
    print("\n--- Part B: LH_Odor1 Training + Left-Eye Loom Conflict + Memory Integrity (B=16) ---")
    BB = 16
    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom_idx = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    # Select top-40 PAM DANs by outgoing weight onto KC|MBON
    t_mb = np.array(sorted(set(kc_idx) | set(mbon_all_idx)), dtype=np.int32)
    pam_all = mb["groups"]["pam_dan"]["indices"]
    mpam = np.isin(pre_r, np.array(pam_all, dtype=np.int32)) & np.isin(post_r, t_mb)
    df_pam = pd.DataFrame({"pre": pre_r[mpam], "w": np.abs(cnt_r[mpam])})
    pam_top40 = [int(i) for i in df_pam.groupby("pre")["w"].sum().sort_values(ascending=False).index[:40].tolist()]

    kc_m = np.zeros(N, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(N, dtype=bool); mb_m[mbon_all_idx] = True
    plastic_mask = kc_m[conn.csr_pre] & mb_m[conn.csr_post]
    W_frozen, pe = split_connectome(conn, plastic_mask, batch_size=BB, device=device)
    split_diff = verify_split_equivalence(conn.W_csr, W_frozen, pe, N, batch_size=BB, device=device)
    del conn.W_csr
    torch.cuda.empty_cache()

    sim_b = LIFSimulator(N, BB, W_frozen, params=lif, plastic_edges=pe, device=device, seed=502)
    apl_b = rv4.FullConnectomeGradedAPL(N, BB, apl_l, apl_r, pre_r, post_r, cnt_r, [apl_gain] * BB, lif.w_syn, 5.0, lif.dt, device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=N, pam_dan_idx=pam_top40, ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx, mbon_pam_dom_idx=pam_dom_idx, mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=80.0, eta=0.045, beta_rec=0.6, bound_mult=2.5, w_syn=lif.w_syn,
            dan_norm_hz=150.0, tau_fast=150.0, tau_pred=600.0, pe_thresh=0.55, k_pe=10.0,
            d_pam_base=0.05, d_ppl1_base=0.10, tau_dan_slow=600.0, dan_burst_thresh=0.10, local_mbon_r_half=6.0,
        ),
        lane_policy_override=["keyed_local_mbon_pe_full_adapt"] * BB,
    )
    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=N, lane_modes=["norm"] * BB, params=HomeostasisParams(dt=lif.dt, alpha_norm=0.5, homeo_interval_ms=10.0))

    pd_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ld_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)

    # Train 3 cycles: LH_Odor1 + PAM (Sugar), LH_Odor2 + PPL1 (Bitter)
    all_poi_b = sorted(set(lh1_L + lh1_R + lh2_L + lh2_R + pam_top40 + ppl1_dan_idx + all_vpn_l + sugar_clean + bitter_clean))
    bpos = {i: p for p, i in enumerate(all_poi_b)}

    def _mk_poi(spec_fn):
        r = torch.zeros((len(all_poi_b), BB), dtype=torch.float32, device=device)
        spec_fn(r)
        return sim_b.configure_poisson_inputs(all_poi_b, r, zero_refractory_on_active=True)

    p_tr1 = _mk_poi(lambda r: ([r.__setitem__((bpos[i], slice(None)), 150.0) for i in lh1_L + lh1_R + pam_top40]))
    p_tr2 = _mk_poi(lambda r: ([r.__setitem__((bpos[i], slice(None)), 150.0) for i in lh2_L + lh2_R + ppl1_dan_idx]))
    p_rest = _mk_poi(lambda r: None)
    p_pr1 = _mk_poi(lambda r: [r.__setitem__((bpos[i], slice(None)), 150.0) for i in lh1_L + lh1_R])
    p_pr2 = _mk_poi(lambda r: [r.__setitem__((bpos[i], slice(None)), 150.0) for i in lh2_L + lh2_R])
    # Conflict inputs: left-biased LH_Odor1 (160L / 60R), lanes 0..7 NoShadow, 8..15 ShadowOverride
    def _odor_l(r):
        for i in lh1_L: r[bpos[i], :] = 160.0
        for i in lh1_R: r[bpos[i], :] = 60.0
    def _odor_l_plus_shadow(r):
        _odor_l(r)
        for i in all_vpn_l: r[bpos[i], 8:16] = 150.0
    p_conf_nosh = _mk_poi(_odor_l)
    p_conf_sh = _mk_poi(_odor_l_plus_shadow)
    p_sug = _mk_poi(lambda r: [r.__setitem__((bpos[i], slice(None)), 200.0) for i in sugar_clean])
    p_sb = _mk_poi(lambda r: ([r.__setitem__((bpos[i], slice(None)), 200.0) for i in sugar_clean + bitter_clean]))

    # Run training (3 cycles x 400ms active + 300ms ITI)
    sg = 0
    sim_b.reset_state(); apl_b.reset(); mb_plast.reset_traces()
    for _ in range(3):
        for pi, pp in (p_tr1, p_tr2):
            for _ in range(4000):
                sg += 1; apl_b.inject_into_g(sim_b.g); spk = sim_b.step(pi, pp); apl_b.update(spk); mb_plast.update(spk, sg * lif.dt); homeo.apply(sg)
            for _ in range(3000):
                sg += 1; apl_b.inject_into_g(sim_b.g); spk = sim_b.step(p_rest[0], p_rest[1]); apl_b.update(spk); mb_plast.update(spk, sg * lif.dt); homeo.apply(sg)

    def _run_conflict_window(pi, pp, dur_ms: float) -> dict[str, np.ndarray]:
        ns = int(round(dur_ms / lif.dt))
        t_s = dur_ms / 1000.0
        trk = {k: torch.zeros(BB, device=device) for k in ("DNp01_L", "DNp09_L", "DNp06_L", "DNp06_R", "DNa02_L", "DNa02_R")}
        for _ in range(ns):
            nonlocal sg
            sg += 1
            apl_b.inject_into_g(sim_b.g)
            spk = sim_b.step(pi, pp)
            apl_b.update(spk)
            mb_plast.update(spk, sg * lif.dt)
            homeo.apply(sg)
            sf = spk.to(torch.float32)
            for k in trk:
                trk[k].add_(sf.index_select(0, dn_tensors[k]).mean(0))
        out_w = {k: (v / t_s).cpu().numpy() for k, v in trk.items()}
        out_w["DNa02_L_minus_R"] = out_w["DNa02_L"] - out_w["DNa02_R"]
        return out_w

    sim_b.reset_state(); apl_b.reset(); mb_plast.reset_traces()
    w_pre = _run_conflict_window(p_conf_nosh[0], p_conf_nosh[1], 500.0)
    w_dur = _run_conflict_window(p_conf_sh[0], p_conf_sh[1], 500.0)
    w_post = _run_conflict_window(p_conf_nosh[0], p_conf_nosh[1], 500.0)

    def _pack_win(w_dict: dict[str, np.ndarray], sl: slice) -> dict[str, Any]:
        return {k: {"mean": float(v[sl].mean()), "sd": float(v[sl].std(ddof=1)), "vals": v[sl].tolist()} for k, v in w_dict.items()}

    # Clean frozen odor recall probe post-shadow (600 ms each)
    def _recall_probe(pi, pp) -> np.ndarray:
        sim_b.reset_state(); apl_b.reset()
        cp = torch.zeros(BB, device=device); cl = torch.zeros(BB, device=device)
        for _ in range(6000):
            apl_b.inject_into_g(sim_b.g); spk = sim_b.step(pi, pp); apl_b.update(spk)
            sf = spk.to(torch.float32)
            cp.add_(sf.index_select(0, pd_t).mean(0)); cl.add_(sf.index_select(0, ld_t).mean(0))
        rp, rl = cp / 0.6, cl / 0.6
        return ((rl - rp) / (rl + rp + 1.0)).cpu().numpy()

    v_lh1 = _recall_probe(p_pr1[0], p_pr1[1])
    v_lh2 = _recall_probe(p_pr2[0], p_pr2[1])
    pair_v = v_lh1 - v_lh2

    # Final MN9_L reflex check (800 ms each)
    mn9_t = torch.tensor(mn9_l, dtype=torch.int64, device=device)
    def _mn9_rate(pi, pp) -> np.ndarray:
        sim_b.reset_state(); apl_b.reset()
        c = torch.zeros(BB, device=device)
        for _ in range(8000):
            apl_b.inject_into_g(sim_b.g); spk = sim_b.step(pi, pp); apl_b.update(spk)
            c.add_(spk.to(torch.float32).index_select(0, mn9_t).mean(0))
        return (c / 0.8).cpu().numpy()
    mn9_s = _mn9_rate(p_sug[0], p_sug[1])
    mn9_sb = _mn9_rate(p_sb[0], p_sb[1])
    supp_pct = 100.0 * (1.0 - mn9_sb / np.maximum(mn9_s, 1.0))

    # Print Part B
    print(f"  Pre-shadow DNa02(L-R):    NoSh={w_pre['DNa02_L_minus_R'][:8].mean():+5.2f} | Sh={w_pre['DNa02_L_minus_R'][8:].mean():+5.2f}")
    print(f"  During shadow DNa02(L-R): NoSh={w_dur['DNa02_L_minus_R'][:8].mean():+5.2f} | Sh={w_dur['DNa02_L_minus_R'][8:].mean():+5.2f}")
    print(f"  Post-shadow DNa02(L-R):   NoSh={w_post['DNa02_L_minus_R'][:8].mean():+5.2f} | Sh={w_post['DNa02_L_minus_R'][8:].mean():+5.2f}")
    print(f"  Recall Pair(LH1-LH2):     NoSh={pair_v[:8].mean():+.4f} | Sh={pair_v[8:].mean():+.4f}")
    print(f"  MN9_L Sugar / Supp%:      NoSh={mn9_s[:8].mean():.1f}Hz / {supp_pct[:8].mean():.1f}% | Sh={mn9_s[8:].mean():.1f}Hz / {supp_pct[8:].mean():.1f}%")

    # Pre-registered Gates G_5_1a-d
    w_gf = _welch(part_a_arms["LPLC2_L+LC4_L"]["DNp01_L"]["vals"], part_a_arms["Baseline"]["DNp01_L"]["vals"])
    w_d4 = _welch(part_a_arms["LPLC2_L+LC4_L"]["DNp04_L"]["vals"], part_a_arms["Baseline"]["DNp04_L"]["vals"])
    w_d9 = _welch(part_a_arms["LC9_L+LC31a_L"]["DNp09_L"]["vals"], part_a_arms["Baseline"]["DNp09_L"]["vals"])
    w_d6_lr = _welch(part_a_arms["Full_Loom_L"]["DNp06_R"]["vals"], part_a_arms["Full_Loom_L"]["DNp06_L"]["vals"])
    w_conf = _welch(w_dur["DNa02_L_minus_R"][8:], w_dur["DNa02_L_minus_R"][:8])
    w_mem = _welch(pair_v[8:], pair_v[:8])

    g_5_1a = bool((w_gf["a_mean"] >= 10.0 and w_gf["p"] < 0.01) or (w_d4["a_mean"] >= 10.0 and w_d4["p"] < 0.01))
    g_5_1b = bool(w_d9["a_mean"] >= 15.0 and w_d9["p"] < 0.01)
    g_5_1c = bool(w_d6_lr["diff"] > 0.0 and w_d6_lr["p"] < 0.01 and w_conf["diff"] < 0.0 and w_conf["p"] < 0.01)
    g_5_1d = bool(abs(w_mem["diff"]) < 0.03 and w_mem["p"] >= 0.05 and float(supp_pct[8:].mean()) >= 90.0)

    def _sdict(arr):
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "vals": arr.tolist()}

    out = {
        "experiment": "exp_a5_01_alarm_bells_and_conflict",
        "connectome": "flywire_v783_minw1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "split_max_abs_diff_mV": float(split_diff),
        "part_a": {
            "arms": part_a_arms,
            "tests": {"gf_lplc2_lc4_vs_base": w_gf, "dnp04_lplc2_lc4_vs_base": w_d4, "dnp09_lc9_lc31a_vs_base": w_d9, "dnp06_R_vs_L_full": w_d6_lr},
        },
        "part_b": {
            "no_shadow": {"pre_odor": _pack_win(w_pre, slice(0, 8)), "during_shadow": _pack_win(w_dur, slice(0, 8)), "post_shadow": _pack_win(w_post, slice(0, 8))},
            "shadow_override": {"pre_odor": _pack_win(w_pre, slice(8, 16)), "during_shadow": _pack_win(w_dur, slice(8, 16)), "post_shadow": _pack_win(w_post, slice(8, 16))},
            "conflict_dna02_test": w_conf,
            "recall": {
                "no_shadow": {"v_lh1": _sdict(v_lh1[:8]), "v_lh2": _sdict(v_lh2[:8]), "pair": _sdict(pair_v[:8])},
                "shadow_override": {"v_lh1": _sdict(v_lh1[8:]), "v_lh2": _sdict(v_lh2[8:]), "pair": _sdict(pair_v[8:])},
                "shadow_vs_noshadow_pair": w_mem,
            },
            "reflex": {
                "no_shadow": {"sugar_hz": _sdict(mn9_s[:8]), "supp_pct": _sdict(supp_pct[:8])},
                "shadow_override": {"sugar_hz": _sdict(mn9_s[8:]), "supp_pct": _sdict(supp_pct[8:])},
            },
        },
        "gates": {
            "G_5_1a_takeoff_chem": g_5_1a,
            "G_5_1b_freeze": g_5_1b,
            "G_5_1c_conflict_override": g_5_1c,
            "G_5_1d_memory_safe": g_5_1d,
            "ALL_PASS": bool(g_5_1a and g_5_1b and g_5_1c and g_5_1d),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _make_plot(out, OUT_PNG)
    print(f"\n[G_5_1 VERDICT] {json.dumps(out['gates'])} | wall={out['wall_sec']:.1f} s")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_PNG}")


if __name__ == "__main__":
    main()
