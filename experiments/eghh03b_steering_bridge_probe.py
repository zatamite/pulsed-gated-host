"""EGHH Milestone C Diagnostic (eghh03b): Live Bilateral DNa02 & CX/PFL3 Polarity Probe.

Fast (~75-90 s on RTX 5070 Ti) read-only live-spiking diagnostic on the repaired FlyWire v783
connectome (repair_al_nt_signs=True, hemispheric graded non-spiking APL apl_gain=0.002,
zero backprop @torch.no_grad(), B=16) answering two questions before launching Colab H100:

  Test 1 — Bilateral DNa02 (L - R) Gradient Sweep & LH Odor Separability:
    Compares Odor_E (VC4,DM5,VA4), Odor_D (VA5,DM3,VC2), LH_Odor1 (DP1m,DM4), and
    LH_Odor2 (DP1l,DL2v,VA2) across (L_hz, R_hz) = (150,30), (135,85), (120,100), (110,110).
    Also logs active KC counts (>= 2 Hz at 110/110) and live Jaccard(LH_Odor1, LH_Odor2).

  Test 2 — Live MBON -> CX (FB4O/FB4X -> PFL3) -> DNa02 Polarity & Compass-ON Check:
    Compares Frozen, Real_Shock, Real_Reward, and Ortho_Shuf_Reward (x0.5 / x1.5 carving on
    the 62,261 KC->MBON edges, N=4 flies/arm) across 4 compass regimes:
      1) compass_off_bilat    : LH_Odor1 (150L, 30R),  EPG=0,   FC2=0
      2) compass_sym_bilat    : LH_Odor1 (150L, 30R),  EPG=100, FC2=100
      3) compass_Lbias_bilat  : LH_Odor1 (150L, 30R),  EPG_L=140, EPG_R=40, FC2=100
      4) compass_Lbias_symodor: LH_Odor1 (150L, 150R), EPG_L=140, EPG_R=40, FC2=100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.mb_plasticity import GradedAPLFeedback
from src.neurons import LIFParams, LIFSimulator

# Verified FlyWire v783 landmarks (Mac agent-bridge Job 1 spec_json + PC bilateral audit)
DNA02_L, DNA02_R = 92992, 904
PFL3_L = [15756, 36463, 39803, 42380, 53898, 56658, 60686, 65716, 88399, 89081, 99763, 100212]
PFL3_R = [1976, 15522, 28044, 37450, 40506, 70816, 102516, 117811, 117942, 121234, 125856, 133441]
PFL2 = [31113, 44701, 46456, 61593, 63424, 67946, 78197, 95992, 117060, 117903, 119343, 125354]
FC2_TOP16 = [
    41449, 115423, 36595, 84421, 23934, 72147, 131982, 31125,
    870, 103864, 84148, 29113, 85326, 80713, 29160, 90619,
]
FB4O = [75308, 13472, 38849]
FB4X = [55202, 34587]

ODOR_DEFS = {
    "Odor_E": ["VC4", "DM5", "VA4"],
    "Odor_D": ["VA5", "DM3", "VC2"],
    "LH_Odor1": ["DP1m", "DM4"],
    "LH_Odor2": ["DP1l", "DL2v", "VA2"],
}
TEST2_ARMS = ["Frozen", "Real_Shock", "Real_Reward", "Ortho_Shuf_Reward"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EGHH eghh03b: Live DNa02 Gradient & CX/PFL3 Polarity Probe")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--probe-ms", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _welch_p(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.size < 2 or bb.size < 2:
        return 1.0
    if aa.var(ddof=1) < 1e-18 and bb.var(ddof=1) < 1e-18:
        return 1.0 if abs(aa.mean() - bb.mean()) < 1e-12 else 0.0
    return float(sp_stats.ttest_ind(aa, bb, equal_var=False).pvalue)


def _select_balanced_alpns(
    alpn_ranked: list[int],
    idx_to_rid: list[str],
    id_to_ct: dict[str, str],
    id_to_side: dict[str, str],
    gloms: list[str],
    max_per_side: int = 5,
) -> tuple[list[int], list[int]]:
    ls: list[int] = []
    rs: list[int] = []
    for idx in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[idx], "")
        base = ct.split("_")[0] if "_" in ct else ct
        if base not in gloms:
            continue
        sd = id_to_side.get(idx_to_rid[idx], "")
        if sd == "left":
            ls.append(idx)
        elif sd == "right":
            rs.append(idx)
    k = min(len(ls), len(rs), max_per_side)
    return ls[:k], rs[:k]


@torch.no_grad()
def _run_rates_window(
    sim: LIFSimulator,
    apl: GradedAPLFeedback,
    poi_idx: list[int],
    rates_hz: torch.Tensor,
    dur_ms: float,
    seed: int,
    kc_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run fixed-rate Poisson window, return total spike counts [N, B] -> Hz [N, B] only for needed indices."""
    sim.reset_state()
    apl.reset()
    sim.rng.manual_seed(seed)
    n_steps = int(round(dur_ms / sim.params.dt))
    t_sec = dur_ms / 1000.0
    poi_t = torch.tensor(poi_idx, dtype=torch.int64, device=sim.device)
    probs = (rates_hz * (sim.params.dt / 1000.0)).clamp(0.0, 1.0)
    # Restore default refractory for non-stimulated cells, zero only stimulated ones
    sim.ref_steps_nb.fill_(sim.params.ref_steps)
    sim.ref_steps_nb[poi_t, :] = 0

    spk_sum = torch.zeros((sim.n_neurons, sim.batch_size), dtype=torch.float32, device=sim.device)
    for _ in range(n_steps):
        apl.inject_into_g(sim.g)
        spk = sim.step(poi_t, probs)
        apl.update(spk)
        spk_sum.add_(spk.to(torch.float32))
    rates_out = spk_sum / t_sec
    kc_rates = rates_out.index_select(0, kc_t) if kc_t is not None else None
    return rates_out, kc_rates


@torch.no_grad()
def main() -> None:
    args = parse_args()
    B = 16
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    t0_all = time.perf_counter()
    print("=" * 102)
    print("EGHH eghh03b: LIVE BILATERAL DNa02 GRADIENT & CX (FB4O/FB4X -> PFL3) POLARITY PROBE (v783, B=16)")
    print("=" * 102)

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])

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
        sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False,
    )
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    # Extract verified EPG_L and EPG_R from TSV
    epg_df = tsv[tsv["cell_type"].fillna("").astype(str) == "EPG"]
    epg_L = sorted({rid_to_idx[str(r)] for r in epg_df.loc[epg_df["side"].fillna("").str.lower() == "left", "root_id"] if str(r) in rid_to_idx})
    epg_R = sorted({rid_to_idx[str(r)] for r in epg_df.loc[epg_df["side"].fillna("").str.lower() == "right", "root_id"] if str(r) in rid_to_idx})
    print(f"Verified EPG indices from TSV: EPG_L={len(epg_L)} | EPG_R={len(epg_R)}")
    if len(epg_L) == 0 or len(epg_R) == 0:
        raise RuntimeError(f"EPG_L/R lookup failed: L={len(epg_L)}, R={len(epg_R)}")

    # Print quick landmark sanity
    print(f"Landmarks: DNa02=({DNA02_L} L, {DNA02_R} R) | PFL3=({len(PFL3_L)}L, {len(PFL3_R)}R) | PFL2={len(PFL2)} | FC2={len(FC2_TOP16)} | FB4O={FB4O} | FB4X={FB4X}")

    # Balanced bilateral ALPNs
    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    odors: dict[str, tuple[list[int], list[int]]] = {}
    for oname, gloms in ODOR_DEFS.items():
        ls, rs = _select_balanced_alpns(alpn_ranked, idx_to_rid, id_to_ct, id_to_side, gloms, max_per_side=5)
        odors[oname] = (ls, rs)
        print(f"  {oname:8s} {gloms}: {len(ls)}L/{len(rs)}R | L={ls} | R={rs}")

    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = sorted(mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"])
    ppl1_dom_idx = sorted(mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"])

    # Raw signed arrays for GradedAPLFeedback
    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    kc_m = np.zeros(conn.n_neurons, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(conn.n_neurons, dtype=bool); mb_m[mbon_all_idx] = True
    pm = kc_m[conn.csr_pre] & mb_m[conn.csr_post]
    n_mb_edges = int(pm.sum())
    W_f, pe = split_connectome(conn, pm, batch_size=B, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_f, pe, conn.n_neurons, batch_size=B, device=device)
    print(f"Plastic KC->MBON edges: {n_mb_edges:,} | Split max_abs_diff = {max_diff:.3e} mV")
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(conn.n_neurons, B, W_f, params=lif, plastic_edges=pe, device=device, seed=args.seed)
    apl = GradedAPLFeedback(
        conn.n_neurons, B, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r,
        w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif.dt, device=device,
    )

    kc_t = torch.tensor(kc_idx, dtype=torch.int64, device=device)
    pam_dom_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_dom_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    pfl3_l_t = torch.tensor(PFL3_L, dtype=torch.int64, device=device)
    pfl3_r_t = torch.tensor(PFL3_R, dtype=torch.int64, device=device)
    pfl2_t = torch.tensor(PFL2, dtype=torch.int64, device=device)
    fb4o_t = torch.tensor(FB4O, dtype=torch.int64, device=device)
    fb4x_t = torch.tensor(FB4X, dtype=torch.int64, device=device)

    # =========================================================================
    # TEST 1: Bilateral DNa02 (L - R) Gradient Sweep & LH Odor Separability
    # =========================================================================
    print("\n" + "-" * 102)
    print("TEST 1: BILATERAL DNa02 (L - R) GRADIENT SWEEP (Frozen Connectome, 1,000 ms/cond, N=4/odor)")
    print("-" * 102)
    odor_order = ["Odor_E", "Odor_D", "LH_Odor1", "LH_Odor2"]
    all_t1_poi = sorted({i for o in odor_order for side in odors[o] for i in side})
    t1_pos = {i: p for p, i in enumerate(all_t1_poi)}

    gradients = [(150.0, 30.0), (135.0, 85.0), (120.0, 100.0), (110.0, 110.0)]
    t1_results: dict[str, dict[str, Any]] = {}
    kc_sets_110: dict[str, set[int]] = {}
    t1_zero_diff: dict[str, np.ndarray] = {}

    # Run (110,110) first so we have baseline zero-gradient arrays for Welch p
    for gi, (l_hz, r_hz) in enumerate([(110.0, 110.0), (150.0, 30.0), (135.0, 85.0), (120.0, 100.0)]):
        rates_buf = torch.zeros((len(all_t1_poi), B), dtype=torch.float32, device=device)
        for oi, oname in enumerate(odor_order):
            ls, rs = odors[oname]
            l_p = [t1_pos[i] for i in ls]
            r_p = [t1_pos[i] for i in rs]
            b0, b1 = oi * 4, (oi + 1) * 4
            rates_buf[l_p, b0:b1] = l_hz
            rates_buf[r_p, b0:b1] = r_hz

        rates_out, kc_r = _run_rates_window(
            sim, apl, all_t1_poi, rates_buf, args.probe_ms, args.seed + 100 + gi,
            kc_t=kc_t if (l_hz == 110.0 and r_hz == 110.0) else None,
        )
        ckey = f"{int(l_hz)}L_{int(r_hz)}R"
        t1_results[ckey] = {}
        print(f"\n  Condition ({int(l_hz)}L / {int(r_hz)}R Hz):")
        print(f"    {'Odor':10s} | {'DNa02_L Hz':>10s} | {'DNa02_R Hz':>10s} | {'L - R (Mean±SD)':>18s} | {'p vs 110/110':>12s} | {'MBON_p/l':>11s}")
        for oi, oname in enumerate(odor_order):
            b0, b1 = oi * 4, (oi + 1) * 4
            dl = rates_out[DNA02_L, b0:b1].cpu().numpy()
            dr = rates_out[DNA02_R, b0:b1].cpu().numpy()
            diff = dl - dr
            mp = rates_out.index_select(0, pam_dom_t)[:, b0:b1].mean().item()
            ml = rates_out.index_select(0, ppl1_dom_t)[:, b0:b1].mean().item()
            if l_hz == 110.0 and r_hz == 110.0:
                t1_zero_diff[oname] = diff
                p_val = 1.0
                if kc_r is not None:
                    mean_kc = kc_r[:, b0:b1].mean(dim=1).cpu().numpy()
                    kc_sets_110[oname] = set(np.where(mean_kc >= 2.0)[0].tolist())
            else:
                p_val = _welch_p(diff, t1_zero_diff[oname])
            t1_results[ckey][oname] = {
                "dna02_l_mean": float(dl.mean()), "dna02_l_sd": float(dl.std(ddof=1)),
                "dna02_r_mean": float(dr.mean()), "dna02_r_sd": float(dr.std(ddof=1)),
                "diff_mean": float(diff.mean()), "diff_sd": float(diff.std(ddof=1)),
                "diff_vals": [float(x) for x in diff.tolist()],
                "p_vs_110_110": float(p_val),
                "mbon_pam_mean": float(mp), "mbon_ppl1_mean": float(ml),
            }
            print(f"    {oname:10s} | {dl.mean():10.2f} | {dr.mean():10.2f} | {diff.mean():+8.2f} ± {diff.std(ddof=1):6.2f} | {p_val:12.4g} | {mp:4.2f} / {ml:4.2f}")

    # Pairwise live KC Jaccards at (110, 110)
    print("\n  Live Active KC Counts (>= 2 Hz at 110L/110R) & Pairwise Jaccards:")
    for oname in odor_order:
        print(f"    {oname:10s}: {len(kc_sets_110[oname]):4d} active KCs")
    j_pairs: dict[str, float] = {}
    for a, b in [("LH_Odor1", "LH_Odor2"), ("Odor_D", "Odor_E"), ("LH_Odor1", "Odor_D"), ("LH_Odor1", "Odor_E"), ("LH_Odor2", "Odor_D"), ("LH_Odor2", "Odor_E")]:
        sa, sb = kc_sets_110[a], kc_sets_110[b]
        j = float(len(sa & sb) / max(len(sa | sb), 1))
        j_pairs[f"{a}__{b}"] = j
        print(f"    J({a:8s}, {b:8s}) = {j:.4f} (overlap={len(sa & sb)})")

    # =========================================================================
    # TEST 2: Live MBON -> CX (FB4O/FB4X -> PFL3) -> DNa02 Polarity & Compass-ON
    # =========================================================================
    print("\n" + "-" * 102)
    print("TEST 2: LIVE MBON -> CX (FB4O/FB4X -> PFL3) -> DNa02 POLARITY (x0.5/x1.5 Carving, 1,000 ms, N=4/arm)")
    print("-" * 102)

    # Set per-lane plastic weights on 62,261 KC->MBON edges (NO learning during probe)
    w_base = pe.w_init.clone()
    post_np = pe.post_idx.cpu().numpy()
    pam_set = set(pam_dom_idx)
    ppl1_set = set(ppl1_dom_idx)
    rng_o = np.random.default_rng(123)
    p_perm = rng_o.permutation(pam_dom_idx).tolist()
    l_perm = rng_o.permutation(ppl1_dom_idx).tolist()
    ortho_pam_set = set(p_perm[: len(pam_dom_idx) // 2] + l_perm[: len(pam_dom_idx) // 2])
    ortho_ppl1_set = set(p_perm[len(pam_dom_idx) // 2 :] + l_perm[len(pam_dom_idx) // 2 :])

    is_pam = torch.tensor([int(p) in pam_set for p in post_np], dtype=torch.bool, device=device)
    is_ppl1 = torch.tensor([int(p) in ppl1_set for p in post_np], dtype=torch.bool, device=device)
    is_opam = torch.tensor([int(p) in ortho_pam_set for p in post_np], dtype=torch.bool, device=device)
    is_oppl1 = torch.tensor([int(p) in ortho_ppl1_set for p in post_np], dtype=torch.bool, device=device)

    mult_frozen = torch.ones_like(w_base)
    mult_shock = torch.where(is_ppl1, 0.5, torch.where(is_pam, 1.5, 1.0)).to(torch.float32)
    mult_rew = torch.where(is_pam, 0.5, torch.where(is_ppl1, 1.5, 1.0)).to(torch.float32)
    mult_oshuf = torch.where(is_oppl1, 1.5, torch.where(is_opam, 0.5, 1.0)).to(torch.float32)

    pe.weights[:, 0:4] = (w_base * mult_frozen).unsqueeze(1)
    pe.weights[:, 4:8] = (w_base * mult_shock).unsqueeze(1)
    pe.weights[:, 8:12] = (w_base * mult_rew).unsqueeze(1)
    pe.weights[:, 12:16] = (w_base * mult_oshuf).unsqueeze(1)

    lh1_L, lh1_R = odors["LH_Odor1"]
    all_t2_poi = sorted(set(lh1_L + lh1_R + epg_L + epg_R + FC2_TOP16))
    t2_pos = {i: p for p, i in enumerate(all_t2_poi)}
    lh1L_p = [t2_pos[i] for i in lh1_L]
    lh1R_p = [t2_pos[i] for i in lh1_R]
    epgL_p = [t2_pos[i] for i in epg_L]
    epgR_p = [t2_pos[i] for i in epg_R]
    fc2_p = [t2_pos[i] for i in FC2_TOP16]

    regimes = [
        ("compass_off_bilat",     150.0,  30.0,   0.0,  0.0,   0.0),
        ("compass_sym_bilat",     150.0,  30.0, 100.0, 100.0, 100.0),
        ("compass_Lbias_bilat",   150.0,  30.0, 140.0,  40.0, 100.0),
        ("compass_Lbias_symodor", 150.0, 150.0, 140.0,  40.0, 100.0),
    ]
    t2_results: dict[str, Any] = {}

    for ri, (rname, oL, oR, eL, eR, fz) in enumerate(regimes):
        rates_buf = torch.zeros((len(all_t2_poi), B), dtype=torch.float32, device=device)
        rates_buf[lh1L_p, :] = oL
        rates_buf[lh1R_p, :] = oR
        if eL > 0:
            rates_buf[epgL_p, :] = eL
        if eR > 0:
            rates_buf[epgR_p, :] = eR
        if fz > 0:
            rates_buf[fc2_p, :] = fz

        rates_out, _ = _run_rates_window(sim, apl, all_t2_poi, rates_buf, args.probe_ms, args.seed + 500 + ri)

        print(f"\n  Regime: {rname} (LH1 {int(oL)}L/{int(oR)}R | EPG {int(eL)}L/{int(eR)}R | FC2 {int(fz)} Hz)")
        print(f"    {'Arm':18s} | {'MB_p':>5s} {'MB_l':>5s} | {'FB4O':>5s} {'FB4X':>5s} | {'PFL3_L':>6s} {'PFL3_R':>6s} {'PFL2':>5s} | {'DN_L':>5s} {'DN_R':>5s} {'DN(L-R)':>8s}")
        rdict: dict[str, Any] = {"arms": {}, "welch": {}}
        raw_vecs: dict[str, dict[str, np.ndarray]] = {}
        for ai, aname in enumerate(TEST2_ARMS):
            b0, b1 = ai * 4, (ai + 1) * 4
            def _m(idx_t: torch.Tensor) -> np.ndarray:
                return rates_out.index_select(0, idx_t)[:, b0:b1].mean(dim=0).cpu().numpy()
            mb_p = _m(pam_dom_t)
            mb_l = _m(ppl1_dom_t)
            fb4o = _m(fb4o_t)
            fb4x = _m(fb4x_t)
            p3l = _m(pfl3_l_t)
            p3r = _m(pfl3_r_t)
            p2 = _m(pfl2_t)
            dnl = rates_out[DNA02_L, b0:b1].cpu().numpy()
            dnr = rates_out[DNA02_R, b0:b1].cpu().numpy()
            dnd = dnl - dnr
            raw_vecs[aname] = {"pfl3_l": p3l, "pfl3_r": p3r, "dna02_diff": dnd, "fb4o": fb4o, "fb4x": fb4x}
            rdict["arms"][aname] = {
                "mbon_pam": float(mb_p.mean()), "mbon_ppl1": float(mb_l.mean()),
                "fb4o": float(fb4o.mean()), "fb4x": float(fb4x.mean()),
                "pfl3_l": float(p3l.mean()), "pfl3_r": float(p3r.mean()), "pfl2": float(p2.mean()),
                "dna02_l": float(dnl.mean()), "dna02_r": float(dnr.mean()),
                "dna02_diff_mean": float(dnd.mean()), "dna02_diff_sd": float(dnd.std(ddof=1)),
                "dna02_diff_vals": [float(x) for x in dnd.tolist()],
            }
            print(
                f"    {aname:18s} | {mb_p.mean():5.2f} {mb_l.mean():5.2f} | "
                f"{fb4o.mean():5.2f} {fb4x.mean():5.2f} | "
                f"{p3l.mean():6.2f} {p3r.mean():6.2f} {p2.mean():5.2f} | "
                f"{dnl.mean():5.2f} {dnr.mean():5.2f} {dnd.mean():+8.2f}"
            )
        for comp_a, comp_b in [("Real_Reward", "Real_Shock"), ("Real_Reward", "Ortho_Shuf_Reward")]:
            wkey = f"{comp_a}_vs_{comp_b}"
            rdict["welch"][wkey] = {}
            for mkey in ["fb4o", "fb4x", "pfl3_l", "pfl3_r", "dna02_diff"]:
                va, vb = raw_vecs[comp_a][mkey], raw_vecs[comp_b][mkey]
                rdict["welch"][wkey][mkey] = {
                    "delta": float(va.mean() - vb.mean()),
                    "p": _welch_p(va, vb),
                }
        rs = rdict["welch"]["Real_Reward_vs_Real_Shock"]
        ro = rdict["welch"]["Real_Reward_vs_Ortho_Shuf_Reward"]
        print(
            f"    Welch Rew-Shk : FB4O {rs['fb4o']['delta']:+.2f} (p={rs['fb4o']['p']:.3g}) | "
            f"FB4X {rs['fb4x']['delta']:+.2f} (p={rs['fb4x']['p']:.3g}) | "
            f"PFL3_L {rs['pfl3_l']['delta']:+.2f} (p={rs['pfl3_l']['p']:.3g}) | "
            f"PFL3_R {rs['pfl3_r']['delta']:+.2f} (p={rs['pfl3_r']['p']:.3g}) | "
            f"DN(L-R) {rs['dna02_diff']['delta']:+.2f} (p={rs['dna02_diff']['p']:.3g})"
        )
        print(
            f"    Welch Rew-OShf: PFL3_L {ro['pfl3_l']['delta']:+.2f} (p={ro['pfl3_l']['p']:.3g}) | "
            f"PFL3_R {ro['pfl3_r']['delta']:+.2f} (p={ro['pfl3_r']['p']:.3g}) | "
            f"DN(L-R) {ro['dna02_diff']['delta']:+.2f} (p={ro['dna02_diff']['p']:.3g})"
        )
        t2_results[rname] = rdict

    wall_sec = time.perf_counter() - t0_all
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    out_path = REPO_ROOT / "results" / "eghh03b_steering_bridge_probe_v783.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": "flywire_v783",
        "batch_size": B,
        "n_neurons": int(conn.n_neurons),
        "n_plastic_kc_mbon_edges": n_mb_edges,
        "split_max_abs_diff_mV": float(max_diff),
        "wall_sec": float(wall_sec),
        "peak_vram_mb": peak_mb,
        "params": vars(args),
        "landmarks": {
            "dna02": {"L": DNA02_L, "R": DNA02_R},
            "pfl3_l": PFL3_L,
            "pfl3_r": PFL3_R,
            "pfl2": PFL2,
            "fc2_top16": FC2_TOP16,
            "fb4o": FB4O,
            "fb4x": FB4X,
            "epg_l": epg_L,
            "epg_r": epg_R,
        },
        "odors": {k: {"gloms": ODOR_DEFS[k], "L": v[0], "R": v[1]} for k, v in odors.items()},
        "test1_gradient_sweep": t1_results,
        "test1_live_kc_counts_110hz": {k: len(v) for k, v in kc_sets_110.items()},
        "test1_live_kc_jaccards_110hz": j_pairs,
        "test2_cx_pfl3_polarity": t2_results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 102)
    print(f"Wall={wall_sec:.1f} s | Peak VRAM={peak_mb:.1f} MB ({peak_mb/1024:.3f} GB)")
    print(f"[OK] Saved: {out_path}")
    print("=" * 102)


if __name__ == "__main__":
    main()
