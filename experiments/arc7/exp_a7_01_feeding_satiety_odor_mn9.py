"""Arc 7A (G_7A): Whole-Brain Hunger, Satiety & Odor-Primed Feeding (GRN + MBON -> SEZ -> MN9).

Strict discipline:
  - 138,639 neurons (FlyWire v783, zero per-edge weight edits, min_w=1)
  - Bit-exact Shiu et al. (2024) LIFSimulator (@torch.no_grad(), zero backprop)
  - Exact Mac Job 38 verified rosters (clean LB3bc sugar, LB1ad bitter, LB3a water,
    ISN, Hugin-RG, Fdg=CB0038, MN9_L=34268, MN9_R=138332)
  - Primary mode: NT_HYGIENE (mute_fc2_5ht=False); sensitivity check: raw v783.
  - Part 4 freezes KC->MBON plasticity strictly during ALL post-training tests.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc3", "experiments/arc4"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import riverbed_v4 as rv4
from experiments.arc6.cx_utils import DATA_FLYWIRE, save_json_finite, welch_or_exact
from experiments.arc6_5.cx_biophysics import build_nt_hygiene_v783
from src.connectome import _scipy_csr_to_torch_csr, load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

RESULTS_ARC7 = REPO_ROOT / "results" / "arc7"
BLUEPRINT_JSON = RESULTS_ARC7 / "audit_arc7_7a_7b_7c_blueprint_mac.json"
OPTIC_AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"


def _idx(rosters: dict[str, Any], key: str) -> list[int]:
    return [int(r["idx"]) for r in rosters[key]["neurons"]]


@torch.no_grad()
def _run_const_batch(
    W_csr: torch.Tensor,
    n_neurons: int,
    poi_indices: list[int],
    rates_hz: np.ndarray,
    mn9_L: int,
    mn9_R: int,
    params: LIFParams,
    device: torch.device,
    seed: int,
    total_ms: float = 1000.0,
    readout_start_ms: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    B = rates_hz.shape[1]
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=seed)
    pi, pp = sim.configure_poisson_inputs(poi_indices, torch.from_numpy(rates_hz).to(device))
    mn9_t = torch.tensor([mn9_L, mn9_R], dtype=torch.int64, device=device)

    total_steps = int(round(total_ms / params.dt))
    start_step = int(round(readout_start_ms / params.dt))
    dur_s = (total_ms - readout_start_ms) * 1e-3
    cnt = torch.zeros((2, B), dtype=torch.float32, device=device)

    for st in range(total_steps):
        spk = sim.step(pi, pp)
        if st >= start_step:
            cnt.add_(spk.index_select(0, mn9_t).to(torch.float32))
    out = (cnt / dur_s).cpu().numpy()
    return out[0], out[1]


@torch.no_grad()
def _run_dose_and_supp(
    W_csr: torch.Tensor,
    n_neurons: int,
    sugar: list[int],
    bitter: list[int],
    water: list[int],
    isn: list[int],
    hugin: list[int],
    fdg: list[int],
    mn9_L: int,
    mn9_R: int,
    params: LIFParams,
    device: torch.device,
    seed_base: int,
    tag: str,
) -> dict[str, Any]:
    doses = [0.0, 25.0, 50.0, 75.0, 100.0, 150.0]
    n_seeds = 8
    # Part 1: 6 doses + Fdg_100Hz = 7 conds x 8 seeds = B=56
    poi_d = sorted(set(sugar + fdg))
    pm_d = {i: k for k, i in enumerate(poi_d)}
    r_d = np.zeros((len(poi_d), 7 * n_seeds), dtype=np.float32)
    for ci, hz in enumerate(doses):
        for i in sugar:
            r_d[pm_d[i], ci * n_seeds:(ci + 1) * n_seeds] = hz
    for i in fdg:
        r_d[pm_d[i], 6 * n_seeds:7 * n_seeds] = 100.0

    ml, mr = _run_const_batch(W_csr, n_neurons, poi_d, r_d, mn9_L, mn9_R, params, device, seed=seed_base)
    mm = 0.5 * (ml + mr)
    dose_out = []
    dose_means = []
    for ci, hz in enumerate(doses):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        dose_means.append(float(mm[sl].mean()))
        dose_out.append({
            "sugar_hz": hz,
            "mn9_L_mean_hz": float(ml[sl].mean()),
            "mn9_R_mean_hz": float(mr[sl].mean()),
            "mn9_mean_hz": float(mm[sl].mean()),
            "mn9_sd_hz": float(mm[sl].std(ddof=1)),
        })
    pr, pp = stats.pearsonr(doses, dose_means)
    sr, sp_p = stats.spearmanr(doses, dose_means)
    fdg_out = {
        "fdg_hz": 100.0,
        "mn9_L_mean_hz": float(ml[6 * n_seeds:].mean()),
        "mn9_R_mean_hz": float(mr[6 * n_seeds:].mean()),
        "mn9_mean_hz": float(mm[6 * n_seeds:].mean()),
    }

    # Part 2: 7 suppression conditions vs 100 Hz sugar (B=56)
    conds = [
        ("Sugar_100Hz", {}),
        ("Sugar+Bitter_LB1ad_100Hz", {"bitter": 100.0}),
        ("Sugar+Bitter_LB1ad_200Hz", {"bitter": 200.0}),
        ("Sugar+ISN_200Hz", {"isn": 200.0}),
        ("Sugar+Hugin_200Hz", {"hugin": 200.0}),
        ("Sugar+ISN+Hugin_200Hz", {"isn": 200.0, "hugin": 200.0}),
        ("Sugar+Water_LB3a_100Hz", {"water": 100.0}),
    ]
    poi_s = sorted(set(sugar + bitter + water + isn + hugin))
    pm_s = {i: k for k, i in enumerate(poi_s)}
    r_s = np.zeros((len(poi_s), len(conds) * n_seeds), dtype=np.float32)
    grp_map = {"bitter": bitter, "water": water, "isn": isn, "hugin": hugin}
    for ci, (_, extra) in enumerate(conds):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        for i in sugar:
            r_s[pm_s[i], sl] = 100.0
        for gname, ghz in extra.items():
            for i in grp_map[gname]:
                r_s[pm_s[i], sl] = ghz

    ml_s, mr_s = _run_const_batch(W_csr, n_neurons, poi_s, r_s, mn9_L, mn9_R, params, device, seed=seed_base + 1)
    mm_s = 0.5 * (ml_s + mr_s)
    base_arr = mm_s[:n_seeds]
    base_mean = float(base_arr.mean())
    supp_out: dict[str, Any] = {}
    for ci, (cname, _) in enumerate(conds):
        sl = slice(ci * n_seeds, (ci + 1) * n_seeds)
        arr = mm_s[sl]
        pct = (1.0 - float(arr.mean()) / max(1e-6, base_mean)) * 100.0
        supp_out[cname] = {
            "mn9_L_mean_hz": float(ml_s[sl].mean()),
            "mn9_R_mean_hz": float(mr_s[sl].mean()),
            "mn9_mean_hz": float(arr.mean()),
            "mn9_sd_hz": float(arr.std(ddof=1)),
            "suppression_pct": pct,
            "stats_vs_sugar100": welch_or_exact(arr, base_arr),
        }

    print(
        f"[7A {tag}] LB3bc r={pr:.4f} rho={sr:.4f} max={dose_means[-1]:.1f}Hz Fdg={fdg_out['mn9_mean_hz']:.1f}Hz | "
        f"Sugar100={base_mean:.1f}Hz | Bit200={supp_out['Sugar+Bitter_LB1ad_200Hz']['suppression_pct']:+.1f}% (p={supp_out['Sugar+Bitter_LB1ad_200Hz']['stats_vs_sugar100']['p']:.2e}) | "
        f"ISN200={supp_out['Sugar+ISN_200Hz']['suppression_pct']:+.1f}% (p={supp_out['Sugar+ISN_200Hz']['stats_vs_sugar100']['p']:.2e}) | "
        f"Hugin200={supp_out['Sugar+Hugin_200Hz']['suppression_pct']:+.1f}%"
    )
    return {
        "dose_response_LB3bc": dose_out,
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp_p),
        "fdg_standalone_100hz": fdg_out,
        "suppression_vs_sugar_100hz": supp_out,
    }


@torch.no_grad()
def _run_looming_during_feeding(
    W_csr: torch.Tensor,
    n_neurons: int,
    sugar: list[int],
    mn9_L: int,
    mn9_R: int,
    params: LIFParams,
    device: torch.device,
) -> dict[str, Any]:
    opt = json.loads(OPTIC_AUDIT_JSON.read_text(encoding="utf-8"))
    inv = opt["v783_inventory"]
    loom_idx = sorted(set(list(inv["LPLC2"]["left_idx"]) + list(inv["LC4"]["left_idx"])))
    dnp01_t = torch.tensor(list(inv["DNp01"]["left_idx"]), dtype=torch.int64, device=device)
    dnp04_t = torch.tensor(list(inv["DNp04"]["left_idx"]), dtype=torch.int64, device=device)
    mn9_t = torch.tensor([mn9_L, mn9_R], dtype=torch.int64, device=device)

    B = 16  # 0..7 shadow, 8..15 noshadow
    sim = LIFSimulator(n_neurons, B, W_csr, params=params, device=device, seed=7103)
    poi = sorted(set(sugar + loom_idx))
    pm = {i: k for k, i in enumerate(poi)}
    r_base = np.zeros((len(poi), B), dtype=np.float32)
    r_loom = np.zeros((len(poi), B), dtype=np.float32)
    for i in sugar:
        r_base[pm[i], :] = 100.0
        r_loom[pm[i], :] = 100.0
    for i in loom_idx:
        r_loom[pm[i], :8] = 150.0
    pi_b, pp_b = sim.configure_poisson_inputs(poi, torch.from_numpy(r_base).to(device))
    pi_l, pp_l = sim.configure_poisson_inputs(poi, torch.from_numpy(r_loom).to(device))

    # 500 ms feeding settle -> 500 ms looming vs noshadow
    for _ in range(5000):
        sim.step(pi_b, pp_b)
    cnt_mn9 = torch.zeros((2, B), device=device)
    cnt_d1 = torch.zeros(B, device=device)
    cnt_d4 = torch.zeros(B, device=device)
    for _ in range(5000):
        sf = sim.step(pi_l, pp_l).to(torch.float32)
        cnt_mn9.add_(sf.index_select(0, mn9_t))
        cnt_d1.add_(sf.index_select(0, dnp01_t).mean(0))
        cnt_d4.add_(sf.index_select(0, dnp04_t).mean(0))
    mn9 = (cnt_mn9 / 0.5).mean(0).cpu().numpy()
    d1 = (cnt_d1 / 0.5).cpu().numpy()
    d4 = (cnt_d4 / 0.5).cpu().numpy()
    out = {
        "DNp01_L_shadow_hz": float(d1[:8].mean()),
        "DNp01_L_noshadow_hz": float(d1[8:].mean()),
        "DNp01_L_stats": welch_or_exact(d1[:8], d1[8:]),
        "DNp04_L_shadow_hz": float(d4[:8].mean()),
        "DNp04_L_noshadow_hz": float(d4[8:].mean()),
        "DNp04_L_stats": welch_or_exact(d4[:8], d4[8:]),
        "MN9_shadow_hz": float(mn9[:8].mean()),
        "MN9_noshadow_hz": float(mn9[8:].mean()),
        "MN9_supp_pct": float((1.0 - mn9[:8].mean() / max(1e-6, mn9[8:].mean())) * 100.0),
        "MN9_stats": welch_or_exact(mn9[:8], mn9[8:]),
    }
    print(
        f"[7A Loom] DNp01={out['DNp01_L_shadow_hz']:.1f}Hz DNp04={out['DNp04_L_shadow_hz']:.1f}Hz | "
        f"MN9 sh={out['MN9_shadow_hz']:.1f} vs ns={out['MN9_noshadow_hz']:.1f}Hz ({out['MN9_supp_pct']:+.1f}%, p={out['MN9_stats']['p']:.3e})"
    )
    return out


@torch.no_grad()
def _run_odor_primed_feeding(
    sugar: list[int],
    sub_sugar_hz: float,
    mn9_L: int,
    mn9_R: int,
    params: LIFParams,
    device: torch.device,
) -> dict[str, Any]:
    """Arc 4 lh1 (Sugar) vs lh2 (Bitter) conditioning (frozen plasticity during test!) -> sub-threshold MN9 priming."""
    mb = json.loads((DATA_FLYWIRE / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    conn = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=params.w_syn, device=device)
    N = conn.n_neurons

    # Apply NT_HYGIENE (mute_fc2_5ht=False) cleanly before split_connectome
    ann = pd.read_csv(DATA_FLYWIRE / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "top_nt"], low_memory=False)
    id_to_nt = dict(zip(ann["root_id"].astype(np.int64), ann["top_nt"].fillna("").astype(str).str.lower()))
    id_to_ct = dict(zip(ann["root_id"].astype(np.int64), ann["cell_type"].fillna("").astype(str)))
    rids = conn.completeness_ids.astype(np.int64)
    node_nt = np.array([id_to_nt.get(int(r), "") for r in rids], dtype=object)
    node_ct = np.array([id_to_ct.get(int(r), "") for r in rids], dtype=object)
    cnt = conn.csr_counts.astype(np.float32).copy()
    ent = node_nt[conn.csr_pre]; ect = node_ct[conn.csr_pre]
    cnt[((ent == "gaba") | (ent == "glutamate")) & (cnt > 0)] = -np.abs(cnt[((ent == "gaba") | (ent == "glutamate")) & (cnt > 0)])
    cnt[((ent == "dopamine") | (ent == "octopamine") | (ent == "serotonin")) & ~np.isin(ect, ["FC2A", "FC2B", "FC2C"])] = 0.0
    conn.csr_counts = cnt
    del conn.W_csr
    mat_hyg = sp.csr_matrix((cnt * float(params.w_syn), (conn.csr_post, conn.csr_pre)), shape=(N, N), dtype=np.float32)
    mat_hyg.sum_duplicates()
    W_hyg = _scipy_csr_to_torch_csr(mat_hyg, device)

    idx_to_rid = conn.completeness_ids.astype(str).tolist()
    id_to_ct_s = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))
    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    def _glom(gs: list[str]) -> list[int]:
        return sorted(set(i for i in alpn_ranked if (id_to_ct_s.get(idx_to_rid[i], "").split("_")[0] in gs)))
    lh1 = _glom(["DP1m", "DM4"])
    lh2 = _glom(["DP1l", "DL2v", "VA2"])
    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all = mb["groups"]["mbon"]["indices"]
    pam_dom = mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]
    ppl1_dom = mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]
    ppl1_dan = mb["groups"]["ppl1_dan"]["indices"]
    pam_all = mb["groups"]["pam_dan"]["indices"]
    t_mb = np.array(sorted(set(kc_idx) | set(mbon_all)), dtype=np.int32)
    mpam = np.isin(conn.csr_pre, np.array(pam_all, dtype=np.int32)) & np.isin(conn.csr_post, t_mb)
    pam_top40 = [int(i) for i in pd.DataFrame({"pre": conn.csr_pre[mpam], "w": np.abs(conn.csr_counts[mpam])}).groupby("pre")["w"].sum().sort_values(ascending=False).index[:40].tolist()]
    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])

    B = 16
    kc_m = np.zeros(N, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(N, dtype=bool); mb_m[mbon_all] = True
    W_frozen, pe = split_connectome(conn, kc_m[conn.csr_pre] & mb_m[conn.csr_post], batch_size=B, device=device)
    split_diff = verify_split_equivalence(W_hyg, W_frozen, pe, N, batch_size=B, device=device)
    del W_hyg; torch.cuda.empty_cache()

    sim = LIFSimulator(N, B, W_frozen, params=params, plastic_edges=pe, device=device, seed=7104)
    apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, conn.csr_pre, conn.csr_post, conn.csr_counts, [0.002] * B, params.w_syn, 5.0, params.dt, device)
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=N, pam_dan_idx=pam_top40, ppl1_dan_idx=ppl1_dan,
        mbon_all_idx=mbon_all, mbon_pam_dom_idx=pam_dom, mbon_ppl1_dom_idx=ppl1_dom,
        params=MBPlasticityParams(
            dt=params.dt, tau_e=80.0, eta=0.045, beta_rec=0.6, bound_mult=2.5, w_syn=params.w_syn,
            dan_norm_hz=150.0, tau_fast=150.0, tau_pred=600.0, pe_thresh=0.55, k_pe=10.0,
            d_pam_base=0.05, d_ppl1_base=0.10, tau_dan_slow=600.0, dan_burst_thresh=0.10, local_mbon_r_half=6.0,
        ),
        lane_policy_override=["keyed_local_mbon_pe_full_adapt"] * B,
    )
    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=N, lane_modes=["norm"] * B, params=HomeostasisParams(dt=params.dt, alpha_norm=0.5, homeo_interval_ms=10.0))

    pd_t = torch.tensor(pam_dom, dtype=torch.int64, device=device)
    ld_t = torch.tensor(ppl1_dom, dtype=torch.int64, device=device)
    mn9_t = torch.tensor([mn9_L, mn9_R], dtype=torch.int64, device=device)
    pam_t = torch.tensor(pam_top40, dtype=torch.int64, device=device)
    ppl1_t = torch.tensor(ppl1_dan, dtype=torch.int64, device=device)

    all_poi = sorted(set(lh1 + lh2 + pam_top40 + ppl1_dan + sugar))
    pm = {i: k for k, i in enumerate(all_poi)}
    def _mk(fn):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        fn(r)
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)
    p_rest = _mk(lambda r: None)
    p_tr1 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh1 + pam_top40])
    p_tr2 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh2 + ppl1_dan])
    p_sub = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), float(sub_sugar_hz)) for i in sugar])
    p_sub_lh1 = _mk(lambda r: ([r.__setitem__((pm[i], slice(None)), float(sub_sugar_hz)) for i in sugar], [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh1]))
    p_sub_lh2 = _mk(lambda r: ([r.__setitem__((pm[i], slice(None)), float(sub_sugar_hz)) for i in sugar], [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh2]))
    p_lh1 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh1])
    p_lh2 = _mk(lambda r: [r.__setitem__((pm[i], slice(None)), 150.0) for i in lh2])

    sg = 0
    def _step(pi, pp, plast: bool):
        nonlocal sg
        sg += 1
        apl.inject_into_g(sim.g)
        spk = sim.step(pi, pp)
        apl.update(spk)
        if plast:
            mb_plast.update(spk, sg * params.dt)
            homeo.apply(sg)
        return spk

    def _probe(pi, pp, steps: int = 5000):
        dur = steps * params.dt * 1e-3
        sp_pd = torch.zeros(B, device=device)
        sp_ld = torch.zeros(B, device=device)
        sp_m = torch.zeros((2, B), device=device)
        for _ in range(steps):
            sf = _step(pi, pp, plast=False).to(torch.float32)
            sp_pd.add_(sf.index_select(0, pd_t).mean(0))
            sp_ld.add_(sf.index_select(0, ld_t).mean(0))
            sp_m.add_(sf.index_select(0, mn9_t))
        val = ((sp_ld - sp_pd) / dur).cpu().numpy()
        mn9 = (sp_m / dur).mean(0).cpu().numpy()
        return val, mn9

    sim.reset_state(); apl.reset(); mb_plast.reset_traces()
    pre_lh1_val, _ = _probe(p_lh1[0], p_lh1[1], 4000)
    pre_lh2_val, _ = _probe(p_lh2[0], p_lh2[1], 4000)

    pam_cnt = torch.zeros(B, device=device)
    ppl1_cnt = torch.zeros(B, device=device)
    for _ in range(3):
        for _ in range(4000):
            pam_cnt.add_(_step(p_tr1[0], p_tr1[1], plast=True).to(torch.float32).index_select(0, pam_t).mean(0))
        for _ in range(3000):
            _step(p_rest[0], p_rest[1], plast=True)
        for _ in range(4000):
            ppl1_cnt.add_(_step(p_tr2[0], p_tr2[1], plast=True).to(torch.float32).index_select(0, ppl1_t).mean(0))
        for _ in range(3000):
            _step(p_rest[0], p_rest[1], plast=True)

    # Plasticity FROZEN for all tests!
    post_lh1_val, _ = _probe(p_lh1[0], p_lh1[1], 4000)
    post_lh2_val, _ = _probe(p_lh2[0], p_lh2[1], 4000)
    sub_val, sub_mn9 = _probe(p_sub[0], p_sub[1], 5000)
    sub1_val, sub1_mn9 = _probe(p_sub_lh1[0], p_sub_lh1[1], 5000)
    sub2_val, sub2_mn9 = _probe(p_sub_lh2[0], p_sub_lh2[1], 5000)

    out = {
        "split_equiv_diff": float(split_diff),
        "plasticity_frozen_during_test": True,
        "sub_sugar_hz": float(sub_sugar_hz),
        "training_pam_hz": float((pam_cnt / 1.2).mean().item()),
        "training_ppl1_hz": float((ppl1_cnt / 1.2).mean().item()),
        "pre_lh1_val_hz": float(pre_lh1_val.mean()),
        "post_lh1_val_hz": float(post_lh1_val.mean()),
        "lh1_post_vs_pre": welch_or_exact(post_lh1_val, pre_lh1_val),
        "pre_lh2_val_hz": float(pre_lh2_val.mean()),
        "post_lh2_val_hz": float(post_lh2_val.mean()),
        "lh2_post_vs_pre": welch_or_exact(post_lh2_val, pre_lh2_val),
        "mn9_sub_only_hz": float(sub_mn9.mean()),
        "mn9_sub_plus_lh1_sugar_hz": float(sub1_mn9.mean()),
        "mn9_sub_plus_lh2_bitter_hz": float(sub2_mn9.mean()),
        "mn9_lh1_vs_only": welch_or_exact(sub1_mn9, sub_mn9),
        "mn9_lh2_vs_only": welch_or_exact(sub2_mn9, sub_mn9),
        "mn9_lh1_vs_lh2": welch_or_exact(sub1_mn9, sub2_mn9),
        "val_sub_only_hz": float(sub_val.mean()),
        "val_sub_lh1_hz": float(sub1_val.mean()),
        "val_sub_lh2_hz": float(sub2_val.mean()),
    }
    print(
        f"[7A OdorPrime] sub={sub_sugar_hz}Hz | lh1 shift={out['post_lh1_val_hz']-out['pre_lh1_val_hz']:+.2f} (p={out['lh1_post_vs_pre']['p']:.2e}) | "
        f"MN9 only={out['mn9_sub_only_hz']:.2f} +lh1={out['mn9_sub_plus_lh1_sugar_hz']:.2f} +lh2={out['mn9_sub_plus_lh2_bitter_hz']:.2f} "
        f"(lh1 vs lh2 p={out['mn9_lh1_vs_lh2']['p']:.3e})"
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bp = json.loads(BLUEPRINT_JSON.read_text(encoding="utf-8"))
    r7a = bp["section_7a_feeding_satiety_odor"]["v783"]["rosters"]
    sugar = sorted(set(_idx(r7a, "sugar_grn_LB3bc_L") + _idx(r7a, "sugar_grn_LB3bc_R")))
    bitter = sorted(set(_idx(r7a, "bitter_grn_LB1ad_L") + _idx(r7a, "bitter_grn_LB1ad_R")))
    water = sorted(set(_idx(r7a, "water_grn_LB3a_L") + _idx(r7a, "water_grn_LB3a_R")))
    isn = _idx(r7a, "ISN")
    hugin = _idx(r7a, "Hugin_RG")
    fdg = _idx(r7a, "Fdg")
    mn9_L = _idx(r7a, "MN9_L")[0]
    mn9_R = _idx(r7a, "MN9_R")[0]
    params = LIFParams()

    # Primary: NT_HYGIENE
    W_hyg, _, meta_hyg = build_nt_hygiene_v783(DATA_FLYWIRE, w_syn=params.w_syn, device=device, min_w=1, mute_fc2_5ht=False)
    assert meta_hyg["n_neurons"] == 138639
    t1 = time.perf_counter()
    res_hyg = _run_dose_and_supp(W_hyg, meta_hyg["n_neurons"], sugar, bitter, water, isn, hugin, fdg, mn9_L, mn9_R, params, device, 7101, "NT_HYGIENE")
    res_hyg["wall_sec"] = round(time.perf_counter() - t1, 2)

    t2 = time.perf_counter()
    res_loom = _run_looming_during_feeding(W_hyg, meta_hyg["n_neurons"], sugar, mn9_L, mn9_R, params, device)
    res_loom["wall_sec"] = round(time.perf_counter() - t2, 2)
    del W_hyg; torch.cuda.empty_cache()

    # Sensitivity: Raw v783
    conn_raw = load_flywire_version(DATA_FLYWIRE, version="783", w_syn=params.w_syn, device=device)
    t3 = time.perf_counter()
    res_raw = _run_dose_and_supp(conn_raw.W_csr, conn_raw.n_neurons, sugar, bitter, water, isn, hugin, fdg, mn9_L, mn9_R, params, device, 7111, "RAW_v783")
    res_raw["wall_sec"] = round(time.perf_counter() - t3, 2)
    del conn_raw; torch.cuda.empty_cache()

    # Part 4: Odor-primed sub-threshold feeding (NT_HYGIENE, frozen plasticity)
    t4 = time.perf_counter()
    res_odor = _run_odor_primed_feeding(sugar, 25.0, mn9_L, mn9_R, params, device)
    res_odor["wall_sec"] = round(time.perf_counter() - t4, 2)

    checks = {
        "dose_r_ge_0_90_hyg": bool(res_hyg["pearson_r"] >= 0.90),
        "bitter_200_supp_p_lt_0_001_hyg": bool(res_hyg["suppression_vs_sugar_100hz"]["Sugar+Bitter_LB1ad_200Hz"]["stats_vs_sugar100"]["p"] < 0.001 and res_hyg["suppression_vs_sugar_100hz"]["Sugar+Bitter_LB1ad_200Hz"]["suppression_pct"] > 0),
        "isn_200_supp_p_lt_0_001_hyg": bool(res_hyg["suppression_vs_sugar_100hz"]["Sugar+ISN_200Hz"]["stats_vs_sugar100"]["p"] < 0.001 and res_hyg["suppression_vs_sugar_100hz"]["Sugar+ISN_200Hz"]["suppression_pct"] > 0),
        "looming_escape_active_during_feeding": bool(res_loom["DNp01_L_shadow_hz"] > 50.0 and res_loom["DNp04_L_shadow_hz"] > 50.0),
        "odor_primed_lh1_gt_lh2_mn9": bool(res_odor["mn9_lh1_vs_lh2"]["p"] < 0.05 and res_odor["mn9_lh1_vs_lh2"]["diff"] > 0),
    }
    if all(checks.values()):
        verdict = "PASS"
    elif checks["dose_r_ge_0_90_hyg"] and checks["bitter_200_supp_p_lt_0_001_hyg"] and checks["looming_escape_active_during_feeding"]:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    total_wall = round(time.perf_counter() - t0, 2)
    out = {
        "schema_version": "arc7a_v1",
        "gate": "G_7A",
        "verdict": verdict,
        "gate_checks": checks,
        "total_wall_sec": total_wall,
        "nt_hygiene_meta": meta_hyg,
        "rosters_used": {
            "sugar_LB3bc_n": len(sugar), "bitter_LB1ad_n": len(bitter), "water_LB3a_n": len(water),
            "isn_n": len(isn), "hugin_n": len(hugin), "fdg_n": len(fdg), "mn9_L": mn9_L, "mn9_R": mn9_R,
        },
        "part1_2_nt_hygiene": res_hyg,
        "part1_2_raw_sensitivity": res_raw,
        "part3_looming_during_feeding": res_loom,
        "part4_odor_primed_feeding": res_odor,
    }
    out_path = RESULTS_ARC7 / "exp_a7_01_feeding_satiety_odor_mn9.json"
    save_json_finite(out, out_path)
    print(f"[Arc 7A] Saved {out_path} | verdict={verdict} | total_wall={total_wall:.2f}s")


if __name__ == "__main__":
    main()
