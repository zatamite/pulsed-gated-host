"""Volume 4 Milestone V4.5a: Full MaleCNS v1.0 MB Acquisition + Post-Wash Retention
+ Cue Reversal + Natural Taste-Subset Learning -> Downstream Motor Shifts.

Upgrades `exp_v4_10` (`V4.4a`) cleanly while preserving 100% frozen Volumes 1-3:
  1. Uses Volume 1 exact bounded recovery target (`use_wmax_recovery = True`, `bound_mult = 2.5`,
     `beta_rec = 1.5`, `eta = 0.85`) so potentiation AND reversal recovery both engage cleanly.
  2. Runs 4 alternating cycles (8 trials: A,B,A,B,A,B,A,B) in Block 1 (Acquisition) and
     Block 3 (Reversal), with 1,200 ms Neutral Wash (Odor C = 220 Hz, A/B = 5 Hz).
  3. For `keyed_natural_taste` (ZERO direct DAN drive), reads strictly the connectome-verified
     sugar-connected PAM subset (`h2_sugar_prod > 50`, n=9) and bitter-connected PPL1 subset
     (`h2_bitter_raw > 0`, n=7) with their OWN Stage 0 odor-evoked baselines, plus runs a
     Stage 0b Odor+Sugar vs Odor+Bitter readout diagnostic for 100% honest reporting.

Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits (except local 3-factor
KC->MBON STDP on the 58,025 verified edges), zero hand-coded arbiters.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v4_00_471dn_nonlinear_atlas import ALPHA_RIN, DELTA_G_SFA, GE, GI, _build_rosters
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v4.engine.v4_mb_coba_sim import (
    V4MBPlasticityParams,
    V4MBPlasticitySimulator,
    split_raw_for_kc_mbon,
    verify_v43_split_parity,
)

AUDIT61_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_12_malecns_mb_full_reversal_and_taste.json"

ODOR_PN_GROUPS = {
    "A": ["DP1m_adPN", "DM1_lPN", "DC1_adPN", "DM2_lPN"],
    "B": ["DM4_adPN", "VA2_adPN", "DP1l_adPN", "DA1_lPN"],
    "C": ["DM6_adPN", "VM5d_adPN", "DL1_adPN", "VA6_adPN"],
}
ODOR_HZ = 220.0
PAM_US_HZ = 220.0
PPL1_US_HZ = 300.0
TASTE_HZ = 250.0
WASH_NOISE_HZ = 5.0
ETA = 0.85
BETA_REC = 1.5
BOUND_MULT = 2.5
BURST_THRESH_DIRECT_HZ = 20.0
DAN_NORM_DIRECT_HZ = 100.0
BURST_THRESH_TASTE_HZ = 3.0
DAN_NORM_TASTE_HZ = 25.0
APL_GAIN = 0.0002
N_PER_ARM = 8
N_CYCLES = 4  # 8 alternating trials per block


def _scale_raw_motor_rin(raw: dict[str, Any], alpha: float) -> tuple[dict[str, Any], dict[str, float]]:
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** alpha, 0.3, 10.0).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {"alpha": float(alpha), "deg_med": deg_med, "scale_min": float(scale[vm].min()), "scale_max": float(scale[vm].max())}
    return raw_scaled, meta


def _compute_taste_dan_subsets(
    raw: dict[str, Any],
    pam_idx: np.ndarray,
    ppl1_idx: np.ndarray,
    sugar_idx: np.ndarray,
    bitter_idx: np.ndarray,
) -> dict[str, Any]:
    """Deterministically extract 2-hop taste-connected PAM (h2_sugar_prod > 50) & PPL1 (h2_bitter_raw > 0) subsets."""
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    exc = sc > 0.0

    h1_sug = np.zeros(n, dtype=np.float64)
    m_s1 = np.isin(pre, sugar_idx) & exc
    np.add.at(h1_sug, post[m_s1], sc[m_s1])
    h1_bit = np.zeros(n, dtype=np.float64)
    m_b1 = np.isin(pre, bitter_idx) & exc
    np.add.at(h1_bit, post[m_b1], sc[m_b1])

    h2_sug_prod = np.zeros(n, dtype=np.float64)
    m_s2 = (h1_sug[pre] > 0.0) & exc
    np.add.at(h2_sug_prod, post[m_s2], h1_sug[pre[m_s2]] * sc[m_s2])
    h2_bit_raw = np.zeros(n, dtype=np.float64)
    m_b2 = (h1_bit[pre] > 0.0) & exc
    np.add.at(h2_bit_raw, post[m_b2], sc[m_b2])

    pam_u = np.unique(pam_idx)
    ppl1_u = np.unique(ppl1_idx)
    pam_sub = pam_u[h2_sug_prod[pam_u] > 50.0]
    ppl1_sub = ppl1_u[h2_bit_raw[ppl1_u] > 0.0]

    # Also build aligned binary normalized masks for V4MBPlasticitySimulator
    pam_sub_mask = np.isin(pam_u, pam_sub).astype(np.float32)
    ppl1_sub_mask = np.isin(ppl1_u, ppl1_sub).astype(np.float32)

    idx_to_bid = raw["node_ids"] if "node_ids" in raw else None
    nt = raw["node_type"].astype(str)
    meta = {
        "pam_total": int(len(pam_u)),
        "ppl1_total": int(len(ppl1_u)),
        "pam_sugar_prod50_n": int(len(pam_sub)),
        "pam_sugar_prod50_types": [str(nt[i]) for i in pam_sub],
        "pam_sugar_prod50_scores": [round(float(h2_sug_prod[i]), 1) for i in pam_sub],
        "pam_sugar_prod50_bodyIds": [int(idx_to_bid[i]) for i in pam_sub] if idx_to_bid is not None else [int(i) for i in pam_sub],
        "ppl1_bitter_raw0_n": int(len(ppl1_sub)),
        "ppl1_bitter_raw0_types": [str(nt[i]) for i in ppl1_sub],
        "ppl1_bitter_raw0_scores": [round(float(h2_bit_raw[i]), 1) for i in ppl1_sub],
        "ppl1_bitter_raw0_bodyIds": [int(idx_to_bid[i]) for i in ppl1_sub] if idx_to_bid is not None else [int(i) for i in ppl1_sub],
    }
    return {
        "pam_u": pam_u,
        "ppl1_u": ppl1_u,
        "pam_sub": pam_sub,
        "ppl1_sub": ppl1_sub,
        "pam_sub_mask": pam_sub_mask,
        "ppl1_sub_mask": ppl1_sub_mask,
        "meta": meta,
    }


@torch.no_grad()
def _stage0_measure_baselines_and_taste(
    n: int,
    csrs_fixed: dict[str, torch.Tensor],
    pl_meta: dict[str, np.ndarray],
    kc_idx: np.ndarray,
    sub_info: dict[str, Any],
    sugar_idx: np.ndarray,
    bitter_idx: np.ndarray,
    apl_lr: tuple[int, int],
    raw_scaled: dict[str, Any],
    odors: dict[str, np.ndarray],
    sfa_idx: np.ndarray,
    dev: torch.device,
) -> dict[str, Any]:
    """Measure Odor A/B/C KC separability + tonic DA baselines AND OdorA+Sugar / OdorA+Bitter subset excess."""
    B = 5  # [A, B, C, A+SUGAR, A+BITTER]
    all_stim = np.unique(np.concatenate([odors["A"], odors["B"], odors["C"], sugar_idx, bitter_idx]))
    s_map = {int(g): i for i, g in enumerate(all_stim)}
    rates = np.zeros((len(all_stim), B), dtype=np.float32)
    for bi, ok in enumerate(("A", "B", "C")):
        for g in odors[ok]:
            rates[s_map[int(g)], bi] = ODOR_HZ
    for g in odors["A"]:
        rates[s_map[int(g)], 3] = ODOR_HZ
        rates[s_map[int(g)], 4] = ODOR_HZ
    for g in sugar_idx:
        rates[s_map[int(g)], 3] = TASTE_HZ
    for g in bitter_idx:
        rates[s_map[int(g)], 4] = TASTE_HZ

    poi_t = torch.from_numpy(all_stim).to(dev)
    rates_t = torch.from_numpy(rates).to(dev)
    kc_t = torch.from_numpy(kc_idx).to(dev)
    pam_t = torch.from_numpy(sub_info["pam_u"]).to(dev)
    ppl1_t = torch.from_numpy(sub_info["ppl1_u"]).to(dev)
    pam_sub_t = torch.from_numpy(sub_info["pam_sub"]).to(dev)
    ppl1_sub_t = torch.from_numpy(sub_info["ppl1_sub"]).to(dev)

    params = V4MBPlasticityParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
        tau_sfa_gen_ms=120.0, E_k=-75.0, eta=0.0, apl_gain=APL_GAIN, tau_apl_ms=5.0,
    )
    sim = V4MBPlasticitySimulator(
        n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=sub_info["pam_u"], ppl1_idx=sub_info["ppl1_u"],
        lane_policies=["frozen"] * B, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
        sfa_idx=sfa_idx, device=dev, seed=4510,
    )
    pi, pp = sim.configure_poisson_inputs(poi_t, rates_t, zero_refractory_on_active=True)
    ns = int(round(400.0 / params.dt))
    st0 = int(round(100.0 / params.dt))
    kc_cnt = torch.zeros((len(kc_idx), 3), dtype=torch.float32, device=dev)
    pam_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
    ppl_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
    pams_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
    ppls_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
    for st in range(ns):
        spk = sim.step(pi, pp)
        if st >= st0:
            sf = spk.to(torch.float32)
            kc_cnt.add_(sf.index_select(0, kc_t)[:, :3])
            pam_cnt.add_(sf.index_select(0, pam_t).mean(0))
            ppl_cnt.add_(sf.index_select(0, ppl1_t).mean(0))
            pams_cnt.add_(sf.index_select(0, pam_sub_t).mean(0))
            ppls_cnt.add_(sf.index_select(0, ppl1_sub_t).mean(0))

    dur_s = 0.300
    kc_hz = (kc_cnt / dur_s).cpu().numpy()
    pam_hz = (pam_cnt / dur_s).cpu().numpy()
    ppl_hz = (ppl_cnt / dur_s).cpu().numpy()
    pams_hz = (pams_cnt / dur_s).cpu().numpy()
    ppls_hz = (ppls_cnt / dur_s).cpu().numpy()

    act = [set(np.where(kc_hz[:, bi] >= 2.0)[0].tolist()) for bi in range(3)]
    j_ab = len(act[0] & act[1]) / max(1, len(act[0] | act[1]))
    j_ac = len(act[0] & act[2]) / max(1, len(act[0] | act[2]))
    j_bc = len(act[1] & act[2]) / max(1, len(act[1] | act[2]))

    pam_base = float(pam_hz[:3].max())
    ppl_base = float(ppl_hz[:3].max())
    pams_base = float(pams_hz[:3].max())
    ppls_base = float(ppls_hz[:3].max())

    rep = {
        "apl_gain": APL_GAIN,
        "active_kcs": {"A": len(act[0]), "B": len(act[1]), "C": len(act[2])},
        "jaccard": {"AB": round(j_ab, 4), "AC": round(j_ac, 4), "BC": round(j_bc, 4)},
        "max_jaccard": round(max(j_ab, j_ac, j_bc), 4),
        "odor_pam_full_hz": {"A": round(float(pam_hz[0]), 2), "B": round(float(pam_hz[1]), 2), "C": round(float(pam_hz[2]), 2)},
        "odor_ppl1_full_hz": {"A": round(float(ppl_hz[0]), 2), "B": round(float(ppl_hz[1]), 2), "C": round(float(ppl_hz[2]), 2)},
        "odor_pam_sub_hz": {"A": round(float(pams_hz[0]), 2), "B": round(float(pams_hz[1]), 2), "C": round(float(pams_hz[2]), 2)},
        "odor_ppl1_sub_hz": {"A": round(float(ppls_hz[0]), 2), "B": round(float(ppls_hz[1]), 2), "C": round(float(ppls_hz[2]), 2)},
        "d_pam_base_full_hz": round(pam_base, 3),
        "d_ppl1_base_full_hz": round(ppl_base, 3),
        "d_pam_base_sub_hz": round(pams_base, 3),
        "d_ppl1_base_sub_hz": round(ppls_base, 3),
        "stage0b_taste_probe": {
            "A_plus_sugar_pam_full_ex": round(float(pam_hz[3] - pam_base), 2),
            "A_plus_sugar_pam_sub_ex": round(float(pams_hz[3] - pams_base), 2),
            "A_plus_sugar_ppl1_sub_ex": round(float(ppls_hz[3] - ppls_base), 2),
            "A_plus_bitter_pam_sub_ex": round(float(pams_hz[4] - pams_base), 2),
            "A_plus_bitter_ppl1_sub_ex": round(float(ppls_hz[4] - ppls_base), 2),
            "A_plus_bitter_ppl1_full_ex": round(float(ppl_hz[4] - ppl_base), 2),
        },
        "pass": bool(min(len(a) for a in act) >= 40 and max(j_ab, j_ac, j_bc) < 0.45),
    }
    del sim
    return rep


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.12 V4.5a] Loading MaleCNS v1.0 min_w=1 + Audit 61 MB rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    _, _, rate_pools, _ = _build_rosters(raw, ro_v3)
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    mb = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]
    id2i = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    def mb_idx(k: str) -> np.ndarray:
        return np.array(sorted({id2i[int(b)] for b in mb[k]["bodyIds"] if int(b) in id2i}), dtype=np.int64)

    kc_idx = np.unique(np.concatenate([mb_idx("KC_gamma"), mb_idx("KC_ab"), mb_idx("KC_apbp")]))
    mbon_app = mb_idx("MBON_approach")
    mbon_av = mb_idx("MBON_avoid")
    pam_idx = np.unique(mb_idx("DAN_PAM"))
    ppl1_idx = np.unique(mb_idx("DAN_PPL1"))
    sugar_idx = mb_idx("LB3bc_sugar")
    bitter_idx = mb_idx("LB1ad_bitter")
    apl_idx = mb_idx("APL")
    apl_lr = (int(apl_idx[0]), int(apl_idx[1]))
    odors = {k: np.where(np.isin(nt, tys))[0].astype(np.int64) for k, tys in ODOR_PN_GROUPS.items()}

    sub_info = _compute_taste_dan_subsets(raw, pam_idx, ppl1_idx, sugar_idx, bitter_idx)
    print(f"  [Taste Subsets] PAM_sug={sub_info['meta']['pam_sugar_prod50_n']} ({sub_info['meta']['pam_sugar_prod50_types']}) | PPL1_bit={sub_info['meta']['ppl1_bitter_raw0_n']} ({sub_info['meta']['ppl1_bitter_raw0_types']})", flush=True)

    raw_scaled, rin_meta = _scale_raw_motor_rin(raw, alpha=ALPHA_RIN)
    csrs_full = build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=dev)
    csrs_fixed, pl_meta = split_raw_for_kc_mbon(raw_scaled, kc_idx, mbon_app, mbon_av, w_syn=0.275, device=dev)

    # 1. Parity assertion (must remain exact 0 mismatches!)
    p_test_t = torch.from_numpy(odors["A"]).to(dev)
    p_test_r = torch.full((len(odors["A"]), 1), ODOR_HZ, dtype=torch.float32, device=dev)
    parity = verify_v43_split_parity(n, csrs_full, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx, ro_v3["vnc_sfa_idx"], p_test_t, p_test_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    del csrs_full

    # 2. Stage 0 separability + full & subset tonic DA baselines + Stage 0b natural taste probe
    stage0 = _stage0_measure_baselines_and_taste(
        n, csrs_fixed, pl_meta, kc_idx, sub_info, sugar_idx, bitter_idx, apl_lr, raw_scaled, odors, ro_v3["vnc_sfa_idx"], dev
    )
    print(f"  [Stage0] {stage0}", flush=True)
    assert stage0["pass"], f"Stage 0 failed: {stage0}"

    pam_base_full = stage0["d_pam_base_full_hz"]
    ppl1_base_full = stage0["d_ppl1_base_full_hz"]
    pam_base_sub = stage0["d_pam_base_sub_hz"]
    ppl1_base_sub = stage0["d_ppl1_base_sub_hz"]

    # 3. Main 32-lane batched phasic DA learning (4 cycles = 8 trials per block, w_max bidirectional recovery)
    arm_names = ["frozen_ctrl", "keyed_phasic_dan", "keyed_natural_taste", "shuffled_locks_ctrl"]
    policies = ["frozen"] * N_PER_ARM + ["keyed"] * N_PER_ARM + ["keyed"] * N_PER_ARM + ["shuffled"] * N_PER_ARM
    B = len(arm_names) * N_PER_ARM  # 32

    # Build per-lane DAN readout weights (arm 2 reads taste-connected subsets; all others read full PAM/PPL1)
    n_pam = len(sub_info["pam_u"])
    n_ppl = len(sub_info["ppl1_u"])
    pam_w_mat = np.full((n_pam, B), 1.0 / n_pam, dtype=np.float32)
    ppl_w_mat = np.full((n_ppl, B), 1.0 / n_ppl, dtype=np.float32)
    pam_sub_w = sub_info["pam_sub_mask"] / max(1.0, float(sub_info["pam_sub_mask"].sum()))
    ppl_sub_w = sub_info["ppl1_sub_mask"] / max(1.0, float(sub_info["ppl1_sub_mask"].sum()))
    pam_w_mat[:, 2 * N_PER_ARM:3 * N_PER_ARM] = pam_sub_w[:, None]
    ppl_w_mat[:, 2 * N_PER_ARM:3 * N_PER_ARM] = ppl_sub_w[:, None]

    lane_pam_base = np.full(B, pam_base_full, dtype=np.float32)
    lane_ppl_base = np.full(B, ppl1_base_full, dtype=np.float32)
    lane_thresh = np.full(B, BURST_THRESH_DIRECT_HZ, dtype=np.float32)
    lane_norm = np.full(B, DAN_NORM_DIRECT_HZ, dtype=np.float32)
    lane_pam_base[2 * N_PER_ARM:3 * N_PER_ARM] = pam_base_sub
    lane_ppl_base[2 * N_PER_ARM:3 * N_PER_ARM] = ppl1_base_sub
    lane_thresh[2 * N_PER_ARM:3 * N_PER_ARM] = BURST_THRESH_TASTE_HZ
    lane_norm[2 * N_PER_ARM:3 * N_PER_ARM] = DAN_NORM_TASTE_HZ

    params = V4MBPlasticityParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
        tau_sfa_gen_ms=120.0, E_k=-75.0,
        eta=ETA, beta_rec=BETA_REC, bound_mult=BOUND_MULT,
        tau_e_ms=80.0, tau_dan_ms=50.0, dan_norm_hz=DAN_NORM_DIRECT_HZ,
        d_pam_base_hz=pam_base_full, d_ppl1_base_hz=ppl1_base_full, dan_burst_thresh_hz=BURST_THRESH_DIRECT_HZ,
        apl_gain=APL_GAIN, tau_apl_ms=5.0, shuffle_seed=4501,
        use_wmax_recovery=True, homeo_alpha=0.0,
    )
    sim = V4MBPlasticitySimulator(
        n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=sub_info["pam_u"], ppl1_idx=sub_info["ppl1_u"],
        lane_policies=policies, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
        pam_readout_mat=pam_w_mat, ppl1_readout_mat=ppl_w_mat,
        lane_d_pam_base_hz=lane_pam_base, lane_d_ppl1_base_hz=lane_ppl_base,
        lane_dan_burst_thresh_hz=lane_thresh, lane_dan_norm_hz=lane_norm,
        sfa_idx=ro_v3["vnc_sfa_idx"], device=dev, seed=4521,
    )

    stim_groups = {
        "A": odors["A"], "B": odors["B"], "C": odors["C"],
        "PAM": sub_info["pam_u"], "PPL1": sub_info["ppl1_u"], "SUGAR": sugar_idx, "BITTER": bitter_idx,
    }
    all_stim = np.unique(np.concatenate(list(stim_groups.values())))
    s_map = {int(g): i for i, g in enumerate(all_stim)}
    poi_t = torch.from_numpy(all_stim).to(dev)

    def _mk_pp(rate_spec_fn):
        r = np.zeros((len(all_stim), B), dtype=np.float32)
        for b in range(B):
            for k, hz in rate_spec_fn(b).items():
                for g in stim_groups[k]:
                    r[s_map[int(g)], b] = max(r[s_map[int(g)], b], float(hz))
        return sim.configure_poisson_inputs(poi_t, torch.from_numpy(r).to(dev), zero_refractory_on_active=True)

    stance_keys = [f"{l}_{s}" for l in ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R") for s in ("ThC_ret", "CTr_dep_full", "FTi_flex")]
    stance_idx = np.unique(np.concatenate([rate_pools[k] for k in stance_keys if k in rate_pools]))
    ro_t = {
        "MBON_app": torch.from_numpy(mbon_app).to(dev),
        "MBON_av": torch.from_numpy(mbon_av).to(dev),
        "DAN_PAM": torch.from_numpy(sub_info["pam_u"]).to(dev),
        "DAN_PPL1": torch.from_numpy(sub_info["ppl1_u"]).to(dev),
        "DAN_PAM_sub": torch.from_numpy(sub_info["pam_sub"]).to(dev),
        "DAN_PPL1_sub": torch.from_numpy(sub_info["ppl1_sub"]).to(dev),
        "MN9": torch.from_numpy(rate_pools["MN9"]).to(dev),
        "MDN": torch.from_numpy(rate_pools["MDN"]).to(dev),
        "dPR1": torch.from_numpy(rate_pools["dPR1"]).to(dev),
        "wing_steering_MNs": torch.from_numpy(rate_pools["wing_steering_MNs"]).to(dev),
        "DNa02_L": torch.from_numpy(rate_pools["DNa02_L"]).to(dev),
        "DNa02_R": torch.from_numpy(rate_pools["DNa02_R"]).to(dev),
        "walk_stance_hz": torch.from_numpy(stance_idx).to(dev),
    }

    def _run_seg(ms: float, pp_pair, learn: bool, measure_from_ms: float = 0.0) -> dict[str, np.ndarray]:
        sim.plasticity_enabled = learn
        ns = int(round(ms / params.dt))
        st0 = int(round(measure_from_ms / params.dt))
        dur_s = max(1, ns - st0) * params.dt * 1e-3
        acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_t}
        pop = torch.zeros(B, dtype=torch.float32, device=dev)
        pi, pp = pp_pair
        for st in range(ns):
            spk = sim.step(pi, pp)
            if st >= st0:
                sf = spk.to(torch.float32)
                pop.add_(sf.mean(0))
                for k, t in ro_t.items():
                    acc[k].add_(sf.index_select(0, t).mean(0))
        out = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in acc.items()}
        out["pop_hz"] = (pop / dur_s).cpu().numpy().astype(np.float64)
        out["valence"] = out["MBON_app"] - out["MBON_av"]
        out["DNa02_RL"] = out["DNa02_R"] - out["DNa02_L"]
        return out

    def _run_probe() -> dict[str, dict[str, np.ndarray]]:
        res = {}
        for ok in ("A", "B", "C"):
            sim.reset_traces()
            res[ok] = _run_seg(400.0, _mk_pp(lambda _b, o=ok: {o: ODOR_HZ}), learn=False, measure_from_ms=80.0)
        return res

    def _mean_rel_dw() -> list[float]:
        rel = ((sim.W_plastic - sim.w0_t).abs() / torch.clamp(sim.w0_t, min=1e-6)).mean(dim=0)
        return [round(float(rel[i * N_PER_ARM:(i + 1) * N_PER_ARM].mean().item()), 5) for i in range(4)]

    def _run_block(reverse: bool) -> dict[str, float]:
        log: dict[str, list[float]] = {
            "direct_pos_PAM_ex": [], "direct_neg_PPL1_ex": [],
            "sugar_PAM_sub_ex": [], "sugar_PPL1_sub_ex": [],
            "bitter_PAM_sub_ex": [], "bitter_PPL1_sub_ex": [],
        }
        pp_iti = _mk_pp(lambda _b: {})
        seq = ("A", "B") * N_CYCLES
        for ok in seq:
            def _spec(b: int, o: str = ok) -> dict[str, float]:
                arm_i = b // N_PER_ARM
                is_even = ((b % N_PER_ARM) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if o == "A" else (not a_is_pos)
                if arm_i == 2:
                    return {o: ODOR_HZ, ("SUGAR" if is_pos else "BITTER"): TASTE_HZ}
                return {o: ODOR_HZ, ("PAM" if is_pos else "PPL1"): (PAM_US_HZ if is_pos else PPL1_US_HZ)}

            seg = _run_seg(400.0, _mk_pp(_spec), learn=True, measure_from_ms=80.0)
            for b in range(N_PER_ARM, 2 * N_PER_ARM):
                is_even = ((b % N_PER_ARM) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if ok == "A" else (not a_is_pos)
                if is_pos:
                    log["direct_pos_PAM_ex"].append(float(seg["DAN_PAM"][b] - pam_base_full))
                else:
                    log["direct_neg_PPL1_ex"].append(float(seg["DAN_PPL1"][b] - ppl1_base_full))
            for b in range(2 * N_PER_ARM, 3 * N_PER_ARM):
                is_even = ((b % N_PER_ARM) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if ok == "A" else (not a_is_pos)
                if is_pos:
                    log["sugar_PAM_sub_ex"].append(float(seg["DAN_PAM_sub"][b] - pam_base_sub))
                    log["sugar_PPL1_sub_ex"].append(float(seg["DAN_PPL1_sub"][b] - ppl1_base_sub))
                else:
                    log["bitter_PAM_sub_ex"].append(float(seg["DAN_PAM_sub"][b] - pam_base_sub))
                    log["bitter_PPL1_sub_ex"].append(float(seg["DAN_PPL1_sub"][b] - ppl1_base_sub))
            _run_seg(200.0, pp_iti, learn=True)
        return {k: round(float(np.mean(v)), 2) for k, v in log.items()}

    print(
        f"\n[V4.12 Main] 32-lane 4-cycle run (eta={ETA}, beta_rec={BETA_REC}, bound={BOUND_MULT}, wmax_rec=True)...",
        flush=True,
    )
    tm = time.perf_counter()
    p0 = _run_probe()
    print(f"  P0 done ({time.perf_counter()-tm:.1f}s)", flush=True)
    b1_log = _run_block(reverse=False)
    dw_p1 = _mean_rel_dw()
    p1 = _run_probe()
    print(f"  B1 (4 cyc) + P1 done ({time.perf_counter()-tm:.1f}s) | dw_rel={dw_p1} | excess_DA={b1_log}", flush=True)
    _run_seg(1200.0, _mk_pp(lambda _b: {"A": WASH_NOISE_HZ, "B": WASH_NOISE_HZ, "C": ODOR_HZ}), learn=True)
    p2 = _run_probe()
    dw_p2 = _mean_rel_dw()
    print(f"  Wash + P2 done ({time.perf_counter()-tm:.1f}s) | dw_rel={dw_p2}", flush=True)
    b3_log = _run_block(reverse=True)
    dw_p3 = _mean_rel_dw()
    p3 = _run_probe()
    print(f"  B3 (4 cyc rev) + P3 done ({time.perf_counter()-tm:.1f}s) | dw_rel={dw_p3} | excess_DA_rev={b3_log}", flush=True)

    def _delta_mat(probe_d: dict[str, dict[str, np.ndarray]], key: str, reverse: bool = False) -> np.ndarray:
        vals = np.zeros(B, dtype=np.float64)
        for b in range(B):
            is_even = ((b % N_PER_ARM) % 2 == 0)
            a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
            vals[b] = (probe_d["A"][key][b] - probe_d["B"][key][b]) if a_is_pos else (probe_d["B"][key][b] - probe_d["A"][key][b])
        return vals

    arms_out: dict[str, Any] = {}
    for ai, nm in enumerate(arm_names):
        b0, b1 = ai * N_PER_ARM, (ai + 1) * N_PER_ARM
        rec: dict[str, Any] = {"arm": nm, "policy": policies[b0], "dw_rel_P1": dw_p1[ai], "dw_rel_P2": dw_p2[ai], "dw_rel_P3": dw_p3[ai]}
        for mkey in ("valence", "MBON_app", "MBON_av", "MN9", "MDN", "dPR1", "wing_steering_MNs", "DNa02_RL", "walk_stance_hz"):
            d0 = _delta_mat(p0, mkey, reverse=False)[b0:b1]
            d0_rev = _delta_mat(p0, mkey, reverse=True)[b0:b1]
            d1 = _delta_mat(p1, mkey, reverse=False)[b0:b1]
            d2 = _delta_mat(p2, mkey, reverse=False)[b0:b1]
            d3 = _delta_mat(p3, mkey, reverse=True)[b0:b1]
            dd1 = d1 - d0
            dd2 = d2 - d0
            dd3 = d3 - d0_rev
            mrec: dict[str, Any] = {
                "P0_delta_mean": round(float(d0.mean()), 3),
                "P1_acq_delta_mean": round(float(d1.mean()), 3),
                "P1_acq_ddv_mean": round(float(dd1.mean()), 3),
                "P1_acq_ddv_trials": [round(float(x), 4) for x in dd1],
                "P2_ret_ddv_mean": round(float(dd2.mean()), 3),
                "P2_ret_ddv_trials": [round(float(x), 4) for x in dd2],
                "P3_rev_ddv_mean": round(float(dd3.mean()), 3),
                "P3_rev_ddv_trials": [round(float(x), 4) for x in dd3],
            }
            if mkey == "valence":
                mrec["retention_ratio"] = round(float(dd2.mean() / dd1.mean()), 3) if abs(dd1.mean()) > 1e-2 else 0.0
                mrec["C_drift_P2_minus_P0"] = round(float((p2["C"]["valence"][b0:b1] - p0["C"]["valence"][b0:b1]).mean()), 3)
            rec[mkey] = mrec
        rec["pop_hz_P1_A"] = round(float(p1["A"]["pop_hz"][b0:b1].mean()), 3)
        arms_out[nm] = rec
        v = rec["valence"]
        print(
            f"  [ARM {nm:20s}] ddV P1={v['P1_acq_ddv_mean']:+6.2f} P2={v['P2_ret_ddv_mean']:+6.2f}(ret={v['retention_ratio']:.2f}) "
            f"P3_rev={v['P3_rev_ddv_mean']:+6.2f} C_drift={v['C_drift_P2_minus_P0']:+5.2f} dw={rec['dw_rel_P1']:.4f}->{rec['dw_rel_P3']:.4f} "
            f"| dMN9={rec['MN9']['P1_acq_ddv_mean']:+5.2f} dMDN={rec['MDN']['P1_acq_ddv_mean']:+5.2f} ddPR1={rec['dPR1']['P1_acq_ddv_mean']:+6.2f}",
            flush=True,
        )

    kp, kn, fr, sh = arms_out["keyed_phasic_dan"], arms_out["keyed_natural_taste"], arms_out["frozen_ctrl"], arms_out["shuffled_locks_ctrl"]
    stats_out = {
        "phasic_vs_frozen_P1_ddv": welch_or_exact(kp["valence"]["P1_acq_ddv_trials"], fr["valence"]["P1_acq_ddv_trials"]),
        "phasic_vs_shuffled_P1_ddv": welch_or_exact(kp["valence"]["P1_acq_ddv_trials"], sh["valence"]["P1_acq_ddv_trials"]),
        "phasic_vs_frozen_P2_ddv": welch_or_exact(kp["valence"]["P2_ret_ddv_trials"], fr["valence"]["P2_ret_ddv_trials"]),
        "phasic_vs_shuffled_P2_ddv": welch_or_exact(kp["valence"]["P2_ret_ddv_trials"], sh["valence"]["P2_ret_ddv_trials"]),
        "phasic_vs_frozen_P3_rev_ddv": welch_or_exact(kp["valence"]["P3_rev_ddv_trials"], fr["valence"]["P3_rev_ddv_trials"]),
        "phasic_vs_shuffled_P3_rev_ddv": welch_or_exact(kp["valence"]["P3_rev_ddv_trials"], sh["valence"]["P3_rev_ddv_trials"]),
        "phasic_vs_frozen_P1_MN9": welch_or_exact(kp["MN9"]["P1_acq_ddv_trials"], fr["MN9"]["P1_acq_ddv_trials"]),
        "phasic_vs_frozen_P1_MDN": welch_or_exact(kp["MDN"]["P1_acq_ddv_trials"], fr["MDN"]["P1_acq_ddv_trials"]),
        "phasic_vs_frozen_P1_dPR1": welch_or_exact(kp["dPR1"]["P1_acq_ddv_trials"], fr["dPR1"]["P1_acq_ddv_trials"]),
        "phasic_vs_frozen_P1_DNa02": welch_or_exact(kp["DNa02_RL"]["P1_acq_ddv_trials"], fr["DNa02_RL"]["P1_acq_ddv_trials"]),
        "natural_vs_frozen_P1_ddv": welch_or_exact(kn["valence"]["P1_acq_ddv_trials"], fr["valence"]["P1_acq_ddv_trials"]),
        "natural_vs_frozen_P2_ddv": welch_or_exact(kn["valence"]["P2_ret_ddv_trials"], fr["valence"]["P2_ret_ddv_trials"]),
        "natural_vs_frozen_P3_rev_ddv": welch_or_exact(kn["valence"]["P3_rev_ddv_trials"], fr["valence"]["P3_rev_ddv_trials"]),
    }

    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0),
        "PHASIC_ACQ_BEATS_FROZEN_P05": bool(stats_out["phasic_vs_frozen_P1_ddv"]["diff"] > 0 and stats_out["phasic_vs_frozen_P1_ddv"]["p"] < 0.05),
        "PHASIC_ACQ_BEATS_SHUFFLED_P05": bool(stats_out["phasic_vs_shuffled_P1_ddv"]["diff"] > 0 and stats_out["phasic_vs_shuffled_P1_ddv"]["p"] < 0.05),
        "PHASIC_RET_BEATS_FROZEN_P05": bool(stats_out["phasic_vs_frozen_P2_ddv"]["diff"] > 0 and stats_out["phasic_vs_frozen_P2_ddv"]["p"] < 0.05),
        "PHASIC_RET_BEATS_SHUFFLED_P05": bool(stats_out["phasic_vs_shuffled_P2_ddv"]["diff"] > 0 and stats_out["phasic_vs_shuffled_P2_ddv"]["p"] < 0.05),
        "PHASIC_REV_BEATS_FROZEN_P05": bool(stats_out["phasic_vs_frozen_P3_rev_ddv"]["diff"] > 0 and stats_out["phasic_vs_frozen_P3_rev_ddv"]["p"] < 0.05),
        "PHASIC_REV_BEATS_SHUFFLED_P05": bool(stats_out["phasic_vs_shuffled_P3_rev_ddv"]["diff"] > 0 and stats_out["phasic_vs_shuffled_P3_rev_ddv"]["p"] < 0.05),
        "NATURAL_ACQ_BEATS_FROZEN_P05": bool(stats_out["natural_vs_frozen_P1_ddv"]["diff"] > 0 and stats_out["natural_vs_frozen_P1_ddv"]["p"] < 0.05),
        "ZERO_WASH_DRIFT": bool(abs(kp["dw_rel_P2"] - kp["dw_rel_P1"]) < 1e-4),
    }

    out = {
        "schema_version": "exp_v4_12_malecns_mb_full_reversal_and_taste_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "taste_dan_subsets": sub_info["meta"],
        "stage0_separability": stage0,
        "params": {
            "ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN,
            "eta": ETA, "beta_rec": BETA_REC, "bound_mult": BOUND_MULT, "use_wmax_recovery": True,
            "n_cycles": N_CYCLES, "apl_gain": APL_GAIN, "odor_hz": ODOR_HZ,
            "pam_us_hz": PAM_US_HZ, "ppl1_us_hz": PPL1_US_HZ, "taste_hz": TASTE_HZ,
            "d_pam_base_full_hz": pam_base_full, "d_ppl1_base_full_hz": ppl1_base_full,
            "d_pam_base_sub_hz": pam_base_sub, "d_ppl1_base_sub_hz": ppl1_base_sub,
            "burst_thresh_direct_hz": BURST_THRESH_DIRECT_HZ, "dan_norm_direct_hz": DAN_NORM_DIRECT_HZ,
            "burst_thresh_taste_hz": BURST_THRESH_TASTE_HZ, "dan_norm_taste_hz": DAN_NORM_TASTE_HZ,
            "n_per_arm": N_PER_ARM, "rin_meta": rin_meta,
        },
        "plastic_edge_counts": {"total": int(len(pl_meta["pre"])), "approach": int(pl_meta["is_app"].sum()), "avoid": int(pl_meta["is_av"].sum())},
        "excess_da_block1": b1_log,
        "excess_da_block3": b3_log,
        "arms": arms_out,
        "stats": stats_out,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.12] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
