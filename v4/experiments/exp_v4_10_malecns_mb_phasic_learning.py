"""Volume 4 Milestone V4.4a: Phasic DA Burst-Gated MaleCNS v1.0 MB Learning + Wash + Reversal
-> Downstream Motor Outputs (n=8 counterbalanced reps/arm, B=32).

Fixes the `V4.3a` finding: raw 220 Hz olfactory PN input drives the 16 `DAN_PPL1` neurons
to ~101-106 Hz (24× louder than the 316 `DAN_PAM` neurons at ~4.0-4.3 Hz). Subtracting the
Stage 0 odor-evoked tonic DA baseline + `dan_burst_thresh_hz = 20.0 Hz` ensures neutral odors
never fire false punishment plasticity, leaving ONLY phasic reward/punishment bursts to
update the 58,025 verified `MaleCNS` `KC -> (MBON_approach U MBON_avoid)` edges.

Strictly `@torch.no_grad()`, zero backprop, zero hand-coded arbiters.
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
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_10_malecns_mb_phasic_learning.json"

ODOR_PN_GROUPS = {
    "A": ["DP1m_adPN", "DM1_lPN", "DC1_adPN", "DM2_lPN"],
    "B": ["DM4_adPN", "VA2_adPN", "DP1l_adPN", "DA1_lPN"],
    "C": ["DM6_adPN", "VM5d_adPN", "DL1_adPN", "VA6_adPN"],
}
ODOR_HZ = 220.0
PAM_US_HZ = 200.0
PPL1_US_HZ = 280.0
TASTE_HZ = 250.0
WASH_NOISE_HZ = 5.0
ETA = 0.65
BURST_THRESH_HZ = 20.0
APL_GAIN = 0.0002
N_PER_ARM = 8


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


@torch.no_grad()
def _stage0_measure_base_and_sep(
    n: int,
    csrs_fixed: dict[str, torch.Tensor],
    pl_meta: dict[str, np.ndarray],
    kc_idx: np.ndarray,
    pam_idx: np.ndarray,
    ppl1_idx: np.ndarray,
    apl_lr: tuple[int, int],
    raw_scaled: dict[str, Any],
    odors: dict[str, np.ndarray],
    sfa_idx: np.ndarray,
    dev: torch.device,
) -> dict[str, Any]:
    B = 3
    all_pn = np.unique(np.concatenate([odors["A"], odors["B"], odors["C"]]))
    pn_map = {int(g): i for i, g in enumerate(all_pn)}
    rates = np.zeros((len(all_pn), B), dtype=np.float32)
    for bi, ok in enumerate(("A", "B", "C")):
        for g in odors[ok]:
            rates[pn_map[int(g)], bi] = ODOR_HZ
    poi_t = torch.from_numpy(all_pn).to(dev)
    rates_t = torch.from_numpy(rates).to(dev)
    kc_t = torch.from_numpy(kc_idx).to(dev)
    pam_t = torch.from_numpy(pam_idx).to(dev)
    ppl1_t = torch.from_numpy(ppl1_idx).to(dev)

    params = V4MBPlasticityParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
        tau_sfa_gen_ms=120.0, E_k=-75.0, eta=0.0, apl_gain=APL_GAIN, tau_apl_ms=5.0,
    )
    sim = V4MBPlasticitySimulator(
        n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=pam_idx, ppl1_idx=ppl1_idx,
        lane_policies=["frozen"] * B, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
        sfa_idx=sfa_idx, device=dev, seed=4410,
    )
    pi, pp = sim.configure_poisson_inputs(poi_t, rates_t, zero_refractory_on_active=True)
    ns = int(round(400.0 / params.dt))
    st0 = int(round(100.0 / params.dt))
    kc_cnt = torch.zeros((len(kc_idx), B), dtype=torch.float32, device=dev)
    pam_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
    ppl_cnt = torch.zeros(B, dtype=torch.float32, device=dev)
    for st in range(ns):
        spk = sim.step(pi, pp)
        if st >= st0:
            sf = spk.to(torch.float32)
            kc_cnt.add_(sf.index_select(0, kc_t))
            pam_cnt.add_(sf.index_select(0, pam_t).mean(0))
            ppl_cnt.add_(sf.index_select(0, ppl1_t).mean(0))

    kc_hz = (kc_cnt / 0.300).cpu().numpy()
    pam_hz = (pam_cnt / 0.300).cpu().numpy()
    ppl_hz = (ppl_cnt / 0.300).cpu().numpy()
    act = [set(np.where(kc_hz[:, bi] >= 2.0)[0].tolist()) for bi in range(3)]
    j_ab = len(act[0] & act[1]) / max(1, len(act[0] | act[1]))
    j_ac = len(act[0] & act[2]) / max(1, len(act[0] | act[2]))
    j_bc = len(act[1] & act[2]) / max(1, len(act[1] | act[2]))
    rep = {
        "apl_gain": APL_GAIN,
        "active_kcs": {"A": len(act[0]), "B": len(act[1]), "C": len(act[2])},
        "jaccard": {"AB": round(j_ab, 4), "AC": round(j_ac, 4), "BC": round(j_bc, 4)},
        "max_jaccard": round(max(j_ab, j_ac, j_bc), 4),
        "odor_pam_hz": {"A": round(float(pam_hz[0]), 2), "B": round(float(pam_hz[1]), 2), "C": round(float(pam_hz[2]), 2)},
        "odor_ppl1_hz": {"A": round(float(ppl_hz[0]), 2), "B": round(float(ppl_hz[1]), 2), "C": round(float(ppl_hz[2]), 2)},
        "d_pam_base_hz": round(float(pam_hz.max()), 3),
        "d_ppl1_base_hz": round(float(ppl_hz.max()), 3),
        "pass": bool(min(len(a) for a in act) >= 40 and max(j_ab, j_ac, j_bc) < 0.45),
    }
    del sim
    return rep


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.10 V4.4a] Loading MaleCNS v1.0 min_w=1 + Audit 61 MB rosters...", flush=True)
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
    pam_idx = mb_idx("DAN_PAM")
    ppl1_idx = mb_idx("DAN_PPL1")
    sugar_idx = mb_idx("LB3bc_sugar")
    bitter_idx = mb_idx("LB1ad_bitter")
    apl_idx = mb_idx("APL")
    apl_lr = (int(apl_idx[0]), int(apl_idx[1]))
    odors = {k: np.where(np.isin(nt, tys))[0].astype(np.int64) for k, tys in ODOR_PN_GROUPS.items()}

    raw_scaled, rin_meta = _scale_raw_motor_rin(raw, alpha=ALPHA_RIN)
    csrs_full = build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=dev)
    csrs_fixed, pl_meta = split_raw_for_kc_mbon(raw_scaled, kc_idx, mbon_app, mbon_av, w_syn=0.275, device=dev)

    # 1. Parity assertion
    p_test_t = torch.from_numpy(odors["A"]).to(dev)
    p_test_r = torch.full((len(odors["A"]), 1), ODOR_HZ, dtype=torch.float32, device=dev)
    parity = verify_v43_split_parity(n, csrs_full, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx, ro_v3["vnc_sfa_idx"], p_test_t, p_test_r, dev, steps=200)
    print(f"  [PARITY PASS] {parity}", flush=True)
    del csrs_full

    # 2. Stage 0 separability + tonic DA baseline measurement
    stage0 = _stage0_measure_base_and_sep(n, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx, apl_lr, raw_scaled, odors, ro_v3["vnc_sfa_idx"], dev)
    print(f"  [Stage0] {stage0}", flush=True)
    assert stage0["pass"], f"Stage 0 failed: {stage0}"

    pam_base = stage0["d_pam_base_hz"]
    ppl1_base = stage0["d_ppl1_base_hz"]

    # 3. Main 32-lane batched phasic DA learning + wash + reversal
    arm_names = ["frozen_ctrl", "keyed_phasic_dan", "keyed_natural_taste", "shuffled_locks_ctrl"]
    policies = ["frozen"] * N_PER_ARM + ["keyed"] * N_PER_ARM + ["keyed"] * N_PER_ARM + ["shuffled"] * N_PER_ARM
    B = len(arm_names) * N_PER_ARM  # 32

    params = V4MBPlasticityParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
        tau_sfa_gen_ms=120.0, E_k=-75.0,
        eta=ETA, beta_rec=0.6, bound_mult=2.0,
        tau_e_ms=80.0, tau_dan_ms=50.0, dan_norm_hz=100.0,
        d_pam_base_hz=pam_base, d_ppl1_base_hz=ppl1_base, dan_burst_thresh_hz=BURST_THRESH_HZ,
        apl_gain=APL_GAIN, tau_apl_ms=5.0, shuffle_seed=4401,
    )
    sim = V4MBPlasticitySimulator(
        n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=pam_idx, ppl1_idx=ppl1_idx,
        lane_policies=policies, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
        sfa_idx=ro_v3["vnc_sfa_idx"], device=dev, seed=4421,
    )

    stim_groups = {
        "A": odors["A"], "B": odors["B"], "C": odors["C"],
        "PAM": pam_idx, "PPL1": ppl1_idx, "SUGAR": sugar_idx, "BITTER": bitter_idx,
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
        "DAN_PAM": torch.from_numpy(pam_idx).to(dev),
        "DAN_PPL1": torch.from_numpy(ppl1_idx).to(dev),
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

    def _run_block(reverse: bool) -> dict[str, Any]:
        log = {
            "direct_pos_PAM_ex": [], "direct_neg_PPL1_ex": [],
            "sugar_PAM_ex": [], "sugar_PPL1_ex": [], "bitter_PAM_ex": [], "bitter_PPL1_ex": [],
        }
        pp_iti = _mk_pp(lambda _b: {})
        for ok in ("A", "B", "A", "B"):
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
                    log["direct_pos_PAM_ex"].append(float(seg["DAN_PAM"][b] - pam_base))
                else:
                    log["direct_neg_PPL1_ex"].append(float(seg["DAN_PPL1"][b] - ppl1_base))
            for b in range(2 * N_PER_ARM, 3 * N_PER_ARM):
                is_even = ((b % N_PER_ARM) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if ok == "A" else (not a_is_pos)
                if is_pos:
                    log["sugar_PAM_ex"].append(float(seg["DAN_PAM"][b] - pam_base))
                    log["sugar_PPL1_ex"].append(float(seg["DAN_PPL1"][b] - ppl1_base))
                else:
                    log["bitter_PAM_ex"].append(float(seg["DAN_PAM"][b] - pam_base))
                    log["bitter_PPL1_ex"].append(float(seg["DAN_PPL1"][b] - ppl1_base))
            _run_seg(200.0, pp_iti, learn=True)
        return {k: round(float(np.mean(v)), 2) for k, v in log.items()}

    print(f"\n[V4.10 Main] 32-lane phasic DA run (pam_base={pam_base:.2f}, ppl1_base={ppl1_base:.2f}, thresh={BURST_THRESH_HZ})...", flush=True)
    tm = time.perf_counter()
    p0 = _run_probe()
    print(f"  P0 done ({time.perf_counter()-tm:.1f}s)", flush=True)
    b1_log = _run_block(reverse=False)
    dw_p1 = _mean_rel_dw()
    p1 = _run_probe()
    print(f"  B1 + P1 done ({time.perf_counter()-tm:.1f}s) | dw_rel={dw_p1} | excess_DA={b1_log}", flush=True)
    _run_seg(1200.0, _mk_pp(lambda _b: {"A": WASH_NOISE_HZ, "B": WASH_NOISE_HZ, "C": ODOR_HZ}), learn=True)
    p2 = _run_probe()
    dw_p2 = _mean_rel_dw()
    print(f"  Wash + P2 done ({time.perf_counter()-tm:.1f}s) | dw_rel={dw_p2}", flush=True)
    b3_log = _run_block(reverse=True)
    dw_p3 = _mean_rel_dw()
    p3 = _run_probe()
    print(f"  B3 + P3 done ({time.perf_counter()-tm:.1f}s) | dw_rel={dw_p3} | excess_DA_rev={b3_log}", flush=True)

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
        for mkey in ("valence", "MN9", "MDN", "dPR1", "wing_steering_MNs", "DNa02_RL", "walk_stance_hz"):
            d0 = _delta_mat(p0, mkey, reverse=False)[b0:b1]
            d0_rev = _delta_mat(p0, mkey, reverse=True)[b0:b1]
            d1 = _delta_mat(p1, mkey, reverse=False)[b0:b1]
            d2 = _delta_mat(p2, mkey, reverse=False)[b0:b1]
            d3 = _delta_mat(p3, mkey, reverse=True)[b0:b1]
            # Baseline-corrected learned shift (cancels naive Odor A vs B asymmetry per brain!)
            dd1 = d1 - d0
            dd2 = d2 - d0
            dd3 = d3 - d0_rev
            mrec = {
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
            f"P3_rev={v['P3_rev_ddv_mean']:+6.2f} C_drift={v['C_drift_P2_minus_P0']:+5.2f} dw={rec['dw_rel_P1']:.4f} "
            f"| dMN9={rec['MN9']['P1_acq_ddv_mean']:+5.2f} dMDN={rec['MDN']['P1_acq_ddv_mean']:+5.2f}",
            flush=True,
        )

    kp, kn, fr, sh = arms_out["keyed_phasic_dan"], arms_out["keyed_natural_taste"], arms_out["frozen_ctrl"], arms_out["shuffled_locks_ctrl"]
    stats_out = {
        "phasic_vs_frozen_P1_ddv": welch_or_exact(kp["valence"]["P1_acq_ddv_trials"], fr["valence"]["P1_acq_ddv_trials"]),
        "phasic_vs_shuffled_P1_ddv": welch_or_exact(kp["valence"]["P1_acq_ddv_trials"], sh["valence"]["P1_acq_ddv_trials"]),
        "phasic_vs_frozen_P2_ddv": welch_or_exact(kp["valence"]["P2_ret_ddv_trials"], fr["valence"]["P2_ret_ddv_trials"]),
        "phasic_vs_frozen_P3_rev_ddv": welch_or_exact(kp["valence"]["P3_rev_ddv_trials"], fr["valence"]["P3_rev_ddv_trials"]),
        "phasic_vs_shuffled_P3_rev_ddv": welch_or_exact(kp["valence"]["P3_rev_ddv_trials"], sh["valence"]["P3_rev_ddv_trials"]),
        "phasic_vs_frozen_P1_MN9": welch_or_exact(kp["MN9"]["P1_acq_ddv_trials"], fr["MN9"]["P1_acq_ddv_trials"]),
        "phasic_vs_frozen_P1_MDN": welch_or_exact(kp["MDN"]["P1_acq_ddv_trials"], fr["MDN"]["P1_acq_ddv_trials"]),
        "natural_vs_frozen_P1_ddv": welch_or_exact(kn["valence"]["P1_acq_ddv_trials"], fr["valence"]["P1_acq_ddv_trials"]),
        "natural_vs_frozen_P3_rev_ddv": welch_or_exact(kn["valence"]["P3_rev_ddv_trials"], fr["valence"]["P3_rev_ddv_trials"]),
    }

    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0),
        "PHASIC_ACQ_BEATS_FROZEN_P05": bool(stats_out["phasic_vs_frozen_P1_ddv"]["diff"] > 0 and stats_out["phasic_vs_frozen_P1_ddv"]["p"] < 0.05),
        "PHASIC_ACQ_BEATS_SHUFFLED_P05": bool(stats_out["phasic_vs_shuffled_P1_ddv"]["diff"] > 0 and stats_out["phasic_vs_shuffled_P1_ddv"]["p"] < 0.05),
        "PHASIC_RET_BEATS_FROZEN_P05": bool(stats_out["phasic_vs_frozen_P2_ddv"]["diff"] > 0 and stats_out["phasic_vs_frozen_P2_ddv"]["p"] < 0.05),
        "PHASIC_REV_BEATS_FROZEN_P05": bool(stats_out["phasic_vs_frozen_P3_rev_ddv"]["diff"] > 0 and stats_out["phasic_vs_frozen_P3_rev_ddv"]["p"] < 0.05),
        "NATURAL_ACQ_BEATS_FROZEN_P05": bool(stats_out["natural_vs_frozen_P1_ddv"]["diff"] > 0 and stats_out["natural_vs_frozen_P1_ddv"]["p"] < 0.05),
    }

    out = {
        "schema_version": "exp_v4_10_malecns_mb_phasic_learning_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "stage0_separability": stage0,
        "params": {
            "ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "eta": ETA,
            "apl_gain": APL_GAIN, "odor_hz": ODOR_HZ, "pam_us_hz": PAM_US_HZ, "ppl1_us_hz": PPL1_US_HZ,
            "taste_hz": TASTE_HZ, "d_pam_base_hz": pam_base, "d_ppl1_base_hz": ppl1_base,
            "dan_burst_thresh_hz": BURST_THRESH_HZ, "n_per_arm": N_PER_ARM, "rin_meta": rin_meta,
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
    print(f"\n[V4.10] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
