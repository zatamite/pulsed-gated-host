"""Volume 4 Milestone V4.3a: Live MaleCNS v1.0 Keyed-Channel Mushroom Body Learning + Reversal
-> Downstream Motor Outputs (MN9 / MDN / dPR1 / wing_steering / DNa02 / walk_stance).

Strictly `@torch.no_grad()`, zero backprop, zero hand-coded arbiters.
ONLY the verified ~58,025 `MaleCNS v1.0` `KC -> (MBON_approach U MBON_avoid)` excitatory
edges undergo local three-factor dopamine-modulated plasticity; all other ~24.57M edges
stay 100% frozen.

Asserts `verify_v43_split_parity()` (0 spike mismatches over 200 steps) BEFORE Stage 0!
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
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_08_malecns_mb_learning_to_motor.json"

ODOR_PN_GROUPS = {
    "A": ["DP1m_adPN", "DM1_lPN", "DC1_adPN", "DM2_lPN"],
    "B": ["DM4_adPN", "VA2_adPN", "DP1l_adPN", "DA1_lPN"],
    "C": ["DM6_adPN", "VM5d_adPN", "DL1_adPN", "VA6_adPN"],
}
ODOR_HZ = 220.0
DAN_HZ = 150.0
TASTE_HZ = 250.0
WASH_NOISE_HZ = 5.0
ETA = 1.8e-1  # scaled for eta_step = eta * 10 * dt_s = eta * 0.001 (~1.8e-4 per ms)
APL_GAIN_CANDIDATES = (0.0002, 0.0001, 0.00005, 0.0)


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
def _stage0_separability(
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
) -> tuple[float, dict[str, Any]]:
    """Find sparse APL gain giving >=40 active KCs per odor and Jaccard < 0.45."""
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

    best_gain = APL_GAIN_CANDIDATES[0]
    best_rep: dict[str, Any] = {}
    for ag in APL_GAIN_CANDIDATES:
        params = V4MBPlasticityParams(
            mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
            tau_sfa_gen_ms=120.0, E_k=-75.0, eta=0.0, apl_gain=ag, tau_apl_ms=5.0,
        )
        sim = V4MBPlasticitySimulator(
            n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
            pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=pam_idx, ppl1_idx=ppl1_idx,
            lane_policies=["frozen"] * B, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
            sfa_idx=sfa_idx, device=dev, seed=4310,
        )
        pi, pp = sim.configure_poisson_inputs(poi_t, rates_t, zero_refractory_on_active=True)
        ns = int(round(400.0 / params.dt))
        st0 = int(round(100.0 / params.dt))
        kc_cnt = torch.zeros((len(kc_idx), B), dtype=torch.float32, device=dev)
        for st in range(ns):
            spk = sim.step(pi, pp)
            if st >= st0:
                kc_cnt.add_(spk.index_select(0, kc_t).to(torch.float32))
        kc_hz = (kc_cnt / 0.300).cpu().numpy()
        act = [set(np.where(kc_hz[:, bi] >= 2.0)[0].tolist()) for bi in range(3)]
        j_ab = len(act[0] & act[1]) / max(1, len(act[0] | act[1]))
        j_ac = len(act[0] & act[2]) / max(1, len(act[0] | act[2]))
        j_bc = len(act[1] & act[2]) / max(1, len(act[1] | act[2]))
        max_j = max(j_ab, j_ac, j_bc)
        min_act = min(len(act[0]), len(act[1]), len(act[2]))
        rep = {
            "apl_gain": ag,
            "active_kcs": {"A": len(act[0]), "B": len(act[1]), "C": len(act[2])},
            "jaccard": {"AB": round(j_ab, 4), "AC": round(j_ac, 4), "BC": round(j_bc, 4)},
            "max_jaccard": round(max_j, 4),
            "min_active_kcs": int(min_act),
            "pass": bool(min_act >= 40 and max_j < 0.45),
        }
        print(f"  [Stage0 apl={ag:.4f}] active_KCs={rep['active_kcs']} | jaccard={rep['jaccard']} | pass={rep['pass']}", flush=True)
        del sim
        best_gain = ag
        best_rep = rep
        if rep["pass"]:
            break
    return best_gain, best_rep


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.08 V4.3a] Loading MaleCNS v1.0 min_w=1 + Audit 61 MB rosters...", flush=True)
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
    assert len(apl_idx) == 2, f"Expected 2 APL neurons, got {len(apl_idx)}"
    apl_lr = (int(apl_idx[0]), int(apl_idx[1]))

    odors = {k: np.where(np.isin(nt, tys))[0].astype(np.int64) for k, tys in ODOR_PN_GROUPS.items()}
    print(f"  [Rosters] KC={len(kc_idx)} MBON_app={len(mbon_app)} MBON_av={len(mbon_av)} PAM={len(pam_idx)} PPL1={len(ppl1_idx)} APL={len(apl_idx)} Odors={ {k: len(v) for k, v in odors.items()} }", flush=True)

    raw_scaled, rin_meta = _scale_raw_motor_rin(raw, alpha=ALPHA_RIN)
    csrs_full = build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=dev)
    csrs_fixed, pl_meta = split_raw_for_kc_mbon(raw_scaled, kc_idx, mbon_app, mbon_av, w_syn=0.275, device=dev)
    print(f"  [Plastic split] E_pl={len(pl_meta['pre']):,} edges (app={int(pl_meta['is_app'].sum()):,}, av={int(pl_meta['is_av'].sum()):,})", flush=True)

    # 1. MANDATORY ZERO-MISMATCH SPLIT PARITY CHECK
    print("\n[V4.08] Verifying V4MBPlasticitySimulator split parity vs V3BiophysicalSimulator...", flush=True)
    p_test_t = torch.from_numpy(odors["A"]).to(dev)
    p_test_r = torch.full((len(odors["A"]), 1), ODOR_HZ, dtype=torch.float32, device=dev)
    parity = verify_v43_split_parity(
        n, csrs_full, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx,
        ro_v3["vnc_sfa_idx"], p_test_t, p_test_r, dev, steps=200,
    )
    print(f"  [PARITY PASS] {parity}", flush=True)
    del csrs_full

    # 2. STAGE 0 SEPARABILITY AUDIT
    print("\n[V4.08 Stage 0] Olfactory KC separability audit...", flush=True)
    apl_gain, stage0_rep = _stage0_separability(
        n, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx, apl_lr, raw_scaled, odors, ro_v3["vnc_sfa_idx"], dev
    )
    assert stage0_rep["pass"], f"Stage 0 failed separability gate: {stage0_rep}"

    # 3. MAIN 16-LANE BATCHED LEARNING + WASH + REVERSAL RUN
    # 4 arms x 4 counterbalanced reps (even: A+/B-, odd: B+/A-)
    arm_names = ["frozen_ctrl", "keyed_direct_dan", "keyed_natural_taste", "shuffled_locks_ctrl"]
    policies = (
        ["frozen"] * 4
        + ["keyed"] * 4
        + ["keyed"] * 4
        + ["shuffled"] * 4
    )
    B = 16
    params = V4MBPlasticityParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
        tau_sfa_gen_ms=120.0, E_k=-75.0,
        eta=ETA, beta_rec=0.6, bound_mult=2.0,
        tau_e_ms=80.0, tau_dan_ms=60.0, dan_norm_hz=100.0,
        apl_gain=apl_gain, tau_apl_ms=5.0, shuffle_seed=4301,
    )
    sim = V4MBPlasticitySimulator(
        n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=pam_idx, ppl1_idx=ppl1_idx,
        lane_policies=policies, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
        sfa_idx=ro_v3["vnc_sfa_idx"], device=dev, seed=4321,
    )

    # Pack all stimulus indices once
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
            spec = rate_spec_fn(b)
            for k, hz in spec.items():
                for g in stim_groups[k]:
                    r[s_map[int(g)], b] = max(r[s_map[int(g)], b], float(hz))
        return sim.configure_poisson_inputs(poi_t, torch.from_numpy(r).to(dev), zero_refractory_on_active=True)

    # Readout pools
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

    def _run_probe(pname: str) -> dict[str, dict[str, np.ndarray]]:
        res = {}
        for ok in ("A", "B", "C"):
            sim.reset_traces()
            pp_o = _mk_pp(lambda _b, o=ok: {o: ODOR_HZ})
            res[ok] = _run_seg(400.0, pp_o, learn=False, measure_from_ms=80.0)
        return res

    def _run_block(bname: str, reverse: bool) -> dict[str, Any]:
        # 4 alternating trials: A, B, A, B (400 ms odor+reinf + 200 ms ITI)
        natural_dan_log = {"sugar_PAM_hz": [], "sugar_PPL1_hz": [], "bitter_PAM_hz": [], "bitter_PPL1_hz": []}
        pp_iti = _mk_pp(lambda _b: {})
        for ti, ok in enumerate(("A", "B", "A", "B")):
            def _spec(b: int, o: str = ok) -> dict[str, float]:
                arm_i = b // 4
                is_even = ((b % 4) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if o == "A" else (not a_is_pos)
                if arm_i == 2:  # keyed_natural_taste
                    return {o: ODOR_HZ, ("SUGAR" if is_pos else "BITTER"): TASTE_HZ}
                return {o: ODOR_HZ, ("PAM" if is_pos else "PPL1"): DAN_HZ}
            seg = _run_seg(400.0, _mk_pp(_spec), learn=True, measure_from_ms=80.0)
            # Track natural taste -> DA recruitment across arm 2 lanes (8..11)
            for b in range(8, 12):
                is_even = ((b % 4) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if ok == "A" else (not a_is_pos)
                if is_pos:
                    natural_dan_log["sugar_PAM_hz"].append(float(seg["DAN_PAM"][b]))
                    natural_dan_log["sugar_PPL1_hz"].append(float(seg["DAN_PPL1"][b]))
                else:
                    natural_dan_log["bitter_PAM_hz"].append(float(seg["DAN_PAM"][b]))
                    natural_dan_log["bitter_PPL1_hz"].append(float(seg["DAN_PPL1"][b]))
            _run_seg(200.0, pp_iti, learn=True)
        return {k: round(float(np.mean(v)), 3) for k, v in natural_dan_log.items()}

    print("\n[V4.08 Main] Running 16-lane batched Probe0 -> B1(Acq) -> Probe1 -> Wash -> Probe2 -> B3(Rev) -> Probe3...", flush=True)
    tm = time.perf_counter()
    p0 = _run_probe("P0")
    print(f"  P0 done ({time.perf_counter()-tm:.1f}s)", flush=True)
    b1_nat = _run_block("B1", reverse=False)
    p1 = _run_probe("P1")
    print(f"  B1 + P1 done ({time.perf_counter()-tm:.1f}s) | natural taste->DA: {b1_nat}", flush=True)

    # Neutral wash (Odor C + 5 Hz PN noise, zero DAN)
    pp_wash = _mk_pp(lambda _b: {"A": WASH_NOISE_HZ, "B": WASH_NOISE_HZ, "C": ODOR_HZ})
    _run_seg(1200.0, pp_wash, learn=True)
    p2 = _run_probe("P2")
    print(f"  Wash + P2 done ({time.perf_counter()-tm:.1f}s)", flush=True)

    b3_nat = _run_block("B3", reverse=True)
    p3 = _run_probe("P3")
    print(f"  B3 + P3 done ({time.perf_counter()-tm:.1f}s) | natural taste->DA (rev): {b3_nat}", flush=True)

    # Compute counterbalanced sign-aligned CS+ - CS- deltas per lane
    def _delta_mat(probe_d: dict[str, dict[str, np.ndarray]], key: str, reverse: bool = False) -> np.ndarray:
        vals = np.zeros(B, dtype=np.float64)
        for b in range(B):
            is_even = ((b % 4) % 2 == 0)
            a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
            if a_is_pos:
                vals[b] = probe_d["A"][key][b] - probe_d["B"][key][b]
            else:
                vals[b] = probe_d["B"][key][b] - probe_d["A"][key][b]
        return vals

    def _summarize_arm(ai: int) -> dict[str, Any]:
        b0, b1 = ai * 4, (ai + 1) * 4
        out_a: dict[str, Any] = {"arm": arm_names[ai], "policy": policies[b0]}
        for mkey in ("valence", "MN9", "MDN", "dPR1", "wing_steering_MNs", "DNa02_RL", "walk_stance_hz"):
            d0 = _delta_mat(p0, mkey, reverse=False)[b0:b1]
            d1 = _delta_mat(p1, mkey, reverse=False)[b0:b1]
            d2 = _delta_mat(p2, mkey, reverse=False)[b0:b1]
            d3 = _delta_mat(p3, mkey, reverse=True)[b0:b1]
            rec = {
                "P0_delta_mean": round(float(d0.mean()), 3),
                "P1_acq_delta_mean": round(float(d1.mean()), 3),
                "P1_acq_trials": [round(float(x), 4) for x in d1],
                "P2_ret_delta_mean": round(float(d2.mean()), 3),
                "P2_ret_trials": [round(float(x), 4) for x in d2],
                "P3_rev_delta_mean": round(float(d3.mean()), 3),
                "P3_rev_trials": [round(float(x), 4) for x in d3],
            }
            if mkey == "valence":
                rec["retention_ratio"] = round(float(d2.mean() / d1.mean()), 3) if abs(d1.mean()) > 1e-3 else 0.0
                rec["C_drift_P2_minus_P0"] = round(float((p2["C"]["valence"][b0:b1] - p0["C"]["valence"][b0:b1]).mean()), 3)
            out_a[mkey] = rec
        out_a["pop_hz_P1_A"] = round(float(p1["A"]["pop_hz"][b0:b1].mean()), 3)
        return out_a

    arms_out = {arm_names[i]: _summarize_arm(i) for i in range(4)}
    for nm, a in arms_out.items():
        v = a["valence"]
        print(
            f"  [ARM {nm:20s}] Val P0={v['P0_delta_mean']:+5.2f} P1_Acq={v['P1_acq_delta_mean']:+5.2f} "
            f"P2_Ret={v['P2_ret_delta_mean']:+5.2f}(ratio={v['retention_ratio']:.2f}) P3_Rev={v['P3_rev_delta_mean']:+5.2f} "
            f"| MN9_P1={a['MN9']['P1_acq_delta_mean']:+5.2f} MDN_P1={a['MDN']['P1_acq_delta_mean']:+5.2f} pop={a['pop_hz_P1_A']:.2f}",
            flush=True,
        )

    kd = arms_out["keyed_direct_dan"]
    kn = arms_out["keyed_natural_taste"]
    fr = arms_out["frozen_ctrl"]
    sh = arms_out["shuffled_locks_ctrl"]
    stats_out = {
        "direct_vs_frozen_acq_val": welch_or_exact(kd["valence"]["P1_acq_trials"], fr["valence"]["P1_acq_trials"]),
        "direct_vs_shuffled_acq_val": welch_or_exact(kd["valence"]["P1_acq_trials"], sh["valence"]["P1_acq_trials"]),
        "direct_vs_frozen_rev_val": welch_or_exact(kd["valence"]["P3_rev_trials"], fr["valence"]["P3_rev_trials"]),
        "direct_vs_frozen_acq_MN9": welch_or_exact(kd["MN9"]["P1_acq_trials"], fr["MN9"]["P1_acq_trials"]),
        "direct_vs_frozen_acq_MDN": welch_or_exact(kd["MDN"]["P1_acq_trials"], fr["MDN"]["P1_acq_trials"]),
        "natural_vs_frozen_acq_val": welch_or_exact(kn["valence"]["P1_acq_trials"], fr["valence"]["P1_acq_trials"]),
        "natural_vs_frozen_rev_val": welch_or_exact(kn["valence"]["P3_rev_trials"], fr["valence"]["P3_rev_trials"]),
    }

    verdict = {
        "PARITY_ZERO_MISMATCH": bool(parity["mismatches"] == 0),
        "DIRECT_DAN_ACQ_BEATS_FROZEN_P05": bool(stats_out["direct_vs_frozen_acq_val"]["diff"] > 0 and stats_out["direct_vs_frozen_acq_val"]["p"] < 0.05),
        "DIRECT_DAN_ACQ_BEATS_SHUFFLED_P05": bool(stats_out["direct_vs_shuffled_acq_val"]["diff"] > 0 and stats_out["direct_vs_shuffled_acq_val"]["p"] < 0.05),
        "DIRECT_DAN_REV_BEATS_FROZEN_P05": bool(stats_out["direct_vs_frozen_rev_val"]["diff"] > 0 and stats_out["direct_vs_frozen_rev_val"]["p"] < 0.05),
        "NATURAL_TASTE_ACQ_BEATS_FROZEN_P05": bool(stats_out["natural_vs_frozen_acq_val"]["diff"] > 0 and stats_out["natural_vs_frozen_acq_val"]["p"] < 0.05),
    }

    out = {
        "schema_version": "exp_v4_08_malecns_mb_learning_to_motor_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "stage0_separability": stage0_rep,
        "params": {"ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "eta": ETA, "apl_gain": apl_gain, "odor_hz": ODOR_HZ, "dan_hz": DAN_HZ, "taste_hz": TASTE_HZ, "rin_meta": rin_meta},
        "plastic_edge_counts": {"total": int(len(pl_meta["pre"])), "approach": int(pl_meta["is_app"].sum()), "avoid": int(pl_meta["is_av"].sum())},
        "natural_taste_to_da_block1": b1_nat,
        "natural_taste_to_da_block3": b3_nat,
        "arms": arms_out,
        "stats": stats_out,
        "verdict": verdict,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.08] VERDICT={verdict} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
