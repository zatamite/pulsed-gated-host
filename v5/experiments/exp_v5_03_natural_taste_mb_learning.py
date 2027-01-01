"""Volume 5 — V5.3: End-to-End Natural Taste + GNG Sugar-Ingestion MB Learning (Zero Direct DAN Drive).

Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits (except real local
3-factor KC -> MBON STDP on the 58,025 verified MaleCNS edges), ZERO direct `DAN_PAM` or
`DAN_PPL1` current injection anywhere!

Uses the exact connectome-verified 2-hop cholinergic GNG sugar-to-PAM ingestion relay roster
discovered in `exp_v4_19_sugar_pam_ingestion_audit.json` (`GNG322`, `GNG289`, `GNG664`, `GNG321`,
`GNG597`, `GNG488`) strictly upstream of `DAN_PAM_sugar_sub` (`h2_sugar_prod > 50`, n=9), paired
against natural `LB1ad_bitter` -> `DAN_PPL1_bitter_sub` (`h2_bitter_raw > 0`, n=7).

4 Arms (B = 32, n = 8/arm, 4 cycles Acquisition -> 1,200 ms Neutral Wash -> 4 cycles Reversal):
  1. `natural_sugar_only`:          US+ = {LB3bc_sugar: 300 Hz}, US- = {LB1ad_bitter: 250 Hz}
  2. `natural_sugar_gng_ingestion`: US+ = {LB3bc_sugar: 250 Hz, GNG_bridges: 200 Hz}, US- = {LB1ad_bitter: 250 Hz}
  3. `frozen_ctrl`:                 identical sensory+GNG inputs as arm 2, eta = 0.0
  4. `shuffled_locks_ctrl`:         identical sensory+GNG inputs as arm 2, shuffled receptor locks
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
from exp_v4_12b_malecns_mb_full_confirm import (
    APL_GAIN,
    AUDIT61_JSON,
    BETA_REC,
    BOUND_MULT,
    BURST_THRESH_TASTE_HZ,
    DAN_NORM_TASTE_HZ,
    ETA,
    N_CYCLES,
    N_PER_ARM,
    ODOR_HZ,
    ODOR_PN_GROUPS,
    TASTE_HZ,
    WASH_NOISE_HZ,
    _compute_taste_dan_subsets,
    _scale_raw_motor_rin,
)
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v4.engine.v4_mb_coba_sim import (
    V4MBPlasticityParams,
    V4MBPlasticitySimulator,
    split_raw_for_kc_mbon,
    verify_v43_split_parity,
)

V419_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_19_sugar_pam_ingestion_audit.json"
OUT_JSON = REPO_ROOT / "v5" / "results" / "exp_v5_03_natural_taste_mb_learning.json"
GNG_BRIDGE_HZ = 200.0
SUGAR_SOLO_HZ = 300.0


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V5.3] Loading MaleCNS v1.0 min_w=1 + Audit 61 MB + V4.19 GNG sugar bridges...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    _, _, rate_pools, _ = _build_rosters(raw, ro_v3)
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    v419 = json.loads(V419_JSON.read_text(encoding="utf-8"))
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

    # Load strictly cholinergic GNG 2-hop sugar->PAM relay bridges (verified NOT DAN_PAM!)
    pam_set = set(pam_idx.tolist())
    ppl_set = set(ppl1_idx.tolist())
    gng_rows = [
        r for r in v419["anatomy"]["top_2hop_sugar_to_PAM_bridges"]
        if str(r["type"]).startswith("GNG") and str(r["nt"]) == "acetylcholine"
        and int(r["idx"]) not in pam_set and int(r["idx"]) not in ppl_set
    ]
    gng_idx = np.asarray(sorted({int(r["idx"]) for r in gng_rows}), dtype=np.int64)
    assert len(gng_idx) > 0, "Empty GNG sugar-to-PAM bridge roster!"
    print(f"  GNG sugar->PAM bridges (n={len(gng_idx)}, ZERO direct DAN overlap): {[(r['type'], r['idx'], r['prod_2hop']) for r in gng_rows]}", flush=True)

    sub_info = _compute_taste_dan_subsets(raw, pam_idx, ppl1_idx, sugar_idx, bitter_idx)
    raw_scaled, rin_meta = _scale_raw_motor_rin(raw, alpha=ALPHA_RIN)
    csrs_full = build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=dev)
    csrs_fixed, pl_meta = split_raw_for_kc_mbon(raw_scaled, kc_idx, mbon_app, mbon_av, w_syn=0.275, device=dev)

    # Parity check (0 mismatches required!)
    p_test_t = torch.from_numpy(odors["A"]).to(dev)
    p_test_r = torch.full((len(odors["A"]), 1), ODOR_HZ, dtype=torch.float32, device=dev)
    parity = verify_v43_split_parity(n, csrs_full, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx, ro_v3["vnc_sfa_idx"], p_test_t, p_test_r, dev, steps=200)
    assert parity["mismatches"] == 0, f"Parity failed: {parity}"
    print(f"  [PARITY PASS] {parity}", flush=True)
    del csrs_full

    # Stage 0: Odor-evoked subset baselines + Stage 0b Sugar+GNG vs Sugar-only vs Bitter probe
    def _stage0():
        B0 = 6  # [A, B, C, A+SUGAR, A+SUGAR+GNG, A+BITTER]
        all_s = np.unique(np.concatenate([odors["A"], odors["B"], odors["C"], sugar_idx, gng_idx, bitter_idx]))
        sm = {int(g): i for i, g in enumerate(all_s)}
        rm = np.zeros((len(all_s), B0), dtype=np.float32)
        for bi, ok in enumerate(("A", "B", "C")):
            for g in odors[ok]:
                rm[sm[int(g)], bi] = ODOR_HZ
        for bi in (3, 4, 5):
            for g in odors["A"]:
                rm[sm[int(g)], bi] = ODOR_HZ
        for g in sugar_idx:
            rm[sm[int(g)], 3] = SUGAR_SOLO_HZ
            rm[sm[int(g)], 4] = TASTE_HZ
        for g in gng_idx:
            rm[sm[int(g)], 4] = GNG_BRIDGE_HZ
        for g in bitter_idx:
            rm[sm[int(g)], 5] = TASTE_HZ

        p0_par = V4MBPlasticityParams(
            mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
            tau_sfa_gen_ms=120.0, E_k=-75.0, eta=0.0, apl_gain=APL_GAIN, tau_apl_ms=5.0,
        )
        sim0 = V4MBPlasticitySimulator(
            n, B0, p0_par, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
            pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=sub_info["pam_u"], ppl1_idx=sub_info["ppl1_u"],
            lane_policies=["frozen"] * B0, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
            sfa_idx=ro_v3["vnc_sfa_idx"], device=dev, seed=5301,
        )
        pi0, pp0 = sim0.configure_poisson_inputs(torch.from_numpy(all_s).to(dev), torch.from_numpy(rm).to(dev), zero_refractory_on_active=True)
        pams_t = torch.from_numpy(sub_info["pam_sub"]).to(dev)
        ppls_t = torch.from_numpy(sub_info["ppl1_sub"]).to(dev)
        pams_c = torch.zeros(B0, dtype=torch.float32, device=dev)
        ppls_c = torch.zeros(B0, dtype=torch.float32, device=dev)
        ns = int(round(400.0 / p0_par.dt))
        st0 = int(round(100.0 / p0_par.dt))
        for st in range(ns):
            spk = sim0.step(pi0, pp0)
            if st >= st0:
                sf = spk.to(torch.float32)
                pams_c.add_(sf.index_select(0, pams_t).mean(0))
                ppls_c.add_(sf.index_select(0, ppls_t).mean(0))
        pams_hz = (pams_c / 0.300).cpu().numpy()
        ppls_hz = (ppls_c / 0.300).cpu().numpy()
        pb = float(pams_hz[:3].max())
        plb = float(ppls_hz[:3].max())
        del sim0
        return {
            "d_pam_base_sub_hz": round(pb, 3),
            "d_ppl1_base_sub_hz": round(plb, 3),
            "A_plus_sugar300_PAM_sub_hz": round(float(pams_hz[3]), 2),
            "A_plus_sugar300_PAM_sub_ex": round(float(pams_hz[3] - pb), 2),
            "A_plus_sugar_gng_PAM_sub_hz": round(float(pams_hz[4]), 2),
            "A_plus_sugar_gng_PAM_sub_ex": round(float(pams_hz[4] - pb), 2),
            "A_plus_sugar_gng_PPL1_sub_ex": round(float(ppls_hz[4] - plb), 2),
            "A_plus_bitter_PAM_sub_ex": round(float(pams_hz[5] - pb), 2),
            "A_plus_bitter_PPL1_sub_hz": round(float(ppls_hz[5]), 2),
            "A_plus_bitter_PPL1_sub_ex": round(float(ppls_hz[5] - plb), 2),
        }

    stage0 = _stage0()
    print(f"  [Stage 0/0b] {stage0}", flush=True)
    pam_base = stage0["d_pam_base_sub_hz"]
    ppl_base = stage0["d_ppl1_base_sub_hz"]

    # Main 32-lane natural-taste STDP run (ZERO direct DAN drive on ALL 4 arms!)
    arm_names = ["natural_sugar_only", "natural_sugar_gng_ingestion", "frozen_ctrl", "shuffled_locks_ctrl"]
    policies = ["keyed"] * N_PER_ARM + ["keyed"] * N_PER_ARM + ["frozen"] * N_PER_ARM + ["shuffled"] * N_PER_ARM
    B = len(arm_names) * N_PER_ARM  # 32

    n_pam = len(sub_info["pam_u"])
    n_ppl = len(sub_info["ppl1_u"])
    pam_sub_w = sub_info["pam_sub_mask"] / max(1.0, float(sub_info["pam_sub_mask"].sum()))
    ppl_sub_w = sub_info["ppl1_sub_mask"] / max(1.0, float(sub_info["ppl1_sub_mask"].sum()))
    pam_w_mat = np.broadcast_to(pam_sub_w[:, None], (n_pam, B)).copy()
    ppl_w_mat = np.broadcast_to(ppl_sub_w[:, None], (n_ppl, B)).copy()

    params = V4MBPlasticityParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA,
        tau_sfa_gen_ms=120.0, E_k=-75.0,
        eta=ETA, beta_rec=BETA_REC, bound_mult=BOUND_MULT,
        tau_e_ms=80.0, tau_dan_ms=50.0, dan_norm_hz=DAN_NORM_TASTE_HZ,
        d_pam_base_hz=pam_base, d_ppl1_base_hz=ppl_base, dan_burst_thresh_hz=BURST_THRESH_TASTE_HZ,
        apl_gain=APL_GAIN, tau_apl_ms=5.0, shuffle_seed=5307,
        use_wmax_recovery=True, homeo_alpha=0.0,
    )
    sim = V4MBPlasticitySimulator(
        n, B, params, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=sub_info["pam_u"], ppl1_idx=sub_info["ppl1_u"],
        lane_policies=policies, apl_idx_lr=apl_lr, raw_for_apl=raw_scaled,
        pam_readout_mat=pam_w_mat, ppl1_readout_mat=ppl_w_mat,
        lane_d_pam_base_hz=np.full(B, pam_base, dtype=np.float32),
        lane_d_ppl1_base_hz=np.full(B, ppl_base, dtype=np.float32),
        lane_dan_burst_thresh_hz=np.full(B, BURST_THRESH_TASTE_HZ, dtype=np.float32),
        lane_dan_norm_hz=np.full(B, DAN_NORM_TASTE_HZ, dtype=np.float32),
        sfa_idx=ro_v3["vnc_sfa_idx"], device=dev, seed=5321,
    )

    # NOTE: Strictly ZERO DAN_PAM or DAN_PPL1 indices in stim_groups!
    stim_groups = {"A": odors["A"], "B": odors["B"], "C": odors["C"], "SUGAR": sugar_idx, "GNG": gng_idx, "BITTER": bitter_idx}
    all_stim = np.unique(np.concatenate(list(stim_groups.values())))
    assert len(set(all_stim.tolist()) & (pam_set | ppl_set)) == 0, "FORBIDDEN: DAN in sensory stim_groups!"
    s_map = {int(g): i for i, g in enumerate(all_stim)}
    poi_t = torch.from_numpy(all_stim).to(dev)

    def _mk_pp(spec_fn):
        r = np.zeros((len(all_stim), B), dtype=np.float32)
        for b in range(B):
            for k, hz in spec_fn(b).items():
                for g in stim_groups[k]:
                    r[s_map[int(g)], b] = max(r[s_map[int(g)], b], float(hz))
        return sim.configure_poisson_inputs(poi_t, torch.from_numpy(r).to(dev), zero_refractory_on_active=True)

    ro_t = {
        "MBON_app": torch.from_numpy(mbon_app).to(dev),
        "MBON_av": torch.from_numpy(mbon_av).to(dev),
        "DAN_PAM_sub": torch.from_numpy(sub_info["pam_sub"]).to(dev),
        "DAN_PPL1_sub": torch.from_numpy(sub_info["ppl1_sub"]).to(dev),
        "MN9": torch.from_numpy(rate_pools["MN9"]).to(dev),
        "MDN": torch.from_numpy(rate_pools["MDN"]).to(dev),
        "DNa02_L": torch.from_numpy(rate_pools["DNa02_L"]).to(dev),
        "DNa02_R": torch.from_numpy(rate_pools["DNa02_R"]).to(dev),
    }

    def _run_seg(ms: float, pp_pair, learn: bool, meas_from_ms: float = 0.0):
        sim.plasticity_enabled = learn
        ns = int(round(ms / params.dt))
        st0 = int(round(meas_from_ms / params.dt))
        dur_s = max(1, ns - st0) * params.dt * 1e-3
        acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_t}
        pi, pp = pp_pair
        for st in range(ns):
            spk = sim.step(pi, pp)
            if st >= st0:
                sf = spk.to(torch.float32)
                for k, tix in ro_t.items():
                    acc[k].add_(sf.index_select(0, tix).mean(0))
        out = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in acc.items()}
        out["valence"] = out["MBON_app"] - out["MBON_av"]
        out["DNa02_RL"] = out["DNa02_R"] - out["DNa02_L"]
        return out

    def _run_probe():
        return {ok: (sim.reset_traces() or _run_seg(400.0, _mk_pp(lambda _b, o=ok: {o: ODOR_HZ}), learn=False, meas_from_ms=80.0)) for ok in ("A", "B", "C")}

    def _mean_rel_dw():
        rel = ((sim.W_plastic - sim.w0_t).abs() / torch.clamp(sim.w0_t, min=1e-6)).mean(dim=0)
        return [round(float(rel[i * N_PER_ARM:(i + 1) * N_PER_ARM].mean().item()), 5) for i in range(4)]

    def _run_block(reverse: bool):
        da_log: dict[str, list[float]] = {k: [] for k in ("solo_pos_PAM_ex", "solo_neg_PPL1_ex", "gng_pos_PAM_ex", "gng_neg_PPL1_ex")}
        pp_iti = _mk_pp(lambda _b: {})
        for ok in ("A", "B") * N_CYCLES:
            def _spec(b: int, o: str = ok):
                arm_i = b // N_PER_ARM
                is_even = ((b % N_PER_ARM) % 2 == 0)
                a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                is_pos = a_is_pos if o == "A" else (not a_is_pos)
                if not is_pos:
                    return {o: ODOR_HZ, "BITTER": TASTE_HZ}
                if arm_i == 0:
                    return {o: ODOR_HZ, "SUGAR": SUGAR_SOLO_HZ}
                return {o: ODOR_HZ, "SUGAR": TASTE_HZ, "GNG": GNG_BRIDGE_HZ}
            seg = _run_seg(400.0, _mk_pp(_spec), learn=True, meas_from_ms=80.0)
            for arm_i, pref in ((0, "solo"), (1, "gng")):
                for b in range(arm_i * N_PER_ARM, (arm_i + 1) * N_PER_ARM):
                    is_even = ((b % N_PER_ARM) % 2 == 0)
                    a_is_pos = (is_even and not reverse) or ((not is_even) and reverse)
                    is_pos = a_is_pos if ok == "A" else (not a_is_pos)
                    if is_pos:
                        da_log[f"{pref}_pos_PAM_ex"].append(float(seg["DAN_PAM_sub"][b] - pam_base))
                    else:
                        da_log[f"{pref}_neg_PPL1_ex"].append(float(seg["DAN_PPL1_sub"][b] - ppl_base))
            _run_seg(200.0, pp_iti, learn=True)
        return {k: round(float(np.mean(v)), 2) for k, v in da_log.items()}

    print(f"\n[V5.3 Main] 32-lane ZERO-DIRECT-DAN natural taste + GNG bridges ({N_CYCLES} cycles/block)...", flush=True)
    p0 = _run_probe()
    b1_da = _run_block(reverse=False)
    dw_p1 = _mean_rel_dw()
    p1 = _run_probe()
    print(f"  B1+P1 done | dw={dw_p1} | DA_ex={b1_da}", flush=True)
    _run_seg(1200.0, _mk_pp(lambda _b: {"A": WASH_NOISE_HZ, "B": WASH_NOISE_HZ, "C": ODOR_HZ}), learn=True)
    p2 = _run_probe()
    dw_p2 = _mean_rel_dw()
    print(f"  Wash+P2 done | dw={dw_p2}", flush=True)
    b3_da = _run_block(reverse=True)
    dw_p3 = _mean_rel_dw()
    p3 = _run_probe()
    print(f"  B3+P3 done | dw={dw_p3} | DA_ex_rev={b3_da}", flush=True)

    def _delta(pd, key, rev=False):
        vals = np.zeros(B, dtype=np.float64)
        for b in range(B):
            is_even = ((b % N_PER_ARM) % 2 == 0)
            a_is_pos = (is_even and not rev) or ((not is_even) and rev)
            vals[b] = (pd["A"][key][b] - pd["B"][key][b]) if a_is_pos else (pd["B"][key][b] - pd["A"][key][b])
        return vals

    arms_out = {}
    for ai, nm in enumerate(arm_names):
        b0, b1 = ai * N_PER_ARM, (ai + 1) * N_PER_ARM
        rec: dict[str, Any] = {"dw_rel_P1": dw_p1[ai], "dw_rel_P2": dw_p2[ai], "dw_rel_P3": dw_p3[ai], "wash_drift": round(abs(dw_p2[ai] - dw_p1[ai]), 6)}
        for mk in ("valence", "MN9", "MDN", "DNa02_RL"):
            dd1 = _delta(p1, mk)[b0:b1] - _delta(p0, mk)[b0:b1]
            dd2 = _delta(p2, mk)[b0:b1] - _delta(p0, mk)[b0:b1]
            dd3 = _delta(p3, mk, rev=True)[b0:b1] - _delta(p0, mk, rev=True)[b0:b1]
            rec[mk] = {
                "P1_mean": round(float(dd1.mean()), 3), "P1_trials": [round(float(x), 4) for x in dd1],
                "P2_mean": round(float(dd2.mean()), 3), "P2_trials": [round(float(x), 4) for x in dd2],
                "P3_rev_mean": round(float(dd3.mean()), 3), "P3_rev_trials": [round(float(x), 4) for x in dd3],
            }
        arms_out[nm] = rec
        v = rec["valence"]
        print(f"  [ARM {nm:28s}] P1={v['P1_mean']:+6.2f} P2={v['P2_mean']:+6.2f} P3_rev={v['P3_rev_mean']:+6.2f} dw={dw_p1[ai]:.4f}->{dw_p2[ai]:.4f}->{dw_p3[ai]:.4f} | dMN9={rec['MN9']['P1_mean']:+5.2f} dMDN={rec['MDN']['P1_mean']:+5.2f}", flush=True)

    gng = arms_out["natural_sugar_gng_ingestion"]
    solo = arms_out["natural_sugar_only"]
    frz = arms_out["frozen_ctrl"]
    shf = arms_out["shuffled_locks_ctrl"]
    stats = {
        "gng_vs_frozen_P1": welch_or_exact(gng["valence"]["P1_trials"], frz["valence"]["P1_trials"]),
        "gng_vs_shuffled_P1": welch_or_exact(gng["valence"]["P1_trials"], shf["valence"]["P1_trials"]),
        "gng_vs_frozen_P2": welch_or_exact(gng["valence"]["P2_trials"], frz["valence"]["P2_trials"]),
        "gng_vs_shuffled_P2": welch_or_exact(gng["valence"]["P2_trials"], shf["valence"]["P2_trials"]),
        "gng_vs_frozen_P3_rev": welch_or_exact(gng["valence"]["P3_rev_trials"], frz["valence"]["P3_rev_trials"]),
        "gng_vs_shuffled_P3_rev": welch_or_exact(gng["valence"]["P3_rev_trials"], shf["valence"]["P3_rev_trials"]),
        "gng_vs_solo_P1": welch_or_exact(gng["valence"]["P1_trials"], solo["valence"]["P1_trials"]),
        "gng_vs_frozen_P1_MN9": welch_or_exact(gng["MN9"]["P1_trials"], frz["MN9"]["P1_trials"]),
        "gng_vs_frozen_P1_MDN": welch_or_exact(gng["MDN"]["P1_trials"], frz["MDN"]["P1_trials"]),
    }

    p1_ok = stats["gng_vs_frozen_P1"]["diff"] > 0 and stats["gng_vs_frozen_P1"]["p"] < 0.05 and stats["gng_vs_shuffled_P1"]["diff"] > 0 and stats["gng_vs_shuffled_P1"]["p"] < 0.05
    p2_ok = stats["gng_vs_frozen_P2"]["diff"] > 0 and stats["gng_vs_frozen_P2"]["p"] < 0.05
    p3_ok = stats["gng_vs_frozen_P3_rev"]["diff"] > 0 and stats["gng_vs_frozen_P3_rev"]["p"] < 0.05 and stats["gng_vs_shuffled_P3_rev"]["diff"] > 0 and stats["gng_vs_shuffled_P3_rev"]["p"] < 0.05
    n_pass = sum([p1_ok, p2_ok, p3_ok])
    status = "PASS" if n_pass == 3 else ("PARTIAL" if n_pass >= 1 else "NO_GO")

    verdict = {
        "STATUS": status,
        "PHASES_PASSED": f"{n_pass}/3",
        "G1_ACQ_BEATS_BOTH_P05": bool(p1_ok),
        "G2_RET_BEATS_FROZEN_P05": bool(p2_ok),
        "G3_REV_BEATS_BOTH_P05": bool(p3_ok),
        "ZERO_DIRECT_DAN_DRIVE": True,
        "ZERO_WASH_DRIFT": bool(gng["wash_drift"] < 1e-4),
        "GNG_UNLOCKED_PAM_SUB_EX": bool(stage0["A_plus_sugar_gng_PAM_sub_ex"] > BURST_THRESH_TASTE_HZ),
    }

    save_json_finite({
        "experiment": "exp_v5_03_natural_taste_mb_learning",
        "milestone": "V5.3",
        "dataset": "malecns_v1.0_traced_only",
        "zero_direct_dan_verified": True,
        "gng_bridges": gng_rows,
        "taste_dan_subsets": sub_info["meta"],
        "parity": parity,
        "stage0": stage0,
        "excess_da_block1": b1_da,
        "excess_da_block3": b3_da,
        "arms": arms_out,
        "stats": stats,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\n[V5.3] VERDICT={verdict} | wall={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
