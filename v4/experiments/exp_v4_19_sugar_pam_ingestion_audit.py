"""Volume 4 Track 1b (V4.8b): Natural Sugar -> DAN_PAM Ingestion-Feedback Audit.

Pure read-only EM wiring + RTX COBA test (`MaleCNS v1.0 min_w=1 NT_HYGIENE`, strictly @torch.no_grad()).
Part A (CPU): Traces 1-hop, 2-hop, and 3-hop signed pathways from `LB3bc_sugar`, `Fdg`,
  `MN9`, and SEZ/pharyngeal ingestion candidates into `DAN_PAM` (all & sugar_sub h2>50)
  and `DAN_PPL1`.
Part B (RTX COBA, n=8/arm, 1,000 ms): Tests whether high sugar, olfactory PN coincidence,
  or Fdg/SEZ ingestion-relay co-activation unlocks natural `DAN_PAM_sugar_sub` firing!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v4_00_471dn_nonlinear_atlas import ALPHA_RIN, DELTA_G_SFA, GE, GI, _scale_csr_rows_by_motor_rin
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_19_sugar_pam_ingestion_audit.json"
AUDIT61_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
N_REPS = 8
DUR_MS = 1000.0
ST0_MS = 200.0


def _pack(arm_specs: list[tuple[str, dict[str, float]]], rosters: dict[str, np.ndarray], n_reps: int):
    keys = sorted({k for _, sp_d in arm_specs for k in sp_d})
    idx_map: dict[int, int] = {}
    idx_list: list[int] = []
    for k in keys:
        for ix in rosters[k]:
            ii = int(ix)
            if ii not in idx_map:
                idx_map[ii] = len(idx_list)
                idx_list.append(ii)
    B = len(arm_specs) * n_reps
    rates = np.zeros((len(idx_list), B), dtype=np.float32)
    for ai, (_, sp_d) in enumerate(arm_specs):
        b0, b1 = ai * n_reps, (ai + 1) * n_reps
        for k, hz in sp_d.items():
            for ix in rosters[k]:
                rates[idx_map[int(ix)], b0:b1] = np.maximum(rates[idx_map[int(ix)], b0:b1], float(hz))
    return np.asarray(idx_list, dtype=np.int64), rates


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V4.19] Loading MaleCNS v1.0 min_w=1 + Audit 61 MB rosters on {dev} ...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    v32b = load_v32b_embodied_rosters(raw)
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    mb_r = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]

    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    node_nt = raw["node_nt"].astype(str)
    id_to_idx = raw["id_to_idx"]
    pre, post, sc = raw["pre"], raw["post"], raw["signed_cnt"].astype(np.float64)

    def bids(k: str) -> np.ndarray:
        return np.array(sorted({id_to_idx[int(b)] for b in mb_r[k]["bodyIds"] if int(b) in id_to_idx}), dtype=np.int64)

    lb3 = bids("LB3bc_sugar")
    lb1 = bids("LB1ad_bitter")
    pam = bids("DAN_PAM")
    ppl1 = bids("DAN_PPL1")
    mn9 = np.where(nt == "MN9")[0].astype(np.int64)

    # Check ingestion/feeding interneurons (Fdg, IN1, CB0038, etc.)
    ann = pd.read_feather(REPO_ROOT / "data" / "malecns_v1" / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    ann = ann[ann["bodyId"].isin(id_to_idx)].drop_duplicates("bodyId", keep="first").copy()
    ann["idx"] = ann["bodyId"].map(id_to_idx).astype(np.int64)

    def find_ann(col: str, pat: str) -> np.ndarray:
        m = ann[col].fillna("").astype(str).str.contains(pat, case=False, regex=False)
        return np.asarray(sorted(set(ann.loc[m, "idx"].astype(int).tolist())), dtype=np.int64)

    fdg = find_ann("type", "Fdg")
    if len(fdg) == 0:
        fdg = find_ann("synonyms", "Fdg")
    in1 = find_ann("synonyms", "IN1")
    if len(in1) == 0:
        in1 = find_ann("type", "IN1")
    gng_pn = np.where((raw["node_superclass"] == "sensory_ascending") | np.char.startswith(nt, "CB0038"))[0].astype(np.int64)
    # Olfactory PN proxy (DM1/VA2/ALPNs)
    alpn = np.asarray(sorted(set(np.where(np.char.endswith(nt, "_adPN") | np.char.endswith(nt, "_lPN"))[0].tolist())), dtype=np.int64)

    # Part A: Exact 1-hop, 2-hop, 3-hop signed audit into DAN_PAM & DAN_PPL1
    A = sp.csr_matrix((sc, (post, pre)), shape=(n, n), dtype=np.float64)
    A.sum_duplicates()
    A_abs = sp.csr_matrix((np.abs(sc), (post, pre)), shape=(n, n), dtype=np.float64)
    A_abs.sum_duplicates()

    v_lb3 = np.zeros(n, dtype=np.float64); v_lb3[lb3] = 1.0
    h1_sugar = A @ v_lb3
    h2_sugar_vec = A @ h1_sugar
    v_lb1 = np.zeros(n, dtype=np.float64); v_lb1[lb1] = 1.0
    h1_bitter = A @ v_lb1
    h2_bitter_vec = A @ h1_bitter

    pam_h2_sugar = h2_sugar_vec[pam]
    ppl1_h2_bitter = h2_bitter_vec[ppl1]
    pam_sugar_sub = pam[pam_h2_sugar > 50.0]
    ppl1_bitter_sub = ppl1[ppl1_h2_bitter > 0.0]

    # Top excitatory bridges (LB3bc -> X -> DAN_PAM)
    v_pam = np.zeros(n, dtype=np.float64); v_pam[pam] = 1.0
    to_pam = A.T @ v_pam
    prod_pam = h1_sugar * to_pam
    top_bridges_idx = np.argsort(-prod_pam)[:12]
    top_bridges = []
    for xi in top_bridges_idx:
        if prod_pam[int(xi)] > 0:
            top_bridges.append({
                "idx": int(xi), "type": str(nt[int(xi)]), "nt": str(node_nt[int(xi)]),
                "h1_from_sugar": round(float(h1_sugar[int(xi)]), 1),
                "w1_to_pam": round(float(to_pam[int(xi)]), 1),
                "prod_2hop": round(float(prod_pam[int(xi)]), 1),
            })

    # 3-hop sugar -> PAM strength summary
    h3_sugar_pam = float((A @ h2_sugar_vec)[pam].sum())
    anat_summary = {
        "counts": {
            "LB3bc_sugar": int(len(lb3)), "LB1ad_bitter": int(len(lb1)),
            "DAN_PAM": int(len(pam)), "DAN_PAM_sugar_sub_h2gt50": int(len(pam_sugar_sub)),
            "DAN_PPL1": int(len(ppl1)), "DAN_PPL1_bitter_sub_h2gt0": int(len(ppl1_bitter_sub)),
            "MN9": int(len(mn9)), "Fdg": int(len(fdg)), "IN1": int(len(in1)), "ALPN": int(len(alpn)),
        },
        "sugar_to_PAM_h1_sum": round(float(h1_sugar[pam].sum()), 2),
        "sugar_to_PAM_h2_sum": round(float(pam_h2_sugar.sum()), 2),
        "sugar_to_PAM_h2_max": round(float(pam_h2_sugar.max()) if len(pam_h2_sugar) else 0.0, 2),
        "sugar_to_PAM_h3_sum": round(h3_sugar_pam, 2),
        "sugar_to_PAM_pos_frac_h2": round(float((pam_h2_sugar > 0).mean()), 4),
        "bitter_to_PPL1_h2_sum": round(float(ppl1_h2_bitter.sum()), 2),
        "fdg_to_PAM_h1_sum": round(float((A @ (np.isin(np.arange(n), fdg).astype(np.float64)))[pam].sum()), 2) if len(fdg) > 0 else 0.0,
        "in1_to_PAM_h1_sum": round(float((A @ (np.isin(np.arange(n), in1).astype(np.float64)))[pam].sum()), 2) if len(in1) > 0 else 0.0,
        "top_2hop_sugar_to_PAM_bridges": top_bridges,
    }
    print("  [Part A] counts:", anat_summary["counts"])
    print(f"  [Part A] sugar->PAM h1={anat_summary['sugar_to_PAM_h1_sum']}, h2={anat_summary['sugar_to_PAM_h2_sum']} (max={anat_summary['sugar_to_PAM_h2_max']}), h3={anat_summary['sugar_to_PAM_h3_sum']}")
    print("  [Part A] top 2-hop bridges:", [(b["type"], b["prod_2hop"]) for b in top_bridges[:5]])

    # Build top-5 excitatory bridge relay roster for causal probe
    top_bridge_arr = np.asarray([b["idx"] for b in top_bridges[:6]], dtype=np.int64)
    rosters: dict[str, np.ndarray] = {
        "LB3bc": lb3, "LB1ad": lb1, "ALPN": alpn[:100] if len(alpn) > 100 else alpn,
        "top_bridges": top_bridge_arr,
    }
    if len(fdg) > 0:
        rosters["Fdg"] = fdg
    if len(in1) > 0:
        rosters["IN1"] = in1

    # Part B: RTX COBA simulation
    arm_defs: list[tuple[str, dict[str, float]]] = [
        ("baseline", {}),
        ("LB3bc_sugar_250", {"LB3bc": 250.0}),
        ("LB3bc_sugar_400", {"LB3bc": 400.0}),
        ("LB3bc_250_plus_ALPN_180", {"LB3bc": 250.0, "ALPN": 180.0}),
        ("LB3bc_250_plus_topBridges_120", {"LB3bc": 250.0, "top_bridges": 120.0}) if len(top_bridge_arr) > 0 else ("LB3bc_350", {"LB3bc": 350.0}),
        ("LB1ad_bitter_250", {"LB1ad": 250.0}),
        ("LB1ad_250_plus_ALPN_180", {"LB1ad": 250.0, "ALPN": 180.0}),
    ]
    if len(fdg) > 0:
        arm_defs.append(("LB3bc_250_plus_Fdg_150", {"LB3bc": 250.0, "Fdg": 150.0}))
    if len(in1) > 0:
        arm_defs.append(("LB3bc_250_plus_IN1_150", {"LB3bc": 250.0, "IN1": 150.0}))

    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, ALPHA_RIN, dev)
    readouts = {
        "DAN_PAM_all": pam,
        "DAN_PAM_sugar_sub": pam_sugar_sub if len(pam_sugar_sub) > 0 else pam[:1],
        "DAN_PPL1_all": ppl1,
        "DAN_PPL1_bitter_sub": ppl1_bitter_sub if len(ppl1_bitter_sub) > 0 else ppl1[:1],
        "MN9": mn9,
        "MDN": v32b["dn"]["MDN"],
    }
    ro_t = {k: torch.from_numpy(v).to(dev) for k, v in readouts.items() if len(v) > 0}

    B = len(arm_defs) * N_REPS
    poi_np, rates_np = _pack(arm_defs, rosters, N_REPS)
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], sfa_idx=v32b["vnc_sfa_idx"], device=dev, seed=41901)
    pi, pp = sim.configure_poisson_inputs(torch.from_numpy(poi_np).to(dev), torch.from_numpy(rates_np).to(dev), zero_refractory_on_active=True)

    steps_tot = int(round(DUR_MS / params.dt))
    steps_st0 = int(round(ST0_MS / params.dt))
    win_s = (DUR_MS - ST0_MS) * 1e-3
    acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_t}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    for s in range(steps_tot):
        spk = sim.step(pi, pp)
        if s >= steps_st0:
            sf = spk.to(torch.float32)
            pop_acc.add_(sf.sum(dim=0))
            for k, t_ix in ro_t.items():
                acc[k].add_(sf.index_select(0, t_ix).mean(dim=0))

    pop_hz = (pop_acc / (n * win_s)).cpu().numpy()
    acc_cpu = {k: (v / win_s).cpu().numpy() for k, v in acc.items()}

    arms_out: dict[str, Any] = {}
    raw_d: dict[str, dict[str, np.ndarray]] = {}
    for ai, (name, sp_d) in enumerate(arm_defs):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        rd = {"pop_hz": pop_hz[b0:b1]}
        res = {"stim": sp_d, "pop_hz": round(float(pop_hz[b0:b1].mean()), 4)}
        for k in readouts:
            if k in acc_cpu:
                rd[k] = acc_cpu[k][b0:b1]
                res[k] = {
                    "mean": round(float(rd[k].mean()), 4),
                    "sd": round(float(rd[k].std(ddof=1)), 4),
                }
        raw_d[name] = rd
        arms_out[name] = res
        print(f"  [B] {name:30s} | PAM_all={res['DAN_PAM_all']['mean']:5.2f} PAM_sub={res['DAN_PAM_sugar_sub']['mean']:5.2f} PPL1={res['DAN_PPL1_all']['mean']:5.2f} MN9={res['MN9']['mean']:5.1f} pop={res['pop_hz']:.2f}")

    def cmp(a_name: str, b_name: str, key: str) -> dict[str, Any]:
        r = welch_or_exact(raw_d[a_name][key].tolist(), raw_d[b_name][key].tolist())
        return {"diff": round(float(r["diff"]), 4), "p": float(r["p"]), "mean_a": round(float(r["mean_a"]), 4), "mean_b": round(float(r["mean_b"]), 4)}

    stats = {
        "sugar250_vs_base_PAM_sub": cmp("LB3bc_sugar_250", "baseline", "DAN_PAM_sugar_sub"),
        "sugar400_vs_base_PAM_sub": cmp("LB3bc_sugar_400", "baseline", "DAN_PAM_sugar_sub"),
        "sugar_ALPN_vs_bitter_ALPN_PAM_sub": cmp("LB3bc_250_plus_ALPN_180", "LB1ad_250_plus_ALPN_180", "DAN_PAM_sugar_sub"),
        "bitter_vs_sugar_PPL1_all": cmp("LB1ad_bitter_250", "LB3bc_sugar_250", "DAN_PPL1_all"),
    }
    if "LB3bc_250_plus_topBridges_120" in raw_d:
        stats["sugar_topBridges_vs_base_PAM_sub"] = cmp("LB3bc_250_plus_topBridges_120", "baseline", "DAN_PAM_sugar_sub")
    if "LB3bc_250_plus_Fdg_150" in raw_d:
        stats["sugar_Fdg_vs_base_PAM_sub"] = cmp("LB3bc_250_plus_Fdg_150", "baseline", "DAN_PAM_sugar_sub")
    if "LB3bc_250_plus_IN1_150" in raw_d:
        stats["sugar_IN1_vs_base_PAM_sub"] = cmp("LB3bc_250_plus_IN1_150", "baseline", "DAN_PAM_sugar_sub")

    verdict = {
        "SUGAR_ALONE_DRIVES_PAM_SUB": bool(stats["sugar400_vs_base_PAM_sub"]["mean_a"] >= 5.0 and stats["sugar400_vs_base_PAM_sub"]["p"] < 0.05),
        "ALPN_COINCIDENCE_UNLOCKS_PAM_SUB": bool(stats["sugar_ALPN_vs_bitter_ALPN_PAM_sub"]["diff"] >= 5.0 and stats["sugar_ALPN_vs_bitter_ALPN_PAM_sub"]["p"] < 0.05),
        "BITTER_SELECTIVE_PPL1": bool(stats["bitter_vs_sugar_PPL1_all"]["diff"] >= 5.0 and stats["bitter_vs_sugar_PPL1_all"]["p"] < 0.05),
        "INGESTION_BRIDGE_UNLOCKS_PAM_SUB": bool(
            any(stats.get(k, {}).get("mean_a", 0.0) >= 5.0 for k in ("sugar_topBridges_vs_base_PAM_sub", "sugar_Fdg_vs_base_PAM_sub", "sugar_IN1_vs_base_PAM_sub"))
        ),
    }
    print("  [V4.19] VERDICT:", verdict)
    save_json_finite({
        "experiment": "exp_v4_19_sugar_pam_ingestion_audit",
        "milestone": "V4.8b",
        "anatomy": anat_summary,
        "arms": arms_out,
        "stats": stats,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
