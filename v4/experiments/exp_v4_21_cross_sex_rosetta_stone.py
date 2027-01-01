"""Volume 4 Track 2b (V4.9b): Matched Cross-Sex 'Rosetta Stone' (FlyWire v783 ♀ vs MaleCNS v1.0 ♂).

Runs 12 IDENTICAL sensory/command conditions (n=6/arm, 1,000 ms, strictly @torch.no_grad(),
zero backprop, zero weight edits) across BOTH untouched full adult connectomes:
  - Female: FlyWire v783 (138,639 neurons, Shiu et al. 2024 LIF)
  - Male:   MaleCNS v1.0 (min_w=1 NT_HYGIENE, V3BiophysicalSimulator COBA)

Reads out 10 homologous matched circuits in BOTH sexes:
  GF, DNa02, MDN, MN9, aDN, pC1, mAL, aIPg, DNp13, pop_hz

Computes:
  - Per-condition & per-circuit cross-sex Pearson correlation & cosine similarity
  - Shared Survival Scaffold alignment vs Sexually Dimorphic Divergence Index
  - Orthogonal Procrustes alignment residual (normalized) between Female & Male 12x10 matrices
"""

from __future__ import annotations

import gc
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
from scipy.linalg import orthogonal_procrustes
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from exp_v4_00_471dn_nonlinear_atlas import ALPHA_RIN, DELTA_G_SFA, GE, GI, _build_rosters, _scale_csr_rows_by_motor_rin
from src.connectome import _scipy_csr_to_torch_csr
from src.neurons import LIFParams, LIFSimulator
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_21_cross_sex_rosetta_stone.json"
BP38_JSON = REPO_ROOT / "results" / "arc7" / "audit_arc7_7a_7b_7c_blueprint_mac.json"
N_REPS = 6
DUR_MS = 1000.0
ST0_MS = 200.0

READOUTS = ["GF", "DNa02", "MDN", "MN9", "aDN", "pC1", "mAL", "aIPg", "DNp13", "pop_hz"]
COND_SPECS: list[tuple[str, dict[str, float]]] = [
    ("baseline", {}),
    ("LPLC2_150", {"LPLC2": 150.0}),
    ("LC10a_150", {"LC10a": 150.0}),
    ("DA1_lPN_150", {"DA1_lPN": 150.0}),
    ("JO_B_150", {"JO_B": 150.0}),
    ("sugar_180", {"sugar": 180.0}),
    ("bitter_180", {"bitter": 180.0}),
    ("BM_InOm_120", {"BM_InOm": 120.0}),
    ("SAG_120", {"SAG": 120.0}),
    ("pC1_100", {"pC1": 100.0}),
    ("conflict_LPLC2_LC10a", {"LPLC2": 150.0, "LC10a": 150.0}),
    ("conflict_LPLC2_sugar", {"LPLC2": 150.0, "sugar": 180.0}),
]


def _pack(specs: list[tuple[str, dict[str, float]]], rosters: dict[str, np.ndarray], n_reps: int):
    keys = sorted({k for _, d in specs for k in d if k in rosters and len(rosters[k]) > 0})
    idx_map: dict[int, int] = {}
    idx_list: list[int] = []
    for k in keys:
        for ix in rosters[k]:
            ii = int(ix)
            if ii not in idx_map:
                idx_map[ii] = len(idx_list)
                idx_list.append(ii)
    B = len(specs) * n_reps
    rates = np.zeros((len(idx_list), B), dtype=np.float32)
    for ai, (_, d) in enumerate(specs):
        b0, b1 = ai * n_reps, (ai + 1) * n_reps
        for k, hz in d.items():
            if k not in rosters:
                continue
            for ix in rosters[k]:
                rates[idx_map[int(ix)], b0:b1] = np.maximum(rates[idx_map[int(ix)], b0:b1], float(hz))
    return np.asarray(idx_list, dtype=np.int64), rates


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return None
    r, _ = pearsonr(a, b)
    return round(float(r), 4) if math.isfinite(r) else None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return round(float(np.dot(a, b) / (na * nb)), 4)


@torch.no_grad()
def _run_female(dev: torch.device) -> tuple[np.ndarray, dict[str, int]]:
    print("\n  [Rosetta] Running Female FlyWire v783 (12 conditions x 6 = 72 brains)...", flush=True)
    fw_dir = REPO_ROOT / "data" / "flywire"
    comp = pd.read_csv(fw_dir / "Completeness_783.csv", index_col=0)
    con = pd.read_parquet(fw_dir / "Connectivity_783.parquet")
    ann = pd.read_csv(fw_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    comp_ids = comp.index.to_numpy(dtype=np.int64)
    n = int(len(comp_ids))
    id_to_idx = {int(r): i for i, r in enumerate(comp_ids)}
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    sw = con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    ann["root_id"] = ann["root_id"].astype(np.int64)
    ann = ann[ann["root_id"].isin(id_to_idx)].drop_duplicates("root_id", keep="first").copy()
    ann["idx"] = ann["root_id"].map(id_to_idx).astype(np.int64)

    def idx_col(col: str, fn) -> np.ndarray:
        return np.asarray(sorted(set(ann.loc[fn(ann[col].fillna("").astype(str)), "idx"].astype(int).tolist())), dtype=np.int64)

    bp38 = json.loads(BP38_JSON.read_text(encoding="utf-8"))
    r7a = bp38["section_7a_feeding_satiety_odor"]["v783"]["rosters"]
    r7b = bp38["section_7b_grooming_hierarchy_looming"]["v783"]["rosters"]

    def bp_idx(tbl, key):
        return np.asarray(sorted({id_to_idx[int(r["root_id"])] for r in tbl[key]["neurons"] if int(r["root_id"]) in id_to_idx}), dtype=np.int64)

    r = {
        "LPLC2": idx_col("cell_type", lambda s: s == "LPLC2"),
        "LC10a": idx_col("cell_type", lambda s: s == "LC10a"),
        "DA1_lPN": idx_col("cell_type", lambda s: s == "DA1_lPN"),
        "JO_B": idx_col("cell_type", lambda s: s.str.startswith("JO-B")),
        "sugar": np.unique(np.concatenate([bp_idx(r7a, "sugar_grn_LB3bc_L"), bp_idx(r7a, "sugar_grn_LB3bc_R")])),
        "bitter": np.unique(np.concatenate([bp_idx(r7a, "bitter_grn_LB1ad_L"), bp_idx(r7a, "bitter_grn_LB1ad_R")])),
        "BM_InOm": bp_idx(r7b, "BM_InOm"),
        "SAG": idx_col("hemibrain_type", lambda s: s == "SAG"),
        "pC1": idx_col("cell_type", lambda s: s.str.startswith("pC1")),
        "GF": idx_col("cell_type", lambda s: s == "DNp01"),
        "DNa02": idx_col("cell_type", lambda s: s == "DNa02"),
        "MDN": idx_col("cell_type", lambda s: s == "MDN"),
        "MN9": np.unique(np.concatenate([bp_idx(r7a, "MN9_L"), bp_idx(r7a, "MN9_R")])),
        "aDN": np.unique(np.concatenate([bp_idx(r7b, "aDN1_DNg62"), bp_idx(r7b, "aDN2_DNge078")])),
        "mAL": idx_col("cell_type", lambda s: s.str.startswith("mAL")),
        "aIPg": idx_col("hemibrain_type", lambda s: s.isin(["aIPg1", "aIPg2", "aIPg3", "aIPg4"])),
        "DNp13": idx_col("cell_type", lambda s: s == "DNp13"),
    }
    w_syn = 0.275
    mat = sp.coo_matrix((sw * w_syn, (post, pre)), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates(); mat.sort_indices()
    W = _scipy_csr_to_torch_csr(mat, dev)
    del mat, con, pre, post, sw

    B = len(COND_SPECS) * N_REPS
    poi_np, rates_np = _pack(COND_SPECS, r, N_REPS)
    params = LIFParams(dt=0.1, w_syn=w_syn, f_poi=250.0)
    sim = LIFSimulator(n, B, W, params=params, device=dev, seed=42101)
    pi, pp = sim.configure_poisson_inputs(torch.from_numpy(poi_np).to(dev), torch.from_numpy(rates_np).to(dev), zero_refractory_on_active=True)

    ro_t = {k: torch.from_numpy(r[k]).to(dev) for k in READOUTS[:-1] if len(r[k]) > 0}
    acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_t}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    steps = int(round(DUR_MS / params.dt))
    st0 = int(round(ST0_MS / params.dt))
    win_s = (DUR_MS - ST0_MS) * 1e-3
    for s in range(steps):
        spk = sim.step(pi, pp)
        if s >= st0:
            sf = spk.to(torch.float32)
            pop_acc.add_(sf.sum(dim=0))
            for k, t_ix in ro_t.items():
                acc[k].add_(sf.index_select(0, t_ix).mean(dim=0))

    mat_out = np.zeros((len(COND_SPECS), len(READOUTS)), dtype=np.float64)
    pop_np = (pop_acc / (n * win_s)).cpu().numpy()
    acc_np = {k: (v / win_s).cpu().numpy() for k, v in acc.items()}
    for ai in range(len(COND_SPECS)):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        for ji, rk in enumerate(READOUTS):
            mat_out[ai, ji] = float(pop_np[b0:b1].mean()) if rk == "pop_hz" else float(acc_np[rk][b0:b1].mean()) if rk in acc_np else 0.0
    del W, sim
    gc.collect(); torch.cuda.empty_cache()
    return mat_out, {k: int(len(v)) for k, v in r.items()}


@torch.no_grad()
def _run_male(dev: torch.device) -> tuple[np.ndarray, dict[str, int]]:
    print("\n  [Rosetta] Running Male MaleCNS v1.0 (12 conditions x 6 = 72 brains)...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    v32b = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, rate_pools, _ = _build_rosters(raw, v32b)
    rb = {}; rb.update(rate_pools); rb.update(core_mods)
    n = int(raw["n_neurons"])
    id_to_idx = raw["id_to_idx"]
    ann = pd.read_feather(REPO_ROOT / "data" / "malecns_v1" / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    ann = ann[ann["bodyId"].isin(id_to_idx)].drop_duplicates("bodyId", keep="first").copy()
    ann["idx"] = ann["bodyId"].map(id_to_idx).astype(np.int64)

    def idx_a(col: str, fn) -> np.ndarray:
        return np.asarray(sorted(set(ann.loc[fn(ann[col].fillna("").astype(str)), "idx"].astype(int).tolist())), dtype=np.int64)

    r = {
        "LPLC2": rb["LPLC2"],
        "LC10a": rb["LC10a"],
        "DA1_lPN": idx_a("type", lambda s: s == "DA1_lPN"),
        "JO_B": idx_a("type", lambda s: s.str.startswith("JO-B")),
        "sugar": rb["LB3bc_sugar"],
        "bitter": rb["LB1ad_bitter"],
        "BM_InOm": rb["BM_InOm"],
        "SAG": idx_a("synonyms", lambda s: s.str.contains("SAG", regex=False)),
        "pC1": rb["P1_strict"],
        "GF": rb["GF"],
        "DNa02": rb["DNa02"],
        "MDN": rb["MDN"],
        "MN9": rb["MN9"],
        "aDN": rb["aDN"],
        "mAL": idx_a("type", lambda s: s.str.startswith("mAL")),
        "aIPg": idx_a("type", lambda s: s.str.startswith("aIPg")),
        "DNp13": idx_a("type", lambda s: s == "DNp13"),
    }
    csrs, _ = _scale_csr_rows_by_motor_rin(raw, ALPHA_RIN, dev)
    B = len(COND_SPECS) * N_REPS
    poi_np, rates_np = _pack(COND_SPECS, r, N_REPS)
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], sfa_idx=v32b["vnc_sfa_idx"], device=dev, seed=42102)
    pi, pp = sim.configure_poisson_inputs(torch.from_numpy(poi_np).to(dev), torch.from_numpy(rates_np).to(dev), zero_refractory_on_active=True)

    ro_t = {k: torch.from_numpy(r[k]).to(dev) for k in READOUTS[:-1] if len(r[k]) > 0}
    acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_t}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    steps = int(round(DUR_MS / params.dt))
    st0 = int(round(ST0_MS / params.dt))
    win_s = (DUR_MS - ST0_MS) * 1e-3
    for s in range(steps):
        spk = sim.step(pi, pp)
        if s >= st0:
            sf = spk.to(torch.float32)
            pop_acc.add_(sf.sum(dim=0))
            for k, t_ix in ro_t.items():
                acc[k].add_(sf.index_select(0, t_ix).mean(dim=0))

    mat_out = np.zeros((len(COND_SPECS), len(READOUTS)), dtype=np.float64)
    pop_np = (pop_acc / (n * win_s)).cpu().numpy()
    acc_np = {k: (v / win_s).cpu().numpy() for k, v in acc.items()}
    for ai in range(len(COND_SPECS)):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        for ji, rk in enumerate(READOUTS):
            mat_out[ai, ji] = float(pop_np[b0:b1].mean()) if rk == "pop_hz" else float(acc_np[rk][b0:b1].mean()) if rk in acc_np else 0.0
    del csrs, sim
    gc.collect(); torch.cuda.empty_cache()
    return mat_out, {k: int(len(v)) for k, v in r.items()}


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [V4.21] Cross-Sex Rosetta Stone (FlyWire v783 ♀ vs MaleCNS v1.0 ♂) on {dev} ===")
    F, f_cnt = _run_female(dev)
    M, m_cnt = _run_male(dev)

    # Normalize columns for shape/Procrustes comparison
    col_scale = np.maximum(np.maximum(np.abs(F).max(axis=0), np.abs(M).max(axis=0)), 1.0)
    Fn = F / col_scale
    Mn = M / col_scale
    R, scale = orthogonal_procrustes(Fn, Mn)
    f_aligned = Fn @ R
    procrustes_disparity = float(np.linalg.norm(f_aligned - Mn) / max(np.linalg.norm(Mn), 1e-9))

    cond_names = [c for c, _ in COND_SPECS]
    per_cond = {}
    for i, cn in enumerate(cond_names):
        cos = _cosine(Fn[i], Mn[i])
        div_idx = round(1.0 - cos, 4)
        per_cond[cn] = {
            "cosine_similarity": cos,
            "divergence_index": div_idx,
            "female_hz": {READOUTS[j]: round(float(F[i, j]), 2) for j in range(len(READOUTS))},
            "male_hz": {READOUTS[j]: round(float(M[i, j]), 2) for j in range(len(READOUTS))},
        }
        print(f"  [Cond] {cn:22s} | cos={cos:.3f} div={div_idx:.3f} | F_GF={F[i,0]:5.1f}/M_GF={M[i,0]:5.1f} | F_pC1={F[i,5]:5.1f}/M_pC1={M[i,5]:5.1f}")

    per_circuit = {}
    for j, rk in enumerate(READOUTS):
        per_circuit[rk] = {
            "pearson_r": _safe_corr(F[:, j], M[:, j]),
            "cosine": _cosine(F[:, j], M[:, j]),
            "female_count": f_cnt.get(rk, 0),
            "male_count": m_cnt.get(rk, 0),
        }

    survival_cos = float(np.mean([per_cond[k]["cosine_similarity"] for k in ("LPLC2_150", "BM_InOm_120", "conflict_LPLC2_sugar")]))
    dimorphic_cos = float(np.mean([per_cond[k]["cosine_similarity"] for k in ("SAG_120", "pC1_100", "JO_B_150", "DA1_lPN_150", "LC10a_150")]))

    out = {
        "experiment": "exp_v4_21_cross_sex_rosetta_stone",
        "milestone": "V4.9b",
        "readouts": READOUTS,
        "conditions": cond_names,
        "female_counts": f_cnt,
        "male_counts": m_cnt,
        "procrustes_residual": round(procrustes_disparity, 4),
        "shared_survival_mean_cosine": round(survival_cos, 4),
        "sexually_dimorphic_mean_cosine": round(dimorphic_cos, 4),
        "per_condition": per_cond,
        "per_circuit": per_circuit,
        "hypothesis_survival_gt_dimorphic": bool(survival_cos > dimorphic_cos),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V4.21] Survival cos={survival_cos:.3f} vs Dimorphic cos={dimorphic_cos:.3f} | Procrustes residual={procrustes_disparity:.3f}")
    print(f"Saved {OUT_JSON} in {out['wall_sec']}s")


if __name__ == "__main__":
    main()
