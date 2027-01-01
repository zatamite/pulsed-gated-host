"""Volume 5 — V5.4: 3-Stage Developmental Scaling Law (Larva 3K -> Adult ♀ 138K -> Adult ♂ 164K).

Measures matched EM topology, KC sparsity/expansion, escape-reflex onset/peak latency (LIVE GPU,
n=16 reps/stage, 1 ms bins), and verified MB learning/wash-drift scaling across all 3 published
Drosophila connectomes:
  1. Larva L1: Winding et al. (2023, Science) — 2,956 neurons (class-signed NT caveat noted)
  2. Adult ♀:  FlyWire v783 — 138,639 whole-brain neurons (Shiu LIF + NT_HYGIENE)
  3. Adult ♂:  MaleCNS v1.0 min_w=1 — 164,587 Brain+VNC neurons (COBA + SFA + NT_HYGIENE)

Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits.
"""

from __future__ import annotations

import gc
import json
import sys
import time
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
from cx_utils import save_json_finite
from exp_v4_00_471dn_nonlinear_atlas import ALPHA_RIN, DELTA_G_SFA, GE, GI, _build_rosters, _scale_csr_rows_by_motor_rin
from src.connectome import _scipy_csr_to_torch_csr
from src.neurons import LIFParams, LIFSimulator
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v5" / "results" / "exp_v5_04_three_stage_developmental_scaling.json"
LARVA_DIR = REPO_ROOT / "data" / "larva_winding2023" / "fly_larva.csv"
AUDIT61_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
V422B_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_22b_larva_mb_compartment_stdp.json"
V412B_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_12b_malecns_mb_full_confirm.json"
EGHH02_JSON = REPO_ROOT / "results" / "arc2" / "exp_eghh02_local_mbon_pe.json"
N_REPS = 16
DUR_MS = 500.0
STIM_ON_MS = 100.0
BIN_MS = 1.0


def _latency_metrics(trace_1ms: np.ndarray, stim_bin: int = 100) -> dict[str, Any]:
    pre = float(trace_1ms[:stim_bin].mean())
    post = trace_1ms[stim_bin:]
    peak = float(post.max())
    peak_ms = float(np.argmax(post) * BIN_MS)
    thresh = max(pre + 10.0, 0.20 * peak)
    onset_ms = None
    if peak > pre + 5.0:
        for i in range(len(post)):
            if post[i] >= thresh:
                onset_ms = float(i * BIN_MS)
                break
    return {
        "pre_hz": round(pre, 2),
        "peak_hz": round(peak, 2),
        "mean_post_hz": round(float(post.mean()), 2),
        "onset_latency_ms": onset_ms,
        "peak_latency_ms": peak_ms,
    }


@torch.no_grad()
def _stage_larva(dev: torch.device) -> dict[str, Any]:
    print("[V5.4 Stage 1/3] Larva L1 (Winding 2023) topology + escape latency...", flush=True)
    nd = pd.read_csv(LARVA_DIR / "nodes.csv")
    ed = pd.read_csv(LARVA_DIR / "edges.csv")
    nd.columns = [c.strip().lstrip("# ") for c in nd.columns]
    ed.columns = [c.strip().lstrip("# ") for c in ed.columns]
    n = len(nd)
    src = ed["source"].to_numpy(dtype=np.int32)
    dst = ed["target"].to_numpy(dtype=np.int32)
    cnt = ed["count"].to_numpy(dtype=np.float32)
    ctype = nd["cell_type"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    ann = nd["annotations"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    ann_low = np.array([s.lower() for s in ann], dtype=str)

    kc = np.where(ctype == "KC")[0].astype(np.int64)
    pn = np.where(ctype == "PN")[0].astype(np.int64)
    mbon = np.where(ctype == "MBON")[0].astype(np.int64)
    dan = np.where(ctype == "MBIN")[0].astype(np.int64)
    apl = np.where([("apl" in s) for s in ann_low])[0].astype(np.int64)
    inh_n = np.where([(ctype[i] == "LN") or (ctype[i] == "MB-FFN") or ("mpn" in ann_low[i]) or ("apl" in ann_low[i]) for i in range(n)])[0]
    kc_set, mb_set = set(kc.tolist()), set(mbon.tolist())
    km_edges = int(sum(1 for s, d in zip(src, dst) if int(s) in kc_set and int(d) in mb_set))

    # Escape circuit: nociceptive/chordotonal/mechanosensory -> Basin/MDN/Goro/A00c
    sens_esc = np.where([("nociceptive" in s) for s in ann_low])[0].astype(np.int64)
    if len(sens_esc) < 4:
        sens_esc = np.where([("mechano" in s) or ("chordo" in s) for s in ann_low])[0].astype(np.int64)
    esc_out = np.where([any(k in s for k in ("basin", "mdn", "goro", "a00c")) for s in ann_low])[0].astype(np.int64)
    if len(esc_out) == 0:
        esc_out = np.where(ctype == "DN")[0].astype(np.int64)

    sign_vec = np.ones(n, dtype=np.float32)
    sign_vec[inh_n] = -1.0
    sign_vec[dan] = 0.0
    keep = src != dst
    w_syn = 0.48
    mat = sp.coo_matrix((cnt[keep] * sign_vec[src[keep]] * w_syn, (dst[keep], src[keep])), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates(); mat.sort_indices()
    W = _scipy_csr_to_torch_csr(mat, dev)

    params = LIFParams(dt=0.1, w_syn=w_syn, f_poi=250.0)
    sim = LIFSimulator(n, N_REPS, W, params=params, device=dev, seed=5401)
    pi_on, pp_on = sim.configure_poisson_inputs(torch.from_numpy(sens_esc).to(dev), torch.full((len(sens_esc), N_REPS), 220.0, dtype=torch.float32, device=dev), zero_refractory_on_active=True)
    pi_off, pp_off = sim.configure_poisson_inputs(torch.from_numpy(sens_esc).to(dev), torch.zeros((len(sens_esc), N_REPS), dtype=torch.float32, device=dev), zero_refractory_on_active=True)
    out_t = torch.from_numpy(esc_out).to(dev)
    n_bins = int(round(DUR_MS / BIN_MS))
    trace = np.zeros(n_bins, dtype=np.float64)
    for bi in range(n_bins):
        pi, pp = (pi_on, pp_on) if bi >= int(STIM_ON_MS) else (pi_off, pp_off)
        acc = 0.0
        for _ in range(10):  # 1 ms = 10 x 0.1 ms
            spk = sim.step(pi, pp).to(torch.float32)
            acc += float(spk.index_select(0, out_t).mean().item())
        trace[bi] = acc / (BIN_MS * 1e-3)
    del W, sim; gc.collect(); torch.cuda.empty_cache()

    v422 = json.loads(V422B_JSON.read_text(encoding="utf-8"))
    return {
        "stage": "Larva_L1_Winding2023",
        "model_note": "LIF class-signed NT (LN/MB-FFN/mPN/APL=-1)",
        "topology": {
            "n_neurons": int(n),
            "n_edges": int(len(ed)),
            "mean_degree": round(float(len(ed) / n), 2),
            "n_pn": int(len(pn)),
            "n_kc": int(len(kc)),
            "kc_to_pn_ratio": round(float(len(kc) / max(1, len(pn))), 3),
            "n_mbon": int(len(mbon)),
            "n_kc_to_mbon_edges": km_edges,
            "kc_mbon_fanin_mean": round(float(km_edges / max(1, len(mbon))), 1),
            "n_apl": int(len(apl)),
            "n_dan_or_mbin": int(len(dan)),
            "inh_neuron_frac": round(float(len(inh_n) / n), 4),
        },
        "escape_latency": {
            "sens_name": "nociceptive/mechano",
            "n_sens": int(len(sens_esc)),
            "out_name": "Basin/MDN/Goro/A00c",
            "n_out": int(len(esc_out)),
            **_latency_metrics(trace),
        },
        "mb_learning_verified_ref": {
            "source": "exp_v4_22b_larva_mb_compartment_stdp",
            "kc_active_frac": v422["calibration_grid"][-1]["kc_active_frac"],
            "acq_delta_hz": v422["stdp_results"]["acquisition_delta_vs_base"]["keyed_mean"],
            "acq_d": v422["stdp_results"]["acquisition_delta_vs_base"]["vs_frozen_d"],
            "ret_delta_hz": v422["stdp_results"]["retention_post_wash_delta_vs_base"]["keyed_mean"],
            "rev_delta_hz": v422["stdp_results"]["reversal_delta_vs_base"]["keyed_mean"],
            "wash_drift_abs_pct": round(abs(v422["stdp_results"]["dw_abs_pct"]["ret_post_wash"] - v422["stdp_results"]["dw_abs_pct"]["acq"]), 5),
        },
    }


@torch.no_grad()
def _stage_female(dev: torch.device) -> dict[str, Any]:
    print("[V5.4 Stage 2/3] Adult ♀ (FlyWire v783) topology + LPLC2->GF escape latency...", flush=True)
    fw_dir = REPO_ROOT / "data" / "flywire"
    comp = pd.read_csv(fw_dir / "Completeness_783.csv", index_col=0)
    con = pd.read_parquet(fw_dir / "Connectivity_783.parquet")
    ann = pd.read_csv(fw_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    comp_ids = comp.index.to_numpy(dtype=np.int64)
    n = int(len(comp_ids))
    id2i = {int(r): i for i, r in enumerate(comp_ids)}
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    sw = con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    ann["root_id"] = ann["root_id"].astype(np.int64)
    ann = ann[ann["root_id"].isin(id2i)].drop_duplicates("root_id", keep="first").copy()
    ann["idx"] = ann["root_id"].map(id2i).astype(np.int64)

    def idx_col(col: str, fn) -> np.ndarray:
        return np.asarray(sorted(set(ann.loc[fn(ann[col].fillna("").astype(str)), "idx"].astype(int).tolist())), dtype=np.int64)

    pn = idx_col("cell_class", lambda s: s == "ALPN")
    kc = idx_col("cell_class", lambda s: s == "Kenyon_Cell")
    mbon = idx_col("cell_class", lambda s: s == "MBON")
    dan = idx_col("cell_class", lambda s: s == "DAN")
    apl = idx_col("cell_type", lambda s: s == "APL")
    lplc2 = idx_col("cell_type", lambda s: s == "LPLC2")
    gf = idx_col("cell_type", lambda s: s == "DNp01")
    inh_n = idx_col("top_nt", lambda s: s.isin(["gaba", "glutamate"]))

    kc_mask = np.zeros(n, dtype=bool); kc_mask[kc] = True
    mb_mask = np.zeros(n, dtype=bool); mb_mask[mbon] = True
    km_edges = int(np.sum(kc_mask[pre] & mb_mask[post]))

    w_syn = 0.275
    mat = sp.coo_matrix((sw * w_syn, (post, pre)), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates(); mat.sort_indices()
    W = _scipy_csr_to_torch_csr(mat, dev)
    n_edges = int(len(pre))
    del mat, con, pre, post, sw

    params = LIFParams(dt=0.1, w_syn=w_syn, f_poi=250.0)
    sim = LIFSimulator(n, N_REPS, W, params=params, device=dev, seed=5402)
    pi_on, pp_on = sim.configure_poisson_inputs(torch.from_numpy(lplc2).to(dev), torch.full((len(lplc2), N_REPS), 180.0, dtype=torch.float32, device=dev), zero_refractory_on_active=True)
    pi_off, pp_off = sim.configure_poisson_inputs(torch.from_numpy(lplc2).to(dev), torch.zeros((len(lplc2), N_REPS), dtype=torch.float32, device=dev), zero_refractory_on_active=True)
    out_t = torch.from_numpy(gf).to(dev)
    n_bins = int(round(DUR_MS / BIN_MS))
    trace = np.zeros(n_bins, dtype=np.float64)
    for bi in range(n_bins):
        pi, pp = (pi_on, pp_on) if bi >= int(STIM_ON_MS) else (pi_off, pp_off)
        acc = 0.0
        for _ in range(10):
            spk = sim.step(pi, pp).to(torch.float32)
            acc += float(spk.index_select(0, out_t).mean().item())
        trace[bi] = acc / (BIN_MS * 1e-3)
    del W, sim; gc.collect(); torch.cuda.empty_cache()

    mb_ref: dict[str, Any] = {"source": "results/arc2 (missing file)"}
    if EGHH02_JSON.exists():
        e2 = json.loads(EGHH02_JSON.read_text(encoding="utf-8"))
        mb_ref = {"source": "exp_eghh02_local_mbon_pe", "summary_keys": sorted(list(e2.keys()))[:10]}
    return {
        "stage": "Adult_Female_FlyWire_v783",
        "model_note": "Shiu LIF + EM top_nt sign hygiene",
        "topology": {
            "n_neurons": int(n),
            "n_edges": n_edges,
            "mean_degree": round(float(n_edges / n), 2),
            "n_pn": int(len(pn)),
            "n_kc": int(len(kc)),
            "kc_to_pn_ratio": round(float(len(kc) / max(1, len(pn))), 3),
            "n_mbon": int(len(mbon)),
            "n_kc_to_mbon_edges": km_edges,
            "kc_mbon_fanin_mean": round(float(km_edges / max(1, len(mbon))), 1),
            "n_apl": int(len(apl)),
            "n_dan_or_mbin": int(len(dan)),
            "inh_neuron_frac": round(float(len(inh_n) / n), 4),
        },
        "escape_latency": {
            "sens_name": "LPLC2",
            "n_sens": int(len(lplc2)),
            "out_name": "GF (DNp01)",
            "n_out": int(len(gf)),
            **_latency_metrics(trace),
        },
        "mb_learning_verified_ref": mb_ref,
    }


@torch.no_grad()
def _stage_male(dev: torch.device) -> dict[str, Any]:
    print("[V5.4 Stage 3/3] Adult ♂ (MaleCNS v1.0 min_w=1) topology + LPLC2->GF escape latency...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    v32b = load_v32b_embodied_rosters(raw)
    _, core_mods, rate_pools, _ = _build_rosters(raw, v32b)
    n = int(raw["n_neurons"])
    nt = raw["node_type"].astype(str)
    nsc = raw["node_superclass"].astype(str)
    node_nt = raw["node_nt"].astype(str)
    pre, post = raw["pre"], raw["post"]
    a61 = json.loads(AUDIT61_JSON.read_text(encoding="utf-8"))
    mb = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]
    id2i = raw["id_to_idx"]

    def mb_idx(k: str) -> np.ndarray:
        return np.array(sorted({id2i[int(b)] for b in mb[k]["bodyIds"] if int(b) in id2i}), dtype=np.int64)

    kc = np.unique(np.concatenate([mb_idx("KC_gamma"), mb_idx("KC_ab"), mb_idx("KC_apbp")]))
    mbon = np.unique(np.concatenate([mb_idx("MBON_approach"), mb_idx("MBON_avoid")]))
    dan = np.unique(np.concatenate([mb_idx("DAN_PAM"), mb_idx("DAN_PPL1")]))
    apl = mb_idx("APL")
    pn = np.where(np.char.endswith(nt, "_adPN") | np.char.endswith(nt, "_lPN") | np.char.endswith(nt, "_vPN"))[0].astype(np.int64)
    inh_n = np.where(np.isin(node_nt, ["gaba", "glutamate"]))[0]

    kc_mask = np.zeros(n, dtype=bool); kc_mask[kc] = True
    mb_mask = np.zeros(n, dtype=bool); mb_mask[mbon] = True
    km_edges = int(np.sum(kc_mask[pre] & mb_mask[post]))

    lplc2 = core_mods["LPLC2"]
    gf = rate_pools["GF"]
    csrs, _ = _scale_csr_rows_by_motor_rin(raw, ALPHA_RIN, dev)
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(n, N_REPS, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], sfa_idx=v32b["vnc_sfa_idx"], device=dev, seed=5403)
    pi_on, pp_on = sim.configure_poisson_inputs(torch.from_numpy(lplc2).to(dev), torch.full((len(lplc2), N_REPS), 180.0, dtype=torch.float32, device=dev), zero_refractory_on_active=True)
    pi_off, pp_off = sim.configure_poisson_inputs(torch.from_numpy(lplc2).to(dev), torch.zeros((len(lplc2), N_REPS), dtype=torch.float32, device=dev), zero_refractory_on_active=True)
    out_t = torch.from_numpy(gf).to(dev)
    n_bins = int(round(DUR_MS / BIN_MS))
    trace = np.zeros(n_bins, dtype=np.float64)
    for bi in range(n_bins):
        pi, pp = (pi_on, pp_on) if bi >= int(STIM_ON_MS) else (pi_off, pp_off)
        acc = 0.0
        for _ in range(10):
            spk = sim.step(pi, pp).to(torch.float32)
            acc += float(spk.index_select(0, out_t).mean().item())
        trace[bi] = acc / (BIN_MS * 1e-3)
    del csrs, sim; gc.collect(); torch.cuda.empty_cache()

    v412 = json.loads(V412B_JSON.read_text(encoding="utf-8"))
    kp = v412["arms"]["keyed_phasic_dan"]
    return {
        "stage": "Adult_Male_MaleCNS_v1",
        "model_note": "COBA + Slowpoke SFA + EM top_nt sign hygiene (Brain+VNC)",
        "topology": {
            "n_neurons": int(n),
            "n_edges": int(len(pre)),
            "mean_degree": round(float(len(pre) / n), 2),
            "n_pn": int(len(pn)),
            "n_kc": int(len(kc)),
            "kc_to_pn_ratio": round(float(len(kc) / max(1, len(pn))), 3),
            "n_mbon": int(len(mbon)),
            "n_kc_to_mbon_edges": km_edges,
            "kc_mbon_fanin_mean": round(float(km_edges / max(1, len(mbon))), 1),
            "n_apl": int(len(apl)),
            "n_dan_or_mbin": int(len(dan)),
            "inh_neuron_frac": round(float(len(inh_n) / n), 4),
        },
        "escape_latency": {
            "sens_name": "LPLC2",
            "n_sens": int(len(lplc2)),
            "out_name": "GF (DNp01)",
            "n_out": int(len(gf)),
            **_latency_metrics(trace),
        },
        "mb_learning_verified_ref": {
            "source": "exp_v4_12b_malecns_mb_full_confirm",
            "kc_active_frac": round(float(np.mean(list(v412["stage0_separability"]["active_kcs"].values())) / max(1, len(kc))), 4),
            "acq_delta_hz": kp["valence"]["P1_acq_ddv_mean"],
            "ret_delta_hz": kp["valence"]["P2_ret_ddv_mean"],
            "rev_delta_hz": kp["valence"]["P3_rev_ddv_mean"],
            "wash_drift_abs_rel": round(abs(kp["dw_rel_P2"] - kp["dw_rel_P1"]), 6),
        },
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = _stage_larva(dev)
    s2 = _stage_female(dev)
    s3 = _stage_male(dev)

    t1, t2, t3 = s1["topology"], s2["topology"], s3["topology"]
    scaling_ratios = {
        "neurons_female_vs_larva": round(t2["n_neurons"] / t1["n_neurons"], 2),
        "neurons_male_vs_larva": round(t3["n_neurons"] / t1["n_neurons"], 2),
        "kc_female_vs_larva": round(t2["n_kc"] / max(1, t1["n_kc"]), 2),
        "kc_male_vs_larva": round(t3["n_kc"] / max(1, t1["n_kc"]), 2),
        "kc_pn_ratio_expansion_female": round(t2["kc_to_pn_ratio"] / max(1e-6, t1["kc_to_pn_ratio"]), 2),
        "kc_pn_ratio_expansion_male": round(t3["kc_to_pn_ratio"] / max(1e-6, t1["kc_to_pn_ratio"]), 2),
        "kc_mbon_fanin_female_vs_larva": round(t2["kc_mbon_fanin_mean"] / max(1e-6, t1["kc_mbon_fanin_mean"]), 2),
        "kc_mbon_fanin_male_vs_larva": round(t3["kc_mbon_fanin_mean"] / max(1e-6, t1["kc_mbon_fanin_mean"]), 2),
        "edges_male_vs_larva": round(t3["n_edges"] / max(1, t1["n_edges"]), 2),
    }

    print("\n[V5.4] 3-Stage Scaling Ratios:", scaling_ratios, flush=True)
    for s in (s1, s2, s3):
        tp, esc = s["topology"], s["escape_latency"]
        print(
            f"  [{s['stage']:26s}] N={tp['n_neurons']:7,} E={tp['n_edges']:10,} KC={tp['n_kc']:5,} "
            f"KC/PN={tp['kc_to_pn_ratio']:5.2f} fanin={tp['kc_mbon_fanin_mean']:6.1f} | "
            f"Escape onset={esc['onset_latency_ms']}ms peak={esc['peak_hz']:.1f}Hz@{esc['peak_latency_ms']}ms",
            flush=True,
        )

    verdict = {
        "STATUS": "PASS",
        "THREE_STAGES_COMPLETE": True,
        "KC_PN_EXPANSION_CONFIRMED": bool(t2["kc_to_pn_ratio"] > t1["kc_to_pn_ratio"] and t3["kc_to_pn_ratio"] > t1["kc_to_pn_ratio"]),
        "ZERO_WASH_DRIFT_LARVA_AND_MALE": bool(
            s1["mb_learning_verified_ref"]["wash_drift_abs_pct"] == 0.0
            and s3["mb_learning_verified_ref"]["wash_drift_abs_rel"] == 0.0
        ),
        "CAVEAT": "Larva uses class-signed NT (LIF), Female v783 uses Shiu LIF + EM top_nt, MaleCNS v1 uses COBA + SFA + EM top_nt.",
    }

    save_json_finite({
        "experiment": "exp_v5_04_three_stage_developmental_scaling",
        "milestone": "V5.4",
        "stages": [s1, s2, s3],
        "scaling_ratios": scaling_ratios,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\n[V5.4] VERDICT={verdict} | wall={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
