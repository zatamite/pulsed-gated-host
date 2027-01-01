"""Volume 4 Track 3 (V4.10): Official Winding et al. (2023, Science) Whole-Brain Larva Connectome.

Runs zero-backprop @torch.no_grad() spiking benchmarks on the ENTIRE published L1 Drosophila
larval brain EM connectome (`2,956` neurons, `116,922` directed edges from `fly_larva.csv`
+ official cell-type labels), plus a 3-connectome developmental comparison against
`FlyWire v783` (Adult Female, 138,639n) and `MaleCNS v1.0` (Adult Male).

Explicit NT/Sign Transparency:
  The Winding et al. (2023) dataset does NOT ship per-neuron predicted neurotransmitter labels.
  Therefore we run BOTH:
    (a) `class_signed` — textbook Drosophila larval class signs:
          LN (110n, local inhibitory), MB-FFN (54n, feedforward inh), mPN (inhibitory) = -1.0;
          sensory / PN / KC / MBON / LHN / CN / DN / pre-DN / ascending / MBIN = +1.0 (note MBIN
          dopamine/octopamine fast EPSP muted to 0.0 during spiking, used ONLY as 3-factor STDP gate!).
    (b) `all_excitatory` — un-signed sensitivity check (confirms class-signed inhibition is needed
          for sparse KC coding & non-explosive activity!).

Four Experiments:
  1. Olfactory Cascade (ORN -> PN -> sparse KC -> MBON / LHN / DN-VNC)
  2. Nociceptive / Mechanosensory Escape (noci / mechano-Ch -> 2nd-order PN -> pre-DN-VNC -> DN-VNC)
  3. Real Larval Mushroom Body 3-Factor STDP Learning (Acquisition, Post-Wash Retention & Cue Reversal
     vs frozen_ctrl and shuffled_ctrl on the REAL larval KC -> MBON synaptic matrix!)
  4. 3-Connectome Developmental Comparison (Larva 3K vs Adult Female 138K vs Adult Male 145K)
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from cx_utils import save_json_finite, welch_or_exact
from src.connectome import _scipy_csr_to_torch_csr
from src.neurons import LIFParams, LIFSimulator

LARVA_DIR = REPO_ROOT / "data" / "larva_winding2023" / "fly_larva.csv"
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_22_larva_winding2023_connectome.json"
N_REPS = 8


def _load_larva():
    nd = pd.read_csv(LARVA_DIR / "nodes.csv")
    ed = pd.read_csv(LARVA_DIR / "edges.csv")
    nd.columns = [c.strip().lstrip("# ") for c in nd.columns]
    ed.columns = [c.strip().lstrip("# ") for c in ed.columns]
    n = len(nd)
    src = ed["source"].to_numpy(dtype=np.int32)
    dst = ed["target"].to_numpy(dtype=np.int32)
    cnt = ed["count"].to_numpy(dtype=np.float32)
    etype = ed["etype"].astype(str).str.strip().to_numpy()
    ctype = nd["cell_type"].fillna("").astype(str).str.strip().to_numpy()
    ann = nd["annotations"].fillna("").astype(str).str.strip().to_numpy()
    hemi = nd["hemisphere"].fillna("").astype(str).str.strip().to_numpy()

    # Build both class-signed and all-excitatory deduplicated matrices
    # Textbook larval class signs (documented explicitly in output JSON!)
    sign_vec = np.ones(n, dtype=np.float32)
    for i in range(n):
        ct, an = ctype[i], ann[i].lower()
        if ct == "LN" or ct == "MB-FFN" or "mpn" in an or "apl" in an:
            sign_vec[i] = -1.0
        elif ct == "MBIN":
            sign_vec[i] = 0.0  # DA/OA neuromodulators: muted fast EPSP, act via 3-factor STDP gate!

    keep = src != dst
    s_k, d_k, c_k = src[keep], dst[keep], cnt[keep]
    w_signed = c_k * sign_vec[s_k]

    mat_signed = sp.coo_matrix((w_signed, (d_k, s_k)), shape=(n, n), dtype=np.float32).tocsr()
    mat_signed.sum_duplicates(); mat_signed.sort_indices()
    mat_exc = sp.coo_matrix((c_k, (d_k, s_k)), shape=(n, n), dtype=np.float32).tocsr()
    mat_exc.sum_duplicates(); mat_exc.sort_indices()

    # Exact neuron groups (note: Winding 2023 is the BRAIN connectome; VNC nociceptive/mechano-Ch inputs enter via ascending neurons!)
    groups = {
        "ORN": np.where(ann == "olfactory")[0].astype(np.int64),
        "gust_ext": np.where(ann.astype(str) == "gustatory-external")[0].astype(np.int64),
        "gust_phar": np.where(ann.astype(str) == "gustatory-pharyngeal")[0].astype(np.int64),
        "noci": np.array([i for i in range(n) if "noci" in ann[i].lower() and ctype[i] == "ascending"], dtype=np.int64),
        "noci_2nd": np.array([i for i in range(n) if "noci" in ann[i].lower() and ctype[i] != "ascending"], dtype=np.int64),
        "mechano": np.array([i for i in range(n) if "mechano-ch" in ann[i].lower() and ctype[i] == "ascending"], dtype=np.int64),
        "visual": np.where(ann == "visual")[0].astype(np.int64),
        "PN": np.where(ctype == "PN")[0].astype(np.int64),
        "LN": np.where(ctype == "LN")[0].astype(np.int64),
        "KC": np.where(ctype == "KC")[0].astype(np.int64),
        "MBON": np.where(ctype == "MBON")[0].astype(np.int64),
        "MBIN": np.where(ctype == "MBIN")[0].astype(np.int64),
        "LHN": np.where(ctype == "LHN")[0].astype(np.int64),
        "pre_DN_VNC": np.where(ctype == "pre-DN-VNC")[0].astype(np.int64),
        "DN_VNC": np.where(ctype == "DN-VNC")[0].astype(np.int64),
        "DN_SEZ": np.where(ctype == "DN-SEZ")[0].astype(np.int64),
    }
    etype_counts = pd.Series(etype).value_counts().to_dict()
    return n, mat_signed, mat_exc, groups, sign_vec, etype_counts, int(cnt.sum())


def _bfs_mean_shortest_hop(mat_csr: sp.csr_matrix, src: np.ndarray, dst: np.ndarray) -> float | None:
    adj = mat_csr.T.tocsr()  # pre -> post
    dst_set = set(int(x) for x in dst)
    dists = [-1] * mat_csr.shape[0]
    q = deque()
    for s in src:
        si = int(s)
        if dists[si] == -1:
            dists[si] = 0
            q.append(si)
    while q:
        u = q.popleft()
        du = dists[u]
        if du >= 8:
            continue
        start, end = adj.indptr[u], adj.indptr[u + 1]
        for v in adj.indices[start:end]:
            vi = int(v)
            if dists[vi] == -1:
                dists[vi] = du + 1
                q.append(vi)
    hit = [dists[i] for i in dst_set if dists[i] > 0]
    return round(float(np.mean(hit)), 3) if hit else None


@torch.no_grad()
def _run_stim_suite(
    n: int,
    W_csr: torch.Tensor,
    groups: dict[str, np.ndarray],
    w_syn: float,
    dev: torch.device,
    seed: int,
    arm_defs: list[tuple[str, dict[str, float]]],
    dur_ms: float = 800.0,
) -> dict[str, Any]:
    params = LIFParams(dt=0.1, w_syn=w_syn, f_poi=250.0)
    idx_map: dict[int, int] = {}
    idx_list: list[int] = []
    for _, sp_d in arm_defs:
        for k in sp_d:
            for ix in groups[k]:
                ii = int(ix)
                if ii not in idx_map:
                    idx_map[ii] = len(idx_list)
                    idx_list.append(ii)
    B = len(arm_defs) * N_REPS
    rates = np.zeros((len(idx_list), B), dtype=np.float32)
    for ai, (_, sp_d) in enumerate(arm_defs):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        for k, hz in sp_d.items():
            for ix in groups[k]:
                rates[idx_map[int(ix)], b0:b1] = np.maximum(rates[idx_map[int(ix)], b0:b1], float(hz))

    sim = LIFSimulator(n, B, W_csr, params=params, device=dev, seed=seed)
    pi, pp = sim.configure_poisson_inputs(torch.tensor(idx_list, dtype=torch.int64, device=dev), torch.from_numpy(rates).to(dev), zero_refractory_on_active=True)
    ro_keys = ("ORN", "PN", "LN", "KC", "MBON", "LHN", "pre_DN_VNC", "DN_VNC", "DN_SEZ", "noci_2nd")
    ro_t = {k: torch.from_numpy(groups[k]).to(dev) for k in ro_keys if len(groups[k]) > 0}
    acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro_t}
    kc_ever = torch.zeros((len(groups["KC"]), B), dtype=torch.bool, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    steps = int(round(dur_ms / params.dt))
    st0 = int(round(150.0 / params.dt))
    win_s = (dur_ms - 150.0) * 1e-3
    for s in range(steps):
        spk = sim.step(pi, pp)
        if s >= st0:
            sf = spk.to(torch.float32)
            pop_acc.add_(sf.sum(dim=0))
            for k, t_ix in ro_t.items():
                acc[k].add_(sf.index_select(0, t_ix).mean(dim=0))
            kc_ever |= spk.index_select(0, ro_t["KC"])

    out = {}
    pop_np = (pop_acc / (n * win_s)).cpu().numpy()
    kc_frac_np = kc_ever.to(torch.float32).mean(dim=0).cpu().numpy()
    acc_np = {k: (v / win_s).cpu().numpy() for k, v in acc.items()}
    for ai, (name, sp_d) in enumerate(arm_defs):
        b0, b1 = ai * N_REPS, (ai + 1) * N_REPS
        res = {
            "stim": sp_d,
            "pop_hz": round(float(pop_np[b0:b1].mean()), 3),
            "kc_active_frac": round(float(kc_frac_np[b0:b1].mean()), 4),
        }
        for k in ro_t:
            res[k] = round(float(acc_np[k][b0:b1].mean()), 3)
        out[name] = res
    return out


@torch.no_grad()
def _run_larval_mb_stdp(
    n: int,
    mat_signed: sp.csr_matrix,
    groups: dict[str, np.ndarray],
    w_syn: float,
    dev: torch.device,
) -> dict[str, Any]:
    """Real local 3-factor KC -> MBON STDP on the published larval connectome!
    Strictly @torch.no_grad(), zero backprop, splits real KC -> MBON edges into mutable plastic set.
    """
    kc = groups["KC"]
    mbon = groups["MBON"]
    orn = groups["ORN"]
    # Split ORNs into two non-overlapping odor halves (Odor A vs Odor B) and MBONs into App/Avoid halves
    half_o = len(orn) // 2
    orn_A, orn_B = orn[:half_o], orn[half_o:]
    half_m = len(mbon) // 2
    mbon_app, mbon_av = mbon[:half_m], mbon[half_m:]

    kc_set = set(int(x) for x in kc)
    mb_set = set(int(x) for x in mbon)
    coo = mat_signed.tocoo()
    is_km = np.array([(int(p) in kc_set and int(q) in mb_set and w > 0) for p, q, w in zip(coo.col, coo.row, coo.data)], dtype=bool)
    km_pre = coo.col[is_km].astype(np.int64)
    km_post = coo.row[is_km].astype(np.int64)
    km_w0 = coo.data[is_km].astype(np.float32) * w_syn
    print(f"  [Larva MB] Real KC->MBON plastic edges: {len(km_pre)} (KC={len(kc)}, MBON={len(mbon)}, ORN_A={len(orn_A)}, ORN_B={len(orn_B)})")

    # Static matrix excludes mutable KC->MBON edges
    st_keep = ~is_km
    mat_static = sp.coo_matrix((coo.data[st_keep] * w_syn, (coo.row[st_keep], coo.col[st_keep])), shape=(n, n), dtype=np.float32).tocsr()
    W_static = _scipy_csr_to_torch_csr(mat_static, dev)

    # 3 arms x n_reps=8 = 24 brains in parallel: keyed_stdp | frozen_ctrl | shuffled_ctrl
    n_r = 8
    B = 3 * n_r
    params = LIFParams(dt=0.1, w_syn=w_syn, f_poi=250.0)
    w_eb = torch.from_numpy(km_w0).to(dev).unsqueeze(1).expand(-1, B).clone()
    w0_eb = w_eb.clone()
    w_max = w0_eb * 2.5
    pre_t = torch.from_numpy(km_pre).to(dev)
    post_t = torch.from_numpy(km_post).to(dev)
    is_post_av = torch.from_numpy(np.isin(km_post, mbon_av)).to(dev).unsqueeze(1)
    is_post_app = ~is_post_av

    # Pre-assign deterministic shuffle permutation for shuffled_ctrl lanes [16..24]
    rng = np.random.default_rng(42201)
    shuf_perm = torch.from_numpy(rng.permutation(len(km_pre))).to(dev)

    sim = LIFSimulator(n, B, W_static, params=params, device=dev, seed=42200)
    orn_all = torch.from_numpy(np.concatenate([orn_A, orn_B])).to(dev)
    n_a = len(orn_A)
    app_t = torch.from_numpy(mbon_app).to(dev)
    av_t = torch.from_numpy(mbon_av).to(dev)

    def run_phase(odor: str, da_reward: float, plastic: bool, dur_ms: float = 400.0) -> tuple[np.ndarray, np.ndarray]:
        rates = torch.zeros((len(orn_all), B), dtype=torch.float32, device=dev)
        if odor == "A":
            rates[:n_a, :] = 180.0
        elif odor == "B":
            rates[n_a:, :] = 180.0
        pi, pp = sim.configure_poisson_inputs(orn_all, rates, zero_refractory_on_active=True)
        elig = torch.zeros((len(km_pre), B), dtype=torch.float32, device=dev)
        app_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        av_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        steps = int(round(dur_ms / params.dt))
        st0 = int(round(80.0 / params.dt))
        for s in range(steps):
            # Inject plastic KC->MBON current cleanly using delayed spikes buffer
            del_spk = sim.delay_buf[sim.delay_ptr].to(torch.float32)
            edge_spk = del_spk.index_select(0, pre_t)
            sim.g.index_add_(0, post_t, edge_spk * w_eb)
            spk = sim.step(pi, pp)
            if plastic and da_reward != 0.0:
                elig.mul_(0.996).add_(edge_spk, alpha=0.05)
                # Standard Drosophila MB compartment sign:
                #   Reward (da>0) depresses Avoid KC->MBON & slightly strengthens Approach
                #   Punishment (da<0) depresses Approach KC->MBON & strengthens Avoid
                sign_mat = torch.where(is_post_app, 0.35 * da_reward, -da_reward)
                dw = 0.008 * elig * sign_mat
                # Arm 0 [0..8]: real keyed plasticity
                w_eb[:, :n_r].add_(dw[:, :n_r])
                # Arm 1 [8..16]: frozen_ctrl (zero update!)
                # Arm 2 [16..24]: shuffled_ctrl (break KC-pre identity!)
                w_eb[:, 2 * n_r:].add_(dw[shuf_perm, 2 * n_r:])
                w_eb.clamp_min_(0.0)
                w_eb.copy_(torch.minimum(w_eb, w_max))
            if s >= st0:
                sf = spk.to(torch.float32)
                app_acc.add_(sf.index_select(0, app_t).mean(dim=0))
                av_acc.add_(sf.index_select(0, av_t).mean(dim=0))
        ws = (dur_ms - 80.0) * 1e-3
        return (app_acc / ws).cpu().numpy(), (av_acc / ws).cpu().numpy()

    def score_odor(a_app, a_av, b_app, b_av):
        # Approach preference for Odor A minus Odor B
        return (a_app - a_av) - (b_app - b_av)

    # Pre-train baseline
    p0a_p, p0a_v = run_phase("A", 0.0, False, 350.0)
    p0b_p, p0b_v = run_phase("B", 0.0, False, 350.0)
    base_pref = score_odor(p0a_p, p0a_v, p0b_p, p0b_v)

    # Acquisition (A+, B-) x 2 cycles
    for _ in range(2):
        run_phase("A", +1.0, True, 450.0)
        run_phase("B", -1.0, True, 450.0)
    a1_p, a1_v = run_phase("A", 0.0, False, 400.0)
    b1_p, b1_v = run_phase("B", 0.0, False, 400.0)
    acq_pref = score_odor(a1_p, a1_v, b1_p, b1_v)

    # Neutral wash retention
    run_phase("none", 0.0, False, 800.0)
    r1a_p, r1a_v = run_phase("A", 0.0, False, 400.0)
    r1b_p, r1b_v = run_phase("B", 0.0, False, 400.0)
    ret_pref = score_odor(r1a_p, r1a_v, r1b_p, r1b_v)

    # Reversal (A-, B+) x 3 cycles
    for _ in range(3):
        run_phase("A", -1.0, True, 450.0)
        run_phase("B", +1.0, True, 450.0)
    v1a_p, v1a_v = run_phase("A", 0.0, False, 400.0)
    v1b_p, v1b_v = run_phase("B", 0.0, False, 400.0)
    rev_pref = score_odor(v1a_p, v1a_v, v1b_p, v1b_v)

    dw_pct = float(((w_eb[:, :n_r] - w0_eb[:, :n_r]).abs().mean() / w0_eb[:, :n_r].mean()).item() * 100.0)

    def arm_cmp(vec: np.ndarray, neg: bool = False):
        a = -vec[:n_r] if neg else vec[:n_r]
        f = -vec[n_r:2 * n_r] if neg else vec[n_r:2 * n_r]
        sh = -vec[2 * n_r:] if neg else vec[2 * n_r:]
        wf = welch_or_exact(a.tolist(), f.tolist())
        ws = welch_or_exact(a.tolist(), sh.tolist())
        return {
            "keyed_mean": round(float(vec[:n_r].mean()), 3),
            "frozen_mean": round(float(vec[n_r:2 * n_r].mean()), 3),
            "shuffled_mean": round(float(vec[2 * n_r:].mean()), 3),
            "vs_frozen_p": float(wf["p"]),
            "vs_shuffled_p": float(ws["p"]),
        }

    acq_st = arm_cmp(acq_pref, False)
    ret_st = arm_cmp(ret_pref, False)
    rev_st = arm_cmp(rev_pref, True)  # reversal flips preference negative!
    return {
        "n_plastic_kc_mbon_edges": int(len(km_pre)),
        "mean_abs_dw_pct": round(dw_pct, 3),
        "baseline_pref_hz": round(float(base_pref[:n_r].mean()), 3),
        "acquisition": acq_st,
        "retention_post_wash": ret_st,
        "reversal": rev_st,
        "verdict": {
            "ACQ_PASS": bool(acq_st["keyed_mean"] > acq_st["frozen_mean"] and acq_st["vs_frozen_p"] < 0.05),
            "RET_PASS": bool(ret_st["keyed_mean"] > ret_st["frozen_mean"] and ret_st["vs_frozen_p"] < 0.05),
            "REV_PASS": bool(rev_st["keyed_mean"] < rev_st["frozen_mean"] and rev_st["vs_frozen_p"] < 0.05),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [V4.22] Winding et al. (2023) Whole-Brain Larva Connectome on {dev} ===")
    n, mat_signed, mat_exc, groups, sign_vec, etype_counts, total_syn = _load_larva()
    counts = {k: int(len(v)) for k, v in groups.items()}
    print(f"  Larva: n={n}, dedup_edges={mat_signed.nnz}, total_syn={total_syn}, etypes={etype_counts}")
    print(f"  Groups: {counts}")

    # Fast 6-point w_syn calibration sweep on class-signed larval connectome (non-saturated regime)
    cal_grid = [0.06, 0.10, 0.16, 0.22, 0.275, 0.40, 0.60]
    cal_arms = [("baseline", {}), ("ORN_olfactory_150", {"ORN": 150.0})]
    cal_rows = []
    chosen_w = 0.275
    best_score = -1.0
    for wc in cal_grid:
        Wc = _scipy_csr_to_torch_csr(mat_signed * wc, dev)
        cr = _run_stim_suite(n, Wc, groups, wc, dev, 42209, cal_arms, dur_ms=450.0)
        o = cr["ORN_olfactory_150"]
        row = {
            "w_syn": wc,
            "base_pop_hz": cr["baseline"]["pop_hz"],
            "orn_pop_hz": o["pop_hz"],
            "orn_PN": o["PN"],
            "orn_KC": o["KC"],
            "orn_kc_frac": o["kc_active_frac"],
            "orn_MBON": o["MBON"],
        }
        cal_rows.append(row)
        print(f"  [Cal w_syn={wc:.3f}] pop={o['pop_hz']:6.2f} PN={o['PN']:6.2f} KC={o['KC']:6.2f} (frac={o['kc_active_frac']:.3f}) MBON={o['MBON']:6.2f}")
        if o["pop_hz"] < 25.0 and 0.02 <= o["kc_active_frac"] <= 0.50 and o["PN"] >= 5.0:
            # Prefer healthy active PN + sparse KC (<0.50) without epileptic runaway
            score = o["PN"] - abs(o["kc_active_frac"] - 0.15) * 100.0
            if score > best_score:
                best_score = score
                chosen_w = wc
    if best_score < 0.0:
        # Fallback: pick highest w_syn with pop_hz < 25.0 (or lowest pop_hz)
        under = [r for r in cal_rows if r["orn_pop_hz"] < 25.0 and r["orn_PN"] >= 1.0]
        chosen_w = under[-1]["w_syn"] if under else cal_rows[0]["w_syn"]
    w_syn = float(chosen_w)
    print(f"  -> Selected calibrated non-saturated w_syn = {w_syn:.3f} mV")

    W_signed = _scipy_csr_to_torch_csr(mat_signed * w_syn, dev)
    W_exc = _scipy_csr_to_torch_csr(mat_exc * w_syn, dev)

    arm_defs = [
        ("baseline", {}),
        ("ORN_olfactory_150", {"ORN": 150.0}),
        ("ORN_olfactory_250", {"ORN": 250.0}),
        ("noci_escape_150", {"noci": 150.0}),
        ("mechano_150", {"mechano": 150.0}),
        ("gust_ext_150", {"gust_ext": 150.0}),
        ("visual_150", {"visual": 150.0}),
        ("noci_plus_ORN", {"noci": 150.0, "ORN": 150.0}),
    ]
    res_signed = _run_stim_suite(n, W_signed, groups, w_syn, dev, 42210, arm_defs)
    res_exc = _run_stim_suite(n, W_exc, groups, w_syn, dev, 42210, arm_defs[:4])
    print("  [Class-Signed Larva]:")
    for k, v in res_signed.items():
        print(f"    {k:22s} | PN={v['PN']:5.1f} KC={v['KC']:5.1f} (frac={v['kc_active_frac']:.2f}) MBON={v['MBON']:5.1f} LHN={v['LHN']:5.1f} preDN={v['pre_DN_VNC']:5.1f} DN={v['DN_VNC']:5.1f} pop={v['pop_hz']:.2f}")
    print("  [All-Excitatory Sensitivity]:")
    for k, v in res_exc.items():
        print(f"    {k:22s} | PN={v['PN']:5.1f} KC={v['KC']:5.1f} (frac={v['kc_active_frac']:.2f}) MBON={v['MBON']:5.1f} DN={v['DN_VNC']:5.1f} pop={v['pop_hz']:.2f}")

    mb_stdp = _run_larval_mb_stdp(n, mat_signed, groups, w_syn, dev)
    print("  [Larval MB STDP]:", mb_stdp["verdict"], "acq=", mb_stdp["acquisition"]["keyed_mean"], "ret=", mb_stdp["retention_post_wash"]["keyed_mean"], "rev=", mb_stdp["reversal"]["keyed_mean"])

    # Exact graph stats for 3-connectome developmental comparison
    mean_deg = float(mat_signed.nnz / n)
    kc_pn_ratio = round(float(len(groups["KC"]) / max(1, len(groups["PN"]))), 3)
    orn_to_dn_hop = _bfs_mean_shortest_hop(mat_signed, groups["ORN"], groups["DN_VNC"])
    noci_to_dn_hop = _bfs_mean_shortest_hop(mat_signed, groups["noci"], groups["DN_VNC"])

    comparison = {
        "larva_winding2023": {
            "n_neurons": n, "n_edges_dedup": int(mat_signed.nnz), "total_synapses": total_syn,
            "mean_out_degree": round(mean_deg, 2),
            "n_KC": int(len(groups["KC"])), "n_PN": int(len(groups["PN"])), "KC_per_PN": kc_pn_ratio,
            "ORN_to_DN_VNC_mean_hop": orn_to_dn_hop, "noci_to_DN_VNC_mean_hop": noci_to_dn_hop,
        },
        "adult_female_flywire_v783": {
            "n_neurons": 138639, "n_edges_dedup": 15091983, "n_KC_approx": 5177, "n_PN_approx": 680,
            "KC_per_PN_approx": 7.61, "note": "brain + optic lobes only (no VNC)",
        },
        "adult_male_malecns_v1": {
            "n_neurons_active_minw1": 144743, "note": "full brain + optic lobes + VNC (min_w=1 traced-only)",
        },
        "expansion_factors_larva_to_adult_female": {
            "neurons_x": round(138639 / n, 1),
            "KC_x": round(5177 / max(1, len(groups["KC"])), 1),
        },
    }

    verdict = {
        "OLFACTORY_CASCADE_ACTIVE": bool(res_signed["ORN_olfactory_250"]["PN"] >= 5.0 and res_signed["ORN_olfactory_250"]["KC"] >= 0.5),
        "NOCI_ESCAPE_RECRUITS_DN": bool(res_signed["noci_escape_150"]["DN_VNC"] >= 2.0),
        "INHIBITION_SPARSIFIES_KC_VS_ALL_EXC": bool(res_signed["ORN_olfactory_150"]["kc_active_frac"] <= res_exc["ORN_olfactory_150"]["kc_active_frac"] and res_signed["ORN_olfactory_150"]["pop_hz"] <= res_exc["ORN_olfactory_150"]["pop_hz"]),
        "LARVAL_MB_LEARNING": "PASS" if (mb_stdp["verdict"]["ACQ_PASS"] and mb_stdp["verdict"]["REV_PASS"]) else ("PARTIAL" if mb_stdp["verdict"]["ACQ_PASS"] or mb_stdp["verdict"]["RET_PASS"] else "NO_GO"),
    }
    print("  [V4.22] VERDICT:", verdict)
    save_json_finite({
        "experiment": "exp_v4_22_larva_winding2023_connectome",
        "milestone": "V4.10",
        "dataset": "Winding et al. (2023, Science) L1 larva brain (fly_larva.csv)",
        "nt_sign_note": "Dataset lacks per-neuron NT predictions; class-signed uses documented Drosophila larval class signs (LN/MB-FFN/mPN/APL=-1, MBIN=0 fast EPSP + 3-factor STDP gate, others=+1). Sensitivity check vs all-excitatory included.",
        "w_syn_mv": w_syn,
        "w_syn_calibration_sweep": cal_rows,
        "group_counts": counts,
        "edge_types": etype_counts,
        "class_signed_suite": res_signed,
        "all_excitatory_sensitivity": res_exc,
        "larval_mb_stdp": mb_stdp,
        "three_connectome_comparison": comparison,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
