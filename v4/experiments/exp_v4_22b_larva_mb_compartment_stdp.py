"""Volume 4 Follow-Up (V4.10b): Winding et al. (2023) Larval Compartment-Annotated MB STDP.

Upgrades `exp_v4_22` by replacing the arbitrary `[:24]/[24:]` MBON index split with the
EXACT published Winding et al. (2023) / Eschbach et al. (2020) / Saumweber et al. (2018)
compartment annotations from `data/larva_winding2023/fly_larva.csv/nodes.csv`:
  - `mbon_av`  (medial-lobe pPAM-depressed avoidance MBONs):
      MBON-i1, MBON-j1, MBON-k1, MBON-h1; MBON-h2, MBON-g1, MBON-g2
  - `mbon_app` (vertical-lobe DL1-depressed approach MBONs):
      MBON-a1, MBON-a2, MBON-b1, MBON-b2, MBON-b3, MBON-c1; CN-59,
      MBON-d1, MBON-d2, MBON-d3, MBON-e1, MBON-e2, MBON-f1

Strictly `@torch.no_grad()`, zero backprop, zero per-edge edits (only real local 3-factor
KC -> MBON STDP on the published larval KC->MBON matrix). Tests 3 disjoint 14-ORN odors
(Odor A, Odor B, neutral control Odor C) across `keyed_stdp`, `frozen_ctrl`, and `shuffled_ctrl`
(`n_reps = 16`/arm, `B = 48`). Explicit NT caveat: class-signed larval signs retained.
"""

from __future__ import annotations

import sys
import time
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
OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_22b_larva_mb_compartment_stdp.json"

AV_PREFIXES = ("MBON-i1", "MBON-j1", "MBON-k1", "MBON-h1", "MBON-h2", "MBON-g1", "MBON-g2")
APP_PREFIXES = (
    "MBON-a1", "MBON-a2", "MBON-b1", "MBON-b2", "MBON-b3",
    "MBON-c1", "MBON-d1", "MBON-d2", "MBON-d3", "MBON-e1", "MBON-e2", "MBON-f1",
)
N_REPS = 16


def _load_larva_compartments():
    nd = pd.read_csv(LARVA_DIR / "nodes.csv")
    ed = pd.read_csv(LARVA_DIR / "edges.csv")
    nd.columns = [c.strip().lstrip("# ") for c in nd.columns]
    ed.columns = [c.strip().lstrip("# ") for c in ed.columns]
    n = len(nd)
    src = ed["source"].to_numpy(dtype=np.int32)
    dst = ed["target"].to_numpy(dtype=np.int32)
    cnt = ed["count"].to_numpy(dtype=np.float32)
    ctype = nd["cell_type"].fillna("").astype(str).str.strip().to_numpy()
    ann = nd["annotations"].fillna("").astype(str).str.strip().to_numpy()

    sign_vec = np.ones(n, dtype=np.float32)
    for i in range(n):
        ct, an = ctype[i], ann[i].lower()
        if ct == "LN" or ct == "MB-FFN" or "mpn" in an or "apl" in an:
            sign_vec[i] = -1.0
        elif ct == "MBIN":
            sign_vec[i] = 0.0  # DA/OA act as 3-factor STDP gate, fast EPSP muted

    keep = src != dst
    s_k, d_k, c_k = src[keep], dst[keep], cnt[keep]
    w_signed = c_k * sign_vec[s_k]
    mat_signed = sp.coo_matrix((w_signed, (d_k, s_k)), shape=(n, n), dtype=np.float32).tocsr()
    mat_signed.sum_duplicates()
    mat_signed.sort_indices()

    orn = np.where(ann == "olfactory")[0].astype(np.int64)
    kc = np.where(ctype == "KC")[0].astype(np.int64)
    mbon = np.where(ctype == "MBON")[0].astype(np.int64)

    mbon_av = np.array([int(i) for i in mbon if any(p in ann[i] for p in AV_PREFIXES)], dtype=np.int64)
    mbon_app = np.array([int(i) for i in mbon if any(p in ann[i] for p in APP_PREFIXES)], dtype=np.int64)
    overlap = set(mbon_av.tolist()) & set(mbon_app.tolist())
    assert not overlap, f"MBON compartment overlap: {overlap}"
    other_mbon = [ann[i] for i in mbon if i not in set(mbon_av.tolist()) | set(mbon_app.tolist())]

    # 3 disjoint 14-ORN subsets (interleaved for L/R bilateral symmetry across A, B, C)
    orn_sorted = orn[np.argsort(orn)]
    orn_A = orn_sorted[0::3][:14]
    orn_B = orn_sorted[1::3][:14]
    orn_C = orn_sorted[2::3][:14]

    meta = {
        "n_neurons": n,
        "n_orn_total": int(len(orn)),
        "orn_A_n": int(len(orn_A)),
        "orn_B_n": int(len(orn_B)),
        "orn_C_n": int(len(orn_C)),
        "n_kc": int(len(kc)),
        "n_mbon_total": int(len(mbon)),
        "n_mbon_av": int(len(mbon_av)),
        "n_mbon_app": int(len(mbon_app)),
        "mbon_av_labels": sorted(set(ann[i] for i in mbon_av)),
        "mbon_app_labels": sorted(set(ann[i] for i in mbon_app)),
        "mbon_unassigned_other": sorted(set(other_mbon)),
    }
    return n, mat_signed, kc, mbon, mbon_app, mbon_av, orn_A, orn_B, orn_C, meta


@torch.no_grad()
def _calibrate_regime(
    n: int,
    mat_signed: sp.csr_matrix,
    kc: np.ndarray,
    mbon_all: np.ndarray,
    orn_A: np.ndarray,
    orn_B: np.ndarray,
    dev: torch.device,
) -> tuple[float, float, list[dict[str, Any]]]:
    grid = [
        (0.40, 220.0),
        (0.40, 260.0),
        (0.44, 220.0),
        (0.44, 260.0),
        (0.48, 220.0),
        (0.48, 260.0),
    ]
    kc_t = torch.from_numpy(kc).to(dev)
    mb_t = torch.from_numpy(mbon_all).to(dev)
    orn_t = torch.from_numpy(np.concatenate([orn_A, orn_B])).to(dev)
    n_a = len(orn_A)
    rows: list[dict[str, Any]] = []
    chosen = (0.44, 260.0)
    best_score = -1e9

    for ws, hz in grid:
        W = _scipy_csr_to_torch_csr(mat_signed * ws, dev)
        B = 8  # 4 reps Odor A, 4 reps Odor B
        params = LIFParams(dt=0.1, w_syn=ws, f_poi=250.0)
        sim = LIFSimulator(n, B, W, params=params, device=dev, seed=42250)
        rates = torch.zeros((len(orn_t), B), dtype=torch.float32, device=dev)
        rates[:n_a, :4] = hz
        rates[n_a:, 4:] = hz
        pi, pp = sim.configure_poisson_inputs(orn_t, rates, zero_refractory_on_active=True)
        pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        mb_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        kc_ever = torch.zeros((len(kc), B), dtype=torch.bool, device=dev)
        steps = 4500  # 450 ms
        st0 = 1000
        for s in range(steps):
            spk = sim.step(pi, pp)
            if s >= st0:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.sum(dim=0))
                mb_acc.add_(sf.index_select(0, mb_t).mean(dim=0))
                kc_ever |= spk.index_select(0, kc_t)
        win_s = 0.35
        pop_hz = float((pop_acc / (n * win_s)).mean().item())
        mb_hz = float((mb_acc / win_s).mean().item())
        kc_frac = float(kc_ever.to(torch.float32).mean(dim=0).mean().item())
        row = {
            "w_syn": ws, "orn_hz": hz,
            "pop_hz": round(pop_hz, 3),
            "kc_active_frac": round(kc_frac, 4),
            "mbon_hz": round(mb_hz, 3),
        }
        rows.append(row)
        print(f"  [Cal w={ws:.2f} hz={hz:.0f}] pop={pop_hz:5.2f} kc_frac={kc_frac:.3f} MBON={mb_hz:5.2f}", flush=True)
        if pop_hz < 18.0 and 0.05 <= kc_frac <= 0.45 and mb_hz >= 1.5:
            score = mb_hz - abs(kc_frac - 0.22) * 20.0 - max(0.0, pop_hz - 10.0) * 1.5
            if score > best_score:
                best_score = score
                chosen = (ws, hz)

    if best_score < -1e8:
        # Fallback: non-saturated with highest MBON firing
        safe = [r for r in rows if r["pop_hz"] < 22.0]
        if safe:
            pick = max(safe, key=lambda r: r["mbon_hz"])
            chosen = (pick["w_syn"], pick["orn_hz"])
        else:
            chosen = (0.40, 220.0)
    print(f"  -> Chosen sparse-KC operating point: w_syn={chosen[0]:.2f} mV, orn_hz={chosen[1]:.0f} Hz", flush=True)
    return chosen[0], chosen[1], rows


@torch.no_grad()
def _run_stdp_experiment(
    n: int,
    mat_signed: sp.csr_matrix,
    kc: np.ndarray,
    mbon_app: np.ndarray,
    mbon_av: np.ndarray,
    orn_A: np.ndarray,
    orn_B: np.ndarray,
    orn_C: np.ndarray,
    w_syn: float,
    orn_hz: float,
    dev: torch.device,
) -> dict[str, Any]:
    kc_set = set(int(x) for x in kc)
    mb_target_set = set(int(x) for x in mbon_app) | set(int(x) for x in mbon_av)
    coo = mat_signed.tocoo()
    is_km = np.array(
        [(int(p) in kc_set and int(q) in mb_target_set and w > 0) for p, q, w in zip(coo.col, coo.row, coo.data)],
        dtype=bool,
    )
    km_pre = coo.col[is_km].astype(np.int64)
    km_post = coo.row[is_km].astype(np.int64)
    km_w0 = coo.data[is_km].astype(np.float32) * w_syn
    print(f"  [Larva MB] Plastic KC->compartment MBON edges: {len(km_pre)} (app={len(mbon_app)}, av={len(mbon_av)})", flush=True)

    st_keep = ~is_km
    mat_static = sp.coo_matrix(
        (coo.data[st_keep] * w_syn, (coo.row[st_keep], coo.col[st_keep])),
        shape=(n, n),
        dtype=np.float32,
    ).tocsr()
    W_static = _scipy_csr_to_torch_csr(mat_static, dev)

    B = 3 * N_REPS  # 0..16 keyed | 16..32 frozen | 32..48 shuffled
    params = LIFParams(dt=0.1, w_syn=w_syn, f_poi=250.0)
    w_eb = torch.from_numpy(km_w0).to(dev).unsqueeze(1).expand(-1, B).clone()
    w0_eb = w_eb.clone()
    w_max = w0_eb * 2.5
    pre_t = torch.from_numpy(km_pre).to(dev)
    post_t = torch.from_numpy(km_post).to(dev)
    is_post_app = torch.from_numpy(np.isin(km_post, mbon_app)).to(dev).unsqueeze(1)

    rng = np.random.default_rng(42251)
    shuf_perm = torch.from_numpy(rng.permutation(len(km_pre))).to(dev)

    sim = LIFSimulator(n, B, W_static, params=params, device=dev, seed=42250)
    orn_all = torch.from_numpy(np.concatenate([orn_A, orn_B, orn_C])).to(dev)
    n_a, n_b = len(orn_A), len(orn_B)
    app_t = torch.from_numpy(mbon_app).to(dev)
    av_t = torch.from_numpy(mbon_av).to(dev)

    def run_phase(odor: str, da_reward: float, plastic: bool, dur_ms: float = 400.0) -> tuple[np.ndarray, np.ndarray]:
        rates = torch.zeros((len(orn_all), B), dtype=torch.float32, device=dev)
        if odor == "A":
            rates[:n_a, :] = orn_hz
        elif odor == "B":
            rates[n_a:n_a + n_b, :] = orn_hz
        elif odor == "C":
            rates[n_a + n_b:, :] = orn_hz
        pi, pp = sim.configure_poisson_inputs(orn_all, rates, zero_refractory_on_active=True)
        elig = torch.zeros((len(km_pre), B), dtype=torch.float32, device=dev)
        app_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        av_acc = torch.zeros(B, dtype=torch.float32, device=dev)
        steps = int(round(dur_ms / params.dt))
        st0 = int(round(80.0 / params.dt))
        for s in range(steps):
            del_spk = sim.delay_buf[sim.delay_ptr].to(torch.float32)
            edge_spk = del_spk.index_select(0, pre_t)
            sim.g.index_add_(0, post_t, edge_spk * w_eb)
            spk = sim.step(pi, pp)
            if plastic and da_reward != 0.0:
                elig.mul_(0.996).add_(edge_spk, alpha=0.05)
                # Eschbach/Saumweber sign convention:
                #   Reward (da>0, pPAM): depresses avoidance MBONs (-), mildly strengthens approach (+)
                #   Punishment (da<0, DL1): depresses approach MBONs (-), mildly strengthens avoidance (+)
                sign_mat = torch.where(is_post_app, 0.40 * da_reward, -da_reward)
                dw = 0.015 * elig * sign_mat
                w_eb[:, :N_REPS].add_(dw[:, :N_REPS])
                # frozen_ctrl [N_REPS:2*N_REPS]: zero change
                w_eb[:, 2 * N_REPS:].add_(dw[shuf_perm, 2 * N_REPS:])
                w_eb.clamp_min_(0.0)
                w_eb.copy_(torch.minimum(w_eb, w_max))
            if s >= st0:
                sf = spk.to(torch.float32)
                app_acc.add_(sf.index_select(0, app_t).mean(dim=0))
                av_acc.add_(sf.index_select(0, av_t).mean(dim=0))
        ws = (dur_ms - 80.0) * 1e-3
        return (app_acc / ws).cpu().numpy(), (av_acc / ws).cpu().numpy()

    def probe_all(dur_ms: float = 400.0) -> dict[str, np.ndarray]:
        a_p, a_v = run_phase("A", 0.0, False, dur_ms)
        b_p, b_v = run_phase("B", 0.0, False, dur_ms)
        c_p, c_v = run_phase("C", 0.0, False, dur_ms)
        return {
            "val_A": a_p - a_v,
            "val_B": b_p - b_v,
            "val_C": c_p - c_v,
            "pref_AB": (a_p - a_v) - (b_p - b_v),
            "app_A": a_p, "av_A": a_v, "app_B": b_p, "av_B": b_v,
        }

    p0 = probe_all(350.0)
    # Acquisition (A+, B-) x 3 cycles
    for _ in range(3):
        run_phase("A", +1.0, True, 450.0)
        run_phase("B", -1.0, True, 450.0)
    p1 = probe_all(400.0)
    dw_acq_pct = float(((w_eb[:, :N_REPS] - w0_eb[:, :N_REPS]).abs().mean() / w0_eb[:, :N_REPS].mean()).item() * 100.0)

    # Neutral wash retention
    run_phase("none", 0.0, False, 800.0)
    p2 = probe_all(400.0)
    dw_ret_pct = float(((w_eb[:, :N_REPS] - w0_eb[:, :N_REPS]).abs().mean() / w0_eb[:, :N_REPS].mean()).item() * 100.0)

    # Cue reversal (A-, B+) x 4 cycles
    for _ in range(4):
        run_phase("A", -1.0, True, 450.0)
        run_phase("B", +1.0, True, 450.0)
    p3 = probe_all(400.0)
    dw_rev_pct = float(((w_eb[:, :N_REPS] - w0_eb[:, :N_REPS]).abs().mean() / w0_eb[:, :N_REPS].mean()).item() * 100.0)

    def arm_stats(vec: np.ndarray, expect_pos: bool = True) -> dict[str, Any]:
        k = vec[:N_REPS]
        f = vec[N_REPS:2 * N_REPS]
        sh = vec[2 * N_REPS:]
        wf = welch_or_exact(k.tolist() if expect_pos else (-k).tolist(), f.tolist() if expect_pos else (-f).tolist())
        ws = welch_or_exact(k.tolist() if expect_pos else (-k).tolist(), sh.tolist() if expect_pos else (-sh).tolist())
        return {
            "keyed_mean": round(float(k.mean()), 4),
            "keyed_sd": round(float(k.std(ddof=1)), 4),
            "frozen_mean": round(float(f.mean()), 4),
            "shuffled_mean": round(float(sh.mean()), 4),
            "vs_frozen_diff": round(float(k.mean() - f.mean()), 4),
            "vs_frozen_p": float(wf["p"]),
            "vs_frozen_d": round(float(wf["d"]), 4),
            "vs_shuffled_diff": round(float(k.mean() - sh.mean()), 4),
            "vs_shuffled_p": float(ws["p"]),
            "vs_shuffled_d": round(float(ws["d"]), 4),
        }

    acq_d = p1["pref_AB"] - p0["pref_AB"]
    ret_d = p2["pref_AB"] - p0["pref_AB"]
    rev_d = p3["pref_AB"] - p1["pref_AB"]  # shift from acq toward B>A (expect negative!)
    rev_abs = p3["pref_AB"] - p0["pref_AB"]
    c_drift = p2["val_C"] - p0["val_C"]

    acq_st = arm_stats(acq_d, True)
    ret_st = arm_stats(ret_d, True)
    rev_st = arm_stats(rev_d, False)
    rev_abs_st = arm_stats(rev_abs, False)
    cd_st = arm_stats(c_drift, True)

    print(
        f"  [Baseline] pref_AB={p0['pref_AB'][:N_REPS].mean():+.3f} "
        f"(appA={p0['app_A'][:N_REPS].mean():.2f}, avA={p0['av_A'][:N_REPS].mean():.2f}, "
        f"appB={p0['app_B'][:N_REPS].mean():.2f}, avB={p0['av_B'][:N_REPS].mean():.2f})",
        flush=True,
    )
    print(f"  [Acq  d(pref)] keyed={acq_st['keyed_mean']:+.3f} froz={acq_st['frozen_mean']:+.3f} (p={acq_st['vs_frozen_p']:.3e}, d={acq_st['vs_frozen_d']:+.2f}) shuf={acq_st['shuffled_mean']:+.3f} (p={acq_st['vs_shuffled_p']:.3e})", flush=True)
    print(f"  [Ret  d(pref)] keyed={ret_st['keyed_mean']:+.3f} froz={ret_st['frozen_mean']:+.3f} (p={ret_st['vs_frozen_p']:.3e}, d={ret_st['vs_frozen_d']:+.2f}) shuf={ret_st['shuffled_mean']:+.3f} (p={ret_st['vs_shuffled_p']:.3e})", flush=True)
    print(f"  [Rev d(p3-p1)] keyed={rev_st['keyed_mean']:+.3f} froz={rev_st['frozen_mean']:+.3f} (p={rev_st['vs_frozen_p']:.3e}, d={rev_st['vs_frozen_d']:+.2f}) shuf={rev_st['shuffled_mean']:+.3f} (p={rev_st['vs_shuffled_p']:.3e})", flush=True)
    print(f"  [Rev d(p3-p0)] keyed={rev_abs_st['keyed_mean']:+.3f} | dw_pct acq={dw_acq_pct:.2f}% ret={dw_ret_pct:.2f}% rev={dw_rev_pct:.2f}% | C_drift={cd_st['keyed_mean']:+.3f}", flush=True)

    acq_pass = bool(acq_st["keyed_mean"] > acq_st["frozen_mean"] and acq_st["vs_frozen_p"] < 0.05 and acq_st["vs_shuffled_p"] < 0.05)
    ret_pass = bool(ret_st["keyed_mean"] > ret_st["frozen_mean"] and ret_st["vs_frozen_p"] < 0.05 and ret_st["vs_shuffled_p"] < 0.05)
    rev_pass = bool(rev_st["keyed_mean"] < rev_st["frozen_mean"] and rev_st["vs_frozen_p"] < 0.05 and rev_st["vs_shuffled_p"] < 0.05)

    return {
        "n_plastic_edges": int(len(km_pre)),
        "dw_abs_pct": {"acq": round(dw_acq_pct, 3), "ret_post_wash": round(dw_ret_pct, 3), "rev": round(dw_rev_pct, 3)},
        "baseline_rates_hz": {
            "app_A": round(float(p0["app_A"][:N_REPS].mean()), 3),
            "av_A": round(float(p0["av_A"][:N_REPS].mean()), 3),
            "app_B": round(float(p0["app_B"][:N_REPS].mean()), 3),
            "av_B": round(float(p0["av_B"][:N_REPS].mean()), 3),
            "pref_AB": round(float(p0["pref_AB"][:N_REPS].mean()), 3),
        },
        "acquisition_delta_vs_base": acq_st,
        "retention_post_wash_delta_vs_base": ret_st,
        "reversal_delta_vs_acq": rev_st,
        "reversal_delta_vs_base": rev_abs_st,
        "odor_C_specificity_drift": cd_st,
        "verdict": {
            "ACQ_PASS_BOTH_CTRL": acq_pass,
            "RET_PASS_BOTH_CTRL": ret_pass,
            "REV_PASS_BOTH_CTRL": rev_pass,
            "ZERO_WASH_DRIFT": bool(abs(dw_ret_pct - dw_acq_pct) < 1e-4),
            "OVERALL": "PASS" if (acq_pass and ret_pass and rev_pass) else ("PARTIAL" if (acq_pass or ret_pass or rev_pass) else "NO_GO"),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [V4.22b V4.10b] Larval Winding 2023 Compartment-Annotated MB STDP on {dev} ===", flush=True)
    n, mat_signed, kc, mbon_all, mbon_app, mbon_av, orn_A, orn_B, orn_C, meta = _load_larva_compartments()
    print(f"  Compartments: app={meta['n_mbon_app']} av={meta['n_mbon_av']} other={meta['mbon_unassigned_other']}", flush=True)

    w_syn, orn_hz, cal_rows = _calibrate_regime(n, mat_signed, kc, mbon_all, orn_A, orn_B, dev)
    stdp = _run_stdp_experiment(n, mat_signed, kc, mbon_app, mbon_av, orn_A, orn_B, orn_C, w_syn, orn_hz, dev)

    out = {
        "experiment": "exp_v4_22b_larva_mb_compartment_stdp",
        "milestone": "V4.10b",
        "dataset": "Winding et al. (2023, Science) L1 larva brain (fly_larva.csv)",
        "nt_sign_note": "Dataset lacks per-neuron NT predictions; class-signed larval signs retained (LN/MB-FFN/mPN/APL=-1, MBIN=0 fast EPSP + 3-factor STDP gate, others=+1).",
        "compartment_source": "Winding et al. (2023) nodes.csv annotations mapped via Eschbach et al. (2020) / Saumweber et al. (2018) medial-lobe pPAM (av) vs vertical-lobe DL1 (app) MBON compartments.",
        "meta": meta,
        "calibration_grid": cal_rows,
        "chosen_w_syn_mv": w_syn,
        "chosen_orn_hz": orn_hz,
        "n_reps_per_arm": N_REPS,
        "stdp_results": stdp,
        "verdict": stdp["verdict"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V4.22b] VERDICT={stdp['verdict']} | saved {OUT_JSON} in {out['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
