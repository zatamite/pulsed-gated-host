"""Moonshot 10B (G_10B): Self-Taught Visual Landmark Compass on FlyWire v783.

Pure PyTorch CUDA sparse LIF (@torch.no_grad(), zero backpropagation, B=32, N=8/arm).
Isolates ONLY the 3,066 real GABAergic ER2+ER4d+ER4m -> EPG synapses via split_connectome().
Uses ExR2-gated (4 DA neurons) local anti-Hebbian inhibitory plasticity with per-ER L1 budget:
  - Active ER x active EPG (target wedge) -> depresses inhibition toward 0.05 * |w_init|
  - Active ER x quiet EPG (off-target)     -> potentiates inhibition toward 3.0 * |w_init|

Continual 2-Landmark Protocol:
  1. Train A (1000 ms): Landmark A (TuBu08 + TuBu01a/b) + EPG teacher @ col 2 (+90°) + ExR2
  2. Train B (1000 ms): Landmark B (TuBu09/10)          + EPG teacher @ col 6 (-90°) + ExR2
  3. Recall A (1000 ms, eta=0): Uniform tonic_g on EPG (NO directional cue!) + Landmark A + FC2 col 0
  4. Recall B (1000 ms, eta=0): Uniform tonic_g on EPG (NO directional cue!) + Landmark B + FC2 col 0

4 Arms (B=32 simultaneous): Frozen | Trained_2Landmark | No_ExR2_Gate | Shuffled_EPG_Target
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version, split_connectome
from src.neurons import LIFParams, LIFSimulator

DATA_DIR = REPO_ROOT / "data" / "flywire"
DEFAULT_ATLAS = REPO_ROOT / "results" / "arc3" / "cx_column_atlas_v783.json"
DEFAULT_J11 = REPO_ROOT / "results" / "arc3" / "mac_job11ab_summary.json"
DEFAULT_OUT = REPO_ROOT / "results" / "arc3" / "exp_m10b_visual_compass_learning.json"
ARMS = ["Frozen", "Trained_2Landmark", "No_ExR2_Gate", "Shuffled_EPG_Target"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Moonshot 10B: ExR2-Gated ER->EPG Visual Landmark Compass")
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--job11", type=Path, default=DEFAULT_J11)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--train-ms", type=float, default=1000.0)
    ap.add_argument("--recall-ms", type=float, default=1000.0)
    ap.add_argument("--tubu-hz", type=float, default=160.0)
    ap.add_argument("--lm-a-hz", type=float, default=280.0)
    ap.add_argument("--landmark-mode", type=str, default="er4d_vs_er2", choices=["er4d_vs_er2", "shared_er4m"])
    ap.add_argument("--pre-thresh-hz", type=float, default=5.0)
    ap.add_argument("--epg-teach-hz", type=float, default=140.0)
    ap.add_argument("--exr2-hz", type=float, default=150.0)
    ap.add_argument("--epg-tonic-g", type=float, default=0.55)
    ap.add_argument("--fc2-probe-hz", type=float, default=100.0)
    ap.add_argument("--eta", type=float, default=0.015)
    ap.add_argument("--mag-low", type=float, default=0.05)
    ap.add_argument("--mag-high", type=float, default=3.0)
    ap.add_argument("--n-per-arm", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _cos_bump(col: int, center_deg: float, peak_hz: float, base_hz: float = 2.0) -> float:
    rad = math.radians(col * 45.0 - center_deg)
    return float(base_hz + (peak_hz - base_hz) * ((0.5 * (1.0 + math.cos(rad))) ** 2))


def _wrap_err_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return float(d)


def _decode_col_rates(hz_nb: np.ndarray, col_map: dict[int, list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B = hz_nb.shape[1]
    rc = np.zeros((8, B), dtype=np.float64)
    for c in range(8):
        idxs = col_map.get(c, [])
        if idxs:
            rc[c] = hz_nb[idxs].mean(axis=0)
    th = np.radians(np.arange(8) * 45.0)[:, None]
    s = (rc * np.sin(th)).sum(axis=0)
    co = (rc * np.cos(th)).sum(axis=0)
    ang = np.degrees(np.arctan2(s, co))
    R = np.hypot(s, co) / (rc.sum(axis=0) + 1e-12)
    return ang, R, rc.mean(axis=0)


def _circ_mean_deg(angles_deg: np.ndarray) -> float:
    rad = np.radians(angles_deg)
    return float(math.degrees(math.atan2(float(np.sin(rad).mean()), float(np.cos(rad).mean()))))


def _welch_p(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return 1.0
    if a.var(ddof=1) < 1e-18 and b.var(ddof=1) < 1e-18:
        return 1.0 if abs(a.mean() - b.mean()) < 1e-12 else 0.0
    return float(sp_stats.ttest_ind(a, b, equal_var=False).pvalue)


def _er_l1_normalize(mag: torch.Tensor, pre_grp: torch.Tensor, er_budgets: torch.Tensor, n_er: int, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    mag = mag.clamp(min=lo, max=hi)
    B = mag.shape[1]
    sums = torch.zeros((n_er, B), dtype=mag.dtype, device=mag.device)
    sums.scatter_add_(0, pre_grp.unsqueeze(1).expand(-1, B), mag)
    scale = (er_budgets / sums.clamp(min=1e-9)).index_select(0, pre_grp)
    return (mag * scale).clamp(min=lo, max=hi)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    va = atlas.get("v783_atlas", atlas)
    j11 = json.loads(args.job11.read_text(encoding="utf-8"))
    v11a = j11["v783_11a"]

    tubu = v11a["tubu_by_subtype_side"]
    if args.landmark_mode == "er4d_vs_er2":
        lm_a = tubu["TuBu08"]["L"] + tubu["TuBu08"]["R"]
        lm_a_hz = args.lm_a_hz
    else:
        lm_a = tubu["TuBu08"]["L"] + tubu["TuBu08"]["R"] + tubu["TuBu01a"]["L"] + tubu["TuBu01a"]["R"] + tubu["TuBu01b"]["L"] + tubu["TuBu01b"]["R"]
        lm_a_hz = args.tubu_hz
    lm_b = tubu["TuBu09,TuBu10"]["L"] + tubu["TuBu09,TuBu10"]["R"]
    lm_b_hz = args.tubu_hz
    er_all = sorted(set(v11a["er2"]["L"] + v11a["er2"]["R"] + v11a["er4d"]["L"] + v11a["er4d"]["R"] + v11a["er4m"]["L"] + v11a["er4m"]["R"]))
    exr2 = v11a["exr2"]["L"] + v11a["exr2"]["R"]

    epg_cols = {int(k): [int(i) for i in v] for k, v in va["epg_cols"].items()}
    all_epg = sorted(set(i for v in epg_cols.values() for i in v))
    fc2_cols = {int(k): [int(i) for i in v] for k, v in va["fc2_cols"].items()}
    dna02_l = int(va.get("dna02_l", 92992))
    dna02_r = int(va.get("dna02_r", 904))

    conn = load_flywire_version(DATA_DIR, version="783", w_syn=args.w_syn, device=args.device, zero_out_pre_indices=None, repair_al_nt_signs=True)
    N = conn.n_neurons
    n_arm = args.n_per_arm
    B = n_arm * len(ARMS)

    er_mask = np.zeros(N, dtype=bool); er_mask[er_all] = True
    epg_mask = np.zeros(N, dtype=bool); epg_mask[all_epg] = True
    plastic_mask = er_mask[conn.csr_pre] & epg_mask[conn.csr_post]
    n_edges = int(plastic_mask.sum())

    W_fix, pe = split_connectome(conn, plastic_mask, batch_size=B, device=args.device)
    del conn.W_csr
    torch.cuda.empty_cache()

    # Check sign: ER -> EPG is inhibitory GABA (-1)
    assert float(pe.w_init.max().item()) <= 0.0, f"Expected all inhibitory ER->EPG edges, got max={pe.w_init.max().item()}"
    mag_init = (-pe.w_init).unsqueeze(1).expand(-1, B).clone()
    lo = (args.mag_low * (-pe.w_init)).unsqueeze(1)
    hi = (args.mag_high * (-pe.w_init)).unsqueeze(1)

    # Map each plastic edge's presynaptic ER neuron to [0..n_er-1] for L1 budget norm
    uniq_er = sorted(set(int(x) for x in pe.pre_idx.cpu().numpy().tolist()))
    er_to_grp = {idx: g for g, idx in enumerate(uniq_er)}
    pre_grp = torch.tensor([er_to_grp[int(x)] for x in pe.pre_idx.cpu().numpy()], dtype=torch.int64, device=args.device)
    n_er = len(uniq_er)
    er_budgets = torch.zeros((n_er, B), dtype=torch.float32, device=args.device)
    er_budgets.scatter_add_(0, pre_grp.unsqueeze(1).expand(-1, B), mag_init)

    # Arm masks
    eta_vec = torch.zeros(B, dtype=torch.float32, device=args.device)
    eta_vec[n_arm:4 * n_arm] = args.eta  # Frozen stays 0
    exr2_on = torch.zeros(B, dtype=torch.float32, device=args.device)
    exr2_on[0:2 * n_arm] = args.exr2_hz
    exr2_on[3 * n_arm:4 * n_arm] = args.exr2_hz  # No_ExR2_Gate stays 0

    params = LIFParams(dt=0.1, w_syn=args.w_syn, t_delay=args.t_delay)
    sim = LIFSimulator(N, B, W_fix, params=params, plastic_edges=pe, device=args.device, seed=args.seed)
    epg_t = torch.tensor(all_epg, dtype=torch.int64, device=args.device)
    er_t = torch.tensor(er_all, dtype=torch.int64, device=args.device)
    exr2_t = torch.tensor(exr2, dtype=torch.int64, device=args.device)

    # Map EPG index -> column 0..7 for centering per fly during training
    epg_col_map = {idx: c for c, idxs in epg_cols.items() for idx in idxs}
    post_col = torch.tensor([epg_col_map[int(v)] for v in pe.post_idx.cpu().numpy()], dtype=torch.int64, device=args.device)

    # Shuffled EPG teacher column permutation per fly in Arm 3
    rng = np.random.default_rng(args.seed + 7)
    shuf_perms = [rng.permutation(8).tolist() for _ in range(n_arm)]

    def make_train_inputs(lm_idx: list[int], lm_hz: float, target_col: int) -> tuple[torch.Tensor, torch.Tensor]:
        p_mat = torch.zeros((N, B), dtype=torch.float32, device=args.device)
        target_deg = target_col * 45.0
        for i in lm_idx:
            p_mat[i, :] = lm_hz
        for i in exr2:
            p_mat[i, :] = exr2_on
        # Real atlas teacher bump for arms 0,1,2
        for c in range(8):
            r = _cos_bump(c, target_deg, args.epg_teach_hz, base_hz=0.0)
            for idx in epg_cols[c]:
                p_mat[idx, 0:3 * n_arm] = r
        # Shuffled EPG teacher bump for arm 3
        for k, perm in enumerate(shuf_perms):
            b = 3 * n_arm + k
            for c in range(8):
                r = _cos_bump(perm[c], target_deg, args.epg_teach_hz, base_hz=0.0)
                for idx in epg_cols[c]:
                    p_mat[idx, b] = r
        act = (p_mat.max(dim=1).values > 0).nonzero(as_tuple=False).squeeze(1)
        return act, p_mat[act].contiguous()

    def make_recall_inputs(lm_idx: list[int], lm_hz: float) -> tuple[torch.Tensor, torch.Tensor]:
        p_mat = torch.zeros((N, B), dtype=torch.float32, device=args.device)
        for i in lm_idx:
            p_mat[i, :] = lm_hz
        # Fixed FC2 col 0 goal probe (downstream DNa02 readout)
        for c in range(8):
            fr = _cos_bump(c, 0.0, args.fc2_probe_hz, base_hz=2.0)
            for idx in fc2_cols.get(c, []):
                p_mat[idx, :] = fr
        act = (p_mat.max(dim=1).values > 0).nonzero(as_tuple=False).squeeze(1)
        return act, p_mat[act].contiguous()

    alpha = params.dt / 50.0  # 50 ms trace
    update_every = 100  # every 10 ms

    def run_train_phase(lm_idx: list[int], lm_hz: float, target_col: int, seed_off: int) -> None:
        sim.rng.manual_seed(args.seed + seed_off)
        sim.reset_state()
        act, r_kb = make_train_inputs(lm_idx, lm_hz, target_col)
        pi, pp = sim.configure_poisson_inputs(act, r_kb, zero_refractory_on_active=True)
        r_er = torch.zeros((len(er_all), B), dtype=torch.float32, device=args.device)
        r_epg = torch.zeros((len(all_epg), B), dtype=torch.float32, device=args.device)
        r_da = torch.zeros(B, dtype=torch.float32, device=args.device)
        er_pos = {idx: p for p, idx in enumerate(er_all)}
        epg_pos = {idx: p for p, idx in enumerate(all_epg)}
        pe_pre_pos = torch.tensor([er_pos[int(u)] for u in pe.pre_idx.cpu().numpy()], dtype=torch.int64, device=args.device)
        pe_post_pos = torch.tensor([epg_pos[int(v)] for v in pe.post_idx.cpu().numpy()], dtype=torch.int64, device=args.device)
        n_steps = int(round(args.train_ms / params.dt))
        inv_dt_s = 1000.0 / params.dt
        for s in range(n_steps):
            spk = sim.step(pi, pp)
            r_er.mul_(1.0 - alpha).add_(spk.index_select(0, er_t).float(), alpha=alpha * inv_dt_s)
            r_epg.mul_(1.0 - alpha).add_(spk.index_select(0, epg_t).float(), alpha=alpha * inv_dt_s)
            r_da.mul_(1.0 - alpha).add_(spk.index_select(0, exr2_t).float().mean(dim=0), alpha=alpha * inv_dt_s)
            if (s + 1) % update_every == 0:
                da_gate = (r_da / 100.0).clamp(0.0, 1.5)  # 0 when ExR2 silent!
                er_exc = (r_er.index_select(0, pe_pre_pos) - args.pre_thresh_hz).clamp(min=0.0)
                pre_n = er_exc / (15.0 + er_exc)
                epg_mean = r_epg.mean(dim=0, keepdim=True).clamp(min=1.0)
                post_c = (r_epg.index_select(0, pe_post_pos) - epg_mean) / (epg_mean + 20.0)
                mag = -pe.weights
                # Anti-Hebbian inhibitory: active ER x active EPG depresses |w|; active ER x quiet EPG potentiates |w|
                mag = mag - (eta_vec * da_gate).unsqueeze(0) * pre_n * post_c * (-pe.w_init).unsqueeze(1) * 5.0
                mag = _er_l1_normalize(mag, pre_grp, er_budgets, n_er, lo, hi)
                pe.weights.copy_(-mag)

    def run_recall_phase(lm_idx: list[int], lm_hz: float, target_deg: float, seed_off: int) -> dict[str, Any]:
        sim.rng.manual_seed(args.seed + seed_off)
        sim.reset_state()
        act, r_kb = make_recall_inputs(lm_idx, lm_hz)
        pi, pp = sim.configure_poisson_inputs(act, r_kb, zero_refractory_on_active=True)
        n_steps = int(round(args.recall_ms / params.dt))
        sc = torch.zeros((N, B), dtype=torch.int32, device=args.device)
        for _ in range(n_steps):
            sim.g[epg_t, :] += args.epg_tonic_g
            spk = sim.step(pi, pp)
            sc.add_(spk.int())
        hz = sc.float().cpu().numpy() / (args.recall_ms / 1000.0)
        ang, R, m_epg = _decode_col_rates(hz, epg_cols)
        d2 = hz[dna02_l] - hz[dna02_r]
        out: dict[str, Any] = {}
        for ai, arm in enumerate(ARMS):
            sl = slice(ai * n_arm, (ai + 1) * n_arm)
            angs = ang[sl]
            Rs = R[sl]
            cos_al = np.cos(np.radians(angs - target_deg))
            mu_ang = _circ_mean_deg(angs)
            out[arm] = {
                "angles_deg": angs.tolist(),
                "R": Rs.tolist(),
                "epg_mean_hz": m_epg[sl].tolist(),
                "cos_align": cos_al.tolist(),
                "dna02_diff": d2[sl].tolist(),
                "circ_mean_deg": mu_ang,
                "abs_err_deg": abs(_wrap_err_deg(mu_ang, target_deg)),
                "mean_R": float(Rs.mean()),
                "mean_cos_align": float(cos_al.mean()),
                "mean_dna02_diff": float(d2[sl].mean()),
            }
        return out

    print(f"=== Moonshot 10B (G_10B): ExR2-Gated ER->EPG Visual Compass [mode={args.landmark_mode}, lmA={lm_a_hz:.0f}Hz, lmB={lm_b_hz:.0f}Hz, pre_th={args.pre_thresh_hz:.1f}Hz] (edges={n_edges}, B={B}, N/arm={n_arm}, tonic_g={args.epg_tonic_g}) ===")
    run_train_phase(lm_a, lm_a_hz, target_col=2, seed_off=100)
    run_train_phase(lm_b, lm_b_hz, target_col=6, seed_off=200)
    rec_a = run_recall_phase(lm_a, lm_a_hz, target_deg=90.0, seed_off=300)
    rec_b = run_recall_phase(lm_b, lm_b_hz, target_deg=-90.0, seed_off=400)

    # Check weight change magnitude for sanity
    dw_rel = ((-pe.weights) - (-pe.w_init).unsqueeze(1)).abs() / (-pe.w_init).unsqueeze(1).clamp(min=1e-6)
    mean_dw = {arm: float(dw_rel[:, ai * n_arm:(ai + 1) * n_arm].mean().item()) for ai, arm in enumerate(ARMS)}

    tr_a, tr_b = rec_a["Trained_2Landmark"], rec_b["Trained_2Landmark"]
    fr_a, fr_b = rec_a["Frozen"], rec_b["Frozen"]
    sep_deg = abs(_wrap_err_deg(tr_a["circ_mean_deg"], tr_b["circ_mean_deg"]))
    p_a_vs_fr = _welch_p(np.array(tr_a["cos_align"]), np.array(fr_a["cos_align"]))
    p_b_vs_fr = _welch_p(np.array(tr_b["cos_align"]), np.array(fr_b["cos_align"]))
    p_a_vs_noex = _welch_p(np.array(tr_a["cos_align"]), np.array(rec_a["No_ExR2_Gate"]["cos_align"]))
    p_b_vs_noex = _welch_p(np.array(tr_b["cos_align"]), np.array(rec_b["No_ExR2_Gate"]["cos_align"]))
    p_a_vs_shuf = _welch_p(np.array(tr_a["cos_align"]), np.array(rec_a["Shuffled_EPG_Target"]["cos_align"]))
    p_b_vs_shuf = _welch_p(np.array(tr_b["cos_align"]), np.array(rec_b["Shuffled_EPG_Target"]["cos_align"]))

    passed = (
        tr_a["abs_err_deg"] <= 30.0
        and tr_b["abs_err_deg"] <= 30.0
        and tr_a["mean_R"] >= 0.35
        and tr_b["mean_R"] >= 0.35
        and sep_deg >= 120.0
        and p_a_vs_fr < 1e-3
        and p_b_vs_fr < 1e-3
    )

    for arm in ARMS:
        a, b = rec_a[arm], rec_b[arm]
        print(
            f"  [{arm:20s}] dW={mean_dw[arm]:.3f} | "
            f"A(tgt +90°): {a['circ_mean_deg']:+6.1f}° err={a['abs_err_deg']:4.1f}° R={a['mean_R']:.2f} DN2={a['mean_dna02_diff']:+5.1f} | "
            f"B(tgt -90°): {b['circ_mean_deg']:+6.1f}° err={b['abs_err_deg']:4.1f}° R={b['mean_R']:.2f} DN2={b['mean_dna02_diff']:+5.1f}"
        )
    print(f"  Sep|A-B|={sep_deg:.1f}° | p_vs_Frozen: A={p_a_vs_fr:.2e}, B={p_b_vs_fr:.2e} | p_vs_NoExR2: A={p_a_vs_noex:.2e}, B={p_b_vs_noex:.2e} | G_10B={'PASS' if passed else 'FAIL'}")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "connectome_version": "flywire_v783",
        "wall_sec": time.perf_counter() - t0,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "n_plastic_er_epg_edges": n_edges,
        "n_per_arm": n_arm,
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "mean_rel_dw": mean_dw,
        "recall_A_target_90deg": rec_a,
        "recall_B_target_m90deg": rec_b,
        "stats": {
            "sep_deg_A_B": sep_deg,
            "p_A_vs_Frozen": p_a_vs_fr,
            "p_B_vs_Frozen": p_b_vs_fr,
            "p_A_vs_NoExR2": p_a_vs_noex,
            "p_B_vs_NoExR2": p_b_vs_noex,
            "p_A_vs_Shuf": p_a_vs_shuf,
            "p_B_vs_Shuf": p_b_vs_shuf,
        },
        "gate_G_10B": "PASS" if passed else "FAIL",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {args.out} ({payload['wall_sec']:.1f}s, {payload['peak_vram_mb']:.0f} MB VRAM)")


if __name__ == "__main__":
    main()
