"""Moonshot 10C (G_10C): FB1H-Gated Spatial Food-Vector Writer on FlyWire v783.

Pure PyTorch CUDA sparse LIF (@torch.no_grad(), zero backpropagation, B=32, N=8/arm).
Isolates ONLY the 839 real excitatory hDeltaJ/H/C/G -> FC2A/B synapses via split_connectome().
Uses FB1H (2 DA neurons) 3-factor local Hebbian plasticity with per-FC2 L1 budget normalization:
  - Write Phase (1000 ms): PFNd (160 Hz) + hDeltaB (350 Hz) cosine bump at col 1 (+45°) or col 5 (-135°)
    with FB1H burst (180 Hz; 0 Hz in No_FB1H_Ctrl) — ZERO direct cue on FC2!
  - Recall & Steering Test (1000 ms, eta=0): ZERO directional PFNd / hDeltaB / FC2 drive!
    Only uniform tonic_g on hDeltaJ/H/C/G + fixed EPG heading bump @ col 3 (+135°), which is
    +90° from col 1 and -90° from col 5 -> expects OPPOSITE-SIGN native DNa02 (L - R) steering!

4 Arms (B=32 simultaneous): Frozen | Write_Col1 | Write_Col5 | No_FB1H_Ctrl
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
import pandas as pd
import torch
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import load_flywire_version, split_connectome
from src.neurons import LIFParams, LIFSimulator

DATA_DIR = REPO_ROOT / "data" / "flywire"
DEFAULT_ATLAS = REPO_ROOT / "results" / "arc3" / "cx_column_atlas_v783.json"
DEFAULT_J9 = REPO_ROOT / "results" / "arc3" / "mac_job9abc_summary.json"
DEFAULT_J11 = REPO_ROOT / "results" / "arc3" / "mac_job11ab_summary.json"
DEFAULT_OUT = REPO_ROOT / "results" / "arc3" / "exp_m10c_fb1h_goal_writer.json"
ARMS = ["Frozen", "Write_Col1", "Write_Col5", "No_FB1H_Ctrl"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Moonshot 10C: FB1H-Gated hDelta->FC2AB Goal Vector Writer")
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--job9", type=Path, default=DEFAULT_J9)
    ap.add_argument("--job11", type=Path, default=DEFAULT_J11)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--write-ms", type=float, default=1000.0)
    ap.add_argument("--recall-ms", type=float, default=1000.0)
    ap.add_argument("--pfnd-hz", type=float, default=160.0)
    ap.add_argument("--hdeltab-hz", type=float, default=350.0)
    ap.add_argument("--fb1h-hz", type=float, default=180.0)
    ap.add_argument("--hdelta-tonic-g", type=float, default=0.85)
    ap.add_argument("--da-thresh-hz", type=float, default=50.0)
    ap.add_argument("--epg-probe-col", type=int, default=3)
    ap.add_argument("--epg-probe-hz", type=float, default=140.0)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--w-low", type=float, default=0.05)
    ap.add_argument("--w-high", type=float, default=3.0)
    ap.add_argument("--n-per-arm", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _cos_bump(col: int, center_deg: float, peak_hz: float, base_hz: float = 0.0) -> float:
    rad = math.radians(col * 45.0 - center_deg)
    return float(base_hz + (peak_hz - base_hz) * ((0.5 * (1.0 + math.cos(rad))) ** 2))


def _wrap_err_deg(a: float, b: float) -> float:
    return float((a - b + 180.0) % 360.0 - 180.0)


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
    return np.degrees(np.arctan2(s, co)), np.hypot(s, co) / (rc.sum(axis=0) + 1e-12), rc.mean(axis=0)


def _circ_mean_deg(angles_deg: np.ndarray) -> float:
    rad = np.radians(angles_deg)
    return float(math.degrees(math.atan2(float(np.sin(rad).mean()), float(np.cos(rad).mean()))))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    sp = math.sqrt(max(1e-18, 0.5 * (float(a.var(ddof=1)) + float(b.var(ddof=1)))))
    return float((a.mean() - b.mean()) / sp)


def _welch_p(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return 1.0
    if a.var(ddof=1) < 1e-18 and b.var(ddof=1) < 1e-18:
        return 1.0 if abs(a.mean() - b.mean()) < 1e-12 else 0.0
    return float(sp_stats.ttest_ind(a, b, equal_var=False).pvalue)


def _global_l1_normalize(w: torch.Tensor, global_budget: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    w = w.clamp(min=lo, max=hi)
    sums = w.sum(dim=0, keepdim=True).clamp(min=1e-9)
    return (w * (global_budget / sums)).clamp(min=lo, max=hi)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    va = atlas.get("v783_atlas", atlas)
    j9 = json.loads(args.job9.read_text(encoding="utf-8"))
    j11 = json.loads(args.job11.read_text(encoding="utf-8"))
    v11b = j11["v783_11b"]

    epg_cols = {int(k): [int(i) for i in v] for k, v in va["epg_cols"].items()}
    fc2_cols = {int(k): [int(i) for i in v] for k, v in va["fc2_cols"].items()}
    hdab_cols = {int(k): [int(i) for i in v] for k, v in j9["v783_hdelta_8col"]["hDelta_ab_pool_cols"].items()}
    all_hdab = sorted(set(i for v in hdab_cols.values() for i in v))
    hdb_cols = {int(k): [int(i) for i in v] for k, v in v11b["hdeltab_cols"].items()}
    pfnd_cols = {int(k): [int(i) for i in v] for k, v in v11b["pfnd_cols_pb"].items()}
    fb1h = v11b["fb1h"]["L"] + v11b["fb1h"]["R"]
    pfl3_l = [int(i) for c in va["pfl3_l_cols"].values() for i in c]
    pfl3_r = [int(i) for c in va["pfl3_r_cols"].values() for i in c]
    dna02_l = int(va.get("dna02_l", 92992))
    dna02_r = int(va.get("dna02_r", 904))

    comp = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    idx_to_rid = comp.index.astype(str).tolist()
    ann = pd.read_csv(DATA_DIR / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
                      usecols=["root_id", "cell_type"], low_memory=False).drop_duplicates("root_id")
    id_to_ct = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))
    fc2ab_cols = {c: [i for i in v if id_to_ct.get(idx_to_rid[i], "") in ("FC2A", "FC2B")] for c, v in fc2_cols.items()}
    all_fc2ab = sorted(set(i for v in fc2ab_cols.values() for i in v))

    conn = load_flywire_version(DATA_DIR, version="783", w_syn=args.w_syn, device=args.device, zero_out_pre_indices=None, repair_al_nt_signs=True)
    N = conn.n_neurons
    n_arm = args.n_per_arm
    B = n_arm * len(ARMS)

    hd_mask = np.zeros(N, dtype=bool); hd_mask[all_hdab] = True
    fc_mask = np.zeros(N, dtype=bool); fc_mask[all_fc2ab] = True
    plastic_mask = hd_mask[conn.csr_pre] & fc_mask[conn.csr_post]
    n_edges = int(plastic_mask.sum())

    W_fix, pe = split_connectome(conn, plastic_mask, batch_size=B, device=args.device)
    del conn.W_csr
    torch.cuda.empty_cache()

    assert float(pe.w_init.min().item()) >= 0.0, f"Expected all excitatory hDelta->FC2AB edges, got min={pe.w_init.min().item()}"
    w_init_mat = pe.w_init.unsqueeze(1).expand(-1, B).clone()
    lo = (args.w_low * pe.w_init).unsqueeze(1)
    hi = (args.w_high * pe.w_init).unsqueeze(1)

    global_budget = w_init_mat.sum(dim=0, keepdim=True)

    eta_vec = torch.zeros(B, dtype=torch.float32, device=args.device)
    eta_vec[n_arm:4 * n_arm] = args.eta  # Frozen = 0
    fb1h_on = torch.zeros(B, dtype=torch.float32, device=args.device)
    fb1h_on[0:3 * n_arm] = args.fb1h_hz  # No_FB1H_Ctrl = 0

    params = LIFParams(dt=0.1, w_syn=args.w_syn, t_delay=args.t_delay)
    sim = LIFSimulator(N, B, W_fix, params=params, plastic_edges=pe, device=args.device, seed=args.seed)

    # WRITE PHASE: PFNd + hDeltaB encoding col 1 (+45°) for Frozen/Write_Col1/No_FB1H, col 5 (-135°) for Write_Col5
    p_write = torch.zeros((N, B), dtype=torch.float32, device=args.device)
    for i in fb1h:
        p_write[i, :] = fb1h_on
    for ai, col_t in enumerate([1, 1, 5, 1]):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        ang_t = col_t * 45.0
        for c in range(8):
            pr = _cos_bump(c, ang_t, args.pfnd_hz, base_hz=0.0)
            hr = _cos_bump(c, ang_t, args.hdeltab_hz, base_hz=0.0)
            for idx in pfnd_cols.get(c, []):
                p_write[idx, sl] = pr
            for idx in hdb_cols.get(c, []):
                p_write[idx, sl] = hr

    act_w = (p_write.max(dim=1).values > 0).nonzero(as_tuple=False).squeeze(1)
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_write[act_w].contiguous(), zero_refractory_on_active=True)

    hd_t = torch.tensor(all_hdab, dtype=torch.int64, device=args.device)
    fc_t = torch.tensor(all_fc2ab, dtype=torch.int64, device=args.device)
    fb_t = torch.tensor(fb1h, dtype=torch.int64, device=args.device)
    hd_pos = {idx: p for p, idx in enumerate(all_hdab)}
    fc_pos = {idx: p for p, idx in enumerate(all_fc2ab)}
    pe_pre_pos = torch.tensor([hd_pos[int(u)] for u in pe.pre_idx.cpu().numpy()], dtype=torch.int64, device=args.device)
    pe_post_pos = torch.tensor([fc_pos[int(v)] for v in pe.post_idx.cpu().numpy()], dtype=torch.int64, device=args.device)

    alpha = params.dt / 100.0  # 100 ms trace (smooth at 2-5 Hz FC2AB!)
    update_every = 100
    inv_dt_s = 1000.0 / params.dt
    n_w_steps = int(round(args.write_ms / params.dt))

    print(f"=== Moonshot 10C (G_10C): FB1H-Gated hDelta->FC2AB Goal Writer (edges={n_edges}, B={B}, N/arm={n_arm}, tonic_g={args.hdelta_tonic_g}) ===")
    sim.reset_state()
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_write[act_w].contiguous(), zero_refractory_on_active=True)
    r_hd = torch.zeros((len(all_hdab), B), dtype=torch.float32, device=args.device)
    r_fc = torch.zeros((len(all_fc2ab), B), dtype=torch.float32, device=args.device)
    r_da = torch.zeros(B, dtype=torch.float32, device=args.device)
    for s in range(n_w_steps):
        spk = sim.step(pi_w, pp_w)
        r_hd.mul_(1.0 - alpha).add_(spk.index_select(0, hd_t).float(), alpha=alpha * inv_dt_s)
        r_fc.mul_(1.0 - alpha).add_(spk.index_select(0, fc_t).float(), alpha=alpha * inv_dt_s)
        r_da.mul_(1.0 - alpha).add_(spk.index_select(0, fb_t).float().mean(dim=0), alpha=alpha * inv_dt_s)
        if (s + 1) % update_every == 0:
            da_gate = ((r_da - args.da_thresh_hz) / 100.0).clamp(0.0, 1.5)  # thresholded to block spontaneous leak!
            pre_v = r_hd.index_select(0, pe_pre_pos)
            pre_m = r_hd.mean(dim=0, keepdim=True).clamp(min=1.0)
            pre_pos = (pre_v / (pre_m + 10.0)).clamp(min=0.0)
            post_v = r_fc.index_select(0, pe_post_pos)
            post_m = r_fc.mean(dim=0, keepdim=True).clamp(min=0.5)
            post_c = (post_v - post_m) / (post_m + 2.0)
            # Pure non-negative-pre Hebbian (fixes Run 1 double-negative pre_n*post_c!) + global L1 norm
            w = pe.weights + (eta_vec * da_gate).unsqueeze(0) * (pre_pos * post_c) * pe.w_init.unsqueeze(1) * 4.0
            w = _global_l1_normalize(w, global_budget, lo, hi)
            pe.weights.copy_(w)

    dw_rel = (pe.weights - pe.w_init.unsqueeze(1)).abs() / pe.w_init.unsqueeze(1).clamp(min=1e-6)
    mean_dw = {arm: float(dw_rel[:, ai * n_arm:(ai + 1) * n_arm].mean().item()) for ai, arm in enumerate(ARMS)}

    # RECALL & STEERING TEST: ZERO directional PFNd / hDeltaB / FC2 input! Only uniform tonic_g on hDelta_ab + EPG@col3 (+135°)
    p_rec = torch.zeros((N, B), dtype=torch.float32, device=args.device)
    probe_deg = args.epg_probe_col * 45.0
    for c in range(8):
        er = _cos_bump(c, probe_deg, args.epg_probe_hz, base_hz=2.0)
        for idx in epg_cols.get(c, []):
            p_rec[idx, :] = er
    # Hard anti-cheating assertions: ZERO direct drive on PFNd, hDeltaB, FC2AB, or hDelta_ab
    assert float(p_rec[fc_t].abs().sum().item()) == 0.0
    assert float(p_rec[hd_t].abs().sum().item()) == 0.0

    act_r = (p_rec.max(dim=1).values > 0).nonzero(as_tuple=False).squeeze(1)
    sim.rng.manual_seed(args.seed + 500)
    sim.reset_state()
    pi_r, pp_r = sim.configure_poisson_inputs(act_r, p_rec[act_r].contiguous(), zero_refractory_on_active=True)
    n_r_steps = int(round(args.recall_ms / params.dt))
    sc = torch.zeros((N, B), dtype=torch.int32, device=args.device)
    for _ in range(n_r_steps):
        sim.g[hd_t, :] += args.hdelta_tonic_g
        spk = sim.step(pi_r, pp_r)
        sc.add_(spk.int())

    hz = sc.float().cpu().numpy() / (args.recall_ms / 1000.0)
    fc_ang, fc_R, fc_m = _decode_col_rates(hz, fc2ab_cols)
    d2 = hz[dna02_l] - hz[dna02_r]
    p3l = hz[pfl3_l].mean(axis=0)
    p3r = hz[pfl3_r].mean(axis=0)

    arm_res: dict[str, Any] = {}
    targets = {"Frozen": 45.0, "Write_Col1": 45.0, "Write_Col5": -135.0, "No_FB1H_Ctrl": 45.0}
    for ai, arm in enumerate(ARMS):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        angs = fc_ang[sl]
        Rs = fc_R[sl]
        mu_ang = _circ_mean_deg(angs)
        arm_res[arm] = {
            "target_deg": targets[arm],
            "fc2_angles_deg": angs.tolist(),
            "fc2_R": Rs.tolist(),
            "fc2_mean_hz": fc_m[sl].tolist(),
            "circ_mean_deg": mu_ang,
            "abs_err_deg": abs(_wrap_err_deg(mu_ang, targets[arm])),
            "mean_R": float(Rs.mean()),
            "dna02_diff": d2[sl].tolist(),
            "mean_dna02_diff": float(d2[sl].mean()),
            "sd_dna02_diff": float(d2[sl].std(ddof=1)),
            "pfl3_l_mean": float(p3l[sl].mean()),
            "pfl3_r_mean": float(p3r[sl].mean()),
        }
        a = arm_res[arm]
        print(
            f"  [{arm:14s}] dW={mean_dw[arm]:.3f} | FC2(tgt {targets[arm]:+6.1f}°): {a['circ_mean_deg']:+6.1f}° "
            f"err={a['abs_err_deg']:4.1f}° R={a['mean_R']:.2f} ({np.mean(a['fc2_mean_hz']):4.1f}Hz) | "
            f"PFL3={a['pfl3_l_mean']:4.1f}/{a['pfl3_r_mean']:4.1f} | DNa02(L-R)={a['mean_dna02_diff']:+6.2f}±{a['sd_dna02_diff']:4.2f}"
        )

    c1, c5, fr, nf = arm_res["Write_Col1"], arm_res["Write_Col5"], arm_res["Frozen"], arm_res["No_FB1H_Ctrl"]
    sep_deg = abs(_wrap_err_deg(c1["circ_mean_deg"], c5["circ_mean_deg"]))
    dn_delta = float(c1["mean_dna02_diff"] - c5["mean_dna02_diff"])
    dn_d = _cohens_d(np.array(c1["dna02_diff"]), np.array(c5["dna02_diff"]))
    p_1v5 = _welch_p(np.array(c1["dna02_diff"]), np.array(c5["dna02_diff"]))
    p_nf_vs_fr = _welch_p(np.array(nf["dna02_diff"]), np.array(fr["dna02_diff"]))
    passed = (
        c1["abs_err_deg"] <= 35.0
        and c5["abs_err_deg"] <= 35.0
        and sep_deg >= 120.0
        and abs(dn_delta) >= 10.0
        and p_1v5 < 1e-3
        and p_nf_vs_fr > 0.10
    )
    print(f"  Sep|Col1-Col5|={sep_deg:.1f}° | ΔDNa02={dn_delta:+.2f} Hz (d={dn_d:+.2f}, p={p_1v5:.2e}) | NoFB1H_vs_Frozen p={p_nf_vs_fr:.3f} | G_10C={'PASS' if passed else 'FAIL'}")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "connectome_version": "flywire_v783",
        "wall_sec": time.perf_counter() - t0,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "n_plastic_hdelta_fc2ab_edges": n_edges,
        "n_per_arm": n_arm,
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "mean_rel_dw": mean_dw,
        "arms": arm_res,
        "stats": {
            "sep_deg_col1_col5": sep_deg,
            "dna02_delta_col1_minus_col5": dn_delta,
            "dna02_d": dn_d,
            "p_col1_vs_col5": p_1v5,
            "p_no_fb1h_vs_frozen": p_nf_vs_fr,
        },
        "gate_G_10C": "PASS" if passed else "FAIL",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {args.out} ({payload['wall_sec']:.1f}s, {payload['peak_vram_mb']:.0f} MB VRAM)")


if __name__ == "__main__":
    main()
