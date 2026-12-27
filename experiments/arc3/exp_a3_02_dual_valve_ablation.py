"""Arc 3A Experiment 02 (G_A3_2 + G_A3_3): Dual-Valve Virtual Lesion & Zero-Bridge DNa02 Flip.

Pure PyTorch CUDA sparse LIF simulation (@torch.no_grad(), zero backpropagation, B=32).
Uses Mac Job 6A/6B atlas (results/arc3/cx_column_atlas_v783.json) to compare 3 circuit regimes:
  1. Intact           (full repaired FlyWire v783)
  2. Route_A_Only     (MBON_PAM/PPL1 -> DNa03_L/R edges zeroed in W_csr)
  3. Route_B_Only     (FB4O + FB4X outgoing edges zeroed in W_csr)

Under each regime, tests 4 weight-carving arms (N=8 flies/arm, B=32 simultaneous):
  - Frozen            (baseline v783 KC->MBON weights)
  - Real_Shock        (LH_Odor1 -> PPL1-carved x0.5 / PAM x1.5 on active KCs)
  - Real_Reward       (LH_Odor1 -> PAM-carved x0.5 / PPL1 x1.5 on active KCs)
  - Ortho_Shuf_Reward (negative control: orthogonal shuffled KC indices)

With a FIXED non-zero EPG heading bump (+90° mismatch vs FC2 col 0) and symmetric LH_Odor1
(110L / 110R), measures native zero-bridge DNa02 (L - R), DNa03 (L - R), PFL3_L/R, FB4O, FB4X.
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

from src.connectome import load_flywire_version
from src.mb_plasticity import GradedAPLFeedback
from src.neurons import LIFParams, LIFSimulator

DATA_DIR = REPO_ROOT / "data" / "flywire"
DEFAULT_ATLAS = REPO_ROOT / "results" / "arc3" / "cx_column_atlas_v783.json"
DEFAULT_OUT = REPO_ROOT / "results" / "arc3" / "exp_a3_02_dual_valve_ablation.json"
ARMS = ["Frozen", "Real_Shock", "Real_Reward", "Ortho_Shuf_Reward"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Arc 3A G_A3_2 + G_A3_3: Dual-Valve Lesion & Zero-Bridge Flip")
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--compass-peak-hz", type=float, default=65.0)
    ap.add_argument("--goal-col", type=int, default=0)
    ap.add_argument("--epg-angle-deg", type=float, default=90.0)
    ap.add_argument("--odor-hz", type=float, default=110.0)
    ap.add_argument("--probe-ms", type=float, default=1000.0)
    ap.add_argument("--n-per-arm", type=int, default=8)
    ap.add_argument("--fc2-subtypes", type=str, default="all", choices=["all", "AB"], help="Drive all FC2 or only FC2A+FC2B")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _cos_bump_rates(col: int, center_deg: float, peak_hz: float, base_hz: float = 4.0) -> float:
    rad = math.radians(col * 45.0 - center_deg)
    return float(base_hz + (peak_hz - base_hz) * ((0.5 * (1.0 + math.cos(rad))) ** 2))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    s1, s2 = float(a.var(ddof=1)), float(b.var(ddof=1))
    sp = math.sqrt(max(1e-18, 0.5 * (s1 + s2)))
    return float((a.mean() - b.mean()) / sp)


def _welch_stats(a: list[float], b: list[float]) -> dict[str, float]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    p = float(sp_stats.ttest_ind(aa, bb, equal_var=False).pvalue) if aa.size > 1 and bb.size > 1 else 1.0
    return {"delta": float(aa.mean() - bb.mean()), "d": _cohens_d(aa, bb), "p": p}


def _select_lh1_alpns(alpn_ranked: list[int]) -> list[int]:
    comp = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    ann = pd.read_csv(
        DATA_DIR / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
        usecols=["root_id", "cell_type", "side"], low_memory=False,
    )
    id_to_ct = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(ann["root_id"].astype(str), ann["side"].fillna("").astype(str).str.lower()))
    idx_to_rid = comp.index.astype(str).tolist()
    ls, rs = [], []
    for i in alpn_ranked:
        ct = id_to_ct.get(idx_to_rid[i], "")
        if ct.split("_")[0] in ("DP1m", "DM4"):
            sd = id_to_side.get(idx_to_rid[i], "")
            if sd == "left":
                ls.append(int(i))
            elif sd == "right":
                rs.append(int(i))
    k = min(len(ls), len(rs), 5)
    return ls[:k] + rs[:k]


def _build_carved_csr(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    cnt_arr: np.ndarray,
    w_syn: float,
    n_neurons: int,
    zero_edges_set: set[tuple[int, int]],
    zero_pre_set: set[int],
    kc_mask: np.ndarray,
    pam_mask: np.ndarray,
    ppl1_mask: np.ndarray,
    active_kc_set: np.ndarray | None,
    pam_mult: float,
    ppl1_mult: float,
    device: str,
) -> torch.Tensor:
    w = cnt_arr.astype(np.float32) * w_syn
    if zero_pre_set:
        w = np.where(np.isin(pre_arr, list(zero_pre_set)), 0.0, w)
    if zero_edges_set:
        zmask = np.fromiter(
            ((int(u), int(v)) in zero_edges_set for u, v in zip(pre_arr, post_arr)),
            dtype=bool, count=pre_arr.size,
        )
        w = np.where(zmask, 0.0, w)
    if active_kc_set is not None:
        m_pam = active_kc_set[pre_arr] & pam_mask[post_arr]
        m_ppl1 = active_kc_set[pre_arr] & ppl1_mask[post_arr]
        w = np.where(m_pam, w * pam_mult, w)
        w = np.where(m_ppl1, w * ppl1_mult, w)
    # Build CSR [post, pre] for Sim step
    idx = torch.tensor(np.vstack([post_arr, pre_arr]), dtype=torch.int64, device=device)
    val = torch.tensor(w, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, size=(n_neurons, n_neurons)).coalesce().to_sparse_csr()


def main() -> None:
    args = parse_args()
    if not args.atlas.exists():
        raise FileNotFoundError(f"Missing Mac Job 6A/6B atlas: {args.atlas}")
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    va = atlas.get("v783_atlas", atlas)
    ab = va.get("ablation_sets", {})

    epg_cols = {int(k): [int(i) for i in v] for k, v in va["epg_cols"].items()}
    fc2_cols = {int(k): [int(i) for i in v] for k, v in va["fc2_cols"].items()}
    pfl3_l = [int(i) for c in va["pfl3_l_cols"].values() for i in c]
    pfl3_r = [int(i) for c in va["pfl3_r_cols"].values() for i in c]
    fb4o = [int(i) for i in va.get("fb4o_idx", [])]
    fb4x = [int(i) for i in va.get("fb4x_idx", [])]
    fb5ab = [int(i) for i in va.get("fb5ab_idx", [])]
    fb4n = [int(i) for i in va.get("fb4n_idx", [])]
    dna03_l = [int(i) for i in va.get("dna03_l", [])]
    dna03_r = [int(i) for i in va.get("dna03_r", [])]
    dna02_l = int(va.get("dna02_l", 92992))
    dna02_r = int(va.get("dna02_r", 904))
    route_a_fb4ox = set(int(i) for i in ab.get("route_a_fb4ox_idx", fb4o + fb4x))
    route_a_full4 = set(int(i) for i in ab.get("route_a_fb4ox_plus_fb5ab_fb4n_idx", fb4o + fb4x + fb5ab + fb4n))
    route_b_edges = set((int(u), int(v)) for u, v in ab.get("route_b_mbon_to_dna03_edges", []))

    # Partition FC2 into FC2A+FC2B (targeted by FB4O/X) vs FC2C (spared!)
    comp_df = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    ann_df = pd.read_csv(
        DATA_DIR / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
        usecols=["root_id", "cell_type"], low_memory=False,
    ).drop_duplicates("root_id").set_index("root_id")
    ct_series = comp_df.join(ann_df, how="left")["cell_type"].fillna("").reset_index(drop=True)
    all_fc2_flat = [i for v in fc2_cols.values() for i in v]
    fc2_ab = [i for i in all_fc2_flat if ct_series.iloc[i] in ("FC2A", "FC2B")]
    fc2_c = [i for i in all_fc2_flat if ct_series.iloc[i] == "FC2C"]
    if args.fc2_subtypes == "AB":
        ab_set = set(fc2_ab)
        fc2_cols = {c: [i for i in v if i in ab_set] for c, v in fc2_cols.items()}

    mb = json.loads((DATA_DIR / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])
    kc_idx = sorted(int(i) for i in mb["groups"]["kenyon_cell"]["indices"])
    mbon_pam = [int(i) for i in mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]]
    mbon_ppl1 = [int(i) for i in mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]]
    alpn_ranked = [int(i) for i in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    lh1_alpns = _select_lh1_alpns(alpn_ranked)

    t0 = time.perf_counter()
    conn = load_flywire_version(
        DATA_DIR, version="783", w_syn=args.w_syn, device="cpu",
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    conn_raw = load_flywire_version(
        DATA_DIR, version="783", w_syn=args.w_syn, device="cpu",
        zero_out_pre_indices=None, repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    pre_arr, post_arr, cnt_arr = conn.csr_pre, conn.csr_post, conn.csr_counts

    kc_mask = np.zeros(N, dtype=bool); kc_mask[kc_idx] = True
    pam_mask = np.zeros(N, dtype=bool); pam_mask[mbon_pam] = True
    ppl1_mask = np.zeros(N, dtype=bool); ppl1_mask[mbon_ppl1] = True

    # Tag direct 1-hop LH1 KCs + orthogonal shuffled negative-control KC set of equal size
    lh1_set = set(lh1_alpns)
    m_lh1_kc = np.isin(pre_arr, list(lh1_set)) & kc_mask[post_arr] & (cnt_arr > 0)
    lh1_kcs = np.unique(post_arr[m_lh1_kc])
    real_kc_mask = np.zeros(N, dtype=bool); real_kc_mask[lh1_kcs] = True
    other_kcs = np.array([k for k in kc_idx if not real_kc_mask[k]], dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    shuf_kcs = rng.choice(other_kcs, size=min(len(lh1_kcs), len(other_kcs)), replace=False)
    shuf_kc_mask = np.zeros(N, dtype=bool); shuf_kc_mask[shuf_kcs] = True

    # Poisson drive vector [N] (fixed symmetric LH1 + FC2@goal_col + EPG@(goal_col+angle))
    goal_deg = args.goal_col * 45.0
    p_vec = torch.zeros(N, dtype=torch.float32, device=args.device)
    for i in lh1_alpns:
        p_vec[i] = args.odor_hz
    for c in range(8):
        fc_r = _cos_bump_rates(c, goal_deg, args.compass_peak_hz, base_hz=2.0)
        ep_r = _cos_bump_rates(c, goal_deg + args.epg_angle_deg, args.compass_peak_hz, base_hz=2.0)
        for i in fc2_cols.get(c, []):
            p_vec[i] = fc_r
        for i in epg_cols.get(c, []):
            p_vec[i] = ep_r
    active_in = (p_vec > 0).nonzero(as_tuple=False).squeeze(1)
    rates_kb = p_vec[active_in].unsqueeze(1).expand(-1, args.n_per_arm).contiguous()
    params = LIFParams(dt=0.1, w_syn=args.w_syn, t_delay=args.t_delay)
    n_steps = int(round(args.probe_ms / params.dt))
    sec = args.probe_ms / 1000.0

    regimes = [
        ("Intact", set(), set()),
        ("Route_A_Only", route_b_edges, set()),
        ("Route_B_Only_FB4OX", set(), route_a_fb4ox),
        ("Route_B_Only_Full4", set(), route_a_full4),
    ]
    arm_cfgs = {
        "Frozen": (None, 1.0, 1.0),
        "Real_Shock": (real_kc_mask, 1.5, 0.5),
        "Real_Reward": (real_kc_mask, 0.5, 1.5),
        "Ortho_Shuf_Reward": (shuf_kc_mask, 0.5, 1.5),
    }

    report: dict[str, Any] = {}
    print(f"=== Arc 3A exp_a3_02 (G_A3_2 + G_A3_3): Dual-Valve Lesion [fc2={args.fc2_subtypes}, AB={len(fc2_ab)}, C={len(fc2_c)}] (LH1 KCs={len(lh1_kcs)}, N/arm={args.n_per_arm}) ===")
    with torch.no_grad():
        for reg_name, z_edges, z_pre in regimes:
            reg_res: dict[str, dict[str, list[float]]] = {}
            for arm in ARMS:
                akm, pm, lm = arm_cfgs[arm]
                W_arm = _build_carved_csr(
                    pre_arr, post_arr, cnt_arr, args.w_syn, N,
                    z_edges, z_pre, kc_mask, pam_mask, ppl1_mask,
                    akm, pm, lm, args.device,
                )
                sim = LIFSimulator(N, args.n_per_arm, W_arm, params=params, device=args.device, seed=args.seed + hash(reg_name) % 997)
                apl = GradedAPLFeedback(
                    N, args.n_per_arm, apl_l, apl_r, kc_idx, conn_raw.csr_pre, conn_raw.csr_post, conn_raw.csr_counts,
                    w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=params.dt, device=args.device,
                )
                sim.reset_state()
                apl.reset()
                poi_idx, poi_probs = sim.configure_poisson_inputs(active_in, rates_kb, zero_refractory_on_active=True)
                spk_counts = torch.zeros((N, args.n_per_arm), dtype=torch.int32, device=args.device)
                for _ in range(n_steps):
                    apl.inject_into_g(sim.g)
                    spk = sim.step(poi_idx, poi_probs)
                    apl.update(spk)
                    spk_counts.add_(spk.int())
                sc = spk_counts.float().cpu().numpy() / sec
                reg_res[arm] = {
                    "dna02_diff": (sc[dna02_l] - sc[dna02_r]).tolist(),
                    "dna02_l": sc[dna02_l].tolist(),
                    "dna02_r": sc[dna02_r].tolist(),
                    "dna03_diff": ((sc[dna03_l].mean(0) if dna03_l else 0) - (sc[dna03_r].mean(0) if dna03_r else 0)).tolist() if dna03_l and dna03_r else [],
                    "pfl3_l": sc[pfl3_l].mean(0).tolist() if pfl3_l else [],
                    "pfl3_r": sc[pfl3_r].mean(0).tolist() if pfl3_r else [],
                    "fb4o": sc[fb4o].mean(0).tolist() if fb4o else [],
                    "fb4x": sc[fb4x].mean(0).tolist() if fb4x else [],
                    "fb5ab": sc[fb5ab].mean(0).tolist() if fb5ab else [],
                    "fb4n": sc[fb4n].mean(0).tolist() if fb4n else [],
                    "fc2_ab": sc[fc2_ab].mean(0).tolist() if fc2_ab else [],
                    "fc2_c": sc[fc2_c].mean(0).tolist() if fc2_c else [],
                    "mbon_pam": sc[mbon_pam].mean(0).tolist() if mbon_pam else [],
                    "mbon_ppl1": sc[mbon_ppl1].mean(0).tolist() if mbon_ppl1 else [],
                }
                del W_arm, sim, apl
                torch.cuda.empty_cache()

            rvs = _welch_stats(reg_res["Real_Reward"]["dna02_diff"], reg_res["Real_Shock"]["dna02_diff"])
            rvo = _welch_stats(reg_res["Real_Reward"]["dna02_diff"], reg_res["Ortho_Shuf_Reward"]["dna02_diff"])
            g3 = (rvs["p"] < 0.01) and (abs(rvs["d"]) >= 0.8)
            print(
                f"  [{reg_name:12s}] Rew-Shk DNa02(L-R)={rvs['delta']:+6.2f} Hz (d={rvs['d']:+.2f}, p={rvs['p']:.2e}) | "
                f"Rew-Ortho={rvo['delta']:+6.2f} Hz (p={rvo['p']:.2e}) | G_A3_3={'PASS' if g3 else 'FAIL'}"
            )
            report[reg_name] = {
                "arms": reg_res,
                "welch_reward_vs_shock": rvs,
                "welch_reward_vs_ortho": rvo,
                "gate_G_A3_3": "PASS" if g3 else "FAIL",
            }

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "connectome_version": "flywire_v783",
        "atlas_path": str(args.atlas),
        "wall_sec": time.perf_counter() - t0,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "lh1_kc_count": int(len(lh1_kcs)),
        "fc2_subtypes": args.fc2_subtypes,
        "fc2_ab_count": int(len(fc2_ab)),
        "fc2_c_count": int(len(fc2_c)),
        "compass_peak_hz": args.compass_peak_hz,
        "goal_col": args.goal_col,
        "epg_angle_deg": args.epg_angle_deg,
        "odor_hz": args.odor_hz,
        "regimes": report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved {args.out} ({payload['wall_sec']:.1f}s, {payload['peak_vram_mb']:.0f} MB VRAM)")


if __name__ == "__main__":
    main()
