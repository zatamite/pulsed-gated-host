"""Arc 3A Experiment 04 (G_A3_2 + G_A3_3): Multimodal Bilateral 3-Route Valve Test.

Pure PyTorch CUDA sparse LIF simulation (@torch.no_grad(), zero backpropagation, B=32).
Incorporates Mac 10D's exact olfactory+visual findings:
  - Verified balanced excitatory ALPNs (5L / 5R, skipping inhibitory _vPN):
      DP1m_adPN, DM1_lPN, DC1_adPN, DM4_adPN, DP1l_adPN
  - Verified balanced visual-KC VPNs (7L / 7R):
      aMe12, aMe26, aMe20
  - Lower synaptic hDeltaH+C+G drive (140 Hz) + gentle hDeltaJ (20 Hz) keeping:
      FC2_ab ~18-20 Hz (100% synaptically driven, ZERO direct Poisson kicks on FC2!)
      FB4X   ~11-18 Hz (completely unsaturated!)
  - Tests 2 stimulus conditions across N=8 flies/arm x 4 arms (Frozen, Real_Shock, Real_Reward, Ortho_Shuf_Reward):
      1) Asymmetric_Multimodal (180L/40R odor + 100L/100R vis): all 5 ablation regimes
      2) Symmetric_Multimodal  (140L/140R odor + 160L/160R vis): Intact, Route_C_Hubs_Only, All_Valves_Ablated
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
from src.mb_plasticity import GradedAPLFeedback
from src.neurons import LIFParams, LIFSimulator

DATA_DIR = REPO_ROOT / "data" / "flywire"
DEFAULT_ATLAS = REPO_ROOT / "results" / "arc3" / "cx_column_atlas_v783.json"
DEFAULT_J9 = REPO_ROOT / "results" / "arc3" / "mac_job9abc_summary.json"
DEFAULT_OUT = REPO_ROOT / "results" / "arc3" / "exp_a3_04_multimodal_bilateral_valve.json"

ARMS = ["Frozen", "Real_Shock", "Real_Reward", "Ortho_Shuf_Reward"]
ODOR_L = [34586, 100454, 121664, 61301, 136417]
ODOR_R = [56643, 37714, 49729, 23582, 119328]
VIS_L = [7753, 55108, 129836, 18890, 27218, 103314, 22843]
VIS_R = [71564, 108712, 130075, 14275, 110199, 111962, 53862]
LAL051_IDX = [58569, 77817]
CRE011_IDX = [88385, 89673]
VALVE_MBON_NAMES = ["MBON26", "MBON27", "MBON30", "MBON31", "MBON35", "MBON12", "MBON22", "MBON04"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Arc 3A exp_a3_04: Multimodal Bilateral 3-Route Valve Test")
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--job9", type=Path, default=DEFAULT_J9)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--epg-peak-hz", type=float, default=140.0)
    ap.add_argument("--hcg-peak-hz", type=float, default=140.0)
    ap.add_argument("--hj-peak-hz", type=float, default=20.0)
    ap.add_argument("--goal-col", type=int, default=2)
    ap.add_argument("--epg-angle-deg", type=float, default=-90.0)
    ap.add_argument("--asym-vis-hz", type=float, default=100.0)
    ap.add_argument("--sym-vis-hz", type=float, default=160.0)
    ap.add_argument("--w-low", type=float, default=0.05)
    ap.add_argument("--w-high", type=float, default=1.95)
    ap.add_argument("--probe-ms", type=float, default=1000.0)
    ap.add_argument("--n-per-arm", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _cos_bump_rates(col: int, center_deg: float, peak_hz: float, base_hz: float = 2.0) -> float:
    if peak_hz <= 0.0:
        return 0.0
    rad = math.radians(col * 45.0 - center_deg)
    return float(base_hz + (peak_hz - base_hz) * ((0.5 * (1.0 + math.cos(rad))) ** 2))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    s1, s2 = float(a.var(ddof=1)), float(b.var(ddof=1))
    sp = math.sqrt(max(1e-18, 0.5 * (s1 + s2)))
    return float((a.mean() - b.mean()) / sp)


def _welch_stats(a: list[float], b: list[float]) -> dict[str, float]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if aa.size < 2 or bb.size < 2:
        return {"delta": float(aa.mean() - bb.mean()), "d": 0.0, "p": 1.0}
    if aa.var(ddof=1) < 1e-18 and bb.var(ddof=1) < 1e-18:
        p = 1.0 if abs(aa.mean() - bb.mean()) < 1e-12 else 0.0
    else:
        p = float(sp_stats.ttest_ind(aa, bb, equal_var=False).pvalue)
    return {"delta": float(aa.mean() - bb.mean()), "d": _cohens_d(aa, bb), "p": p}


def _build_fixed_csr(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    cnt_arr: np.ndarray,
    w_syn: float,
    n_neurons: int,
    plastic_mask: np.ndarray,
    zero_pre_set: set[int],
    zero_edges_set: set[tuple[int, int]],
    device: str,
) -> torch.Tensor:
    keep = ~plastic_mask
    if zero_pre_set:
        keep = keep & (~np.isin(pre_arr, list(zero_pre_set)))
    if zero_edges_set:
        z_edge = np.fromiter(
            ((int(u), int(v)) in zero_edges_set for u, v in zip(pre_arr, post_arr)),
            dtype=bool, count=pre_arr.size,
        )
        keep = keep & (~z_edge)
    p_u = pre_arr[keep]
    p_v = post_arr[keep]
    w = cnt_arr[keep].astype(np.float32) * w_syn
    idx = torch.tensor(np.vstack([p_v, p_u]), dtype=torch.int64, device=device)
    val = torch.tensor(w, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, size=(n_neurons, n_neurons)).coalesce().to_sparse_csr()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    va = atlas.get("v783_atlas", atlas)
    ab = va.get("ablation_sets", {})
    j9 = json.loads(args.job9.read_text(encoding="utf-8"))
    hd = j9["v783_hdelta_8col"]

    epg_cols = {int(k): [int(i) for i in v] for k, v in va["epg_cols"].items()}
    fc2_cols = {int(k): [int(i) for i in v] for k, v in va["fc2_cols"].items()}
    h_j = {int(k): [int(i) for i in v] for k, v in hd["hDeltaJ_cols"].items()}
    h_h = {int(k): [int(i) for i in v] for k, v in hd["hDeltaH_cols"].items()}
    h_c = {int(k): [int(i) for i in v] for k, v in hd["hDeltaC_cols"].items()}
    h_g = {int(k): [int(i) for i in v] for k, v in hd["hDeltaG_cols"].items()}
    h_hcg = {c: h_h.get(c, []) + h_c.get(c, []) + h_g.get(c, []) for c in range(8)}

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

    route_a_full4 = set(int(i) for i in ab.get("route_a_fb4ox_plus_fb5ab_fb4n_idx", fb4o + fb4x + fb5ab + fb4n))
    route_b_edges = set((int(u), int(v)) for u, v in ab.get("route_b_mbon_to_dna03_edges", []))
    route_c_hubs = set(LAL051_IDX + CRE011_IDX)

    comp_df = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    idx_to_rid = comp_df.index.astype(str).tolist()
    ann_df = pd.read_csv(
        DATA_DIR / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
        usecols=["root_id", "cell_type"], low_memory=False,
    ).drop_duplicates("root_id")
    id_to_ct = dict(zip(ann_df["root_id"].astype(str), ann_df["cell_type"].fillna("").astype(str)))

    all_fc2_flat = [i for v in fc2_cols.values() for i in v]
    fc2_ab = [i for i in all_fc2_flat if id_to_ct.get(idx_to_rid[i], "") in ("FC2A", "FC2B")]
    fc2_c = [i for i in all_fc2_flat if id_to_ct.get(idx_to_rid[i], "") == "FC2C"]
    valve_mbons: dict[str, list[int]] = {
        vn: [i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") == vn]
        for vn in VALVE_MBON_NAMES
    }

    mb = json.loads((DATA_DIR / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])
    kc_idx = sorted(int(i) for i in mb["groups"]["kenyon_cell"]["indices"])
    mbon_all = [int(i) for i in mb["groups"]["mbon"]["indices"]]
    mbon_pam = [int(i) for i in mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]]
    mbon_ppl1 = [int(i) for i in mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]]

    conn = load_flywire_version(
        DATA_DIR, version="783", w_syn=args.w_syn, device="cpu",
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    conn_raw = load_flywire_version(
        DATA_DIR, version="783", w_syn=args.w_syn, device="cpu",
        zero_out_pre_indices=None, repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    n_arm = args.n_per_arm
    B = n_arm * len(ARMS)
    pre_arr, post_arr, cnt_arr = conn.csr_pre, conn.csr_post, conn.csr_counts

    kc_mask = np.zeros(N, dtype=bool); kc_mask[kc_idx] = True
    mb_mask = np.zeros(N, dtype=bool); mb_mask[mbon_all] = True
    plastic_mask = kc_mask[pre_arr] & mb_mask[post_arr]

    _, pe = split_connectome(conn, plastic_mask, batch_size=B, device=args.device)
    pre_np = pe.pre_idx.cpu().numpy()
    post_np = pe.post_idx.cpu().numpy()
    pam_set, ppl1_set = set(mbon_pam), set(mbon_ppl1)
    is_pam = torch.tensor([int(v) in pam_set for v in post_np], dtype=torch.bool, device=args.device)
    is_ppl1 = torch.tensor([int(v) in ppl1_set for v in post_np], dtype=torch.bool, device=args.device)

    all_sensory = ODOR_L + ODOR_R + VIS_L + VIS_R
    m_sens_kc = np.isin(pre_arr, all_sensory) & kc_mask[post_arr] & (cnt_arr > 0)
    sens_kcs = np.unique(post_arr[m_sens_kc])
    real_kc_set = set(int(k) for k in sens_kcs)
    other_kcs = np.array([k for k in kc_idx if k not in real_kc_set], dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    shuf_kcs = rng.choice(other_kcs, size=min(len(sens_kcs), len(other_kcs)), replace=False)
    shuf_kc_set = set(int(k) for k in shuf_kcs)

    is_real_kc = torch.tensor([int(u) in real_kc_set for u in pre_np], dtype=torch.bool, device=args.device)
    is_shuf_kc = torch.tensor([int(u) in shuf_kc_set for u in pre_np], dtype=torch.bool, device=args.device)

    wb = pe.w_init.clone()
    w_arm_mat = torch.empty((wb.shape[0], B), dtype=torch.float32, device=args.device)
    w_arm_mat[:, 0:n_arm] = wb.unsqueeze(1)
    w_shk = torch.where(is_real_kc & is_ppl1, wb * args.w_low, torch.where(is_real_kc & is_pam, wb * args.w_high, wb))
    w_arm_mat[:, n_arm:2 * n_arm] = w_shk.unsqueeze(1)
    w_rew = torch.where(is_real_kc & is_pam, wb * args.w_low, torch.where(is_real_kc & is_ppl1, wb * args.w_high, wb))
    w_arm_mat[:, 2 * n_arm:3 * n_arm] = w_rew.unsqueeze(1)
    w_osh = torch.where(is_shuf_kc & is_pam, wb * args.w_low, torch.where(is_shuf_kc & is_ppl1, wb * args.w_high, wb))
    w_arm_mat[:, 3 * n_arm:4 * n_arm] = w_osh.unsqueeze(1)

    goal_deg = args.goal_col * 45.0
    fc2_all_t = torch.tensor(all_fc2_flat, dtype=torch.int64, device=args.device)

    def build_pvec(o_l: float, o_r: float, v_l: float, v_r: float) -> tuple[torch.Tensor, torch.Tensor]:
        pv = torch.zeros(N, dtype=torch.float32, device=args.device)
        for i in ODOR_L:
            pv[i] = o_l
        for i in ODOR_R:
            pv[i] = o_r
        for i in VIS_L:
            pv[i] = v_l
        for i in VIS_R:
            pv[i] = v_r
        for c in range(8):
            ep_r = _cos_bump_rates(c, goal_deg + args.epg_angle_deg, args.epg_peak_hz, base_hz=2.0)
            hcg_r = _cos_bump_rates(c, goal_deg, args.hcg_peak_hz, base_hz=2.0)
            hj_r = _cos_bump_rates(c, goal_deg, args.hj_peak_hz, base_hz=0.0)
            for i in epg_cols.get(c, []):
                pv[i] = ep_r
            for i in h_hcg.get(c, []):
                pv[i] = hcg_r
            if hj_r > 0.0:
                for i in h_j.get(c, []):
                    pv[i] = hj_r
        assert float(pv[fc2_all_t].abs().sum().item()) == 0.0, "FC2 must have ZERO direct Poisson drive!"
        act = (pv > 0).nonzero(as_tuple=False).squeeze(1)
        return act, pv[act].unsqueeze(1).expand(-1, B).contiguous()

    conditions = [
        ("Asymmetric_Multimodal", 180.0, 40.0, args.asym_vis_hz, args.asym_vis_hz, [
            ("Intact", set(), set()),
            ("Route_A_CX_Only", route_c_hubs, route_b_edges),
            ("Route_B_Direct_DNa03_Only", route_a_full4 | route_c_hubs, set()),
            ("Route_C_Hubs_Only", route_a_full4, route_b_edges),
            ("All_Valves_Ablated", route_a_full4 | route_c_hubs, route_b_edges),
        ]),
        ("Symmetric_Multimodal", 140.0, 140.0, args.sym_vis_hz, args.sym_vis_hz, [
            ("Intact", set(), set()),
            ("Route_C_Hubs_Only", route_a_full4, route_b_edges),
            ("All_Valves_Ablated", route_a_full4 | route_c_hubs, route_b_edges),
        ]),
    ]

    params = LIFParams(dt=0.1, w_syn=args.w_syn, t_delay=args.t_delay)
    n_steps = int(round(args.probe_ms / params.dt))
    sec = args.probe_ms / 1000.0

    # Cache fixed CSR tensors across conditions to avoid rebuilding identical matrices
    csr_cache: dict[str, torch.Tensor] = {}
    all_report: dict[str, Any] = {}

    print(
        f"=== Arc 3A exp_a3_04: Multimodal Bilateral 3-Route (B={B}, N/arm={n_arm}, "
        f"sens_KCs={len(sens_kcs)}, HCG={args.hcg_peak_hz:.0f}Hz, J={args.hj_peak_hz:.0f}Hz, "
        f"EPG={args.epg_peak_hz:.0f}Hz@{args.epg_angle_deg:+.0f}°, direct_FC2=0.0Hz) ==="
    )

    with torch.no_grad():
        run_idx = 0
        for cname, o_l, o_r, v_l, v_r, reg_list in conditions:
            active_in, rates_kb = build_pvec(o_l, o_r, v_l, v_r)
            cond_res: dict[str, Any] = {}
            print(f"\n--- Condition: {cname} (odor={o_l:.0f}L/{o_r:.0f}R Hz, vis={v_l:.0f}L/{v_r:.0f}R Hz) ---")
            for reg_name, z_pre, z_edges in reg_list:
                if reg_name not in csr_cache:
                    csr_cache[reg_name] = _build_fixed_csr(
                        pre_arr, post_arr, cnt_arr, args.w_syn, N, plastic_mask, z_pre, z_edges, args.device
                    )
                W_fix = csr_cache[reg_name]
                pe.weights.copy_(w_arm_mat)
                sim = LIFSimulator(N, B, W_fix, params=params, plastic_edges=pe, device=args.device, seed=args.seed + run_idx * 101)
                apl = GradedAPLFeedback(
                    N, B, apl_l, apl_r, kc_idx, conn_raw.csr_pre, conn_raw.csr_post, conn_raw.csr_counts,
                    w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=params.dt, device=args.device,
                )
                sim.reset_state()
                apl.reset()
                poi_idx, poi_probs = sim.configure_poisson_inputs(active_in, rates_kb, zero_refractory_on_active=True)
                spk_counts = torch.zeros((N, B), dtype=torch.int32, device=args.device)
                for _ in range(n_steps):
                    apl.inject_into_g(sim.g)
                    spk = sim.step(poi_idx, poi_probs)
                    apl.update(spk)
                    spk_counts.add_(spk.int())
                run_idx += 1

                sc = spk_counts.float().cpu().numpy() / sec
                reg_res: dict[str, dict[str, list[float]]] = {}
                for ai, arm in enumerate(ARMS):
                    sl = slice(ai * n_arm, (ai + 1) * n_arm)
                    entry: dict[str, list[float]] = {
                        "dna02_diff": (sc[dna02_l, sl] - sc[dna02_r, sl]).tolist(),
                        "dna02_l": sc[dna02_l, sl].tolist(),
                        "dna02_r": sc[dna02_r, sl].tolist(),
                        "dna03_diff": (sc[dna03_l, sl].mean(0) - sc[dna03_r, sl].mean(0)).tolist() if dna03_l and dna03_r else [],
                        "pfl3_l": sc[pfl3_l, sl].mean(0).tolist() if pfl3_l else [],
                        "pfl3_r": sc[pfl3_r, sl].mean(0).tolist() if pfl3_r else [],
                        "fc2_ab": sc[fc2_ab, sl].mean(0).tolist() if fc2_ab else [],
                        "fc2_c": sc[fc2_c, sl].mean(0).tolist() if fc2_c else [],
                        "fb4o": sc[fb4o, sl].mean(0).tolist() if fb4o else [],
                        "fb4x": sc[fb4x, sl].mean(0).tolist() if fb4x else [],
                        "fb5ab": sc[fb5ab, sl].mean(0).tolist() if fb5ab else [],
                        "fb4n": sc[fb4n, sl].mean(0).tolist() if fb4n else [],
                        "lal051": sc[LAL051_IDX, sl].mean(0).tolist(),
                        "cre011": sc[CRE011_IDX, sl].mean(0).tolist(),
                        "mbon_pam": sc[mbon_pam, sl].mean(0).tolist(),
                        "mbon_ppl1": sc[mbon_ppl1, sl].mean(0).tolist(),
                    }
                    for vn in VALVE_MBON_NAMES:
                        vidx = valve_mbons[vn]
                        entry[vn.lower()] = sc[vidx, sl].mean(0).tolist() if vidx else []
                    reg_res[arm] = entry

                rvs = _welch_stats(reg_res["Real_Reward"]["dna02_diff"], reg_res["Real_Shock"]["dna02_diff"])
                rvo = _welch_stats(reg_res["Real_Reward"]["dna02_diff"], reg_res["Ortho_Shuf_Reward"]["dna02_diff"])
                g3 = (rvs["p"] < 0.01) and (abs(rvs["d"]) >= 0.8)
                print(
                    f"  [{reg_name:25s}] Rew-Shk={rvs['delta']:+6.2f} Hz (d={rvs['d']:+.2f}, p={rvs['p']:.2e}) | "
                    f"Rew-Ortho={rvo['delta']:+6.2f} Hz (d={rvo['d']:+.2f}, p={rvo['p']:.2e}) | G_A3_3={'PASS' if g3 else 'FAIL'}"
                )
                print(
                    f"      FC2ab={np.mean(reg_res['Real_Shock']['fc2_ab']):.1f}/{np.mean(reg_res['Real_Reward']['fc2_ab']):.1f} | "
                    f"4X={np.mean(reg_res['Real_Shock']['fb4x']):.1f}/{np.mean(reg_res['Real_Reward']['fb4x']):.1f} "
                    f"5AB={np.mean(reg_res['Real_Shock']['fb5ab']):.1f}/{np.mean(reg_res['Real_Reward']['fb5ab']):.1f} | "
                    f"m22={np.mean(reg_res['Real_Shock']['mbon22']):.1f}/{np.mean(reg_res['Real_Reward']['mbon22']):.1f} "
                    f"m26={np.mean(reg_res['Real_Shock']['mbon26']):.1f}/{np.mean(reg_res['Real_Reward']['mbon26']):.1f} "
                    f"m30={np.mean(reg_res['Real_Shock']['mbon30']):.1f}/{np.mean(reg_res['Real_Reward']['mbon30']):.1f}"
                )
                cond_res[reg_name] = {
                    "arms": reg_res,
                    "welch_reward_vs_shock": rvs,
                    "welch_reward_vs_ortho": rvo,
                    "gate_G_A3_3": "PASS" if g3 else "FAIL",
                }
                del sim, apl
                torch.cuda.empty_cache()

            all_report[cname] = {
                "odor_hz_LR": [o_l, o_r],
                "vis_hz_LR": [v_l, v_r],
                "regimes": cond_res,
            }

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "connectome_version": "flywire_v783",
        "wall_sec": time.perf_counter() - t0,
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "odor_L": ODOR_L,
        "odor_R": ODOR_R,
        "vis_L": VIS_L,
        "vis_R": VIS_R,
        "sens_kc_count": int(len(sens_kcs)),
        "hcg_peak_hz": args.hcg_peak_hz,
        "hj_peak_hz": args.hj_peak_hz,
        "epg_peak_hz": args.epg_peak_hz,
        "goal_col": args.goal_col,
        "epg_angle_deg": args.epg_angle_deg,
        "w_low": args.w_low,
        "w_high": args.w_high,
        "probe_ms": args.probe_ms,
        "n_per_arm": n_arm,
        "direct_fc2_poisson_hz": 0.0,
        "conditions": all_report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {args.out} ({payload['wall_sec']:.1f}s, {payload['peak_vram_mb']:.0f} MB VRAM)")


if __name__ == "__main__":
    main()
