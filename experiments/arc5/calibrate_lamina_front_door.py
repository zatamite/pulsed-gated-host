"""Arc 5 Front-Door Calibration: Non-Spiking Graded Lamina (L2/L3) Drive Rates.

ZERO connectome weight edits (W_csr 100% real published FlyWire v783, min_w=1 intact,
w_syn=0.275, @torch.no_grad()). Early lamina monopolar cells (L2, L3) are non-spiking
graded neurons in vivo; in a point-LIF simulator they must be mapped to Poisson input
rates scaled to their anatomical fan-out into Tm1/2/4 vs Tm9:
  - L2 -> Tm1: 104.1 syn/cell (Tm2: 90.5, Tm4: 50.8)
  - L3 -> Tm9:  17.2 syn/cell (6.06x lower than L2 -> Tm1)

Sweeps a 3 x 4 grid (B=12 lanes in ONE 1.0 s batched forward pass on a +u moving bar):
  - L2_sustained_hz in [250, 400, 550]  (r2 = L2_sust * (1.0 * dark2 + 0.8 * edge_on))
  - L3_hz           in [600, 900, 1200, 1500]  (r3 = L3_hz * dark3)

Saves full calibration grid, exact anatomical synapse ratios, and selected operating
point to results/arc5/calibrate_lamina_front_door.json.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("", "experiments/arc3", "experiments/arc4", "experiments/arc5"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import ct1_local
import riverbed_v4 as rv4
from src.connectome import load_flywire_version
from src.neurons import LIFParams, LIFSimulator

OUT_DIR = REPO_ROOT / "results" / "arc5"
AUDIT_JSON = OUT_DIR / "audit_optic_lobe_foundation.json"
OUT_JSON = OUT_DIR / "calibrate_lamina_front_door.json"

T5_TYPES = ct1_local.T5_TYPES
TM_TYPES = ["Tm1", "Tm2", "Tm4", "Tm9"]

L2_SUST_GRID = [250.0, 400.0, 550.0]
L3_GRID = [600.0, 900.0, 1200.0, 1500.0]
L2_EDGE_GAIN = 0.80
BAR_HALF_W = 0.18
BAR_SPEED = 0.75
DUR_MS = 1000.0
CHUNK_STEPS = 200  # 20 ms
CT1_GAIN = 0.25


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Arc 5 Lamina Front-Door Calibration (B=12, W_csr UNTOUCHED, {device}) ===")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    ret = audit["v783_left_eye_retinotopy"]
    l2_arr = np.asarray(ret["l2_left_uv"], dtype=np.float64)
    l3_arr = np.asarray(ret["l3_left_uv"], dtype=np.float64)
    l2_idx, l2_u = l2_arr[:, 0].astype(np.int64), l2_arr[:, 1]
    l3_idx, l3_u = l3_arr[:, 0].astype(np.int64), l3_arr[:, 1]
    lplc2_l = list(audit["v783_inventory"]["LPLC2"]["left_idx"])

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l, apl_r = mb["apl_by_side"]["apl_left"]["idx"], mb["apl_by_side"]["apl_right"]["idx"]
    conn = load_flywire_version(
        data_dir,
        version="783",
        w_syn=0.275,
        device=device,
        zero_out_pre_indices=[apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX],
        repair_al_nt_signs=True,
    )
    N = conn.n_neurons
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(
        data_dir / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "side", "top_nt"],
        low_memory=False,
    )
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    # Exact anatomical L2 -> Tm1/2/4 vs L3 -> Tm9 synapse counts per postsynaptic left-eye cell
    anat: dict[str, Any] = {}
    for pre_ct, post_ct in [("L2", "Tm1"), ("L2", "Tm2"), ("L2", "Tm4"), ("L3", "Tm9")]:
        post_cells = np.array([i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r) == post_ct and id_to_side.get(r) == "left"], dtype=np.int32)
        pre_cells = set(i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r) == pre_ct)
        m_post = np.isin(post_r, post_cells)
        m_pre = np.isin(pre_r, list(pre_cells))
        tot_syn = float(np.abs(cnt_r[m_post & m_pre]).sum())
        anat[f"{pre_ct}->{post_ct}"] = {
            "n_post_left": int(len(post_cells)),
            "total_syn": tot_syn,
            "syn_per_post_cell": tot_syn / max(len(post_cells), 1),
        }
    syn_ratio = anat["L2->Tm1"]["syn_per_post_cell"] / max(anat["L3->Tm9"]["syn_per_post_cell"], 1e-6)
    print(
        f"  Anatomical syn/cell: L2->Tm1={anat['L2->Tm1']['syn_per_post_cell']:.2f}, "
        f"L2->Tm2={anat['L2->Tm2']['syn_per_post_cell']:.2f}, "
        f"L2->Tm4={anat['L2->Tm4']['syn_per_post_cell']:.2f}, "
        f"L3->Tm9={anat['L3->Tm9']['syn_per_post_cell']:.2f} "
        f"(L2->Tm1 / L3->Tm9 ratio = {syn_ratio:.2f}x)"
    )

    tm_uv = ct1_local.build_left_eye_tm_uv(pre_r, post_r, cnt_r, idx_to_rid, id_to_ct, id_to_side, l2_arr, l3_arr, tuple(TM_TYPES))
    tau_vec, _ = ct1_local.build_biophysical_tau_vec(idx_to_rid, id_to_ct, device)

    grid = [(l2s, l3r) for l2s in L2_SUST_GRID for l3r in L3_GRID]
    B = len(grid)
    l2_grid = np.array([g[0] for g in grid], dtype=np.float32)[None, :]
    l3_grid = np.array([g[1] for g in grid], dtype=np.float32)[None, :]

    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    sim = LIFSimulator(N, B, conn.W_csr, params=lif, device=device, seed=777, tau_m_vec=tau_vec)
    apl = rv4.FullConnectomeGradedAPL(N, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)
    ct1 = ct1_local.ColumnLocalCT1(
        B, pre_r, post_r, cnt_r, tm_uv, ret["t5_left_uv"],
        w_syn=lif.w_syn, dt=lif.dt, tau_ct1=10.0, tau_syn=lif.tau_syn,
        sigma=0.08, r_col=0.16, ct1_gain=CT1_GAIN, device=device,
    )

    track_t = {
        "L2": torch.from_numpy(l2_idx).to(device=device, dtype=torch.int64),
        "L3": torch.from_numpy(l3_idx).to(device=device, dtype=torch.int64),
        **{tm: torch.tensor(tm_uv[tm]["idx"], dtype=torch.int64, device=device) for tm in TM_TYPES},
        **{st: torch.tensor([int(r[0]) for r in ret["t5_left_uv"][st]], dtype=torch.int64, device=device) for st in T5_TYPES},
        "LPLC2_L": torch.tensor(lplc2_l, dtype=torch.int64, device=device),
    }
    poi_all = torch.cat([track_t["L2"], track_t["L3"]], dim=0)
    n2, n3 = len(l2_idx), len(l3_idx)
    ns = int(round(DUR_MS / lif.dt))

    sim.reset_state(); apl.reset(); ct1.reset()
    prev_d2 = np.zeros(n2, dtype=np.float32)
    cnts = {k: torch.zeros(B, device=device) for k in track_t}
    g_t5_acc = torch.zeros(B, device=device)
    g_tm9_acc = torch.zeros(B, device=device)

    for c0 in range(0, ns, CHUNK_STEPS):
        t_s = ((c0 + CHUNK_STEPS * 0.5) * lif.dt) / 1000.0
        pos = -0.375 + BAR_SPEED * t_s  # centered sweep across [-0.375, +0.375] during 1.0 s
        d2 = (np.abs(l2_u - pos) < BAR_HALF_W).astype(np.float32)
        d3 = (np.abs(l3_u - pos) < BAR_HALF_W).astype(np.float32)
        edge_on = np.clip(d2 - prev_d2, 0.0, 1.0)
        prev_d2 = d2

        r2 = (d2 + L2_EDGE_GAIN * edge_on)[:, None] * l2_grid
        r3 = d3[:, None] * l3_grid
        rates = torch.from_numpy(np.concatenate([r2, r3], axis=0)).to(device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        n_c = min(CHUNK_STEPS, ns - c0)
        for _ in range(n_c):
            apl.inject_into_g(sim.g)
            ct1.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            ct1.update(spk)
            sf = spk.to(torch.float32)
            for k, t_i in track_t.items():
                cnts[k].add_(sf.index_select(0, t_i).mean(0))
        g_t5_acc.add_(ct1.g_eq[ct1.tgt_is_t5_t].mean(0) * n_c)
        g_tm9_acc.add_(ct1.g_eq[ct1.tgt_is_tm9_t].mean(0) * n_c)

    t_sec = DUR_MS / 1000.0
    rows: list[dict[str, Any]] = []
    print("\n  L2_sust | L3_hz |  L2   L3 | Tm1  Tm2  Tm4  Tm9 |  T5a   T5b   T5c   T5d | T5avg | LPLC2 | gCT1(T5/Tm9) | Tm9/Tm1")
    for b, (l2s, l3r) in enumerate(grid):
        rec: dict[str, Any] = {
            "lane": b,
            "l2_sustained_hz": float(l2s),
            "l3_hz": float(l3r),
            "l3_over_l2_rate_ratio": float(l3r / l2s),
        }
        for k in track_t:
            rec[f"{k}_hz"] = float((cnts[k][b] / t_sec).item())
        rec["T5_mean_hz"] = float(np.mean([rec[f"{st}_hz"] for st in T5_TYPES]))
        rec["tm9_over_tm1"] = float(rec["Tm9_hz"] / max(rec["Tm1_hz"], 1e-6))
        rec["g_ct1_t5_mV"] = float((g_t5_acc[b] / ns).item())
        rec["g_ct1_tm9_mV"] = float((g_tm9_acc[b] / ns).item())
        rows.append(rec)
        print(
            f"  {l2s:7.0f} | {l3r:5.0f} | {rec['L2_hz']:4.1f} {rec['L3_hz']:4.1f} | "
            f"{rec['Tm1_hz']:4.1f} {rec['Tm2_hz']:4.1f} {rec['Tm4_hz']:4.1f} {rec['Tm9_hz']:4.1f} | "
            f"{rec['T5a_hz']:5.2f} {rec['T5b_hz']:5.2f} {rec['T5c_hz']:5.2f} {rec['T5d_hz']:5.2f} | "
            f"{rec['T5_mean_hz']:5.2f} | {rec['LPLC2_L_hz']:5.2f} | {rec['g_ct1_t5_mV']:+5.2f}/{rec['g_ct1_tm9_mV']:+5.2f} | {rec['tm9_over_tm1']:5.2f}x"
        )

    # Select single cleanest, lowest-drive operating point:
    #   1. Tm9 balanced with Tm1 (0.4 <= Tm9/Tm1 <= 2.0)
    #   2. T5_mean in physiological regime (5.0 <= T5_mean <= 35.0 Hz trial-mean)
    candidates = [r for r in rows if 0.4 <= r["tm9_over_tm1"] <= 2.0 and 5.0 <= r["T5_mean_hz"] <= 35.0]
    selection_rule = "0.4 <= Tm9/Tm1 <= 2.0 AND 5.0 <= T5_mean <= 35.0 Hz, lowest total (L2_sust + 0.3*L3)"
    if candidates:
        selected = min(candidates, key=lambda r: r["l2_sustained_hz"] + 0.3 * r["l3_hz"])
    else:
        # Fallback diagnostic choice (still flagged cleanly)
        selected = max(rows, key=lambda r: r["T5_mean_hz"])
        selection_rule = "FALLBACK_NO_CANDIDATE_MET_TARGET_BAND (max T5_mean_hz)"

    out = {
        "experiment": "calibrate_lamina_front_door",
        "connectome": "flywire_v783_minw1_W_csr_UNTOUCHED",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "rationale": (
            "L2 and L3 are non-spiking graded lamina monopolar neurons in vivo. In FlyWire v783, "
            "L3->Tm9 has 6.06x fewer anatomical synapses/cell than L2->Tm1 (17.17 vs 104.12). "
            "Scaling only the external Poisson input rates to L2/L3 (leaving W_csr 100% untouched) "
            "calibrates the graded-to-spiking front door so both fast (Tm1/2/4) and slow (Tm9) arms "
            "operate in a balanced physiological spiking regime."
        ),
        "w_csr_modified": False,
        "w_syn_mV": float(lif.w_syn),
        "ct1_gain": float(CT1_GAIN),
        "l2_edge_gain": float(L2_EDGE_GAIN),
        "anatomical_syn_per_cell": anat,
        "anatomical_L2_Tm1_over_L3_Tm9": float(syn_ratio),
        "grid_rows": rows,
        "n_candidates_in_band": len(candidates),
        "selection_rule": selection_rule,
        "selected": selected,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"\n[SELECTED] L2_sust={selected['l2_sustained_hz']:.0f} Hz (edge+{L2_EDGE_GAIN:.1f}x), "
        f"L3={selected['l3_hz']:.0f} Hz (L3/L2={selected['l3_over_l2_rate_ratio']:.2f}x vs anat {syn_ratio:.2f}x) | "
        f"Tm1={selected['Tm1_hz']:.1f} Tm9={selected['Tm9_hz']:.1f} (ratio={selected['tm9_over_tm1']:.2f}x) | "
        f"T5avg={selected['T5_mean_hz']:.2f} Hz | gCT1_T5={selected['g_ct1_t5_mV']:+.2f} mV | "
        f"in_band={len(candidates)} | wall={out['wall_sec']:.1f} s"
    )
    print(f"[DONE] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
