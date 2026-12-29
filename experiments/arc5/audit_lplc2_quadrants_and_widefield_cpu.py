"""Arc 5 Pure-CPU Structural Audit: Wide-Field Inhibitory Traps & LPLC2 4-Quadrant Geometry.

Runs 100% locally on PC CPU (zero GPU VRAM usage) while RTX executes Stage 2a-bis.

Check A — Wide-field inhibitory trap audit:
  Ranks all GABAergic / glutamatergic presynaptic cell types targeting left-eye
  {T5a, T5b, T5c, T5d, Tm1, Tm2, Tm4, Tm9, LPLC2} by outgoing synapses per single
  presynaptic neuron. Flags giant single-/few-neuron hubs (n_pre_cells <= 4 AND
  syn_per_pre_cell > 500) that behave like APL/CT1 in a point-LIF soma.

Check B — T5a-d -> LPLC2 4-quadrant outward-expansion geometry (Klapoetke et al. 2017):
  For every left-eye LPLC2 neuron receiving T5 inputs, computes its synapse-weighted
  dendritic center (u_lp, v_lp) and the mean relative vector (u_t5 - u_lp, v_t5 - v_lp)
  for each subtype T5a, T5b, T5c, T5d using real published FlyWire v783 weights.
  Tests whether opposite-axis subtypes (T5a vs T5b, T5c vs T5d) segregate into
  opposite spatial quadrants around each LPLC2 center.

Saves:
  - results/arc5/audit_lplc2_quadrants_and_widefield_cpu.json
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "flywire"
AUDIT_JSON = REPO_ROOT / "results" / "arc5" / "audit_optic_lobe_foundation.json"
OUT_JSON = REPO_ROOT / "results" / "arc5" / "audit_lplc2_quadrants_and_widefield_cpu.json"

T5_TYPES = ["T5a", "T5b", "T5c", "T5d"]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Arc 5 Pure-CPU Structural Audit: Wide-Field Traps & LPLC2 4-Quadrant Geometry ===")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    inv = audit["v783_inventory"]
    ret = audit["v783_left_eye_retinotopy"]

    df_comp = pd.read_csv(DATA_DIR / "Completeness_783.csv", index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    tsv = pd.read_csv(
        DATA_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "side", "top_nt"],
        low_memory=False,
    )
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str)))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    con = pd.read_parquet(DATA_DIR / "Connectivity_783.parquet")
    pre = con["Presynaptic_Index"].to_numpy(np.int32)
    post = con["Postsynaptic_Index"].to_numpy(np.int32)
    cnt = np.abs(con["Excitatory x Connectivity"].to_numpy(np.float32))

    # =========================================================================
    # CHECK A: Wide-field inhibitory hub trap audit
    # =========================================================================
    target_cts = {"T5a", "T5b", "T5c", "T5d", "Tm1", "Tm2", "Tm4", "Tm9", "LPLC2"}
    left_targets = np.array(
        [i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") in target_cts and id_to_side.get(r) == "left"],
        dtype=np.int32,
    )
    m_tgt = np.isin(post, left_targets)
    p_pre = pre[m_tgt]
    p_post = post[m_tgt]
    p_cnt = cnt[m_tgt]

    pre_ct_arr = [id_to_ct.get(idx_to_rid[int(i)], "") for i in p_pre]
    pre_nt_arr = [id_to_nt.get(idx_to_rid[int(i)], "") for i in p_pre]
    post_ct_arr = [id_to_ct.get(idx_to_rid[int(i)], "") for i in p_post]

    df_in = pd.DataFrame({
        "pre_idx": p_pre,
        "pre_ct": pre_ct_arr,
        "pre_nt": pre_nt_arr,
        "post_idx": p_post,
        "post_ct": post_ct_arr,
        "syn": p_cnt,
    })
    df_inh = df_in[df_in["pre_nt"].isin(["gaba", "glutamate"]) & (df_in["pre_ct"] != "")]

    grp = df_inh.groupby(["pre_ct", "pre_nt"]).agg(
        n_pre_cells=("pre_idx", "nunique"),
        n_post_cells=("post_idx", "nunique"),
        n_edges=("syn", "count"),
        total_syn=("syn", "sum"),
    ).reset_index()
    grp["syn_per_pre_cell"] = grp["total_syn"] / grp["n_pre_cells"].clip(lower=1)
    grp["post_per_pre_cell"] = grp["n_post_cells"] / grp["n_pre_cells"].clip(lower=1)
    grp["is_giant_hub_flag"] = (grp["n_pre_cells"] <= 4) & (grp["syn_per_pre_cell"] > 500.0)
    grp = grp.sort_values("syn_per_pre_cell", ascending=False)

    top_inh_rows = grp.head(25).to_dict(orient="records")
    flagged_hubs = grp[grp["is_giant_hub_flag"]].to_dict(orient="records")
    print(f"\n[CHECK A] Flagged giant inhibitory hubs (n_pre<=4 & syn/pre>500): {len(flagged_hubs)}")
    for row in top_inh_rows[:12]:
        flag = "  <-- GIANT HUB" if row["is_giant_hub_flag"] else ""
        print(
            f"  {row['pre_ct']:10s} ({row['pre_nt']:9s}) | n_pre={int(row['n_pre_cells']):4d} | "
            f"n_post={int(row['n_post_cells']):4d} | total_syn={row['total_syn']:8.0f} | "
            f"syn/pre={row['syn_per_pre_cell']:8.1f}{flag}"
        )

    # Also break down top targets for every flagged hub
    flagged_breakdowns: dict[str, Any] = {}
    for row in flagged_hubs:
        ct = row["pre_ct"]
        sub = df_inh[df_inh["pre_ct"] == ct].groupby("post_ct")["syn"].sum().sort_values(ascending=False)
        flagged_breakdowns[ct] = {str(k): float(v) for k, v in sub.items()}

    # =========================================================================
    # CHECK B: T5a-d -> LPLC2 4-quadrant outward-expansion geometry
    # =========================================================================
    t5_uv: dict[int, tuple[float, float, str]] = {}
    for st in T5_TYPES:
        for r in ret["t5_left_uv"][st]:
            t5_uv[int(r[0])] = (float(r[1]), float(r[2]), st)

    lplc2_l = set(int(i) for i in inv["LPLC2"]["left_idx"])
    m_t5_lp = np.isin(pre, np.fromiter(t5_uv.keys(), dtype=np.int32)) & np.isin(post, list(lplc2_l))

    lp_edges: dict[int, list[tuple[str, float, float, float]]] = {}
    for pr, po, w in zip(pre[m_t5_lp], post[m_t5_lp], cnt[m_t5_lp]):
        u, v, st = t5_uv[int(pr)]
        lp_edges.setdefault(int(po), []).append((st, u, v, float(w)))

    rel_vecs: dict[str, list[tuple[float, float]]] = {st: [] for st in T5_TYPES}
    syn_by_st = {st: 0.0 for st in T5_TYPES}
    for lp_i, edges in lp_edges.items():
        tw = sum(e[3] for e in edges)
        if tw <= 0:
            continue
        u_lp = sum(e[1] * e[3] for e in edges) / tw
        v_lp = sum(e[2] * e[3] for e in edges) / tw
        by_st_w: dict[str, float] = {}
        by_st_du: dict[str, float] = {}
        by_st_dv: dict[str, float] = {}
        for st, u, v, w in edges:
            syn_by_st[st] += w
            by_st_w[st] = by_st_w.get(st, 0.0) + w
            by_st_du[st] = by_st_du.get(st, 0.0) + (u - u_lp) * w
            by_st_dv[st] = by_st_dv.get(st, 0.0) + (v - v_lp) * w
        for st in by_st_w:
            rel_vecs[st].append((by_st_du[st] / by_st_w[st], by_st_dv[st] / by_st_w[st]))

    st_summary: dict[str, Any] = {}
    print(f"\n[CHECK B] T5a-d -> LPLC2_L geometry ({len(lp_edges)}/{len(lplc2_l)} LPLC2_L cells receive mapped T5 input):")
    for st in T5_TYPES:
        arr = np.asarray(rel_vecs[st], dtype=np.float64)
        mu, mv = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        su, sv = float(arr[:, 0].std(ddof=1)), float(arr[:, 1].std(ddof=1))
        ang_deg = math.degrees(math.atan2(mv, mu))
        mag = math.hypot(mu, mv)
        st_summary[st] = {
            "n_lplc2_receiving": int(len(arr)),
            "total_syn": float(syn_by_st[st]),
            "mean_du": mu,
            "mean_dv": mv,
            "sd_du": su,
            "sd_dv": sv,
            "mean_mag": mag,
            "angle_deg": ang_deg,
        }
        print(f"  {st}: n={len(arr):2d}, total_syn={syn_by_st[st]:6.0f}, mean(du,dv)=({mu:+.4f}, {mv:+.4f}), |r|={mag:.4f}, angle={ang_deg:+6.1f} deg")

    # Angular separation between opposite pairs (a vs b, c vs d) and orthogonal pairs
    def _angle_diff(st1: str, st2: str) -> float:
        a1 = math.radians(st_summary[st1]["angle_deg"])
        a2 = math.radians(st_summary[st2]["angle_deg"])
        dot = max(-1.0, min(1.0, math.cos(a1) * math.cos(a2) + math.sin(a1) * math.sin(a2)))
        return math.degrees(math.acos(dot))

    def _pair_sep_test(st1: str, st2: str) -> dict[str, float]:
        a1 = np.asarray(rel_vecs[st1], dtype=np.float64)
        a2 = np.asarray(rel_vecs[st2], dtype=np.float64)
        pu = float(sp_stats.ttest_ind(a1[:, 0], a2[:, 0], equal_var=False).pvalue)
        pv = float(sp_stats.ttest_ind(a1[:, 1], a2[:, 1], equal_var=False).pvalue)
        return {"angle_diff_deg": _angle_diff(st1, st2), "p_du": pu, "p_dv": pv}

    pair_tests = {
        "T5a_vs_T5b": _pair_sep_test("T5a", "T5b"),
        "T5c_vs_T5d": _pair_sep_test("T5c", "T5d"),
        "T5a_vs_T5c": _pair_sep_test("T5a", "T5c"),
        "T5b_vs_T5d": _pair_sep_test("T5b", "T5d"),
    }
    print("  Opposite-pair angular separations:",
          f"T5a-T5b={pair_tests['T5a_vs_T5b']['angle_diff_deg']:.1f} deg (p_du={pair_tests['T5a_vs_T5b']['p_du']:.2e}, p_dv={pair_tests['T5a_vs_T5b']['p_dv']:.2e}), "
          f"T5c-T5d={pair_tests['T5c_vs_T5d']['angle_diff_deg']:.1f} deg (p_du={pair_tests['T5c_vs_T5d']['p_du']:.2e}, p_dv={pair_tests['T5c_vs_T5d']['p_dv']:.2e})")

    out = {
        "experiment": "audit_lplc2_quadrants_and_widefield_cpu",
        "connectome": "flywire_v783_minw1",
        "device": "cpu_local_only",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0),
        "check_a_widefield_inhibitory": {
            "n_flagged_giant_hubs": len(flagged_hubs),
            "flagged_hubs": flagged_hubs,
            "flagged_target_breakdowns": flagged_breakdowns,
            "top_25_by_syn_per_pre_cell": top_inh_rows,
        },
        "check_b_lplc2_quadrants": {
            "n_lplc2_left_total": len(lplc2_l),
            "n_lplc2_left_receiving_t5": len(lp_edges),
            "subtype_relative_vectors": st_summary,
            "pair_separation_tests": pair_tests,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} in {out['wall_sec']:.1f} s")


if __name__ == "__main__":
    main()
