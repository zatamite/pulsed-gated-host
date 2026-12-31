"""Volume 4 Seeded 30x30 Pairwise Nonlinear Synergy & Conflict Matrix (Local RTX).

24 canonical cross-domain hubs + top 6 brand-new nonlinear winners discovered by
`exp_v4_00_local_fast_atlas.json` (`task-8701`):
  - `DNge035` (vPR6 = 4.52 Hz, woke vPR6 under 100% strict NT_HYGIENE!)
  - `DNpe050` (vPR6 = 2.79 Hz, 2nd DN to wake vPR6!)
  - `DNge037` (walk_stance = 10.15 Hz, #1 walking DN in the entire brain!)
  - `DNge178` (T1_groom_ratio = 16.00x, 2x cleaner than DNg12!)
  - `DNge080` (MN9 = 139.2 Hz, #1 feeding DN!)
  - `DNp06`   (TTMn = 23.46 Hz, beats GF on jump MN!)

Total = 435 unique pairs + 30 singles + 1 baseline = 466 conditions x n_reps=2 = 932 brains
      = 8 packed batches at B=128 (800 ms, ~23-25 min RTX 5070 Ti).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from exp_v4_00_471dn_nonlinear_atlas import (
    ALPHA_RIN,
    DEFAULT_DUR_MS,
    DELTA_G_SFA,
    GE,
    GI,
    STIM_HZ,
    _build_rosters,
    _run_condition_batches,
    _scale_csr_rows_by_motor_rin,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_01_30x30_seeded_pairs.json"

SEEDED_30 = [
    # 24 canonical cross-domain hubs
    "LPLC2", "LC4", "LB3bc_sugar", "LB1ad_bitter", "BM_InOm", "LC10a",
    "CO_stance", "CO_swing", "PFL3", "DNa02", "MBON_approach", "MBON_avoid",
    "EPG", "oDN1_DNg97", "BDN2_DNg100", "DNg52", "DNg16", "DNg12_all",
    "MDN", "aDN", "P1_strict", "pIP10", "dPR1", "vPR6",
    # 6 brand-new task-8701 nonlinear winners
    "DNge035", "DNpe050", "DNge037", "DNge178", "DNge080", "DNp06",
]

TARGETS = (
    "walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "GF", "TTMn",
    "MN9", "DNa02_RL", "wing_steering_MNs", "dPR1", "vPR6",
    "vPR6_vm_mv", "Delta7_vm_mv", "MDN", "pop_hz",
)

N_REPS = 2
BATCH_SIZE = 128


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[V4.01 Seeded 30x30] Loading MaleCNS v1.0 min_w=1 + seeded 30 rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, rate_pools, vm_pools = _build_rosters(raw, ro_v3)

    mod_map: dict[str, np.ndarray] = {}
    for nm in SEEDED_30:
        if nm in core_mods and len(core_mods[nm]) > 0:
            mod_map[nm] = core_mods[nm]
        elif nm in bilat_dn and len(bilat_dn[nm]) > 0:
            mod_map[nm] = bilat_dn[nm]
        else:
            raise KeyError(f"Seeded module missing: {nm}")
    assert len(mod_map) == 30 and len(set(SEEDED_30)) == 30

    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    rate_pools_t = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in rate_pools.items()}
    vm_pools_t = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in vm_pools.items()}
    n = int(raw["n_neurons"])
    sfa_idx = ro_v3["vnc_sfa_idx"]

    specs: list[tuple[str, np.ndarray, float]] = [("BASE", np.zeros(0, dtype=np.int64), 0.0)]
    for nm in SEEDED_30:
        specs.append((f"S::{nm}", mod_map[nm], STIM_HZ))
    pair_list: list[tuple[str, str]] = []
    for i in range(len(SEEDED_30)):
        for j in range(i + 1, len(SEEDED_30)):
            a, b = SEEDED_30[i], SEEDED_30[j]
            pair_list.append((a, b))
            u = np.unique(np.concatenate([mod_map[a], mod_map[b]]))
            specs.append((f"P::{a}+{b}", u, STIM_HZ))

    print(f"[V4.01 Seeded 30x30] {len(specs)} conditions ({len(pair_list)} pairs) × {N_REPS} reps = {len(specs)*N_REPS} brains (B={BATCH_SIZE}, {DEFAULT_DUR_MS:.0f} ms)...", flush=True)
    res, dt_s = _run_condition_batches(
        "SEEDED_30x30", specs, N_REPS, BATCH_SIZE, DEFAULT_DUR_MS,
        n, csrs, sfa_idx, rate_pools_t, vm_pools_t, dev, 4600, checkpoint_path=OUT_JSON,
    )
    means = {k: {mk: float(v.mean()) for mk, v in d.items()} for k, d in res.items()}
    base = means["BASE"]

    synergies_pos: dict[str, list[dict[str, Any]]] = {t: [] for t in TARGETS}
    conflicts_neg: dict[str, list[dict[str, Any]]] = {t: [] for t in TARGETS}
    pairs_out: dict[str, Any] = {}
    for a, b in pair_list:
        pk, sa, sb = f"P::{a}+{b}", f"S::{a}", f"S::{b}"
        rec: dict[str, Any] = {}
        for t in TARGETS:
            rab, ra, rb = means[pk][t], means[sa][t], means[sb][t]
            syn = rab - (ra + rb - base[t])
            rec[t] = {"pair": round(rab, 3), "a": round(ra, 3), "b": round(rb, 3), "synergy": round(syn, 3)}
            item = {"a": a, "b": b, "pair": round(rab, 3), "a_val": round(ra, 3), "b_val": round(rb, 3), "synergy": round(syn, 3)}
            if syn > 0:
                synergies_pos[t].append(item)
            elif syn < 0:
                conflicts_neg[t].append(item)
        pairs_out[f"{a}+{b}"] = rec

    top_syn = {t: sorted(v, key=lambda x: -x["synergy"])[:12] for t, v in synergies_pos.items()}
    top_conf = {t: sorted(v, key=lambda x: x["synergy"])[:12] for t, v in conflicts_neg.items()}

    out = {
        "schema_version": "v4_01_30x30_seeded_pairs_v1",
        "dataset": "malecns_v1.0_traced_only",
        "params": {"ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "stim_hz": STIM_HZ, "dur_ms": DEFAULT_DUR_MS, "n_reps": N_REPS, "batch_size": BATCH_SIZE, "rin_meta": rin_meta},
        "modules_30": SEEDED_30,
        "seeded_from_v4_00": ["DNge035", "DNpe050", "DNge037", "DNge178", "DNge080", "DNp06"],
        "n_pairs": len(pair_list),
        "elapsed_sec": round(dt_s, 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "baseline_means": {k: round(v, 4) for k, v in base.items()},
        "singles_means": {nm: {t: round(means[f"S::{nm}"][t], 3) for t in TARGETS} for nm in SEEDED_30},
        "top_synergies": top_syn,
        "top_conflicts": top_conf,
        "pairs": pairs_out,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V4.01 Seeded 30x30] Saved -> {OUT_JSON} ({dt_s:.1f}s)", flush=True)
    for t in ("walk_stance_hz", "T1_groom_ratio", "vPR6", "vPR6_vm_mv", "GF", "MN9", "wing_steering_MNs"):
        print(f"  SYN {t:18s}: {[(x['a']+'+'+x['b'], x['pair'], x['synergy']) for x in top_syn[t][:4]]}", flush=True)
        print(f"  CNF {t:18s}: {[(x['a']+'+'+x['b'], x['pair'], x['synergy']) for x in top_conf[t][:4]]}", flush=True)


if __name__ == "__main__":
    main()
