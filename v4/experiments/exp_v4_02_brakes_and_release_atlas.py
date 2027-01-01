"""Volume 4 Companion Library #2: Brakes & Release Silencing Atlas.

Tests muting each of the top 48 inhibitory (GABA/Glu) cell types ranked by total outgoing
inhibitory synapses onto core motor/behavior targets + `AN_all` + `SA_all` = 50 brake hubs
(+ `intact_ctrl` = 51 conditions) across 2 active behavioral contexts:
  - Context A (`walk_context`): `oDN1 + BDN2 (250 Hz)`
  - Context B (`courtship_context`): `P1_strict (150 Hz)`

Total = 102 conditions x n_reps=2 = 204 brains = 2 packed batches of B=104 (800 ms, ~5-6 min RTX).
Runs mandatory inline CUDA parity test verifying 0 spike mismatches vs `V3BiophysicalSimulator`.
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc8", "v2", "v3", "v4", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from exp_v4_00_471dn_nonlinear_atlas import _build_rosters, _derive_metrics, _scale_csr_rows_by_motor_rin
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3Params
from v4.engine.v4_brake_sim import V4PerLaneSilenceSimulator, verify_parity

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_02_brakes_and_release_atlas.json"

GE = 0.0053
GI = 0.0072
DELTA_G_SFA = 0.10
ALPHA_RIN = 0.85
DUR_MS = 800.0
ST0_MS = 150.0
N_REPS = 2


def _select_top_50_brakes(raw: dict[str, Any], ro_v3: dict[str, Any], core_mods: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    nt = raw["node_type"].astype(str)
    node_nt = raw["node_nt"].astype(str)
    n = int(raw["n_neurons"])

    # Core behavioral/motor target union
    tgt_keys = ("ThC_pro", "ThC_ret", "FTi_flex", "FTi_ext", "wing_steering_MNs", "GF", "TTMn", "vPR6", "EPG", "Delta7", "MN9", "aDN", "DNa02")
    tgt_idx = np.unique(np.concatenate([core_mods[k] for k in tgt_keys if k in core_mods and len(core_mods[k]) > 0]))
    tmask = np.zeros(n, dtype=bool)
    tmask[tgt_idx] = True

    pre = raw["pre"]
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    m = tmask[post] & (sc < 0.0) & np.isin(node_nt[pre], ["gaba", "glutamate"])
    p_hit = pre[m]
    w_hit = np.abs(sc[m])

    by_type_syn: dict[str, float] = defaultdict(float)
    by_type_nt: dict[str, str] = {}
    for pi, wi in zip(p_hit, w_hit):
        ty = nt[int(pi)]
        if not ty or ty == "<untyped>":
            continue
        by_type_syn[ty] += float(wi)
        if ty not in by_type_nt:
            by_type_nt[ty] = node_nt[int(pi)]

    top48 = sorted(by_type_syn.items(), key=lambda kv: -kv[1])[:48]
    brakes: list[dict[str, Any]] = []
    for ty, syn in top48:
        idx = np.where(nt == ty)[0].astype(np.int64)
        brakes.append({"name": ty, "nt": by_type_nt[ty], "inh_syn_to_targets": round(syn, 1), "n_neurons": int(len(idx)), "idx": idx})
    brakes.append({"name": "AN_all", "nt": "mixed_ascending", "inh_syn_to_targets": 0.0, "n_neurons": int(len(ro_v3["an_idx"])), "idx": ro_v3["an_idx"]})
    brakes.append({"name": "SA_all", "nt": "mixed_sensory", "inh_syn_to_targets": 0.0, "n_neurons": int(len(ro_v3["sa_idx"])), "idx": ro_v3["sa_idx"]})
    return brakes


@torch.no_grad()
def _run_context_batch(
    ctx_name: str,
    stim_idx: np.ndarray,
    stim_hz: float,
    brakes: list[dict[str, Any]],
    n: int,
    csrs: dict[str, torch.Tensor],
    sfa_idx: np.ndarray,
    rate_pools_t: dict[str, torch.Tensor],
    vm_pools_t: dict[str, torch.Tensor],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    conds = [("intact_ctrl", np.zeros(0, dtype=np.int64))] + [(b["name"], b["idx"]) for b in brakes]
    B = len(conds) * N_REPS
    sil_n_list, sil_b_list = [], []
    for ci, (_, sidx) in enumerate(conds):
        if len(sidx) == 0:
            continue
        for r in range(N_REPS):
            lane = ci * N_REPS + r
            sil_n_list.append(sidx)
            sil_b_list.append(np.full(len(sidx), lane, dtype=np.int64))
    sn_t = torch.from_numpy(np.concatenate(sil_n_list)).to(dev) if sil_n_list else None
    sb_t = torch.from_numpy(np.concatenate(sil_b_list)).to(dev) if sil_b_list else None

    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V4PerLaneSilenceSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=sfa_idx, sil_pairs_n=sn_t, sil_pairs_b=sb_t, device=dev, seed=seed,
    )
    poi_t = torch.tensor(stim_idx, dtype=torch.int64, device=dev)
    rmat = torch.full((len(stim_idx), B), float(stim_hz), dtype=torch.float32, device=dev)
    pi, pp = sim.configure_poisson_inputs(poi_t, rmat, zero_refractory_on_active=True)

    ns = int(round(DUR_MS / params.dt))
    st0 = int(round(ST0_MS / params.dt))
    n_win = max(1, ns - st0)
    dur_s = n_win * params.dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in rate_pools_t}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    vm_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in vm_pools_t}
    for st in range(ns):
        spk = sim.step(pi, pp)
        if st >= st0:
            sf = spk.to(torch.float32)
            pop_acc.add_(sf.mean(0))
            for k, t in rate_pools_t.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))
            for k, t in vm_pools_t.items():
                vm_acc[k].add_(sim.v.index_select(0, t).mean(0))

    cpu_m = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    cpu_m["pop_hz"] = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    for k, v in vm_acc.items():
        cpu_m[k] = (v / float(n_win)).cpu().numpy().astype(np.float64)
    derived = _derive_metrics(cpu_m)

    out_conds: dict[str, Any] = {}
    for ci, (cname, _) in enumerate(conds):
        b0, b1 = ci * N_REPS, (ci + 1) * N_REPS
        out_conds[cname] = {mk: round(float(arr[b0:b1].mean()), 4) for mk, arr in derived.items()}

    base = out_conds["intact_ctrl"]
    release_metrics = ("walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "GF", "TTMn", "wing_steering_MNs", "dPR1", "vPR6", "vPR6_vm_mv", "Delta7_vm_mv", "MN9", "MDN", "pop_hz")
    top_releases: dict[str, list[dict[str, Any]]] = {}
    for mk in release_metrics:
        items = [
            {"brake": cn, "val": round(d[mk], 3), "delta": round(d[mk] - base[mk], 3), "pop_hz": round(d["pop_hz"], 2)}
            for cn, d in out_conds.items() if cn != "intact_ctrl"
        ]
        items.sort(key=lambda x: -x["delta"])
        top_releases[mk] = items[:10]

    del sim
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    dt_s = time.perf_counter() - t0
    print(f"  [{ctx_name}] B={B} done in {dt_s:.1f}s | intact: stance={base['walk_stance_hz']:.2f} dPR1={base['dPR1']:.1f} vPR6={base['vPR6']:.2f}({base['vPR6_vm_mv']:.2f}mV) GF={base['GF']:.2f} pop={base['pop_hz']:.2f}", flush=True)
    for mk in ("walk_stance_hz", "T1_groom_ratio", "vPR6", "vPR6_vm_mv", "dPR1", "GF", "MN9"):
        print(f"    release {mk:16s}: {[(x['brake'], x['delta']) for x in top_releases[mk][:4]]}", flush=True)
    return {"elapsed_sec": round(dt_s, 2), "intact_ctrl": base, "top_releases": top_releases, "conditions": out_conds}


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("[BrakesAtlas] Loading MaleCNS v1.0 min_w=1 + top 50 inhibitory brake hubs...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    _, core_mods, rate_pools, vm_pools = _build_rosters(raw, ro_v3)
    brakes = _select_top_50_brakes(raw, ro_v3, core_mods)
    print(f"  [Brakes] selected={len(brakes)} | top 10: {[(b['name'], b['nt'], b['n_neurons']) for b in brakes[:10]]}", flush=True)

    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    rate_pools_t = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in rate_pools.items()}
    vm_pools_t = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in vm_pools.items()}
    n = int(raw["n_neurons"])
    sfa_idx = ro_v3["vnc_sfa_idx"]

    # Mandatory parity test vs V3BiophysicalSimulator(silence_idx=...)
    walk_stim = np.unique(np.concatenate([ro_v3["dn"]["oDN1"], ro_v3["dn"]["BDN2"]])).astype(np.int64)
    parity = verify_parity(
        n, csrs["W_exc"], csrs["W_inh"], sfa_idx,
        torch.tensor(walk_stim, dtype=torch.int64, device=dev),
        torch.full((len(walk_stim), 1), 250.0, dtype=torch.float32, device=dev),
        brakes[0]["idx"].tolist(), dev, steps=200,
    )
    print(f"  [PARITY PASS] {parity}", flush=True)

    ctx_walk = _run_context_batch("walk_context", walk_stim, 250.0, brakes, n, csrs, sfa_idx, rate_pools_t, vm_pools_t, dev, 4201)
    p1_stim = core_mods["P1_strict"]
    ctx_court = _run_context_batch("courtship_context", p1_stim, 150.0, brakes, n, csrs, sfa_idx, rate_pools_t, vm_pools_t, dev, 4202)

    out = {
        "schema_version": "v4_02_brakes_and_release_atlas_v1",
        "dataset": "malecns_v1.0_traced_only",
        "parity_check": parity,
        "params": {"ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "dur_ms": DUR_MS, "n_reps": N_REPS, "rin_meta": rin_meta},
        "brake_hubs": [{k: v for k, v in b.items() if k != "idx"} for b in brakes],
        "walk_context": ctx_walk,
        "courtship_context": ctx_court,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    mcl.save_json_finite(out, OUT_JSON)
    print(f"[BrakesAtlas] Saved -> {OUT_JSON} (total={out['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
