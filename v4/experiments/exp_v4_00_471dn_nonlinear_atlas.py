"""Volume 4 Milestone V4.0: 471-DN Nonlinear COBA Optogenetic Activation & 30x30 Pairwise Atlas.

Unified script running identically on:
  - Local PC RTX 5070 Ti (`--mode sanity` or `--mode local_fast`, `n_reps=2`, `B=128`)
  - Colab H100 / A100 (`--mode h100_publishable`, auto-tiers `B=512` on >=38GB / `B=256` on >=20GB,
    Part A: ALL 471 bilateral DNs + 58 core modules x n_reps=8 with Welch p & Cohen's d vs baseline;
    Part B: 30x30 curated pairwise nonlinear synergy/conflict matrix, 435 pairs + 30 singles x n_reps=4).

Zero edits to frozen Volumes 1-3 (`src/`, `experiments/`, `results/`, `v2/`, `v3/`, `paper/`, `demo/`).
Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits, zero CPGs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.job52_rosters import LEGS
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

GE = 0.0053
GI = 0.0072
DELTA_G_SFA = 0.10
ALPHA_RIN = 0.85
STIM_HZ = 250.0
DEFAULT_DUR_MS = 800.0
ST0_MS = 150.0

PAIRWISE_30 = [
    "LPLC2", "LC4", "LB3bc_sugar", "LB1ad_bitter", "BM_InOm", "LC10a",
    "CO_stance", "CO_swing", "PFL3", "DNa02", "MBON_approach", "MBON_avoid",
    "EPG", "oDN1_DNg97", "BDN2_DNg100", "DNg52", "DNg16", "DNg12_all",
    "MDN", "aDN", "DNp23", "DNp35", "P1_strict", "pIP10",
    "dPR1", "vPR6", "vMS11", "DNp36", "GF", "pIP1",
]

PAIRWISE_TARGETS = (
    "walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "GF", "TTMn",
    "MN9", "DNa02_RL", "wing_steering_MNs", "vPR6", "vPR6_vm_mv", "MDN", "pop_hz",
)


def _scale_csr_rows_by_motor_rin(raw: dict[str, Any], alpha: float, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device), {"alpha": 0.0, "deg_med": 0.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** alpha, 0.3, 10.0).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha), "deg_med": deg_med,
        "scale_min": float(scale[vm].min()), "scale_med": float(np.median(scale[vm])), "scale_max": float(scale[vm].max()),
    }
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device), meta


def _build_rosters(raw: dict[str, Any], ro_v3: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (bilat_dn_rosters, core_mod_rosters, rate_readout_pools, vm_readout_pools)."""
    id_to_idx = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    ns = raw["node_side"].astype(str)
    nsc = raw["node_superclass"].astype(str)

    j55_p = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
    j59_p = REPO_ROOT / "v3" / "results" / "audit_v3_job59_walk_phase_and_vpr6_mac.json"
    a61_p = REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json"
    j55 = json.loads(j55_p.read_text(encoding="utf-8"))
    j59 = json.loads(j59_p.read_text(encoding="utf-8"))
    a61 = json.loads(a61_p.read_text(encoding="utf-8"))
    bp42 = mcl.load_job42_blueprint()

    def by_type(t: str) -> np.ndarray:
        return np.where(nt == t)[0].astype(np.int64)

    def by_bids(bids: list[int]) -> np.ndarray:
        return np.array(sorted({id_to_idx[int(b)] for b in bids if int(b) in id_to_idx}), dtype=np.int64)

    def pool_mn(suf: str) -> np.ndarray:
        return np.unique(np.concatenate([arr for _, s, arr in ro_v3["mn36_order"] if s == suf])).astype(np.int64)

    j55_r = j55["on_pathway_and_epg_rosters"]["rosters"]
    mb_r = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]
    co_r = a61["part_a_directional_proprio"]["CO"]["directional_bodyId_rosters"]
    p1_bids = j59["part2_stage0_courtship_vpr6_blueprint"]["rosters"]["P1_strict"]["bodyIds"]
    wsteer_idx = mcl.ids_from_records(bp42["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]["wing_steering_MNs"], id_to_idx)
    wpower_idx = np.where((nsc == "vnc_motor") & (np.char.startswith(nt, "DLMn") | np.char.startswith(nt, "DVMn")))[0].astype(np.int64)

    # Auto-discover ALL 471 bilateral descending_neuron types (n>=2, n_L>=1, n_R>=1)
    dn_idx = np.where(nsc == "descending_neuron")[0]
    dn_groups: dict[str, list[int]] = {}
    for i in dn_idx:
        ty = nt[int(i)]
        if ty and ty != "<untyped>":
            dn_groups.setdefault(ty, []).append(int(i))
    bilat_dn: dict[str, np.ndarray] = {}
    for ty in sorted(dn_groups):
        arr = np.asarray(sorted(dn_groups[ty]), dtype=np.int64)
        if len(arr) >= 2 and int((ns[arr] == "L").sum()) >= 1 and int((ns[arr] == "R").sum()) >= 1:
            bilat_dn[ty] = arr

    # 58 canonical core modules
    core_mods: dict[str, np.ndarray] = {
        "L1": by_type("L1"), "L2": by_type("L2"), "L3": by_type("L3"),
        "Mi1": by_type("Mi1"), "Tm3": by_type("Tm3"),
        "T4a": by_type("T4a"), "T4b": by_type("T4b"), "T5a": by_type("T5a"), "T5b": by_type("T5b"),
        "HS": by_bids(j55_r["HS"]["L"] + j55_r["HS"]["R"] + j55_r["HS"]["other"]),
        "DNp15": by_type("DNp15"), "LPLC2": by_type("LPLC2"), "LC4": by_type("LC4"),
        "GF": by_type("DNp01"), "TTMn": by_type("TTMn"),
        "PSI": np.unique(np.concatenate([ro_v3["PSI_L"], ro_v3["PSI_R"]])),
        "DLMn_ab": ro_v3["DLMn_ab"],
        "EPG": by_type("EPG"), "Delta7": by_type("Delta7"),
        "PEN_a": by_type("PEN_a(PEN1)"), "PEN_b": by_type("PEN_b(PEN2)"),
        "PFL3": by_type("PFL3"),
        "R_ring_ER": by_bids(j55_r["R_ring_ER"]["L"] + j55_r["R_ring_ER"]["R"] + j55_r["R_ring_ER"]["other"]),
        "DNa02": by_type("DNa02"), "DNa01": by_type("DNa01"), "DNa03": by_type("DNa03"),
        "KC_gamma": by_bids(mb_r["KC_gamma"]["bodyIds"]),
        "KC_ab": by_bids(mb_r["KC_ab"]["bodyIds"]),
        "MBON_approach": by_bids(mb_r["MBON_approach"]["bodyIds"]),
        "MBON_avoid": by_bids(mb_r["MBON_avoid"]["bodyIds"]),
        "APL": by_type("APL"),
        "LB3bc_sugar": by_bids(mb_r["LB3bc_sugar"]["bodyIds"]),
        "LB1ad_bitter": by_bids(mb_r["LB1ad_bitter"]["bodyIds"]),
        "MN9": by_type("MN9"),
        "BM_InOm": ro_v3["BM_InOm_all"], "aDN": ro_v3["aDN"],
        "oDN1_DNg97": ro_v3["dn"]["oDN1"], "BDN2_DNg100": ro_v3["dn"]["BDN2"],
        "DNg52": ro_v3["extra_dns"]["DNg52"], "DNg16": ro_v3["extra_dns"]["DNg16"],
        "DNg12_all": ro_v3["extra_dns"]["DNg12_all"], "MDN": ro_v3["dn"]["MDN"],
        "CO_stance": by_bids([b for l in LEGS for b in co_r[l]["stance_biased"]]),
        "CO_swing": by_bids([b for l in LEGS for b in co_r[l]["swing_biased"]]),
        "HP_leg": np.unique(np.concatenate([ro_v3["sensory"]["HP"][l] for l in LEGS])),
        "AN_all": ro_v3["an_idx"],
        "ThC_pro": pool_mn("ThC_pro"), "ThC_ret": pool_mn("ThC_ret"),
        "FTi_flex": pool_mn("FTi_flex"), "FTi_ext": pool_mn("FTi_ext"),
        "LC10a": by_type("LC10a"), "P1_strict": by_bids(p1_bids),
        "pIP10": by_type("pIP10"), "dPR1": by_type("dPR1"), "vPR6": by_type("vPR6"),
        "vMS11": by_type("vMS11"), "DNp36": by_type("DNp36"), "wing_steering_MNs": wsteer_idx,
    }
    # Add pairwise DN extra aliases if referenced in PAIRWISE_30
    for nm in ("DNp23", "DNp35", "pIP1"):
        if nm not in core_mods and nm in bilat_dn:
            core_mods[nm] = bilat_dn[nm]

    # 36 disjoint 3-DoF MN pools + 21 named pools = 57 rate readouts (+ 3 sub-threshold V_m = 60 channels total)
    dna02_all = by_type("DNa02")
    rate_pools: dict[str, np.ndarray] = {}
    for leg, suf, arr in ro_v3["mn36_order"]:
        rate_pools[f"{leg}_{suf}"] = arr
    rate_pools.update({
        "GF": by_type("DNp01"), "TTMn": by_type("TTMn"),
        "PSI": np.unique(np.concatenate([ro_v3["PSI_L"], ro_v3["PSI_R"]])),
        "DLMn_ab": ro_v3["DLMn_ab"],
        "P1_strict": by_bids(p1_bids), "pIP10": by_type("pIP10"),
        "dPR1": by_type("dPR1"), "vPR6": by_type("vPR6"),
        "vMS11": by_type("vMS11"),
        "wing_steering_MNs": wsteer_idx, "wing_power_MNs": wpower_idx,
        "DNa02_L": np.array([i for i in dna02_all if ns[i] == "L"], dtype=np.int64),
        "DNa02_R": np.array([i for i in dna02_all if ns[i] == "R"], dtype=np.int64),
        "DNa01": by_type("DNa01"), "DNa03": by_type("DNa03"),
        "EPG": by_type("EPG"), "Delta7": by_type("Delta7"),
        "aDN": ro_v3["aDN"], "MN9": by_type("MN9"), "MDN": ro_v3["dn"]["MDN"],
        "MBON_approach": by_bids(mb_r["MBON_approach"]["bodyIds"]),
        "MBON_avoid": by_bids(mb_r["MBON_avoid"]["bodyIds"]),
    })
    # Ensure non-empty readouts
    rate_pools = {k: v for k, v in rate_pools.items() if len(v) > 0}
    vm_pools = {
        "vPR6_vm_mv": by_type("vPR6"),
        "Delta7_vm_mv": by_type("Delta7"),
        "Mi1_vm_mv": by_type("Mi1"),
    }
    return bilat_dn, core_mods, rate_pools, vm_pools


def _derive_metrics(per_lane: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute derived behavioral metrics per lane."""
    out = dict(per_lane)
    stance_keys = [f"{l}_{s}" for l in LEGS for s in ("ThC_ret", "CTr_dep_full", "FTi_flex")]
    swing_keys = [f"{l}_{s}" for l in LEGS for s in ("ThC_pro", "CTr_lev", "FTi_ext")]
    out["walk_stance_hz"] = np.mean([per_lane[k] for k in stance_keys if k in per_lane], axis=0)
    out["walk_swing_hz"] = np.mean([per_lane[k] for k in swing_keys if k in per_lane], axis=0)
    t1_sum = per_lane["T1L_ThC_pro"] + per_lane["T1L_CTr_lev"] + per_lane["T1L_FTi_flex"] + per_lane["T1R_ThC_pro"] + per_lane["T1R_CTr_lev"] + per_lane["T1R_FTi_flex"]
    t23_sum = 0.5 * (
        per_lane["T2L_ThC_pro"] + per_lane["T2L_CTr_lev"] + per_lane["T2L_FTi_flex"] +
        per_lane["T2R_ThC_pro"] + per_lane["T2R_CTr_lev"] + per_lane["T2R_FTi_flex"] +
        per_lane["T3L_ThC_pro"] + per_lane["T3L_CTr_lev"] + per_lane["T3L_FTi_flex"] +
        per_lane["T3R_ThC_pro"] + per_lane["T3R_CTr_lev"] + per_lane["T3R_FTi_flex"]
    )
    out["T1_groom_ratio"] = t1_sum / np.maximum(1.0, t23_sum)
    l_leg = np.mean([per_lane[f"{l}_ThC_pro"] for l in ("T1L", "T2L", "T3L")], axis=0)
    r_leg = np.mean([per_lane[f"{l}_ThC_pro"] for l in ("T1R", "T2R", "T3R")], axis=0)
    out["LR_leg_turn_hz"] = r_leg - l_leg
    out["DNa02_RL"] = per_lane["DNa02_R"] - per_lane["DNa02_L"]
    return out


@torch.no_grad()
def _run_condition_batches(
    label: str,
    cond_specs: list[tuple[str, np.ndarray, float]],  # (key, stim_idx_array, hz)
    n_reps: int,
    batch_size: int,
    dur_ms: float,
    n: int,
    csrs: dict[str, torch.Tensor],
    sfa_idx: np.ndarray,
    rate_pools_t: dict[str, torch.Tensor],
    vm_pools_t: dict[str, torch.Tensor],
    dev: torch.device,
    seed_base: int,
    checkpoint_path: Path | None = None,
    resume_dict: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], float]:
    """Pack conditions × n_reps into GPU batches of size <= batch_size."""
    lanes: list[tuple[str, np.ndarray, float]] = []
    for key, sidx, hz in cond_specs:
        if resume_dict is not None and key in resume_dict:
            continue
        for _ in range(n_reps):
            lanes.append((key, sidx, hz))

    raw_acc: dict[str, dict[str, list[float]]] = {}
    st0_ms = min(ST0_MS, dur_ms * 0.25)
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0)
    ns = int(round(dur_ms / params.dt))
    st0 = int(round(st0_ms / params.dt))
    n_win = max(1, ns - st0)
    dur_s = n_win * params.dt * 1e-3

    t0 = time.perf_counter()
    n_batches = math.ceil(len(lanes) / batch_size) if lanes else 0
    for bi in range(n_batches):
        tb = time.perf_counter()
        chunk = lanes[bi * batch_size:(bi + 1) * batch_size]
        B = len(chunk)
        # Union of stimulated neuron indices in this batch
        idx_map: dict[int, int] = {}
        poi_list: list[int] = []
        for _, sidx, hz in chunk:
            if hz <= 0.0:
                continue
            for ix in sidx:
                ii = int(ix)
                if ii not in idx_map:
                    idx_map[ii] = len(poi_list)
                    poi_list.append(ii)

        sim = V3BiophysicalSimulator(
            n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
            sfa_idx=sfa_idx, device=dev, seed=seed_base + bi * 17,
        )
        if poi_list:
            poi_t = torch.tensor(poi_list, dtype=torch.int64, device=dev)
            rmat = np.zeros((len(poi_list), B), dtype=np.float32)
            for li, (_, sidx, hz) in enumerate(chunk):
                if hz > 0.0:
                    for ix in sidx:
                        rmat[idx_map[int(ix)], li] = float(hz)
            pi, pp = sim.configure_poisson_inputs(poi_t, torch.from_numpy(rmat).to(dev), zero_refractory_on_active=True)
        else:
            pi = torch.zeros(0, dtype=torch.int64, device=dev)
            pp = torch.zeros((0, B), dtype=torch.float32, device=dev)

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

        for li, (key, _, _) in enumerate(chunk):
            bucket = raw_acc.setdefault(key, {mk: [] for mk in derived})
            for mk, arr in derived.items():
                bucket[mk].append(float(arr[li]))

        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
        dt_b = time.perf_counter() - tb
        eta_s = dt_b * (n_batches - bi - 1)
        print(f"  [{label}] batch {bi + 1}/{n_batches} (B={B}, poi={len(poi_list)}) in {dt_b:.1f}s | peak_VRAM={peak_gb:.2f}GB | ETA={eta_s/60:.1f}m", flush=True)
        del sim
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Checkpoint compact incremental means every 2 batches
        if checkpoint_path is not None and ((bi + 1) % 2 == 0 or (bi + 1) == n_batches):
            partial = {k: {mk: round(float(np.mean(vs)), 4) for mk, vs in d.items()} for k, d in raw_acc.items()}
            save_json_finite({"label": label, "completed_batches": bi + 1, "total_batches": n_batches, "conditions_mean": partial}, checkpoint_path.with_suffix(".ckpt.json"))

    out = {k: {mk: np.asarray(vs, dtype=np.float64) for mk, vs in d.items()} for k, d in raw_acc.items()}
    return out, float(time.perf_counter() - t0)


def _rank_leaderboards(cond_means: dict[str, dict[str, Any]], base: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    items = [(k, v) for k, v in cond_means.items() if k != "baseline"]

    def top(metric: str, n_top: int = 15, reverse: bool = True, abs_mode: bool = False) -> list[dict[str, Any]]:
        if abs_mode:
            srt = sorted(items, key=lambda kv: -abs(float(kv[1][metric]) - float(base[metric])))
        else:
            srt = sorted(items, key=lambda kv: float(kv[1][metric]), reverse=reverse)
        return [
            {
                "key": k,
                "value": round(float(v[metric]), 3),
                "delta_vs_base": round(float(v[metric]) - float(base[metric]), 3),
                "pop_hz": round(float(v["pop_hz"]), 3),
            }
            for k, v in srt[:n_top]
        ]

    return {
        "top_walk_stance": top("walk_stance_hz"),
        "top_walk_swing": top("walk_swing_hz"),
        "top_T1_groom_ratio": top("T1_groom_ratio"),
        "top_wing_steer": top("wing_steering_MNs"),
        "top_vpr6_hz": top("vPR6"),
        "top_vpr6_depolarizers_vm": top("vPR6_vm_mv"),
        "top_delta7_depolarizers_vm": top("Delta7_vm_mv"),
        "top_dna02_abs_turn": top("DNa02_RL", abs_mode=True),
        "top_mn9_feed": top("MN9"),
        "top_mdn_retreat": top("MDN"),
        "top_escape_gf": top("GF"),
        "top_escape_ttmn": top("TTMn"),
    }


def _pack_single_results(res: dict[str, dict[str, np.ndarray]], include_welch: bool) -> tuple[dict[str, Any], dict[str, float]]:
    base_d = res["baseline"]
    base_means = {mk: float(v.mean()) for mk, v in base_d.items()}
    headline_welch = ("walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "GF", "TTMn", "wing_steering_MNs", "vPR6", "vPR6_vm_mv", "MN9", "MDN", "DNa02_RL")
    packed: dict[str, Any] = {}
    for key, md in sorted(res.items()):
        entry: dict[str, Any] = {
            "n_reps": int(len(next(iter(md.values())))),
            "means": {mk: round(float(v.mean()), 4) for mk, v in md.items()},
        }
        if include_welch and key != "baseline":
            st = {}
            for mk in headline_welch:
                w = welch_or_exact(md[mk], base_d[mk])
                st[mk] = {"diff": round(w["diff"], 4), "p": float(w["p"]), "d": round(w["d"], 3)}
            entry["welch_vs_baseline"] = st
        packed[key] = entry
    return packed, base_means


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("sanity", "local_fast", "h100_publishable"), default="sanity")
    ap.add_argument("--mc-dir", default=str(REPO_ROOT / "data" / "malecns_v1"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "v4" / "results"))
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    t_all = time.perf_counter()

    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    if args.mode == "h100_publishable":
        if dev.type != "cuda" or not (any(g in gpu_name.upper() for g in ("H100", "A100")) and vram_gb >= 38.0):
            raise RuntimeError(
                f"H100/A100-ONLY GUARD: got '{gpu_name}' ({vram_gb:.1f} GB VRAM). "
                "Switch Colab runtime to H100 or A100 (>=38 GB VRAM) — refusing to waste time/credits on T4/L4/V100/CPU."
            )
    if args.batch_size > 0:
        B_use = args.batch_size
    elif args.mode == "sanity":
        B_use = 16
    elif args.mode == "h100_publishable":
        B_use = 512
    else:
        B_use = 128
    print(f"[V4.0 Atlas] mode={args.mode} | GPU={gpu_name} ({vram_gb:.1f} GB) | batch_size={B_use}", flush=True)

    print(f"[V4.0 Atlas] Loading MaleCNS v1.0 from {args.mc_dir}...", flush=True)
    raw = mcl.load_malecns_raw(mc_dir=Path(args.mc_dir), min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, rate_pools, vm_pools = _build_rosters(raw, ro_v3)
    print(f"  [Rosters] bilat_DNs={len(bilat_dn)} | core_mods={len(core_mods)} | rate_readouts={len(rate_pools)} | vm_readouts={len(vm_pools)}", flush=True)

    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)
    rate_pools_t = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in rate_pools.items()}
    vm_pools_t = {k: torch.tensor(v, dtype=torch.int64, device=dev) for k, v in vm_pools.items()}
    n = int(raw["n_neurons"])
    sfa_idx = ro_v3["vnc_sfa_idx"]

    if args.mode == "sanity":
        s_specs = [
            ("baseline", np.zeros(0, dtype=np.int64), 0.0),
            ("DN::DNg16", bilat_dn["DNg16"], STIM_HZ),
            ("MOD::P1_strict", core_mods["P1_strict"], STIM_HZ),
            ("MOD::LPLC2", core_mods["LPLC2"], STIM_HZ),
            ("PAIR::P1_strict+LPLC2", np.unique(np.concatenate([core_mods["P1_strict"], core_mods["LPLC2"]])), STIM_HZ),
            ("PAIR::oDN1_DNg97+DNg16", np.unique(np.concatenate([core_mods["oDN1_DNg97"], core_mods["DNg16"]])), STIM_HZ),
        ]
        res, dt_s = _run_condition_batches("SANITY", s_specs, 2, B_use, 100.0, n, csrs, sfa_idx, rate_pools_t, vm_pools_t, dev, 4001)
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
        packed, _ = _pack_single_results(res, include_welch=False)
        p1_dpr1 = packed["MOD::P1_strict"]["means"]["dPR1"]
        lp_gf = packed["MOD::LPLC2"]["means"]["GF"]
        vpr6_vm = packed["baseline"]["means"]["vPR6_vm_mv"]
        checks = {
            "p1_dpr1_gt_50hz": bool(p1_dpr1 > 50.0),
            "lplc2_gf_gt_10hz": bool(lp_gf > 10.0),
            "vpr6_vm_in_range": bool(-70.0 <= vpr6_vm <= -40.0),
            "peak_vram_lt_2.5gb": bool(peak_gb < 2.5 or vram_gb >= 20.0),
        }
        out = {
            "schema_version": "v4_00_sanity_v1",
            "gpu": gpu_name, "vram_gb": round(vram_gb, 2), "peak_vram_gb": round(peak_gb, 3),
            "elapsed_sec": round(dt_s, 2), "n_bilat_dns": len(bilat_dn), "n_core_mods": len(core_mods),
            "checks": checks, "all_passed": all(checks.values()), "conditions": packed,
        }
        out_p = out_dir / "sanity_v4_00.json"
        save_json_finite(out, out_p)
        print(f"[V4.0 SANITY] all_passed={out['all_passed']} | P1->dPR1={p1_dpr1:.1f}Hz | LPLC2->GF={lp_gf:.1f}Hz | vPR6_vm={vpr6_vm:.2f}mV | peak={peak_gb:.2f}GB -> {out_p}", flush=True)
        if not out["all_passed"]:
            sys.exit(1)
        return

    # Full single-perturbation list (baseline + ALL 471 bilateral DNs + 58 canonical modules)
    single_specs: list[tuple[str, np.ndarray, float]] = [("baseline", np.zeros(0, dtype=np.int64), 0.0)]
    for ty, arr in sorted(bilat_dn.items()):
        single_specs.append((f"DN::{ty}", arr, STIM_HZ))
    for nm, arr in sorted(core_mods.items()):
        if len(arr) > 0:
            single_specs.append((f"MOD::{nm}", arr, STIM_HZ))

    n_reps_a = 2 if args.mode == "local_fast" else 8
    out_a = out_dir / ("exp_v4_00_local_fast_atlas.json" if args.mode == "local_fast" else "exp_v4_00_h100_471dn_atlas.json")
    print(f"\n[V4.0 Part A] {len(single_specs)} conditions × {n_reps_a} reps = {len(single_specs)*n_reps_a} brains (B={B_use}, {DEFAULT_DUR_MS:.0f} ms)...", flush=True)
    res_a, dt_a = _run_condition_batches(
        f"PART_A_{args.mode.upper()}", single_specs, n_reps_a, B_use, DEFAULT_DUR_MS,
        n, csrs, sfa_idx, rate_pools_t, vm_pools_t, dev, 4100, checkpoint_path=out_a,
    )
    packed_a, base_means = _pack_single_results(res_a, include_welch=(args.mode == "h100_publishable"))
    leaders = _rank_leaderboards({k: v["means"] for k, v in packed_a.items()}, base_means)
    atlas_json = {
        "schema_version": f"v4_00_471dn_atlas_{args.mode}_v1",
        "dataset": "malecns_v1.0_traced_only",
        "gpu": gpu_name, "vram_gb": round(vram_gb, 2), "batch_size": B_use,
        "params": {"ge": GE, "gi": GI, "delta_g_sfa": DELTA_G_SFA, "alpha_rin": ALPHA_RIN, "stim_hz": STIM_HZ, "dur_ms": DEFAULT_DUR_MS, "n_reps": n_reps_a, "rin_meta": rin_meta},
        "n_conditions": len(single_specs), "n_bilat_dns": len(bilat_dn), "n_core_mods": len(core_mods),
        "elapsed_sec": round(dt_a, 2),
        "baseline_means": {k: round(v, 4) for k, v in base_means.items()},
        "leaderboards": leaders,
        "conditions": packed_a,
    }
    save_json_finite(atlas_json, out_a)
    print(f"[V4.0 Part A] Saved -> {out_a} ({dt_a:.1f}s)", flush=True)
    for lk in ("top_walk_stance", "top_T1_groom_ratio", "top_wing_steer", "top_vpr6_depolarizers_vm", "top_dna02_abs_turn"):
        print(f"  {lk}: {[(x['key'], x['value']) for x in leaders[lk][:5]]}", flush=True)

    if args.mode != "h100_publishable":
        return

    # Part B — 30 x 30 Pairwise Nonlinear Synergy / Conflict Matrix (435 pairs + 30 singles + baseline)
    p30_valid = [nm for nm in PAIRWISE_30 if nm in core_mods and len(core_mods[nm]) > 0]
    p_specs: list[tuple[str, np.ndarray, float]] = [("BASE", np.zeros(0, dtype=np.int64), 0.0)]
    for nm in p30_valid:
        p_specs.append((f"S::{nm}", core_mods[nm], STIM_HZ))
    pair_list: list[tuple[str, str]] = []
    for i in range(len(p30_valid)):
        for j in range(i + 1, len(p30_valid)):
            a, b = p30_valid[i], p30_valid[j]
            pair_list.append((a, b))
            u = np.unique(np.concatenate([core_mods[a], core_mods[b]]))
            p_specs.append((f"P::{a}+{b}", u, STIM_HZ))

    n_reps_b = 4
    out_b = out_dir / "exp_v4_00_h100_30x30_pairs.json"
    print(f"\n[V4.0 Part B] {len(p_specs)} pairwise conditions ({len(pair_list)} pairs) × {n_reps_b} reps = {len(p_specs)*n_reps_b} brains (B={B_use})...", flush=True)
    res_b, dt_b = _run_condition_batches(
        "PART_B_30x30", p_specs, n_reps_b, B_use, DEFAULT_DUR_MS,
        n, csrs, sfa_idx, rate_pools_t, vm_pools_t, dev, 4500, checkpoint_path=out_b,
    )
    b_means = {k: {mk: float(v.mean()) for mk, v in d.items()} for k, d in res_b.items()}
    base_b = b_means["BASE"]

    synergies: dict[str, list[dict[str, Any]]] = {t: [] for t in PAIRWISE_TARGETS}
    pairs_out: dict[str, Any] = {}
    for a, b in pair_list:
        pk = f"P::{a}+{b}"
        sa, sb = f"S::{a}", f"S::{b}"
        syn_rec = {}
        for t in PAIRWISE_TARGETS:
            rab = b_means[pk][t]
            ra = b_means[sa][t]
            rb = b_means[sb][t]
            syn = rab - (ra + rb - base_b[t])
            syn_rec[t] = {"pair": round(rab, 3), "a": round(ra, 3), "b": round(rb, 3), "synergy": round(syn, 3)}
            synergies[t].append({"a": a, "b": b, "pair": round(rab, 3), "a_val": round(ra, 3), "b_val": round(rb, 3), "synergy": round(syn, 3)})
        pairs_out[f"{a}+{b}"] = syn_rec

    top_syn = {t: sorted(v, key=lambda x: -abs(x["synergy"]))[:15] for t, v in synergies.items()}
    pairs_json = {
        "schema_version": "v4_00_30x30_pairs_h100_v1",
        "dataset": "malecns_v1.0_traced_only",
        "gpu": gpu_name, "vram_gb": round(vram_gb, 2), "batch_size": B_use,
        "modules_30": p30_valid, "n_pairs": len(pair_list), "n_reps": n_reps_b,
        "elapsed_sec": round(dt_b, 2),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "baseline_means": {k: round(v, 4) for k, v in base_b.items()},
        "top_nonlinear_synergies_and_conflicts": top_syn,
        "pairs": pairs_out,
    }
    save_json_finite(pairs_json, out_b)
    print(f"[V4.0 Part B] Saved -> {out_b} ({dt_b:.1f}s) | total={pairs_json['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
