"""Volume 3 V3.2 Roster Loader — Job 55 Disjoint 3-DoF Leg MNs + Job 52 Sensory/Silencing.

Combines:
  - Mac Job 55 (`v3/results/audit_v3_job55_vnc_cpg_and_rosters_mac.json`):
      36 disjoint 3-DoF leg MN pools (T1L..T3R x [ThC_pro, ThC_ret, CTr_lev, CTr_dep, FTi_flex, FTi_ext]),
      vnc_intrinsic (13,150), oDN1, BDN2, DNa02, MDN, DNp09, plus Job 48/52 escape pools.
  - Mac Job 52 (`v2/engine/job52_rosters.py`):
      bilateral VNC sensory (CO, CS, HP, tactile, haltere, wing), AN (1,846), SA (533), brain hubs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from v2.engine.job52_rosters import LEGS, SIDES, load_job52_embodied_rosters

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB55_JSON = REPO_ROOT / "v3" / "results" / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"

JOB55_LEGS = ("T1_L", "T1_R", "T2_L", "T2_R", "T3_L", "T3_R")
POOL_SUFFIXES = (
    ("ThC_pro", "ThC_flexor_protract"),
    ("ThC_ret", "ThC_extensor_retract"),
    ("CTr_lev", "CTr_flexor"),
    ("CTr_dep", "CTr_extensor"),
    ("FTi_flex", "FTi_flexor"),
    ("FTi_ext", "FTi_extensor"),
)
DOF_NAMES = tuple(short for short, _ in POOL_SUFFIXES)


def _to_idx(bids: list[int], id_to_idx: dict[int, int]) -> np.ndarray:
    return np.array(sorted({id_to_idx[int(b)] for b in bids if int(b) in id_to_idx}), dtype=np.int64)


def load_v32_embodied_rosters(raw: dict[str, Any]) -> dict[str, Any]:
    """Load unified V3.2 rosters aligned to MaleCNS v1.0 active indices."""
    id_to_idx = raw["id_to_idx"]
    node_type = raw["node_type"]
    node_side = raw["node_side"]
    node_sc = raw["node_superclass"]

    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    assert j55["full_3dof_leg_mn_rosters"]["zero_overlap_check"], "Job 55 3-DoF MN zero-overlap check failed!"
    j52 = load_job52_embodied_rosters(id_to_idx)

    fp = j55["full_3dof_leg_mn_rosters"]["flat_pools"]
    mn36: dict[str, np.ndarray] = {}
    mn36_order: list[tuple[str, str, np.ndarray]] = []
    seen_ids: set[int] = set()
    for leg, jleg in zip(LEGS, JOB55_LEGS):
        for short, j55_suf in POOL_SUFFIXES:
            arr = _to_idx(fp[f"{jleg}_{j55_suf}"]["bodyIds"], id_to_idx)
            assert len(arr) > 0, f"Empty MN pool: {jleg}_{j55_suf}"
            overlap = seen_ids.intersection(int(x) for x in arr)
            assert not overlap, f"Overlap detected in {leg}_{short}: {len(overlap)} ids"
            seen_ids.update(int(x) for x in arr)
            key = f"{leg}_{short}"
            mn36[key] = arr
            mn36_order.append((leg, short, arr))

    # Descending locomotion & steering hubs from Job 55
    dp = j55["vnc_intrinsic_half_center_audit"]["descending_projections"]
    dn: dict[str, np.ndarray] = {}
    for name in ("oDN1", "BDN2", "DNa02", "MDN", "DNp09"):
        r = dp[name]["roster"]
        dn[name] = _to_idx(r["L"] + r["R"], id_to_idx)

    # Extra grooming/steering sensory & DN rosters directly from node_type
    bm_inom_L = np.where((np.char.find(node_type.astype(str), "BM_InOm") >= 0) & (node_side == "L"))[0].astype(np.int64)
    bm_inom_all = np.where(np.char.find(node_type.astype(str), "BM_InOm") >= 0)[0].astype(np.int64)
    adn_parts = [j52["hubs"][k] for k in ("aDN1_DNg62", "aDN2_DNge078") if k in j52["hubs"]]
    adn_idx = np.unique(np.concatenate(adn_parts)).astype(np.int64) if adn_parts else np.zeros(0, dtype=np.int64)
    dna03_idx = j52["hubs"]["DNa03"] if "DNa03" in j52["hubs"] else np.where(node_type == "DNa03")[0].astype(np.int64)
    jo_re = re.compile(r"^JO[-_A-Z]")
    jo_idx = np.array([i for i, t in enumerate(node_type) if jo_re.match(str(t))], dtype=np.int64)

    # VNC intrinsic + motor union for gentle Slowpoke K_Ca SFA
    vi_idx = _to_idx(j55["vnc_counts_summary"]["vnc_intrinsic"]["bodyIds"], id_to_idx)
    vm_idx = np.where(node_sc == "vnc_motor")[0].astype(np.int64)
    vnc_sfa_idx = np.unique(np.concatenate([vi_idx, vm_idx])).astype(np.int64)

    return {
        "mn36": mn36,
        "mn36_order": mn36_order,  # exact 36-element order matching N_CMD[0..35]
        "TTMn_L": j52["mn"]["TTMn_L"],
        "TTMn_R": j52["mn"]["TTMn_R"],
        "PSI_L": j52["mn"]["PSI_L"],
        "PSI_R": j52["mn"]["PSI_R"],
        "DLMn_ab": j52["mn"]["DLMn_ab"],
        "dn": dn,
        "DNa03": dna03_idx,
        "aDN": adn_idx,
        "BM_InOm_L": bm_inom_L,
        "BM_InOm_all": bm_inom_all,
        "JO": jo_idx,
        "vnc_sfa_idx": vnc_sfa_idx,
        "sensory": j52["sensory"],
        "all_sens_idx": j52["all_sens_idx"],
        "poi_group_pos": j52["poi_group_pos"],
        "an_idx": j52["an_idx"],
        "sa_idx": j52["sa_idx"],
        "hubs": j52["hubs"],
        "meta": {
            "n_mn36_pools": len(mn36_order),
            "n_mn36_unique": len(seen_ids),
            "n_vnc_sfa_idx": int(len(vnc_sfa_idx)),
            "n_BM_InOm_L": int(len(bm_inom_L)),
            "n_aDN": int(len(adn_idx)),
            "n_DNa03": int(len(dna03_idx)),
            "n_all_sens": int(len(j52["all_sens_idx"])),
            "n_an": int(len(j52["an_idx"])),
            "n_sa": int(len(j52["sa_idx"])),
            "zero_overlap_verified": True,
        },
    }


def load_v32b_embodied_rosters(raw: dict[str, Any]) -> dict[str, Any]:
    """Extended V3.2b rosters keeping `load_v32_embodied_rosters` 100% untouched.

    Key fixes from Stage 1 audit:
      - `CTr_dep_full` = `CTr_extensor` + `CTr_sternotrochanter_aux` + `CTr_tergotrochanter_aux`
        (recovers the 89% missing anti-gravity depressor drive!).
      - Separate `Ti_flx` (5 MNs) vs `Acc_ti_flx` (10 MNs) per leg for honest Henneman inspection.
      - Adds Stage 1 top bilateral walking DNs (`DNg52`, `DNg16`, `DNbe003`, `DNg96`, `DNpe002`,
        `DNge079`) and top grooming DNs/sensors (`DNge011_L`, `DNg11`, `DNg12_all`, `DNg12_e`, `JO_L`).
    """
    base = load_v32_embodied_rosters(raw)
    id_to_idx = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    nsc = raw["node_superclass"].astype(str)
    nsd = raw["node_side"].astype(str)
    j55 = json.loads(JOB55_JSON.read_text(encoding="utf-8"))
    fp = j55["full_3dof_leg_mn_rosters"]["flat_pools"]

    mn36_order_full: list[tuple[str, str, np.ndarray]] = []
    ti_flx_only: dict[str, np.ndarray] = {}
    acc_ti_flx_only: dict[str, np.ndarray] = {}
    for leg, jleg in zip(LEGS, JOB55_LEGS):
        ctr_dep_full = np.unique(np.concatenate([
            _to_idx(fp[f"{jleg}_CTr_extensor"]["bodyIds"], id_to_idx),
            _to_idx(fp[f"{jleg}_CTr_sternotrochanter_aux"]["bodyIds"], id_to_idx),
            _to_idx(fp[f"{jleg}_CTr_tergotrochanter_aux"]["bodyIds"], id_to_idx),
        ]))
        fti_all = _to_idx(fp[f"{jleg}_FTi_flexor"]["bodyIds"], id_to_idx)
        ti_flx_only[leg] = np.array([i for i in fti_all if nt[i] == "Ti flexor MN"], dtype=np.int64)
        acc_ti_flx_only[leg] = np.array([i for i in fti_all if nt[i] == "Acc. ti flexor MN"], dtype=np.int64)
        for short, arr in (
            ("ThC_pro", _to_idx(fp[f"{jleg}_ThC_flexor_protract"]["bodyIds"], id_to_idx)),
            ("ThC_ret", _to_idx(fp[f"{jleg}_ThC_extensor_retract"]["bodyIds"], id_to_idx)),
            ("CTr_lev", _to_idx(fp[f"{jleg}_CTr_flexor"]["bodyIds"], id_to_idx)),
            ("CTr_dep_full", ctr_dep_full),
            ("FTi_flex", fti_all),
            ("FTi_ext", _to_idx(fp[f"{jleg}_FTi_extensor"]["bodyIds"], id_to_idx)),
        ):
            mn36_order_full.append((leg, short, arr))

    dn_idx = np.where(nsc == "descending_neuron")[0]
    extra_dns: dict[str, np.ndarray] = {}
    for tname in ("DNg52", "DNg16", "DNbe003", "DNg96", "DNpe002", "DNge079", "DNg11", "DNg12_e", "DNg38"):
        extra_dns[tname] = dn_idx[nt[dn_idx] == tname].astype(np.int64)
    extra_dns["DNg12_all"] = dn_idx[np.char.startswith(nt[dn_idx], "DNg12")].astype(np.int64)
    extra_dns["DNge011_L"] = dn_idx[(nt[dn_idx] == "DNge011") & (nsd[dn_idx] == "L")].astype(np.int64)
    extra_dns["DNg38_L"] = dn_idx[(nt[dn_idx] == "DNg38") & (nsd[dn_idx] == "L")].astype(np.int64)

    jo_L = np.array([i for i in range(int(raw["n_neurons"])) if nt[i].startswith(("JO-", "JO_", "JOA", "JOB", "JOC", "JOD", "JOE")) and nsd[i] == "L"], dtype=np.int64)

    out = dict(base)
    out["mn36_order"] = mn36_order_full
    out["ti_flx_only"] = ti_flx_only
    out["acc_ti_flx_only"] = acc_ti_flx_only
    out["extra_dns"] = extra_dns
    out["JO_L"] = jo_L
    out["meta"] = {
        **base["meta"],
        "n_mn36_full_unique": len({int(x) for _, _, arr in mn36_order_full for x in arr}),
        "n_JO_L": int(len(jo_L)),
        "extra_dn_counts": {k: int(len(v)) for k, v in extra_dns.items()},
    }
    return out
