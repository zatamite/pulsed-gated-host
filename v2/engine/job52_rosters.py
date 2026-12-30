"""Shared exact loader for Mac Job 52 V2.3 embodied MaleCNS v1.0 rosters.

Loads bilateral L/R x segment vnc_sensory (rootSide), disjoint VNC motor pools
(somaSide, verified 0 pairwise overlaps), brain hub targets, and causal silencing
rosters (ascending_neuron=1,846, sensory_ascending=533) directly from
v2/results/audit_v2_job52_v23_embodied_wiring_mac.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB52_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job52_v23_embodied_wiring_mac.json"

SEGMENTS = ("T1", "T2", "T3")
SIDES = ("L", "R")
LEGS = ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R")


def _to_idx(bids: list[int], id_to_idx: dict[int, int]) -> np.ndarray:
    return np.array(sorted({id_to_idx[int(b)] for b in bids if int(b) in id_to_idx}), dtype=np.int64)


def load_job52_embodied_rosters(id_to_idx: dict[int, int]) -> dict[str, Any]:
    j52 = json.loads(JOB52_JSON.read_text(encoding="utf-8"))
    s1 = j52["section_1_vnc_sensory_bilateral_segment_rosters"]["rosters"]
    s2 = j52["section_2_vnc_motor_bilateral_segment_rosters"]
    s4 = j52["section_4_silencing_rosters_and_bypass_audit"]["silencing_rosters"]
    h_ros = j52["section_3_synaptic_wiring_sign_latency"]["3c_2hop_and_3hop_vnc_sensory_to_AN_to_brain_hubs"]["hub_rosters"]

    assert s2["zero_overlap_check"]["passed"], "Job 52 MN zero-overlap check failed!"

    # Sensory: 6 leg slots [T1L, T1R, T2L, T2R, T3L, T3R] per modality
    sensory: dict[str, dict[str, np.ndarray]] = {}
    for mod in ("CO", "CS", "HP", "leg_tactile_bristles"):
        sensory[mod] = {}
        by_seg = s1[mod]["by_segment"]
        for seg in SEGMENTS:
            seg_d = by_seg.get(seg, {}).get("bodyIds_by_side", {})
            for side in SIDES:
                sensory[mod][f"{seg}{side}"] = _to_idx(seg_d.get(side, []), id_to_idx)

    # Bilateral haltere (DMetaN) & wing (ADMN) across all segments
    def _collect_all_side(key: str, side: str) -> np.ndarray:
        ids: list[int] = []
        for seg_d in s1[key]["by_segment"].values():
            ids.extend(seg_d.get("bodyIds_by_side", {}).get(side, []))
        return _to_idx(ids, id_to_idx)

    sensory["haltere"] = {"L": _collect_all_side("DMetaN_haltere_all", "L"), "R": _collect_all_side("DMetaN_haltere_all", "R")}
    sensory["wing"] = {"L": _collect_all_side("ADMN_wing_all", "L"), "R": _collect_all_side("ADMN_wing_all", "R")}

    # Disjoint leg flexor/extensor MNs + escape/wing MNs
    mc = s2["canonical_rosters"]
    mn: dict[str, np.ndarray] = {}
    for seg in SEGMENTS:
        for side in SIDES:
            mn[f"{seg}{side}_flex"] = _to_idx(mc[f"{seg}_flexor"]["bodyIds_by_side"][side], id_to_idx)
            mn[f"{seg}{side}_ext"] = _to_idx(mc[f"{seg}_extensor"]["bodyIds_by_side"][side], id_to_idx)
    for k in ("TTMn", "PSI", "DLMn_ab", "DLMn_cf", "DVMn", "wSteer"):
        mn[f"{k}_L"] = _to_idx(mc[k]["bodyIds_by_side"]["L"], id_to_idx)
        mn[f"{k}_R"] = _to_idx(mc[k]["bodyIds_by_side"]["R"], id_to_idx)
        mn[k] = np.unique(np.concatenate([mn[f"{k}_L"], mn[f"{k}_R"]]))

    # Silencing rosters
    an_idx = _to_idx(s4["ascending_neuron"]["bodyIds"], id_to_idx)
    sa_idx = _to_idx(s4["sensory_ascending"]["bodyIds"], id_to_idx)

    # Brain hubs from Job 52 section 3c (LAL bodyIds omitted in JSON for compactness -> skipped cleanly)
    hubs: dict[str, np.ndarray] = {}
    for hk, hv in h_ros.items():
        if isinstance(hv, dict) and "bodyIds" in hv and isinstance(hv["bodyIds"], list):
            arr = _to_idx(hv["bodyIds"], id_to_idx)
            if len(arr) > 0:
                hubs[hk] = arr
        elif isinstance(hv, dict) and "bodyIds_by_side" in hv and isinstance(hv["bodyIds_by_side"], dict):
            ids: list[int] = []
            for sv in hv["bodyIds_by_side"].values():
                if isinstance(sv, list):
                    ids.extend(sv)
            arr = _to_idx(ids, id_to_idx)
            if len(arr) > 0:
                hubs[hk] = arr

    # Concatenate all driven sensory indices once (deduplicated preserving order)
    poi_groups: list[tuple[str, str, np.ndarray]] = []
    for mod in ("CO", "CS", "HP", "leg_tactile_bristles"):
        for leg in LEGS:
            if len(sensory[mod][leg]) > 0:
                poi_groups.append((mod, leg, sensory[mod][leg]))
    for mod in ("haltere", "wing"):
        for side in SIDES:
            if len(sensory[mod][side]) > 0:
                poi_groups.append((mod, side, sensory[mod][side]))

    all_sens_idx = np.unique(np.concatenate([g[2] for g in poi_groups]))
    pos_map = {int(ix): p for p, ix in enumerate(all_sens_idx)}
    poi_group_pos = [(mod, slot, np.array([pos_map[int(ix)] for ix in arr], dtype=np.int64)) for mod, slot, arr in poi_groups]

    return {
        "sensory": sensory,
        "mn": mn,
        "an_idx": an_idx,
        "sa_idx": sa_idx,
        "hubs": hubs,
        "all_sens_idx": all_sens_idx,
        "poi_group_pos": poi_group_pos,
        "meta": {
            "n_all_sens_wired": int(len(all_sens_idx)),
            "n_an_silence": int(len(an_idx)),
            "n_sa_silence": int(len(sa_idx)),
            "mn_zero_overlap_verified": True,
        },
    }
