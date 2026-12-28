"""Arc 4 Clean MaleCNS v1.0 r2_floor5 W5_mod Riverbed Loader.

Implements Mac Jobs 22 & 24 verbatim without modifying legacy Arc 3 scripts:
  - Restores +raw_w for non-ALLN neuromodulatory transmitters (dopamine, serotonin,
    octopamine), including DPM (2n, 44,611 syn), all PAM/PPL1 DANs (99,056 syn),
    FB4M (11,662 syn), and FB1H (7,358 syn) for exact 1:1 FlyWire v783 W3 sign parity.
  - Keeps `unclear` muted (0.0) and ALLN+ACh muted (0.0).
  - Supports optional `dpm_sign = -1.0` biophysical sensitivity arm (in vivo DPM
    co-transmits GABA + 5-HT).
  - Exposes Job 22A verified symmetric 100%-consensus-ACh GRN lists:
      SUGAR_MC_CLEAN  (34n, 17L/17R)
      BITTER_MC_CLEAN (32n, 16L/16R; drops 3 unclear LB1b neurons)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))

import run_phase3_rtx as rtx

APL_L_MC_IDX, APL_L_MC_BODYID = 904, 10977
APL_R_MC_IDX, APL_R_MC_BODYID = 502, 10540
DPM_MC = [1618, 2403]

# Job 22A verified symmetric 100% consensus_nt == 'acetylcholine' MaleCNS GRNs
SUGAR_MC_CLEAN: list[int] = [
    53315, 53973, 58936, 64936, 69918, 76341, 89898, 101624, 102998, 109742,
    110856, 114716, 115212, 116013, 116593, 118469, 119181, 119857, 121836, 121861,
    122050, 124351, 126416, 133053, 140823, 162446, 162807, 163023, 163184, 163204,
    163256, 163409, 163524, 163808,
]  # 34n (17L/17R)

BITTER_MC_CLEAN: list[int] = [
    39083, 61720, 80791, 86773, 93061, 101215, 103735, 107958, 110788, 112159,
    113302, 119157, 121721, 123123, 127056, 127547, 129745, 129749, 129750, 129756,
    129796, 134195, 139121, 140737, 140856, 163148, 163155, 163355, 163383, 163645,
    163817, 163968,
]  # 32n (16L/16R)


def load_malecns_v1_w5mod(
    mc_dir: Path = rtx.MC_DIR,
    w_syn: float = 0.320,
    min_weight: float = 5.0,
    dpm_sign: float = 1.0,
) -> rtx.ConnectomeBundle:
    """Load MaleCNS v1.0 r2_floor5 with W5_mod neuromodulatory sign parity."""
    assert set(SUGAR_MC_CLEAN).isdisjoint(BITTER_MC_CLEAN)
    ann = pd.read_feather(mc_dir / rtx.MC_ANN_FILE)
    nt_df = pd.read_feather(mc_dir / rtx.MC_NT_FILE)
    wt = pd.read_feather(mc_dir / rtx.MC_WT_FILE)
    active = np.unique(np.concatenate([wt["body_pre"].to_numpy(np.int64), wt["body_post"].to_numpy(np.int64)]))
    active.sort()
    n = len(active)
    ids = [str(int(b)) for b in active]
    ann_sub = ann[ann["bodyId"].isin(active)]
    id_to_ct, id_to_cc, id_to_fw, id_to_hb, id_to_side = {}, {}, {}, {}, {}
    for bid, tv, fwv, hbv, ccv, sdv in zip(
        ann_sub["bodyId"], ann_sub["type"], ann_sub["flywireType"],
        ann_sub["hemibrainType"], ann_sub["class"], ann_sub["somaSide"],
    ):
        b = str(int(bid))
        t = "" if pd.isna(tv) else str(tv)
        fw = "" if pd.isna(fwv) else str(fwv)
        hb = "" if pd.isna(hbv) else str(hbv)
        cc = "" if pd.isna(ccv) else str(ccv)
        sd = "" if pd.isna(sdv) else str(sdv).lower()
        id_to_ct[b] = fw if fw else (t if t else hb)
        id_to_fw[b] = fw
        id_to_hb[b] = hb
        id_to_cc[b] = cc
        id_to_side[b] = "left" if sd.startswith("l") else ("right" if sd.startswith("r") else sd)

    nt_sub = nt_df[nt_df["body"].isin(active)][["body", "consensus_nt", "predicted_nt"]]
    id_to_nt = {}
    for row in nt_sub.itertuples(index=False):
        cn = "" if pd.isna(row.consensus_nt) else str(row.consensus_nt).lower().strip()
        pn = "" if pd.isna(row.predicted_nt) else str(row.predicted_nt).lower().strip()
        id_to_nt[str(int(row.body))] = cn if (cn and cn not in ("unclear", "none", "nan")) else pn

    pre_all = np.searchsorted(active, wt["body_pre"].to_numpy(np.int64)).astype(np.int32)
    post_all = np.searchsorted(active, wt["body_post"].to_numpy(np.int64)).astype(np.int32)
    raw_w = wt["weight"].to_numpy(np.float32)
    del wt, ann, ann_sub, nt_df, nt_sub

    kc_idx, mbon_idx, pam_idx, ppl1_idx, apl_l, apl_r = [], [], [], [], -1, -1
    for i, b in enumerate(ids):
        cc, ct, fw, hb, sd = id_to_cc.get(b, ""), id_to_ct.get(b, ""), id_to_fw.get(b, ""), id_to_hb.get(b, ""), id_to_side.get(b, "")
        combo = f"{ct} {fw} {hb}"
        if cc == "Kenyon_Cell" or ct.startswith("KC"):
            kc_idx.append(i)
        elif cc == "MBON" or ct.startswith("MBON") or hb.startswith("MBON"):
            mbon_idx.append(i)
        elif b == str(APL_L_MC_BODYID):
            apl_l = i
        elif b == str(APL_R_MC_BODYID):
            apl_r = i
        elif "APL" in combo.split() and apl_l < 0 and sd == "left":
            apl_l = i
        elif "APL" in combo.split() and apl_r < 0 and sd == "right":
            apl_r = i
        elif ct.startswith("PAM") or fw.startswith("PAM") or hb.startswith("PAM"):
            pam_idx.append(i)
        elif ct.startswith("PPL1") or fw.startswith("PPL1") or hb.startswith("PPL1"):
            ppl1_idx.append(i)

    assert apl_l == APL_L_MC_IDX and apl_r == APL_R_MC_IDX, f"APL mismatch: ({apl_l}, {apl_r})"

    pam_d, ppl1_d = rtx._mbon_lock_partition(mbon_idx, set(pam_idx), set(ppl1_idx), pre_all, post_all, raw_w, 0.70)
    pam_top40 = rtx._top_pam_dans(pam_idx, kc_idx, mbon_idx, pre_all, post_all, raw_w, 40)

    node_nt = np.array([id_to_nt.get(b, "") for b in ids], dtype=object)
    node_cc = np.array([id_to_cc.get(b, "") for b in ids], dtype=object)
    ent, ecc = node_nt[pre_all], node_cc[pre_all]
    kc_mask_n = np.zeros(n, dtype=bool)
    kc_mask_n[np.array(kc_idx, dtype=np.int32)] = True
    is_kckc = kc_mask_n[pre_all] & kc_mask_n[post_all]

    sgn = np.zeros_like(raw_w)
    sgn[ent == "acetylcholine"] = 1.0
    sgn[(ent == "gaba") | (ent == "glutamate") | (ent == "histamine")] = -1.0
    # W5_mod: exact Job 22C/24A v783 W3 parity for non-ALLN DA / 5-HT / OA; unclear stays 0.0
    is_mod = (ent == "dopamine") | (ent == "serotonin") | (ent == "octopamine")
    sgn[is_mod & (ecc != "ALLN")] = 1.0
    sgn[is_kckc] = 1.0
    sgn[(ecc == "ALLN") & (ent == "acetylcholine")] = 0.0
    if float(dpm_sign) != 1.0:
        sgn[np.isin(pre_all, np.array(DPM_MC, dtype=np.int32))] = float(dpm_sign)

    keep_raw = (pre_all != post_all) & (raw_w >= float(min_weight)) & (sgn != 0.0)
    pre_raw, post_raw, cnt_raw = pre_all[keep_raw], post_all[keep_raw], raw_w[keep_raw] * sgn[keep_raw]
    keep = ~np.isin(pre_raw, np.array([apl_l, apl_r], dtype=np.int32))
    dpm_out_edges = int(np.isin(pre_raw, np.array(DPM_MC, dtype=np.int32)).sum())
    assert dpm_out_edges > 3000, f"Expected >3000 DPM outgoing edges under W5_mod, got {dpm_out_edges}"

    tag = f"malecns_v1_w5mod_dpm{'pos' if dpm_sign > 0 else 'neg'}"
    print(
        f"[MaleCNS W5_mod] N={n:,} | E={int(keep.sum()):,} | KC={len(kc_idx)} MBON={len(mbon_idx)} "
        f"(PAM={len(pam_d)}/PPL1={len(ppl1_d)}) | APL=({apl_l},{apl_r}) | DPM_out_edges={dpm_out_edges:,} | dpm_sign={dpm_sign:+.1f}"
    )
    return rtx.ConnectomeBundle(
        tag, n, w_syn, pre_raw[keep], post_raw[keep], cnt_raw[keep],
        pre_raw, post_raw, cnt_raw, ids, id_to_ct, id_to_side, id_to_nt,
        sorted(kc_idx), sorted(mbon_idx), apl_l, apl_r, pam_top40, sorted(ppl1_idx), pam_d, ppl1_d, [], [],
    )
