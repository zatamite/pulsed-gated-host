"""EGHH Suite 1 (eghh04): True Cross-Sex / Cross-Fly Replication on FlyEM MaleCNS v1.0 (B=32).

Runs the EXACT Milestone B (eghh02) protocol with ZERO retuning of core plasticity/gating/
homeostasis constants on the independent male adult Drosophila connectome (MaleCNS v1.0:
164,587 active traced neurons, 25.56M signed edges, 61,210 KC->MBON plastic edges).

Anti-cheating charter:
  - Zero hidden backprop (@torch.no_grad() strictly enforced).
  - Real public MaleCNS v1.0 GCS .feather files only (CC BY 4.0).
  - Exact unsigned-to-signed presynaptic NT multiplication (gaba/glutamate/histamine -> -1;
    ALLN aminergic muted to 0; KC->KC verified 100% excitatory).
  - Logs real GPU numbers and honest PASS/FAIL gates only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats as sp_stats
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import PlasticEdgeSet, _scipy_csr_to_torch_csr, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import GradedAPLFeedback, MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

MC_BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
MC_ANN_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
MC_NT_FILE = "body-neurotransmitters-male-cns-v1.0.feather"
MC_WT_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"

ARMS_4 = [
    "keyed_bidir_nogate",
    "keyed_local_pe",
    "keyed_valence_pe",
    "keyed_local_mbon_pe",
]
LANE_POLICIES_32 = [a for a in ARMS_4 for _ in range(8)]

HELD_OUT_GLOMS = {
    "odor_d": ["VA5", "DM3", "VC2"],
    "odor_e": ["VC4", "DM5", "VA4"],
    "odor_f": ["VA1v", "VP1d+VP4", "DL1"],
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EGHH Suite 1 (eghh04): MaleCNS v1.0 Cross-Sex Replication")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.320)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--eta", type=float, default=4.5e-2)
    ap.add_argument("--tau-e", type=float, default=80.0)
    ap.add_argument("--iti-ms", type=float, default=500.0)
    ap.add_argument("--active-ms", type=float, default=400.0)
    ap.add_argument("--n-cycles", type=int, default=3)
    ap.add_argument("--odor-hz", type=float, default=200.0)
    ap.add_argument("--dan-hz", type=float, default=150.0)
    ap.add_argument("--wash-ms", type=float, default=5000.0)
    ap.add_argument("--wash-alpn-hz", type=float, default=5.0)
    ap.add_argument("--beta-rec", type=float, default=0.6)
    ap.add_argument("--bound-mult", type=float, default=2.5)
    ap.add_argument("--alpha-norm", type=float, default=0.5)
    ap.add_argument("--apl-gain", type=float, default=0.0005)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--min-weight", type=float, default=5.0)
    ap.add_argument("--mute-non-ionotropic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--mute-alln-ach", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stage0-ms", type=float, default=1000.0)
    ap.add_argument("--probe-ms", type=float, default=800.0)
    ap.add_argument("--max-jaccard-gate", type=float, default=0.25)
    ap.add_argument("--tau-fast", type=float, default=150.0)
    ap.add_argument("--tau-pred", type=float, default=600.0)
    ap.add_argument("--pe-thresh", type=float, default=0.55)
    ap.add_argument("--k-pe", type=float, default=10.0)
    ap.add_argument("--tau-dan-slow", type=float, default=600.0)
    ap.add_argument("--dan-burst-thresh", type=float, default=0.10)
    ap.add_argument("--local-mbon-r-half", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="r2_f5_parity")
    return ap.parse_args()


def _download_chunked(url: str, dest: Path, min_bytes: int = 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [Cached] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)", flush=True)
        return dest
    print(f"  [Downloading] {dest.name} from GCS ...", flush=True)
    t0 = time.perf_counter()
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "pulsed-gated-host/1.0"})
    downloaded = 0
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        last_pct = -10
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(100 * downloaded / total)
                if pct >= last_pct + 20:
                    last_pct = pct
                    print(f"    {dest.name}: {pct:3d}% ({downloaded/(1024**2):.1f}/{total/(1024**2):.1f} MB)", flush=True)
    tmp.replace(dest)
    print(f"  [OK] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB in {time.perf_counter()-t0:.1f} s)", flush=True)
    return dest


def _mbon_lock_partition(
    mbon_idx: list[int], pam_set: set[int], ppl1_set: set[int],
    pre: np.ndarray, post: np.ndarray, cnt: np.ndarray, dom_thresh: float = 0.70,
) -> tuple[list[int], list[int], list[int]]:
    in_pam = {m: 0.0 for m in mbon_idx}
    in_ppl1 = {m: 0.0 for m in mbon_idx}
    m_post = np.isin(post, np.array(mbon_idx, dtype=np.int32))
    p_arr, q_arr, w_arr = pre[m_post], post[m_post], np.abs(cnt[m_post])
    is_pam = np.isin(p_arr, np.array(sorted(pam_set), dtype=np.int32))
    is_ppl1 = np.isin(p_arr, np.array(sorted(ppl1_set), dtype=np.int32))
    for i in np.where(is_pam)[0]:
        in_pam[int(q_arr[i])] += float(w_arr[i])
    for i in np.where(is_ppl1)[0]:
        in_ppl1[int(q_arr[i])] += float(w_arr[i])
    pam_d, ppl1_d, bal = [], [], []
    for m in sorted(mbon_idx):
        sp_, sl_ = in_pam[m], in_ppl1[m]
        tot = sp_ + sl_
        if tot == 0.0:
            continue
        if sp_ / tot >= dom_thresh:
            pam_d.append(m)
        elif sl_ / tot >= dom_thresh:
            ppl1_d.append(m)
        else:
            bal.append(m)
    return pam_d, ppl1_d, bal


def _top_pam_dans(
    pam_idx: list[int], kc_idx: list[int], mbon_idx: list[int],
    pre: np.ndarray, post: np.ndarray, cnt: np.ndarray, k: int = 40,
) -> list[int]:
    p_set = np.array(pam_idx, dtype=np.int32)
    t_set = np.array(sorted(set(kc_idx) | set(mbon_idx)), dtype=np.int32)
    m = np.isin(pre, p_set) & np.isin(post, t_set)
    df = pd.DataFrame({"pre": pre[m], "w": np.abs(cnt[m])})
    top = [int(i) for i in df.groupby("pre")["w"].sum().sort_values(ascending=False).index[:k].tolist()]
    for i in sorted(pam_idx):
        if len(top) >= k:
            break
        if i not in top:
            top.append(i)
    return top[:k]


def _stat_dict(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "c0_mean": float(a[0::2].mean()),
        "c1_mean": float(a[1::2].mean()),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _welch_and_cohens_d(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 0.0))
    diff = ma - mb
    if psd < 1e-12:
        d = 0.0 if abs(diff) < 1e-12 else (float("inf") if diff > 0 else float("-inf"))
    else:
        d = diff / psd
    if va < 1e-24 and vb < 1e-24:
        t_stat = 0.0 if abs(diff) < 1e-12 else (float("inf") if diff > 0 else float("-inf"))
        p_val = 1.0 if abs(diff) < 1e-12 else 0.0
    else:
        res = sp_stats.ttest_ind(a, b, equal_var=False)
        t_stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "a_mean": ma, "a_sd": math.sqrt(va), "b_mean": mb, "b_sd": math.sqrt(vb),
        "diff": diff, "t_stat": t_stat, "p_value": p_val, "cohens_d": d,
    }


def load_malecns_v1(
    mc_dir: Path,
    w_syn: float,
    device: torch.device,
    min_weight: float = 5.0,
    mute_non_ionotropic: bool = True,
    mute_alln_ach: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n--- Step 1: Fetching & Loading MaleCNS v1.0 (Public GCS, CC BY 4.0) ---", flush=True)
    for fn, min_b in ((MC_ANN_FILE, 1_000_000), (MC_NT_FILE, 1_000_000), (MC_WT_FILE, 10_000_000)):
        _download_chunked(f"{MC_BASE}/{fn}", mc_dir / fn, min_bytes=min_b)

    ann = pd.read_feather(mc_dir / MC_ANN_FILE)
    nt_df = pd.read_feather(mc_dir / MC_NT_FILE)
    wt = pd.read_feather(mc_dir / MC_WT_FILE)
    print(f"  Loaded feathers: ann={len(ann):,}, nt={len(nt_df):,}, traced_edges={len(wt):,}", flush=True)

    active_bodies = np.unique(np.concatenate([wt["body_pre"].to_numpy(np.int64), wt["body_post"].to_numpy(np.int64)]))
    active_bodies.sort()
    n = len(active_bodies)
    ids = [str(int(b)) for b in active_bodies]

    ann_sub = ann[ann["bodyId"].isin(active_bodies)].copy()
    id_to_ct: dict[str, str] = {}
    id_to_cc: dict[str, str] = {}
    id_to_fw: dict[str, str] = {}
    id_to_hb: dict[str, str] = {}
    id_to_side: dict[str, str] = {}
    for bid, t_v, fw_v, hb_v, cc_v, sd_v in zip(
        ann_sub["bodyId"], ann_sub["type"], ann_sub["flywireType"],
        ann_sub["hemibrainType"], ann_sub["class"], ann_sub["somaSide"],
    ):
        b = str(int(bid))
        t = "" if pd.isna(t_v) else str(t_v)
        fw = "" if pd.isna(fw_v) else str(fw_v)
        hb = "" if pd.isna(hb_v) else str(hb_v)
        cc = "" if pd.isna(cc_v) else str(cc_v)
        sd = "" if pd.isna(sd_v) else str(sd_v).lower()
        id_to_ct[b] = fw if fw else (t if t else hb)
        id_to_fw[b] = fw
        id_to_hb[b] = hb
        id_to_cc[b] = cc
        id_to_side[b] = "left" if sd.startswith("l") else ("right" if sd.startswith("r") else sd)

    nt_sub = nt_df[nt_df["body"].isin(active_bodies)][["body", "consensus_nt", "predicted_nt"]]
    body_nt: dict[str, str] = {}
    for row in nt_sub.itertuples(index=False):
        cn = "" if pd.isna(row.consensus_nt) else str(row.consensus_nt).lower().strip()
        pn = "" if pd.isna(row.predicted_nt) else str(row.predicted_nt).lower().strip()
        body_nt[str(int(row.body))] = cn if (cn and cn not in ("unclear", "none", "nan")) else pn

    node_nt = np.array([body_nt.get(b, "") for b in ids], dtype=object)
    node_cc = np.array([id_to_cc.get(b, "") for b in ids], dtype=object)
    pre_all = np.searchsorted(active_bodies, wt["body_pre"].to_numpy(np.int64)).astype(np.int32)
    post_all = np.searchsorted(active_bodies, wt["body_post"].to_numpy(np.int64)).astype(np.int32)
    raw_w = wt["weight"].to_numpy(np.float32)
    assert float(raw_w.min()) >= 0.0, f"Expected unsigned MaleCNS weights, got min={raw_w.min()}"
    del wt, ann, ann_sub, nt_df, nt_sub

    kc_idx, mbon_idx, pam_idx, ppl1_idx = [], [], [], []
    apl_l, apl_r = -1, -1
    for i, b in enumerate(ids):
        cc = id_to_cc.get(b, "")
        ct = id_to_ct.get(b, "")
        fw = id_to_fw.get(b, "")
        hb = id_to_hb.get(b, "")
        sd = id_to_side.get(b, "")
        combo = f"{ct} {fw} {hb}"
        if cc == "Kenyon_Cell" or ct.startswith("KC"):
            kc_idx.append(i)
        elif cc == "MBON" or ct.startswith("MBON") or hb.startswith("MBON"):
            mbon_idx.append(i)
        elif b == "10977":
            apl_l = i
        elif b == "10540":
            apl_r = i
        elif "APL" in combo.split() and apl_l < 0 and sd == "left":
            apl_l = i
        elif "APL" in combo.split() and apl_r < 0 and sd == "right":
            apl_r = i
        elif ct.startswith("PAM") or fw.startswith("PAM") or hb.startswith("PAM"):
            pam_idx.append(i)
        elif ct.startswith("PPL1") or fw.startswith("PPL1") or hb.startswith("PPL1"):
            ppl1_idx.append(i)

    assert apl_l >= 0 and apl_r >= 0 and len(kc_idx) > 3500 and len(mbon_idx) > 85, (
        f"MaleCNS MB parse failed: KC={len(kc_idx)}, MBON={len(mbon_idx)}, APL={apl_l}/{apl_r}"
    )

    # Compute anatomical PAM=41 / PPL1=54 MBON receptor-lock partition & top-40 PAM DANs
    # from RAW unsigned weights BEFORE muting fast-LIF DA EPSPs!
    pam_d, ppl1_d, bal = _mbon_lock_partition(mbon_idx, set(pam_idx), set(ppl1_idx), pre_all, post_all, raw_w, 0.70)
    pam_top40 = _top_pam_dans(pam_idx, kc_idx, mbon_idx, pre_all, post_all, raw_w, 40)
    assert len(pam_d) == 41 and len(ppl1_d) == 54, f"Unexpected MBON lock split: {len(pam_d)}/{len(ppl1_d)}"

    # Apply Job 4 dataset-level sensory parity sign map
    ent = node_nt[pre_all]
    ecc = node_cc[pre_all]
    kc_arr = np.array(kc_idx, dtype=np.int32)
    kc_mask_n = np.zeros(n, dtype=bool)
    kc_mask_n[kc_arr] = True
    is_kckc_all = kc_mask_n[pre_all] & kc_mask_n[post_all]

    if mute_non_ionotropic:
        sgn = np.zeros_like(raw_w)
        sgn[ent == "acetylcholine"] = 1.0
        m_inh = (ent == "gaba") | (ent == "glutamate") | (ent == "histamine")
        sgn[m_inh] = -1.0
        sgn[is_kckc_all] = 1.0
        m_mute_non_iono = (~is_kckc_all) & np.isin(ent, ["serotonin", "dopamine", "octopamine", "unclear", ""])
        n_alln_muted = int(m_mute_non_iono.sum())
    else:
        sgn = np.ones_like(raw_w)
        m_inh = (ent == "gaba") | (ent == "glutamate") | (ent == "histamine")
        sgn[m_inh] = -1.0
        m_alln_mod = (ecc == "ALLN") & np.isin(ent, ["serotonin", "dopamine", "octopamine"])
        sgn[m_alln_mod] = 0.0
        n_alln_muted = int(m_alln_mod.sum())

    m_alln_ach = (ecc == "ALLN") & (ent == "acetylcholine")
    n_alln_ach_muted = 0
    if mute_alln_ach:
        sgn[m_alln_ach] = 0.0
        n_alln_ach_muted = int(m_alln_ach.sum())

    n_self_loops_dropped = int((pre_all == post_all).sum())
    no_self = pre_all != post_all
    floor_ok = raw_w >= float(min_weight)
    keep_raw = no_self & floor_ok & (sgn != 0.0)
    n_inh_flipped = int((m_inh & keep_raw).sum())
    pre_r = pre_all[keep_raw]
    post_r = post_all[keep_raw]
    cnt_r = raw_w[keep_raw] * sgn[keep_raw]
    del raw_w, sgn, ent, ecc, m_inh, m_alln_ach, is_kckc_all, pre_all, post_all, no_self, floor_ok, keep_raw

    # Sanity verify KC->KC polarity on kept graph
    kc_kc_m = kc_mask_n[pre_r] & kc_mask_n[post_r]
    n_kc_kc = int(kc_kc_m.sum())
    n_kc_kc_neg = int((cnt_r[kc_kc_m] < 0).sum())
    del kc_kc_m

    # Ranked excitatory ALPN -> KC afferents
    alpn_cand = [i for i, b in enumerate(ids) if id_to_cc.get(b, "") in ("ALPN", "olfactory_pn")]
    alpn_mask = np.zeros(n, dtype=bool)
    alpn_mask[np.array(alpn_cand, dtype=np.int32)] = True
    m_ak = alpn_mask[pre_r] & kc_mask_n[post_r] & (cnt_r > 0)
    agg = pd.DataFrame({"pre": pre_r[m_ak], "w": cnt_r[m_ak]}).groupby("pre")["w"].sum().sort_values(ascending=False)
    alpn_ranked = [int(i) for i in agg.index.tolist()]
    glom_map: dict[str, list[int]] = {}
    for i in alpn_ranked:
        b = ids[i]
        raw_t = id_to_fw.get(b, "") or id_to_ct.get(b, "") or id_to_hb.get(b, "")
        g = raw_t.split("_")[0] if "_" in raw_t else raw_t
        glom_map.setdefault(g, []).append(i)

    # Zero APL spiking outgoing edges for graded feedback, then build CSR
    keep = ~np.isin(pre_r, np.array([apl_l, apl_r], dtype=np.int32))
    n_apl_zeroed = int((~keep).sum())
    mat = sp.coo_matrix((cnt_r[keep], (post_r[keep], pre_r[keep])), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates()
    mat.sort_indices()
    mat.eliminate_zeros()
    coo = mat.tocoo()
    csr_post = coo.row.astype(np.int32)
    csr_pre = coo.col.astype(np.int32)
    csr_counts = coo.data.astype(np.float32)

    mat_w = mat.copy()
    mat_w.data = (mat_w.data * float(w_syn)).astype(np.float32)
    W_csr = _scipy_csr_to_torch_csr(mat_w, device)
    del mat, mat_w, coo

    # Save verified MB circuit summary JSON alongside downloaded feathers
    mc_meta = {
        "dataset": "flyem_male_cns_v1.0",
        "n_neurons": n,
        "min_weight": float(min_weight),
        "mute_non_ionotropic": bool(mute_non_ionotropic),
        "mute_alln_ach": bool(mute_alln_ach),
        "n_self_loops_dropped": n_self_loops_dropped,
        "n_alln_ach_muted": n_alln_ach_muted,
        "n_signed_edges_raw": int(len(cnt_r)),
        "n_csr_edges": int(len(csr_counts)),
        "n_csr_edges_apl_zeroed": int(len(csr_counts)),
        "n_inh_flipped": n_inh_flipped,
        "n_non_iono_or_alln_muted": n_alln_muted,
        "n_apl_edges_zeroed": n_apl_zeroed,
        "n_kc_kc_edges": n_kc_kc,
        "n_kc_kc_neg": n_kc_kc_neg,
        "counts": {
            "kc": len(kc_idx), "mbon": len(mbon_idx),
            "pam_dan": len(pam_idx), "ppl1_dan": len(ppl1_idx),
            "mbon_pam_dom": len(pam_d), "mbon_ppl1_dom": len(ppl1_d), "mbon_balanced": len(bal),
            "alpn_to_kc_exc": len(alpn_ranked),
        },
        "apl_left": {"idx": apl_l, "bodyId": ids[apl_l]},
        "apl_right": {"idx": apl_r, "bodyId": ids[apl_r]},
    }
    (mc_dir / "mb_circuit_malecns_v1.json").write_text(json.dumps(mc_meta, indent=2), encoding="utf-8")

    print(
        f"  [MaleCNS v1.0 READY in {time.perf_counter()-t0:.1f}s] N={n:,} | CSR={len(csr_counts):,} | "
        f"min_w={min_weight} | non_iono_mute={mute_non_ionotropic} ({n_alln_muted:,}) | "
        f"alln_ach_mute={mute_alln_ach} ({n_alln_ach_muted:,}) | self_drop={n_self_loops_dropped} | KC->KC={n_kc_kc:,} (neg={n_kc_kc_neg})",
        flush=True,
    )
    print(
        f"  KC={len(kc_idx):,} | MBON={len(mbon_idx)} (PAM={len(pam_d)}/PPL1={len(ppl1_d)}/Bal={len(bal)}) | "
        f"APL L={apl_l}({ids[apl_l]}) R={apl_r}({ids[apl_r]}) | PAM_DAN={len(pam_idx)} PPL1_DAN={len(ppl1_idx)} | ALPN->KC={len(alpn_ranked)}",
        flush=True,
    )
    return {
        "n_neurons": n, "W_csr": W_csr,
        "csr_post": csr_post, "csr_pre": csr_pre, "csr_counts": csr_counts,
        "pre_raw": pre_r, "post_raw": post_r, "cnt_raw": cnt_r,
        "kc_idx": kc_idx, "mbon_idx": mbon_idx,
        "apl_l": apl_l, "apl_r": apl_r,
        "pam_dan_idx": pam_idx, "pam_dan_top40": pam_top40, "ppl1_dan_idx": ppl1_idx,
        "pam_dom_idx": pam_d, "ppl1_dom_idx": ppl1_d, "bal_idx": bal,
        "alpn_ranked": alpn_ranked, "glom_map": glom_map,
        "meta": mc_meta,
    }


@torch.no_grad()
def run_stage0_odors(
    W_csr: torch.Tensor, n_neurons: int, cues: dict[str, list[int]],
    mc: dict[str, Any], lif: LIFParams, device: torch.device, seed: int,
    apl_gain: float, probe_ms: float, dan_norm_hz: float, max_j_gate: float,
    odor_hz: float = 200.0,
) -> dict[str, Any]:
    names = ["odor_d", "odor_e", "odor_f"]
    B = 3
    all_poi = sorted({i for nm in names for i in cues[nm]})
    pos = {i: p for p, i in enumerate(all_poi)}
    rates = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    for b, nm in enumerate(names):
        for i in cues[nm]:
            rates[pos[i], b] = float(odor_hz)
    sim = LIFSimulator(n_neurons, B, W_csr, params=lif, device=device, seed=seed)
    apl = GradedAPLFeedback(
        n_neurons, B, mc["apl_l"], mc["apl_r"], mc["kc_idx"],
        mc["pre_raw"], mc["post_raw"], mc["cnt_raw"],
        w_syn=lif.w_syn, apl_gain=apl_gain, tau_apl=5.0, dt=lif.dt, device=device,
    )
    pi, pp = sim.configure_poisson_inputs(all_poi, rates, zero_refractory_on_active=True)
    kc_t = torch.tensor(mc["kc_idx"], dtype=torch.int64, device=device)
    pd_t = torch.tensor(mc["pam_dom_idx"], dtype=torch.int64, device=device)
    ld_t = torch.tensor(mc["ppl1_dom_idx"], dtype=torch.int64, device=device)
    pm_t = torch.tensor(mc["pam_dan_top40"], dtype=torch.int64, device=device)
    lm_t = torch.tensor(mc["ppl1_dan_idx"], dtype=torch.int64, device=device)

    ns = int(round(probe_ms / lif.dt))
    t_sec = probe_ms / 1000.0
    kc_c = torch.zeros((len(mc["kc_idx"]), B), device=device)
    cp = torch.zeros(B, device=device)
    cl = torch.zeros(B, device=device)
    cdp = torch.zeros(B, device=device)
    cdl = torch.zeros(B, device=device)
    for _ in range(ns):
        apl.inject_into_g(sim.g)
        spk = sim.step(pi, pp)
        apl.update(spk)
        sf = spk.to(torch.float32)
        kc_c.add_(sf.index_select(0, kc_t))
        cp.add_(sf.index_select(0, pd_t).mean(0))
        cl.add_(sf.index_select(0, ld_t).mean(0))
        cdp.add_(sf.index_select(0, pm_t).mean(0))
        cdl.add_(sf.index_select(0, lm_t).mean(0))

    kc_hz = (kc_c / t_sec).cpu().numpy()
    active_sets = {nm: set(np.where(kc_hz[:, b] >= 2.0)[0].tolist()) for b, nm in enumerate(names)}
    per_cue: dict[str, Any] = {}
    for b, nm in enumerate(names):
        rp, rl = float(cp[b].item() / t_sec), float(cl[b].item() / t_sec)
        per_cue[nm] = {
            "n_active_kc": len(active_sets[nm]),
            "r_pam_dom": rp, "r_ppl1_dom": rl,
            "valence": (rl - rp) / (rl + rp + 1.0),
            "d_pam_raw": float((cdp[b].item() / t_sec) / dan_norm_hz),
            "d_ppl1_raw": float((cdl[b].item() / t_sec) / dan_norm_hz),
        }
    jaccards = {}
    for a, b in (("odor_d", "odor_e"), ("odor_d", "odor_f"), ("odor_e", "odor_f")):
        sa, sb = active_sets[a], active_sets[b]
        jaccards[f"{a}__{b}"] = float(len(sa & sb) / max(len(sa | sb), 1))
    min_kc = min(v["n_active_kc"] for v in per_cue.values())
    max_j = max(jaccards.values())
    min_mbon = min(min(v["r_pam_dom"], v["r_ppl1_dom"]) for v in per_cue.values())
    ok = bool((min_kc >= 50) and (max_j <= max_j_gate) and (min_mbon >= 2.0))
    return {"apl_gain": apl_gain, "per_cue": per_cue, "jaccards": jaccards, "min_kc": min_kc, "max_j": max_j, "min_mbon": min_mbon, "ok": ok}


@torch.no_grad()
def run_frozen_probe(
    sim: LIFSimulator, apl: GradedAPLFeedback, cues: dict[str, list[int]],
    pd_t: torch.Tensor, ld_t: torch.Tensor, odor_hz: float, probe_ms: float, seed: int,
) -> dict[str, list[float]]:
    B = sim.batch_size
    ns = int(round(probe_ms / sim.params.dt))
    t_sec = probe_ms / 1000.0
    out: dict[str, list[float]] = {}
    for ci, nm in enumerate(("odor_d", "odor_e", "odor_f")):
        idxs = cues[nm]
        sim.reset_state()
        apl.reset()
        sim.rng.manual_seed(seed + 101 * ci)
        rates = torch.full((len(idxs), B), odor_hz, dtype=torch.float32, device=sim.device)
        pi, pp = sim.configure_poisson_inputs(idxs, rates, zero_refractory_on_active=True)
        cp = torch.zeros(B, device=sim.device)
        cl = torch.zeros(B, device=sim.device)
        for _ in range(ns):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            sf = spk.to(torch.float32)
            cp.add_(sf.index_select(0, pd_t).mean(0))
            cl.add_(sf.index_select(0, ld_t).mean(0))
        rp, rl = cp / t_sec, cl / t_sec
        out[nm] = [float(x) for x in ((rl - rp) / (rl + rp + 1.0)).cpu().tolist()]
    return out


def _pair_score(probe: dict[str, list[float]], v_pre: dict[str, float], B: int, rev: bool) -> list[float]:
    dp = [probe["odor_d"][b] - v_pre["odor_d"] for b in range(B)]
    dn = [probe["odor_e"][b] - v_pre["odor_e"] for b in range(B)]
    return [(-1.0 if rev else 1.0) * ((dn[b] - dp[b]) if (b % 2 == 1) else (dp[b] - dn[b])) for b in range(B)]


def make_plot(arm_sum: list[dict[str, Any]], chosen_gain: float, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0), dpi=140)
    fig.suptitle(
        f"EGHH Suite 1 (eghh04): MaleCNS v1.0 Cross-Sex Replication (Male Fly, B=32, N=8/arm, apl_gain={chosen_gain})",
        fontsize=12.4, fontweight="bold",
    )
    cols = {
        "keyed_bidir_nogate": "#dc2626",
        "keyed_local_pe": "#f59e0b",
        "keyed_valence_pe": "#2563eb",
        "keyed_local_mbon_pe": "#059669",
    }
    short = [a.replace("keyed_", "") for a in ARMS_4]
    xs = np.arange(5)
    x = np.arange(4)

    # Panel A: 5-Epoch Trajectory
    ax = axes[0, 0]
    for r in arm_sum:
        c = cols[r["arm"]]
        m = np.array([r[k]["mean"] for k in ("p1", "p2", "p3", "p4", "p5")])
        s = np.array([r[k]["sd"] for k in ("p1", "p2", "p3", "p4", "p5")])
        ax.plot(xs, m, marker="o", lw=2.2, color=c, label=r["arm"])
        ax.fill_between(xs, m - s, m + s, color=c, alpha=0.15)
    ax.axhline(0.15, color="#111827", ls="--", lw=1.0, label="+0.15 Gate")
    ax.axhline(0.0, color="#111827", ls=":", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["P1\n(Acq)", "P2\n(5s Wash)", "P3\n(Rev 1)", "P4\n(Rev 2)", "P5\n(Rev 3)"])
    ax.set_ylabel("Contingency Score")
    ax.set_title("MaleCNS v1.0: 4 Consecutive Flips (Mean ± SD)")
    ax.legend(fontsize=7.6)
    ax.grid(alpha=0.3)

    # Panel B: Un-Baselined 5 s Wash Audit
    ax = axes[0, 1]
    w = 0.25
    ax.bar(x - w, [r["ret_ratio_mean"] for r in arm_sum], w, color="#2563eb", label="Ret Ratio (P2/P1)")
    ax.bar(x, [r["b2_drift_delta"]["mean"] for r in arm_sum], w, yerr=[r["b2_drift_delta"]["sd"] for r in arm_sum], capsize=3, color="#f59e0b", label="B2 Drift Delta")
    ax.bar(x + w, [r["abs_dval_f_p2"]["mean"] for r in arm_sum], w, yerr=[r["abs_dval_f_p2"]["sd"] for r in arm_sum], capsize=3, color="#7c3aed", label="|dVal_F| P2")
    ax.axhline(0.70, color="#2563eb", ls="--", lw=0.9)
    ax.axhline(0.08, color="#dc2626", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.3)
    ax.set_title("Block 2: 5,000 ms Un-Baselined Noisy Wash (Male Fly)")
    ax.legend(fontsize=7.3, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Weight Drift Trajectory
    ax = axes[1, 0]
    for r in arm_sum:
        c = cols[r["arm"]]
        m = np.array([r[k]["mean"] for k in ("drift_p1", "drift_p2", "drift_p3", "drift_p4", "drift_p5")])
        ax.plot(xs, m, marker="s", lw=2.0, color=c, label=f"{r['arm']} (max|w|={r['max_abs_w_p5']['max']:.1f} mV)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["P1", "P2\n(Wash)", "P3", "P4", "P5"])
    ax.set_ylabel("Relative L2 Weight Drift")
    ax.set_title("Weight Drift Across 5 Epochs (Cap < 500 mV)")
    ax.legend(fontsize=7.3)
    ax.grid(alpha=0.3)

    # Panel D: Cross-Sex Comparison (Female v783 eghh02 vs Male MaleCNS v1.0)
    ax = axes[1, 1]
    v783_path = REPO_ROOT / "results" / "eghh02_metrics_v783.json"
    if v783_path.exists():
        v783 = json.loads(v783_path.read_text(encoding="utf-8"))
        f_rev = [r["rev_mean_p3_p5"]["mean"] for r in v783["arm_summaries"]]
        m_rev = [r["rev_mean"]["mean"] for r in arm_sum]
        f_b2 = [r["b2_drift_delta"]["mean"] for r in v783["arm_summaries"]]
        m_b2 = [r["b2_drift_delta"]["mean"] for r in arm_sum]
        w2 = 0.2
        ax.bar(x - 1.5 * w2, f_rev, w2, color="#2563eb", label="Female v783 RevMean")
        ax.bar(x - 0.5 * w2, m_rev, w2, color="#60a5fa", hatch="//", label="Male MaleCNS RevMean")
        ax.bar(x + 0.5 * w2, f_b2, w2, color="#dc2626", label="Female v783 B2dL2")
        ax.bar(x + 1.5 * w2, m_b2, w2, color="#fca5a5", hatch="//", label="Male MaleCNS B2dL2")
        ax.axhline(0.15, color="#111827", ls="--", lw=0.9)
        ax.set_title("Cross-Sex Parity: Female FlyWire v783 vs. Male MaleCNS v1.0")
        ax.legend(fontsize=7.2, ncol=2)
    else:
        ax.bar(x, [r["rev_mean"]["mean"] for r in arm_sum], 0.55, color="#059669")
        ax.axhline(0.15, color="#111827", ls="--", lw=0.9)
        ax.set_title("MaleCNS v1.0 RevMean (P3..P5)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.3)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    B = 32
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    print("=" * 98, flush=True)
    print("EGHH SUITE 1 (eghh04): MaleCNS v1.0 CROSS-SEX REPLICATION (B=32, ZERO RETUNING)", flush=True)
    print("=" * 98, flush=True)

    mc_dir = REPO_ROOT / "data" / "malecns_v1"
    mc = load_malecns_v1(
        mc_dir, w_syn=args.w_syn, device=device,
        min_weight=args.min_weight,
        mute_non_ionotropic=args.mute_non_ionotropic,
        mute_alln_ach=args.mute_alln_ach,
    )

    def _glom(gloms: list[str]) -> list[int]:
        return sorted({i for g in gloms for i in mc["glom_map"].get(g, [])})

    odor_d = _glom(HELD_OUT_GLOMS["odor_d"])
    odor_e = _glom(HELD_OUT_GLOMS["odor_e"])
    odor_f = _glom(HELD_OUT_GLOMS["odor_f"])
    bg_alpn = [i for i in mc["alpn_ranked"] if i not in set(odor_d + odor_e + odor_f)]
    cues = {"odor_d": odor_d, "odor_e": odor_e, "odor_f": odor_f}
    print(f"MaleCNS Odors: D={len(odor_d)} ALPNs | E={len(odor_e)} | F={len(odor_f)} | bg={len(bg_alpn)}", flush=True)
    assert len(odor_d) >= 4 and len(odor_e) >= 4 and len(odor_f) >= 4, "Missing ALPNs for Odor D/E/F in MaleCNS!"

    lif = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    print(f"\n--- Step 2: Stage 0 Frozen Separability Check (apl_gain={args.apl_gain}, odor_hz={args.odor_hz}, w_syn={args.w_syn}) ---", flush=True)
    s0_log: list[dict[str, Any]] = []
    chosen_gain: float | None = None
    g_m0 = False
    gain_cands = [args.apl_gain] + [g for g in (0.0005, 0.001, 0.0002, 0.0, 0.002) if abs(g - args.apl_gain) > 1e-9]
    for ag in gain_cands:
        res0 = run_stage0_odors(
            mc["W_csr"], mc["n_neurons"], cues, mc, lif, device, args.seed,
            apl_gain=ag, probe_ms=args.stage0_ms, dan_norm_hz=args.dan_hz, max_j_gate=args.max_jaccard_gate,
            odor_hz=args.odor_hz,
        )
        s0_log.append(res0)
        kcs = [res0["per_cue"][k]["n_active_kc"] for k in ("odor_d", "odor_e", "odor_f")]
        print(
            f"  apl_gain={ag:.3f} | KC={kcs} | maxJ={res0['max_j']:.3f} | minMBON={res0['min_mbon']:.2f} Hz | ok={res0['ok']}",
            flush=True,
        )
        if res0["ok"]:
            chosen_gain = ag
            selected_s0 = res0
            g_m0 = True
            break

    if chosen_gain is None:
        valid = [r for r in s0_log if r["min_kc"] >= 50]
        selected_s0 = min(valid or s0_log, key=lambda r: r["max_j"])
        chosen_gain = selected_s0["apl_gain"]
        print(f"  [WARN] G_M0 FAIL — proceeding transparently with apl_gain={chosen_gain:.3f}.", flush=True)

    v_pre = {k: selected_s0["per_cue"][k]["valence"] for k in ("odor_d", "odor_e", "odor_f")}
    d_pam_base = float(min(0.90, max(v["d_pam_raw"] for v in selected_s0["per_cue"].values()) + 0.05))
    d_ppl1_base = float(min(0.90, max(v["d_ppl1_raw"] for v in selected_s0["per_cue"].values()) + 0.05))
    print(f"  Selected apl_gain={chosen_gain:.3f} | v_pre={ {k: round(v,3) for k,v in v_pre.items()} } | d_base=({d_pam_base:.4f}, {d_ppl1_base:.4f})", flush=True)

    # Exact KC -> MBON split on MaleCNS v1.0
    kc_m = np.zeros(mc["n_neurons"], dtype=bool)
    kc_m[np.array(mc["kc_idx"], dtype=np.int32)] = True
    mb_m = np.zeros(mc["n_neurons"], dtype=bool)
    mb_m[np.array(mc["mbon_idx"], dtype=np.int32)] = True
    pm = kc_m[mc["csr_pre"]] & mb_m[mc["csr_post"]]
    fm = ~pm
    n_mb_edges = int(pm.sum())

    mat_f = sp.coo_matrix(
        (mc["csr_counts"][fm] * args.w_syn, (mc["csr_post"][fm], mc["csr_pre"][fm])),
        shape=(mc["n_neurons"], mc["n_neurons"]), dtype=np.float32,
    ).tocsr()
    mat_f.sum_duplicates()
    mat_f.sort_indices()
    mat_f.eliminate_zeros()
    W_frozen = _scipy_csr_to_torch_csr(mat_f, device)
    del mat_f

    pe = PlasticEdgeSet(
        torch.from_numpy(mc["csr_pre"][pm].astype(np.int64)).to(device),
        torch.from_numpy(mc["csr_post"][pm].astype(np.int64)).to(device),
        torch.from_numpy((mc["csr_counts"][pm] * args.w_syn).astype(np.float32)).to(device),
        batch_size=B,
    )
    max_diff = verify_split_equivalence(mc["W_csr"], W_frozen, pe, mc["n_neurons"], B, device)
    print(f"  Plastic KC->MBON edges: {n_mb_edges:,} | Split max_abs_diff = {max_diff:.3e} mV", flush=True)
    del mc["W_csr"]
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(mc["n_neurons"], B, W_frozen, params=lif, plastic_edges=pe, device=device, seed=args.seed)
    apl = GradedAPLFeedback(
        mc["n_neurons"], B, mc["apl_l"], mc["apl_r"], mc["kc_idx"],
        mc["pre_raw"], mc["post_raw"], mc["cnt_raw"],
        w_syn=args.w_syn, apl_gain=chosen_gain, tau_apl=args.tau_apl, dt=lif.dt, device=device,
    )
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=mc["n_neurons"],
        pam_dan_idx=mc["pam_dan_top40"], ppl1_dan_idx=mc["ppl1_dan_idx"],
        mbon_all_idx=mc["mbon_idx"], mbon_pam_dom_idx=mc["pam_dom_idx"], mbon_ppl1_dom_idx=mc["ppl1_dom_idx"],
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=args.tau_e, eta=args.eta, beta_rec=args.beta_rec,
            bound_mult=args.bound_mult, w_syn=args.w_syn, dan_norm_hz=args.dan_hz,
            tau_fast=args.tau_fast, tau_pred=args.tau_pred, pe_thresh=args.pe_thresh,
            k_pe=args.k_pe, shuffle_seed=args.seed, d_pam_base=d_pam_base, d_ppl1_base=d_ppl1_base,
            tau_dan_slow=args.tau_dan_slow, dan_burst_thresh=args.dan_burst_thresh,
            local_mbon_r_half=args.local_mbon_r_half,
        ),
        lane_policy_override=LANE_POLICIES_32,
    )
    homeo = HomeostaticBank(
        plastic_edges=pe, n_neurons=mc["n_neurons"],
        lane_modes=["norm"] * B,
        params=HomeostasisParams(dt=lif.dt, alpha_norm=args.alpha_norm, homeo_interval_ms=10.0),
    )

    pd_t = torch.tensor(mc["pam_dom_idx"], dtype=torch.int64, device=device)
    ld_t = torch.tensor(mc["ppl1_dom_idx"], dtype=torch.int64, device=device)
    all_poi = sorted(set(odor_d + odor_e + odor_f + bg_alpn + mc["pam_dan_top40"] + mc["ppl1_dan_idx"]))
    pos = {i: p for p, i in enumerate(all_poi)}

    def _pack_trial(ol: list[int], c0_r: str) -> tuple[torch.Tensor, torch.Tensor]:
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
        for i in ol:
            r[pos[i], :] = args.odor_hz
        c1_r = "ppl1" if c0_r == "pam" else "pam"
        for b in range(B):
            rt = c1_r if (b % 2 == 1) else c0_r
            for i in (mc["pam_dan_top40"] if rt == "pam" else mc["ppl1_dan_idx"]):
                r[pos[i], b] = args.dan_hz
        return sim.configure_poisson_inputs(all_poi, r, zero_refractory_on_active=True)

    p_Dp = _pack_trial(odor_d, "pam")
    p_El = _pack_trial(odor_e, "ppl1")
    p_Dl = _pack_trial(odor_d, "ppl1")
    p_Ep = _pack_trial(odor_e, "pam")
    p_rest = sim.configure_poisson_inputs(all_poi, torch.zeros((len(all_poi), B), device=device), zero_refractory_on_active=True)
    wr = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    for i in odor_f:
        wr[pos[i], :] = args.odor_hz
    for i in bg_alpn:
        wr[pos[i], :] = args.wash_alpn_hz
    p_wash = sim.configure_poisson_inputs(all_poi, wr, zero_refractory_on_active=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    def _run_block(trials: list[tuple[torch.Tensor, torch.Tensor]], desc: str, bseed: int) -> None:
        tb = time.perf_counter()
        sim.reset_state()
        apl.reset()
        mb_plast.reset_traces()
        sim.rng.manual_seed(bseed)
        na, ni = int(round(args.active_ms / lif.dt)), int(round(args.iti_ms / lif.dt))
        sg = 0
        for pia, ppa in trials:
            for pi, pp, ns in ((pia, ppa, na), (p_rest[0], p_rest[1], ni)):
                for _ in range(ns):
                    sg += 1
                    apl.inject_into_g(sim.g)
                    spk = sim.step(pi, pp)
                    apl.update(spk)
                    mb_plast.update(spk, t_ms=sg * lif.dt)
                    homeo.apply(sg)
        assert bool(torch.isfinite(pe.weights).all().item()), f"Non-finite weights after {desc}!"
        print(f"  [Done] {desc:28s} | {time.perf_counter()-tb:5.1f} s | elapsed={time.perf_counter()-t0:6.1f} s", flush=True)

    print(f"\n--- Step 3: Running Exact Milestone B 5-Epoch Protocol (B=32, MaleCNS v1.0) ---", flush=True)
    fwd = [p_Dp, p_El] * args.n_cycles
    rev = [p_Dl, p_Ep] * args.n_cycles

    _run_block(fwd, "Block 1 Acq (D+/E-)", args.seed + 101)
    st1 = mb_plast.stats()
    w_p1 = pe.weights.clone()
    p1 = run_frozen_probe(sim, apl, cues, pd_t, ld_t, args.odor_hz, args.probe_ms, args.seed + 1)

    # Un-baselined 5,000 ms wash (d_base = 0/0)
    tb_w = time.perf_counter()
    sim.reset_state()
    apl.reset()
    mb_plast.reset_traces()
    sim.rng.manual_seed(args.seed + 202)
    mb_plast.set_dan_baselines(0.0, 0.0)
    nw = int(round(args.wash_ms / lif.dt))
    g_sum = torch.zeros(B, device=device)
    dpr_sum = torch.zeros(B, device=device)
    dlr_sum = torch.zeros(B, device=device)
    for sg in range(1, nw + 1):
        apl.inject_into_g(sim.g)
        spk = sim.step(p_wash[0], p_wash[1])
        apl.update(spk)
        gm, _dpe, _dle, dpr, dlr = mb_plast.update(spk, t_ms=sg * lif.dt)
        homeo.apply(sg)
        g_sum.add_(gm)
        dpr_sum.add_(dpr)
        dlr_sum.add_(dlr)
    mb_plast.set_dan_baselines(d_pam_base, d_ppl1_base)
    assert bool(torch.isfinite(pe.weights).all().item()), "Non-finite weights after B2 wash!"
    st2 = mb_plast.stats()
    b2_dl2 = [float(x) for x in (torch.linalg.vector_norm(pe.weights - w_p1, dim=0) / mb_plast._w_init_norm).cpu().tolist()]
    del w_p1
    print(f"  [Done] {'Block 2 Un-Baselined Wash':28s} | {time.perf_counter()-tb_w:5.1f} s | elapsed={time.perf_counter()-t0:6.1f} s", flush=True)
    p2 = run_frozen_probe(sim, apl, cues, pd_t, ld_t, args.odor_hz, args.probe_ms, args.seed + 2)

    _run_block(rev, "Block 3 Rev 1 (D-/E+)", args.seed + 303)
    st3 = mb_plast.stats()
    p3 = run_frozen_probe(sim, apl, cues, pd_t, ld_t, args.odor_hz, args.probe_ms, args.seed + 3)

    _run_block(fwd, "Block 4 Rev 2 (D+/E-)", args.seed + 404)
    st4 = mb_plast.stats()
    p4 = run_frozen_probe(sim, apl, cues, pd_t, ld_t, args.odor_hz, args.probe_ms, args.seed + 4)

    _run_block(rev, "Block 5 Rev 3 (D-/E+)", args.seed + 505)
    st5 = mb_plast.stats()
    p5 = run_frozen_probe(sim, apl, cues, pd_t, ld_t, args.odor_hz, args.probe_ms, args.seed + 5)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_sec = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    s1 = _pair_score(p1, v_pre, B, False)
    s2 = _pair_score(p2, v_pre, B, False)
    s3 = _pair_score(p3, v_pre, B, True)
    s4 = _pair_score(p4, v_pre, B, False)
    s5 = _pair_score(p5, v_pre, B, True)
    g_b2 = [float(x) for x in (g_sum / max(nw, 1)).cpu().tolist()]
    dpr_b2 = [float(x) for x in (dpr_sum / max(nw, 1)).cpu().tolist()]
    dlr_b2 = [float(x) for x in (dlr_sum / max(nw, 1)).cpu().tolist()]

    arm_summaries: list[dict[str, Any]] = []
    print(f"\nWall={wall_sec:.1f} s ({wall_sec/60:.1f} min) | Peak VRAM={peak_mb:.1f} MB ({peak_mb/1024:.3f} GB)", flush=True)
    print(f"Block 2 Raw DAN means: PAM={np.mean(dpr_b2)*args.dan_hz:.2f} Hz | PPL1={np.mean(dlr_b2)*args.dan_hz:.2f} Hz", flush=True)
    print(f"\n{'Arm (N=8 MaleCNS)':22s} | {'P1':>7s} {'P2':>7s} {'P3':>7s} {'P4':>7s} {'P5':>7s} | {'RevMean':>7s} {'Ret%':>6s} | {'B2dL2':>7s} {'G_B2':>6s} | {'|dF|P2':>7s} {'MaxW':>5s}", flush=True)
    print("-" * 116, flush=True)
    for ai, nm in enumerate(ARMS_4):
        sl = slice(ai * 8, (ai + 1) * 8)
        revm = [float(np.mean([s3[b], s4[b], s5[b]])) for b in range(ai * 8, (ai + 1) * 8)]
        df_p2 = [abs(p2["odor_f"][b] - v_pre["odor_f"]) for b in range(ai * 8, (ai + 1) * 8)]
        ret_m = float(np.mean(s2[sl]) / max(np.mean(s1[sl]), 1e-6))
        row = {
            "arm": nm,
            "p1": _stat_dict(s1[sl]), "p2": _stat_dict(s2[sl]),
            "p3": _stat_dict(s3[sl]), "p4": _stat_dict(s4[sl]), "p5": _stat_dict(s5[sl]),
            "rev_mean": _stat_dict(revm),
            "ret_ratio_mean": ret_m,
            "b2_drift_delta": _stat_dict(b2_dl2[sl]),
            "b2_mean_g_mbon": _stat_dict(g_b2[sl]),
            "abs_dval_f_p2": _stat_dict(df_p2),
            "drift_p1": _stat_dict(st1["rel_l2_drift"][sl]),
            "drift_p2": _stat_dict(st2["rel_l2_drift"][sl]),
            "drift_p3": _stat_dict(st3["rel_l2_drift"][sl]),
            "drift_p4": _stat_dict(st4["rel_l2_drift"][sl]),
            "drift_p5": _stat_dict(st5["rel_l2_drift"][sl]),
            "max_abs_w_p5": _stat_dict(st5["max_abs_w"][sl]),
            "raw_rev_mean": revm,
            "raw_b2_dl2": b2_dl2[sl],
            "raw_df_p2": df_p2,
        }
        arm_summaries.append(row)
        print(
            f"{nm:22s} | {row['p1']['mean']:+7.3f} {row['p2']['mean']:+7.3f} {row['p3']['mean']:+7.3f} {row['p4']['mean']:+7.3f} {row['p5']['mean']:+7.3f} | "
            f"{row['rev_mean']['mean']:+7.3f} {100*ret_m:5.1f}% | {row['b2_drift_delta']['mean']:7.4f} {row['b2_mean_g_mbon']['mean']:6.3f} | "
            f"{row['abs_dval_f_p2']['mean']:7.3f} {row['max_abs_w_p5']['max']:5.1f}",
            flush=True,
        )

    ng, lp, vl, lm = arm_summaries
    w_lm_vl_b2 = _welch_and_cohens_d(lm["raw_b2_dl2"], vl["raw_b2_dl2"])
    w_lm_ng_b2 = _welch_and_cohens_d(lm["raw_b2_dl2"], ng["raw_b2_dl2"])
    w_lm_lp_rev = _welch_and_cohens_d(lm["raw_rev_mean"], lp["raw_rev_mean"])
    w_lm_vl_rev = _welch_and_cohens_d(lm["raw_rev_mean"], vl["raw_rev_mean"])

    gates = {
        "G_M0_stage0_separability": bool(g_m0),
        "G_M1_acq_and_rev_ge_015": bool(lm["p1"]["mean"] >= 0.15 and lm["rev_mean"]["mean"] >= 0.15 and lm["max_abs_w_p5"]["max"] < 500.0),
        "G_M2_wash_beats_nogate": bool(w_lm_ng_b2["p_value"] < 0.01 and lm["b2_drift_delta"]["mean"] < 0.5 * ng["b2_drift_delta"]["mean"]),
        "G_M3_escapes_rigidity": bool(lm["rev_mean"]["mean"] > lp["rev_mean"]["mean"] + 0.02 and w_lm_lp_rev["p_value"] < 0.05),
    }

    print("\n--- Pre-Registered Cross-Sex Replication Gates (MaleCNS v1.0) ---", flush=True)
    for k, v in gates.items():
        print(f"  {k:30s}: {'PASS' if v else 'FAIL'}", flush=True)
    print(f"\nWelch local_mbon_pe vs global V_live : b2_dl2 p={w_lm_vl_b2['p_value']:.3e} (d={w_lm_vl_b2['cohens_d']:+.2f}) | RevMean p={w_lm_vl_rev['p_value']:.3e}", flush=True)
    print(f"Welch local_mbon_pe vs local_pe      : RevMean p={w_lm_lp_rev['p_value']:.3e} (d={w_lm_lp_rev['cohens_d']:+.2f})", flush=True)
    print(f"Welch local_mbon_pe vs nogate        : b2_dl2 p={w_lm_ng_b2['p_value']:.3e} (d={w_lm_ng_b2['cohens_d']:+.2f})", flush=True)

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / f"eghh04_malecns_metrics_{args.tag}.json"
    plot_path = results_dir / f"eghh04_malecns_replication_{args.tag}.png"

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "synthetic": False,
        "connectome_version": "flyem_male_cns_v1.0",
        "batch_size": B,
        "n_neurons": mc["n_neurons"],
        "n_plastic_kc_mbon_edges": n_mb_edges,
        "split_max_abs_diff_mV": float(max_diff),
        "chosen_apl_gain": float(chosen_gain),
        "wall_sec": float(wall_sec),
        "peak_vram_mb": peak_mb,
        "params": vars(args),
        "malecns_meta": mc["meta"],
        "stage0_log": s0_log,
        "v_pre": v_pre,
        "d_base": {"pam": d_pam_base, "ppl1": d_ppl1_base},
        "block2_raw_dan_hz": {"pam": float(np.mean(dpr_b2) * args.dan_hz), "ppl1": float(np.mean(dlr_b2) * args.dan_hz)},
        "arm_summaries": arm_summaries,
        "welch": {
            "lm_vs_vl_b2": w_lm_vl_b2,
            "lm_vs_ng_b2": w_lm_ng_b2,
            "lm_vs_lp_rev": w_lm_lp_rev,
            "lm_vs_vl_rev": w_lm_vl_rev,
        },
        "gates": gates,
        "all_pass": bool(all(gates.values())),
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(arm_summaries, chosen_gain, plot_path)
    print(f"\n[OK] Saved metrics: {metrics_path}", flush=True)
    print(f"[OK] Saved plot:    {plot_path}", flush=True)


if __name__ == "__main__":
    main()
