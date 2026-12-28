"""Export unified Arc 3A + Arc 3B lossless FlyWire v783 sub-connectome (FLYSUB02)
for 'Window Into the Mind' v3.0 browser engine (CPU-only, zero GPU needed).

Preserves:
  - Every neuron in the existing v2.2 browser sub-connectome (FLYSUB01)
  - ALL Arc 3A CX / compass / goal-memory homing circuits (EPG, Delta7, PFNd, IbSpsP,
    SpsP, hDeltaB, hDelta_ab, FC2A/B, FB1H, FB4O/X/M/1C/5H, PFL3_L/R, PFL2, DNa03_L/R,
    ER2/ER4d/ER4m, ExR2, PEN_a/b, Odor_A/B, Vis_L/R)
  - ALL Arc 3B sleep & consolidation circuits (FB6A_dFB, ER5, ExR1, DPM, MBON11,
    strict KC_g/KC_ab, MBON_g_only/MBON_ab_only, DAN_g_strict/DAN_ab_strict, Odor_C/D)
  - ALL 62,261 real plastic KC -> MBON synapses tagged by lobe (1=gamma, 2=ab, 0=other)
  - Exact sub_to_full[N_sub] mapping back to v783_brain_3d.bin coordinates

Outputs:
  - demo/assets/v783_subconnectome_v3.bin (magic: FLYSUB02)
  - demo/assets/v783_subconnectome_v3_meta.json
Does NOT overwrite demo/assets/v783_subconnectome.bin (v2.2 stays untouched).
"""

from __future__ import annotations

import json
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "demo" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "demo" / "scripts"))

import build_arc3_colab_notebook as nb_builder
import export_v783_subconnectome as v2_exp

FW_DIR = REPO_ROOT / "data" / "flywire"
V2_SUB_BIN = REPO_ROOT / "demo" / "assets" / "v783_subconnectome.bin"
SRC_BIN = REPO_ROOT / "demo" / "assets" / "v783_connectome.bin"
OUT_BIN = REPO_ROOT / "demo" / "assets" / "v783_subconnectome_v3.bin"
OUT_META = REPO_ROOT / "demo" / "assets" / "v783_subconnectome_v3_meta.json"

# Mac 17B / 18A-2 verified FlyWire v783 indices
FB6A_DFB_V783 = [42036, 88739, 129444, 5769, 65523, 136830]
ER5_V783 = [
    13390, 27631, 28326, 31043, 64451, 86899, 101110, 105672, 105695, 108169,
    24531, 42216, 68363, 73439, 77325, 90090, 103873, 108076, 121814, 124217, 137279,
]
EXR1_V783 = [15516, 126781, 22658, 129912]
DPM_V783 = [46609, 73972]
MBON11_V783 = [32109, 59405]
ODOR_C_V783 = [15462, 30002, 73183, 34449, 95101, 126309]
ODOR_D_V783 = [43496, 64139, 73922, 138178, 61749, 97194, 109611, 136507]


def _read_v2_sub_full_indices(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != b"FLYSUB01":
            raise ValueError(f"Expected FLYSUB01, got {magic!r}")
        n_sub = struct.unpack("<I", f.read(4))[0]
        f.read(24)  # E_st, E_pl, w_syn, f_poi, apl_l, apl_r
        return np.frombuffer(f.read(n_sub * 4), dtype=np.int32).copy()


def _flat_dict(d: dict) -> list[int]:
    out: list[int] = []
    for v in d.values():
        if isinstance(v, list):
            out.extend(int(x) for x in v)
        elif isinstance(v, dict):
            out.extend(_flat_dict(v))
    return sorted(set(out))


def main() -> None:
    t0 = time.perf_counter()
    print("=== Exporting Unified Arc 3A + Arc 3B Sub-Connectome (FLYSUB02, CPU-only) ===")
    d = v2_exp.load_full_v783(SRC_BIN)
    N, n_pl = d["N"], d["n_pl"]
    w_syn, f_poi = d["w_syn"], d["f_poi"]
    G_v2 = d["groups"]

    # Load v783 cell types & sides for strict lobe/DAN/CX tagging
    df_comp = pd.read_csv(FW_DIR / "Completeness_783.csv", index_col=0)
    tsv = pd.read_csv(
        FW_DIR / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_class", "cell_type", "hemibrain_type", "side"],
        low_memory=False,
    )
    ids = df_comp.index.astype(str).tolist()
    assert len(ids) == N, f"Index length mismatch: {len(ids)} vs {N}"
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    cts = [id_to_ct.get(r, "") for r in ids]
    sides = [id_to_side.get(r, "") for r in ids]

    v7 = nb_builder._load_embedded_packs()["v783"]
    m10b, m10c = v7["m10b"], v7["m10c"]

    # Strict Arc 3B compartment partition using plastic KC->MBON weights
    kc_g = sorted(i for i, c in enumerate(cts) if c.startswith("KCg"))
    kc_ab = sorted(i for i, c in enumerate(cts) if c.startswith("KCab"))
    kc_g_s, kc_ab_s = set(kc_g), set(kc_ab)
    mbon_all = sorted(set(int(x) for x in G_v2["mbon_pam"]) | set(int(x) for x in G_v2["mbon_ppl1"]))
    pam_dom_s = set(int(x) for x in G_v2["mbon_pam"])
    ppl1_dom_s = set(int(x) for x in G_v2["mbon_ppl1"])

    sg, sab = Counter(), Counter()
    for u, v, w in zip(d["pl_pre"], d["pl_post"], d["pl_w_init"]):
        if w > 0:
            ui, vi = int(u), int(v)
            if ui in kc_g_s:
                sg[vi] += float(w) / w_syn
            elif ui in kc_ab_s:
                sab[vi] += float(w) / w_syn

    mbon_g_only, mbon_ab_only = [], []
    for m in mbon_all:
        if sg[m] >= 50.0 and sab[m] < 50.0:
            mbon_g_only.append(m)
        elif sab[m] >= 50.0 and sg[m] < 50.0:
            mbon_ab_only.append(m)

    mbon_g_pam = sorted(m for m in mbon_g_only if m in pam_dom_s)
    mbon_g_ppl1 = sorted(set(m for m in mbon_g_only if m in ppl1_dom_s) | set(MBON11_V783))
    mbon_ab_pam = sorted(m for m in mbon_ab_only if m in pam_dom_s)
    mbon_ab_ppl1 = sorted(m for m in mbon_ab_only if m in ppl1_dom_s)

    # Extra CX neurons by cell type
    delta7 = sorted(i for i, c in enumerate(cts) if c == "Delta7")
    pfl2 = sorted(i for i, c in enumerate(cts) if c == "PFL2")
    ib_spsp_l = sorted(i for i, c in enumerate(cts) if c == "IbSpsP" and sides[i] == "left")
    ib_spsp_r = sorted(i for i, c in enumerate(cts) if c == "IbSpsP" and sides[i] == "right")
    spsp_l = sorted(i for i, c in enumerate(cts) if c == "SpsP" and sides[i] == "left")
    spsp_r = sorted(i for i, c in enumerate(cts) if c == "SpsP" and sides[i] == "right")
    fc2ab_cols = {
        int(c): sorted(i for i in v if id_to_ct.get(ids[i], "") in ("FC2A", "FC2B"))
        for c, v in v7["fc2_cols"].items()
    }

    # Build full-index group map (20 v2.2 groups + Arc 3A + Arc 3B)
    groups_full: dict[str, list[int]] = {nm: [int(x) for x in G_v2[nm]] for nm in v2_exp.GROUP_NAMES}
    for c in range(8):
        groups_full[f"epg_c{c}"] = [int(x) for x in v7["epg_cols"][str(c)]]
        groups_full[f"fc2ab_c{c}"] = [int(x) for x in fc2ab_cols[c]]
        groups_full[f"pfl3_l_c{c}"] = [int(x) for x in v7["pfl3_l_cols"][str(c)]]
        groups_full[f"pfl3_r_c{c}"] = [int(x) for x in v7["pfl3_r_cols"][str(c)]]
        groups_full[f"hdeltab_c{c}"] = [int(x) for x in m10c["hdeltab_cols"][str(c)]]
        groups_full[f"hdab_c{c}"] = [int(x) for x in v7["hdelta"]["hDelta_ab_pool_cols"][str(c)]]
        groups_full[f"pfnd_c{c}"] = [int(x) for x in m10c["pfnd_cols_pb"][str(c)]]

    groups_full.update({
        "fb1h": m10c["fb1h"]["L"] + m10c["fb1h"]["R"],
        "fb4o": [int(x) for x in v7["fb4o_idx"]],
        "fb4x": [int(x) for x in v7["fb4x_idx"]],
        "fb4m": m10c["fb4m"]["L"] + m10c["fb4m"]["R"],
        "fb1c": m10c["fb1c"]["L"] + m10c["fb1c"]["R"],
        "fb5h": m10c["fb5h"]["L"] + m10c["fb5h"]["R"],
        "dna03_l": [int(x) for x in v7["dna03_l"]],
        "dna03_r": [int(x) for x in v7["dna03_r"]],
        "delta7": delta7,
        "pfl2": pfl2,
        "ib_spsp_l": ib_spsp_l,
        "ib_spsp_r": ib_spsp_r,
        "spsp_l": spsp_l,
        "spsp_r": spsp_r,
        "er2": _flat_dict({"v": m10b["er2"]}) if isinstance(m10b["er2"], dict) else [int(x) for x in m10b["er2"]],
        "er4d": _flat_dict({"v": m10b["er4d"]}) if isinstance(m10b["er4d"], dict) else [int(x) for x in m10b["er4d"]],
        "er4m": _flat_dict({"v": m10b["er4m"]}) if isinstance(m10b["er4m"], dict) else [int(x) for x in m10b["er4m"]],
        "exr2": _flat_dict({"v": m10b["exr2"]}) if isinstance(m10b["exr2"], dict) else [int(x) for x in m10b["exr2"]],
        "pen_a": _flat_dict({"v": m10b["pen_a"]}) if isinstance(m10b["pen_a"], dict) else [int(x) for x in m10b["pen_a"]],
        "pen_b": _flat_dict({"v": m10b["pen_b"]}) if isinstance(m10b["pen_b"], dict) else [int(x) for x in m10b["pen_b"]],
        "vis_l": [int(x) for x in v7["vis_l"]],
        "vis_r": [int(x) for x in v7["vis_r"]],
        "odor_a_l": [int(x) for x in v7["odor_a"]["L"]],
        "odor_a_r": [int(x) for x in v7["odor_a"]["R"]],
        "odor_b_l": [int(x) for x in v7["odor_b"]["L"]],
        "odor_b_r": [int(x) for x in v7["odor_b"]["R"]],
        "odor_c": ODOR_C_V783,
        "odor_d": ODOR_D_V783,
        "fb6a_dfb": FB6A_DFB_V783,
        "er5": ER5_V783,
        "exr1": EXR1_V783,
        "dpm": DPM_V783,
        "mbon11": MBON11_V783,
        "kc_gamma": kc_g,
        "kc_ab": kc_ab,
        "mbon_g_only": mbon_g_only,
        "mbon_g_pam": mbon_g_pam,
        "mbon_g_ppl1": mbon_g_ppl1,
        "mbon_ab_only": mbon_ab_only,
        "mbon_ab_pam": mbon_ab_pam,
        "mbon_ab_ppl1": mbon_ab_ppl1,
    })

    # Start with entire v2.2 active sub-connectome + all new Arc 3A/3B groups + plastic/APL endpoints
    keep = np.zeros(N, dtype=bool)
    v2_full = _read_v2_sub_full_indices(V2_SUB_BIN)
    keep[v2_full] = True
    for g_list in groups_full.values():
        if g_list:
            keep[np.array(g_list, dtype=np.int32)] = True
    keep[d["apl_l"]] = True
    keep[d["apl_r"]] = True
    for s in range(2):
        keep[d["apl_in"][s]] = True
        keep[d["apl_out"][s]] = True
    keep[d["pl_pre"]] = True
    keep[d["pl_post"]] = True

    sub_to_full = np.flatnonzero(keep).astype(np.int32)
    N_sub = int(sub_to_full.size)
    assert N_sub < 65536, f"N_sub={N_sub} exceeds uint16 max!"
    full_to_sub = np.full(N, -1, dtype=np.int32)
    full_to_sub[sub_to_full] = np.arange(N_sub, dtype=np.int32)

    pre_of_st = np.repeat(np.arange(N, dtype=np.int32), np.diff(d["pre_indptr"]))
    e_mask = keep[pre_of_st] & keep[d["st_post"]]
    st_pre_sub = full_to_sub[pre_of_st[e_mask]]
    st_post_sub = full_to_sub[d["st_post"][e_mask]].astype(np.uint16)
    st_cnt_sub = d["st_cnt"][e_mask].astype(np.int16)
    ord_st = np.argsort(st_pre_sub, kind="mergesort")
    st_pre_sub, st_post_sub, st_cnt_sub = st_pre_sub[ord_st], st_post_sub[ord_st], st_cnt_sub[ord_st]
    pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(pre_indptr_sub[1:], st_pre_sub, 1)
    np.cumsum(pre_indptr_sub, out=pre_indptr_sub)
    E_st_sub = int(st_post_sub.size)

    # Tag ALL 62,261 plastic KC->MBON edges by lobe (1=gamma, 2=ab, 0=other)
    m_g_t = set(mbon_g_only) | set(MBON11_V783)
    m_ab_o = set(mbon_ab_only)
    pl_lobe = np.zeros(n_pl, dtype=np.uint8)
    for e_i, (u, v) in enumerate(zip(d["pl_pre"], d["pl_post"])):
        ui, vi = int(u), int(v)
        if ui in kc_g_s and vi in m_g_t:
            pl_lobe[e_i] = 1
        elif ui in kc_ab_s and vi in m_ab_o:
            pl_lobe[e_i] = 2

    pl_pre_sub = full_to_sub[d["pl_pre"]].astype(np.int32)
    pl_post_sub = full_to_sub[d["pl_post"]].astype(np.uint16)
    ord_pl = np.argsort(pl_pre_sub, kind="mergesort")
    pl_pre_u16 = pl_pre_sub[ord_pl].astype(np.uint16)
    pl_post_sub = pl_post_sub[ord_pl]
    pl_w_sub = d["pl_w_init"][ord_pl].astype(np.float32)
    pl_lock_sub = d["pl_lock"][ord_pl].astype(np.uint8)
    pl_lobe_sub = pl_lobe[ord_pl].astype(np.uint8)
    pl_pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(pl_pre_indptr_sub[1:], pl_pre_sub[ord_pl], 1)
    np.cumsum(pl_pre_indptr_sub, out=pl_pre_indptr_sub)

    lobe_counts = {
        "e_gamma": int((pl_lobe_sub == 1).sum()),
        "e_ab": int((pl_lobe_sub == 2).sum()),
        "e_other": int((pl_lobe_sub == 0).sum()),
    }

    groups_sub = {nm: [int(full_to_sub[i]) for i in lst] for nm, lst in groups_full.items()}
    meta = {
        "version": 2,
        "format": "FLYSUB02",
        "connectome": "flywire_v783",
        "n_neurons": N_sub,
        "n_static": E_st_sub,
        "n_plastic": n_pl,
        "w_syn": float(w_syn),
        "f_poi": float(f_poi),
        "apl_l": int(full_to_sub[d["apl_l"]]),
        "apl_r": int(full_to_sub[d["apl_r"]]),
        "plastic_lobe_counts": lobe_counts,
        "groups": groups_sub,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(meta_bytes)) % 4
    meta_padded = meta_bytes + (b"\x00" * pad_len)

    # Check key CX/sleep pathway links inside exported static graph
    def _edge_sum(src_nm: str, dst_nm: str) -> float:
        s_set = set(groups_sub[src_nm])
        d_set = set(groups_sub[dst_nm])
        tot = 0.0
        for u in s_set:
            a, b = int(pre_indptr_sub[u]), int(pre_indptr_sub[u + 1])
            for e in range(a, b):
                if int(st_post_sub[e]) in d_set:
                    tot += float(st_cnt_sub[e])
        return tot

    epg_all = sorted(set(i for c in range(8) for i in groups_sub[f"epg_c{c}"]))
    fc2_all = sorted(set(i for c in range(8) for i in groups_sub[f"fc2ab_c{c}"]))
    p3l_all = sorted(set(i for c in range(8) for i in groups_sub[f"pfl3_l_c{c}"]))
    p3r_all = sorted(set(i for c in range(8) for i in groups_sub[f"pfl3_r_c{c}"]))
    groups_tmp = {"epg": epg_all, "fc2": fc2_all, "p3l": p3l_all, "p3r": p3r_all}
    def _es_set(s_list, d_list) -> float:
        ds = set(d_list)
        tot = 0.0
        for u in s_list:
            a, b = int(pre_indptr_sub[u]), int(pre_indptr_sub[u + 1])
            for e in range(a, b):
                if int(st_post_sub[e]) in ds:
                    tot += float(st_cnt_sub[e])
        return tot

    chain_checks = {
        "epg_to_delta7": _es_set(epg_all, groups_sub["delta7"]),
        "delta7_to_epg": _es_set(groups_sub["delta7"], epg_all),
        "epg_to_pfl3_l": _es_set(epg_all, p3l_all),
        "epg_to_pfl3_r": _es_set(epg_all, p3r_all),
        "fc2_to_pfl3_l": _es_set(fc2_all, p3l_all),
        "fc2_to_pfl3_r": _es_set(fc2_all, p3r_all),
        "pfl3_l_to_dna02": _es_set(p3l_all, groups_sub["dna02"]),
        "pfl3_r_to_dna02": _es_set(p3r_all, groups_sub["dna02"]),
        "mbon11_to_dpm": _edge_sum("mbon11", "dpm"),
        "dpm_to_apl": _edge_sum("dpm", "mbon11"),  # placeholder replaced below
        "fb6a_to_mbon11": _edge_sum("fb6a_dfb", "mbon11"),
    }
    apl_set = {meta["apl_l"], meta["apl_r"]}
    chain_checks["dpm_to_apl"] = _es_set(groups_sub["dpm"], apl_set)
    chain_checks["apl_to_dpm"] = _es_set(apl_set, groups_sub["dpm"])

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BIN.open("wb") as f:
        f.write(b"FLYSUB02")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_padded)
        f.write(sub_to_full.tobytes())
        f.write(pre_indptr_sub.tobytes())
        f.write(st_post_sub.tobytes())
        f.write(st_cnt_sub.tobytes())
        f.write(pl_pre_indptr_sub.tobytes())
        f.write(pl_pre_u16.tobytes())
        f.write(pl_post_sub.tobytes())
        f.write(pl_w_sub.tobytes())
        f.write(pl_lock_sub.tobytes())
        f.write(pl_lobe_sub.tobytes())
        for s in range(2):
            in_sub = full_to_sub[d["apl_in"][s]].astype(np.uint16)
            out_sub = full_to_sub[d["apl_out"][s]].astype(np.uint16)
            f.write(struct.pack("<II", int(in_sub.size), int(out_sub.size)))
            f.write(in_sub.tobytes())
            f.write(d["apl_in_w"][s].astype(np.float32).tobytes())
            f.write(out_sub.tobytes())
            f.write(d["apl_out_w"][s].astype(np.float32).tobytes())

    size_mb = OUT_BIN.stat().st_size / (1024 * 1024)
    summary = {
        "n_neurons": N_sub,
        "n_v2_neurons": int(v2_full.size),
        "n_added_neurons": N_sub - int(v2_full.size),
        "n_static_edges": E_st_sub,
        "n_plastic_edges": n_pl,
        "plastic_lobe_counts": lobe_counts,
        "size_mb": round(size_mb, 3),
        "n_groups": len(groups_sub),
        "chain_checks": chain_checks,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_META.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {OUT_BIN} ({size_mb:.3f} MB) in {summary['wall_sec']:.1f} s")
    print(f"     N_sub={N_sub:,} (+{summary['n_added_neurons']:,} vs v2.2) | E_static={E_st_sub:,} | E_plastic={n_pl:,} {lobe_counts}")
    print("     Chain checks:", {k: round(v, 1) for k, v in chain_checks.items()})


if __name__ == "__main__":
    main()
