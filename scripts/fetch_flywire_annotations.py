"""Fetch public FlyWire cell-type annotations and check overlap with v630 / v783.

Source (Schlegel et al., Nature 2024 / flyconnectome):
    https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/
    supplemental_files/Supplemental_file1_neuron_annotations.tsv

Anti-cheating rules:
  - Never invent, guess, or remap missing cell-type root IDs.
  - Cross-reference root_id verbatim against both FlyWire v630 and v783 completeness tables.
  - Save data/flywire/cell_types_v630.json ONLY if v630 ID overlap >= 80%.
  - Otherwise exit gracefully with clear overlap diagnostics and manual Codex instructions
    (and optionally write data/flywire/cell_types_v783.json clearly labeled as v783).
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ANNOT_URL = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/"
    "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)

MANUAL_INSTRUCTIONS = """
================================================================================
MANUAL FLYWIRE v630 ANNOTATION INSTRUCTIONS
================================================================================
The public flywire_annotations supplemental file targets FlyWire v783 and did
not meet the >= 80% verbatim ID overlap threshold for FlyWire v630.

Do NOT guess or fabricate v630 cell-type IDs. To obtain verified v630 labels:
  1. Log in to FlyWire Codex (https://codex.flywire.ai/) or CAVEclient.
  2. Export the neuron classification table for materialization v630.
  3. Place it in data/flywire/ and re-run cross-referencing.
Alternative for Phase 3:
  - Re-verify Sugar/Bitter/MN9 equivalent IDs directly in v783 using the
    verified v783 cell-type annotations saved alongside this report.
================================================================================
"""


def _download(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[INFO] Using cached annotation file: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"[INFO] Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "pulsed-gated-host/2.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"[OK] Saved {dest.name} ({len(data) / 1e6:.2f} MB)")


def _col_str(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series("", index=df.index, dtype="object")
    return df[name].fillna("").astype(str)


def _extract_groups(df: pd.DataFrame, id2idx: dict[int, int]) -> dict[str, dict[str, Any]]:
    sc = _col_str(df, "super_class").str.lower()
    cc = _col_str(df, "cell_class").str.lower()
    csc = _col_str(df, "cell_sub_class").str.lower()
    ct = _col_str(df, "cell_type").str.lower()
    ht = _col_str(df, "hemibrain_type").str.lower()

    masks: dict[str, pd.Series] = {
        "olfactory_orn": (sc == "sensory") & (cc.str.contains("olfactory", na=False) | csc.str.contains("olfactory", na=False)),
        "olfactory_pn": cc.str.contains("alpn", na=False) | csc.str.contains("olfactory", na=False) & sc.str.contains("central", na=False) | ct.str.startswith("ad1", na=False) & cc.str.contains("pn", na=False),
        "visual_projection": (sc == "visual_projection"),
        "kenyon_cell": cc.str.contains("kenyon", na=False) | csc.str.contains("kenyon", na=False) | ct.str.startswith("kc", na=False),
        "mbon": cc.str.contains("mbon", na=False) | csc.str.contains("mbon", na=False) | ct.str.startswith("mbon", na=False) | ht.str.startswith("mbon", na=False),
        "dopaminergic_dan": cc.str.contains("dan", na=False) | csc.str.contains("pam|ppl1", na=False) | ct.str.startswith(("pam", "ppl1"), na=False) | (_col_str(df, "top_nt").str.lower() == "dopamine"),
    }

    out: dict[str, dict[str, Any]] = {}
    for gname, mask in masks.items():
        rids = df.loc[mask, "root_id"].dropna().astype(np.int64).unique().tolist()
        matched_rids = [int(r) for r in rids if int(r) in id2idx]
        matched_idxs = [id2idx[r] for r in matched_rids]
        out[gname] = {
            "total_annotated": len(rids),
            "matched_count": len(matched_rids),
            "overlap_pct": float(100.0 * len(matched_rids) / len(rids)) if rids else 0.0,
            "root_ids": matched_rids,
            "indices": matched_idxs,
        }
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data" / "flywire"
    tsv_path = data_dir / "Supplemental_file1_neuron_annotations.tsv"

    try:
        _download(ANNOT_URL, tsv_path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[WARN] Could not download FlyWire annotations: {exc}", file=sys.stderr)
        print(MANUAL_INSTRUCTIONS, file=sys.stderr)
        sys.exit(0)

    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    print(f"[INFO] Loaded {len(df):,} annotation rows | columns: {list(df.columns)[:12]} ...")

    annot_ids = set(df["root_id"].dropna().astype(np.int64).tolist())

    comp630_path = data_dir / "2023_03_23_completeness_630_final.csv"
    comp783_path = data_dir / "Completeness_783.csv"

    results_ver: dict[str, Any] = {}
    for ver, cp in [("630", comp630_path), ("783", comp783_path)]:
        if not cp.is_file():
            print(f"[WARN] Missing completeness table for v{ver}: {cp}")
            continue
        df_comp = pd.read_csv(cp, index_col=0)
        comp_ids = df_comp.index.astype(np.int64).to_numpy()
        id2idx = {int(r): i for i, r in enumerate(comp_ids)}
        n_overlap = sum(1 for r in comp_ids if int(r) in annot_ids)
        overlap_pct = 100.0 * n_overlap / max(len(comp_ids), 1)
        groups = _extract_groups(df, id2idx)
        print(f"\n=== FlyWire v{ver} Overlap: {n_overlap:,} / {len(comp_ids):,} ({overlap_pct:.2f}%) ===")
        for gname, ginfo in groups.items():
            print(f"  - {gname:18s}: {ginfo['matched_count']:6,} / {ginfo['total_annotated']:6,} ({ginfo['overlap_pct']:5.1f}%)")
        results_ver[ver] = {
            "version": ver,
            "n_completeness_neurons": int(len(comp_ids)),
            "n_overlap": int(n_overlap),
            "overlap_pct": float(overlap_pct),
            "groups": groups,
        }

    # Strict anti-cheating gate for v630
    if "630" in results_ver and results_ver["630"]["overlap_pct"] >= 80.0:
        out630 = data_dir / "cell_types_v630.json"
        payload = {
            "source_url": ANNOT_URL,
            "materialization": "v630",
            "synthetic": False,
            "overlap_pct": results_ver["630"]["overlap_pct"],
            "n_overlap": results_ver["630"]["n_overlap"],
            "n_completeness_neurons": results_ver["630"]["n_completeness_neurons"],
            "groups": results_ver["630"]["groups"],
        }
        out630.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[OK] Saved verified v630 cell types: {out630}")
    else:
        pct = results_ver.get("630", {}).get("overlap_pct", 0.0)
        print(f"\n[WARN] v630 overlap ({pct:.2f}%) is below 80.0% gate — refusing to write cell_types_v630.json.")
        print(MANUAL_INSTRUCTIONS)
        if "783" in results_ver and results_ver["783"]["overlap_pct"] >= 80.0:
            out783 = data_dir / "cell_types_v783.json"
            payload783 = {
                "source_url": ANNOT_URL,
                "materialization": "v783",
                "synthetic": False,
                "note": "Verified for FlyWire v783 ONLY (NOT v630). Do not mix indices with v630.",
                "overlap_pct": results_ver["783"]["overlap_pct"],
                "n_overlap": results_ver["783"]["n_overlap"],
                "n_completeness_neurons": results_ver["783"]["n_completeness_neurons"],
                "groups": results_ver["783"]["groups"],
            }
            out783.write_text(json.dumps(payload783, indent=2), encoding="utf-8")
            print(f"[INFO] Saved clearly labeled v783 annotations for reference: {out783}")


if __name__ == "__main__":
    main()
