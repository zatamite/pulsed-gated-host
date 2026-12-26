"""Download and verify real FlyWire adult Drosophila connectome tables.

Fetches published completeness, connectivity, and reference example scripts from
Philip Shiu's whole-brain model repository:
    https://github.com/philshiu/Drosophila_brain_model

Anti-cheating guarantee:
- Zero fabricated IDs or synthetic graphs are written by this script.
- Root IDs are parsed programmatically from the downloaded example/figures notebooks
  and verified verbatim against the downloaded FlyWire completeness CSV tables.
- If downloading fails, the script exits loudly with explicit manual instructions.
"""

from __future__ import annotations

import ast
import json
import pickle
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_URL = "https://github.com/philshiu/Drosophila_brain_model.git"
RAW_BASE = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main"

REQUIRED_FILES = [
    "Completeness_783.csv",
    "Connectivity_783.parquet",
    "2023_03_23_completeness_630_final.csv",
    "2023_03_23_connectivity_630_final.parquet",
    "example.ipynb",
    "figures.ipynb",
    "sez_neurons.pickle",
    "model.py",
    "utils.py",
]

MANUAL_INSTRUCTIONS = """
================================================================================
MANUAL DOWNLOAD INSTRUCTIONS (philshiu/Drosophila_brain_model)
================================================================================
Automatic download failed. Download the real FlyWire tables manually into:
    {target_dir}

Option A (git):
    git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model.git "{repo_dir}"

Option B (direct HTTPS):
    Download the following files from {raw_base}/ into "{target_dir}":
{file_list}

Then re-run:
    .\\.venv\\Scripts\\python.exe scripts\\download_flywire.py --skip-download
================================================================================
"""


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "pulsed-gated-host/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"  [OK] {dest.name} ({len(data) / 1e6:.2f} MB)")


def fetch_repository(data_dir: Path) -> None:
    """Clone philshiu/Drosophila_brain_model or fall back to direct raw HTTPS."""
    repo_dir = data_dir / "Drosophila_brain_model"
    data_dir.mkdir(parents=True, exist_ok=True)

    all_present = all((data_dir / f).is_file() and (data_dir / f).stat().st_size > 0 for f in REQUIRED_FILES)
    if all_present:
        print(f"[INFO] All {len(REQUIRED_FILES)} FlyWire files already present in {data_dir}.")
        return

    # Try git clone first if repo_dir doesn't exist
    git_exe = shutil.which("git")
    if git_exe and not repo_dir.exists():
        print(f"[INFO] Cloning {REPO_URL} into {repo_dir} ...")
        try:
            proc = subprocess.run(
                [git_exe, "clone", "--depth", "1", REPO_URL, str(repo_dir)],
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                print(f"[WARN] git clone failed (rc={proc.returncode}): {proc.stderr.strip()}")
        except Exception as exc:
            print(f"[WARN] git clone exception: {exc}")

    # Copy any files present in repo_dir into data_dir
    if repo_dir.exists():
        for fname in REQUIRED_FILES:
            src = repo_dir / fname
            dst = data_dir / fname
            if src.is_file() and (not dst.is_file() or dst.stat().st_size == 0):
                shutil.copy2(src, dst)
                print(f"  [COPIED] {fname} ({dst.stat().st_size / 1e6:.2f} MB)")

    # Download any still-missing files via raw HTTPS
    missing = [f for f in REQUIRED_FILES if not (data_dir / f).is_file() or (data_dir / f).stat().st_size == 0]
    for fname in missing:
        url = f"{RAW_BASE}/{fname}"
        print(f"[INFO] Fetching {url} ...")
        try:
            _download_file(url, data_dir / fname)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[ERROR] Failed to download {url}: {exc}", file=sys.stderr)
            file_list = "\n".join(f"      - {f}" for f in REQUIRED_FILES)
            print(
                MANUAL_INSTRUCTIONS.format(
                    target_dir=data_dir,
                    repo_dir=repo_dir,
                    raw_base=RAW_BASE,
                    file_list=file_list,
                ),
                file=sys.stderr,
            )
            sys.exit(1)


def _extract_assignments_from_ipynb(ipynb_path: Path, target_names: set[str]) -> dict[str, Any]:
    """Programmatically parse simple literal variable assignments from a Jupyter notebook."""
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    found: dict[str, Any] = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        # Skip IPython magics / shell commands so ast.parse succeeds
        clean_lines = [
            line for line in source.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        try:
            tree = ast.parse("\n".join(clean_lines))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if isinstance(tgt, ast.Name) and tgt.id in target_names and tgt.id not in found:
                    try:
                        val = ast.literal_eval(node.value)
                        found[tgt.id] = val
                    except (ValueError, TypeError):
                        continue
    return found


def _dedup_ints(values: list[Any]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for v in values:
        iv = int(v)
        if iv not in seen:
            seen.add(iv)
            out.append(iv)
    return out


def _inspect_version(comp_path: Path, con_path: Path, groups: dict[str, list[int]]) -> dict[str, Any]:
    df_comp = pd.read_csv(comp_path, index_col=0)
    df_con = pd.read_parquet(con_path)

    root_ids = df_comp.index.astype(np.int64).to_numpy()
    id2idx = {int(rid): i for i, rid in enumerate(root_ids)}

    coverage: dict[str, dict[str, Any]] = {}
    for name, rids in groups.items():
        present = [r for r in rids if r in id2idx]
        missing = [r for r in rids if r not in id2idx]
        coverage[name] = {
            "total": len(rids),
            "present": len(present),
            "missing": len(missing),
            "missing_ids": missing,
            "root_ids": present,
            "indices": [id2idx[r] for r in present],
        }

    exc_col = "Excitatory x Connectivity"
    vals = df_con[exc_col].to_numpy() if exc_col in df_con.columns else np.array([])
    con_stats = {
        "columns": list(df_con.columns),
        "n_rows": int(len(df_con)),
        "pre_min": int(df_con["Presynaptic_Index"].min()) if "Presynaptic_Index" in df_con.columns else None,
        "pre_max": int(df_con["Presynaptic_Index"].max()) if "Presynaptic_Index" in df_con.columns else None,
        "post_min": int(df_con["Postsynaptic_Index"].min()) if "Postsynaptic_Index" in df_con.columns else None,
        "post_max": int(df_con["Postsynaptic_Index"].max()) if "Postsynaptic_Index" in df_con.columns else None,
        "exc_x_conn_min": float(vals.min()) if len(vals) else None,
        "exc_x_conn_max": float(vals.max()) if len(vals) else None,
        "n_positive": int((vals > 0).sum()) if len(vals) else 0,
        "n_negative": int((vals < 0).sum()) if len(vals) else 0,
        "n_zero": int((vals == 0).sum()) if len(vals) else 0,
    }

    return {
        "completeness_file": comp_path.name,
        "connectivity_file": con_path.name,
        "n_neurons": int(len(df_comp)),
        "completeness_columns": list(df_comp.columns),
        "connectivity_stats": con_stats,
        "coverage": coverage,
    }


def main() -> None:
    skip_download = "--skip-download" in sys.argv
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data" / "flywire"

    if not skip_download:
        fetch_repository(data_dir)
    else:
        for f in REQUIRED_FILES:
            p = data_dir / f
            if not p.is_file() or p.stat().st_size == 0:
                print(f"[ERROR] Missing required file with --skip-download: {p}", file=sys.stderr)
                sys.exit(1)

    # Extract exact FlyWire root IDs programmatically from upstream notebooks
    targets = {"neu_sugar", "neu_sugar_left", "neu_bitter", "neu_water", "neu_ir94e", "id_mn9", "ids_mn9"}
    ex_vars = _extract_assignments_from_ipynb(data_dir / "example.ipynb", targets)
    fig_vars = _extract_assignments_from_ipynb(data_dir / "figures.ipynb", targets)
    merged = {**fig_vars, **ex_vars}  # example.ipynb takes precedence on overlap

    required_vars = ["neu_sugar", "neu_bitter", "id_mn9"]
    for rv in required_vars:
        if rv not in merged:
            print(f"[ERROR] Could not extract required variable '{rv}' from upstream notebooks.", file=sys.stderr)
            sys.exit(1)

    mn9_both = _dedup_ints(fig_vars.get("ids_mn9", [merged["id_mn9"]]))
    mn9_left = [int(merged["id_mn9"])]
    mn9_right = [r for r in mn9_both if r != mn9_left[0]]

    groups: dict[str, list[int]] = {
        "sugar_grn_right": _dedup_ints(merged["neu_sugar"]),
        "bitter_grn": _dedup_ints(merged["neu_bitter"]),
        "mn9_left": mn9_left,
        "mn9_right": mn9_right,
    }
    if "neu_sugar_left" in merged:
        groups["sugar_grn_left"] = _dedup_ints(merged["neu_sugar_left"])
    if "neu_water" in merged:
        groups["water_grn"] = _dedup_ints(merged["neu_water"])
    if "neu_ir94e" in merged:
        groups["ir94e_grn"] = _dedup_ints(merged["neu_ir94e"])

    # Also inspect sez_neurons.pickle
    sez_summary: dict[str, Any] = {}
    sez_path = data_dir / "sez_neurons.pickle"
    if sez_path.is_file():
        with sez_path.open("rb") as f:
            sez_data = pickle.load(f)
        if isinstance(sez_data, dict):
            for k, v in sez_data.items():
                if isinstance(v, (list, tuple, set, np.ndarray)):
                    sez_summary[str(k)] = _dedup_ints(list(v))

    print("\n[INFO] Verifying extracted FlyWire IDs against both v783 and v630 ...")
    info_783 = _inspect_version(
        data_dir / "Completeness_783.csv",
        data_dir / "Connectivity_783.parquet",
        groups,
    )
    info_630 = _inspect_version(
        data_dir / "2023_03_23_completeness_630_final.csv",
        data_dir / "2023_03_23_connectivity_630_final.parquet",
        groups,
    )

    core_groups = ["sugar_grn_right", "bitter_grn", "mn9_left", "mn9_right"]
    v783_complete = all(info_783["coverage"][g]["missing"] == 0 for g in core_groups)
    v630_complete = all(info_630["coverage"][g]["missing"] == 0 for g in core_groups)

    print(f"  v783: N={info_783['n_neurons']:,}, edges={info_783['connectivity_stats']['n_rows']:,}, core_complete={v783_complete}")
    for g in core_groups:
        c = info_783["coverage"][g]
        print(f"    - {g}: {c['present']}/{c['total']} present (missing={c['missing']})")
    print(f"  v630: N={info_630['n_neurons']:,}, edges={info_630['connectivity_stats']['n_rows']:,}, core_complete={v630_complete}")
    for g in core_groups:
        c = info_630["coverage"][g]
        print(f"    - {g}: {c['present']}/{c['total']} present (missing={c['missing']})")

    if v783_complete:
        active_version = "783"
        active = info_783
        selection_reason = "All core Sugar, Bitter, and MN9 root IDs verified 100% present in FlyWire v783."
    elif v630_complete:
        active_version = "630"
        active = info_630
        selection_reason = (
            "FlyWire v783 remapped/omitted one or more core Shiu et al. root IDs; "
            "using FlyWire v630 (the exact published paper table) where core IDs are 100% present."
        )
    else:
        print("[ERROR] Neither v783 nor v630 has 100% coverage of core Sugar/Bitter/MN9 IDs!", file=sys.stderr)
        sys.exit(1)

    # Check whether Mushroom Body (KC/MBON) annotations exist in upstream metadata
    comp_cols_lower = [c.lower() for c in active["completeness_columns"]]
    mb_keywords = ("mushroom", "kenyon", "mbon", "kc", "cell_type", "type", "super_class")
    has_mb_labels = any(any(kw in col for kw in mb_keywords) for col in comp_cols_lower)
    mb_annotation_note = (
        f"Completeness CSV columns are {active['completeness_columns']}. "
        + (
            "Cell-type columns found."
            if has_mb_labels
            else (
                "Mushroom Body (KC/MBON) cell-type annotations are NOT bundled in "
                "philshiu/Drosophila_brain_model. Therefore, Phase 1 selects its plastic "
                "recurrent sub-circuit deterministically from the multi-hop active sensorimotor "
                "and central-brain core downstream of verified Sugar+Bitter GRNs."
            )
        )
    )

    verified_payload = {
        "source_repo": "https://github.com/philshiu/Drosophila_brain_model",
        "synthetic": False,
        "active_version": active_version,
        "selection_reason": selection_reason,
        "completeness_file": active["completeness_file"],
        "connectivity_file": active["connectivity_file"],
        "n_neurons": active["n_neurons"],
        "n_synapses": active["connectivity_stats"]["n_rows"],
        "completeness_columns": active["completeness_columns"],
        "connectivity_stats": active["connectivity_stats"],
        "mb_annotations_present": has_mb_labels,
        "mb_annotation_note": mb_annotation_note,
        "groups": active["coverage"],
        "sez_neurons_available_keys": sorted(sez_summary.keys()),
        "sez_neurons_counts": {k: len(v) for k, v in sez_summary.items()},
        "version_comparison": {
            "783": {
                "n_neurons": info_783["n_neurons"],
                "n_synapses": info_783["connectivity_stats"]["n_rows"],
                "core_complete": v783_complete,
                "core_counts": {
                    g: f"{info_783['coverage'][g]['present']}/{info_783['coverage'][g]['total']}"
                    for g in core_groups
                },
            },
            "630": {
                "n_neurons": info_630["n_neurons"],
                "n_synapses": info_630["connectivity_stats"]["n_rows"],
                "core_complete": v630_complete,
                "core_counts": {
                    g: f"{info_630['coverage'][g]['present']}/{info_630['coverage'][g]['total']}"
                    for g in core_groups
                },
            },
        },
    }

    out_path = data_dir / "verified_ids.json"
    out_path.write_text(json.dumps(verified_payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Active FlyWire version: v{active_version} ({active['n_neurons']:,} neurons, {active['connectivity_stats']['n_rows']:,} edges)")
    print(f"[OK] Saved verified IDs to: {out_path}")
    print(f"[INFO] {mb_annotation_note}")


if __name__ == "__main__":
    main()
