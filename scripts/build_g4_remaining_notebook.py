"""Generate streamlined Colab G4 resume notebook for remaining FlyWire v783 suites (2A, 2B, 3).

Outputs: notebooks/EGHH_G4_Remaining_Suites.ipynb (nbformat 4.5)
Reuses the exact verified FlyWire v783 zero-backprop engine from scripts/build_h100_notebook.py
and skips MaleCNS download + Suite 1 (already executed on G4). Prints compact JSON summaries
directly to cell stdout as backup in case Google Drive mount is skipped/unavailable.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_h100_notebook as h100  # noqa: E402

OUT_PATH = REPO_ROOT / "notebooks" / "EGHH_G4_Remaining_Suites.ipynb"


def _md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


CELL_0_MD = """# EGHH v1.0 — Colab G4 Resume Notebook (Remaining Suites: 2A, 2B, 3)

**Resume pack after Suite 1 (`MaleCNS v1.0`) finished on G4 (`899.4 s`, `0/4` FAIL — logged honestly in `EGHH_Master_Lab_Log.md`).**

- **Skips** the `540 MB` MaleCNS download and Suite 1 completely (~15 sec startup on `FlyWire v783`, ~130 MB).
- **Runs all 3 remaining `FlyWire v783` capstone suites** (`@torch.no_grad()`, zero backprop, real `v783` data only):
  1. **Suite 2A (`B = 96` on G4 / `48` on `<38 GB`):** 3-Rung Distractor Interference Ladder (`Odor F` `J≈0.10` → `Hard_Disjoint` `J≈0.20` → `Blended_2D2E` `J≈0.46`).
  2. **Suite 2B (`6 levels × B = 32 = 192 brains`):** Perturbed-Connectome Robustness (`intact`, `jitter ±10/20/30%`, `dropout 10/20%`) + final `MN9_L` Sugar/Bitter reflex.
  3. **Suite 3 (`B = 64` [`N = 16`/arm] on G4 / `32` on `<38 GB`):** Fixed Closed-Loop 2D Embodied Arena on `LH_Odor1` vs `LH_Odor2` with symmetric `110L/110R` `DNa02` left-bias calibration.
- **Safety Backup:** Saves JSON + PNG to Google Drive (`My Drive/Pulsed-Gated-Host/h100_grand_finale/`) **AND** prints compact `JSON_SUMMARY_S2A:` / `JSON_SUMMARY_S2B:` / `JSON_SUMMARY_S3:` lines straight into cell stdout so results survive inside the `.ipynb` even if Drive mount is declined or fails.

> **How to run:** `Runtime → Change runtime type → G4 GPU` (or `H100` / `A100`), then **`Runtime → Run all`**.
"""


CELL_1_SETUP = r'''import os, sys, json, math, time, subprocess, urllib.request
from pathlib import Path
from datetime import datetime

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No CUDA GPU detected! Select G4 / H100 / A100 GPU in Runtime -> Change runtime type."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} | Total VRAM: {vram_gb:.1f} GB")

IS_BIG_GPU = vram_gb >= 38.0
B_LADDER_PER_ARM = 8 if IS_BIG_GPU else 4     # B=96 (G4/H100/A100) vs B=48 (<38 GB)
B_ARENA = 64 if IS_BIG_GPU else 32            # N=16/arm vs N=8/arm
print(f"Batch tier: {'FULL G4/H100/A100' if IS_BIG_GPU else 'SAFE <38GB'} | Suite 2A B={3*4*B_LADDER_PER_ARM} | Suite 3 B={B_ARENA}")

for pkg in ("pyarrow", "scipy", "pandas", "tqdm", "matplotlib"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

OUT_DIR = Path("/content/eghh_h100_outputs")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = Path("/content/drive/MyDrive/Pulsed-Gated-Host/h100_grand_finale")
    print("[OK] Google Drive mounted -> saving outputs to:", OUT_DIR)
except Exception as e:
    print(f"[WARN] Google Drive not mounted ({e}); saving locally to {OUT_DIR} (+ stdout JSON backup)")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path("/content/eghh_data")
FW_DIR = DATA_DIR / "flywire"
FW_DIR.mkdir(parents=True, exist_ok=True)

def _dl(url: str, dest: Path, min_bytes: int = 1024) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [Cached] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return dest
    print(f"  [Downloading] {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"  [OK] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)")
    return dest

SHIU_BASE = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main"
ANNOT_URL = "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv"
_dl(f"{SHIU_BASE}/Completeness_783.csv", FW_DIR / "Completeness_783.csv", 100_000)
_dl(f"{SHIU_BASE}/Connectivity_783.parquet", FW_DIR / "Connectivity_783.parquet", 1_000_000)
_dl(ANNOT_URL, FW_DIR / "Supplemental_file1_neuron_annotations.tsv", 1_000_000)

print("[OK] Public FlyWire v783 dataset ready (MaleCNS skipped — Suite 1 already done).")
'''


CELL_3_S2A = (
    h100.CELL_4_SUITE2A_LADDER
    + r'''
_s2a_slim = {
    "batch_size": B_2A,
    "n_per_arm_per_rung": K_ARM,
    "wall_sec": round(res_2a["wall_sec"], 1) if "res_2a" in locals() else None,
    "peak_vram_mb": round(peak_vram_2a, 1),
    "rungs": {
        rk: {
            "j_d": round(s2a_summary[rk]["j_d"], 4),
            "j_e": round(s2a_summary[rk]["j_e"], 4),
            "arms": [
                {
                    "arm": row["arm"],
                    "p1": round(row["p1"]["mean"], 4),
                    "p2": round(row["p2"]["mean"], 4),
                    "ret_pct": round(100.0 * row["ret_ratio_mean"], 1),
                    "rev_m": round(row["rev_mean"]["mean"], 4),
                    "b2_dl2": round(row["b2_drift_delta"]["mean"], 5),
                    "g_b2": round(row["b2_mean_g_mbon"]["mean"], 4),
                    "ddist": round(row["abs_ddist_p2"]["mean"], 4),
                }
                for row in s2a_summary[rk]["arms"]
            ],
            "lm_vs_vl_b2_p": float(s2a_summary[rk]["lm_vs_vl_b2"]["p"]),
            "lm_vs_vl_b2_d": round(float(s2a_summary[rk]["lm_vs_vl_b2"]["d"]), 2),
            "lm_vs_ng_b2_p": float(s2a_summary[rk]["lm_vs_ng_b2"]["p"]),
            "lm_vs_vl_ddist_p": float(s2a_summary[rk]["lm_vs_vl_ddist"]["p"]),
        }
        for rk in rkeys
    },
}
print("JSON_SUMMARY_S2A:" + json.dumps(_s2a_slim))
'''
)

CELL_4_S2B = (
    h100.CELL_5_SUITE2B_ROBUST
    + r'''
_s2b_slim = {
    "total_brains": 6 * B_2B,
    "levels": [
        {
            "level": r["level"],
            "lm_p1": round(r["local_mbon_pe"]["p1"]["mean"], 4),
            "lm_p2": round(r["local_mbon_pe"]["p2"]["mean"], 4),
            "lm_rev": round(r["local_mbon_pe"]["rev_mean"]["mean"], 4),
            "lm_b2": round(r["local_mbon_pe"]["b2_drift_delta"]["mean"], 5),
            "ng_b2": round(r["nogate"]["b2_drift_delta"]["mean"], 5),
            "b2_p": float(r["welch_b2_lm_vs_ng"]["p"]),
            "lm_mn9": round(r["local_mbon_pe"]["mn9_sugar_hz"]["mean"], 1),
            "lm_supp": round(r["local_mbon_pe"]["supp_pct"]["mean"], 1),
            "ng_supp": round(r["nogate"]["supp_pct"]["mean"], 1),
        }
        for r in s2b_rows
    ],
}
print("JSON_SUMMARY_S2B:" + json.dumps(_s2b_slim))
'''
)

CELL_5_S3 = (
    h100.CELL_6_SUITE3_ARENA
    + r'''
_s3_slim = {
    "batch_size": B_ARENA,
    "n_per_arm": K_A,
    "bias_lh1_hz": round(bias_lh1, 3),
    "bias_lh2_hz": round(bias_lh2, 3),
    "v_pre": {"lh1": round(v_pre_lh1, 4), "lh2": round(v_pre_lh2, 4)},
    "stage1": {
        "live_dwell_mean": round(float(np.mean(ldw)), 4),
        "blind_dwell_mean": round(float(np.mean(bdw)), 4),
        "live_dist_mean": round(float(np.mean(lds)), 2),
        "blind_dist_mean": round(float(np.mean(bds)), 2),
        "p_dwell": float(wdw["p"]),
        "p_dist": float(wds["p"]),
    },
    "arms": [
        {
            "arm": r["arm"],
            "pi_1": round(r["pi_1"]["mean"], 4),
            "pi_1_sd": round(r["pi_1"]["sd"], 4),
            "pi_2": round(r["pi_2"]["mean"], 4),
            "pi_2_sd": round(r["pi_2"]["sd"], 4),
            "mbon_acq": round(r["mbon_acq"]["mean"], 4),
            "mbon_rev": round(r["mbon_rev"]["mean"], 4),
            "drift_p2": round(r["drift_p2"]["mean"], 4),
            "max_abs_w": round(r["max_abs_w"], 2),
        }
        for r in ar_sum
    ],
    "gates": gates_ar,
}
print("JSON_SUMMARY_S3:" + json.dumps(_s3_slim))
'''
)

CELL_6_SUMMARY = r'''# === G4 REMAINING SUITES SUMMARY ===
summary = {"timestamp": datetime.now().isoformat(timespec="seconds"), "gpu": gpu_name, "vram_gb": round(vram_gb, 2), "out_dir": str(OUT_DIR), "suites": {}}
for fn in ("suite2a_distractor_ladder_v783.json", "suite2b_connectome_robustness_v783.json", "suite3_embodied_arena_v783.json"):
    fp = OUT_DIR / fn
    if fp.exists():
        d = json.loads(fp.read_text(encoding="utf-8"))
        summary["suites"][fn] = {"gates": d.get("gates"), "wall_sec": d.get("wall_sec"), "peak_vram_mb": d.get("peak_vram_mb")}
(OUT_DIR / "g4_remaining_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("=" * 96)
print("EGHH v1.0 G4 REMAINING SUITES COMPLETE — ALL CHECKPOINTS IN:", OUT_DIR)
print("=" * 96)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:44s} ({p.stat().st_size / 1024:7.1f} KB)")
print("JSON_SUMMARY_ALL:" + json.dumps(summary))
'''


def main() -> None:
    code_cells = [
        ("Cell 1 Setup (v783 only)", CELL_1_SETUP),
        ("Cell 2 Engine", h100.CELL_2_ENGINE),
        ("Cell 3 Suite 2A Ladder", CELL_3_S2A),
        ("Cell 4 Suite 2B Robustness", CELL_4_S2B),
        ("Cell 5 Suite 3 Arena", CELL_5_S3),
        ("Cell 6 Summary", CELL_6_SUMMARY),
    ]
    for name, src in code_cells:
        ast.parse(src, filename=name)
        print(f"[AST OK] {name} ({len(src.splitlines())} lines)")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "EGHH_G4_Remaining_Suites.ipynb",
                "provenance": [],
                "gpuType": "G4",
            },
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [_md_cell(CELL_0_MD)] + [_code_cell(src) for _, src in code_cells],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
