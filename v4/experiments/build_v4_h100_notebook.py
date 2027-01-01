"""Generator for zero-copy-paste Colab H100 notebook: notebooks/Vol4_H100_471DN_Nonlinear_Atlas.ipynb.

Validates every Python code cell with ast.parse() before writing.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_NB = REPO_ROOT / "notebooks" / "Vol4_H100_471DN_Nonlinear_Atlas.ipynb"


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


CELL_0_MD = """# Volume 4 Milestone `V4.0` — `471`-DN Nonlinear COBA Atlas & `30 × 30` Conflict/Synergy Matrix (Colab H100)

Zero copy-paste, self-contained H100 run pulling verified **MaleCNS v1.0** (`164,587` traced Brain+VNC neurons, `CC BY 4.0`) directly from public Google Cloud Storage.

- **Part A:** ALL `471` bilateral descending neurons + `58` canonical modules + baseline (`n_reps = 8`, Welch `p` & Cohen's `d` vs baseline, `60` readouts incl. `36` leg MNs & `vPR6/Delta7/Mi1` sub-threshold `V_m`).
- **Part B:** `30 × 30` pairwise nonlinear conflict/synergy matrix (`435` unique pairs + `30` singles × `n_reps = 4`).
- **Auto-saves strict RFC-8259 JSONs to Google Drive** (`/content/drive/MyDrive/Pulsed-Gated-Host/vol4_h100_atlas/`).

> **How to run:** `Runtime → Change runtime type → H100 GPU`, then **`Runtime → Run all`**.
"""

CELL_1_CODE = r'''import os, sys, json, subprocess, urllib.request
from pathlib import Path
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No CUDA GPU detected! Select H100 or A100 GPU in Runtime -> Change runtime type."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB")
if not (any(g in gpu_name.upper() for g in ("H100", "A100")) and vram_gb >= 38.0):
    raise RuntimeError(
        f"H100/A100-ONLY GUARD: got '{gpu_name}' ({vram_gb:.1f} GB VRAM). "
        "Switch Colab Runtime -> Change runtime type -> H100 or A100 (>=38 GB VRAM) before running."
    )
print(f"[PASS] H100/A100-only guard cleared: {gpu_name} ({vram_gb:.1f} GB)")

for pkg in ("pyarrow", "scipy", "pandas"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

OUT_DIR = Path("/content/vol4_h100_outputs")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = Path("/content/drive/MyDrive/Pulsed-Gated-Host/vol4_h100_atlas")
    print("[OK] Google Drive mounted ->", OUT_DIR)
except Exception as e:
    print(f"[WARN] Google Drive unavailable ({e}); saving locally to {OUT_DIR}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
'''

CELL_2_CODE = r'''REPO_DIR = Path("/content/pulsed-gated-host")
if not REPO_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "-b", "volume-4", "https://github.com/zatamite/pulsed-gated-host.git", str(REPO_DIR)])
else:
    subprocess.check_call(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", "volume-4"])

MC_DIR = REPO_DIR / "data" / "malecns_v1"
MC_DIR.mkdir(parents=True, exist_ok=True)
MC_BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
FILES = [
    "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "body-neurotransmitters-male-cns-v1.0.feather",
    "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
]
for fn in FILES:
    dst = MC_DIR / fn
    if not dst.exists() or dst.stat().st_size < 1_000_000:
        print(f"Downloading {fn} from public GCS...", flush=True)
        urllib.request.urlretrieve(f"{MC_BASE}/{fn}", str(dst))
    print(f"  [OK] {fn}: {dst.stat().st_size / 1e6:.1f} MB")
'''

CELL_3_CODE = r'''# 5-second H100 sanity smoke test (mandatory gate before full run)
subprocess.check_call([
    sys.executable, "-u", str(REPO_DIR / "v4/experiments/exp_v4_00_471dn_nonlinear_atlas.py"),
    "--mode", "sanity", "--mc-dir", str(MC_DIR), "--out-dir", str(OUT_DIR),
])
sanity = json.loads((OUT_DIR / "sanity_v4_00.json").read_text(encoding="utf-8"))
assert sanity["all_passed"], f"Sanity failed: {sanity}"
print("[PASS] H100 sanity checks:", sanity["checks"])
'''

CELL_4_CODE = r'''# Full Publishable H100 Run: Part A (471 DNs + 58 mods x 8 reps) + Part B (30x30 = 435 pairs x 4 reps)
subprocess.check_call([
    sys.executable, "-u", str(REPO_DIR / "v4/experiments/exp_v4_00_471dn_nonlinear_atlas.py"),
    "--mode", "h100_publishable", "--mc-dir", str(MC_DIR), "--out-dir", str(OUT_DIR),
])
'''

CELL_5_CODE = r'''import math

def _check_finite(o):
    if isinstance(o, float):
        assert math.isfinite(o), f"Non-finite value: {o}"
    elif isinstance(o, dict):
        for v in o.values(): _check_finite(v)
    elif isinstance(o, list):
        for v in o: _check_finite(v)

a_p = OUT_DIR / "exp_v4_00_h100_471dn_atlas.json"
b_p = OUT_DIR / "exp_v4_00_h100_30x30_pairs.json"
atlas = json.loads(a_p.read_text(encoding="utf-8"))
pairs = json.loads(b_p.read_text(encoding="utf-8"))
_check_finite(atlas); _check_finite(pairs)
print(f"[VERIFIED STRICT RFC-8259] Atlas: {a_p.stat().st_size:,} B | Pairs: {b_p.stat().st_size:,} B")
print("\n=== TOP 8 LEADERBOARDS (Part A, n_reps=8) ===")
for k in ("top_walk_stance", "top_T1_groom_ratio", "top_wing_steer", "top_vpr6_hz", "top_vpr6_depolarizers_vm", "top_dna02_abs_turn", "top_mn9_feed", "top_escape_gf"):
    print(f"  {k}: {[(x['key'], x['value']) for x in atlas['leaderboards'][k][:6]]}")
print("\n=== TOP NONLINEAR SYNERGIES / CONFLICTS (Part B, 30x30) ===")
for k in ("walk_stance_hz", "GF", "vPR6_vm_mv", "MN9", "wing_steering_MNs"):
    print(f"  {k}: {[(x['a']+'+'+x['b'], x['synergy']) for x in pairs['top_nonlinear_synergies_and_conflicts'][k][:5]]}")
'''


def main() -> None:
    code_cells = [CELL_1_CODE, CELL_2_CODE, CELL_3_CODE, CELL_4_CODE, CELL_5_CODE]
    for i, src in enumerate(code_cells, 1):
        ast.parse(src, filename=f"cell_{i}.py")
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
            "colab": {"gpuType": "H100", "provenance": []},
        },
        "cells": [_md(CELL_0_MD)] + [_code(c) for c in code_cells],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"[OK] Built & AST-verified {OUT_NB} ({OUT_NB.stat().st_size:,} B, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
