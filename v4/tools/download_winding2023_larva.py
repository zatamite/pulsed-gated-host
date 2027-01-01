"""Download & inspect the official Winding et al. (2023, Science) Drosophila larva connectome.

Saves into `data/larva_winding2023/` (ignored by `.gitignore`).
Sources (verified HTTP 200):
  1. https://raw.githubusercontent.com/brain-networks/larval-drosophila-connectome/main/Supplementary-Data-S1.zip
  2. https://networks.skewed.de/net/fly_larva/files/fly_larva.csv.zip
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "larva_winding2023"

URLS = [
    ("Supplementary-Data-S1.zip", "https://raw.githubusercontent.com/brain-networks/larval-drosophila-connectome/main/Supplementary-Data-S1.zip"),
    ("fly_larva.csv.zip", "https://networks.skewed.de/net/fly_larva/files/fly_larva.csv.zip"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS:
        dest = OUT_DIR / fname
        if not dest.exists() or dest.stat().st_size < 1000:
            print(f"Downloading {fname} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "pulsed-gated-host-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
        print(f"  {fname}: {dest.stat().st_size:,} bytes")
        sub = OUT_DIR / fname.replace(".zip", "")
        sub.mkdir(exist_ok=True)
        with zipfile.ZipFile(dest, "r") as zf:
            names = zf.namelist()
            zf.extractall(sub)
            print(f"  extracted {len(names)} files -> {sub.name}/: {names[:12]}")


if __name__ == "__main__":
    main()
