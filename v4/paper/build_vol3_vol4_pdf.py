"""Build a Zenodo-ready print-styled PDF for Volume 3 + Volume 4
(`v4/paper/Volume3_Volume4_Preprint.md` -> `v4/paper/Volume3_Volume4_Preprint.pdf`)
reusing the read-only markdown/CSS engine from `paper/build_pdf.py`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

V4_PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = V4_PAPER_DIR.parents[1]
if str(REPO_ROOT / "paper") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "paper"))

import build_pdf as base  # read-only import of frozen Volume 1 converter & CSS

MD_PATH = V4_PAPER_DIR / "Volume3_Volume4_Preprint.md"
HTML_PATH = V4_PAPER_DIR / "Volume3_Volume4_Preprint.html"
PDF_PATH = V4_PAPER_DIR / "Volume3_Volume4_Preprint.pdf"


def main() -> None:
    # Point base.PAPER_DIR to v4/paper so relative `figures/...` embed properly!
    base.PAPER_DIR = V4_PAPER_DIR
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = base.md_to_html_body(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Putting the River in the Riverbed — Volumes 3 &amp; 4 Preprint (Release v10.2)</title>
<style>{base.CSS}</style>
</head>
<body>
<div class="container">
  <div class="banner-tag">
    <span>ZENODO-READY OPEN-ACCESS PREPRINT  •  COMPUTATIONAL NEUROSCIENCE</span>
    <span>VOLUMES 3 &amp; 4 COMPLETE  •  3 EM CONNECTOMES  •  RELEASE v10.2  •  JAN 2027</span>
  </div>
  {body}
</div>
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"[OK] Wrote temp HTML: {HTML_PATH} ({HTML_PATH.stat().st_size / (1024*1024):.2f} MB)")

    if not base.EDGE_EXE.exists():
        raise FileNotFoundError(f"Edge executable not found at {base.EDGE_EXE}")

    cmd = [
        str(base.EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Edge PDF build failed (rc={res.returncode}): {res.stderr}")
    print(f"[OK] Wrote PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / (1024*1024):.2f} MB)")

    # Remove intermediate HTML so v4/paper/ stays tidy
    if HTML_PATH.exists():
        HTML_PATH.unlink()
        print("[OK] Cleaned intermediate HTML.")


if __name__ == "__main__":
    main()
