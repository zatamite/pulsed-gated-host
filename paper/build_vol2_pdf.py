"""Build print-ready PDF for Volume 2 Companion Preprint v3.0
(`paper/Volume2_COBA_Biophysics_Preprint.md` -> `.html` -> `.pdf`) via Edge headless.
Leaves frozen Volume 1 (`River_in_the_Riverbed_Zenodo_Preprint.*`) 100% untouched.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER_DIR))
import build_pdf as bp

MD_PATH = PAPER_DIR / "Volume2_COBA_Biophysics_Preprint.md"
HTML_PATH = PAPER_DIR / "Volume2_COBA_Biophysics_Preprint.html"
PDF_PATH = PAPER_DIR / "Volume2_COBA_Biophysics_Preprint.pdf"


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = bp.md_to_html_body(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Putting the River in the Riverbed — Volume 2 Preprint v3.0 (COBA Biophysics &amp; Embodied AN Feedback)</title>
<style>{bp.CSS}</style>
</head>
<body>
<div class="container">
  <div class="banner-tag">
    <span>ZENODO OPEN-ACCESS COMPANION PREPRINT  •  COMPUTATIONAL NEUROSCIENCE</span>
    <span>VOLUME 2 COMPLETE (V2.0–V2.3)  •  PREPRINT v3.0  •  DEC 2026</span>
  </div>
  {body}
</div>
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"[OK] Wrote HTML: {HTML_PATH} ({HTML_PATH.stat().st_size / (1024*1024):.2f} MB)")

    if not bp.EDGE_EXE.exists():
        raise FileNotFoundError(f"Edge executable not found at {bp.EDGE_EXE}")
    cmd = [
        str(bp.EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Edge PDF build failed (rc={res.returncode}): {res.stderr}")
    # Remove intermediate HTML so only .md + .pdf + figures_vol2/ remain clean
    print(f"[OK] Wrote PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
