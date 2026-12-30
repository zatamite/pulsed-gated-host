"""Build a Zenodo-ready print-styled HTML + PDF from
paper/River_in_the_Riverbed_Zenodo_Preprint.md using Python stdlib + Edge headless.
"""

from __future__ import annotations

import base64
import html
import mimetypes
import re
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
MD_PATH = PAPER_DIR / "River_in_the_Riverbed_Zenodo_Preprint.md"
HTML_PATH = PAPER_DIR / "River_in_the_Riverbed_Zenodo_Preprint.html"
PDF_PATH = PAPER_DIR / "River_in_the_Riverbed_Zenodo_Preprint.pdf"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def inline_fmt(text: str) -> str:
    """Convert inline markdown (code, bold, italic, links) safely to HTML."""
    # Escape HTML first
    out = html.escape(text, quote=False)
    # Inline code `...` (protect before bold/italic)
    codes: list[str] = []
    def _save_code(m: re.Match[str]) -> str:
        codes.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{len(codes)-1}\x00"
    out = re.sub(r"`([^`]+)`", _save_code, out)

    # Links [label](url)
    out = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', out)
    # Bold+italic ***...***
    out = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", out)
    # Bold **...** (allow nested single *italic* inside bold)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    # Italic *...*
    out = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", out)
    # Restore code spans
    for i, c in enumerate(codes):
        out = out.replace(f"\x00CODE{i}\x00", c)
    # Unescape markdown literal pipes (including inside code spans in tables)
    out = out.replace(r"\|", "|")
    # Allow explicit <br> line breaks inside table cells
    out = out.replace("&lt;br&gt;", "<br />").replace("&lt;br /&gt;", "<br />")
    return out


def embed_image(rel_path: str) -> str:
    img_path = (PAPER_DIR / rel_path).resolve()
    if not img_path.exists():
        return f"file:///{img_path.as_posix()}"
    mime = mimetypes.guess_type(img_path.name)[0] or "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def md_to_html_body(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    is_first_h1 = True

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"-{3,}", stripped):
            out.append("<hr />")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", line)
        if hm:
            lvl = len(hm.group(1))
            content = inline_fmt(hm.group(2).strip())
            if lvl == 1 and is_first_h1:
                out.append(f'<h1 class="paper-title">{content}</h1>')
                is_first_h1 = False
            else:
                out.append(f"<h{lvl}>{content}</h{lvl}>")
            i += 1
            continue

        # Figure: ![alt](path) possibly followed by *Caption*
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if im:
            alt = html.escape(im.group(1), quote=True)
            src = embed_image(im.group(2))
            caption_html = ""
            if i + 1 < n and lines[i + 1].strip().startswith("*") and not lines[i + 1].strip().startswith("**"):
                cap_line = lines[i + 1].strip()
                # Remove outer single * ... *
                if cap_line.startswith("*") and cap_line.endswith("*") and len(cap_line) > 2:
                    caption_html = f"<figcaption>{inline_fmt(cap_line[1:-1])}</figcaption>"
                    i += 1
            out.append(f'<figure><img src="{src}" alt="{alt}" />{caption_html}</figure>')
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote><p>{' '.join(inline_fmt(q) for q in q_lines if q)}</p></blockquote>")
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            def split_row(r: str) -> list[str]:
                inner = r.strip()
                if inner.startswith("|"):
                    inner = inner[1:]
                if inner.endswith("|") and not inner.endswith(r"\|"):
                    inner = inner[:-1]
                return [c.strip() for c in re.split(r"(?<!\\)\|", inner)]

            header_cells = split_row(stripped)
            align_cells = split_row(lines[i + 1].strip())
            aligns = []
            for ac in align_cells:
                if ac.startswith(":") and ac.endswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i].strip()))
                i += 1
            thtml = ['<div class="table-wrap"><table><thead><tr>']
            for idx, hc in enumerate(header_cells):
                al = aligns[idx] if idx < len(aligns) else "left"
                thtml.append(f'<th style="text-align:{al}">{inline_fmt(hc)}</th>')
            thtml.append("</tr></thead><tbody>")
            for row in rows:
                thtml.append("<tr>")
                for idx, rc in enumerate(row):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    thtml.append(f'<td style="text-align:{al}">{inline_fmt(rc)}</td>')
                thtml.append("</tr>")
            thtml.append("</tbody></table></div>")
            out.append("".join(thtml))
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and not re.match(r"^\s*[-*]\s+", lines[i]):
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{inline_fmt(item_text)}</li>")
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and not re.match(r"^\s*\d+\.\s+", lines[i]):
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{inline_fmt(item_text)}</li>")
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Metadata block right after H1 (**Author:** ... **Keywords:** ...)
        if re.match(r"^\*\*(Author|Date|Version|License|Code|Keywords)", stripped):
            meta_lines: list[str] = []
            while i < n and lines[i].strip() and not lines[i].strip().startswith("---"):
                meta_lines.append(inline_fmt(lines[i].strip()))
                i += 1
            out.append('<div class="meta-block">' + "<br />".join(meta_lines) + "</div>")
            continue

        # Paragraph
        p_lines: list[str] = []
        while i < n and lines[i].strip() and not (
            lines[i].strip().startswith("#")
            or lines[i].strip().startswith("|")
            or lines[i].strip().startswith(">")
            or lines[i].strip().startswith("![")
            or re.fullmatch(r"-{3,}", lines[i].strip())
            or re.match(r"^[-*]\s+", lines[i].strip())
            or re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            p_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline_fmt(' '.join(p_lines))}</p>")

    return "\n".join(out)


CSS = """
@page {
  size: letter;
  margin: 0.62in 0.65in 0.68in 0.65in;
  @bottom-center {
    content: "Putting the River in the Riverbed — Preprint v2.5 (CC BY 4.0)  •  Page " counter(page) " of " counter(pages);
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748B;
  }
}
* { box-sizing: border-box; }
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 9.7pt;
  line-height: 1.48;
  color: #1E293B;
  margin: 0;
  padding: 0;
  background: #FFFFFF;
}
.container {
  max-width: 7.2in;
  margin: 0 auto;
}
.banner-tag {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 7.8pt;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #059669;
  border-bottom: 2px solid #0F172A;
  padding-bottom: 5px;
  margin-bottom: 14px;
  display: flex;
  justify-content: space-between;
}
h1.paper-title {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 19pt;
  font-weight: 800;
  line-height: 1.18;
  color: #0F172A;
  margin: 8px 0 10px 0;
}
.meta-block {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 8.6pt;
  line-height: 1.5;
  color: #334155;
  background: #F8FAFC;
  border-left: 3.5px solid #2563EB;
  padding: 9px 12px;
  margin: 10px 0 14px 0;
  border-radius: 0 4px 4px 0;
}
h2 {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 13pt;
  font-weight: 700;
  color: #0F172A;
  border-bottom: 1px solid #CBD5E1;
  padding-bottom: 3px;
  margin: 18px 0 8px 0;
  page-break-after: avoid;
}
h3 {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 10.6pt;
  font-weight: 700;
  color: #1E3A8A;
  margin: 13px 0 5px 0;
  page-break-after: avoid;
}
h4 {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 9.6pt;
  font-weight: 700;
  color: #065F46;
  margin: 10px 0 4px 0;
  page-break-after: avoid;
}
p { margin: 0 0 7.5px 0; text-align: justify; hyphens: auto; }
ul, ol { margin: 4px 0 8px 0; padding-left: 20px; }
li { margin-bottom: 3.5px; }
code {
  font-family: Consolas, "Courier New", monospace;
  font-size: 8.2pt;
  background: #F1F5F9;
  color: #0F172A;
  padding: 0.5px 3.5px;
  border-radius: 3px;
}
hr {
  border: none;
  border-top: 1px solid #E2E8F0;
  margin: 14px 0;
}
blockquote {
  margin: 10px 0;
  padding: 8px 12px;
  background: #ECFDF5;
  border-left: 3.5px solid #059669;
  border-radius: 0 4px 4px 0;
  color: #064E3B;
  font-size: 9.1pt;
  page-break-inside: avoid;
}
blockquote p { margin: 0; text-align: left; }
.table-wrap {
  margin: 9px 0 12px 0;
  page-break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 7.75pt;
  line-height: 1.32;
}
th {
  background: #0F172A;
  color: #FFFFFF;
  font-weight: 700;
  padding: 5px 6px;
  border: 0.5px solid #0F172A;
}
th code {
  background: rgba(255, 255, 255, 0.16);
  color: #FFFFFF;
}
td {
  padding: 4.5px 6px;
  border-bottom: 0.5px solid #CBD5E1;
  vertical-align: top;
  overflow-wrap: anywhere;
  word-break: break-word;
}
td code {
  overflow-wrap: anywhere;
  word-break: break-word;
}
tbody tr:nth-child(even) td { background: #F8FAFC; }
figure {
  margin: 12px 0 14px 0;
  padding: 8px;
  border: 0.8px solid #CBD5E1;
  border-radius: 5px;
  background: #FFFFFF;
  page-break-inside: avoid;
}
figure img {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 3px;
}
figcaption {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 7.85pt;
  line-height: 1.36;
  color: #334155;
  margin-top: 6px;
  text-align: left;
}
a { color: #2563EB; text-decoration: none; }
"""


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = md_to_html_body(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Putting the River in the Riverbed — Zenodo Preprint v2.5 (Volume 1)</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
  <div class="banner-tag">
    <span>ZENODO OPEN-ACCESS PREPRINT  •  COMPUTATIONAL NEUROSCIENCE</span>
    <span>ARCS 1–9.5 COMPLETE  •  VOLUME 1  •  PREPRINT v2.5  •  DEC 2026</span>
  </div>
  {body}
</div>
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")
    print(f"[OK] Wrote HTML: {HTML_PATH} ({HTML_PATH.stat().st_size / (1024*1024):.2f} MB)")

    if not EDGE_EXE.exists():
        raise FileNotFoundError(f"Edge executable not found at {EDGE_EXE}")

    cmd = [
        str(EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Edge PDF build failed (rc={res.returncode}): {res.stderr}")
    print(f"[OK] Wrote PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
