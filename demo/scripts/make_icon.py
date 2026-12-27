"""Generate dedicated multi-resolution .ico (16..256 px) for Window Into the Mind."""

from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "assets" / "window_into_the_mind.ico"
OUT.parent.mkdir(parents=True, exist_ok=True)

S = 512
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# Dark obsidian circular badge with glowing emerald-cyan ring
d.ellipse((14, 14, S - 14, S - 14), fill=(11, 16, 32, 255), outline=(16, 185, 129, 255), width=22)
d.ellipse((46, 46, S - 46, S - 46), outline=(56, 189, 248, 120), width=6)

# Stylized glowing connectome nodes (emerald/gold/cyan/coral/orange)
nodes = [
    (170, 175, 28, (52, 211, 153, 255)),
    (342, 175, 28, (52, 211, 153, 255)),
    (256, 148, 22, (251, 191, 36, 255)),
    (155, 290, 22, (56, 189, 248, 255)),
    (357, 290, 22, (56, 189, 248, 255)),
    (256, 256, 32, (251, 113, 133, 255)),
    (256, 368, 26, (249, 115, 22, 255)),
]
edges = [(0, 2), (1, 2), (0, 5), (1, 5), (0, 3), (1, 4), (3, 5), (4, 5), (3, 6), (4, 6), (5, 6), (2, 5)]
for a, b in edges:
    d.line((nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1]), fill=(148, 163, 184, 210), width=9)
for x, y, r, col in nodes:
    d.ellipse((x - r - 8, y - r - 8, x + r + 8, y + r + 8), fill=(col[0], col[1], col[2], 70))
    d.ellipse((x - r, y - r, x + r, y + r), fill=col, outline=(255, 255, 255, 210), width=3)

sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
img.save(OUT, format="ICO", sizes=sizes)
print(f"[OK] Saved multi-res icon: {OUT} ({OUT.stat().st_size:,} bytes)")
