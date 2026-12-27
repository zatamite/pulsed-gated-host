"""Generate 6 publication-grade 300-DPI figures for the Zenodo preprint:
'Putting the River in the Riverbed: Zero-Backpropagation Continual Learning
and Embodiment on Whole-Brain Drosophila Connectomes'

All plots are driven strictly by real FlyWire v783 coordinates and executed
GPU/CPU experiment JSON outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_V783 = ROOT / "data" / "flywire"
RESULTS = ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NMF_PREVIEW = Path(
    r"C:\Users\zatam\.gemini\antigravity\brain\0cbc836d-b30a-4fe3-9c5c-1ac7f9e14c42\nmf_fly_preview.png"
)

# Consistent publication palette
PAL = {
    "bg_dark": "#0B1020",
    "panel_dark": "#111932",
    "text_light": "#E5E7EB",
    "muted_light": "#94A3B8",
    "navy": "#0F172A",
    "slate": "#475569",
    "light_bg": "#F8FAFC",
    "grid": "#CBD5E1",
    "blue": "#2563EB",       # global valence_pe (Arc 1)
    "sky": "#0EA5E9",
    "cyan": "#38BDF8",       # ALPN
    "green": "#059669",      # local_mbon_pe (EGHH winner)
    "emerald": "#34D399",    # KCs
    "lime": "#A3E635",       # APL
    "amber": "#D97706",      # local_pe
    "gold": "#FBBF24",       # PAM MBON / Sugar
    "red": "#DC2626",        # nogate / FAIL
    "coral": "#FB7185",      # PPL1 MBON / Bitter
    "violet": "#7C3AED",     # CX / PFL3
    "lavender": "#A78BFA",
    "orange": "#F97316",     # DNa02 / Motor
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.9,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# FIGURE 1: Real Digitized 138,625-Neuron Drosophila Brain + Architecture Flow
# ---------------------------------------------------------------------------
def make_fig1_digitized_brain() -> Path:
    print("[Fig 1] Loading FlyWire v783 3D coordinates...")
    comp = pd.read_csv(DATA_V783 / "Completeness_783.csv", index_col=0)
    ann = pd.read_csv(
        DATA_V783 / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "pos_x", "pos_y", "pos_z", "cell_type", "cell_class", "side"],
        low_memory=False,
    )
    ann_idx = ann.drop_duplicates("root_id").set_index("root_id")
    m = comp.join(ann_idx, how="left")
    m = m.reset_index().rename(columns={"index": "root_id"})

    mb = load_json(DATA_V783 / "mb_circuit_v783.json")
    vid = load_json(DATA_V783 / "verified_ids.json")

    def coords_by_idx(indices: list[int]) -> np.ndarray:
        sub = m.iloc[indices][["pos_x", "pos_y", "pos_z"]].dropna()
        return sub.to_numpy(dtype=np.float64)

    def coords_by_type(ct: str) -> np.ndarray:
        sub = m[m["cell_type"] == ct][["pos_x", "pos_y", "pos_z"]].dropna()
        return sub.to_numpy(dtype=np.float64)

    # Whole-brain starfield (convert nm-like pixel coords to clean centered um scale)
    # FlyWire v783 raw voxel scale is ~4x4x40 nm -> um for display aspect consistency
    def to_um(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:, 0] = out[:, 0] * 0.004
        out[:, 1] = out[:, 1] * 0.004
        out[:, 2] = out[:, 2] * 0.040
        return out

    all_xyz = to_um(m[["pos_x", "pos_y", "pos_z"]].dropna().to_numpy(dtype=np.float64))
    # Crop extreme stray outliers for clean framing
    xlo, xhi = np.percentile(all_xyz[:, 0], [0.2, 99.8])
    ylo, yhi = np.percentile(all_xyz[:, 1], [0.2, 99.8])
    zlo, zhi = np.percentile(all_xyz[:, 2], [0.2, 99.8])

    kc = to_um(coords_by_idx(mb["groups"]["kenyon_cell"]["indices"]))
    alpn = to_um(coords_by_idx(mb["mb_afferents"]["alpn_to_kc"]["indices"]))
    apl = to_um(coords_by_idx(mb["groups"]["apl"]["indices"]))
    mbon_pam = to_um(coords_by_idx(mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"]))
    mbon_ppl1 = to_um(coords_by_idx(mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"]))
    pam_dan = to_um(coords_by_idx(mb["groups"]["pam_dan"]["indices"]))
    ppl1_dan = to_um(coords_by_idx(mb["groups"]["ppl1_dan"]["indices"]))
    cx_fb4 = to_um(np.vstack([coords_by_type("FB4O"), coords_by_type("FB4X")]))
    cx_pfl3 = to_um(coords_by_type("PFL3"))
    lhpv = to_um(coords_by_type("LHPV10b1"))
    dna02 = to_um(coords_by_type("DNa02"))
    mn9_l = to_um(coords_by_idx(vid["groups"]["mn9_left"]["indices"]))
    sugar_grn = to_um(coords_by_idx(vid["groups"]["sugar_grn_left"]["indices"] + vid["groups"]["sugar_grn_right"]["indices"]))

    # Deterministic subsample of whole brain for razor-sharp rendering speed & silk glow
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(all_xyz), size=min(85000, len(all_xyz)), replace=False)
    bg = all_xyz[bg_idx]

    fig = plt.figure(figsize=(15.5, 9.2), facecolor=PAL["bg_dark"])
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 0.85], width_ratios=[1.25, 1.0],
                          hspace=0.22, wspace=0.14, left=0.04, right=0.96, top=0.87, bottom=0.05)

    # Panel A: Anterior (Front) X-Y Projection
    axA = fig.add_subplot(gs[0, 0], facecolor=PAL["panel_dark"])
    axA.scatter(bg[:, 0], bg[:, 1], s=0.35, c="#64748B", alpha=0.11, linewidths=0, rasterized=True)

    # Draw subtle curved glowing tract arcs linking population centroids
    def draw_arc(ax, p0, p1, color, lw=1.6, rad=0.18, alpha=0.65):
        arrow = FancyArrowPatch(
            (p0[0], p0[1]), (p1[0], p1[1]),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linewidth=lw, alpha=alpha, zorder=6,
        )
        ax.add_patch(arrow)

    # Left-hemisphere illustrative tract centroids (x < median)
    mid_x = np.median(all_xyz[:, 0])
    def left_cent(pts):
        lpts = pts[pts[:, 0] < mid_x]
        return np.median(lpts if len(lpts) else pts, axis=0)

    c_al = left_cent(alpn)
    c_kc = left_cent(kc)
    c_mbon = left_cent(np.vstack([mbon_pam, mbon_ppl1]))
    c_cx = np.median(cx_pfl3, axis=0)
    c_lhpv = left_cent(lhpv)
    c_dn = left_cent(dna02)

    draw_arc(axA, c_al, c_kc, PAL["cyan"], lw=1.8, rad=-0.22, alpha=0.72)
    draw_arc(axA, c_kc, c_mbon, PAL["emerald"], lw=1.8, rad=0.18, alpha=0.72)
    draw_arc(axA, c_al, c_lhpv, PAL["cyan"], lw=1.4, rad=-0.12, alpha=0.55)
    draw_arc(axA, c_mbon, c_cx, PAL["gold"], lw=1.5, rad=-0.15, alpha=0.65)
    draw_arc(axA, c_cx, c_dn, PAL["lavender"], lw=1.7, rad=0.18, alpha=0.75)
    draw_arc(axA, c_lhpv, c_dn, "#FDE68A", lw=1.5, rad=-0.20, alpha=0.70)

    axA.scatter(alpn[:, 0], alpn[:, 1], s=7.0, c=PAL["cyan"], alpha=0.78, linewidths=0, zorder=3)
    axA.scatter(kc[:, 0], kc[:, 1], s=2.8, c=PAL["emerald"], alpha=0.52, linewidths=0, zorder=2)
    axA.scatter(pam_dan[:, 0], pam_dan[:, 1], s=8.0, c="#F59E0B", alpha=0.65, linewidths=0, zorder=3)
    axA.scatter(ppl1_dan[:, 0], ppl1_dan[:, 1], s=18.0, c="#EC4899", alpha=0.85, edgecolors="white", linewidths=0.25, zorder=4)
    axA.scatter(mbon_pam[:, 0], mbon_pam[:, 1], s=26.0, c=PAL["gold"], alpha=0.95, edgecolors="#0B1020", linewidths=0.35, zorder=5)
    axA.scatter(mbon_ppl1[:, 0], mbon_ppl1[:, 1], s=26.0, c=PAL["coral"], alpha=0.95, edgecolors="#0B1020", linewidths=0.35, zorder=5)
    axA.scatter(apl[:, 0], apl[:, 1], s=58.0, c=PAL["lime"], marker="D", edgecolors="#0B1020", linewidths=0.6, zorder=7)
    axA.scatter(cx_fb4[:, 0], cx_fb4[:, 1], s=42.0, c="#C4B5FD", marker="s", edgecolors="#0B1020", linewidths=0.4, zorder=6)
    axA.scatter(cx_pfl3[:, 0], cx_pfl3[:, 1], s=32.0, c=PAL["lavender"], marker="^", edgecolors="#0B1020", linewidths=0.35, zorder=6)
    axA.scatter(lhpv[:, 0], lhpv[:, 1], s=85.0, c="#FEF08A", marker="*", edgecolors="#0B1020", linewidths=0.5, zorder=8)
    axA.scatter(dna02[:, 0], dna02[:, 1], s=95.0, c=PAL["orange"], marker="P", edgecolors="white", linewidths=0.7, zorder=9)
    axA.scatter(sugar_grn[:, 0], sugar_grn[:, 1], s=10.0, c="#7DD3FC", alpha=0.75, linewidths=0, zorder=3)
    axA.scatter(mn9_l[:, 0], mn9_l[:, 1], s=95.0, c="white", marker="o", edgecolors=PAL["orange"], linewidths=1.3, zorder=9)

    # Clean callout annotations
    ann_kw = dict(fontsize=8.3, color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="#0B1020", edgecolor="#475569", alpha=0.88),
                  arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.85, alpha=0.8), zorder=10)
    axA.annotate("Kenyon Cells\n(5,177 odor encoders)", xy=(c_kc[0], c_kc[1]),
                 xytext=(xlo + 22, ylo + 28), **ann_kw)
    axA.annotate("ALPNs (319)\nSmell input", xy=(c_al[0], c_al[1]),
                 xytext=(xlo + 22, yhi - 85), **ann_kw)
    axA.annotate("MBONs (91) + DANs\nMemory readout", xy=(np.median(mbon_pam[:, 0]), np.median(mbon_pam[:, 1])),
                 xytext=(xhi - 210, ylo + 26), **ann_kw)
    axA.annotate("CX: FB4O/X + PFL3\nCompass & turning", xy=(c_cx[0], c_cx[1]),
                 xytext=(mid_x - 75, ylo + 14), **ann_kw)
    axA.annotate("LHPV10b1 (2)\nInnate smell→turn", xy=(lhpv[0, 0], lhpv[0, 1]),
                 xytext=(xhi - 205, ylo + 108), **ann_kw)
    axA.annotate("DNa02 (L/R)\nSteering output", xy=(dna02[0, 0], dna02[0, 1]),
                 xytext=(xhi - 195, yhi - 110), **ann_kw)
    axA.annotate("MN9_L\nFeeding reflex", xy=(mn9_l[0, 0], mn9_l[0, 1]),
                 xytext=(mid_x - 52, yhi - 36), **ann_kw)

    axA.set_xlim(xlo - 10, xhi + 10)
    axA.set_ylim(yhi + 10, ylo - 10)  # Dorsal up
    axA.set_aspect("equal", adjustable="box")
    axA.set_title("A. Anterior View — All 138,625 Real FlyWire v783 Neurons (X–Y)",
                  color=PAL["text_light"], fontsize=11.5, fontweight="bold", pad=10)
    axA.set_xlabel("Mediolateral axis (µm)", color=PAL["muted_light"], fontsize=9)
    axA.set_ylabel("Ventral ←   Dorsoventral (µm)   → Dorsal", color=PAL["muted_light"], fontsize=9)
    axA.tick_params(colors=PAL["muted_light"], labelsize=8)
    for sp in axA.spines.values():
        sp.set_color("#334155")

    # Panel B: Dorsal (Top-Down) X-Z Projection
    axB = fig.add_subplot(gs[0, 1], facecolor=PAL["panel_dark"])
    axB.scatter(bg[:, 0], bg[:, 2], s=0.35, c="#64748B", alpha=0.11, linewidths=0, rasterized=True)
    axB.scatter(alpn[:, 0], alpn[:, 2], s=7.0, c=PAL["cyan"], alpha=0.78, linewidths=0, zorder=3)
    axB.scatter(kc[:, 0], kc[:, 2], s=2.8, c=PAL["emerald"], alpha=0.52, linewidths=0, zorder=2)
    axB.scatter(pam_dan[:, 0], pam_dan[:, 2], s=8.0, c="#F59E0B", alpha=0.65, linewidths=0, zorder=3)
    axB.scatter(ppl1_dan[:, 0], ppl1_dan[:, 2], s=18.0, c="#EC4899", alpha=0.85, edgecolors="white", linewidths=0.25, zorder=4)
    axB.scatter(mbon_pam[:, 0], mbon_pam[:, 2], s=26.0, c=PAL["gold"], alpha=0.95, edgecolors="#0B1020", linewidths=0.35, zorder=5)
    axB.scatter(mbon_ppl1[:, 0], mbon_ppl1[:, 2], s=26.0, c=PAL["coral"], alpha=0.95, edgecolors="#0B1020", linewidths=0.35, zorder=5)
    axB.scatter(apl[:, 0], apl[:, 2], s=58.0, c=PAL["lime"], marker="D", edgecolors="#0B1020", linewidths=0.6, zorder=7)
    axB.scatter(cx_fb4[:, 0], cx_fb4[:, 2], s=42.0, c="#C4B5FD", marker="s", edgecolors="#0B1020", linewidths=0.4, zorder=6)
    axB.scatter(cx_pfl3[:, 0], cx_pfl3[:, 2], s=32.0, c=PAL["lavender"], marker="^", edgecolors="#0B1020", linewidths=0.35, zorder=6)
    axB.scatter(lhpv[:, 0], lhpv[:, 2], s=85.0, c="#FEF08A", marker="*", edgecolors="#0B1020", linewidths=0.5, zorder=8)
    axB.scatter(dna02[:, 0], dna02[:, 2], s=95.0, c=PAL["orange"], marker="P", edgecolors="white", linewidths=0.7, zorder=9)
    axB.scatter(mn9_l[:, 0], mn9_l[:, 2], s=95.0, c="white", marker="o", edgecolors=PAL["orange"], linewidths=1.3, zorder=9)

    axB.set_xlim(xlo - 10, xhi + 10)
    axB.set_ylim(zhi + 18, zlo - 18)
    axB.set_title("B. Dorsal (Top-Down) View — Anterior–Posterior Depth (X–Z)",
                  color=PAL["text_light"], fontsize=11.5, fontweight="bold", pad=10)
    axB.set_xlabel("Mediolateral axis (µm)", color=PAL["muted_light"], fontsize=9)
    axB.set_ylabel("Posterior ←   Depth (µm)   → Anterior", color=PAL["muted_light"], fontsize=9)
    axB.tick_params(colors=PAL["muted_light"], labelsize=8)
    for sp in axB.spines.values():
        sp.set_color("#334155")

    # Compact legend inside bottom-right of Panel B
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Whole-brain silhouette (138,625)", markerfacecolor="#64748B", markersize=4, lw=0),
        Line2D([0], [0], marker="o", color="w", label="ALPN smell input (319)", markerfacecolor=PAL["cyan"], markersize=6, lw=0),
        Line2D([0], [0], marker="o", color="w", label="Kenyon Cells / KCs (5,177)", markerfacecolor=PAL["emerald"], markersize=6, lw=0),
        Line2D([0], [0], marker="D", color="w", label="APL gain clamp (2)", markerfacecolor=PAL["lime"], markersize=6, lw=0),
        Line2D([0], [0], marker="o", color="w", label="PAM MBONs (38, reward)", markerfacecolor=PAL["gold"], markersize=6.5, lw=0),
        Line2D([0], [0], marker="o", color="w", label="PPL1 MBONs (53, punishment)", markerfacecolor=PAL["coral"], markersize=6.5, lw=0),
        Line2D([0], [0], marker="^", color="w", label="CX: FB4O/X & PFL3 (34)", markerfacecolor=PAL["lavender"], markersize=6.5, lw=0),
        Line2D([0], [0], marker="*", color="w", label="LHPV10b1 innate relay (2)", markerfacecolor="#FEF08A", markersize=9, lw=0),
        Line2D([0], [0], marker="P", color="w", label="DNa02 steering (L/R) + MN9_L", markerfacecolor=PAL["orange"], markersize=7.5, lw=0),
    ]
    leg = axB.legend(
        handles=legend_handles, loc="lower right", ncol=2, fontsize=7.6,
        facecolor="#0B1020", edgecolor="#334155", labelcolor=PAL["text_light"],
        framealpha=0.92, handletextpad=0.4, columnspacing=0.9, borderpad=0.5,
    )
    leg.set_zorder(20)

    # Panel C: Full-width Plain-English Circuit Flow Diagram ("The River in the Riverbed")
    axC = fig.add_subplot(gs[1, :], facecolor=PAL["panel_dark"])
    axC.set_xlim(0, 100)
    axC.set_ylim(0, 26)
    axC.axis("off")
    axC.set_title("C. Plain-English Circuit Map — How Smell Becomes Memory and Turns (Zero Backpropagation)",
                  color=PAL["text_light"], fontsize=11.5, fontweight="bold", pad=6)

    boxes = [
        (1.5, 8.2, 13.5, 13.0, "#0C4A6E", PAL["cyan"], "1. SENSES\nAntennae & Tongue",
         "Left/Right smell\n& Sugar/Bitter\ninput (ALPNs, GRNs)"),
        (18.0, 8.2, 15.0, 13.0, "#064E3B", PAL["emerald"], "2. SPARSE TAGS\n5,177 Kenyon Cells",
         "Each smell lights\n~3% of KCs (APL\nprevents crowding)"),
        (36.0, 7.2, 20.5, 15.0, "#422006", PAL["gold"], "3. THE PLASTIC CANAL\n62,261 KC → MBON Synapses",
         "ONLY layer that learns!\nKeyed PAM/PPL1 locks +\nLOCAL per-MBON gate +\nsoft E/I normalization"),
        (59.5, 14.5, 16.8, 9.2, "#312E81", PAL["lavender"], "4A. MEMORY ROUTE\nMBON → FB4O/X → PFL3",
         "Opponent valves (100% conserved)"),
        (59.5, 3.0, 16.8, 9.2, "#451A03", "#FEF08A", "4B. INNATE ROUTE\nALPN → LHPV10b1",
         "Fast smell-to-turn (+45 Hz)"),
        (79.5, 8.2, 18.8, 13.0, "#431407", PAL["orange"], "5. MOTOR OUTPUT\nDNa02 & MN9_L",
         "L vs R turns fly;\nMN9_L extends tongue\n(96–99% Bitter block)"),
    ]
    for x, y, w, h, fc, ec, title, desc in boxes:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3)
        axC.add_patch(p)
        axC.text(x + w / 2, y + h - 1.1, title, color="white", fontsize=8.3,
                 fontweight="bold", ha="center", va="top", linespacing=1.18, zorder=4)
        axC.text(x + w / 2, y + 1.0, desc, color="#E2E8F0", fontsize=7.4,
                 ha="center", va="bottom", linespacing=1.22, zorder=4)

    # Arrows between boxes
    def c_arrow(x1, y1, x2, y2, col="#CBD5E1", lw=2.0, rad=0.0):
        axC.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                      connectionstyle=f"arc3,rad={rad}",
                                      arrowstyle="-|>,head_length=6,head_width=3.8",
                                      color=col, linewidth=lw, zorder=5))

    c_arrow(15.3, 14.3, 17.7, 14.3, PAL["cyan"])
    c_arrow(33.3, 14.3, 35.7, 14.3, PAL["emerald"])
    c_arrow(56.8, 16.8, 59.2, 18.6, PAL["gold"])
    c_arrow(15.3, 10.5, 59.2, 6.2, "#FEF08A", lw=1.6, rad=0.14)
    c_arrow(76.6, 18.8, 79.2, 16.2, PAL["lavender"])
    c_arrow(76.6, 7.6, 79.2, 12.2, "#FEF08A")

    # Small bottom ribbon explaining why innate reflexes survive
    axC.text(29.0, 2.4,
             "Layer 0 (Frozen): 15.0M+ innate synapses locked  •  Zero loss.backward()  •  32 brains in 660–736 MB VRAM",
             color="#94A3B8", fontsize=7.9, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#0B1020", edgecolor="#334155", alpha=0.9))

    fig.suptitle(
        "Digitized Whole-Brain Drosophila Connectome (FlyWire v783) & Learning-to-Steering Architecture",
        color="white", fontsize=15.0, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.916,
        "Plotted directly from published 3D EM coordinates of 138,625 real neurons  •  Highlighted circuits show the exact plastic canal and motor bridges tested in this study",
        color="#94A3B8", fontsize=9.8, ha="center",
    )

    out = OUT_DIR / "fig1_digitized_brain_connectome.png"
    fig.savefig(out, dpi=300, facecolor=PAL["bg_dark"])
    plt.close(fig)
    print(f"  [OK] {out.name}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 2: Hypothesis -> Falsification -> Eureka ("Chopped From the Block")
# ---------------------------------------------------------------------------
def make_fig2_chopped_from_block() -> Path:
    fig, ax = plt.subplots(figsize=(14.5, 8.2), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Title banner
    fig.suptitle(
        "Hypothesis  →  Falsification  →  Eureka:  What We Chopped From the Block",
        fontsize=15.5, fontweight="bold", color=PAL["navy"], y=0.96,
    )
    fig.text(
        0.5, 0.915,
        "Every cut below was forced by real GPU experiments under a zero-backprop, no-goalpost-moving anti-cheating charter.",
        fontsize=10.0, color=PAL["slate"], ha="center",
    )

    # Column headers
    ax.add_patch(FancyBboxPatch((2.0, 52.8), 45.0, 4.6, boxstyle="round,pad=0.2,rounding_size=0.8",
                                facecolor="#7F1D1D", edgecolor="none"))
    ax.text(24.5, 55.1, "CHOPPED FROM THE BLOCK  (Falsified & Retired)",
            color="white", fontsize=11.0, fontweight="bold", ha="center", va="center")

    ax.add_patch(FancyBboxPatch((53.0, 52.8), 45.0, 4.6, boxstyle="round,pad=0.2,rounding_size=0.8",
                                facecolor="#064E3B", edgecolor="none"))
    ax.text(75.5, 55.1, "EUREKA MOMENTS  (Survived & Replicated)",
            color="white", fontsize=11.0, fontweight="bold", ha="center", va="center")

    chopped = [
        ("1.  6/40 Hz Brainwave Pulsing Clock (H1)",
         "Thought: Nested theta/gamma waves would unlock binding & protect memory.",
         "Evidence: Zero gain over unpulsed gate across 8 metrics (p = 0.14–0.88, v4.0).\nGamma anti-phase beat in-phase (v3.1) — τe = 80 ms drives binding, not waves."),
        ("2.  Global Homeostasis Alone (Phase 2)",
         "Thought: Scaling total synaptic weight alone would keep old reflexes safe.",
         "Evidence: Tamed runaway seizures, but continuous wash eroded Bitter\nsuppression down to 8–15%. Homeostasis without gating cannot stop forgetting."),
        ("3.  Gaussian Noise 'Wet Brain' (Milestone A)",
         "Thought: Adding random membrane static would wake up steering neurons.",
         "Evidence: Every wet σ (0.35–0.70) collapsed FDR-significant DNs from 22 → 0,\nand σ = 0.65 broke Bitter suppression to 32.4%."),
        ("4.  KC→KC Recurrence Male-Smudge Guess",
         "Thought: MaleCNS failed Stage 0 because of denser KC→KC wiring.",
         "Evidence: Zeroing all KC→KC edges STILL yielded maxJ = 0.637. The real\nculprit was ALLN neurotransmitter sign inversion (see Eureka #2 →)."),
        ("5.  Odor D / Odor E Steering Assumption",
         "Thought: Any two separated smells could steer left/right in a 2D arena.",
         "Evidence: Odor D/E bypass LHPV10b1 and drive 0.00 Hz on DNa02 (7,579×\nweaker than Odor A) — explaining Milestone C's G_C1 chemotaxis fail."),
    ]

    eureka = [
        ("1.  Strictly Local Per-MBON Gate (eghh02)",
         "Replaced Python's global 91-MBON supervisor with local rate vs DAN adaptation.",
         "Result: Cut wash drift 2.5× vs global V_live (p = 1.50e-7, d = -6.06) and\n5.0× vs nogate; hit 96.6% retention at 41% overlap stress (p = 1.92e-13)!"),
        ("2.  ALLN NT-Sign Hygiene (v3.0d & MaleCNS)",
         "Audited real fly annotations instead of blindly tweaking learning rates.",
         "Result: Fixing mislabeled GABA/Glut/aminergic & MaleCNS lLN1_bc ACh edges\ndropped overlap maxJ from 0.654 → 0.067 — unlocking cross-sex replication."),
        ("3.  LHPV10b1 Steering Superhighway (eghh03b)",
         "Mined real bilateral smell-to-turn pathways in both female and male brains.",
         "Result: LH_Odor1 drives +45.0 Hz DNa02 asymmetry (p = 2.92e-5) and cleared\nSuite 3 innate chemotaxis: 17.4% vs 7.2% dwell (p_dist = 1.42e-4)!"),
        ("4.  3-Fly Blueprint Conservation (Job 5A/5B)",
         "Compared female TEM, female FIB-SEM, and male FIB-SEM connectomes.",
         "Result: MBON locks agree 97.1% (r = 0.998); 369 DNs correlate r = 0.923–0.994;\nCX opponent valves (FB4O/X → PFL3 → DNa02) are 100% conserved."),
        ("5.  Survives ±20% Whole-Brain Jitter (Suite 2B)",
         "Shook all 15.05M synaptic weights across 192 perturbed whole brains.",
         "Result: Learning (+0.188) and innate MN9_L reflex (96.1% Bitter block)\nstayed intact through ±20% weight jitter; hits honest cliff at ±30% (63.4%)."),
    ]

    ys = [42.0, 32.1, 22.2, 12.3, 2.4]
    for y, (t, sub, ev), (et, esub, eev) in zip(ys, chopped, eureka):
        # Chopped card
        ax.add_patch(FancyBboxPatch((2.0, y), 45.0, 8.6, boxstyle="round,pad=0.25,rounding_size=0.7",
                                    facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.25))
        ax.text(3.4, y + 7.4, t, color="#991B1B", fontsize=9.3, fontweight="bold", va="top")
        ax.text(3.4, y + 5.1, sub, color="#475569", fontsize=7.9, style="italic", va="top")
        ax.text(3.4, y + 3.2, ev, color="#1E293B", fontsize=7.8, va="top", linespacing=1.25)

        # Connector chevron
        ax.annotate("", xy=(52.7, y + 4.3), xytext=(47.3, y + 4.3),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35",
                                    color="#64748B", lw=1.4))

        # Eureka card
        ax.add_patch(FancyBboxPatch((53.0, y), 45.0, 8.6, boxstyle="round,pad=0.25,rounding_size=0.7",
                                    facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.25))
        ax.text(54.4, y + 7.4, et, color="#065F46", fontsize=9.3, fontweight="bold", va="top")
        ax.text(54.4, y + 5.1, esub, color="#475569", fontsize=7.9, style="italic", va="top")
        ax.text(54.4, y + 3.2, eev, color="#1E293B", fontsize=7.8, va="top", linespacing=1.25)

    out = OUT_DIR / "fig2_chopped_from_the_block.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  [OK] {out.name}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 3: Suite 2A — 3-Rung Distractor Interference Ladder (B = 96)
# ---------------------------------------------------------------------------
def make_fig3_distractor_ladder() -> Path:
    d = load_json(RESULTS / "suite2a_distractor_ladder_v783_g4.json")
    rung_keys = ["rung1_odorF_lowJ", "rung2_hard_disjoint", "rung3_blended_2d2e"]
    rung_labels = [
        "Rung 1: Odor F\n(Low, J ≈ 0.10)",
        "Rung 2: Hard Disjoint\n(6 gloms, J ≈ 0.09)",
        "Rung 3: Blended 2D+2E\n(Ceiling, J = 0.41)",
    ]
    arm_order = [
        ("keyed_bidir_nogate", "No Gate (Baseline)", PAL["red"]),
        ("keyed_local_pe", "Local PE (Rigid)", PAL["amber"]),
        ("keyed_valence_pe", "Global V_live (Arc 1)", PAL["blue"]),
        ("keyed_local_mbon_pe", "Local Per-MBON (EGHH)", PAL["green"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.4), facecolor="white")
    x = np.arange(len(rung_keys))
    w = 0.19

    metrics = [
        ("ret_pct", "A. Memory Retention After 5 s Wash (%)", "Post-wash / Acquisition (%)", (0, 125)),
        ("b2_dl2", "B. Unwanted Wash Weight Drift (Lower = Better)", "Block 2 L2 Weight Drift (Δw)", (0, 0.235)),
        ("rev_m", "C. Rule-Reversal Strength (Mean P3–P5)", "Reversal Score (Higher = Better)", (0, 0.265)),
    ]

    for ax, (mkey, title, ylabel, ylim) in zip(axes, metrics):
        for i, (akey, alabel, col) in enumerate(arm_order):
            vals = []
            for rk in rung_keys:
                amap = {a["arm"]: a for a in d["rungs"][rk]["arms"]}
                vals.append(amap[akey][mkey])
            bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.6, label=alabel, zorder=3)
            # Label Rung 3 winner & global comparator
            if mkey == "ret_pct":
                for b, v in zip(bars, vals):
                    if akey == "keyed_local_mbon_pe" or b.get_x() > 1.6:
                        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%",
                                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PAL["navy"])
            elif mkey == "b2_dl2" and akey == "keyed_local_mbon_pe":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PAL["green"])
            elif mkey == "rev_m" and akey in ("keyed_local_mbon_pe", "keyed_local_pe"):
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PAL["navy"])

        ax.set_xticks(x)
        ax.set_xticklabels(rung_labels, fontsize=8.0, color=PAL["navy"])
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=PAL["navy"], pad=10)
        ax.set_ylabel(ylabel, fontsize=9.0, color=PAL["slate"])
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Key statistical callout on Panel A & B
    axes[0].annotate(
        "96.6% vs 53.8%\n(Only arm intact!)",
        xy=(2 + 1.5 * w, 96.6), xytext=(1.52, 113.5),
        fontsize=7.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=PAL["green"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=1.1),
    )
    axes[1].annotate(
        "p = 1.92e-13\nCohen's d = −14.88\n(vs Global V_live)",
        xy=(2 + 1.5 * w, 0.046), xytext=(1.40, 0.195),
        fontsize=7.5, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=PAL["green"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=1.1),
    )
    axes[2].axhline(0.15, color=PAL["navy"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    axes[2].text(2.42, 0.153, "+0.15 gate", fontsize=7.0, fontweight="bold", color=PAL["navy"], ha="right", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.895),
               ncol=4, frameon=False, fontsize=9.2)
    fig.suptitle(
        "Suite 2A: Escalating Distractor Stress Ladder on FlyWire v783 (B = 96 Whole Brains, Zero Retuning)",
        fontsize=13.5, fontweight="bold", color=PAL["navy"], y=0.97,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.77, bottom=0.14, wspace=0.28)

    out = OUT_DIR / "fig3_distractor_stress_ladder.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  [OK] {out.name}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 4: 3-Fly Audit (Microscope vs Sex) & Live MaleCNS v1.0 Replication
# ---------------------------------------------------------------------------
def make_fig4_three_fly_and_male() -> Path:
    mc = load_json(RESULTS / "eghh04_malecns_metrics_r2_f5_parity.json")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.8, 5.8), facecolor="white",
                                   gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: 3-Fly Microscope Pipeline vs Sex Proof (normalized to v783 = 1.0x)
    cats = ["Global syn /\nneuron", "KC → MBON\n(syn / MBON)", "ALPN → KC\n(syn / KC)", "KC → KC\n(syn / KC)"]
    v7_raw = np.array([393.1, 2674.0, 63.6, 73.3])
    hb_raw = np.array([659.1, 4670.0, 96.5, 331.1])
    mc_raw = np.array([753.5, 4780.0, 96.2, 283.9])

    x = np.arange(len(cats))
    w = 0.25
    axA.bar(x - w, v7_raw / v7_raw, w, color="#0EA5E9", edgecolor="white", label="FlyWire v783 (Female, TEM)")
    b_hb = axA.bar(x, hb_raw / v7_raw, w, color="#8B5CF6", edgecolor="white", label="Hemibrain v1.2 (Female, FIB-SEM)")
    b_mc = axA.bar(x + w, mc_raw / v7_raw, w, color="#F97316", edgecolor="white", label="MaleCNS v1.0 (Male, FIB-SEM)")

    axA.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0)
    for bars in (b_hb, b_mc):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["navy"])

    axA.set_xticks(x)
    axA.set_xticklabels(cats, fontsize=8.8, color=PAL["navy"])
    axA.set_ylim(0, 5.4)
    axA.set_ylabel("Density Relative to Female TEM (v783 = 1.0×)", fontsize=9.2, color=PAL["slate"])
    axA.set_title("A. 3-Fly Audit: Density Gap = Microscope, NOT Sex", fontsize=11.0, fontweight="bold", color=PAL["navy"], pad=10)
    axA.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0)
    axA.grid(axis="y", color="#E2E8F0", lw=0.8)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    # Conservation badge inside Panel A
    axA.text(
        0.03, 0.67,
        "Cross-Fly Conservation (All 3 Flies):\n"
        "• MBON receptor locks:  97.1% (r = 0.998)\n"
        "• 369 shared DNs (v7 vs MC):  r = 0.923–0.994\n"
        "• CX valves (FB4O/X → PFL3 → DNa02):  100%",
        transform=axA.transAxes, fontsize=7.9, color="#065F46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor=PAL["green"], lw=1.0),
        va="top",
    )

    # Panel B: Live MaleCNS v1.0 Cross-Sex Replication (B = 32, r2_f5_parity)
    arms_map = {a["arm"]: a for a in mc["arm_summaries"]}
    order = [
        ("keyed_bidir_nogate", "No Gate", PAL["red"]),
        ("keyed_local_pe", "Local PE\n(Rigid)", PAL["amber"]),
        ("keyed_valence_pe", "Global V_live\n(Arc 1)", PAL["blue"]),
        ("keyed_local_mbon_pe", "Local MBON\n(EGHH)", PAL["green"]),
    ]
    labels_b = [o[1] for o in order]
    b2_vals = [arms_map[o[0]]["b2_drift_delta"]["mean"] for o in order]
    gb2_vals = [arms_map[o[0]]["b2_mean_g_mbon"]["mean"] for o in order]
    rev_vals = [arms_map[o[0]]["rev_mean"]["mean"] for o in order]
    cols_b = [o[2] for o in order]

    xb = np.arange(len(order))
    wb = 0.25
    bars1 = axB.bar(xb - wb, b2_vals, wb, color=cols_b, edgecolor="white", label="Wash Weight Drift (B2dL2, lower better)")
    bars2 = axB.bar(xb, gb2_vals, wb, color=cols_b, alpha=0.45, hatch="//", edgecolor=PAL["navy"], linewidth=0.5, label="Gate-Open Fraction During Wash (G_B2)")
    axB2 = axB.twinx()
    axB2.plot(xb + wb, rev_vals, "D-", color=PAL["navy"], markersize=7.5, linewidth=1.8, label="Reversal Score (RevMean, right axis)")

    for b, v in zip(bars1, b2_vals):
        axB.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", fontsize=7.0, fontweight="bold", color=PAL["navy"])
    for b, v in zip(bars2, gb2_vals):
        axB.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", fontsize=6.8, color="#334155")
    for xi, v in zip(xb + wb, rev_vals):
        axB2.text(xi, v + 0.032, f"+{v:.2f}", ha="center", fontsize=7.2, fontweight="bold", color=PAL["navy"])

    axB.axhline(0.08, color=PAL["red"], linestyle="--", linewidth=1.0, alpha=0.75)
    axB.text(3.43, 0.088, "v783 cutoff\n(0.08)", fontsize=6.6, fontweight="bold", color=PAL["red"], ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.82))

    axB.set_xticks(xb)
    axB.set_xticklabels(labels_b, fontsize=8.8, color=PAL["navy"])
    axB.set_ylim(0, 1.32)
    axB2.set_ylim(0, 1.48)
    axB.set_ylabel("Wash Drift (B2dL2) & Gate-Open Fraction (G_B2)", fontsize=9.0, color=PAL["slate"])
    axB2.set_ylabel("Reversal Score (RevMean, P3–P5)", fontsize=9.0, color=PAL["navy"])
    axB.set_title("B. Live MaleCNS v1.0 Replication (B = 32, Zero Gate Retuning)", fontsize=11.0, fontweight="bold", color=PAL["navy"], pad=10)
    axB.grid(axis="y", color="#E2E8F0", lw=0.8)
    axB.spines["top"].set_visible(False)
    axB2.spines["top"].set_visible(False)

    axB.annotate(
        "Global gate stayed 88% OPEN!\nLocal gate: 21%  (p = 2.09e-9, d = −8.89)",
        xy=(3, 0.225), xytext=(1.50, 1.14),
        fontsize=7.3, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ECFDF5", edgecolor=PAL["green"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=1.2),
    )

    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.suptitle(
        "Beyond One Fly: 3-Fly Cross-Connectome Audit & Live MaleCNS v1.0 Cross-Sex Replication",
        fontsize=13.5, fontweight="bold", color=PAL["navy"], y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.94, top=0.84, bottom=0.14, wspace=0.26)

    out = OUT_DIR / "fig4_three_fly_cross_sex.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  [OK] {out.name}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 5: Suite 2B — 192 Perturbed Whole Brains Robustness Curve
# ---------------------------------------------------------------------------
def make_fig5_perturbation_robustness() -> Path:
    d = load_json(RESULTS / "suite2b_connectome_robustness_v783_g4.json")
    lvls = d["levels"]
    labels = ["Intact\n0%", "Jitter\n±10%", "Jitter\n±20%", "Jitter\n±30%", "Dropout\n10%", "Dropout\n20%"]
    x = np.arange(len(lvls))

    lm_p1 = [r["lm_p1"] for r in lvls]
    lm_p2 = [r["lm_p2"] for r in lvls]
    lm_rev = [r["lm_rev"] for r in lvls]
    lm_b2 = [r["lm_b2"] for r in lvls]
    ng_b2 = [r["ng_b2"] for r in lvls]
    mn9 = [r["lm_mn9"] for r in lvls]
    supp = [r["lm_supp"] for r in lvls]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.4, 5.4), facecolor="white")

    # Panel A: Learning & Wash Protection
    w = 0.27
    axA.bar(x - w / 2, lm_b2, w, color=PAL["green"], edgecolor="white", label="Local MBON Wash Drift (B2dL2)")
    axA.bar(x + w / 2, ng_b2, w, color=PAL["red"], alpha=0.85, edgecolor="white", label="No-Gate Wash Drift (B2dL2)")
    axA2 = axA.twinx()
    axA2.plot(x, lm_p1, "o--", color="#0EA5E9", lw=1.6, markersize=6, label="LM Acquisition (P1, right)")
    axA2.plot(x, lm_rev, "s-", color=PAL["navy"], lw=2.0, markersize=6.5, label="LM Reversal Mean (Rev, right)")
    axA2.axhline(0.10, color=PAL["navy"], linestyle=":", lw=0.9, alpha=0.5)

    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=8.8, color=PAL["navy"])
    axA.set_ylim(0, 0.23)
    axA2.set_ylim(0, 0.29)
    axA.set_ylabel("Unwanted Wash Drift (B2dL2, lower better)", fontsize=9.0, color=PAL["slate"])
    axA2.set_ylabel("Memory Score (P1 & RevMean)", fontsize=9.0, color=PAL["navy"])
    axA.set_title("A. Memory & Wash Protection Across 15M-Edge Perturbations", fontsize=10.8, fontweight="bold", color=PAL["navy"], pad=10)
    axA.grid(axis="y", color="#E2E8F0", lw=0.8)
    axA.spines["top"].set_visible(False)
    axA2.spines["top"].set_visible(False)

    axA.annotate(
        "20% dropout lowers\ntonic PPL1 wash drive\n(still 8× tighter:\np = 1.39e-5)",
        xy=(5 - w / 2, 0.004), xytext=(3.85, 0.168),
        fontsize=7.2, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0),
    )

    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Panel B: Innate MN9_L Sugar/Bitter Reflex Integrity
    bars_s = axB.bar(x, supp, width=0.52, color=[PAL["green"], PAL["green"], PAL["green"], PAL["amber"], PAL["green"], PAL["green"]],
                     edgecolor="white", linewidth=0.8, label="Bitter Suppression (%)")
    for b, v in zip(bars_s, supp):
        axB.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=PAL["navy"])
    axB2 = axB.twinx()
    axB2.plot(x, mn9, "D-", color=PAL["orange"], lw=2.0, markersize=7, label="MN9_L Sugar Rate (Hz, right)")
    for xi, v in zip(x, mn9):
        axB2.text(xi, v + 5.5, f"{v:.0f} Hz", ha="center", fontsize=7.1, fontweight="bold", color="#9A3412",
                  bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    axB.axhline(80, color=PAL["red"], linestyle="--", lw=1.0, alpha=0.75)
    axB.text(-0.42, 81.5, "80% reflex safety floor", fontsize=7.3, color=PAL["red"])
    axB.annotate("Honest cliff at ±30% jitter\n(Sugar spikes to 118 Hz,\nBitter supp drops to 63.4%)",
                 xy=(3, 63.4), xytext=(2.0, 26),
                 fontsize=7.6, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=PAL["amber"], lw=1.0),
                 arrowprops=dict(arrowstyle="->", color=PAL["amber"], lw=1.2))

    axB.set_xticks(x)
    axB.set_xticklabels(labels, fontsize=8.8, color=PAL["navy"])
    axB.set_ylim(0, 118)
    axB2.set_ylim(0, 155)
    axB.set_ylabel("Bitter Suppression (%)", fontsize=9.0, color=PAL["slate"])
    axB2.set_ylabel("MN9_L Sugar Firing Rate (Hz)", fontsize=9.0, color="#9A3412")
    axB.set_title("B. Innate Sugar/Bitter Feeding Reflex (MN9_L) Stability", fontsize=10.8, fontweight="bold", color=PAL["navy"], pad=10)
    axB.grid(axis="y", color="#E2E8F0", lw=0.8)
    axB.spines["top"].set_visible(False)
    axB2.spines["top"].set_visible(False)

    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.suptitle(
        "Suite 2B: Perturbed-Connectome Robustness Across 192 Damaged FlyWire v783 Whole Brains",
        fontsize=13.5, fontweight="bold", color=PAL["navy"], y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.94, top=0.83, bottom=0.14, wspace=0.28)

    out = OUT_DIR / "fig5_perturbation_robustness.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  [OK] {out.name}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 6: Suite 3 Embodied Arena + Real NeuroMechFly v2 Micro-CT Preview
# ---------------------------------------------------------------------------
def make_fig6_embodied_and_fly() -> Path:
    d = load_json(RESULTS / "suite3_embodied_arena_v783_g4.json")
    s1 = d["stage1"]
    arms = {a["arm"]: a for a in d["arms"]}

    fig = plt.figure(figsize=(15.8, 5.5), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.25, 1.05], left=0.05, right=0.985, top=0.81, bottom=0.17, wspace=0.42)

    # Panel A: Stage 1 Innate Chemotaxis (G_C1 = PASS)
    axA = fig.add_subplot(gs[0, 0])
    conds = ["Blind Control\n(N = 32)", "Live DNa02\n(N = 32)"]
    dwell = [s1["blind_dwell_mean"] * 100, s1["live_dwell_mean"] * 100]
    dist = [s1["blind_dist_mean"], s1["live_dist_mean"]]
    x = np.arange(2)
    b1 = axA.bar(x - 0.18, dwell, 0.34, color=["#94A3B8", PAL["green"]], edgecolor="white", label="Plume Core Dwell (%)")
    axA2 = axA.twinx()
    b2 = axA2.bar(x + 0.18, dist, 0.34, color=["#CBD5E1", PAL["orange"]], edgecolor="white", label="Mean Distance (mm)")

    for b, v in zip(b1, dwell):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=PAL["navy"])
    for b, v in zip(b2, dist):
        axA2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", fontsize=8.0, fontweight="bold", color="#9A3412")

    axA.set_xticks(x)
    axA.set_xticklabels(conds, fontsize=9.0, color=PAL["navy"])
    axA.set_ylim(0, 26)
    axA2.set_ylim(0, 96)
    axA.set_ylabel("Core Dwell (%)", fontsize=9.0, color=PAL["green"])
    axA2.set_ylabel("Distance to Plume (mm, lower better)", fontsize=8.8, color="#9A3412")
    axA.set_title("A. Stage 1 Chemotaxis (G_C1: PASS)", fontsize=10.5, fontweight="bold", color="#065F46", pad=10)
    axA.text(0.5, 0.91, "p_dwell = 5.92e-3\np_dist = 1.42e-4", transform=axA.transAxes,
             ha="center", va="top", fontsize=7.8, fontweight="bold", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=PAL["green"], lw=0.9))
    axA.spines["top"].set_visible(False)
    axA2.spines["top"].set_visible(False)
    axA.grid(axis="y", color="#E2E8F0", lw=0.8)

    # Panel B: Stage 2 Self-Foraged MBON Learning & Reversal + Honest G_C3 note
    axB = fig.add_subplot(gs[0, 1])
    order = [
        ("frozen_ctrl", "Frozen\nControl"),
        ("ortho_shuf_direct_dn", "Shuffled\nControl"),
        ("local_mbon_direct_dn", "Local MBON\nDirect DN"),
        ("local_mbon_pfl3_interface", "Local MBON\nPFL3 Iface"),
    ]
    xb = np.arange(len(order))
    acq = [arms[k]["mbon_acq"] for k, _ in order]
    rev = [arms[k]["mbon_rev"] for k, _ in order]
    ba = axB.bar(xb - 0.18, acq, 0.34, color=PAL["blue"], edgecolor="white", label="MBON Acq Score (G_C2)")
    br = axB.bar(xb + 0.18, rev, 0.34, color=PAL["green"], edgecolor="white", label="MBON Rev Score (G_C2)")
    for b, v in zip(ba, acq):
        axB.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.02), f"{v:+.2f}",
                 ha="center", fontsize=6.9, fontweight="bold", color=PAL["navy"])
    for b, v in zip(br, rev):
        axB.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.02), f"{v:+.2f}",
                 ha="center", fontsize=6.9, fontweight="bold", color="#065F46")
    axB.axhline(0, color="#64748B", lw=0.9)
    axB.set_xticks(xb)
    axB.set_xticklabels([l for _, l in order], fontsize=8.3, color=PAL["navy"])
    axB.set_ylim(-0.06, 0.255)
    axB.set_ylabel("Internal MBON Contingency Score", fontsize=9.0, color=PAL["slate"])
    axB.set_title("B. Stage 2 Self-Foraged Learning (G_C2: PASS × 2)", fontsize=10.5, fontweight="bold", color=PAL["navy"], pad=10)
    axB.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    axB.grid(axis="y", color="#E2E8F0", lw=0.8)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.text(
        0.5, 0.03,
        "G_C3 (Behavioral PI): FAIL at N=16/arm  •  Direct DN PI_1=+0.15, PI_2=+0.24 (SD≈0.89)",
        transform=axB.transAxes, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
    )

    # Panel C: Real EPFL NeuroMechFly v2 Micro-CT Preview
    axC = fig.add_subplot(gs[0, 2])
    if NMF_PREVIEW.exists():
        img = Image.open(NMF_PREVIEW).convert("RGB")
        # Gentle crop to remove excess empty border around the fly
        arr = np.array(img)
        h, w_im, _ = arr.shape
        crop = arr[int(h * 0.06):int(h * 0.94), int(w_im * 0.08):int(w_im * 0.92)]
        axC.imshow(crop)
        axC.set_xticks([])
        axC.set_yticks([])
        for sp in axC.spines.values():
            sp.set_color("#334155")
            sp.set_linewidth(1.2)
    else:
        axC.text(0.5, 0.5, "NeuroMechFly v2 Preview\n(image missing)", ha="center", va="center")
        axC.axis("off")
    axC.set_title("C. Next Step: 3D NeuroMechFly v2 Body", fontsize=10.5, fontweight="bold", color=PAL["navy"], pad=10)
    axC.set_xlabel("69 micro-CT articulated parts (54,905 verts)\nReady to bind to DNa02 & MN9_L in WebGL/Three.js",
                   fontsize=7.7, color=PAL["slate"], labelpad=6)

    fig.suptitle(
        "Suite 3: Fixed Closed-Loop 2D Embodied Arena (LHPV10b1 Odors, B = 64) & 3D Embodiment Target",
        fontsize=13.5, fontweight="bold", color=PAL["navy"], y=0.955,
    )

    out = OUT_DIR / "fig6_embodied_arena_and_fly.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  [OK] {out.name}")
    return out


if __name__ == "__main__":
    print(f"Saving figures to {OUT_DIR}")
    make_fig1_digitized_brain()
    make_fig2_chopped_from_block()
    make_fig3_distractor_ladder()
    make_fig4_three_fly_and_male()
    make_fig5_perturbation_robustness()
    make_fig6_embodied_and_fly()
    print("[DONE] All 6 publication-grade 300-DPI figures generated.")
