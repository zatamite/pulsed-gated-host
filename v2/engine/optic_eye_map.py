"""Volume 2 V2.2: 2D Bilateral MaleCNS v1.0 Retinotopic Eye Map (L1/L2/L3) & Lamina Filters.

Projects L1 (ON, Glut), L2 (OFF-fast, ACh), and L3 (OFF-slow, ACh) on both L and R eyes
into normalized 2D coordinates (u, v) in [-1, +1]^2 using Job 42's verified horizontal
preferred axis (pd_unit_L / pd_unit_R) and its orthogonal elevation axis.
Propagates missing L3_L assignedOlHex1/2 coordinates from outgoing target hex coords
(zero edits to frozen malecns_loader.py or source connectomes).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def build_malecns_2d_eye_map(
    raw: dict[str, Any],
    pd_unit_L: tuple[float, float] = (-0.5688, 0.8225),
    pd_unit_R: tuple[float, float] = (-0.5612, 0.8277),
) -> dict[str, Any]:
    """Return dict with keys l1_L/R, l2_L/R, l3_L/R -> (idx, u, v) + meta."""
    ann_sub = raw["ann_sub"]
    wt = raw["wt_df"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])

    h1 = ann_sub["assignedOlHex1"].to_numpy(dtype=np.float64)
    h2 = ann_sub["assignedOlHex2"].to_numpy(dtype=np.float64)
    idxs = ann_sub["idx"].to_numpy(dtype=np.int64)
    has_hex = np.isfinite(h1) & np.isfinite(h2)

    hex1_arr = np.full(n, np.nan, dtype=np.float64)
    hex2_arr = np.full(n, np.nan, dtype=np.float64)
    hex1_arr[idxs[has_hex]] = h1[has_hex]
    hex2_arr[idxs[has_hex]] = h2[has_hex]

    node_type = raw["node_type"]
    node_side = raw["node_side"]

    # Propagate missing hex coords for any L1/L2/L3 cells lacking assignedOlHex1/2
    miss_lam = np.where(
        np.isin(node_type, ["L1", "L2", "L3"]) & (~np.isfinite(hex1_arr) | ~np.isfinite(hex2_arr))
    )[0]
    raw_missing = int(len(miss_lam))
    recovered = 0
    if raw_missing > 0:
        miss_bids = raw["active"][miss_lam]
        b_pre = wt["body_pre"].to_numpy(dtype=np.int64)
        b_post = wt["body_post"].to_numpy(dtype=np.int64)
        w_raw = wt["weight"].to_numpy(dtype=np.float64)
        m_pre = np.isin(b_pre, miss_bids)
        acc_w: dict[int, float] = {}
        acc_h1: dict[int, float] = {}
        acc_h2: dict[int, float] = {}
        for bp, bt, ww in zip(b_pre[m_pre], b_post[m_pre], w_raw[m_pre]):
            pi = id_to_idx[int(bp)]
            ti = id_to_idx[int(bt)]
            if np.isfinite(hex1_arr[ti]) and np.isfinite(hex2_arr[ti]) and ww > 0.0:
                acc_w[pi] = acc_w.get(pi, 0.0) + ww
                acc_h1[pi] = acc_h1.get(pi, 0.0) + ww * hex1_arr[ti]
                acc_h2[pi] = acc_h2.get(pi, 0.0) + ww * hex2_arr[ti]
        for pi in miss_lam:
            pi_i = int(pi)
            if acc_w.get(pi_i, 0.0) > 0.0:
                hex1_arr[pi_i] = acc_h1[pi_i] / acc_w[pi_i]
                hex2_arr[pi_i] = acc_h2[pi_i] / acc_w[pi_i]
                recovered += 1

    def _project_2d(cell_type: str, side: str, pd_u: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cidx = np.where((node_type == cell_type) & (node_side == side))[0]
        ok = np.isfinite(hex1_arr[cidx]) & np.isfinite(hex2_arr[cidx])
        cidx = cidx[ok]
        # Orthogonal unit vector for vertical elevation axis v
        pd_v = (-pd_u[1], pd_u[0])
        pu = hex1_arr[cidx] * pd_u[0] + hex2_arr[cidx] * pd_u[1]
        pv = hex1_arr[cidx] * pd_v[0] + hex2_arr[cidx] * pd_v[1]
        ulo, uhi = float(np.percentile(pu, 1)), float(np.percentile(pu, 99))
        vlo, vhi = float(np.percentile(pv, 1)), float(np.percentile(pv, 99))
        u = np.clip(2.0 * (pu - ulo) / max(uhi - ulo, 1e-6) - 1.0, -1.0, 1.0).astype(np.float32)
        v = np.clip(2.0 * (pv - vlo) / max(vhi - vlo, 1e-6) - 1.0, -1.0, 1.0).astype(np.float32)
        return cidx.astype(np.int64), u, v

    out: dict[str, Any] = {}
    meta: dict[str, Any] = {"raw_missing_lamina": raw_missing, "recovered_via_outputs": recovered}
    for ct in ("L1", "L2", "L3"):
        for sd, pd_u in (("L", pd_unit_L), ("R", pd_unit_R)):
            key = f"{ct.lower()}_{sd}"
            tup = _project_2d(ct, sd, pd_u)
            out[key] = tup
            meta[f"{key}_n"] = int(len(tup[0]))
    out["meta"] = meta
    return out


class LaminaL1ONFilter:
    """LEGACY V2.2 filter (inverted polarity; kept intact for exp_v2_04/04b/05 reproducibility)."""

    def __init__(self, n: int, frame_ms: float = 5.0, tau_adapt_ms: float = 120.0, sustained: float = 0.35) -> None:
        self.alpha = 1.0 - math.exp(-frame_ms / max(1.0, tau_adapt_ms))
        self.sustained = float(sustained)
        self.base = np.ones(n, dtype=np.float32)

    def step(self, dark: np.ndarray) -> np.ndarray:
        light = np.clip(1.0 - dark, 0.0, 1.0).astype(np.float32)
        trans = np.maximum(0.0, light - self.base)
        self.base += self.alpha * (light - self.base)
        return np.clip(self.sustained * light + (1.0 - self.sustained) * 1.5 * trans, 0.0, 1.5).astype(np.float32)


class LaminaL1TrueBioFilter:
    """True in-vivo Drosophila L1 (100% Glu) polarity via R1-R6 histamine:

    L1 hyperpolarizes to LIGHT (dark=0 -> 0.0 above rest) and depolarizes to DARK
    (fast dark-onset transient + mild sustained dark), so its glutamatergic output
    inhibits Mi1/Tm3 ON-pathway cells during darkness and disinhibits them on light.
    """

    def __init__(self, n: int, frame_ms: float = 2.0, tau_adapt_ms: float = 80.0, sustained: float = 0.25) -> None:
        self.alpha = 1.0 - math.exp(-frame_ms / max(1.0, tau_adapt_ms))
        self.sustained = float(sustained)
        self.base = np.zeros(n, dtype=np.float32)

    def step(self, dark: np.ndarray) -> np.ndarray:
        d = np.clip(dark, 0.0, 1.0).astype(np.float32)
        trans = np.maximum(0.0, d - self.base)
        self.base += self.alpha * (d - self.base)
        return np.clip(self.sustained * d + (1.0 - self.sustained) * trans, 0.0, 1.5).astype(np.float32)


class LaminaL2OFFFastFilter:
    """Canonical non-spiking fast OFF-channel (L2, ACh): high-pass dark-onset transient."""

    def __init__(self, n: int, frame_ms: float = 5.0, tau_adapt_ms: float = 60.0) -> None:
        self.alpha = 1.0 - math.exp(-frame_ms / max(1.0, tau_adapt_ms))
        self.base = np.zeros(n, dtype=np.float32)

    def step(self, dark: np.ndarray) -> np.ndarray:
        d = np.clip(dark, 0.0, 1.0).astype(np.float32)
        hp = np.maximum(0.0, d - self.base)
        self.base += self.alpha * (d - self.base)
        return np.clip(hp, 0.0, 1.5).astype(np.float32)


class LaminaL3OFFSlowFilter:
    """Canonical non-spiking slow OFF-channel (L3, ACh): sustained low-pass darkness."""

    def __init__(self, n: int, frame_ms: float = 5.0, tau_ms: float = 60.0) -> None:
        self.alpha = 1.0 - math.exp(-frame_ms / max(1.0, tau_ms))
        self.state = np.zeros(n, dtype=np.float32)

    def step(self, dark: np.ndarray) -> np.ndarray:
        d = np.clip(dark, 0.0, 1.0).astype(np.float32)
        self.state += self.alpha * (d - self.state)
        return np.clip(self.state, 0.0, 1.5).astype(np.float32)
