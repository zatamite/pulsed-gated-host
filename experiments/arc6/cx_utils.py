"""Shared Central Complex (CX) utilities for Arc 6 experiments.

Provides:
- Loading and index/root_id validation of Mac Job 33's unsupervised CX ring atlas
  against local FlyWire v783 Completeness_783.csv.
- Circular statistics: population vector decoding, circular difference, mean/R,
  sinusoidal least-squares fitting with permutation p-values.
- Welch t-test helper that handles zero-variance cases honestly.
- Finite JSON saver.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_FLYWIRE = REPO_ROOT / "data" / "flywire"
RESULTS_ARC6 = REPO_ROOT / "results" / "arc6"
RING_ATLAS_PATH = RESULTS_ARC6 / "audit_arc6_cx_ring_topology_mac.json"


def load_completeness_map(completeness_csv: Path | None = None) -> tuple[np.ndarray, dict[int, int]]:
    """Return completeness root_id array and root_id -> idx map matching src/connectome.py."""
    path = completeness_csv or (DATA_FLYWIRE / "Completeness_783.csv")
    df = pd.read_csv(path, index_col=0)
    ids = df.index.to_numpy(dtype=np.int64)
    id_to_idx = {int(rid): i for i, rid in enumerate(ids)}
    return ids, id_to_idx


def load_cx_ring_atlas(path: Path | None = None) -> dict[str, Any]:
    """Load Mac Job 33's unsupervised CX ring-phase atlas JSON."""
    p = path or RING_ATLAS_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Missing CX ring atlas: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def validate_cell_records(
    records: list[dict[str, Any]],
    id_to_idx: dict[int, int],
    label: str,
) -> list[dict[str, Any]]:
    """Verify every cell record's root_id matches Completeness_783 idx."""
    validated: list[dict[str, Any]] = []
    for rec in records:
        rid = int(rec.get("root_id", rec.get("id", -1)))
        if rid not in id_to_idx:
            raise KeyError(f"[{label}] root_id {rid} missing from Completeness_783.csv")
        true_idx = id_to_idx[rid]
        if "idx" in rec and int(rec["idx"]) != true_idx:
            raise ValueError(f"[{label}] root_id {rid} idx mismatch: atlas={rec['idx']} vs csv={true_idx}")
        out = dict(rec)
        out["idx"] = true_idx
        out["root_id"] = rid
        validated.append(out)
    return validated


def wrap_pi(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to (-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def circular_diff(a_rad: np.ndarray | float, b_rad: np.ndarray | float) -> np.ndarray | float:
    """Signed circular difference a - b wrapped to (-pi, pi]."""
    return wrap_pi(a_rad - b_rad)


def circular_mean_and_r(angles_rad: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    """Return (mean_angle_rad, rayleigh_R) for angles [K] with optional nonnegative weights."""
    ang = np.asarray(angles_rad, dtype=np.float64)
    if weights is None:
        w = np.ones_like(ang, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 0.0, None)
    denom = float(w.sum())
    if denom <= 0.0:
        return float("nan"), 0.0
    c = float(np.sum(w * np.cos(ang)))
    s = float(np.sum(w * np.sin(ang)))
    r = math.hypot(c, s) / denom
    mean_ang = math.atan2(s, c)
    return mean_ang, r


def decode_population_heading(
    rates_nb: np.ndarray,
    theta_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized population-vector decode over [K, B] rates and [K] cell phases.

    Returns (theta_hat [B], rayleigh_R [B]). Lanes with zero total activity get
    theta_hat = nan and R = 0.0.
    """
    r = np.clip(np.asarray(rates_nb, dtype=np.float64), 0.0, None)
    th = np.asarray(theta_rad, dtype=np.float64)[:, None]
    denom = np.sum(r, axis=0)
    c = np.sum(r * np.cos(th), axis=0)
    s = np.sum(r * np.sin(th), axis=0)
    valid = denom > 0.0
    theta_hat = np.full(r.shape[1], np.nan, dtype=np.float64)
    rayleigh = np.zeros(r.shape[1], dtype=np.float64)
    theta_hat[valid] = np.arctan2(s[valid], c[valid])
    rayleigh[valid] = np.hypot(c[valid], s[valid]) / denom[valid]
    return theta_hat, rayleigh


def von_mises_rates(
    cell_theta_rad: np.ndarray,
    center_rad: float,
    peak_hz: float,
    kappa: float = 2.5,
    base_hz: float = 0.0,
) -> np.ndarray:
    """Normalized von Mises bump profile scaled to peak_hz above base_hz."""
    d = np.asarray(cell_theta_rad, dtype=np.float64) - float(center_rad)
    raw = np.exp(float(kappa) * (np.cos(d) - 1.0))
    return float(base_hz) + float(peak_hz) * raw


def fit_sinusoid(
    angles_rad: np.ndarray,
    y: np.ndarray,
    goal_rad: float = 0.0,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Fit y(theta) = c + a*sin(goal - theta) + b*cos(goal - theta) and pure sin term.

    Reports R^2 for both free-phase sinusoid (a*sin + b*cos + c) and zero-phase
    pure sine (A*sin(goal - theta) + c), phase offset, amplitude, and permutation p.
    """
    ang = np.asarray(angles_rad, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    rel = wrap_pi(float(goal_rad) - ang)
    n = len(yv)
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    if ss_tot <= 1e-18 or n < 4:
        return {
            "n": float(n),
            "r2_free": 0.0,
            "r2_pure_sin": 0.0,
            "sin_amp": 0.0,
            "cos_amp": 0.0,
            "offset": float(np.mean(yv)) if n else 0.0,
            "free_amp": 0.0,
            "phase_shift_deg": 0.0,
            "perm_p_free": 1.0,
            "perm_p_pure_sin": 1.0,
        }

    # Free-phase: c + a*sin(rel) + b*cos(rel)
    X_free = np.column_stack([np.ones(n), np.sin(rel), np.cos(rel)])
    beta_f, *_ = np.linalg.lstsq(X_free, yv, rcond=None)
    pred_f = X_free @ beta_f
    r2_free = max(0.0, 1.0 - float(np.sum((yv - pred_f) ** 2)) / ss_tot)

    # Pure sine: c + A*sin(rel)
    X_sin = np.column_stack([np.ones(n), np.sin(rel)])
    beta_s, *_ = np.linalg.lstsq(X_sin, yv, rcond=None)
    pred_s = X_sin @ beta_s
    r2_sin = max(0.0, 1.0 - float(np.sum((yv - pred_s) ** 2)) / ss_tot)

    rng = np.random.default_rng(seed)
    c_free = 0
    c_sin = 0
    for _ in range(n_perm):
        yp = rng.permutation(yv)
        pf = X_free @ np.linalg.lstsq(X_free, yp, rcond=None)[0]
        r2f_p = 1.0 - float(np.sum((yp - pf) ** 2)) / ss_tot
        if r2f_p >= r2_free:
            c_free += 1
        ps = X_sin @ np.linalg.lstsq(X_sin, yp, rcond=None)[0]
        r2s_p = 1.0 - float(np.sum((yp - ps) ** 2)) / ss_tot
        if r2s_p >= r2_sin:
            c_sin += 1

    amp_free = math.hypot(float(beta_f[1]), float(beta_f[2]))
    phase_deg = math.degrees(math.atan2(float(beta_f[2]), float(beta_f[1])))
    return {
        "n": float(n),
        "r2_free": r2_free,
        "r2_pure_sin": r2_sin,
        "sin_amp": float(beta_s[1]),
        "free_sin_coef": float(beta_f[1]),
        "free_cos_coef": float(beta_f[2]),
        "offset": float(beta_f[0]),
        "free_amp": amp_free,
        "phase_shift_deg": phase_deg,
        "perm_p_free": float((c_free + 1) / (n_perm + 1)),
        "perm_p_pure_sin": float((c_sin + 1) / (n_perm + 1)),
    }


def welch_or_exact(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Welch t-test that handles zero-variance groups honestly via Mann-Whitney fallback."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    ma, mb = float(np.mean(xa)), float(np.mean(xb))
    sa = float(np.std(xa, ddof=1)) if len(xa) > 1 else 0.0
    sb = float(np.std(xb, ddof=1)) if len(xb) > 1 else 0.0
    diff = ma - mb
    if sa == 0.0 and sb == 0.0:
        if abs(diff) <= 1e-12:
            return {"mean_a": ma, "mean_b": mb, "sd_a": sa, "sd_b": sb, "diff": diff, "p": 1.0, "d": 0.0, "test": "identical_zero_var"}
        # Exact non-parametric separation
        u_res = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        return {"mean_a": ma, "mean_b": mb, "sd_a": sa, "sd_b": sb, "diff": diff, "p": float(u_res.pvalue), "d": float("inf") if diff > 0 else float("-inf"), "test": "mannwhitney_zero_var"}
    t_res = stats.ttest_ind(xa, xb, equal_var=False)
    pooled = math.sqrt(0.5 * (sa * sa + sb * sb))
    d = diff / pooled if pooled > 1e-12 else 0.0
    return {
        "mean_a": ma,
        "mean_b": mb,
        "sd_a": sa,
        "sd_b": sb,
        "diff": diff,
        "p": float(t_res.pvalue),
        "d": d,
        "test": "welch_t",
    }


def _sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_finite(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json_finite(data: dict[str, Any], path: Path) -> None:
    """Save JSON with strict finite check (converts non-finite floats to null)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_finite(data)
    text = json.dumps(clean, indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
