"""Arc 3A Phase 3 Local RTX 5070 Ti Runner (Suites A, B, and C).

Runs ALL 3 Phase 3 suites locally using ALREADY-CACHED connectomes:
  - data/flywire/     (FlyWire v783, 138,639 neurons)
  - data/malecns_v1/  (MaleCNS v1.0 r2_floor5, min_weight=5.0)
ZERO downloads, ZERO Colab credits, ZERO backpropagation (@torch.no_grad()),
ZERO readout bridge (steer_mbon = 0.0 in Suite B), ZERO direct FC2 Poisson in A2 & B.

Two verified fixes vs the initial Colab draft:
  1. MaleCNS EPG column mapping: uses verified Mac 12A EB glomeruli pack rotated +4 mod 8
     (46/46 real EPG neurons, balanced [6,6,5,7,4,7,5,6], phase-aligned to fc2ab_mc_cols
     and PFL3_L/R — avoiding _derive_epg_pfl3_cols_malecns's 8 unassigned neurons and empty
     PFL3_R cols 2 & 7).
  2. Suite B (G_A3_4 pure zero-bridge 2D arena): drives hDelta_HCG (140 Hz) + hDeltaJ (20 Hz)
     CO-ALIGNED with the fly's own current heading theta (EPG(theta) & hDelta(theta), 0° offset)
     instead of a fixed 90° North wall angle that slammed flies into y=+85. Adds Clone-0/Clone-1
     counterbalancing, baseline calibration at the exact active operating point, Stage 1 Forage
     (6 s) -> MBON Probe 1 (0.5 s/odor) -> Clean Choice Test 1 (6 s, us_on=False) -> Stage 2
     Reversal Forage (6 s) -> MBON Probe 2 (0.5 s/odor) -> Clean Choice Test 2 (6 s, us_on=False).

Usage:
    python -u experiments/arc3/run_phase3_rtx.py --suites A,B,C
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats as sp_stats
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_arc3_colab_notebook as nb_builder

FW_DIR = REPO_ROOT / "data" / "flywire"
MC_DIR = REPO_ROOT / "data" / "malecns_v1"
OUT_DIR = REPO_ROOT / "results" / "arc3" / "phase3_rtx"

MC_ANN_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
MC_NT_FILE = "body-neurotransmitters-male-cns-v1.0.feather"
MC_WT_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"

DEVICE = torch.device("cuda")

SUGAR_GRN_R_RIDS = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
BITTER_GRN_RIDS = [
    720575940621778381, 720575940602353632, 720575940617094208, 720575940619197093,
    720575940626287336, 720575940618600651, 720575940627692048, 720575940630195909,
    720575940646212996, 720575940610483162, 720575940645743412, 720575940627578156,
    720575940622298631, 720575940621008895, 720575940629146711, 720575940610259370,
    720575940610481370, 720575940619028208, 720575940614281266, 720575940613061118,
    720575940604027168,
]
FWD_DN_V783 = [124296, 97095, 60956, 85349, 5648, 84651]


def _tqdm(it, desc: str, leave: bool = True):
    return tqdm(it, desc=desc, leave=leave, file=sys.stdout, mininterval=5.0, dynamic_ncols=False)


# === ZERO-BACKPROP ENGINE (@torch.no_grad() EVERYWHERE) ===
def _scipy_csr_to_torch_csr(mat_csr: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    mat = mat_csr.astype(np.float32)
    mat.sort_indices()
    crow = torch.from_numpy(mat.indptr.astype(np.int64)).to(device)
    col = torch.from_numpy(mat.indices.astype(np.int64)).to(device)
    val = torch.from_numpy(mat.data.astype(np.float32)).to(device)
    return torch.sparse_csr_tensor(
        crow, col, val, size=mat.shape, dtype=torch.float32, device=device, check_invariants=False
    )


def _build_csr_from_arrays(
    pre: np.ndarray, post: np.ndarray, cnt: np.ndarray, w_syn: float, n: int,
    keep_mask: np.ndarray | None = None, device: torch.device = DEVICE,
) -> torch.Tensor:
    if keep_mask is not None:
        pre, post, cnt = pre[keep_mask], post[keep_mask], cnt[keep_mask]
    mat = sp.coo_matrix(
        (cnt.astype(np.float32) * float(w_syn), (post, pre)), shape=(n, n), dtype=np.float32
    ).tocsr()
    mat.sum_duplicates()
    mat.sort_indices()
    mat.eliminate_zeros()
    return _scipy_csr_to_torch_csr(mat, device)


def _cos_bump(col: int, center_deg: float, peak_hz: float, base_hz: float = 2.0) -> float:
    if peak_hz <= 0.0:
        return 0.0
    rad = math.radians(col * 45.0 - center_deg)
    return float(base_hz + (peak_hz - base_hz) * ((0.5 * (1.0 + math.cos(rad))) ** 2))


def _fit_sinusoid(angles_deg: np.ndarray, y: np.ndarray) -> dict[str, float]:
    th = np.radians(angles_deg)
    X = np.column_stack([np.ones_like(th), np.sin(th), np.cos(th)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "amp_hz": float(math.hypot(beta[1], beta[2])),
        "offset_hz": float(beta[0]),
        "phase_deg": float(math.degrees(math.atan2(beta[2], beta[1]))),
    }


def _wrap_err_deg(a: float, b: float) -> float:
    return float((a - b + 180.0) % 360.0 - 180.0)


def _circ_mean_deg(angles_deg: np.ndarray) -> float:
    rad = np.radians(angles_deg)
    return float(math.degrees(math.atan2(float(np.sin(rad).mean()), float(np.cos(rad).mean()))))


def _decode_col_rates(hz_nb: np.ndarray, col_map: dict[int, list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B = hz_nb.shape[1]
    rc = np.zeros((8, B), dtype=np.float64)
    for c in range(8):
        idxs = col_map.get(c, [])
        if idxs:
            rc[c] = hz_nb[idxs].mean(axis=0)
    th = np.radians(np.arange(8) * 45.0)[:, None]
    s = (rc * np.sin(th)).sum(axis=0)
    co = (rc * np.cos(th)).sum(axis=0)
    return np.degrees(np.arctan2(s, co)), np.hypot(s, co) / (rc.sum(axis=0) + 1e-12), rc.mean(axis=0)


def _welch_d(a_vals, b_vals) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    va = float(a.var(ddof=1)) if a.size > 1 else 0.0
    vb = float(b.var(ddof=1)) if b.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 1e-18))
    d = float((ma - mb) / psd)
    if va < 1e-18 and vb < 1e-18:
        p = 1.0 if abs(ma - mb) < 1e-12 else 0.0
    else:
        p = float(sp_stats.ttest_ind(a, b, equal_var=False).pvalue)
    return {
        "a_mean": ma, "a_sd": math.sqrt(va), "b_mean": mb, "b_sd": math.sqrt(vb),
        "delta": ma - mb, "d": d, "p": p,
    }


class PlasticEdgeSet:
    def __init__(self, pre_idx: torch.Tensor, post_idx: torch.Tensor, w_init: torch.Tensor, batch_size: int) -> None:
        dev = w_init.device
        self.pre_idx = pre_idx.to(device=dev, dtype=torch.int64).contiguous()
        self.post_idx = post_idx.to(device=dev, dtype=torch.int64).contiguous()
        self.w_init = w_init.to(device=dev, dtype=torch.float32).contiguous()
        self.sign = torch.where(
            self.w_init >= 0.0, torch.ones_like(self.w_init), -torch.ones_like(self.w_init)
        ).contiguous()
        self.weights = self.w_init.unsqueeze(1).expand(-1, batch_size).clone().contiguous()
        self.n_edges = int(self.pre_idx.numel())
        self.batch_size = int(batch_size)

    @torch.no_grad()
    def compute_current(self, spikes_nb: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            out = torch.zeros_like(spikes_nb)
        if self.n_edges == 0:
            return out
        out.index_add_(0, self.post_idx, self.weights * spikes_nb.index_select(0, self.pre_idx))
        return out


@dataclass
class LIFParams:
    dt: float = 0.1
    v_rest: float = -52.0
    v_reset: float = -52.0
    v_thresh: float = -45.0
    tau_m: float = 20.0
    tau_syn: float = 5.0
    t_ref: float = 2.2
    t_delay: float = 1.8
    w_syn: float = 0.275
    f_poi: float = 250.0

    @property
    def ref_steps(self) -> int:
        return int(round(self.t_ref / self.dt))

    @property
    def delay_steps(self) -> int:
        return max(1, int(round(self.t_delay / self.dt)))

    @property
    def poisson_weight(self) -> float:
        return self.w_syn * self.f_poi


class LIFSimulator:
    def __init__(
        self, n_neurons: int, batch_size: int, W_csr: torch.Tensor, params: LIFParams | None = None,
        plastic_edges: PlasticEdgeSet | None = None, device: torch.device = DEVICE, seed: int = 42,
    ) -> None:
        self.n_neurons, self.batch_size = int(n_neurons), int(batch_size)
        self.params = params or LIFParams()
        self.device = device
        self.W_csr, self.plastic_edges = W_csr, plastic_edges
        p = self.params
        self._a_m = math.exp(-p.dt / p.tau_m)
        self._a_s = math.exp(-p.dt / p.tau_syn)
        self._c_gs = (
            (p.dt / p.tau_m) * self._a_m
            if abs(p.tau_m - p.tau_syn) < 1e-9
            else (p.tau_syn / (p.tau_m - p.tau_syn)) * (self._a_m - self._a_s)
        )
        self.rng = torch.Generator(device=device).manual_seed(int(seed))
        self.reset_state()

    @torch.no_grad()
    def reset_state(self) -> None:
        p, N, B = self.params, self.n_neurons, self.batch_size
        self.v = torch.full((N, B), p.v_rest, dtype=torch.float32, device=self.device)
        self.g = torch.zeros((N, B), dtype=torch.float32, device=self.device)
        self.ref_counter = torch.zeros((N, B), dtype=torch.int32, device=self.device)
        self.ref_steps_nb = torch.full((N, B), p.ref_steps, dtype=torch.int32, device=self.device)
        self.delay_buf = torch.zeros((p.delay_steps, N, B), dtype=torch.bool, device=self.device)
        self.delay_ptr = 0
        self.step_idx = 0
        self._spk_del_f = torch.zeros((N, B), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def configure_poisson_inputs(self, target_indices, rates_hz: torch.Tensor, zero_refractory_on_active: bool = True):
        idx = (
            target_indices.to(device=self.device, dtype=torch.int64)
            if isinstance(target_indices, torch.Tensor)
            else torch.tensor(target_indices, dtype=torch.int64, device=self.device)
        )
        rates = rates_hz.to(device=self.device, dtype=torch.float32)
        probs = (rates * (self.params.dt / 1000.0)).clamp(0.0, 1.0)
        if zero_refractory_on_active and idx.numel() > 0:
            cur = self.ref_steps_nb.index_select(0, idx)
            self.ref_steps_nb.index_copy_(0, idx, torch.where(rates > 0.0, torch.zeros_like(cur), cur))
        return idx, probs

    @torch.no_grad()
    def step(self, poi_idx=None, poi_probs=None) -> torch.Tensor:
        p, ptr = self.params, self.delay_ptr
        self._spk_del_f.copy_(self.delay_buf[ptr])
        syn = torch.sparse.mm(self.W_csr, self._spk_del_f)
        if self.plastic_edges is not None:
            self.plastic_edges.compute_current(self._spk_del_f, out=syn)
        self.g.add_(syn)
        active = self.ref_counter <= 0
        v_next = p.v_rest + (self.v - p.v_rest) * self._a_m + self.g * self._c_gs
        g_next = self.g * self._a_s
        self.v = torch.where(active, v_next, self.v)
        self.g = torch.where(active, g_next, self.g)
        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            hits = (u < poi_probs).to(torch.float32) * p.poisson_weight
            self.v.index_add_(0, poi_idx, hits)
        spk = self.v > p.v_thresh
        self.ref_counter = torch.where(spk, self.ref_steps_nb, (self.ref_counter - 1).clamp(min=0))
        self.v = torch.where(spk, torch.full_like(self.v, p.v_reset), self.v)
        self.g = torch.where(spk, torch.zeros_like(self.g), self.g)
        self.delay_buf[ptr] = spk
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spk


class GradedAPLFeedback:
    def __init__(
        self, n_neurons: int, batch_size: int, apl_l: int, apl_r: int, kc_idx: list[int],
        pre_arr: np.ndarray, post_arr: np.ndarray, cnt_arr: np.ndarray,
        w_syn: float = 0.275, apl_gain: float = 0.002, tau_apl: float = 5.0, dt: float = 0.1,
        device: torch.device = DEVICE,
    ) -> None:
        kc_mask = np.zeros(n_neurons, dtype=bool)
        kc_mask[np.array(kc_idx, dtype=np.int32)] = True
        in_mat = np.zeros((2, n_neurons), dtype=np.float32)
        out_mat = np.zeros((n_neurons, 2), dtype=np.float32)
        for row, aidx in enumerate([int(apl_l), int(apl_r)]):
            mi = (post_arr == aidx) & kc_mask[pre_arr]
            mo = (pre_arr == aidx) & kc_mask[post_arr]
            np.add.at(in_mat[row], pre_arr[mi], np.abs(cnt_arr[mi]) * w_syn)
            np.add.at(out_mat[:, row], post_arr[mo], -np.abs(cnt_arr[mo]) * w_syn)
        self.in_mat = torch.from_numpy(in_mat).to(device)
        self.out_mat = torch.from_numpy(out_mat).to(device)
        self._decay = math.exp(-dt / tau_apl)
        self._scale = apl_gain * dt
        self.state = torch.zeros((2, batch_size), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()

    @torch.no_grad()
    def inject_into_g(self, g_nb: torch.Tensor) -> None:
        g_nb.add_(self.out_mat @ self.state)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor) -> None:
        self.state.mul_(self._decay).add_(self.in_mat @ spk_nb.to(torch.float32), alpha=self._scale)


class SoftEINormBank:
    def __init__(
        self, pe: PlasticEdgeSet, n_neurons: int, alpha_norm: float = 0.5, dt: float = 0.1,
        interval_ms: float = 10.0, active_mask: list[bool] | None = None,
    ) -> None:
        self.pe, self.n_neurons, self.B, self.device = pe, int(n_neurons), pe.batch_size, pe.weights.device
        self.alpha = float(alpha_norm)
        self.interval_steps = max(1, int(round(interval_ms / dt)))
        self._is_exc = (pe.sign > 0.0).unsqueeze(1)
        self._sign_col = pe.sign.unsqueeze(1)
        self.S_exc0 = torch.zeros((self.n_neurons, 1), dtype=torch.float32, device=self.device)
        self.S_exc0[:, 0].index_add_(0, pe.post_idx, pe.w_init.abs() * (pe.sign > 0.0).to(torch.float32))
        self._has_exc0 = self.S_exc0 > 0.0
        self.mask_norm = torch.tensor(
            active_mask if active_mask is not None else [True] * self.B,
            dtype=torch.bool, device=self.device,
        ).view(1, self.B)

    @torch.no_grad()
    def apply(self, step_num: int) -> None:
        if step_num % self.interval_steps != 0 or self.pe.n_edges == 0:
            return
        S_exc = torch.zeros((self.n_neurons, self.B), dtype=torch.float32, device=self.device)
        S_exc.index_add_(0, self.pe.post_idx, self.pe.weights.abs() * self._is_exc.to(torch.float32))
        ones_n = torch.ones_like(S_exc)
        ratio = torch.where(self._has_exc0 & (S_exc > 1e-12), self.S_exc0 / (S_exc + 1e-6), ones_n)
        fac = torch.where(self.mask_norm, (1.0 - self.alpha) + self.alpha * ratio.clamp(0.5, 2.0), ones_n)
        self.pe.weights.mul_(torch.where(self._is_exc, fac.index_select(0, self.pe.post_idx), torch.ones_like(self.pe.weights)))
        self.pe.weights.copy_(torch.clamp(self.pe.weights * self._sign_col, min=0.0) * self._sign_col)


class MBKeyedPlasticity:
    def __init__(
        self, pe: PlasticEdgeSet, n_neurons: int, pam_dan_idx: list[int], ppl1_dan_idx: list[int],
        mbon_pam_dom: list[int], mbon_ppl1_dom: list[int], lane_policies: list[str],
        dt: float = 0.1, tau_e: float = 80.0, tau_dan: float = 100.0, dan_norm_hz: float = 150.0,
        eta: float = 4.5e-2, beta_rec: float = 0.6, bound_mult: float = 2.5, w_syn: float = 0.275,
        tau_fast: float = 150.0, tau_pred: float = 600.0, r_eps: float = 2.0, pe_thresh: float = 0.55,
        k_pe: float = 10.0, d_pam_base: float = 0.05, d_ppl1_base: float = 0.10,
        tau_dan_slow: float = 600.0, dan_burst_thresh: float = 0.10, local_mbon_r_half: float = 6.0,
    ) -> None:
        self.edges, self.n_neurons, self.B, self.device = pe, int(n_neurons), pe.batch_size, pe.weights.device
        self.dt, self.dan_norm_hz, self.r_eps, self.pe_thresh, self.k_pe = dt, dan_norm_hz, r_eps, pe_thresh, k_pe
        self.dan_burst_thresh, self.local_mbon_r_half = dan_burst_thresh, local_mbon_r_half
        self.d_pam_base, self.d_ppl1_base = float(d_pam_base), float(d_ppl1_base)
        self.pam_dan_t = torch.tensor(pam_dan_idx, dtype=torch.int64, device=self.device)
        self.ppl1_dan_t = torch.tensor(ppl1_dan_idx, dtype=torch.int64, device=self.device)
        self.mbon_pam_t = torch.tensor(mbon_pam_dom, dtype=torch.int64, device=self.device)
        self.mbon_ppl1_t = torch.tensor(mbon_ppl1_dom, dtype=torch.int64, device=self.device)
        pn = torch.zeros(n_neurons, device=self.device)
        pn[self.mbon_pam_t] = 1.0
        ln = torch.zeros(n_neurons, device=self.device)
        ln[self.mbon_ppl1_t] = 1.0
        self.mask_pam = pn.index_select(0, pe.post_idx).unsqueeze(1).expand(pe.n_edges, self.B).clone()
        self.mask_ppl1 = ln.index_select(0, pe.post_idx).unsqueeze(1).expand(pe.n_edges, self.B).clone()
        self.etas = torch.tensor([0.0 if p == "frozen" else eta for p in lane_policies], device=self.device).view(1, self.B)
        self.beta_rec = torch.tensor([0.0 if p == "frozen" else beta_rec for p in lane_policies], device=self.device).view(1, self.B)
        self.use_val_pe = torch.tensor([p == "keyed_valence_pe" for p in lane_policies], dtype=torch.bool, device=self.device).view(1, self.B)
        self.use_lm_pe = torch.tensor([p == "keyed_local_mbon_pe" for p in lane_policies], dtype=torch.bool, device=self.device).view(1, self.B)
        self._sign_col = pe.sign.unsqueeze(1)
        self._w_max = (bound_mult * torch.clamp(pe.w_init.abs(), min=w_syn)).unsqueeze(1).contiguous()
        self._de = math.exp(-dt / tau_e)
        self._dd = math.exp(-dt / tau_dan)
        self._ad = 1000.0 / tau_dan
        self._dds = math.exp(-dt / tau_dan_slow)
        self._df = math.exp(-dt / tau_fast)
        self._af = 1000.0 / tau_fast
        self._dp = math.exp(-dt / tau_pred)
        self._ap = 1000.0 / tau_pred
        self.reset_traces()

    @torch.no_grad()
    def reset_traces(self) -> None:
        self.e_kc = torch.zeros((self.n_neurons, self.B), device=self.device)
        self.r_pam_dan = torch.zeros(self.B, device=self.device)
        self.r_ppl1_dan = torch.zeros(self.B, device=self.device)
        self.d_pam_slow = torch.zeros(self.B, device=self.device)
        self.d_ppl1_slow = torch.zeros(self.B, device=self.device)
        self.r_fast = torch.zeros((self.n_neurons, self.B), device=self.device)
        self.r_pred = torch.zeros((self.n_neurons, self.B), device=self.device)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor) -> None:
        sf = spk_nb.to(torch.float32)
        self.e_kc.mul_(self._de).add_(sf)
        self.r_fast.mul_(self._df).add_(sf, alpha=self._af)
        self.r_pred.mul_(self._dp).add_(sf, alpha=self._ap)
        self.r_pam_dan.mul_(self._dd).add_(sf.index_select(0, self.pam_dan_t).mean(0), alpha=self._ad)
        self.r_ppl1_dan.mul_(self._dd).add_(sf.index_select(0, self.ppl1_dan_t).mean(0), alpha=self._ad)
        dpr = (self.r_pam_dan / self.dan_norm_hz).clamp(0.0, 1.0)
        dlr = (self.r_ppl1_dan / self.dan_norm_hz).clamp(0.0, 1.0)
        dp = ((dpr - self.d_pam_base) / max(1.0 - self.d_pam_base, 0.1)).clamp(0.0, 1.0)
        dl = ((dlr - self.d_ppl1_base) / max(1.0 - self.d_ppl1_base, 0.1)).clamp(0.0, 1.0)
        self.d_pam_slow.mul_(self._dds).add_(dp, alpha=1.0 - self._dds)
        self.d_ppl1_slow.mul_(self._dds).add_(dl, alpha=1.0 - self._dds)
        active_rein = ((dp > 0.05) | (dl > 0.05)).view(1, self.B)
        if not bool(active_rein.any().item()):
            return
        rp = self.r_fast.index_select(0, self.mbon_pam_t).mean(0)
        rl = self.r_fast.index_select(0, self.mbon_ppl1_t).mean(0)
        pp = self.r_pred.index_select(0, self.mbon_pam_t).mean(0)
        pl = self.r_pred.index_select(0, self.mbon_ppl1_t).mean(0)
        val_pe = (
            (rp - rl).abs() / (rp + rl + self.r_eps)
            + 0.5 * ((rp - pp).abs() + (rl - pl).abs()) / (pp + pl + self.r_eps)
        ).clamp(0.0, 2.0)
        g_val = torch.sigmoid(self.k_pe * (val_pe - self.pe_thresh)).view(1, self.B)
        r_post = self.r_fast.index_select(0, self.edges.post_idx)
        g_lm = (r_post / (r_post + self.local_mbon_r_half)).clamp(0.0, 1.0)
        gate_e = torch.ones_like(r_post)
        gate_e = torch.where(self.use_val_pe, g_val.expand_as(r_post), gate_e)
        gate_e = torch.where(self.use_lm_pe, g_lm, gate_e)
        e_pre = self.e_kc.index_select(0, self.edges.pre_idx).clamp(max=15.0)
        dp_v, dl_v = dp.view(1, self.B), dl.view(1, self.B)
        drive = self.mask_pam * (dl_v * self.beta_rec - dp_v) + self.mask_ppl1 * (dp_v * self.beta_rec - dl_v)
        dw = self.etas * gate_e * e_pre * drive * self._sign_col
        dw = torch.where(active_rein, dw, torch.zeros_like(dw))
        self.edges.weights.add_(dw)
        mag = torch.minimum((self.edges.weights * self._sign_col).clamp(min=0.0), self._w_max)
        self.edges.weights.copy_(mag * self._sign_col)


@dataclass
class ConnectomeBundle:
    version: str
    n_neurons: int
    w_syn: float
    pre_arr: np.ndarray
    post_arr: np.ndarray
    cnt_arr: np.ndarray
    pre_raw: np.ndarray
    post_raw: np.ndarray
    cnt_raw: np.ndarray
    ids: list[str]
    id_to_ct: dict[str, str]
    id_to_side: dict[str, str]
    id_to_nt: dict[str, str]
    kc_idx: list[int]
    mbon_idx: list[int]
    apl_l: int
    apl_r: int
    pam_dan_top40: list[int]
    ppl1_dan_idx: list[int]
    pam_dom_idx: list[int]
    ppl1_dom_idx: list[int]
    sugar_idx: list[int]
    bitter_idx: list[int]


def _mbon_lock_partition(mbon_idx, pam_set, ppl1_set, pre, post, cnt, dom_thresh=0.70):
    in_pam = {m: 0.0 for m in mbon_idx}
    in_ppl1 = {m: 0.0 for m in mbon_idx}
    m_post = np.isin(post, np.array(mbon_idx, dtype=np.int32))
    p_arr, q_arr, w_arr = pre[m_post], post[m_post], np.abs(cnt[m_post])
    is_pam = np.isin(p_arr, np.array(sorted(pam_set), dtype=np.int32))
    is_ppl1 = np.isin(p_arr, np.array(sorted(ppl1_set), dtype=np.int32))
    for q, w in zip(q_arr[is_pam], w_arr[is_pam]):
        in_pam[int(q)] += float(w)
    for q, w in zip(q_arr[is_ppl1], w_arr[is_ppl1]):
        in_ppl1[int(q)] += float(w)
    pd_l, pl_l = [], []
    for m in mbon_idx:
        tot = in_pam[m] + in_ppl1[m]
        if tot <= 0:
            continue
        if in_pam[m] / tot >= dom_thresh:
            pd_l.append(m)
        elif in_ppl1[m] / tot >= dom_thresh:
            pl_l.append(m)
    return sorted(pd_l), sorted(pl_l)


def _top_pam_dans(pam_idx, kc_idx, mbon_idx, pre, post, cnt, k=40):
    kc_s = np.array(kc_idx, dtype=np.int32)
    mb_s = np.array(mbon_idx, dtype=np.int32)
    pam_s = np.array(pam_idx, dtype=np.int32)
    m = np.isin(pre, pam_s) & (np.isin(post, kc_s) | np.isin(post, mb_s))
    agg = pd.DataFrame({"pre": pre[m], "w": np.abs(cnt[m])}).groupby("pre")["w"].sum().sort_values(ascending=False)
    return [int(i) for i in agg.index[:k].tolist()]


def load_flywire_v783(fw_dir: Path, w_syn: float = 0.275) -> ConnectomeBundle:
    df_comp = pd.read_csv(fw_dir / "Completeness_783.csv", index_col=0)
    df_con = pd.read_parquet(fw_dir / "Connectivity_783.parquet")
    tsv = pd.read_csv(
        fw_dir / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_class", "cell_type", "hemibrain_type", "side", "top_nt"],
        low_memory=False,
    )
    ids = df_comp.index.astype(str).tolist()
    id_to_idx = {r: i for i, r in enumerate(ids)}
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_ht = dict(zip(tsv["root_id"].astype(str), tsv["hemibrain_type"].fillna("").astype(str)))
    id_to_cc = dict(zip(tsv["root_id"].astype(str), tsv["cell_class"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))
    n = len(ids)
    pre_r = df_con["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con["Excitatory x Connectivity"].to_numpy(np.float32)
    node_nt = np.array([id_to_nt.get(r, "") for r in ids], dtype=object)
    node_cc = np.array([id_to_cc.get(r, "") for r in ids], dtype=object)
    ent, ecc = node_nt[pre_r], node_cc[pre_r]
    mag, sgn = np.abs(cnt_r), np.sign(cnt_r)
    sgn[((ent == "gaba") | (ent == "glutamate")) & (sgn > 0)] = -1.0
    sgn[(ecc == "ALLN") & np.isin(ent, ["serotonin", "dopamine", "octopamine"])] = 0.0
    cnt_fix = mag * sgn
    nz = cnt_fix != 0.0
    pre_raw, post_raw, cnt_raw = pre_r[nz], post_r[nz], cnt_fix[nz]
    kc_idx, mbon_idx, pam_idx, ppl1_idx, apl_l, apl_r = [], [], [], [], -1, -1
    for i, r in enumerate(ids):
        cc, ct, ht, sd = id_to_cc.get(r, ""), id_to_ct.get(r, ""), id_to_ht.get(r, ""), id_to_side.get(r, "")
        if cc == "Kenyon_Cell":
            kc_idx.append(i)
        elif cc == "MBON":
            mbon_idx.append(i)
        elif ct == "APL" or ht == "APL":
            if sd == "left":
                apl_l = i
            elif sd == "right":
                apl_r = i
        elif ct.startswith("PAM") or ht.startswith("PAM"):
            pam_idx.append(i)
        elif ct.startswith("PPL1") or ht.startswith("PPL1"):
            ppl1_idx.append(i)
    keep = ~np.isin(pre_raw, np.array([apl_l, apl_r], dtype=np.int32))
    pam_d, ppl1_d = _mbon_lock_partition(mbon_idx, set(pam_idx), set(ppl1_idx), pre_raw, post_raw, cnt_raw, 0.70)
    pam_top40 = _top_pam_dans(pam_idx, kc_idx, mbon_idx, pre_raw, post_raw, cnt_raw, 40)
    sug = [id_to_idx[str(r)] for r in SUGAR_GRN_R_RIDS if str(r) in id_to_idx]
    bit = [id_to_idx[str(r)] for r in BITTER_GRN_RIDS if str(r) in id_to_idx]
    print(f"[v783] N={n:,} | E={int(keep.sum()):,} | KC={len(kc_idx)} MBON={len(mbon_idx)} (PAM={len(pam_d)}/PPL1={len(ppl1_d)}) | APL=({apl_l},{apl_r})")
    return ConnectomeBundle(
        "flywire_v783", n, w_syn, pre_raw[keep], post_raw[keep], cnt_raw[keep],
        pre_raw, post_raw, cnt_raw, ids, id_to_ct, id_to_side, id_to_nt,
        sorted(kc_idx), sorted(mbon_idx), apl_l, apl_r, pam_top40, sorted(ppl1_idx), pam_d, ppl1_d, sug, bit,
    )


def load_malecns_v1_r2_floor5(mc_dir: Path, w_syn: float = 0.320, min_weight: float = 5.0) -> ConnectomeBundle:
    ann = pd.read_feather(mc_dir / MC_ANN_FILE)
    nt_df = pd.read_feather(mc_dir / MC_NT_FILE)
    wt = pd.read_feather(mc_dir / MC_WT_FILE)
    active = np.unique(np.concatenate([wt["body_pre"].to_numpy(np.int64), wt["body_post"].to_numpy(np.int64)]))
    active.sort()
    n = len(active)
    ids = [str(int(b)) for b in active]
    ann_sub = ann[ann["bodyId"].isin(active)]
    id_to_ct, id_to_cc, id_to_fw, id_to_hb, id_to_side = {}, {}, {}, {}, {}
    for bid, tv, fwv, hbv, ccv, sdv in zip(
        ann_sub["bodyId"], ann_sub["type"], ann_sub["flywireType"],
        ann_sub["hemibrainType"], ann_sub["class"], ann_sub["somaSide"],
    ):
        b = str(int(bid))
        t = "" if pd.isna(tv) else str(tv)
        fw = "" if pd.isna(fwv) else str(fwv)
        hb = "" if pd.isna(hbv) else str(hbv)
        cc = "" if pd.isna(ccv) else str(ccv)
        sd = "" if pd.isna(sdv) else str(sdv).lower()
        id_to_ct[b] = fw if fw else (t if t else hb)
        id_to_fw[b] = fw
        id_to_hb[b] = hb
        id_to_cc[b] = cc
        id_to_side[b] = "left" if sd.startswith("l") else ("right" if sd.startswith("r") else sd)
    nt_sub = nt_df[nt_df["body"].isin(active)][["body", "consensus_nt", "predicted_nt"]]
    id_to_nt = {}
    for row in nt_sub.itertuples(index=False):
        cn = "" if pd.isna(row.consensus_nt) else str(row.consensus_nt).lower().strip()
        pn = "" if pd.isna(row.predicted_nt) else str(row.predicted_nt).lower().strip()
        id_to_nt[str(int(row.body))] = cn if (cn and cn not in ("unclear", "none", "nan")) else pn
    pre_all = np.searchsorted(active, wt["body_pre"].to_numpy(np.int64)).astype(np.int32)
    post_all = np.searchsorted(active, wt["body_post"].to_numpy(np.int64)).astype(np.int32)
    raw_w = wt["weight"].to_numpy(np.float32)
    del wt, ann, ann_sub, nt_df, nt_sub
    kc_idx, mbon_idx, pam_idx, ppl1_idx, apl_l, apl_r = [], [], [], [], -1, -1
    for i, b in enumerate(ids):
        cc, ct, fw, hb, sd = id_to_cc.get(b, ""), id_to_ct.get(b, ""), id_to_fw.get(b, ""), id_to_hb.get(b, ""), id_to_side.get(b, "")
        combo = f"{ct} {fw} {hb}"
        if cc == "Kenyon_Cell" or ct.startswith("KC"):
            kc_idx.append(i)
        elif cc == "MBON" or ct.startswith("MBON") or hb.startswith("MBON"):
            mbon_idx.append(i)
        elif b == "10977":
            apl_l = i
        elif b == "10540":
            apl_r = i
        elif "APL" in combo.split() and apl_l < 0 and sd == "left":
            apl_l = i
        elif "APL" in combo.split() and apl_r < 0 and sd == "right":
            apl_r = i
        elif ct.startswith("PAM") or fw.startswith("PAM") or hb.startswith("PAM"):
            pam_idx.append(i)
        elif ct.startswith("PPL1") or fw.startswith("PPL1") or hb.startswith("PPL1"):
            ppl1_idx.append(i)
    pam_d, ppl1_d = _mbon_lock_partition(mbon_idx, set(pam_idx), set(ppl1_idx), pre_all, post_all, raw_w, 0.70)
    pam_top40 = _top_pam_dans(pam_idx, kc_idx, mbon_idx, pre_all, post_all, raw_w, 40)
    node_nt = np.array([id_to_nt.get(b, "") for b in ids], dtype=object)
    node_cc = np.array([id_to_cc.get(b, "") for b in ids], dtype=object)
    ent, ecc = node_nt[pre_all], node_cc[pre_all]
    kc_mask_n = np.zeros(n, dtype=bool)
    kc_mask_n[np.array(kc_idx, dtype=np.int32)] = True
    is_kckc = kc_mask_n[pre_all] & kc_mask_n[post_all]
    sgn = np.zeros_like(raw_w)
    sgn[ent == "acetylcholine"] = 1.0
    sgn[(ent == "gaba") | (ent == "glutamate") | (ent == "histamine")] = -1.0
    sgn[is_kckc] = 1.0
    sgn[(ecc == "ALLN") & (ent == "acetylcholine")] = 0.0
    keep_raw = (pre_all != post_all) & (raw_w >= float(min_weight)) & (sgn != 0.0)
    pre_raw, post_raw, cnt_raw = pre_all[keep_raw], post_all[keep_raw], raw_w[keep_raw] * sgn[keep_raw]
    keep = ~np.isin(pre_raw, np.array([apl_l, apl_r], dtype=np.int32))
    print(f"[MaleCNS r2_floor5] N={n:,} | E={int(keep.sum()):,} | KC={len(kc_idx)} MBON={len(mbon_idx)} (PAM={len(pam_d)}/PPL1={len(ppl1_d)}) | APL=({apl_l},{apl_r})")
    return ConnectomeBundle(
        "malecns_v1_r2_floor5", n, w_syn, pre_raw[keep], post_raw[keep], cnt_raw[keep],
        pre_raw, post_raw, cnt_raw, ids, id_to_ct, id_to_side, id_to_nt,
        sorted(kc_idx), sorted(mbon_idx), apl_l, apl_r, pam_top40, sorted(ppl1_idx), pam_d, ppl1_d, [], [],
    )


def verify_landmarks(bundle: ConnectomeBundle, pack: dict, label: str) -> None:
    d2l, d2r = int(pack["dna02_l"]), int(pack["dna02_r"])
    assert "DNa02" in bundle.id_to_ct.get(bundle.ids[d2l], ""), f"{label} DNa02_L mismatch: {d2l}"
    assert "DNa02" in bundle.id_to_ct.get(bundle.ids[d2r], ""), f"{label} DNa02_R mismatch: {d2r}"
    print(f"  [VERIFIED {label}] DNa02_L={d2l} ({bundle.id_to_ct[bundle.ids[d2l]]}), DNa02_R={d2r} ({bundle.id_to_ct[bundle.ids[d2r]]}), APL=({bundle.apl_l},{bundle.apl_r})")


def get_verified_malecns_epg_cols(mc_pack: dict) -> dict[int, list[int]]:
    """Use verified Mac 12A EB glomeruli (46/46 EPG), UNROTATED (shift=0).

    Verified by Mac Job 14D: epg_eb_cols is ALREADY aligned 0° to fc2ab_mc_cols
    (PFL3_L FC2-EPG = -85.65°, PFL3_R = +70.58°, PFL2 = +174.88°, peak @ -90°).
    The earlier +4 mod 8 rotation flipped the compass 180° and shifted 10B B to +146°.
    """
    raw = {int(k): list(v) for k, v in mc_pack["m10b"]["epg_eb_cols"].items()}
    assert sum(len(v) for v in raw.values()) == 46
    assert all(len(raw[c]) > 0 for c in range(8))
    return raw


def run_suite_a(mc: ConnectomeBundle, mc_pack: dict) -> dict[str, Any]:
    print("=" * 96)
    print("SUITE A (G_A3_5): MaleCNS v1.0 r2_floor5 CROSS-SEX REPLICATION (A1 COMPASS + A2 3-ROUTE VALVE)")
    print("=" * 96)
    torch.cuda.reset_peak_memory_stats()
    t0_a = time.perf_counter()

    fc2ab_mc_cols = {
        int(c): list(mc_pack["m10c"]["fc2a_cols"][str(c)]) + list(mc_pack["m10c"]["fc2b_cols"][str(c)])
        for c in range(8)
    }
    epg_mc_cols = get_verified_malecns_epg_cols(mc_pack)
    print("MaleCNS verified EPG col sizes (EB+4 rot):", [len(epg_mc_cols[c]) for c in range(8)])
    print("MaleCNS FC2A+B col sizes:", [len(fc2ab_mc_cols[c]) for c in range(8)])

    N_mc = mc.n_neurons
    d2l_mc, d2r_mc = int(mc_pack["dna02_l"]), int(mc_pack["dna02_r"])

    # --- A1: MaleCNS G_A3_1 Compass Sweep (col 2, 140 Hz, n_rep=8) ---
    W_mc_full = _build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N_mc, None, DEVICE)
    angles_a1 = [-180, -135, -90, -45, 0, 45, 90, 135]
    all_epg_mc = [i for c in range(8) for i in epg_mc_cols[c]]
    rng_a1 = np.random.default_rng(42)
    shuf_epg_mc = list(all_epg_mc)
    rng_a1.shuffle(shuf_epg_mc)
    epg_shuf_mc, pos_s = {}, 0
    for c in range(8):
        nc = len(epg_mc_cols[c])
        epg_shuf_mc[c] = shuf_epg_mc[pos_s:pos_s + nc]
        pos_s += nc

    p_a1 = torch.zeros((N_mc, 16), dtype=torch.float32, device=DEVICE)
    goal_deg_mc = 2 * 45.0
    for bi, ang_d in enumerate(angles_a1):
        for c in range(8):
            fr = _cos_bump(c, goal_deg_mc, 140.0, 2.0)
            er = _cos_bump(c, goal_deg_mc + float(ang_d), 140.0, 2.0)
            for idx in fc2ab_mc_cols[c]:
                p_a1[idx, bi] = fr
                p_a1[idx, bi + 8] = fr
            for idx in epg_mc_cols[c]:
                p_a1[idx, bi] = er
            for idx in epg_shuf_mc[c]:
                p_a1[idx, bi + 8] = er
    act_a1 = (p_a1.sum(1) > 0).nonzero(as_tuple=False).squeeze(1)
    rates_a1 = p_a1[act_a1].contiguous()
    params_mc = LIFParams(dt=0.1, w_syn=mc.w_syn, t_delay=1.8)
    sim_a1 = LIFSimulator(N_mc, 16, W_mc_full, params_mc, None, DEVICE, seed=42)
    apl_a1 = GradedAPLFeedback(
        N_mc, 16, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw,
        mc.w_syn, 0.0005, 5.0, 0.1, DEVICE,
    )

    real_rep, shuf_rep = [[] for _ in angles_a1], [[] for _ in angles_a1]
    with torch.no_grad():
        for rep in _tqdm(range(8), desc="A1 MaleCNS Compass Sweep"):
            sim_a1.rng.manual_seed(42 + rep * 100)
            sim_a1.reset_state()
            apl_a1.reset()
            pi, pp = sim_a1.configure_poisson_inputs(act_a1, rates_a1, True)
            sc = torch.zeros((N_mc, 16), dtype=torch.int32, device=DEVICE)
            for _ in range(10000):
                apl_a1.inject_into_g(sim_a1.g)
                spk = sim_a1.step(pi, pp)
                apl_a1.update(spk)
                sc.add_(spk.int())
            diff = (sc[d2l_mc] - sc[d2r_mc]).float().cpu().numpy()
            for i in range(8):
                real_rep[i].append(float(diff[i]))
                shuf_rep[i].append(float(diff[i + 8]))

    mr_a1 = np.array([np.mean(x) for x in real_rep])
    ms_a1 = np.array([np.mean(x) for x in shuf_rep])
    fit_r = _fit_sinusoid(np.array(angles_a1, dtype=np.float64), mr_a1)
    fit_s = _fit_sinusoid(np.array(angles_a1, dtype=np.float64), ms_a1)
    pk_i = int(np.argmax(np.abs(mr_a1)))
    w_a1 = _welch_d(real_rep[pk_i], shuf_rep[pk_i])
    g_a1_mc = bool((abs(float(mr_a1[pk_i])) >= 20.0) and (fit_r["r2"] >= 0.70) and (w_a1["p"] < 1e-4))
    print(f"[A1 MaleCNS G_A3_1] peak={mr_a1[pk_i]:+.2f} Hz (@{angles_a1[pk_i]:+d}°) | R²={fit_r['r2']:.3f} (shuf {fit_s['r2']:.3f}) | p={w_a1['p']:.2e} -> {'PASS' if g_a1_mc else 'FAIL'}")
    del W_mc_full, sim_a1, apl_a1
    torch.cuda.empty_cache()

    # --- A2: MaleCNS exp_a3_04 Multimodal Bilateral 3-Route Ablation (ZERO direct FC2 Poisson!) ---
    kc_m_mc = np.zeros(N_mc, dtype=bool)
    kc_m_mc[mc.kc_idx] = True
    mb_m_mc = np.zeros(N_mc, dtype=bool)
    mb_m_mc[mc.mbon_idx] = True
    pm_mc = kc_m_mc[mc.pre_arr] & mb_m_mc[mc.post_arr]
    print(f"MaleCNS plastic KC->MBON edges: {int(pm_mc.sum()):,}")

    odor_L_mc = mc_pack["alpn_exc"]["L"]
    odor_R_mc = mc_pack["alpn_exc"]["R"]
    vis_L_mc = mc_pack["vpn_vis_balanced_lr"]["L"]
    vis_R_mc = mc_pack["vpn_vis_balanced_lr"]["R"]
    hj_mc = {int(k): v for k, v in mc_pack["hdeltaj_cols"].items()}
    hcg_mc = {int(k): v for k, v in mc_pack["hdelta_hcg_cols"].items()}
    all_fc2ab_mc = sorted(set(i for v in fc2ab_mc_cols.values() for i in v))
    route_a_mc = set(int(x) for x in mc_pack["ablation_sets"]["route_a_full4"])
    route_b_mc = set((int(u), int(v)) for u, v in mc_pack["ablation_sets"]["route_b_mbon_to_dna03_edges"])
    route_c_mc = set(int(x) for x in mc_pack["ablation_sets"]["route_c_hubs"])

    pe_pre_mc = torch.from_numpy(mc.pre_arr[pm_mc].astype(np.int64)).to(DEVICE)
    pe_post_mc = torch.from_numpy(mc.post_arr[pm_mc].astype(np.int64)).to(DEVICE)
    pe_w0_mc = torch.from_numpy((mc.cnt_arr[pm_mc] * mc.w_syn).astype(np.float32)).to(DEVICE)
    pe_mc = PlasticEdgeSet(pe_pre_mc, pe_post_mc, pe_w0_mc, 32)
    pre_np_mc, post_np_mc = mc.pre_arr[pm_mc], mc.post_arr[pm_mc]
    pam_s_mc, ppl1_s_mc = set(mc.pam_dom_idx), set(mc.ppl1_dom_idx)
    is_pam_mc = torch.tensor([int(v) in pam_s_mc for v in post_np_mc], device=DEVICE)
    is_ppl1_mc = torch.tensor([int(v) in ppl1_s_mc for v in post_np_mc], device=DEVICE)
    sens_mc = odor_L_mc + odor_R_mc + vis_L_mc + vis_R_mc
    sens_kcs_mc = np.unique(mc.post_arr[np.isin(mc.pre_arr, sens_mc) & kc_m_mc[mc.post_arr] & (mc.cnt_arr > 0)])
    real_kc_s_mc = set(int(k) for k in sens_kcs_mc)
    other_kcs_mc = np.array([k for k in mc.kc_idx if k not in real_kc_s_mc], dtype=np.int32)
    shuf_kcs_mc = np.random.default_rng(42).choice(other_kcs_mc, size=min(len(sens_kcs_mc), len(other_kcs_mc)), replace=False)
    is_real_mc = torch.tensor([int(u) in real_kc_s_mc for u in pre_np_mc], device=DEVICE)
    is_shuf_mc = torch.tensor([int(u) in set(int(k) for k in shuf_kcs_mc) for u in pre_np_mc], device=DEVICE)

    w_arm_mc = torch.empty((pe_w0_mc.shape[0], 32), dtype=torch.float32, device=DEVICE)
    w_arm_mc[:, 0:8] = pe_w0_mc.unsqueeze(1)
    w_arm_mc[:, 8:16] = torch.where(
        is_real_mc & is_ppl1_mc, pe_w0_mc * 0.05, torch.where(is_real_mc & is_pam_mc, pe_w0_mc * 1.95, pe_w0_mc)
    ).unsqueeze(1)
    w_arm_mc[:, 16:24] = torch.where(
        is_real_mc & is_pam_mc, pe_w0_mc * 0.05, torch.where(is_real_mc & is_ppl1_mc, pe_w0_mc * 1.95, pe_w0_mc)
    ).unsqueeze(1)
    w_arm_mc[:, 24:32] = torch.where(
        is_shuf_mc & is_pam_mc, pe_w0_mc * 0.05, torch.where(is_shuf_mc & is_ppl1_mc, pe_w0_mc * 1.95, pe_w0_mc)
    ).unsqueeze(1)

    p_a2 = torch.zeros(N_mc, dtype=torch.float32, device=DEVICE)
    for i in odor_L_mc:
        p_a2[i] = 180.0
    for i in odor_R_mc:
        p_a2[i] = 40.0
    for i in vis_L_mc + vis_R_mc:
        p_a2[i] = 100.0
    for c in range(8):
        er = _cos_bump(c, goal_deg_mc - 90.0, 140.0, 2.0)
        hr = _cos_bump(c, goal_deg_mc, 140.0, 2.0)
        jr = _cos_bump(c, goal_deg_mc, 20.0, 0.0)
        for i in epg_mc_cols[c]:
            p_a2[i] = er
        for i in hcg_mc[c]:
            p_a2[i] = hr
        for i in hj_mc[c]:
            p_a2[i] = jr
    assert float(p_a2[torch.tensor(all_fc2ab_mc, device=DEVICE)].abs().sum().item()) == 0.0, "FC2 must have 0 direct Poisson!"
    act_a2 = (p_a2 > 0).nonzero(as_tuple=False).squeeze(1)
    rates_a2 = p_a2[act_a2].unsqueeze(1).expand(-1, 32).contiguous()

    regimes_a2 = [
        ("Intact", set(), set()),
        ("Route_A_CX_Only", route_c_mc, route_b_mc),
        ("Route_B_Direct_DNa03_Only", route_a_mc | route_c_mc, set()),
        ("Route_C_Hubs_Only", route_a_mc, route_b_mc),
        ("All_Valves_Ablated", route_a_mc | route_c_mc, route_b_mc),
    ]
    a2_report = {}
    with torch.no_grad():
        for ri, (rname, zp, ze) in enumerate(regimes_a2):
            tr = time.perf_counter()
            keep_r = ~pm_mc
            if zp:
                keep_r = keep_r & (~np.isin(mc.pre_arr, list(zp)))
            if ze:
                z_e = np.fromiter(
                    ((int(u), int(v)) in ze for u, v in zip(mc.pre_arr, mc.post_arr)),
                    dtype=bool, count=mc.pre_arr.size,
                )
                keep_r = keep_r & (~z_e)
            W_r = _build_csr_from_arrays(mc.pre_arr, mc.post_arr, mc.cnt_arr, mc.w_syn, N_mc, keep_r, DEVICE)
            pe_mc.weights.copy_(w_arm_mc)
            sim_r = LIFSimulator(N_mc, 32, W_r, params_mc, pe_mc, DEVICE, seed=100 + ri * 55)
            apl_r = GradedAPLFeedback(
                N_mc, 32, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw,
                mc.w_syn, 0.0005, 5.0, 0.1, DEVICE,
            )
            sim_r.reset_state()
            apl_r.reset()
            pi, pp = sim_r.configure_poisson_inputs(act_a2, rates_a2, True)
            sc = torch.zeros((N_mc, 32), dtype=torch.int32, device=DEVICE)
            for _ in _tqdm(range(10000), desc=f"A2 {rname}", leave=False):
                apl_r.inject_into_g(sim_r.g)
                spk = sim_r.step(pi, pp)
                apl_r.update(spk)
                sc.add_(spk.int())
            hz = sc.float().cpu().numpy()
            d2 = hz[d2l_mc] - hz[d2r_mc]
            arms_d = {nm: d2[ai * 8:(ai + 1) * 8].tolist() for ai, nm in enumerate(["Frozen", "Real_Shock", "Real_Reward", "Ortho_Shuf_Reward"])}
            rvs = _welch_d(arms_d["Real_Reward"], arms_d["Real_Shock"])
            rvo = _welch_d(arms_d["Real_Reward"], arms_d["Ortho_Shuf_Reward"])
            ok = (rvs["p"] < 0.01) and (abs(rvs["d"]) >= 0.8)
            a2_report[rname] = {
                "dna02_diff": arms_d, "rew_vs_shk": rvs, "rew_vs_ortho": rvo,
                "fc2ab_shk_rew": [float(hz[all_fc2ab_mc, 8:16].mean()), float(hz[all_fc2ab_mc, 16:24].mean())],
                "wall_sec": float(time.perf_counter() - tr),
                "gate_G_A3_5": "PASS" if ok else "FAIL",
            }
            print(f"  [A2 {rname:25s}] Rew-Shk={rvs['delta']:+6.2f} Hz (d={rvs['d']:+.2f}, p={rvs['p']:.2e}) | Rew-Ortho={rvo['delta']:+6.2f} | FC2={a2_report[rname]['fc2ab_shk_rew'][0]:.1f}/{a2_report[rname]['fc2ab_shk_rew'][1]:.1f} | {time.perf_counter()-tr:.1f}s | {'PASS' if ok else 'FAIL'}")
            del W_r, sim_r, apl_r
            torch.cuda.empty_cache()

    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    suite_a_out = {
        "suite": "suite_a_malecns_arc3a_replication",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0_a),
        "peak_vram_mb": peak_vram,
        "epg_mapping": "malecns_epg_eb_cols_rotated_plus4_mod8",
        "A1_compass": {
            "angles": angles_a1, "real_mean": mr_a1.tolist(), "shuf_mean": ms_a1.tolist(),
            "real_reps": real_rep, "shuf_reps": shuf_rep,
            "fit_real": fit_r, "fit_shuf": fit_s, "peak_vs_shuf": w_a1,
            "gate_G_A3_1_MC": "PASS" if g_a1_mc else "FAIL",
        },
        "A2_multimodal_3route": a2_report,
    }
    (OUT_DIR / "suite_a_malecns_arc3a_replication.json").write_text(json.dumps(suite_a_out, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=140)
    fig.suptitle("Suite A (G_A3_5) — MaleCNS v1.0 Cross-Sex Replication (Zero Backprop, Zero Direct FC2)", fontsize=11, fontweight="bold")
    ax[0].plot(angles_a1, mr_a1, "o-", color="#059669", lw=2, label=f"Real (R²={fit_r['r2']:.3f})")
    ax[0].plot(angles_a1, ms_a1, "s--", color="#94a3b8", lw=1.5, label="Shuffled EPG")
    ax[0].set_title(f"A1 Compass Curve (p={w_a1['p']:.2e})")
    ax[0].set_xlabel("EPG−FC2 Angle (°)")
    ax[0].set_ylabel("DNa02 L−R (Hz)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    rnames = list(a2_report.keys())
    deltas = [a2_report[k]["rew_vs_shk"]["delta"] for k in rnames]
    ax[1].bar(np.arange(len(rnames)), deltas, color=["#059669" if a2_report[k]["gate_G_A3_5"] == "PASS" else "#64748b" for k in rnames])
    ax[1].axhline(0, color="#111", lw=0.8)
    ax[1].set_xticks(np.arange(len(rnames)))
    ax[1].set_xticklabels([r.replace("_", "\n") for r in rnames], fontsize=7.5)
    ax[1].set_ylabel("Rew−Shk DNa02 (Hz)")
    ax[1].set_title("A2 Multimodal 3-Route Lesion")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "suite_a_malecns_arc3a_replication.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[Suite A DONE] {suite_a_out['wall_sec']:.1f} s | Peak VRAM: {peak_vram:.1f} MB")
    del pe_mc
    torch.cuda.empty_cache()
    return suite_a_out


def run_suite_b(fw: ConnectomeBundle, v7: dict, b_arena: int = 32) -> dict[str, Any]:
    print("=" * 96)
    print(f"SUITE B (G_A3_4): PURE ZERO-BRIDGE 2D EMBODIED ARENA (FlyWire v783, B={b_arena}, N={b_arena//4}/arm)")
    print("=" * 96)
    torch.cuda.reset_peak_memory_stats()
    t0_b = time.perf_counter()

    N_fw = fw.n_neurons
    d2l_fw, d2r_fw = int(v7["dna02_l"]), int(v7["dna02_r"])
    epg_fw_cols = {int(k): v for k, v in v7["epg_cols"].items()}
    hj_fw = {int(k): v for k, v in v7["hdelta"]["hDeltaJ_cols"].items()}
    hcg_fw = {
        c: (
            list(v7["hdelta"]["hDeltaH_cols"].get(str(c), []))
            + list(v7["hdelta"]["hDeltaC_cols"].get(str(c), []))
            + list(v7["hdelta"]["hDeltaG_cols"].get(str(c), []))
        )
        for c in range(8)
    }
    all_fc2_fw = sorted(set(i for v in v7["fc2_cols"].values() for i in v))

    oA_L, oA_R = v7["odor_a"]["L"], v7["odor_a"]["R"]
    oB_L, oB_R = v7["odor_b"]["L"], v7["odor_b"]["R"]
    vis_L_fw, vis_R_fw = v7["vis_l"], v7["vis_r"]

    kc_m_fw = np.zeros(N_fw, dtype=bool)
    kc_m_fw[fw.kc_idx] = True
    mb_m_fw = np.zeros(N_fw, dtype=bool)
    mb_m_fw[fw.mbon_idx] = True
    pm_fw = kc_m_fw[fw.pre_arr] & mb_m_fw[fw.post_arr]
    W_f_fw = _build_csr_from_arrays(fw.pre_arr, fw.post_arr, fw.cnt_arr, fw.w_syn, N_fw, ~pm_fw, DEVICE)
    pe_fw = PlasticEdgeSet(
        torch.from_numpy(fw.pre_arr[pm_fw].astype(np.int64)).to(DEVICE),
        torch.from_numpy(fw.post_arr[pm_fw].astype(np.int64)).to(DEVICE),
        torch.from_numpy((fw.cnt_arr[pm_fw] * fw.w_syn).astype(np.float32)).to(DEVICE),
        b_arena,
    )

    # Pre-build sparse Poisson channel map (ZERO direct FC2 drive!)
    all_epg_fw = sorted(set(i for v in epg_fw_cols.values() for i in v))
    all_hcg_fw = sorted(set(i for v in hcg_fw.values() for i in v))
    all_hj_fw = sorted(set(i for v in hj_fw.values() for i in v))
    all_poi_b = sorted(set(
        oA_L + oA_R + oB_L + oB_R + vis_L_fw + vis_R_fw
        + all_epg_fw + all_hcg_fw + all_hj_fw
        + fw.sugar_idx + fw.bitter_idx + fw.pam_dan_top40 + fw.ppl1_dan_idx
    ))
    assert len(set(all_poi_b) & set(all_fc2_fw)) == 0, "ZERO direct Poisson allowed on FC2!"
    bpos = {i: p for p, i in enumerate(all_poi_b)}
    poi_b_t = torch.tensor(all_poi_b, dtype=torch.int64, device=DEVICE)

    def _pt(lst):
        return torch.tensor([bpos[i] for i in lst], dtype=torch.int64, device=DEVICE)

    p_oAL, p_oAR, p_oBL, p_oBR = _pt(oA_L), _pt(oA_R), _pt(oB_L), _pt(oB_R)
    p_vis = _pt(vis_L_fw + vis_R_fw)
    p_sug, p_bit = _pt(fw.sugar_idx), _pt(fw.bitter_idx)
    p_pam, p_ppl1 = _pt(fw.pam_dan_top40), _pt(fw.ppl1_dan_idx)
    epg_pos_by_c = {c: _pt(epg_fw_cols[c]) for c in range(8)}
    hcg_pos_by_c = {c: _pt(hcg_fw[c]) for c in range(8) if hcg_fw[c]}
    hj_pos_by_c = {c: _pt(hj_fw[c]) for c in range(8) if hj_fw[c]}
    fwd_t_fw = torch.tensor(FWD_DN_V783, dtype=torch.int64, device=DEVICE)
    pam_dom_t = torch.tensor(fw.pam_dom_idx, dtype=torch.int64, device=DEVICE)
    ppl1_dom_t = torch.tensor(fw.ppl1_dom_idx, dtype=torch.int64, device=DEVICE)

    K_B = b_arena // 4
    AR_ARMS = ["frozen", "keyed_bidir_nogate", "keyed_valence_pe", "keyed_local_mbon_pe"]
    pol_b = [a for a in AR_ARMS for _ in range(K_B)]
    # Counterbalance Clone-0 / Clone-1 inside each 8-fly arm:
    # Even local lanes (0,2,4,6): Stage 1 A=Sugar/B=Bitter, Stage 2 swapped
    # Odd  local lanes (1,3,5,7): Stage 1 B=Sugar/A=Bitter, Stage 2 swapped
    is_clone0 = torch.tensor([(b % K_B) % 2 == 0 for b in range(b_arena)], dtype=torch.bool, device=DEVICE)

    sim_b = LIFSimulator(N_fw, b_arena, W_f_fw, LIFParams(w_syn=0.275, t_delay=1.8), pe_fw, DEVICE, seed=42)
    apl_b = GradedAPLFeedback(
        N_fw, b_arena, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
        0.275, 0.002, 5.0, 0.1, DEVICE,
    )
    mb_b = MBKeyedPlasticity(
        pe_fw, N_fw, fw.pam_dan_top40, fw.ppl1_dan_idx, fw.pam_dom_idx, fw.ppl1_dom_idx,
        pol_b, d_pam_base=0.05, d_ppl1_base=0.10,
    )
    hom_b = SoftEINormBank(pe_fw, N_fw, alpha_norm=0.5, active_mask=[p != "frozen" for p in pol_b])

    col_angles = torch.arange(8, dtype=torch.float32, device=DEVICE) * (math.pi / 4.0)

    def _fill_cx_coaligned(rbuf: torch.Tensor, theta_rad: torch.Tensor) -> None:
        """Drive EPG(theta) and hDelta_HCG(theta)+hDeltaJ(theta) CO-ALIGNED (0° neutral offset, ZERO direct FC2)."""
        for c in range(8):
            w_bump = (0.5 * (1.0 + torch.cos(col_angles[c] - theta_rad))) ** 2
            e_r = 2.0 + 138.0 * w_bump
            rbuf[epg_pos_by_c[c], :] = e_r.unsqueeze(0)
            if c in hcg_pos_by_c:
                rbuf[hcg_pos_by_c[c], :] = e_r.unsqueeze(0)
            if c in hj_pos_by_c:
                rbuf[hj_pos_by_c[c], :] = (20.0 * w_bump).unsqueeze(0)

    @torch.no_grad()
    def _calib_b(pl, pr, sd) -> float:
        sim_b.reset_state()
        apl_b.reset()
        sim_b.rng.manual_seed(sd)
        rb = torch.zeros((len(all_poi_b), b_arena), device=DEVICE)
        rb[pl, :] = 110.0
        rb[pr, :] = 110.0
        rb[p_vis, :] = 100.0
        _fill_cx_coaligned(rb, torch.zeros(b_arena, device=DEVICE))
        sim_b.ref_steps_nb.index_copy_(0, poi_b_t, torch.where(rb > 0.0, torch.zeros_like(rb, dtype=torch.int32), torch.full_like(rb, sim_b.params.ref_steps, dtype=torch.int32)))
        prob = (rb * 0.0001).clamp(0.0, 1.0)
        cl = torch.zeros(b_arena, device=DEVICE)
        cr = torch.zeros(b_arena, device=DEVICE)
        for _ in range(8000):
            apl_b.inject_into_g(sim_b.g)
            spk = sim_b.step(poi_b_t, prob)
            apl_b.update(spk)
            cl.add_(spk[d2l_fw].float())
            cr.add_(spk[d2r_fw].float())
        return float((cl - cr).mean().item() / 0.8)

    @torch.no_grad()
    def _run_mbon_probe(sd: int, dur_ms: float = 500.0) -> dict[str, list[float]]:
        n_steps = int(round(dur_ms / sim_b.params.dt))
        t_sec = dur_ms / 1000.0
        n_p, n_l = int(pam_dom_t.numel()), int(ppl1_dom_t.numel())
        scores: dict[str, list[float]] = {}
        for ci, (cname, pl, pr) in enumerate([("Odor_A", p_oAL, p_oAR), ("Odor_B", p_oBL, p_oBR)]):
            sim_b.reset_state()
            apl_b.reset()
            sim_b.rng.manual_seed(sd + 37 * ci)
            rb = torch.zeros((len(all_poi_b), b_arena), device=DEVICE)
            rb[pl, :] = 110.0
            rb[pr, :] = 110.0
            rb[p_vis, :] = 100.0
            _fill_cx_coaligned(rb, torch.zeros(b_arena, device=DEVICE))
            sim_b.ref_steps_nb.index_copy_(0, poi_b_t, torch.where(rb > 0.0, torch.zeros_like(rb, dtype=torch.int32), torch.full_like(rb, sim_b.params.ref_steps, dtype=torch.int32)))
            prob = (rb * 0.0001).clamp(0.0, 1.0)
            cp = torch.zeros(b_arena, device=DEVICE)
            cl = torch.zeros(b_arena, device=DEVICE)
            for _ in range(n_steps):
                apl_b.inject_into_g(sim_b.g)
                spk = sim_b.step(poi_b_t, prob)
                apl_b.update(spk)
                sf = spk.float()
                cp.add_(sf.index_select(0, pam_dom_t).sum(0))
                cl.add_(sf.index_select(0, ppl1_dom_t).sum(0))
            rp = cp / (n_p * t_sec)
            rl = cl / (n_l * t_sec)
            scores[cname] = [float(x) for x in ((rl - rp) / (rl + rp + 1.0)).cpu().tolist()]
        return scores

    bias_oA = _calib_b(p_oAL, p_oAR, 801)
    bias_oB = _calib_b(p_oBL, p_oBR, 802)
    print(f"Symmetric DNa02 L-bias (110/110 + vis100 + co-aligned EPG/hDelta): Odor_A={bias_oA:+.2f} Hz | Odor_B={bias_oB:+.2f} Hz")

    AR_R, SIGMA, CORE_R, ANT_SPAN, ANT_ANG = 85.0, 28.0, 26.0, 10.0, math.radians(45.0)
    CTRL_MS, CTRL_STEPS, DT_S = 20.0, 200, 0.020
    K_TURN, V_BASE, R_FWD_REF = 0.14, 24.0, 35.0
    DEC_DN, ALP_DN = math.exp(-0.1 / 100.0), 1000.0 / 100.0
    rbuf_b = torch.zeros((len(all_poi_b), b_arena), device=DEVICE)

    @torch.no_grad()
    def _run_zero_bridge_stage(dur_ms: float, a_is_sugar_vec: torch.Tensor, us_on: bool, seed_v: int, desc: str) -> dict[str, Any]:
        ar_rng = torch.Generator(device=DEVICE).manual_seed(seed_v)
        x = torch.zeros(b_arena, device=DEVICE)
        y = torch.zeros(b_arena, device=DEVICE)
        theta = torch.rand(b_arena, generator=ar_rng, device=DEVICE) * (2.0 * math.pi) - math.pi
        sim_b.reset_state()
        apl_b.reset()
        sim_b.rng.manual_seed(seed_v)
        mb_b.reset_traces()
        rL = torch.zeros(b_arena, device=DEVICE)
        rR = torch.zeros(b_arena, device=DEVICE)
        rF = torch.zeros(b_arena, device=DEVICE)
        cntA = torch.zeros(b_arena, device=DEVICE)
        cntB = torch.zeros(b_arena, device=DEVICE)
        n_ctrl = int(round(dur_ms / CTRL_MS))
        sg = 0
        xs_hist = np.zeros((n_ctrl + 1, b_arena), dtype=np.float32)
        ys_hist = np.zeros((n_ctrl + 1, b_arena), dtype=np.float32)
        xs_hist[0] = 0.0
        ys_hist[0] = 0.0

        a_sug_f = a_is_sugar_vec.float()
        ref_val_i = sim_b.params.ref_steps
        for ci in _tqdm(range(n_ctrl), desc=desc, leave=False):
            lx = x + ANT_SPAN * torch.cos(theta + ANT_ANG)
            ly = y + ANT_SPAN * torch.sin(theta + ANT_ANG)
            rx = x + ANT_SPAN * torch.cos(theta - ANT_ANG)
            ry = y + ANT_SPAN * torch.sin(theta - ANT_ANG)
            cAL = torch.exp(-((lx + 35.0) ** 2 + ly ** 2) / (2.0 * SIGMA ** 2))
            cAR = torch.exp(-((rx + 35.0) ** 2 + ry ** 2) / (2.0 * SIGMA ** 2))
            cBL = torch.exp(-((lx - 35.0) ** 2 + ly ** 2) / (2.0 * SIGMA ** 2))
            cBR = torch.exp(-((rx - 35.0) ** 2 + ry ** 2) / (2.0 * SIGMA ** 2))
            inA = ((x + 35.0) ** 2 + y ** 2) <= CORE_R ** 2
            inB = ((x - 35.0) ** 2 + y ** 2) <= CORE_R ** 2
            cntA.add_(inA.float())
            cntB.add_(inB.float())
            rbuf_b.zero_()
            rbuf_b[p_oAL, :] = cAL * 180.0
            rbuf_b[p_oAR, :] = cAR * 180.0
            rbuf_b[p_oBL, :] = cBL * 180.0
            rbuf_b[p_oBR, :] = cBR * 180.0
            rbuf_b[p_vis, :] = 100.0
            _fill_cx_coaligned(rbuf_b, theta)
            if us_on:
                inAf = inA.float()
                inBf = inB.float()
                sug_h = a_sug_f * inAf + (1.0 - a_sug_f) * inBf
                bit_h = (1.0 - a_sug_f) * inAf + a_sug_f * inBf
                rbuf_b[p_sug, :] += sug_h * 100.0
                rbuf_b[p_pam, :] += sug_h * 150.0
                rbuf_b[p_bit, :] += bit_h * 100.0
                rbuf_b[p_ppl1, :] += bit_h * 150.0
            sim_b.ref_steps_nb.index_copy_(
                0, poi_b_t,
                torch.where(rbuf_b > 0.0, torch.zeros_like(rbuf_b, dtype=torch.int32), torch.full_like(rbuf_b, ref_val_i, dtype=torch.int32)),
            )
            prob = (rbuf_b * 0.0001).clamp(0.0, 1.0)
            for _s in range(CTRL_STEPS):
                sg += 1
                apl_b.inject_into_g(sim_b.g)
                spk = sim_b.step(poi_b_t, prob)
                apl_b.update(spk)
                sf = spk.float()
                rL.mul_(DEC_DN).add_(sf[d2l_fw], alpha=ALP_DN)
                rR.mul_(DEC_DN).add_(sf[d2r_fw], alpha=ALP_DN)
                rF.mul_(DEC_DN).add_(sf.index_select(0, fwd_t_fw).mean(0), alpha=ALP_DN)
                if us_on:
                    mb_b.update(spk)
                    hom_b.apply(sg)
            # PURE NATIVE DNa02 (L - R) STEERING — ZERO READOUT BRIDGE (steer_mbon = 0.0!)
            cAm = 0.5 * (cAL + cAR)
            cBm = 0.5 * (cBL + cBR)
            ctot = cAm + cBm + 1e-6
            b_off = (cAm * bias_oA + cBm * bias_oB) / ctot
            om = K_TURN * ((rL - rR) - b_off * ctot.clamp(0.0, 1.0))
            spd = V_BASE * (0.35 + 0.65 * (rF / R_FWD_REF)).clamp(0.15, 1.8)
            theta = theta + om * DT_S + torch.randn(b_arena, generator=ar_rng, device=DEVICE) * (0.35 * math.sqrt(DT_S))
            x = x + spd * torch.cos(theta) * DT_S
            y = y + spd * torch.sin(theta) * DT_S
            rad = torch.hypot(x, y)
            hit = rad > AR_R
            if bool(hit.any().item()):
                x = torch.where(hit, x * (AR_R / rad.clamp(min=1e-6)), x)
                y = torch.where(hit, y * (AR_R / rad.clamp(min=1e-6)), y)
                theta = torch.where(hit, theta + math.pi, theta)
            xs_hist[ci + 1] = x.cpu().numpy()
            ys_hist[ci + 1] = y.cpu().numpy()

        fA = (cntA / n_ctrl).cpu().numpy()
        fB = (cntB / n_ctrl).cpu().numpy()
        a_np = a_is_sugar_vec.cpu().numpy()
        pi = np.where(a_np, fA - fB, fB - fA) / (fA + fB + 1e-6)
        return {
            "frac_A": fA.tolist(), "frac_B": fB.tolist(), "rew_pi": pi.tolist(),
            "x_hist": xs_hist, "y_hist": ys_hist,
        }

    # Exact eghh03 rigor: Forage -> Probe -> Clean Choice Test (us_on=False) -> Swap Forage -> Probe -> Clean Choice Test
    s1_forage = _run_zero_bridge_stage(6000.0, is_clone0, True, 2001, "Suite B S1 Forage (6s, US ON)")
    p1 = _run_mbon_probe(2501, 500.0)
    s1_test = _run_zero_bridge_stage(6000.0, is_clone0, False, 2801, "Suite B S1 Choice Test (6s, US OFF)")

    s2_forage = _run_zero_bridge_stage(6000.0, ~is_clone0, True, 3001, "Suite B S2 Rev Forage (6s, US ON)")
    p2 = _run_mbon_probe(3501, 500.0)
    s2_test = _run_zero_bridge_stage(6000.0, ~is_clone0, False, 3801, "Suite B S2 Rev Choice Test (6s, US OFF)")

    c0_np = is_clone0.cpu().numpy()
    p1_A = np.array(p1["Odor_A"]); p1_B = np.array(p1["Odor_B"])
    p2_A = np.array(p2["Odor_A"]); p2_B = np.array(p2["Odor_B"])
    mbon_acq_all = np.where(c0_np, p1_B - p1_A, p1_A - p1_B)  # positive = CS+ more appetitive than CS-
    mbon_rev_all = np.where(~c0_np, p2_B - p2_A, p2_A - p2_B)

    b_arms = {}
    print(f"\n{'Arm (N='+str(K_B)+', ZERO BRIDGE)':26s} | {'PI_T1':>7s} | {'PI_T2':>7s} | {'PI_F1':>7s} | {'PI_F2':>7s} | {'MB_Acq':>7s} | {'MB_Rev':>7s}")
    for ai, nm in enumerate(AR_ARMS):
        sl = slice(ai * K_B, (ai + 1) * K_B)
        t1 = np.array(s1_test["rew_pi"][sl]); t2 = np.array(s2_test["rew_pi"][sl])
        f1 = np.array(s1_forage["rew_pi"][sl]); f2 = np.array(s2_forage["rew_pi"][sl])
        ma = mbon_acq_all[sl]; mr = mbon_rev_all[sl]
        b_arms[nm] = {
            "pi_test1": t1.tolist(), "pi_test2": t2.tolist(),
            "pi_forage1": f1.tolist(), "pi_forage2": f2.tolist(),
            "mbon_acq": ma.tolist(), "mbon_rev": mr.tolist(),
            "pi_test1_mean": float(t1.mean()), "pi_test2_mean": float(t2.mean()),
            "pi_forage1_mean": float(f1.mean()), "pi_forage2_mean": float(f2.mean()),
            "mbon_acq_mean": float(ma.mean()), "mbon_rev_mean": float(mr.mean()),
            "frac_A_t1": float(np.mean(s1_test["frac_A"][sl])), "frac_B_t1": float(np.mean(s1_test["frac_B"][sl])),
            "frac_A_t2": float(np.mean(s2_test["frac_A"][sl])), "frac_B_t2": float(np.mean(s2_test["frac_B"][sl])),
        }
        print(f"  {nm:24s} | {t1.mean():+7.3f} | {t2.mean():+7.3f} | {f1.mean():+7.3f} | {f2.mean():+7.3f} | {ma.mean():+7.3f} | {mr.mean():+7.3f}")

    w_t1 = _welch_d(b_arms["keyed_local_mbon_pe"]["pi_test1"], b_arms["frozen"]["pi_test1"])
    w_t2 = _welch_d(b_arms["keyed_local_mbon_pe"]["pi_test2"], b_arms["frozen"]["pi_test2"])
    w_ma = _welch_d(b_arms["keyed_local_mbon_pe"]["mbon_acq"], b_arms["frozen"]["mbon_acq"])
    w_mr = _welch_d(b_arms["keyed_local_mbon_pe"]["mbon_rev"], b_arms["frozen"]["mbon_rev"])
    g_a3_4 = bool((w_t1["p"] < 0.01 and w_t1["delta"] > 0) and (w_t2["p"] < 0.01 and w_t2["delta"] > 0))
    print(f"[G_A3_4 Clean Choice] LM vs Frozen: T1 ΔPI={w_t1['delta']:+.3f} (p={w_t1['p']:.2e}) | T2 ΔPI={w_t2['delta']:+.3f} (p={w_t2['p']:.2e}) -> {'PASS' if g_a3_4 else 'FAIL'}")
    print(f"[G_A3_4 Underlying MBON] LM vs Frozen: Acq Δ={w_ma['delta']:+.3f} (p={w_ma['p']:.2e}) | Rev Δ={w_mr['delta']:+.3f} (p={w_mr['p']:.2e})")

    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    suite_b_out = {
        "suite": "suite_b_v783_zero_bridge_arena",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0_b),
        "peak_vram_mb": peak_vram,
        "B": b_arena, "N_per_arm": K_B,
        "steer_mbon_bridge": 0.0,
        "direct_fc2_poisson_hz": 0.0,
        "cx_drive_mode": "coaligned_epg_hdelta_theta_zero_offset",
        "counterbalanced_clones": True,
        "bias_oA": bias_oA, "bias_oB": bias_oB,
        "arms": b_arms,
        "welch_lm_vs_frozen_test1": w_t1,
        "welch_lm_vs_frozen_test2": w_t2,
        "welch_lm_vs_frozen_mbon_acq": w_ma,
        "welch_lm_vs_frozen_mbon_rev": w_mr,
        "gate_G_A3_4": "PASS" if g_a3_4 else "FAIL",
    }
    (OUT_DIR / "suite_b_v783_zero_bridge_arena.json").write_text(json.dumps(suite_b_out, indent=2), encoding="utf-8")

    # 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.5), dpi=140)
    fig.suptitle("Suite B (G_A3_4) — Zero-Bridge Closed-Loop 2D Arena (Native DNa02 + Co-Aligned EPG/hDelta)", fontsize=11.5, fontweight="bold")
    acol = {"frozen": "#64748b", "keyed_bidir_nogate": "#f59e0b", "keyed_valence_pe": "#2563eb", "keyed_local_mbon_pe": "#059669"}

    def _draw_bg(ax_t, title_t, swapped=False):
        ax_t.add_patch(plt.Circle((0, 0), AR_R, fill=False, color="#111827", lw=1.4))
        cA = "#dc2626" if swapped else "#059669"
        cB = "#059669" if swapped else "#dc2626"
        ax_t.add_patch(plt.Circle((-35, 0), CORE_R, color=cA, alpha=0.16, label="Odor A (Rew)" if not swapped else "Odor A (Pun)"))
        ax_t.add_patch(plt.Circle((35, 0), CORE_R, color=cB, alpha=0.16, label="Odor B (Pun)" if not swapped else "Odor B (Rew)"))
        ax_t.set_xlim(-98, 98); ax_t.set_ylim(-98, 98); ax_t.set_aspect("equal")
        ax_t.set_title(title_t, fontsize=10); ax_t.set_xlabel("x (mm)"); ax_t.set_ylabel("y (mm)")

    _draw_bg(axes[0, 0], "Clean Choice Test 1 Tracks (Clone-0: A=Rew, B=Pun)", swapped=False)
    _draw_bg(axes[0, 1], "Clean Choice Test 2 Tracks (Clone-0: B=NEW Rew, A=Pun)", swapped=True)
    for ai, nm in enumerate(AR_ARMS):
        for off in range(0, K_B, 2):  # Clone-0 lanes
            bi = ai * K_B + off
            axes[0, 0].plot(s1_test["x_hist"][:, bi], s1_test["y_hist"][:, bi], color=acol[nm], lw=1.1, alpha=0.8, label=nm if off == 0 else None)
            axes[0, 1].plot(s2_test["x_hist"][:, bi], s2_test["y_hist"][:, bi], color=acol[nm], lw=1.1, alpha=0.8, label=nm if off == 0 else None)
    axes[0, 0].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 0].legend(fontsize=7.2, loc="upper left")
    axes[0, 1].scatter([0], [0], color="#111", s=24, zorder=5); axes[0, 1].legend(fontsize=7.2, loc="upper left")

    xl = np.arange(len(AR_ARMS))
    axes[1, 0].bar(xl - 0.18, [b_arms[a]["pi_test1_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="Test 1 PI (US OFF)")
    axes[1, 0].bar(xl + 0.18, [b_arms[a]["pi_test2_mean"] for a in AR_ARMS], 0.36, color="#059669", label="Test 2 PI (US OFF)")
    axes[1, 0].axhline(0, color="#111", lw=0.8)
    axes[1, 0].set_xticks(xl); axes[1, 0].set_xticklabels(AR_ARMS, fontsize=8.0, rotation=10)
    axes[1, 0].set_ylabel("Behavioral Preference Index (PI)"); axes[1, 0].set_title("Behavioral Choice Tests (steer_mbon = 0.0)"); axes[1, 0].legend(); axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(xl - 0.18, [b_arms[a]["mbon_acq_mean"] for a in AR_ARMS], 0.36, color="#2563eb", label="MBON Acq (Probe 1)")
    axes[1, 1].bar(xl + 0.18, [b_arms[a]["mbon_rev_mean"] for a in AR_ARMS], 0.36, color="#7c3aed", label="MBON Rev (Probe 2)")
    axes[1, 1].axhline(0, color="#111", lw=0.8)
    axes[1, 1].set_xticks(xl); axes[1, 1].set_xticklabels(AR_ARMS, fontsize=8.0, rotation=10)
    axes[1, 1].set_ylabel("MBON Valence Score (CS− − CS+)"); axes[1, 1].set_title("Underlying MBON Plasticity (Probes 1 & 2)"); axes[1, 1].legend(); axes[1, 1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "suite_b_v783_zero_bridge_arena.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[Suite B DONE] {suite_b_out['wall_sec']:.1f} s | Peak VRAM: {peak_vram:.1f} MB")
    del W_f_fw, pe_fw, sim_b, apl_b, mb_b, hom_b
    torch.cuda.empty_cache()
    return suite_b_out


@torch.no_grad()
def _run_10b(
    bundle: ConnectomeBundle, lm_a: list[int], lm_b: list[int], er2: list[int], er4d: list[int], er4m: list[int],
    exr2: list[int], epg_cols: dict[int, list[int]], fc2_cols: dict[int, list[int]], d2l: int, d2r: int,
    label: str, lm_a_hz: float = 280.0, lm_b_hz: float = 160.0, target_a_col: int = 0, target_b_col: int = 4,
) -> dict[str, Any]:
    N, B, n_arm = bundle.n_neurons, 32, 8
    er_all = sorted(set(er2 + er4d + er4m))
    all_epg = sorted(set(i for v in epg_cols.values() for i in v))
    er_m = np.zeros(N, dtype=bool); er_m[er_all] = True
    epg_m = np.zeros(N, dtype=bool); epg_m[all_epg] = True
    pm = er_m[bundle.pre_arr] & epg_m[bundle.post_arr]
    W_f = _build_csr_from_arrays(bundle.pre_arr, bundle.post_arr, bundle.cnt_arr, bundle.w_syn, N, ~pm, DEVICE)
    pe = PlasticEdgeSet(
        torch.from_numpy(bundle.pre_arr[pm].astype(np.int64)).to(DEVICE),
        torch.from_numpy(bundle.post_arr[pm].astype(np.int64)).to(DEVICE),
        torch.from_numpy((bundle.cnt_arr[pm] * bundle.w_syn).astype(np.float32)).to(DEVICE),
        B,
    )
    assert float(pe.w_init.max().item()) <= 0.0, f"{label}: Expected all inhibitory ER->EPG edges!"
    mag_init = (-pe.w_init).unsqueeze(1).expand(-1, B).clone()
    lo, hi = (0.05 * (-pe.w_init)).unsqueeze(1), (3.0 * (-pe.w_init)).unsqueeze(1)
    uniq_er = sorted(set(int(x) for x in pe.pre_idx.cpu().numpy()))
    er2g = {idx: g for g, idx in enumerate(uniq_er)}
    pre_grp = torch.tensor([er2g[int(x)] for x in pe.pre_idx.cpu().numpy()], device=DEVICE)
    er_bud = torch.zeros((len(uniq_er), B), device=DEVICE)
    er_bud.scatter_add_(0, pre_grp.unsqueeze(1).expand(-1, B), mag_init)
    eta_v = torch.zeros(B, device=DEVICE); eta_v[n_arm:] = 0.015
    exr_on = torch.zeros(B, device=DEVICE); exr_on[:2 * n_arm] = 150.0; exr_on[3 * n_arm:] = 150.0
    sim = LIFSimulator(N, B, W_f, LIFParams(w_syn=bundle.w_syn, t_delay=1.8), pe, DEVICE, seed=42)
    er_t = torch.tensor(er_all, device=DEVICE)
    epg_t = torch.tensor(all_epg, device=DEVICE)
    exr_t = torch.tensor(exr2, device=DEVICE)
    ep_pos = {idx: p for p, idx in enumerate(all_epg)}
    er_pos = {idx: p for p, idx in enumerate(er_all)}
    pe_pre_p = torch.tensor([er_pos[int(u)] for u in pe.pre_idx.cpu().numpy()], device=DEVICE)
    pe_post_p = torch.tensor([ep_pos[int(v)] for v in pe.post_idx.cpu().numpy()], device=DEVICE)
    perms = [np.random.default_rng(42 + k).permutation(8).tolist() for k in range(n_arm)]
    alpha = 0.1 / 50.0
    inv_dt = 1000.0 / 0.1

    def _train(lm_idx, lm_hz, tgt_col, sd, tag):
        sim.rng.manual_seed(sd); sim.reset_state()
        p_m = torch.zeros((N, B), device=DEVICE)
        for i in lm_idx:
            p_m[i, :] = lm_hz
        for i in exr2:
            p_m[i, :] = exr_on
        tdeg = tgt_col * 45.0
        for c in range(8):
            r = _cos_bump(c, tdeg, 140.0, 0.0)
            for idx in epg_cols[c]:
                p_m[idx, :3 * n_arm] = r
        for k, pm_c in enumerate(perms):
            for c in range(8):
                r = _cos_bump(pm_c[c], tdeg, 140.0, 0.0)
                for idx in epg_cols[c]:
                    p_m[idx, 3 * n_arm + k] = r
        act = (p_m.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
        pi, pp = sim.configure_poisson_inputs(act, p_m[act].contiguous(), True)
        r_er = torch.zeros((len(er_all), B), device=DEVICE)
        r_ep = torch.zeros((len(all_epg), B), device=DEVICE)
        r_da = torch.zeros(B, device=DEVICE)
        for s in _tqdm(range(10000), desc=f"10B {label} Train {tag}", leave=False):
            spk = sim.step(pi, pp)
            r_er.mul_(1 - alpha).add_(spk.index_select(0, er_t).float(), alpha=alpha * inv_dt)
            r_ep.mul_(1 - alpha).add_(spk.index_select(0, epg_t).float(), alpha=alpha * inv_dt)
            r_da.mul_(1 - alpha).add_(spk.index_select(0, exr_t).float().mean(0), alpha=alpha * inv_dt)
            if (s + 1) % 100 == 0:
                dg = (r_da / 100.0).clamp(0.0, 1.5)
                ex = (r_er.index_select(0, pe_pre_p) - 5.0).clamp(min=0.0)
                pn = ex / (15.0 + ex)
                em = r_ep.mean(0, keepdim=True).clamp(min=1.0)
                pc = (r_ep.index_select(0, pe_post_p) - em) / (em + 20.0)
                mag = (-pe.weights - (eta_v * dg).unsqueeze(0) * pn * pc * (-pe.w_init).unsqueeze(1) * 5.0).clamp(min=lo, max=hi)
                sums = torch.zeros((len(uniq_er), B), device=DEVICE)
                sums.scatter_add_(0, pre_grp.unsqueeze(1).expand(-1, B), mag)
                mag = (mag * (er_bud / sums.clamp(min=1e-9)).index_select(0, pre_grp)).clamp(min=lo, max=hi)
                pe.weights.copy_(-mag)

    def _recall(lm_idx, lm_hz, tgt_deg, sd, tag):
        sim.rng.manual_seed(sd); sim.reset_state()
        p_m = torch.zeros((N, B), device=DEVICE)
        for i in lm_idx:
            p_m[i, :] = lm_hz
        for c in range(8):
            for idx in fc2_cols[c]:
                p_m[idx, :] = _cos_bump(c, 0.0, 100.0, 2.0)
        act = (p_m.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
        pi, pp = sim.configure_poisson_inputs(act, p_m[act].contiguous(), True)
        sc = torch.zeros((N, B), dtype=torch.int32, device=DEVICE)
        for _ in _tqdm(range(10000), desc=f"10B {label} Recall {tag}", leave=False):
            sim.g[epg_t, :] += 0.55
            sc.add_(sim.step(pi, pp).int())
        hz = sc.float().cpu().numpy()
        ang, R, _ = _decode_col_rates(hz, epg_cols)
        d2 = hz[d2l] - hz[d2r]
        out = {}
        for ai, nm in enumerate(["Frozen", "Trained_2Landmark", "No_ExR2_Gate", "Shuffled_EPG_Target"]):
            sl = slice(ai * n_arm, (ai + 1) * n_arm)
            mu = _circ_mean_deg(ang[sl])
            out[nm] = {
                "circ_mean_deg": mu, "abs_err_deg": abs(_wrap_err_deg(mu, tgt_deg)), "mean_R": float(R[sl].mean()),
                "cos_align": np.cos(np.radians(ang[sl] - tgt_deg)).tolist(), "mean_d2": float(d2[sl].mean()),
            }
        return out

    _train(lm_a, lm_a_hz, target_a_col, 100, "A")
    _train(lm_b, lm_b_hz, target_b_col, 200, "B")
    ra = _recall(lm_a, lm_a_hz, target_a_col * 45.0, 300, "A")
    rb = _recall(lm_b, lm_b_hz, target_b_col * 45.0, 400, "B")
    dw = float((((-pe.weights) - (-pe.w_init).unsqueeze(1)).abs() / (-pe.w_init).unsqueeze(1).clamp(min=1e-6))[:, n_arm:2 * n_arm].mean().item())
    dw_no_exr2 = float((((-pe.weights) - (-pe.w_init).unsqueeze(1)).abs() / (-pe.w_init).unsqueeze(1).clamp(min=1e-6))[:, 2 * n_arm:3 * n_arm].mean().item())
    sep = abs(_wrap_err_deg(ra["Trained_2Landmark"]["circ_mean_deg"], rb["Trained_2Landmark"]["circ_mean_deg"]))
    pa = _welch_d(ra["Trained_2Landmark"]["cos_align"], ra["Frozen"]["cos_align"])["p"]
    pb = _welch_d(rb["Trained_2Landmark"]["cos_align"], rb["Frozen"]["cos_align"])["p"]
    ok = (
        ra["Trained_2Landmark"]["abs_err_deg"] <= 30
        and rb["Trained_2Landmark"]["abs_err_deg"] <= 30
        and sep >= 120
        and pa < 1e-3
        and pb < 1e-3
    )
    print(f"  [10B {label:8s}] edges={int(pm.sum())} dW={dw:.3f} (noExR2={dw_no_exr2:.3f}) | A={ra['Trained_2Landmark']['circ_mean_deg']:+.1f}°(err={ra['Trained_2Landmark']['abs_err_deg']:.1f}°,R={ra['Trained_2Landmark']['mean_R']:.2f},p={pa:.2e}) | B={rb['Trained_2Landmark']['circ_mean_deg']:+.1f}°(err={rb['Trained_2Landmark']['abs_err_deg']:.1f}°,R={rb['Trained_2Landmark']['mean_R']:.2f},p={pb:.2e}) | Sep={sep:.1f}° -> {'PASS' if ok else 'FAIL'}")
    del W_f, pe, sim
    torch.cuda.empty_cache()
    return {
        "edges": int(pm.sum()), "dW": dw, "dW_no_exr2": dw_no_exr2,
        "A": ra, "B": rb, "sep_deg": sep, "p_A": pa, "p_B": pb, "gate_G_10B": "PASS" if ok else "FAIL",
    }


@torch.no_grad()
def _run_10c(
    bundle: ConnectomeBundle, hdab_cols: dict[int, list[int]], hdb_cols: dict[int, list[int]],
    pfnd_cols: dict[int, list[int]], fc2ab_cols: dict[int, list[int]], epg_cols: dict[int, list[int]],
    fb1h: list[int], d2l: int, d2r: int, label: str, tonic_g: float = 2.2,
) -> dict[str, Any]:
    N, B, n_arm = bundle.n_neurons, 32, 8
    all_hd = sorted(set(i for v in hdab_cols.values() for i in v))
    all_fc = sorted(set(i for v in fc2ab_cols.values() for i in v))
    hd_m = np.zeros(N, dtype=bool); hd_m[all_hd] = True
    fc_m = np.zeros(N, dtype=bool); fc_m[all_fc] = True
    pm = hd_m[bundle.pre_arr] & fc_m[bundle.post_arr]
    W_f = _build_csr_from_arrays(bundle.pre_arr, bundle.post_arr, bundle.cnt_arr, bundle.w_syn, N, ~pm, DEVICE)
    pe = PlasticEdgeSet(
        torch.from_numpy(bundle.pre_arr[pm].astype(np.int64)).to(DEVICE),
        torch.from_numpy(bundle.post_arr[pm].astype(np.int64)).to(DEVICE),
        torch.from_numpy((bundle.cnt_arr[pm] * bundle.w_syn).astype(np.float32)).to(DEVICE),
        B,
    )
    assert float(pe.w_init.min().item()) >= 0.0, f"{label}: Expected all excitatory hDelta->FC2AB edges!"
    gbud = pe.w_init.unsqueeze(1).expand(-1, B).sum(0, keepdim=True).clone()
    lo, hi = (0.05 * pe.w_init).unsqueeze(1), (3.0 * pe.w_init).unsqueeze(1)
    eta_v = torch.zeros(B, device=DEVICE); eta_v[n_arm:] = 0.05
    fb_on = torch.zeros(B, device=DEVICE); fb_on[:3 * n_arm] = 180.0
    p_w = torch.zeros((N, B), device=DEVICE)
    for i in fb1h:
        p_w[i, :] = fb_on
    for ai, ct in enumerate([1, 1, 5, 1]):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        ang = ct * 45.0
        for c in range(8):
            for idx in pfnd_cols.get(c, []):
                p_w[idx, sl] = _cos_bump(c, ang, 160.0, 0.0)
            for idx in hdb_cols.get(c, []):
                p_w[idx, sl] = _cos_bump(c, ang, 350.0, 0.0)
    act_w = (p_w.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    sim = LIFSimulator(N, B, W_f, LIFParams(w_syn=bundle.w_syn, t_delay=1.8), pe, DEVICE, seed=42)
    pi_w, pp_w = sim.configure_poisson_inputs(act_w, p_w[act_w].contiguous(), True)
    hd_t = torch.tensor(all_hd, device=DEVICE)
    fc_t = torch.tensor(all_fc, device=DEVICE)
    fb_t = torch.tensor(fb1h, device=DEVICE)
    hd_p = {i: p for p, i in enumerate(all_hd)}
    fc_p = {i: p for p, i in enumerate(all_fc)}
    pe_pre_p = torch.tensor([hd_p[int(u)] for u in pe.pre_idx.cpu().numpy()], device=DEVICE)
    pe_post_p = torch.tensor([fc_p[int(v)] for v in pe.post_idx.cpu().numpy()], device=DEVICE)
    r_hd = torch.zeros((len(all_hd), B), device=DEVICE)
    r_fc = torch.zeros((len(all_fc), B), device=DEVICE)
    r_da = torch.zeros(B, device=DEVICE)
    alpha = 0.1 / 100.0
    inv_dt = 1000.0 / 0.1
    for s in _tqdm(range(10000), desc=f"10C {label} Write", leave=False):
        spk = sim.step(pi_w, pp_w)
        r_hd.mul_(1 - alpha).add_(spk.index_select(0, hd_t).float(), alpha=alpha * inv_dt)
        r_fc.mul_(1 - alpha).add_(spk.index_select(0, fc_t).float(), alpha=alpha * inv_dt)
        r_da.mul_(1 - alpha).add_(spk.index_select(0, fb_t).float().mean(0), alpha=alpha * inv_dt)
        if (s + 1) % 100 == 0:
            dg = ((r_da - 50.0) / 100.0).clamp(0.0, 1.5)
            pv = r_hd.index_select(0, pe_pre_p)
            pm_v = r_hd.mean(0, keepdim=True).clamp(min=1.0)
            pp_v = (pv / (pm_v + 10.0)).clamp(min=0.0)
            fv = r_fc.index_select(0, pe_post_p)
            fm_v = r_fc.mean(0, keepdim=True).clamp(min=0.5)
            pc = (fv - fm_v) / (fm_v + 2.0)
            w = (pe.weights + (eta_v * dg).unsqueeze(0) * (pp_v * pc) * pe.w_init.unsqueeze(1) * 4.0).clamp(min=lo, max=hi)
            w = (w * (gbud / w.sum(0, keepdim=True).clamp(min=1e-9))).clamp(min=lo, max=hi)
            pe.weights.copy_(w)
    dw_rel = (pe.weights - pe.w_init.unsqueeze(1)).abs() / pe.w_init.unsqueeze(1).clamp(min=1e-6)
    p_r = torch.zeros((N, B), device=DEVICE)
    for c in range(8):
        for idx in epg_cols.get(c, []):
            p_r[idx, :] = _cos_bump(c, 3 * 45.0, 140.0, 2.0)
    act_r = (p_r.max(1).values > 0).nonzero(as_tuple=False).squeeze(1)
    sim.rng.manual_seed(542); sim.reset_state()
    pi_r, pp_r = sim.configure_poisson_inputs(act_r, p_r[act_r].contiguous(), True)
    sc = torch.zeros((N, B), dtype=torch.int32, device=DEVICE)
    for _ in _tqdm(range(10000), desc=f"10C {label} Recall", leave=False):
        sim.g[hd_t, :] += tonic_g
        sc.add_(sim.step(pi_r, pp_r).int())
    hz = sc.float().cpu().numpy()
    ang, R, fm = _decode_col_rates(hz, fc2ab_cols)
    d2 = hz[d2l] - hz[d2r]
    tgts = {"Frozen": 45.0, "Write_Col1": 45.0, "Write_Col5": -135.0, "No_FB1H_Ctrl": 45.0}
    arms = {}
    for ai, nm in enumerate(["Frozen", "Write_Col1", "Write_Col5", "No_FB1H_Ctrl"]):
        sl = slice(ai * n_arm, (ai + 1) * n_arm)
        mu = _circ_mean_deg(ang[sl])
        arms[nm] = {
            "dW": float(dw_rel[:, sl].mean().item()),
            "circ_mean_deg": mu, "abs_err_deg": abs(_wrap_err_deg(mu, tgts[nm])),
            "mean_R": float(R[sl].mean()), "mean_hz": float(fm[sl].mean()),
            "dna02_diff": d2[sl].tolist(), "mean_d2": float(d2[sl].mean()),
        }
    w15 = _welch_d(arms["Write_Col1"]["dna02_diff"], arms["Write_Col5"]["dna02_diff"])
    wnf = _welch_d(arms["No_FB1H_Ctrl"]["dna02_diff"], arms["Frozen"]["dna02_diff"])
    sep = abs(_wrap_err_deg(arms["Write_Col1"]["circ_mean_deg"], arms["Write_Col5"]["circ_mean_deg"]))
    ok = (
        arms["Write_Col1"]["abs_err_deg"] <= 35
        and arms["Write_Col5"]["abs_err_deg"] <= 35
        and sep >= 120
        and abs(w15["delta"]) >= 10
        and w15["p"] < 1e-3
        and wnf["p"] > 0.10
    )
    print(f"  [10C {label:8s}] edges={int(pm.sum())} | Col1={arms['Write_Col1']['circ_mean_deg']:+.1f}°(R={arms['Write_Col1']['mean_R']:.2f}) | Col5={arms['Write_Col5']['circ_mean_deg']:+.1f}°(R={arms['Write_Col5']['mean_R']:.2f}) | Sep={sep:.1f}° | ΔDNa02={w15['delta']:+.2f} Hz (d={w15['d']:+.2f}, p={w15['p']:.2e}) | NoFB1H dW={arms['No_FB1H_Ctrl']['dW']:.3f} -> {'PASS' if ok else 'FAIL'}")
    del W_f, pe, sim
    torch.cuda.empty_cache()
    return {
        "edges": int(pm.sum()), "arms": arms, "sep_deg": sep,
        "welch_1v5": w15, "welch_nf_fr": wnf, "gate_G_10C": "PASS" if ok else "FAIL",
    }


def run_suite_c(fw: ConnectomeBundle, v7: dict, mc: ConnectomeBundle, mc_pack: dict) -> dict[str, Any]:
    print("=" * 96)
    print("SUITE C: CROSS-SEX MOONSHOTS 10B (VISUAL COMPASS) & 10C (FB1H VECTOR WRITER) — v783 + MaleCNS")
    print("=" * 96)
    torch.cuda.reset_peak_memory_stats()
    t0_c = time.perf_counter()

    v7_10b, v7_10c = v7["m10b"], v7["m10c"]
    tb_v7 = v7_10b["tubu_by_subtype_side"]
    lmA_v7 = tb_v7["TuBu08"]["L"] + tb_v7["TuBu08"]["R"]
    lmB_v7 = tb_v7["TuBu09,TuBu10"]["L"] + tb_v7["TuBu09,TuBu10"]["R"]
    fc2ab_v7_cols = {
        int(c): [i for i in v if fw.id_to_ct.get(fw.ids[i], "") in ("FC2A", "FC2B")]
        for c, v in v7["fc2_cols"].items()
    }
    c1_v7 = _run_10b(
        fw, lmA_v7, lmB_v7, v7_10b["er2"]["L"] + v7_10b["er2"]["R"], v7_10b["er4d"]["L"] + v7_10b["er4d"]["R"],
        v7_10b["er4m"]["L"] + v7_10b["er4m"]["R"], v7_10b["exr2"]["L"] + v7_10b["exr2"]["R"],
        {int(k): v for k, v in v7["epg_cols"].items()}, {int(k): v for k, v in v7["fc2_cols"].items()},
        int(v7["dna02_l"]), int(v7["dna02_r"]), "v783",
    )
    c2_v7 = _run_10c(
        fw, {int(k): v for k, v in v7["hdelta"]["hDelta_ab_pool_cols"].items()},
        {int(k): v for k, v in v7_10c["hdeltab_cols"].items()},
        {int(k): v for k, v in v7_10c["pfnd_cols_pb"].items()},
        fc2ab_v7_cols, {int(k): v for k, v in v7["epg_cols"].items()},
        v7_10c["fb1h"]["L"] + v7_10c["fb1h"]["R"], int(v7["dna02_l"]), int(v7["dna02_r"]), "v783", tonic_g=2.2,
    )

    epg_mc_cols = get_verified_malecns_epg_cols(mc_pack)
    fc2ab_mc_cols = {
        int(c): list(mc_pack["m10c"]["fc2a_cols"][str(c)]) + list(mc_pack["m10c"]["fc2b_cols"][str(c)])
        for c in range(8)
    }
    mc_10b, mc_10c = mc_pack["m10b"], mc_pack["m10c"]
    tb_mc = mc_10b["tubu"]
    lmA_mc = tb_mc["TuBu08"]["L"] + tb_mc["TuBu08"]["R"]
    lmB_mc = tb_mc["TuBu09"]["L"] + tb_mc["TuBu09"]["R"] + tb_mc["TuBu10"]["L"] + tb_mc["TuBu10"]["R"]
    hdab_mc_cols = {c: list(mc_pack["hdeltaj_cols"][str(c)]) + list(mc_pack["hdelta_hcg_cols"][str(c)]) for c in range(8)}
    c1_mc = _run_10b(
        mc, lmA_mc, lmB_mc, mc_10b["er2"]["L"] + mc_10b["er2"]["R"], mc_10b["er4d"]["L"] + mc_10b["er4d"]["R"],
        mc_10b["er4m"]["L"] + mc_10b["er4m"]["R"], mc_10b["exr2"]["L"] + mc_10b["exr2"]["R"],
        epg_mc_cols, fc2ab_mc_cols, int(mc_pack["dna02_l"]), int(mc_pack["dna02_r"]), "MaleCNS",
    )
    c2_mc = _run_10c(
        mc, hdab_mc_cols, {int(k): v for k, v in mc_10c["hdeltab_cols"].items()},
        {int(k): v for k, v in mc_10c["pfnd_cols_pb"].items()}, fc2ab_mc_cols, epg_mc_cols,
        mc_10c["fb1h"]["L"] + mc_10c["fb1h"]["R"], int(mc_pack["dna02_l"]), int(mc_pack["dna02_r"]), "MaleCNS", tonic_g=2.2,
    )

    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    suite_c_out = {
        "suite": "suite_c_cross_sex_moonshots_10b_10c",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_sec": float(time.perf_counter() - t0_c),
        "peak_vram_mb": peak_vram,
        "10B_v783": c1_v7, "10B_MaleCNS": c1_mc, "10C_v783": c2_v7, "10C_MaleCNS": c2_mc,
    }
    (OUT_DIR / "suite_c_cross_sex_moonshots_10b_10c.json").write_text(json.dumps(suite_c_out, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), subplot_kw={"projection": "polar"}, dpi=140)
    fig.suptitle("Suite C — Cross-Sex Moonshots 10B (Visual Compass) & 10C (FB1H Goal Writer)", fontsize=11, fontweight="bold")
    for lbl, r, col in [
        ("v783 A", c1_v7["A"], "#2563eb"), ("v783 B", c1_v7["B"], "#60a5fa"),
        ("MC A", c1_mc["A"], "#059669"), ("MC B", c1_mc["B"], "#34d399"),
    ]:
        axes[0].plot([0, math.radians(r["Trained_2Landmark"]["circ_mean_deg"])], [0, r["Trained_2Landmark"]["mean_R"]], lw=2.5, marker="o", color=col, label=lbl)
    axes[0].set_title("10B Stored Landmarks (tgt 0° vs −180°)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    for lbl, r, col in [
        ("v783 C1", c2_v7["arms"]["Write_Col1"], "#2563eb"), ("v783 C5", c2_v7["arms"]["Write_Col5"], "#60a5fa"),
        ("MC C1", c2_mc["arms"]["Write_Col1"], "#059669"), ("MC C5", c2_mc["arms"]["Write_Col5"], "#34d399"),
    ]:
        axes[1].plot([0, math.radians(r["circ_mean_deg"])], [0, r["mean_R"]], lw=2.5, marker="o", color=col, label=lbl)
    axes[1].set_title("10C Stored Food Vector (tgt +45° vs −135°)")
    axes[1].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "suite_c_cross_sex_moonshots_10b_10c.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[Suite C DONE] {suite_c_out['wall_sec']:.1f} s | Peak VRAM: {peak_vram:.1f} MB")
    return suite_c_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Arc 3A Phase 3 Local RTX 5070 Ti Runner")
    ap.add_argument("--suites", type=str, default="A,B,C", help="Comma-separated suites to run (A,B,C)")
    ap.add_argument("--b-arena", type=int, default=32, help="Batch size for Suite B (multiple of 4)")
    args = ap.parse_args()

    suites = [s.strip().upper() for s in args.suites.split(",") if s.strip()]
    assert all(s in ("A", "B", "C") for s in suites), f"Invalid suites: {suites}"
    assert args.b_arena % 4 == 0 and args.b_arena >= 4

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    print("=" * 96)
    print("ARC 3A PHASE 3 — LOCAL RTX RUNNER (ZERO DOWNLOAD, ZERO COLAB, ZERO BACKPROP)")
    print("=" * 96)
    print(f"PyTorch: {torch.__version__} | GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/(1024**3):.1f} GB")
    print(f"Suites: {suites} | B_ARENA={args.b_arena} | OUT_DIR={OUT_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    packs = nb_builder._load_embedded_packs()
    v7_pack, mc_pack = packs["v783"], packs["malecns_v1"]

    t_all = time.perf_counter()
    fw = None
    mc = None
    results = {}

    if "A" in suites or "C" in suites:
        mc = load_malecns_v1_r2_floor5(MC_DIR, w_syn=0.320, min_weight=5.0)
        verify_landmarks(mc, mc_pack, "MaleCNS")
    if "B" in suites or "C" in suites:
        fw = load_flywire_v783(FW_DIR, w_syn=0.275)
        verify_landmarks(fw, v7_pack, "FlyWire_v783")

    if "A" in suites:
        results["A"] = run_suite_a(mc, mc_pack)
    if "B" in suites:
        results["B"] = run_suite_b(fw, v7_pack, b_arena=args.b_arena)
    if "C" in suites:
        results["C"] = run_suite_c(fw, v7_pack, mc, mc_pack)

    print("=" * 96)
    print(f"ALL REQUESTED SUITES COMPLETE in {(time.perf_counter() - t_all)/60.0:.1f} min -> {OUT_DIR}")
    print("=" * 96)
    if "A" in results:
        a = results["A"]
        print(f"  A1 (G_A3_1 MaleCNS Compass):          {a['A1_compass']['gate_G_A3_1_MC']} (R²={a['A1_compass']['fit_real']['r2']:.3f}, p={a['A1_compass']['peak_vs_shuf']['p']:.2e})")
        print(f"  A2 (G_A3_5 MaleCNS 3-Route Intact):   {a['A2_multimodal_3route']['Intact']['gate_G_A3_5']} (Δ={a['A2_multimodal_3route']['Intact']['rew_vs_shk']['delta']:+.2f} Hz, p={a['A2_multimodal_3route']['Intact']['rew_vs_shk']['p']:.2e})")
        print(f"  A2 (MaleCNS All_Valves_Ablated ctrl): {a['A2_multimodal_3route']['All_Valves_Ablated']['rew_vs_shk']['delta']:+.2f} Hz (p={a['A2_multimodal_3route']['All_Valves_Ablated']['rew_vs_shk']['p']:.2e})")
    if "B" in results:
        b = results["B"]
        print(f"  B  (G_A3_4 v783 Zero-Bridge Arena):   {b['gate_G_A3_4']} (T1 Δ={b['welch_lm_vs_frozen_test1']['delta']:+.3f} p={b['welch_lm_vs_frozen_test1']['p']:.2e}, T2 Δ={b['welch_lm_vs_frozen_test2']['delta']:+.3f} p={b['welch_lm_vs_frozen_test2']['p']:.2e})")
    if "C" in results:
        c = results["C"]
        print(f"  C1 (10B Visual Compass v783 / MC):    {c['10B_v783']['gate_G_10B']} (sep={c['10B_v783']['sep_deg']:.1f}°) / {c['10B_MaleCNS']['gate_G_10B']} (sep={c['10B_MaleCNS']['sep_deg']:.1f}°)")
        print(f"  C2 (10C FB1H Goal Writer v783 / MC):  {c['10C_v783']['gate_G_10C']} (Δ={c['10C_v783']['welch_1v5']['delta']:+.2f} Hz) / {c['10C_MaleCNS']['gate_G_10C']} (Δ={c['10C_MaleCNS']['welch_1v5']['delta']:+.2f} Hz)")

    zip_path = OUT_DIR / "arc3_phase3_rtx_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(OUT_DIR.glob("*")):
            if fn.suffix in (".json", ".png") and fn.is_file():
                zf.write(fn, arcname=fn.name)
    print(f"[OK] Bundled archive: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
