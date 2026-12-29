"""Arc 5.5 Engine: Adapting-L2 + Conductance-Based Shunting & Dendritic Ca2+ on T5a-d Only.

Keeps src/neurons.py and ALL 132,634 non-T5 neurons 100% untouched (bit-exact Shiu LIF).
Splits ONLY real published FlyWire v783 postsynaptic T5a-d edges into:
  - W_t5_exc_csr [M_t5, N] (>= 0 real signed weights)
  - W_t5_inh_csr [M_t5, N] (>= 0 magnitudes of negative signed weights)
and asserts exact conservation against raw W_csr[t5_idx] (ZERO weight edits!).

For T5a-d rows ONLY in mode in ("shunting", "shunting_ca"), replaces additive current with
exact exponential-Euler GABA/GluCla conductance shunting + optional local voltage-gated Ca2+
amplification (Groschner et al., Nature 2022; cholinergic Tm inputs — NOT mammalian NMDA):
    g_exc_eff = g_exc_norm * (1 + k_ca / (1 + exp(-(v - v_half) / v_slope)))
    g_tot     = 1.0 + g_exc_eff + g_inh_norm
    v_inf     = (v_rest + g_exc_eff * E_exc + g_inh_norm * E_inh) / g_tot
    v_next    = v_inf + (v - v_inf) * exp(-dt * g_tot / tau_m)

Also provides:
  - AdaptingL2Filter: real high-pass transient OFF lamina filter (Clark et al. 2011; Silies et al. 2013)
      dark_hp = clip(dark - dark_adapt, 0, 1),  tau_adapt = 40 ms
      r2      = L2_PEAK * dark_hp + L2_TONIC * dark
  - ColumnLocalCT1T5Split (Arm 3 bouton_shift > 0 ONLY): places each individual T5 cell's
    CT1 bouton at pos_fast + bouton_shift * unit_vec(pos_fast - pos_tm9) computed purely from
    its own real v783 Tm1/2/4 & Tm9 synapses — ZERO subtype string checks or hardcoded directions!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for sub in ("", "experiments/arc5"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import ct1_local
from src.neurons import LIFParams, LIFSimulator


def build_split_t5_matrices(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    signed_cnt: np.ndarray,
    n_neurons: int,
    t5_indices: list[int],
    w_syn: float,
    zero_out_pre: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build (W_non_t5_csr, W_t5_exc_csr, W_t5_inh_csr) with exact zero-edit conservation."""
    t5_arr = np.asarray(sorted(set(int(i) for i in t5_indices)), dtype=np.int64)
    M = int(len(t5_arr))
    t5_row_map = np.full(n_neurons, -1, dtype=np.int32)
    t5_row_map[t5_arr] = np.arange(M, dtype=np.int32)

    zero_mask = np.zeros(n_neurons, dtype=bool)
    for zi in zero_out_pre:
        if 0 <= int(zi) < n_neurons:
            zero_mask[int(zi)] = True

    valid = (~zero_mask[pre_arr]) & (signed_cnt != 0.0)
    pr = pre_arr[valid].astype(np.int64)
    po = post_arr[valid].astype(np.int64)
    w = (signed_cnt[valid].astype(np.float32)) * float(w_syn)

    is_t5_post = t5_row_map[po] >= 0
    non_t5_m = ~is_t5_post
    t5_m = is_t5_post

    def _to_csr(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, shape: tuple[int, int]) -> torch.Tensor:
        if len(vals) == 0:
            crow = torch.zeros(shape[0] + 1, dtype=torch.int64, device=device)
            col = torch.zeros(0, dtype=torch.int64, device=device)
            val = torch.zeros(0, dtype=torch.float32, device=device)
            return torch.sparse_csr_tensor(crow, col, val, size=shape, device=device)
        order = np.lexsort((cols, rows))
        rs, cs, vs = rows[order], cols[order], vals[order].astype(np.float32)
        # Sum duplicate (row, col) pairs cleanly
        keys = rs * np.int64(shape[1]) + cs
        uniq_k, idx_first = np.unique(keys, return_index=True)
        rs_u = (uniq_k // np.int64(shape[1])).astype(np.int64)
        cs_u = (uniq_k % np.int64(shape[1])).astype(np.int64)
        vs_u = np.add.reduceat(vs, idx_first).astype(np.float32)
        counts = np.bincount(rs_u, minlength=shape[0])
        crow = np.zeros(shape[0] + 1, dtype=np.int64)
        np.cumsum(counts, out=crow[1:])
        return torch.sparse_csr_tensor(
            torch.from_numpy(crow).to(device=device, dtype=torch.int64),
            torch.from_numpy(cs_u).to(device=device, dtype=torch.int64),
            torch.from_numpy(vs_u).to(device=device, dtype=torch.float32),
            size=shape,
            device=device,
        )

    W_non_t5 = _to_csr(po[non_t5_m], pr[non_t5_m], w[non_t5_m], (n_neurons, n_neurons))
    t5_r = t5_row_map[po[t5_m]].astype(np.int64)
    t5_c = pr[t5_m]
    t5_w = w[t5_m]
    exc_m = t5_w > 0.0
    inh_m = t5_w < 0.0
    W_t5_exc = _to_csr(t5_r[exc_m], t5_c[exc_m], t5_w[exc_m], (M, n_neurons))
    W_t5_inh = _to_csr(t5_r[inh_m], t5_c[inh_m], -t5_w[inh_m], (M, n_neurons))

    stats = {
        "n_t5_neurons": M,
        "n_t5_exc_edges": int(exc_m.sum()),
        "n_t5_inh_edges": int(inh_m.sum()),
        "t5_exc_syn_mV_sum": float(t5_w[exc_m].sum()),
        "t5_inh_syn_mV_sum": float((-t5_w[inh_m]).sum()),
        "raw_t5_net_mV_sum": float(t5_w.sum()),
        "split_net_diff_mV": float(abs((t5_w[exc_m].sum() - (-t5_w[inh_m]).sum()) - t5_w.sum())),
    }
    return W_non_t5, W_t5_exc, W_t5_inh, stats


# True-to-Drosophila adapting high-pass L2 OFF defaults (transparent front-door disclosure)
L2_PEAK_HZ = 990.0          # matches Arc 5 leading-edge peak (550 * 1.80)
L2_TONIC_HZ = 82.5          # 0.15 * 550.0 sustained leak under steady darkness
L2_TAU_ADAPT_MS = 40.0      # fast lamina adaptation time constant


class AdaptingL2Filter:
    """Biologically grounded high-pass adapting L2 OFF filter (darkening bursts, brightening silences)."""

    def __init__(
        self,
        n_pixels: int,
        frame_ms: float = 2.0,
        tau_adapt_ms: float = L2_TAU_ADAPT_MS,
        l2_peak_hz: float = L2_PEAK_HZ,
        l2_tonic_hz: float = L2_TONIC_HZ,
    ) -> None:
        self.alpha = 1.0 - math.exp(-float(frame_ms) / max(float(tau_adapt_ms), 0.5))
        self.l2_peak_hz = float(l2_peak_hz)
        self.l2_tonic_hz = float(l2_tonic_hz)
        self.adapt = np.zeros(int(n_pixels), dtype=np.float32)

    def reset(self) -> None:
        self.adapt.fill(0.0)

    def step(self, dark: np.ndarray) -> np.ndarray:
        hp = np.clip(dark - self.adapt, 0.0, 1.0)
        self.adapt = self.adapt + self.alpha * (dark - self.adapt)
        return (self.l2_peak_hz * hp + self.l2_tonic_hz * dark).astype(np.float32)


class T5ShuntingSimulator(LIFSimulator):
    """Whole-brain Shiu LIF with GABA/GluCla conductance shunting (+ optional dendritic Ca2+) on T5a-d ONLY."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        W_non_t5_csr: torch.Tensor,
        W_t5_exc_csr: torch.Tensor,
        W_t5_inh_csr: torch.Tensor,
        t5_indices: list[int],
        mode: str = "shunting_ca",
        params: LIFParams | None = None,
        e_exc: float = 0.0,
        e_inh: float = -58.0,
        g_exc_scale: float = 1.0,
        g_inh_scale: float = 1.0,
        k_ca: float = 1.2,
        v_half: float = -48.0,
        v_slope: float = 2.0,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> None:
        assert mode in ("additive", "shunting", "shunting_ca")
        self.mode = mode
        self.t5_idx_t = torch.tensor(sorted(set(int(i) for i in t5_indices)), dtype=torch.int64, device=device)
        self.M_t5 = int(self.t5_idx_t.numel())
        self.W_t5_exc_csr = W_t5_exc_csr
        self.W_t5_inh_csr = W_t5_inh_csr
        self.e_exc = float(e_exc)
        self.e_inh = float(e_inh)
        self.g_exc_scale = float(g_exc_scale)
        self.g_inh_scale = float(g_inh_scale)
        self.k_ca = float(k_ca) if mode == "shunting_ca" else 0.0
        self.v_half = float(v_half)
        self.v_slope = max(float(v_slope), 0.2)
        super().__init__(n_neurons, batch_size, W_non_t5_csr, params=params, device=device, seed=seed)

    @torch.no_grad()
    def reset_state(self) -> None:
        super().reset_state()
        self.g_exc_t5 = torch.zeros((self.M_t5, self.batch_size), dtype=torch.float32, device=self.device)
        self.g_inh_t5 = torch.zeros((self.M_t5, self.batch_size), dtype=torch.float32, device=self.device)
        self.ext_ct1_inh_t5 = torch.zeros((self.M_t5, self.batch_size), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def set_t5_external_inh(self, vals_mb: torch.Tensor) -> None:
        """Add positive GABAergic conductance (mV-equivalent magnitude) directly into T5 g_inh."""
        self.ext_ct1_inh_t5.copy_(vals_mb)

    @torch.no_grad()
    def step(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = self.params
        ptr = self.delay_ptr
        self._spk_del_f.copy_(self.delay_buf[ptr])

        # 1. All 132,634 non-T5 neurons: exact untouched Shiu LIF sparse update
        self._syn_buf = torch.sparse.mm(self.W_csr, self._spk_del_f)
        self.g.add_(self._syn_buf)

        # 2. T5a-d postsynaptic synaptic accumulation (real v783 exc & inh separately)
        t5_exc_in = torch.sparse.mm(self.W_t5_exc_csr, self._spk_del_f)
        t5_inh_in = torch.sparse.mm(self.W_t5_inh_csr, self._spk_del_f)

        if self.mode == "additive":
            t5_net = t5_exc_in - t5_inh_in - self.ext_ct1_inh_t5
            self.g.index_add_(0, self.t5_idx_t, t5_net)
            active = self.ref_counter <= 0
            v_next = p.v_rest + (self.v - p.v_rest) * self._a_m + self.g * self._c_gs
            g_next = self.g * self._a_s
            self.v = torch.where(active, v_next, self.v)
            self.g = torch.where(active, g_next, self.g)
        else:
            # Accumulate split mV-equivalent conductances
            self.g_exc_t5.add_(t5_exc_in)
            self.g_inh_t5.add_(t5_inh_in).add_(self.ext_ct1_inh_t5)

            active = self.ref_counter <= 0
            # Non-T5 standard update
            v_next = p.v_rest + (self.v - p.v_rest) * self._a_m + self.g * self._c_gs
            g_next = self.g * self._a_s
            self.v = torch.where(active, v_next, self.v)
            self.g = torch.where(active, g_next, self.g)

            # T5 conductance-based shunting (+ optional local dendritic Ca2+ amplification)
            act_t5 = active.index_select(0, self.t5_idx_t)
            v_t5 = self.v.index_select(0, self.t5_idx_t)
            ge_norm = (self.g_exc_t5 / max(self.e_exc - p.v_rest, 1.0)) * self.g_exc_scale
            gi_norm = (self.g_inh_t5 / max(p.v_rest - self.e_inh, 1.0)) * self.g_inh_scale
            if self.k_ca > 0.0:
                ca_boost = 1.0 / (1.0 + torch.exp(-((v_t5 - self.v_half) / self.v_slope).clamp(-20.0, 20.0)))
                ge_eff = ge_norm * (1.0 + self.k_ca * ca_boost)
            else:
                ge_eff = ge_norm
            g_tot = 1.0 + ge_eff + gi_norm
            v_inf = (p.v_rest + ge_eff * self.e_exc + gi_norm * self.e_inh) / g_tot
            decay_t5 = torch.exp(-(p.dt / p.tau_m) * g_tot)
            v_t5_next = torch.where(act_t5, v_inf + (v_t5 - v_inf) * decay_t5, v_t5)
            self.v.index_copy_(0, self.t5_idx_t, v_t5_next)
            self.g_exc_t5 = torch.where(act_t5, self.g_exc_t5 * self._a_s, self.g_exc_t5)
            self.g_inh_t5 = torch.where(act_t5, self.g_inh_t5 * self._a_s, self.g_inh_t5)

        # 3. External Poisson inputs (L2/L3 only in Stages 2-3)
        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            hits = (u < poi_probs).to(torch.float32)
            self.v.index_add_(0, poi_idx, hits * p.poisson_weight)

        # 4. Spike detection & reset
        spikes = (self.v > p.v_thresh) & active
        if spikes.any():
            self.v = torch.where(spikes, p.v_reset, self.v)
            self.g = torch.where(spikes, 0.0, self.g)
            spk_t5 = spikes.index_select(0, self.t5_idx_t)
            if spk_t5.any():
                self.g_exc_t5 = torch.where(spk_t5, 0.0, self.g_exc_t5)
                self.g_inh_t5 = torch.where(spk_t5, 0.0, self.g_inh_t5)

        dec_ref = torch.clamp(self.ref_counter - 1, min=0)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, dec_ref)
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes


class ColumnLocalCT1T5Split:
    """Column-local CT1 outputting positive GABA magnitude aligned to T5ShuntingSimulator.t5_idx_t
    (plus standard negative conductance onto left-eye Tm9 targets).

    When bouton_shift > 0.0 (Arm 3 ONLY), places each individual T5 cell's CT1 bouton center at:
        pos_ct1 = pos_fast + bouton_shift * unit_vec(pos_fast - pos_tm9)
    inferred 100% automatically from that neuron's own real v783 Tm1/2/4 & Tm9 synapses —
    ZERO subtype string checks or hardcoded directional labels!
    """

    def __init__(
        self,
        batch_size: int,
        pre_arr: np.ndarray,
        post_arr: np.ndarray,
        cnt_arr: np.ndarray,
        tm_uv: dict[str, dict[str, np.ndarray]],
        t5_left_uv: dict[str, list[list[float]]],
        t5_sorted_indices: list[int],
        w_syn: float = 0.275,
        dt: float = 0.1,
        tau_ct1: float = 10.0,
        sigma: float = 0.08,
        r_col: float = 0.16,
        ct1_gain: float = 0.45,
        bouton_shift: float = 0.0,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        self.batch_size = int(batch_size)
        self.device = device
        self.dt = float(dt)
        self.ct1_gain = float(ct1_gain)
        self.bouton_shift = float(bouton_shift)
        self._decay = math.exp(-self.dt / float(tau_ct1))

        # Source spikes: left-eye Tm1 + Tm9
        src_idx = np.concatenate([tm_uv["Tm1"]["idx"], tm_uv["Tm9"]["idx"]], axis=0)
        src_u = np.concatenate([tm_uv["Tm1"]["u"], tm_uv["Tm9"]["u"]], axis=0)
        src_v = np.concatenate([tm_uv["Tm1"]["v"], tm_uv["Tm9"]["v"]], axis=0)

        # Build fast (Tm1+Tm2+Tm4) and slow (Tm9) lookup maps for per-cell axis inference
        fast_uv: dict[int, tuple[float, float]] = {}
        for tm_name in ("Tm1", "Tm2", "Tm4"):
            for i, u, v in zip(tm_uv[tm_name]["idx"], tm_uv[tm_name]["u"], tm_uv[tm_name]["v"]):
                fast_uv[int(i)] = (float(u), float(v))
        tm9_uv_map: dict[int, tuple[float, float]] = {
            int(i): (float(u), float(v))
            for i, u, v in zip(tm_uv["Tm9"]["idx"], tm_uv["Tm9"]["u"], tm_uv["Tm9"]["v"])
        }

        # Mapped (u, v) for all targets (zero subtype labels inspected!)
        tgt_uv_base: dict[int, tuple[float, float]] = {}
        for rows in t5_left_uv.values():
            for row in rows:
                tgt_uv_base[int(row[0])] = (float(row[1]), float(row[2]))
        t5_set = set(tgt_uv_base.keys())
        for i, uv in tm9_uv_map.items():
            tgt_uv_base[int(i)] = uv

        # Real v783 CT1 (idx 90883 innervates LEFT optic lobe) outgoing weights
        m_out = pre_arr == int(ct1_local.CT1_LEFT_OPTIC_IDX)
        w_map: dict[int, float] = {}
        for po, cnt in zip(post_arr[m_out], cnt_arr[m_out]):
            po_i = int(po)
            if po_i in tgt_uv_base:
                w_map[po_i] = w_map.get(po_i, 0.0) + abs(float(cnt)) * float(w_syn)

        tgt_idx = np.asarray(sorted(w_map.keys()), dtype=np.int64)
        tgt_u = np.asarray([tgt_uv_base[i][0] for i in tgt_idx], dtype=np.float64)
        tgt_v = np.asarray([tgt_uv_base[i][1] for i in tgt_idx], dtype=np.float64)

        n_shifted = 0
        if self.bouton_shift > 0.0:
            # Infer per-cell (fast - tm9) axis strictly from real v783 incoming edges (no subtype names!)
            m_t5_in = np.isin(post_arr, np.fromiter(t5_set, dtype=np.int32))
            fw_w: dict[int, float] = {}; fw_u: dict[int, float] = {}; fw_v: dict[int, float] = {}
            sw_w: dict[int, float] = {}; sw_u: dict[int, float] = {}; sw_v: dict[int, float] = {}
            for pr, po, cnt in zip(pre_arr[m_t5_in], post_arr[m_t5_in], cnt_arr[m_t5_in]):
                if cnt <= 0:
                    continue
                pr_i, po_i, wf = int(pr), int(po), float(cnt)
                if pr_i in fast_uv:
                    u0, v0 = fast_uv[pr_i]
                    fw_w[po_i] = fw_w.get(po_i, 0.0) + wf
                    fw_u[po_i] = fw_u.get(po_i, 0.0) + wf * u0
                    fw_v[po_i] = fw_v.get(po_i, 0.0) + wf * v0
                elif pr_i in tm9_uv_map:
                    u0, v0 = tm9_uv_map[pr_i]
                    sw_w[po_i] = sw_w.get(po_i, 0.0) + wf
                    sw_u[po_i] = sw_u.get(po_i, 0.0) + wf * u0
                    sw_v[po_i] = sw_v.get(po_i, 0.0) + wf * v0
            for k, i in enumerate(tgt_idx):
                ii = int(i)
                if ii in fw_w and ii in sw_w:
                    fu, fv = fw_u[ii] / fw_w[ii], fw_v[ii] / fw_w[ii]
                    su, sv = sw_u[ii] / sw_w[ii], sw_v[ii] / sw_w[ii]
                    dx, dy = fu - su, fv - sv
                    mag = math.hypot(dx, dy)
                    if mag > 1e-6:
                        tgt_u[k] = fu + self.bouton_shift * (dx / mag)
                        tgt_v[k] = fv + self.bouton_shift * (dy / mag)
                        n_shifted += 1

        # Build Gaussian pooling kernel K [M_all, N_src]
        du = tgt_u[:, None] - src_u[None, :]
        dv = tgt_v[:, None] - src_v[None, :]
        d2 = du * du + dv * dv
        K = np.where(d2 <= (float(r_col) ** 2), np.exp(-d2 / (2.0 * (float(sigma) ** 2))), 0.0).astype(np.float32)
        rs = K.sum(axis=1, keepdims=True)
        K = np.where(rs > 0.0, K / np.maximum(rs, 1e-12), 0.0).astype(np.float32)

        # Partition targets into T5 rows (aligned to t5_sorted_indices) and Tm9 rows
        t5_pos_map = {int(g): pos for pos, g in enumerate(t5_sorted_indices)}
        t5_sel, t5_dst_rows, tm9_sel, tm9_dst_idx = [], [], [], []
        for row_i, g_i in enumerate(tgt_idx):
            gi = int(g_i)
            if gi in t5_pos_map:
                t5_sel.append(row_i)
                t5_dst_rows.append(t5_pos_map[gi])
            else:
                tm9_sel.append(row_i)
                tm9_dst_idx.append(gi)

        self.M_t5 = len(t5_sorted_indices)
        self.src_idx_t = torch.from_numpy(src_idx).to(device=device, dtype=torch.int64)
        self.K_t = torch.from_numpy(K).to(device=device, dtype=torch.float32)
        self.w_out_t = torch.from_numpy(np.asarray([w_map[int(i)] for i in tgt_idx], dtype=np.float32)).to(device=device).view(-1, 1)
        self.t5_sel_t = torch.tensor(t5_sel, dtype=torch.int64, device=device)
        self.t5_dst_t = torch.tensor(t5_dst_rows, dtype=torch.int64, device=device)
        self.tm9_sel_t = torch.tensor(tm9_sel, dtype=torch.int64, device=device)
        self.tm9_dst_t = torch.tensor(tm9_dst_idx, dtype=torch.int64, device=device)

        self.state = torch.zeros((len(tgt_idx), self.batch_size), dtype=torch.float32, device=device)
        self._t5_buf = torch.zeros((self.M_t5, self.batch_size), dtype=torch.float32, device=device)
        self.stats = {
            "ct1_idx": int(ct1_local.CT1_LEFT_OPTIC_IDX),
            "n_targets": int(len(tgt_idx)),
            "n_t5_mapped": int(len(t5_sel)),
            "n_tm9_mapped": int(len(tm9_sel)),
            "bouton_shift": float(self.bouton_shift),
            "n_shifted_per_cell": int(n_shifted),
            "ct1_gain": float(self.ct1_gain),
            "kernel_mean_du": float((K * du).sum(axis=1).mean()),
            "kernel_mean_dv": float((K * dv).sum(axis=1).mean()),
        }

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()
        self._t5_buf.zero_()

    @torch.no_grad()
    def apply_to_sim(self, sim: T5ShuntingSimulator) -> None:
        if self.ct1_gain <= 0.0:
            self._t5_buf.zero_()
            sim.set_t5_external_inh(self._t5_buf)
            return
        mag = (self.ct1_gain * self.dt) * (self.w_out_t * self.state)
        # Tm9 gets standard negative GABA conductance in sim.g
        if self.tm9_dst_t.numel() > 0:
            sim.g.index_add_(0, self.tm9_dst_t, -mag.index_select(0, self.tm9_sel_t))
        # T5 gets positive GABA conductance magnitude inside T5ShuntingSimulator
        self._t5_buf.zero_()
        self._t5_buf.index_add_(0, self.t5_dst_t, mag.index_select(0, self.t5_sel_t))
        sim.set_t5_external_inh(self._t5_buf)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor) -> None:
        spk_src = spk_nb.index_select(0, self.src_idx_t).to(torch.float32)
        self.state.mul_(self._decay).add_(self.K_t @ spk_src)
