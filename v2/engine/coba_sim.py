"""Volume 2 Unified Biophysical SpMM Simulator (CUBA-exact, CUBA-legacy, COBA, Graded, ShakB).

Strict anti-cheat guarantees:
  - @torch.no_grad() everywhere (zero autograd / zero backpropagation).
  - Zero edits to frozen Volume 1 src/, experiments/arc1..9/, results/arc1..9/, or demo/.
  - Zero per-edge weight tuning: global biophysical scalars only (g_unit_e, g_unit_i,
    g_unit_slow, E_e, E_i, tau_slow, g_gap, graded_gain_hz).
  - Separate toggleable W_gap electrical pairs strictly for literature-documented ShakB synapses.

Modes:
  - "cuba_exact"  : Exact numerical parity with frozen src/neurons.py::LIFSimulator.step()
                    (target_var='v', poisson_weight=w_syn*f_poi=68.75 mV, post-spike g=0 reset).
  - "cuba_legacy" : Reproduces Arc 6.5-9.5 CXBiophysicalSimulator.step_cx() (poi->g, NO g=0 reset)
                    strictly as an apples-to-apples Volume 1 comparison reference.
  - "coba"        : Unconditionally stable exponential-Euler conductance-based LIF:
                      g_tot = 1 + g_e + g_i + g_slow
                      v_inf = (v_rest + g_e*E_e + g_i*E_i + g_slow*E_e + i_gap - sfa) / g_tot
                      v_next = v_inf + (v - v_inf) * exp(-(dt / tau_m) * g_tot)
                    with compact [delay, K_graded, B] float32 buffer for non-spiking graded cells
                    and explicit edge-list ShakB gap junctions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

from src.connectome import _scipy_csr_to_torch_csr


@dataclass
class V2Params:
    mode: str = "coba"            # "cuba_exact" | "cuba_legacy" | "coba"
    dt: float = 0.1               # ms
    v_rest: float = -52.0         # mV
    v_reset: float = -52.0        # mV
    v_thresh: float = -45.0       # mV
    tau_m: float = 20.0           # ms
    tau_e: float = 5.0            # ms (fast excitatory ACh)
    tau_i: float = 5.0            # ms (fast inhibitory GABA/GluCl/His)
    tau_slow: float = 80.0        # ms (optional NMDA-like slow excitatory channel, e.g. PEN_a->EPG)
    E_e: float = 0.0              # mV
    E_i: float = -70.0            # mV
    g_unit_e: float = 0.0053      # dimensionless g_e/g_L per synapse (~0.275/52 matches Shiu peak EPSP at rest)
    g_unit_i: float = 0.0106      # dimensionless g_i/g_L per synapse (inh_ratio=2.0 baseline)
    g_unit_slow: float = 0.0053   # dimensionless g_slow/g_L per synapse
    t_ref: float = 2.2            # ms
    t_delay: float = 1.8          # ms
    w_syn: float = 0.275          # mV (Shiu et al. 2024 baseline CUBA unit weight)
    f_poi: float = 250.0          # Poisson scaling factor (poisson_weight = 68.75 mV)
    tau_sfa_ms: float = 120.0     # Slowpoke SFA decay (ms)
    delta_sfa_mv: float = 0.0     # Slowpoke SFA increment per spike (mV)
    g_gap: float = 0.0            # Global ShakB gap-junction conductance (0.0 = chemical-only control)
    g_gap_ohmic: float | None = None  # Optional override for ohmic pairs (e.g. GF<->AMMC-A1)
    g_gap_rect: float | None = None   # Optional override for rectifying pairs (e.g. GF->TTMn/PSI)
    rect_gap_symmetric: bool = True   # Apply symmetric reverse load onto pre when active rectifying pair conducts
    graded_gain_hz: float = 150.0 # Graded release rate at (v - v_rest) == (v_thresh - v_rest)
    tau_m_graded_ms: float | None = None  # Optional fast membrane tau_m (ms) for graded lamina cells
    graded_ext_g: float = 0.0     # Optional conductance-based external photoreceptor drive onto graded cells
    graded_noise_mv_std: float = 0.0  # Optional per-step Gaussian noise (mV) on graded external drive (n_eff=B)
    zero_ref_on_poi: bool = True  # Matches Shiu et al. rfc=0 for Poisson-driven sensory neurons

    @property
    def ref_steps(self) -> int:
        return int(round(self.t_ref / self.dt))

    @property
    def delay_steps(self) -> int:
        return max(1, int(round(self.t_delay / self.dt)))

    @property
    def poisson_weight(self) -> float:
        return self.w_syn * self.f_poi


def build_v2_csrs_from_raw(
    raw: dict[str, Any],
    w_syn: float = 0.275,
    device: str | torch.device = "cuda",
    split_slow_pre_idx: np.ndarray | None = None,
    split_slow_post_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build unit-count W_exc, W_inh, optional W_slow, and signed W_signed CSRs.

    Exact zero-edit conservation: every synapse in raw["signed_cnt"] appears in
    EXACTLY ONE of (W_exc, W_slow, W_inh).
    """
    dev = torch.device(device)
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    post = raw["post"]
    scnt = raw["signed_cnt"]

    exc_m = scnt > 0.0
    inh_m = scnt < 0.0
    total_exc_syn = float(np.sum(scnt[exc_m], dtype=np.float64))
    total_inh_syn = float(np.sum(-scnt[inh_m], dtype=np.float64))

    W_slow: torch.Tensor | None = None
    slow_syn_sum = 0.0
    n_slow_edges = 0
    if split_slow_pre_idx is not None and split_slow_post_idx is not None and len(split_slow_pre_idx) > 0 and len(split_slow_post_idx) > 0:
        pm = np.zeros(n, dtype=bool)
        qm = np.zeros(n, dtype=bool)
        pm[np.asarray(split_slow_pre_idx, dtype=np.int64)] = True
        qm[np.asarray(split_slow_post_idx, dtype=np.int64)] = True
        slow_m = exc_m & pm[pre] & qm[post]
        exc_main_m = exc_m & ~slow_m
        n_slow_edges = int(slow_m.sum())
        slow_syn_sum = float(np.sum(scnt[slow_m], dtype=np.float64))
        mat_sl = sp.csr_matrix((scnt[slow_m].astype(np.float32), (post[slow_m], pre[slow_m])), shape=(n, n), dtype=np.float32)
        mat_sl.sum_duplicates()
        W_slow = _scipy_csr_to_torch_csr(mat_sl, dev)
    else:
        exc_main_m = exc_m

    exc_main_syn = float(np.sum(scnt[exc_main_m], dtype=np.float64))
    mat_e = sp.csr_matrix((scnt[exc_main_m].astype(np.float32), (post[exc_main_m], pre[exc_main_m])), shape=(n, n), dtype=np.float32)
    mat_e.sum_duplicates()
    W_exc = _scipy_csr_to_torch_csr(mat_e, dev)

    mat_i = sp.csr_matrix(((-scnt[inh_m]).astype(np.float32), (post[inh_m], pre[inh_m])), shape=(n, n), dtype=np.float32)
    mat_i.sum_duplicates()
    W_inh = _scipy_csr_to_torch_csr(mat_i, dev)

    mat_s = sp.csr_matrix(((scnt * float(w_syn)).astype(np.float32), (post, pre)), shape=(n, n), dtype=np.float32)
    mat_s.sum_duplicates()
    W_signed = _scipy_csr_to_torch_csr(mat_s, dev)

    cons_diff = abs((exc_main_syn + slow_syn_sum) - total_exc_syn)
    return {
        "W_exc": W_exc,
        "W_inh": W_inh,
        "W_slow": W_slow,
        "W_signed": W_signed,
        "meta": {
            "n_neurons": n,
            "n_exc_main_edges": int(exc_main_m.sum()),
            "n_inh_edges": int(inh_m.sum()),
            "n_slow_edges": n_slow_edges,
            "total_exc_syn": total_exc_syn,
            "total_inh_syn": total_inh_syn,
            "slow_syn_sum": slow_syn_sum,
            "exc_conservation_diff_syn": cons_diff,
            "w_syn": float(w_syn),
        },
    }


class V2BiophysicalSimulator:
    """Unified batched whole-CNS simulator supporting CUBA-exact, CUBA-legacy, and COBA."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: V2Params,
        W_signed: torch.Tensor | None = None,
        W_exc: torch.Tensor | None = None,
        W_inh: torch.Tensor | None = None,
        W_slow: torch.Tensor | None = None,
        epg_idx: np.ndarray | list[int] | None = None,
        graded_idx: np.ndarray | list[int] | None = None,
        gap_pairs: list[tuple[int, int, bool]] | None = None,
        silence_idx: np.ndarray | list[int] | None = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> None:
        if params.mode not in ("cuba_exact", "cuba_legacy", "coba"):
            raise ValueError(f"Unknown V2Params.mode: {params.mode}")
        if params.mode in ("cuba_exact", "cuba_legacy") and W_signed is None:
            raise ValueError("W_signed is required for cuba_exact/cuba_legacy modes")
        if params.mode == "coba" and (W_exc is None or W_inh is None):
            raise ValueError("W_exc and W_inh are required for coba mode")

        self.n_neurons = int(n_neurons)
        self.batch_size = int(batch_size)
        self.params = params
        self.device = torch.device(device)
        self.W_signed = W_signed
        self.W_exc = W_exc
        self.W_inh = W_inh
        self.W_slow = W_slow

        p = self.params
        self._a_m = math.exp(-p.dt / p.tau_m)
        self._a_s = math.exp(-p.dt / p.tau_e)
        self._a_e = math.exp(-p.dt / p.tau_e)
        self._a_i = math.exp(-p.dt / p.tau_i)
        self._a_slow = math.exp(-p.dt / max(0.5, p.tau_slow))
        if abs(p.tau_m - p.tau_e) < 1e-9:
            self._c_gs = (p.dt / p.tau_m) * self._a_m
        else:
            self._c_gs = (p.tau_e / (p.tau_m - p.tau_e)) * (self._a_m - self._a_s)

        self._a_sfa = math.exp(-p.dt / max(1.0, p.tau_sfa_ms))
        if epg_idx is not None and len(epg_idx) > 0:
            self.epg_t: torch.Tensor | None = torch.tensor(np.asarray(epg_idx, dtype=np.int64), dtype=torch.int64, device=self.device)
        else:
            self.epg_t = None

        # Graded non-spiking neurons (compact [delay, K, B] float32 buffer)
        if graded_idx is not None and len(graded_idx) > 0 and p.mode == "coba":
            g_arr = np.unique(np.asarray(graded_idx, dtype=np.int64))
            self.graded_t: torch.Tensor | None = torch.tensor(g_arr, dtype=torch.int64, device=self.device)
            self.graded_mask: torch.Tensor | None = torch.zeros(self.n_neurons, dtype=torch.bool, device=self.device)
            self.graded_mask[self.graded_t] = True
            self.k_graded = int(len(g_arr))
        else:
            self.graded_t = None
            self.graded_mask = None
            self.k_graded = 0

        # Optional per-neuron tau_m vector for fast graded lamina membrane dynamics
        if p.tau_m_graded_ms is not None and self.graded_t is not None and p.mode == "coba":
            tm_vec = torch.full((self.n_neurons, 1), float(p.tau_m), dtype=torch.float32, device=self.device)
            tm_vec[self.graded_t, 0] = max(0.5, float(p.tau_m_graded_ms))
            self._tau_m_vec: torch.Tensor | None = tm_vec
        else:
            self._tau_m_vec = None

        # Explicit ShakB electrical gap-junction pairs: (pre_idx, post_idx, rectifying)
        if gap_pairs and p.mode == "coba":
            gp_pre = [int(x[0]) for x in gap_pairs]
            gp_post = [int(x[1]) for x in gap_pairs]
            gp_rect = [bool(x[2]) for x in gap_pairs]
            self.gap_pre_t: torch.Tensor | None = torch.tensor(gp_pre, dtype=torch.int64, device=self.device)
            self.gap_post_t: torch.Tensor | None = torch.tensor(gp_post, dtype=torch.int64, device=self.device)
            self.gap_rect_t: torch.Tensor | None = torch.tensor(gp_rect, dtype=torch.bool, device=self.device)
        else:
            self.gap_pre_t = None
            self.gap_post_t = None
            self.gap_rect_t = None

        # Optional causal silencing roster (zeroes outgoing delayed spikes/graded release; zero weight edits)
        if silence_idx is not None and len(silence_idx) > 0:
            s_arr = np.unique(np.asarray(silence_idx, dtype=np.int64))
            self.silence_t: torch.Tensor | None = torch.tensor(s_arr, dtype=torch.int64, device=self.device)
        else:
            self.silence_t = None

        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.reset_state(seed=seed)

    @torch.no_grad()
    def reset_state(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.manual_seed(int(seed))
        p = self.params
        N, B = self.n_neurons, self.batch_size
        self.v = torch.full((N, B), p.v_rest, dtype=torch.float32, device=self.device)
        self.g = torch.zeros((N, B), dtype=torch.float32, device=self.device)
        if p.mode == "coba":
            self.g_e = torch.zeros((N, B), dtype=torch.float32, device=self.device)
            self.g_i = torch.zeros((N, B), dtype=torch.float32, device=self.device)
            self.g_slow = torch.zeros((N, B), dtype=torch.float32, device=self.device) if self.W_slow is not None else None
        else:
            self.g_e = None
            self.g_i = None
            self.g_slow = None
        self.ref_counter = torch.zeros((N, B), dtype=torch.int32, device=self.device)
        self.ref_steps_nb = torch.full((N, B), p.ref_steps, dtype=torch.int32, device=self.device)
        self.delay_buf = torch.zeros((p.delay_steps, N, B), dtype=torch.bool, device=self.device)
        self.graded_delay = (
            torch.zeros((p.delay_steps, self.k_graded, B), dtype=torch.float32, device=self.device)
            if self.k_graded > 0
            else None
        )
        self.sfa_epg = (
            torch.zeros((int(self.epg_t.numel()), B), dtype=torch.float32, device=self.device)
            if self.epg_t is not None and p.delta_sfa_mv > 0.0
            else None
        )
        self.delay_ptr = 0
        self.step_idx = 0
        self._spk_del_f = torch.zeros((N, B), dtype=torch.float32, device=self.device)
        self._syn_buf = torch.zeros((N, B), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def configure_poisson_inputs(
        self,
        target_indices: torch.Tensor | list[int],
        rates_hz: torch.Tensor,
        zero_refractory_on_active: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(target_indices, torch.Tensor):
            idx = torch.tensor(target_indices, dtype=torch.int64, device=self.device)
        else:
            idx = target_indices.to(device=self.device, dtype=torch.int64)
        rates = rates_hz.to(device=self.device, dtype=torch.float32)
        probs = (rates * (self.params.dt / 1000.0)).clamp(0.0, 1.0)
        zref = self.params.zero_ref_on_poi if zero_refractory_on_active is None else zero_refractory_on_active
        if zref and idx.numel() > 0:
            active_poi = rates > 0.0
            cur_ref = self.ref_steps_nb.index_select(0, idx)
            self.ref_steps_nb.index_copy_(0, idx, torch.where(active_poi, torch.zeros_like(cur_ref), cur_ref))
        return idx, probs

    @torch.no_grad()
    def step(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mode = self.params.mode
        if mode == "cuba_exact":
            return self._step_cuba_exact(poi_idx, poi_probs)
        if mode == "cuba_legacy":
            return self._step_cuba_legacy(poi_idx, poi_probs)
        return self._step_coba(poi_idx, poi_probs, graded_ext_idx=graded_ext_idx, graded_ext_mv=graded_ext_mv)

    @torch.no_grad()
    def _step_cuba_exact(
        self,
        poi_idx: torch.Tensor | None,
        poi_probs: torch.Tensor | None,
    ) -> torch.Tensor:
        """Exact Shiu et al. (2024) parity with frozen src/neurons.py::LIFSimulator.step()."""
        p = self.params
        ptr = self.delay_ptr

        self._spk_del_f.copy_(self.delay_buf[ptr])
        self._syn_buf = torch.sparse.mm(self.W_signed, self._spk_del_f)
        self.g.add_(self._syn_buf)

        active = self.ref_counter <= 0
        v_next = p.v_rest + (self.v - p.v_rest) * self._a_m + self.g * self._c_gs
        if self.sfa_epg is not None:
            self.sfa_epg.mul_(self._a_sfa)
            v_next.index_add_(0, self.epg_t, self.sfa_epg, alpha=-(1.0 - self._a_m))
        g_next = self.g * self._a_s
        self.v = torch.where(active, v_next, self.v)
        self.g = torch.where(active, g_next, self.g)

        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            hits = (u < poi_probs).to(torch.float32)
            self.v.index_add_(0, poi_idx, hits * p.poisson_weight)

        spikes = (self.v > p.v_thresh) & active
        if spikes.any():
            self.v = torch.where(spikes, p.v_reset, self.v)
            self.g = torch.where(spikes, 0.0, self.g)
        if self.sfa_epg is not None:
            self.sfa_epg.add_(spikes.index_select(0, self.epg_t).to(torch.float32), alpha=float(p.delta_sfa_mv))

        dec_ref = torch.clamp(self.ref_counter - 1, min=0)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, dec_ref)
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes

    @torch.no_grad()
    def _step_cuba_legacy(
        self,
        poi_idx: torch.Tensor | None,
        poi_probs: torch.Tensor | None,
    ) -> torch.Tensor:
        """Reproduces Arc 6.5-9.5 CXBiophysicalSimulator.step_cx() (poi->g, NO g=0 reset)."""
        p = self.params
        ptr = self.delay_ptr

        self._spk_del_f.copy_(self.delay_buf[ptr])
        syn_main = torch.sparse.mm(self.W_signed, self._spk_del_f)
        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            poi = (u < poi_probs).to(torch.float32) * p.poisson_weight
            syn_main.index_add_(0, poi_idx, poi)

        self.g.mul_(self._a_s).add_(syn_main)
        self.v.mul_(self._a_m).add_(p.v_rest * (1.0 - self._a_m)).add_(self.g, alpha=self._c_gs)
        if self.sfa_epg is not None:
            self.sfa_epg.mul_(self._a_sfa)
            self.v.index_add_(0, self.epg_t, self.sfa_epg, alpha=-(1.0 - self._a_m))

        active = self.ref_counter <= 0
        self.ref_counter = torch.where(active, self.ref_counter, self.ref_counter - 1)
        spikes = active & (self.v >= p.v_thresh)
        self.v = torch.where(spikes | ~active, torch.full_like(self.v, p.v_reset), self.v)
        if self.sfa_epg is not None:
            self.sfa_epg.add_(spikes.index_select(0, self.epg_t).to(torch.float32), alpha=float(p.delta_sfa_mv))

        self.ref_counter = torch.where(spikes, self.ref_steps_nb, self.ref_counter)
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes

    @torch.no_grad()
    def _step_coba(
        self,
        poi_idx: torch.Tensor | None,
        poi_probs: torch.Tensor | None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unconditionally stable exponential-Euler conductance-based LIF + graded + ShakB."""
        p = self.params
        ptr = self.delay_ptr

        # 1. Pop delayed spikes (+ graded analog release for non-spiking neurons)
        self._spk_del_f.copy_(self.delay_buf[ptr])
        if self.graded_delay is not None:
            self._spk_del_f.index_copy_(0, self.graded_t, self.graded_delay[ptr])
        if self.silence_t is not None:
            self._spk_del_f.index_fill_(0, self.silence_t, 0.0)

        # 2. Separate excitatory, inhibitory, and optional slow (NMDA-like) conductances
        syn_e = torch.sparse.mm(self.W_exc, self._spk_del_f)
        syn_i = torch.sparse.mm(self.W_inh, self._spk_del_f)
        self.g_e.mul_(self._a_e).add_(syn_e, alpha=p.g_unit_e)
        self.g_i.mul_(self._a_i).add_(syn_i, alpha=p.g_unit_i)
        if self.W_slow is not None and self.g_slow is not None:
            syn_sl = torch.sparse.mm(self.W_slow, self._spk_del_f)
            self.g_slow.mul_(self._a_slow).add_(syn_sl, alpha=p.g_unit_slow)

        # 3. Exact ShakB electrical gap-junction conductance (both num AND g_tot denominator!)
        g_gap_tot: torch.Tensor | None = None
        num_gap: torch.Tensor | None = None
        g_ohm_val = float(p.g_gap if p.g_gap_ohmic is None else p.g_gap_ohmic)
        g_rect_val = float(p.g_gap if p.g_gap_rect is None else p.g_gap_rect)
        if self.gap_pre_t is not None and (g_ohm_val > 0.0 or g_rect_val > 0.0):
            v_pre = self.v.index_select(0, self.gap_pre_t)
            v_post = self.v.index_select(0, self.gap_post_t)
            dv = v_pre - v_post
            active_gap = torch.where(self.gap_rect_t.unsqueeze(1), dv > 0.0, torch.ones_like(dv, dtype=torch.bool))
            g_edge = torch.where(
                self.gap_rect_t,
                torch.full((self.gap_rect_t.shape[0],), g_rect_val, dtype=torch.float32, device=self.device),
                torch.full((self.gap_rect_t.shape[0],), g_ohm_val, dtype=torch.float32, device=self.device),
            ).unsqueeze(1)
            g_eff = active_gap.to(torch.float32) * g_edge
            g_gap_tot = torch.zeros_like(self.v)
            num_gap = torch.zeros_like(self.v)
            g_gap_tot.index_add_(0, self.gap_post_t, g_eff)
            num_gap.index_add_(0, self.gap_post_t, g_eff * v_pre)
            # Symmetric reverse current onto pre: always for ohmic, and for active rectifying pairs if rect_gap_symmetric
            if p.rect_gap_symmetric:
                g_gap_tot.index_add_(0, self.gap_pre_t, g_eff)
                num_gap.index_add_(0, self.gap_pre_t, g_eff * v_post)
            else:
                ohm_m = ~self.gap_rect_t
                if ohm_m.any():
                    g_ohm = g_eff[ohm_m]
                    g_gap_tot.index_add_(0, self.gap_pre_t[ohm_m], g_ohm)
                    num_gap.index_add_(0, self.gap_pre_t[ohm_m], g_ohm * v_post[ohm_m])

        # 4. Exponential-Euler conductance-based voltage update
        g_tot = 1.0 + self.g_e + self.g_i
        num = p.v_rest + self.g_e * p.E_e + self.g_i * p.E_i
        if self.g_slow is not None:
            g_tot = g_tot + self.g_slow
            num = num + self.g_slow * p.E_e
        if g_gap_tot is not None and num_gap is not None:
            g_tot = g_tot + g_gap_tot
            num = num + num_gap
        if graded_ext_idx is not None and graded_ext_mv is not None and graded_ext_idx.numel() > 0:
            ext_mv = graded_ext_mv
            if p.graded_noise_mv_std > 0.0:
                ext_mv = ext_mv + torch.randn(ext_mv.shape, generator=self.rng, device=self.device, dtype=torch.float32) * float(p.graded_noise_mv_std)
            if p.graded_ext_g > 0.0:
                # Conductance-based photoreceptor synapse (prevents feedback shunting collapse!)
                gg = float(p.graded_ext_g)
                g_ext_add = torch.full_like(ext_mv, gg)
                g_tot.index_add_(0, graded_ext_idx, g_ext_add)
                num.index_add_(0, graded_ext_idx, (p.v_rest + ext_mv) * gg)
            else:
                # Legacy additive analog depolarization (mV above v_rest)
                num.index_add_(0, graded_ext_idx, ext_mv)
        if self.sfa_epg is not None:
            self.sfa_epg.mul_(self._a_sfa)
            num.index_add_(0, self.epg_t, self.sfa_epg, alpha=-1.0)

        v_inf = num / g_tot
        if self._tau_m_vec is not None:
            decay = torch.exp(-(p.dt / self._tau_m_vec) * g_tot)
        else:
            decay = torch.exp(-(p.dt / p.tau_m) * g_tot)
        v_next = v_inf + (self.v - v_inf) * decay

        active = self.ref_counter <= 0
        if self.graded_mask is not None:
            can_upd = active | self.graded_mask.unsqueeze(1)
        else:
            can_upd = active
        self.v = torch.where(can_upd, v_next, self.v)

        # 5. External Poisson inputs directly to v (matches target_var='v')
        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            hits = (u < poi_probs).to(torch.float32)
            self.v.index_add_(0, poi_idx, hits * p.poisson_weight)

        # 6. Spike detection (graded non-spiking neurons never spike or reset!)
        spikes = (self.v > p.v_thresh) & active
        if self.graded_mask is not None:
            spikes = spikes & (~self.graded_mask.unsqueeze(1))

        if spikes.any():
            self.v = torch.where(spikes, p.v_reset, self.v)
            self.g_e = torch.where(spikes, 0.0, self.g_e)
            self.g_i = torch.where(spikes, 0.0, self.g_i)
            if self.g_slow is not None:
                self.g_slow = torch.where(spikes, 0.0, self.g_slow)
        if self.sfa_epg is not None:
            self.sfa_epg.add_(spikes.index_select(0, self.epg_t).to(torch.float32), alpha=float(p.delta_sfa_mv))

        # 7. Update graded analog release buffer (unit-consistent: rate_hz * dt_s)
        if self.graded_delay is not None:
            v_gr = self.v.index_select(0, self.graded_t)
            norm_dep = torch.clamp((v_gr - p.v_rest) / max(1e-3, p.v_thresh - p.v_rest), min=0.0, max=2.0)
            self.graded_delay[ptr].copy_(norm_dep * (p.graded_gain_hz * p.dt * 1e-3))

        dec_ref = torch.clamp(self.ref_counter - 1, min=0)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, dec_ref)
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes
