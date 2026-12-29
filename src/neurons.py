"""Vectorized Shiu et al. (2024) LIF spiking engine in pure PyTorch CUDA.

All simulation methods execute strictly under @torch.no_grad() (zero autograd /
zero backpropagation). State tensors have shape [N, B] (Neurons x batch_size)
so synaptic integration uses a single fused torch.sparse.mm(W_csr, spk_nb).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch

from src.connectome import PlasticEdgeSet


@dataclass
class LIFParams:
    """Shiu et al. (2024) FlyWire LIF neuron constants."""

    dt: float = 0.1           # ms
    v_rest: float = -52.0     # mV
    v_reset: float = -52.0    # mV
    v_thresh: float = -45.0   # mV
    tau_m: float = 20.0       # ms (membrane time constant)
    tau_syn: float = 5.0      # ms (exponential synaptic conductance decay)
    t_ref: float = 2.2        # ms (absolute refractory period)
    t_delay: float = 1.8      # ms (synaptic transmission delay)
    w_syn: float = 0.275      # mV (baseline unit weight per FlyWire synapse)
    f_poi: float = 250.0      # Poisson input scaling factor (Shiu et al. 2024)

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
    """Batched whole-brain LIF simulator matching philshiu/Drosophila_brain_model."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        W_csr: torch.Tensor,
        params: LIFParams | None = None,
        plastic_edges: PlasticEdgeSet | None = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
        tau_m_vec: torch.Tensor | None = None,
    ) -> None:
        self.n_neurons = int(n_neurons)
        self.batch_size = int(batch_size)
        self.params = params or LIFParams()
        self.device = torch.device(device)
        self.W_csr = W_csr
        self.plastic_edges = plastic_edges

        # Exact linear propagator coefficients matching Brian2 method='linear' for:
        #   dv/dt = (v_rest - v + g) / tau_m
        #   dg/dt = -g / tau_syn
        p = self.params
        self._a_s = math.exp(-p.dt / p.tau_syn)
        if tau_m_vec is not None:
            tm = tau_m_vec.to(device=self.device, dtype=torch.float32).view(self.n_neurons, 1).clamp(min=0.5)
            am = torch.exp(-p.dt / tm)
            diff_t = (tm - p.tau_syn).abs()
            c_gs_gen = (p.tau_syn / torch.where(diff_t < 1e-5, torch.ones_like(tm), tm - p.tau_syn)) * (am - self._a_s)
            c_gs_eq = (p.dt / tm) * am
            self._a_m = am
            self._c_gs = torch.where(diff_t < 1e-5, c_gs_eq, c_gs_gen)
        else:
            self._a_m = math.exp(-p.dt / p.tau_m)
            if abs(p.tau_m - p.tau_syn) < 1e-9:
                self._c_gs = (p.dt / p.tau_m) * self._a_m
            else:
                self._c_gs = (p.tau_syn / (p.tau_m - p.tau_syn)) * (self._a_m - self._a_s)

        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.reset_state()

    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset membrane potentials, synaptic conductances, refractory counters, and delay buffer."""
        p = self.params
        N, B = self.n_neurons, self.batch_size
        self.v = torch.full((N, B), p.v_rest, dtype=torch.float32, device=self.device)
        self.g = torch.zeros((N, B), dtype=torch.float32, device=self.device)
        self.ref_counter = torch.zeros((N, B), dtype=torch.int32, device=self.device)
        self.ref_steps_nb = torch.full((N, B), p.ref_steps, dtype=torch.int32, device=self.device)
        self.delay_buf = torch.zeros((p.delay_steps, N, B), dtype=torch.bool, device=self.device)
        self.delay_ptr = 0
        self.step_idx = 0
        # Reusable scratch buffers
        self._spk_del_f = torch.zeros((N, B), dtype=torch.float32, device=self.device)
        self._syn_buf = torch.zeros((N, B), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def configure_poisson_inputs(
        self,
        target_indices: torch.Tensor | list[int],
        rates_hz: torch.Tensor,
        zero_refractory_on_active: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate batched Poisson target indices and per-batch-item firing rates.

        Parameters
        ----------
        target_indices: 1-D int64 indices [K]
        rates_hz: 2-D float32 rates in Hz with shape [K, B]
        zero_refractory_on_active: Matches Shiu et al. `neu[i].rfc = 0 * ms` for stimulated GRNs.
        """
        if not isinstance(target_indices, torch.Tensor):
            idx = torch.tensor(target_indices, dtype=torch.int64, device=self.device)
        else:
            idx = target_indices.to(device=self.device, dtype=torch.int64)
        rates = rates_hz.to(device=self.device, dtype=torch.float32)
        if idx.ndim != 1 or rates.shape != (idx.numel(), self.batch_size):
            raise ValueError(
                f"Expected target_indices [K] and rates_hz [K, {self.batch_size}], "
                f"got {tuple(idx.shape)} and {tuple(rates.shape)}"
            )
        probs = (rates * (self.params.dt / 1000.0)).clamp(0.0, 1.0)
        if zero_refractory_on_active and idx.numel() > 0:
            active_poi = rates > 0.0
            cur_ref = self.ref_steps_nb.index_select(0, idx)
            updated_ref = torch.where(active_poi, torch.zeros_like(cur_ref), cur_ref)
            self.ref_steps_nb.index_copy_(0, idx, updated_ref)
        return idx, probs

    @torch.no_grad()
    def step(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance simulation by one dt step. Returns bool spike tensor [N, B]."""
        p = self.params
        ptr = self.delay_ptr

        # 1. Pop delayed spikes from ring buffer
        self._spk_del_f.copy_(self.delay_buf[ptr])

        # 2. Fused sparse SpMM synaptic integration (+ optional mutable plastic edges)
        self._syn_buf = torch.sparse.mm(self.W_csr, self._spk_del_f)
        if self.plastic_edges is not None:
            self.plastic_edges.compute_current(self._spk_del_f, out=self._syn_buf)

        # 3. Accumulate synaptic conductance (Brian2: on_pre='g += w')
        self.g.add_(self._syn_buf)

        # 4. Exact linear update for non-refractory neurons
        active = self.ref_counter <= 0
        v_next = p.v_rest + (self.v - p.v_rest) * self._a_m + self.g * self._c_gs
        g_next = self.g * self._a_s
        self.v = torch.where(active, v_next, self.v)
        self.g = torch.where(active, g_next, self.g)

        # 5. Apply batched Poisson external input directly to v (Shiu et al. target_var='v')
        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            hits = (u < poi_probs).to(torch.float32)
            self.v.index_add_(0, poi_idx, hits * p.poisson_weight)

        # 6. Spike detection (only non-refractory neurons can fire)
        spikes = (self.v > p.v_thresh) & active

        # 7. Exact Shiu et al. reset: v = v_reset; g = 0; set refractory counter
        if spikes.any():
            self.v = torch.where(spikes, p.v_reset, self.v)
            self.g = torch.where(spikes, 0.0, self.g)
        dec_ref = torch.clamp(self.ref_counter - 1, min=0)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, dec_ref)

        # 8. Push new spikes into delay ring buffer
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1

        return spikes

    @torch.no_grad()
    def benchmark(
        self,
        sim_ms: float = 200.0,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        warmup_steps: int = 50,
    ) -> dict[str, Any]:
        """Measure synchronized wall-clock throughput (sim_ms / wall_sec) and peak VRAM."""
        n_steps = int(round(sim_ms / self.params.dt))
        self.reset_state()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        for _ in range(warmup_steps):
            self.step(poi_idx, poi_probs)

        self.reset_state()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        t0 = time.perf_counter()
        total_spikes = 0
        for _ in range(n_steps):
            spk = self.step(poi_idx, poi_probs)
            total_spikes += int(spk.sum().item())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_sec = time.perf_counter() - t0

        peak_bytes = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        return {
            "batch_size": self.batch_size,
            "sim_ms": float(sim_ms),
            "n_steps": n_steps,
            "wall_sec": float(wall_sec),
            "throughput_sim_ms_per_sec": float(sim_ms / max(wall_sec, 1e-9)),
            "realtime_factor": float((sim_ms / 1000.0) / max(wall_sec, 1e-9)),
            "peak_vram_mb": float(peak_bytes / (1024 ** 2)),
            "peak_vram_gb": float(peak_bytes / (1024 ** 3)),
            "total_spikes_all_lanes": int(total_spikes),
        }
