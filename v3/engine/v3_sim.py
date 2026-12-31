"""Volume 3 Unified Biophysical SpMM Simulator.

Cleanly extends Volume 2 (v2/engine/coba_sim.py) with default-OFF, literature-motivated
cell-class biophysical mechanisms targeting Volume 2's honest ceilings:
  1. 2-Compartment Active-AP Giant Fiber (`gf_2comp_idx`, `g_axial_gf`, `ap_peak_mv`,
     `ap_dur_ms`): dendritic integration compartment (`v_dend` = `self.v[gf_2comp_idx]`)
     coupled via `g_axial_gf` to an axonal output compartment (`self.v_axon`) that clamps
     to `+20 mV` for `0.8 ms` on spike and carries KCL-exact symmetric rectifying `ShakB`
     junctions (`GF -> TTMn/PSI`), preventing point-LIF sub-threshold shunting drain.
  2. Generalized conductance-based `Slowpoke` K_Ca SFA (`sfa_idx`, `E_k=-75 mV`,
     `delta_g_sfa`, `tau_sfa_gen_ms`) + hyperpolarization-activated `I_h` / HCN rebound
     channel (`ih_idx`, `E_h=-30 mV`, `v_ih_half=-56 mV`, `k_ih_mv=4.0 mV`, `tau_ih_ms`,
     `g_ih_max`) for emergent intrinsic bursting/half-center rhythmogenesis without any
     external oscillators or hand-coded CPGs.
  3. Toggleable cell-class tonic resting excitatory conductance (`tonic_idx`, `g_tonic_e`,
     or `tonic_groups`) for spontaneous baseline activity (e.g., `Mi1/Tm3`, `EPG/PEN_a`).

Strict anti-cheat guarantees:
  - @torch.no_grad() everywhere (zero autograd / zero backpropagation).
  - Zero edits to frozen Volume 1 (`src/`, `experiments/`, `results/`) or Volume 2 (`v2/`).
  - Exact zero-mismatch parity with `src/neurons.py::LIFSimulator.step()` (`cuba_exact`)
    and `v2/engine/coba_sim.py::V2BiophysicalSimulator` (`coba` with new flags OFF).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from v2.engine.coba_sim import V2Params, build_v2_csrs_from_raw  # re-exported cleanly


@dataclass
class V3Params(V2Params):
    # --- 1. 2-Compartment Active-AP GF (default OFF: gf_2comp_idx=None) ---
    g_axial_gf: float = 0.5          # Dendrite<->axon axial coupling conductance (units of g_L)
    ap_peak_mv: float = 20.0         # Active axonal AP clamp voltage (mV; +72 mV above -52 mV rest)
    ap_dur_ms: float = 0.8           # Active axonal AP duration (ms)
    # --- 2. Generalized K_Ca SFA + I_h (HCN) rebound (default OFF) ---
    E_k: float = -75.0               # Potassium reversal potential (mV) for generalized K_Ca SFA
    delta_g_sfa: float = 0.0         # K_Ca conductance jump per spike (units of g_L)
    tau_sfa_gen_ms: float = 120.0    # K_Ca conductance decay time constant (ms)
    E_h: float = -30.0               # HCN mixed-cation reversal potential (mV)
    v_ih_half: float = -56.0         # HCN half-activation voltage (mV)
    k_ih_mv: float = 4.0             # HCN Boltzmann slope factor (mV)
    tau_ih_ms: float = 80.0          # HCN activation/deactivation time constant (ms)
    g_ih_max: float = 0.0            # Max HCN conductance (units of g_L; 0.0 = OFF)
    # --- 3. Cell-class tonic resting excitatory conductance (default OFF) ---
    g_tonic_e: float = 0.0           # Global resting g_tonic_e (units of g_L) applied to tonic_idx


class V3BiophysicalSimulator:
    """Whole-CNS batched simulator preserving exact V1/V2 parity plus V3 extensions."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: V3Params,
        W_signed: torch.Tensor | None = None,
        W_exc: torch.Tensor | None = None,
        W_inh: torch.Tensor | None = None,
        W_slow: torch.Tensor | None = None,
        epg_idx: np.ndarray | list[int] | None = None,
        graded_idx: np.ndarray | list[int] | None = None,
        gap_pairs: list[tuple[int, int, bool]] | None = None,
        silence_idx: np.ndarray | list[int] | None = None,
        gf_2comp_idx: np.ndarray | list[int] | None = None,
        sfa_idx: np.ndarray | list[int] | None = None,
        ih_idx: np.ndarray | list[int] | None = None,
        tonic_idx: np.ndarray | list[int] | None = None,
        tonic_groups: list[tuple[np.ndarray | list[int], float]] | None = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> None:
        if params.mode not in ("cuba_exact", "cuba_legacy", "coba"):
            raise ValueError(f"Unknown V3Params.mode: {params.mode}")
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
        self._a_sfa_gen = math.exp(-p.dt / max(1.0, p.tau_sfa_gen_ms))
        self._a_ih = math.exp(-p.dt / max(1.0, p.tau_ih_ms))
        self._ap_steps = max(1, int(round(p.ap_dur_ms / p.dt)))

        # Legacy V1/V2 EPG additive SFA
        if epg_idx is not None and len(epg_idx) > 0:
            self.epg_t: torch.Tensor | None = torch.tensor(
                np.asarray(epg_idx, dtype=np.int64), dtype=torch.int64, device=self.device
            )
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

        # V3 2-compartment active-AP GF indices
        if gf_2comp_idx is not None and len(gf_2comp_idx) > 0 and p.mode == "coba":
            gf_arr = np.unique(np.asarray(gf_2comp_idx, dtype=np.int64))
            self.gf_2comp_t: torch.Tensor | None = torch.tensor(gf_arr, dtype=torch.int64, device=self.device)
            self.k_gf = int(len(gf_arr))
            gf_pos_map = {int(ix): pos for pos, ix in enumerate(gf_arr)}
        else:
            self.gf_2comp_t = None
            self.k_gf = 0
            gf_pos_map = {}

        # Explicit ShakB electrical gap-junction pairs: (pre_idx, post_idx, rectifying)
        # Partition rectifying pairs whose `pre` is a 2-comp GF neuron so they attach
        # strictly to `v_axon` (leaving `v_dend` free of direct rectifying drain).
        if gap_pairs and p.mode == "coba":
            gp_pre = [int(x[0]) for x in gap_pairs]
            gp_post = [int(x[1]) for x in gap_pairs]
            gp_rect = [bool(x[2]) for x in gap_pairs]
            self.gap_pre_t: torch.Tensor | None = torch.tensor(gp_pre, dtype=torch.int64, device=self.device)
            self.gap_post_t: torch.Tensor | None = torch.tensor(gp_post, dtype=torch.int64, device=self.device)
            self.gap_rect_t: torch.Tensor | None = torch.tensor(gp_rect, dtype=torch.bool, device=self.device)
            if self.gf_2comp_t is not None:
                is_axon_pre = [bool(r and (pr in gf_pos_map)) for pr, r in zip(gp_pre, gp_rect)]
                axon_pos = [gf_pos_map[pr] if ap else 0 for pr, ap in zip(gp_pre, is_axon_pre)]
                self.gap_use_axon_t: torch.Tensor | None = torch.tensor(
                    is_axon_pre, dtype=torch.bool, device=self.device
                )
                self.gap_axon_pos_t: torch.Tensor | None = torch.tensor(
                    axon_pos, dtype=torch.int64, device=self.device
                )
            else:
                self.gap_use_axon_t = None
                self.gap_axon_pos_t = None
        else:
            self.gap_pre_t = None
            self.gap_post_t = None
            self.gap_rect_t = None
            self.gap_use_axon_t = None
            self.gap_axon_pos_t = None

        # Causal silencing roster (zeroes outgoing delayed spikes/graded release)
        if silence_idx is not None and len(silence_idx) > 0:
            s_arr = np.unique(np.asarray(silence_idx, dtype=np.int64))
            self.silence_t: torch.Tensor | None = torch.tensor(s_arr, dtype=torch.int64, device=self.device)
        else:
            self.silence_t = None

        # V3 Generalized K_Ca SFA roster
        if sfa_idx is not None and len(sfa_idx) > 0 and p.mode == "coba" and p.delta_g_sfa > 0.0:
            sfa_arr = np.unique(np.asarray(sfa_idx, dtype=np.int64))
            self.sfa_t: torch.Tensor | None = torch.tensor(sfa_arr, dtype=torch.int64, device=self.device)
            self.k_sfa = int(len(sfa_arr))
        else:
            self.sfa_t = None
            self.k_sfa = 0

        # V3 I_h / HCN rebound roster
        if ih_idx is not None and len(ih_idx) > 0 and p.mode == "coba" and p.g_ih_max > 0.0:
            ih_arr = np.unique(np.asarray(ih_idx, dtype=np.int64))
            self.ih_t: torch.Tensor | None = torch.tensor(ih_arr, dtype=torch.int64, device=self.device)
            self.k_ih = int(len(ih_arr))
        else:
            self.ih_t = None
            self.k_ih = 0

        # V3 Cell-class tonic resting excitatory conductance (default OFF)
        self.tonic_t: torch.Tensor | None = None
        self.tonic_g_t: torch.Tensor | None = None
        if p.mode == "coba":
            tonic_acc: dict[int, float] = {}
            if tonic_idx is not None and len(tonic_idx) > 0 and p.g_tonic_e > 0.0:
                for ix in np.unique(np.asarray(tonic_idx, dtype=np.int64)):
                    tonic_acc[int(ix)] = tonic_acc.get(int(ix), 0.0) + float(p.g_tonic_e)
            if tonic_groups:
                for idxs, g_val in tonic_groups:
                    gv = float(g_val)
                    if gv > 0.0 and len(idxs) > 0:
                        for ix in np.unique(np.asarray(idxs, dtype=np.int64)):
                            tonic_acc[int(ix)] = tonic_acc.get(int(ix), 0.0) + gv
            if tonic_acc:
                t_keys = sorted(tonic_acc.keys())
                t_vals = [tonic_acc[k] for k in t_keys]
                self.tonic_t = torch.tensor(t_keys, dtype=torch.int64, device=self.device)
                self.tonic_g_t = torch.tensor(t_vals, dtype=torch.float32, device=self.device).unsqueeze(1)

        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.reset_state(seed=seed)

    def _h_inf(self, v: torch.Tensor) -> torch.Tensor:
        p = self.params
        x = ((v - p.v_ih_half) / max(1e-3, p.k_ih_mv)).clamp(-40.0, 40.0)
        return torch.sigmoid(-x)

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
            self.g_slow = (
                torch.zeros((N, B), dtype=torch.float32, device=self.device) if self.W_slow is not None else None
            )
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
        # V3 2-comp GF axonal compartment state
        if self.gf_2comp_t is not None:
            self.v_axon: torch.Tensor | None = torch.full(
                (self.k_gf, B), p.v_rest, dtype=torch.float32, device=self.device
            )
            self.ap_timer: torch.Tensor | None = torch.zeros(
                (self.k_gf, B), dtype=torch.int32, device=self.device
            )
        else:
            self.v_axon = None
            self.ap_timer = None
        # V3 Generalized K_Ca SFA & I_h states
        self.g_sfa: torch.Tensor | None = (
            torch.zeros((self.k_sfa, B), dtype=torch.float32, device=self.device) if self.k_sfa > 0 else None
        )
        if self.ih_t is not None:
            h0 = float(1.0 / (1.0 + math.exp(max(-40.0, min(40.0, (p.v_rest - p.v_ih_half) / max(1e-3, p.k_ih_mv))))))
            self.h_act: torch.Tensor | None = torch.full(
                (self.k_ih, B), h0, dtype=torch.float32, device=self.device
            )
        else:
            self.h_act = None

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
        return self._step_coba_v3(poi_idx, poi_probs, graded_ext_idx=graded_ext_idx, graded_ext_mv=graded_ext_mv)

    @torch.no_grad()
    def _step_cuba_exact(
        self,
        poi_idx: torch.Tensor | None,
        poi_probs: torch.Tensor | None,
    ) -> torch.Tensor:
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
    def _step_coba_v3(
        self,
        poi_idx: torch.Tensor | None,
        poi_probs: torch.Tensor | None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = self.params
        ptr = self.delay_ptr

        # 1. Pop delayed spikes (+ graded analog release for non-spiking neurons)
        self._spk_del_f.copy_(self.delay_buf[ptr])
        if self.graded_delay is not None:
            self._spk_del_f.index_copy_(0, self.graded_t, self.graded_delay[ptr])
        if self.silence_t is not None:
            self._spk_del_f.index_fill_(0, self.silence_t, 0.0)

        # 2. Separate excitatory, inhibitory, and optional slow conductances
        syn_e = torch.sparse.mm(self.W_exc, self._spk_del_f)
        syn_i = torch.sparse.mm(self.W_inh, self._spk_del_f)
        self.g_e.mul_(self._a_e).add_(syn_e, alpha=p.g_unit_e)
        self.g_i.mul_(self._a_i).add_(syn_i, alpha=p.g_unit_i)
        if self.W_slow is not None and self.g_slow is not None:
            syn_sl = torch.sparse.mm(self.W_slow, self._spk_del_f)
            self.g_slow.mul_(self._a_slow).add_(syn_sl, alpha=p.g_unit_slow)

        # 3. Exact KCL-symmetric ShakB electrical gap-junction conductance
        #    When gf_2comp_t is active, rectifying pairs whose pre is a 2-comp GF neuron
        #    use v_axon as their pre voltage and place reverse KCL load onto v_axon (not v_dend).
        g_gap_tot: torch.Tensor | None = None
        num_gap: torch.Tensor | None = None
        g_axon_gap_tot: torch.Tensor | None = None
        num_axon_gap: torch.Tensor | None = None
        g_ohm_val = float(p.g_gap if p.g_gap_ohmic is None else p.g_gap_ohmic)
        g_rect_val = float(p.g_gap if p.g_gap_rect is None else p.g_gap_rect)
        if self.gap_pre_t is not None and (g_ohm_val > 0.0 or g_rect_val > 0.0):
            v_pre = self.v.index_select(0, self.gap_pre_t)
            if self.gap_use_axon_t is not None and self.v_axon is not None and self.gap_use_axon_t.any():
                v_pre_ax = self.v_axon.index_select(0, self.gap_axon_pos_t)
                v_pre = torch.where(self.gap_use_axon_t.unsqueeze(1), v_pre_ax, v_pre)
            v_post = self.v.index_select(0, self.gap_post_t)
            dv = v_pre - v_post
            active_gap = torch.where(
                self.gap_rect_t.unsqueeze(1), dv > 0.0, torch.ones_like(dv, dtype=torch.bool)
            )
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

            if self.gap_use_axon_t is not None and self.v_axon is not None and self.gap_use_axon_t.any():
                # Reverse load onto v_axon for 2-comp GF rectifying pairs (KCL-exact!)
                if p.rect_gap_symmetric:
                    ax_m = self.gap_use_axon_t
                    g_axon_gap_tot = torch.zeros_like(self.v_axon)
                    num_axon_gap = torch.zeros_like(self.v_axon)
                    g_axon_gap_tot.index_add_(0, self.gap_axon_pos_t[ax_m], g_eff[ax_m])
                    num_axon_gap.index_add_(0, self.gap_axon_pos_t[ax_m], g_eff[ax_m] * v_post[ax_m])
                    non_ax_m = ~ax_m
                    if non_ax_m.any():
                        g_gap_tot.index_add_(0, self.gap_pre_t[non_ax_m], g_eff[non_ax_m])
                        num_gap.index_add_(0, self.gap_pre_t[non_ax_m], g_eff[non_ax_m] * v_post[non_ax_m])
                else:
                    ohm_m = ~self.gap_rect_t
                    if ohm_m.any():
                        g_ohm = g_eff[ohm_m]
                        g_gap_tot.index_add_(0, self.gap_pre_t[ohm_m], g_ohm)
                        num_gap.index_add_(0, self.gap_pre_t[ohm_m], g_ohm * v_post[ohm_m])
            else:
                if p.rect_gap_symmetric:
                    g_gap_tot.index_add_(0, self.gap_pre_t, g_eff)
                    num_gap.index_add_(0, self.gap_pre_t, g_eff * v_post)
                else:
                    ohm_m = ~self.gap_rect_t
                    if ohm_m.any():
                        g_ohm = g_eff[ohm_m]
                        g_gap_tot.index_add_(0, self.gap_pre_t[ohm_m], g_ohm)
                        num_gap.index_add_(0, self.gap_pre_t[ohm_m], g_ohm * v_post[ohm_m])

        # 4. Build g_tot and num for main (dendritic/soma) compartment
        g_tot = 1.0 + self.g_e + self.g_i
        num = p.v_rest + self.g_e * p.E_e + self.g_i * p.E_i
        if self.g_slow is not None:
            g_tot = g_tot + self.g_slow
            num = num + self.g_slow * p.E_e
        if g_gap_tot is not None and num_gap is not None:
            g_tot = g_tot + g_gap_tot
            num = num + num_gap
        # V3 2-comp GF axial coupling from axon -> dendrite (when axon is sub-threshold)
        if self.gf_2comp_t is not None and self.v_axon is not None and self.ap_timer is not None and p.g_axial_gf > 0.0:
            ax_passive = (self.ap_timer <= 0).to(torch.float32)
            g_ax_eff = ax_passive * float(p.g_axial_gf)
            g_tot.index_add_(0, self.gf_2comp_t, g_ax_eff)
            num.index_add_(0, self.gf_2comp_t, g_ax_eff * self.v_axon)
        # V3 Cell-class tonic resting excitatory conductance
        if self.tonic_t is not None and self.tonic_g_t is not None:
            g_t_exp = self.tonic_g_t.expand(-1, self.batch_size)
            g_tot.index_add_(0, self.tonic_t, g_t_exp)
            num.index_add_(0, self.tonic_t, g_t_exp * p.E_e)
        # External graded photoreceptor drive
        if graded_ext_idx is not None and graded_ext_mv is not None and graded_ext_idx.numel() > 0:
            ext_mv = graded_ext_mv
            if p.graded_noise_mv_std > 0.0:
                ext_mv = ext_mv + torch.randn(
                    ext_mv.shape, generator=self.rng, device=self.device, dtype=torch.float32
                ) * float(p.graded_noise_mv_std)
            if p.graded_ext_g > 0.0:
                gg = float(p.graded_ext_g)
                g_ext_add = torch.full_like(ext_mv, gg)
                g_tot.index_add_(0, graded_ext_idx, g_ext_add)
                num.index_add_(0, graded_ext_idx, (p.v_rest + ext_mv) * gg)
            else:
                num.index_add_(0, graded_ext_idx, ext_mv)
        # Legacy V1/V2 EPG additive SFA
        if self.sfa_epg is not None:
            self.sfa_epg.mul_(self._a_sfa)
            num.index_add_(0, self.epg_t, self.sfa_epg, alpha=-1.0)
        # V3 Generalized K_Ca conductance-based SFA (E_k = -75 mV)
        if self.sfa_t is not None and self.g_sfa is not None:
            self.g_sfa.mul_(self._a_sfa_gen)
            g_tot.index_add_(0, self.sfa_t, self.g_sfa)
            num.index_add_(0, self.sfa_t, self.g_sfa * p.E_k)
        # V3 I_h / HCN rebound conductance (E_h = -30 mV)
        if self.ih_t is not None and self.h_act is not None:
            v_ih = self.v.index_select(0, self.ih_t)
            h_inf = self._h_inf(v_ih)
            self.h_act = h_inf + (self.h_act - h_inf) * self._a_ih
            g_ih = self.h_act * float(p.g_ih_max)
            g_tot.index_add_(0, self.ih_t, g_ih)
            num.index_add_(0, self.ih_t, g_ih * p.E_h)

        # Snapshot pre-update dendrite voltage for passive v_axon step
        v_dend_prev = self.v.index_select(0, self.gf_2comp_t) if self.gf_2comp_t is not None else None

        # Exponential-Euler membrane update
        v_inf = num / g_tot
        if self._tau_m_vec is not None:
            decay = torch.exp(-(p.dt / self._tau_m_vec) * g_tot)
        else:
            decay = torch.exp(-(p.dt / p.tau_m) * g_tot)
        v_next = v_inf + (self.v - v_inf) * decay

        active = self.ref_counter <= 0
        can_upd = active | self.graded_mask.unsqueeze(1) if self.graded_mask is not None else active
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
        if self.sfa_t is not None and self.g_sfa is not None:
            self.g_sfa.add_(spikes.index_select(0, self.sfa_t).to(torch.float32), alpha=float(p.delta_g_sfa))

        # 7. Update 2-comp GF axonal compartment (active AP clamp + passive KCL dynamics)
        if self.gf_2comp_t is not None and self.v_axon is not None and self.ap_timer is not None:
            gf_spk = spikes.index_select(0, self.gf_2comp_t)
            # Passive update for non-clamped axon steps
            g_ax_tot = torch.full_like(self.v_axon, 1.0 + float(p.g_axial_gf))
            num_ax = p.v_rest + float(p.g_axial_gf) * v_dend_prev
            if g_axon_gap_tot is not None and num_axon_gap is not None:
                g_ax_tot = g_ax_tot + g_axon_gap_tot
                num_ax = num_ax + num_axon_gap
            v_ax_inf = num_ax / g_ax_tot
            v_ax_next = v_ax_inf + (self.v_axon - v_ax_inf) * torch.exp(-(p.dt / p.tau_m) * g_ax_tot)

            # Fast repolarization when AP timer ends (1 -> 0), clamp to ap_peak_mv while AP active
            ending_ap = self.ap_timer == 1
            still_ap = self.ap_timer > 1
            dec_ap = torch.clamp(self.ap_timer - 1, min=0)
            self.ap_timer = torch.where(gf_spk, torch.full_like(self.ap_timer, self._ap_steps), dec_ap)

            v_ax_out = torch.where(ending_ap, torch.full_like(v_ax_next, p.v_reset), v_ax_next)
            v_ax_out = torch.where(still_ap | gf_spk, torch.full_like(v_ax_next, float(p.ap_peak_mv)), v_ax_out)
            self.v_axon = v_ax_out

        # 8. Update graded analog release buffer (unit-consistent: rate_hz * dt_s)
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
