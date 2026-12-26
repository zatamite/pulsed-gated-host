"""Raw ungated 3-factor STDP plasticity engine (Phase 1: Controlled Erosion).

Implements strictly UNGATED pair-based 3-factor STDP on PlasticEdgeSet:
  - NO homeostatic scaling
  - NO PE+/PE- prediction-error gating
  - NO upper weight clipping
  - Optional Dale's law sign preservation ONLY (sign * w >= 0)

All operations run strictly under @torch.no_grad().
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from src.connectome import PlasticEdgeSet


VALID_STDP_MODES = ("additive", "soft_bound")


@dataclass
class STDPParams:
    """Raw 3-factor pair-based STDP parameters (additive or soft-bounded)."""

    dt: float = 0.1                 # ms (must match LIFParams.dt)
    tau_plus: float = 20.0          # ms (pre-synaptic trace decay)
    tau_minus: float = 20.0         # ms (post-synaptic trace decay)
    tau_e: float = 500.0            # ms (eligibility trace decay)
    a_plus: float = 1.0             # LTP amplitude
    a_minus: float = 1.0            # LTD amplitude
    enforce_dales_sign: bool = True # Optional sign-only floor (NO upper clip in additive mode)
    blowup_threshold: float = 1e5   # mV threshold for flagging numerical divergence
    mode: str = "additive"          # "additive" (v1.0/v2.0 default) or "soft_bound" (v2.1)
    bound_mult: float = 2.5         # Per-edge ceiling multiplier for soft_bound mode
    w_syn: float = 0.275            # Minimum baseline scale for soft_bound w_max (mV)


def estimate_stdp_vram_bytes(n_neurons: int, n_edges: int, batch_size: int) -> int:
    """Estimate bytes allocated by STDP traces and plastic weight tensors."""
    # float32 (4 bytes): x_pre [N,B], x_post [N,B], e_trace [E,B], weights [E,B]
    # + temp edge scratch (~2 * [E,B])
    n_floats = 2 * n_neurons * batch_size + 4 * n_edges * batch_size
    return int(n_floats * 4)


class UngatedThreeFactorSTDP:
    """Vectorized ungated 3-factor STDP with per-batch-lane learning rates eta [B]."""

    def __init__(
        self,
        plastic_edges: PlasticEdgeSet,
        n_neurons: int,
        etas: list[float],
        params: STDPParams | None = None,
        safety_headroom_gb: float = 1.0,
        lane_modes: list[str] | None = None,
    ) -> None:
        self.edges = plastic_edges
        self.n_neurons = int(n_neurons)
        self.batch_size = plastic_edges.batch_size
        self.device = plastic_edges.weights.device
        self.params = params or STDPParams()

        if len(etas) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} learning rates, got {len(etas)}")

        if lane_modes is None:
            lane_modes = [self.params.mode] * self.batch_size
        if len(lane_modes) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} lane_modes, got {len(lane_modes)}")
        for lm in lane_modes:
            if lm not in VALID_STDP_MODES:
                raise ValueError(f"Unknown STDP mode '{lm}'. Valid: {VALID_STDP_MODES}")
        self.lane_modes = list(lane_modes)

        # VRAM pre-flight check before allocating [E, B] and [N, B]
        est_bytes = estimate_stdp_vram_bytes(self.n_neurons, self.edges.n_edges, self.batch_size)
        if self.device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            headroom_bytes = int(safety_headroom_gb * (1024 ** 3))
            if est_bytes + headroom_bytes > free_bytes:
                raise MemoryError(
                    f"STDP allocation estimate ({est_bytes / 1e9:.2f} GB) + "
                    f"{safety_headroom_gb:.1f} GB headroom exceeds free VRAM "
                    f"({free_bytes / 1e9:.2f} GB free / {total_bytes / 1e9:.2f} GB total). "
                    "Reduce max_edges or batch_size."
                )

        p = self.params
        self._decay_plus = math.exp(-p.dt / p.tau_plus)
        self._decay_minus = math.exp(-p.dt / p.tau_minus)
        self._decay_e = math.exp(-p.dt / p.tau_e)

        self.etas = torch.tensor(etas, dtype=torch.float32, device=self.device).view(1, self.batch_size)
        self._mask_soft = torch.tensor(
            [lm == "soft_bound" for lm in self.lane_modes],
            dtype=torch.bool,
            device=self.device,
        ).view(1, self.batch_size)
        self._any_soft = bool(self._mask_soft.any().item())
        self._w_max = (p.bound_mult * torch.clamp(self.edges.w_init.abs(), min=p.w_syn)).unsqueeze(1).contiguous()

        self.x_pre = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)
        self.x_post = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)
        self.e_trace = torch.zeros((self.edges.n_edges, self.batch_size), dtype=torch.float32, device=self.device)

        self._w_init_norm = torch.linalg.vector_norm(self.edges.w_init).clamp(min=1e-12)
        self._sign_col = self.edges.sign.unsqueeze(1)
        self._diverged = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        self.t_blowup_ms: list[float | None] = [None for _ in range(self.batch_size)]
        self.est_vram_mb = float(est_bytes / (1024 ** 2))

    @torch.no_grad()
    def update(
        self,
        spikes_nb: torch.Tensor,
        mod_signal: float = 1.0,
        t_ms: float = 0.0,
        gate_post: torch.Tensor | None = None,
    ) -> None:
        """Apply one 3-factor STDP step (additive or multiplicative soft_bound).

        Equations:
            x_pre  <- x_pre * exp(-dt/tau_+) + s
            x_post <- x_post * exp(-dt/tau_-) + s
            e_k    <- e_k * exp(-dt/tau_e) + a_+ * x_pre[pre] * s[post] - a_- * x_post[post] * s[pre]
            w_k    <- w_k + sign_k * (eta_b * M(t) * gate_edge * dt) * e_eff

        For "soft_bound" lanes:
            w_max = bound_mult * max(|w_init|, w_syn)
            e_eff = e_k * clamp(1 - |w_k|/w_max, 0)  if e_k >= 0
                  = e_k * clamp(|w_k|/w_max, 0)      if e_k < 0
        """
        p = self.params
        spk_f = spikes_nb.to(torch.float32)

        # Update per-neuron spike traces
        self.x_pre.mul_(self._decay_plus).add_(spk_f)
        self.x_post.mul_(self._decay_minus).add_(spk_f)

        # Decay eligibility trace
        self.e_trace.mul_(self._decay_e)

        # Pair-based STDP terms on plastic edges (only compute when any spike occurred)
        if spikes_nb.any():
            pre_s = spk_f.index_select(0, self.edges.pre_idx)
            post_s = spk_f.index_select(0, self.edges.post_idx)
            pre_tr = self.x_pre.index_select(0, self.edges.pre_idx)
            post_tr = self.x_post.index_select(0, self.edges.post_idx)
            self.e_trace.add_(p.a_plus * (pre_tr * post_s) - p.a_minus * (post_tr * pre_s))

        # Apply chemical wash M(t) (with optional postsynaptic gate G_post[N, B])
        active_lanes = (~self._diverged).to(torch.float32).view(1, self.batch_size)
        scale = self.etas * (float(mod_signal) * p.dt) * active_lanes
        if (scale != 0.0).any():
            if self._any_soft:
                ratio = self.edges.weights.abs() / self._w_max
                ltp_fac = torch.clamp(1.0 - ratio, min=0.0)
                ltd_fac = torch.clamp(ratio, min=0.0)
                e_soft = torch.where(self.e_trace >= 0.0, self.e_trace * ltp_fac, self.e_trace * ltd_fac)
                e_eff = torch.where(self._mask_soft, e_soft, self.e_trace)
            else:
                e_eff = self.e_trace

            if gate_post is not None:
                gate_edge = gate_post.index_select(0, self.edges.post_idx)
                step_scale = scale * gate_edge
            else:
                step_scale = scale

            self.edges.weights.add_(self._sign_col * e_eff * step_scale)
            if p.enforce_dales_sign:
                mag = torch.clamp(self.edges.weights * self._sign_col, min=0.0)
                self.edges.weights.copy_(mag * self._sign_col)

        # Detect numerical blowup cleanly per batch lane without hiding it
        if self.edges.n_edges > 0:
            w = self.edges.weights
            bad_finite = (~torch.isfinite(w)).any(dim=0)
            bad_mag = w.abs().amax(dim=0) > p.blowup_threshold
            newly_bad = (bad_finite | bad_mag) & (~self._diverged)
            if newly_bad.any():
                for b in range(self.batch_size):
                    if bool(newly_bad[b].item()):
                        self._diverged[b] = True
                        self.t_blowup_ms[b] = float(t_ms)
                        # Freeze diverged lane weights at finite sentinel 0 only for continued plotting of other lanes
                        # (actually restore NaN/inf to clamp so other lanes in SpMM don't get corrupted)
                        bad_col = w[:, b]
                        w[:, b] = torch.nan_to_num(bad_col, nan=0.0, posinf=p.blowup_threshold, neginf=-p.blowup_threshold)
                        w[:, b].clamp_(-p.blowup_threshold, p.blowup_threshold)

    @torch.no_grad()
    def weight_stats(self) -> dict[str, Any]:
        """Compute per-lane plastic weight statistics."""
        w = self.edges.weights
        w_init = self.edges.w_init.unsqueeze(1)
        abs_w = w.abs()
        diff_norm = torch.linalg.vector_norm(w - w_init, dim=0)
        rel_drift = diff_norm / self._w_init_norm
        zero_frac = (abs_w <= 1e-6).float().mean(dim=0)
        huge_frac = (abs_w >= 10.0 * self.edges.w_init.abs().mean().clamp(min=1e-6)).float().mean(dim=0)
        return {
            "mean_abs_w": [float(x) for x in abs_w.mean(dim=0).cpu().tolist()],
            "std_abs_w": [float(x) for x in abs_w.std(dim=0).cpu().tolist()],
            "max_abs_w": [float(x) for x in abs_w.amax(dim=0).cpu().tolist()],
            "rel_l2_drift": [float(x) for x in rel_drift.cpu().tolist()],
            "zeroed_frac": [float(x) for x in zero_frac.cpu().tolist()],
            "gt_10x_mean_init_frac": [float(x) for x in huge_frac.cpu().tolist()],
            "mean_abs_e": [float(x) for x in self.e_trace.abs().mean(dim=0).cpu().tolist()],
            "diverged": [bool(x) for x in self._diverged.cpu().tolist()],
            "t_blowup_ms": list(self.t_blowup_ms),
        }
