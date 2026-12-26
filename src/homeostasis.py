"""Local biologically plausible homeostatic banks for Phase 2 (PGHH v2.0).

Implements strictly local, gradient-free stabilizers on PlasticEdgeSet [E, B]:
  - mode="none"  : No homeostasis (in-run regression of Phase 1).
  - mode="scale" : Multiplicative firing-rate scaling toward calibrated r_target
                   (with silent-neuron preservation and mild complementary I scaling).
  - mode="norm"  : Soft separate E/I incoming synaptic budget normalization
                   (heterosynaptic competition via scatter/index_add_).
  - mode="both"  : Soft E/I normalization followed by multiplicative rate scaling.

All operations execute strictly under @torch.no_grad() with strict Dale's-law
sign preservation (sign * w >= 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from src.connectome import PlasticEdgeSet

VALID_MODES = ("none", "scale", "norm", "both")


@dataclass
class HomeostasisParams:
    """Parameters controlling local homeostatic stabilization."""

    dt: float = 0.1                    # ms (must match LIFParams.dt)
    tau_rate: float = 250.0            # ms (EMA firing-rate time constant)
    r_cap: float = 25.0                # Hz (biological ceiling on target rate)
    r_base_upscale_min: float = 0.5    # Hz (do not upscale neurons with r_base <= 0.5)
    homeo_interval_ms: float = 10.0    # ms (apply homeostatic bank every 100 steps)
    gamma_scale: float = 0.002         # multiplicative rate scaling gain per update
    inh_scale_ratio: float = 0.5       # complementary inhibitory scaling fraction
    scale_min: float = 0.85            # per-update min scaling factor
    scale_max: float = 1.15            # per-update max scaling factor
    alpha_norm: float = 0.15           # soft E/I normalization relaxation per update
    norm_ratio_min: float = 0.5        # min budget ratio clamp
    norm_ratio_max: float = 2.0        # max budget ratio clamp

    @property
    def interval_steps(self) -> int:
        return max(1, int(round(self.homeo_interval_ms / self.dt)))


class HomeostaticBank:
    """Vectorized per-lane homeostatic stabilizer operating on PlasticEdgeSet."""

    def __init__(
        self,
        plastic_edges: PlasticEdgeSet,
        n_neurons: int,
        lane_modes: list[str],
        params: HomeostasisParams | None = None,
    ) -> None:
        self.edges = plastic_edges
        self.n_neurons = int(n_neurons)
        self.batch_size = plastic_edges.batch_size
        self.device = plastic_edges.weights.device
        self.params = params or HomeostasisParams()

        if len(lane_modes) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} lane modes, got {len(lane_modes)}")
        for m in lane_modes:
            if m not in VALID_MODES:
                raise ValueError(f"Unknown homeostasis mode '{m}'. Valid: {VALID_MODES}")
        self.lane_modes = list(lane_modes)

        p = self.params
        self._decay_rate = math.exp(-p.dt / p.tau_rate)
        self._spike_to_hz = 1000.0 / p.tau_rate
        self._interval_steps = p.interval_steps

        # Per-lane boolean masks [1, B]
        self.mask_norm = torch.tensor(
            [m in ("norm", "both") for m in self.lane_modes],
            dtype=torch.bool,
            device=self.device,
        ).view(1, self.batch_size)
        self.mask_scale = torch.tensor(
            [m in ("scale", "both") for m in self.lane_modes],
            dtype=torch.bool,
            device=self.device,
        ).view(1, self.batch_size)

        # Edge polarity masks [E] and [E, 1]
        self._is_exc = self.edges.sign > 0.0
        self._is_inh = ~self._is_exc
        self._is_exc_col = self._is_exc.unsqueeze(1)
        self._is_inh_col = self._is_inh.unsqueeze(1)
        self._sign_col = self.edges.sign.unsqueeze(1)

        # Precompute initial incoming E and I weight budgets per postsynaptic neuron [N, 1]
        w_init_abs = self.edges.w_init.abs()
        self.S_exc0 = torch.zeros((self.n_neurons, 1), dtype=torch.float32, device=self.device)
        self.S_inh0 = torch.zeros((self.n_neurons, 1), dtype=torch.float32, device=self.device)
        if self.edges.n_edges > 0:
            self.S_exc0[:, 0].index_add_(0, self.edges.post_idx, w_init_abs * self._is_exc.to(torch.float32))
            self.S_inh0[:, 0].index_add_(0, self.edges.post_idx, w_init_abs * self._is_inh.to(torch.float32))
        self._has_exc0 = self.S_exc0 > 0.0
        self._has_inh0 = self.S_inh0 > 0.0

        # Rolling rate state [N, B] and calibrated target [N, 1]
        self.r_base = torch.zeros((self.n_neurons, 1), dtype=torch.float32, device=self.device)
        self.r_target = torch.zeros((self.n_neurons, 1), dtype=torch.float32, device=self.device)
        self.r_est = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)
        self._allow_upscale = torch.zeros((self.n_neurons, 1), dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def set_baseline_rates(self, r_base_n: torch.Tensor) -> None:
        """Set calibrated baseline firing rates (Hz) from Stage A warmup."""
        if r_base_n.shape == (self.n_neurons,):
            rb = r_base_n.unsqueeze(1)
        elif r_base_n.shape == (self.n_neurons, 1):
            rb = r_base_n
        else:
            raise ValueError(f"Expected r_base shape ({self.n_neurons},) or ({self.n_neurons}, 1), got {tuple(r_base_n.shape)}")
        self.r_base = rb.to(device=self.device, dtype=torch.float32).contiguous()
        self.r_target = torch.clamp(self.r_base, max=self.params.r_cap).contiguous()
        self._allow_upscale = (self.r_base > self.params.r_base_upscale_min).contiguous()
        # Initialize rolling rate estimate at natural baseline to avoid cold-start transient
        self.r_est.copy_(self.r_base.expand(-1, self.batch_size))

    @torch.no_grad()
    def update_rates(self, spikes_nb: torch.Tensor) -> None:
        """Update per-neuron EMA firing rate tracker (in Hz) every dt step."""
        self.r_est.mul_(self._decay_rate).add_(spikes_nb.to(torch.float32), alpha=self._spike_to_hz)

    @torch.no_grad()
    def _apply_soft_ei_norm(self, active_lanes: torch.Tensor) -> None:
        """Soft separate E/I incoming synaptic budget normalization."""
        p = self.params
        w = self.edges.weights
        abs_w = w.abs()
        exc_w = abs_w * self._is_exc_col.to(torch.float32)
        inh_w = abs_w * self._is_inh_col.to(torch.float32)

        S_exc = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)
        S_inh = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)
        S_exc.index_add_(0, self.edges.post_idx, exc_w)
        S_inh.index_add_(0, self.edges.post_idx, inh_w)

        # Keep zeroed incoming sets or non-plastic neurons at ratio 1.0 (avoid NaN / division blowup)
        ones_n = torch.ones_like(S_exc)
        ratio_exc = torch.where(
            self._has_exc0 & (S_exc > 1e-12),
            self.S_exc0 / (S_exc + 1e-6),
            ones_n,
        )
        ratio_inh = torch.where(
            self._has_inh0 & (S_inh > 1e-12),
            self.S_inh0 / (S_inh + 1e-6),
            ones_n,
        )

        factor_exc = (1.0 - p.alpha_norm) + p.alpha_norm * torch.clamp(ratio_exc, min=p.norm_ratio_min, max=p.norm_ratio_max)
        factor_inh = (1.0 - p.alpha_norm) + p.alpha_norm * torch.clamp(ratio_inh, min=p.norm_ratio_min, max=p.norm_ratio_max)

        apply_mask = self.mask_norm & active_lanes
        factor_exc = torch.where(apply_mask, factor_exc, ones_n)
        factor_inh = torch.where(apply_mask, factor_inh, ones_n)

        edge_factor = torch.where(
            self._is_exc_col,
            factor_exc.index_select(0, self.edges.post_idx),
            factor_inh.index_select(0, self.edges.post_idx),
        )
        w.mul_(edge_factor)

    @torch.no_grad()
    def _apply_rate_scaling(self, active_lanes: torch.Tensor) -> None:
        """Multiplicative firing-rate scaling onto postsynaptic plastic E/I synapses."""
        p = self.params
        err = self.r_est - self.r_target
        # Scale down any neuron above target; upscale ONLY neurons with r_base > r_base_upscale_min
        eff_err = torch.where((err > 0.0) | self._allow_upscale, err, torch.zeros_like(err))

        scale_exc = torch.clamp(1.0 - p.gamma_scale * eff_err, min=p.scale_min, max=p.scale_max)
        scale_inh = torch.clamp(1.0 + p.inh_scale_ratio * p.gamma_scale * eff_err, min=p.scale_min, max=p.scale_max)

        ones_n = torch.ones_like(scale_exc)
        apply_mask = self.mask_scale & active_lanes
        scale_exc = torch.where(apply_mask, scale_exc, ones_n)
        scale_inh = torch.where(apply_mask, scale_inh, ones_n)

        edge_scale = torch.where(
            self._is_exc_col,
            scale_exc.index_select(0, self.edges.post_idx),
            scale_inh.index_select(0, self.edges.post_idx),
        )
        self.edges.weights.mul_(edge_scale)

    @torch.no_grad()
    def apply(self, step_num: int, diverged_lanes: torch.Tensor | None = None) -> bool:
        """Apply scheduled homeostatic updates if step_num hits interval. Returns True if applied."""
        if step_num % self._interval_steps != 0 or self.edges.n_edges == 0:
            return False

        if diverged_lanes is not None:
            active_lanes = (~diverged_lanes).view(1, self.batch_size)
        else:
            active_lanes = torch.ones((1, self.batch_size), dtype=torch.bool, device=self.device)

        did_any = False
        # Mode "both" applies Soft E/I Normalization FIRST, then Multiplicative Rate Scaling
        if bool((self.mask_norm & active_lanes).any().item()):
            self._apply_soft_ei_norm(active_lanes)
            did_any = True
        if bool((self.mask_scale & active_lanes).any().item()):
            self._apply_rate_scaling(active_lanes)
            did_any = True

        if did_any:
            # Strict Dale's-law sign preservation (positive factors already preserve sign)
            mag = torch.clamp(self.edges.weights * self._sign_col, min=0.0)
            self.edges.weights.copy_(mag * self._sign_col)
        return did_any
