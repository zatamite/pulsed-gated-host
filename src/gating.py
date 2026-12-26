"""Local zero-backprop gating policies for PGHH v2.1+.

All policies execute strictly under @torch.no_grad() and return a postsynaptic
gate multiplier G_post in [0.0, 1.0] with shape [N, B].

Available policies:
  - AlwaysOnGate            : G_post = 1.0 everywhere (reproduces v2.0 M(t)=1.0).
  - SplitPEGate             : Local prediction-error gate (PE+ / PE-) driven by
                              fast vs slow EMA firing rates per neuron.
  - PulsedOscillatoryPEGate : SplitPEGate multiplied by a nested theta/gamma
                              oscillatory binding window (~25% duty cycle).
  - BatchedGateBank         : Vectorized dispatcher running mixed gate policies
                              across parallel batch lanes in a single [N, B] pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

VALID_GATE_POLICIES = ("always_on", "pe_gate", "pe_pulsed")


@dataclass
class GateParams:
    """Parameters for local PE+/PE- and nested theta/gamma gating."""

    dt: float = 0.1           # ms (must match LIFParams.dt)
    tau_fast: float = 50.0    # ms (fast actual firing-rate EMA)
    tau_pred: float = 400.0   # ms (slow predicted firing-rate EMA)
    r_eps: float = 2.0        # Hz (denominator floor for silent neurons)
    pe_thresh: float = 0.35   # normalized surprise threshold
    k_pe: float = 6.0         # sigmoid sharpness
    theta_hz: float = 6.0     # nested theta rhythm (Hz)
    gamma_hz: float = 40.0    # nested gamma rhythm (Hz)


class AlwaysOnGate:
    """Continuous ungated control policy returning 1.0 everywhere."""

    @torch.no_grad()
    def set_baseline_rates(self, r_base: torch.Tensor) -> None:
        return

    @torch.no_grad()
    def step(self, spikes_nb: torch.Tensor, t_ms: float = 0.0) -> torch.Tensor:
        return torch.ones_like(spikes_nb, dtype=torch.float32)


class SplitPEGate:
    """Local Split Prediction-Error Gate (PE+ / PE-) per neuron [N, B]."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: GateParams | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.n_neurons = int(n_neurons)
        self.batch_size = int(batch_size)
        self.params = params or GateParams()
        self.device = torch.device(device)

        p = self.params
        self._decay_fast = math.exp(-p.dt / p.tau_fast)
        self._decay_pred = math.exp(-p.dt / p.tau_pred)
        self._alpha_fast = 1000.0 / p.tau_fast
        self._alpha_pred = 1000.0 / p.tau_pred

        self.r_fast = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)
        self.r_pred = torch.zeros((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def set_baseline_rates(self, r_base_n: torch.Tensor) -> None:
        rb = r_base_n.unsqueeze(1) if r_base_n.ndim == 1 else r_base_n
        rb = rb.to(device=self.device, dtype=torch.float32)
        self.r_fast.copy_(rb.expand(-1, self.batch_size))
        self.r_pred.copy_(rb.expand(-1, self.batch_size))

    @torch.no_grad()
    def step(self, spikes_nb: torch.Tensor, t_ms: float = 0.0) -> torch.Tensor:
        p = self.params
        spk_f = spikes_nb.to(torch.float32)
        self.r_fast.mul_(self._decay_fast).add_(spk_f, alpha=self._alpha_fast)
        self.r_pred.mul_(self._decay_pred).add_(spk_f, alpha=self._alpha_pred)

        pe_pos = torch.clamp(self.r_fast - self.r_pred, min=0.0)
        pe_neg = torch.clamp(self.r_pred - self.r_fast, min=0.0)
        surprise = (pe_pos + pe_neg) / (self.r_pred + p.r_eps)
        return torch.sigmoid(p.k_pe * (surprise - p.pe_thresh))


def oscillatory_window(t_ms: float, theta_hz: float = 6.0, gamma_hz: float = 40.0) -> float:
    """Nested theta/gamma binary window (~25% duty cycle when both phases > 0)."""
    t_s = float(t_ms) / 1000.0
    theta_on = math.sin(2.0 * math.pi * theta_hz * t_s) > 0.0
    gamma_on = math.sin(2.0 * math.pi * gamma_hz * t_s) > 0.0
    return 1.0 if (theta_on and gamma_on) else 0.0


class PulsedOscillatoryPEGate:
    """Layer 2 + Layer 3: SplitPEGate gated by a nested theta/gamma window."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: GateParams | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.params = params or GateParams()
        self.pe = SplitPEGate(n_neurons, batch_size, params=self.params, device=device)

    @torch.no_grad()
    def set_baseline_rates(self, r_base_n: torch.Tensor) -> None:
        self.pe.set_baseline_rates(r_base_n)

    @torch.no_grad()
    def step(self, spikes_nb: torch.Tensor, t_ms: float = 0.0) -> torch.Tensor:
        g_pe = self.pe.step(spikes_nb, t_ms=t_ms)
        w_osc = oscillatory_window(t_ms, theta_hz=self.params.theta_hz, gamma_hz=self.params.gamma_hz)
        if w_osc == 0.0:
            return torch.zeros_like(g_pe)
        return g_pe


class BatchedGateBank:
    """Vectorized mixed-policy gate bank sharing a single [N, B] PE tracker."""

    def __init__(
        self,
        n_neurons: int,
        lane_policies: list[str],
        params: GateParams | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.n_neurons = int(n_neurons)
        self.batch_size = len(lane_policies)
        self.params = params or GateParams()
        self.device = torch.device(device)

        for pol in lane_policies:
            if pol not in VALID_GATE_POLICIES:
                raise ValueError(f"Unknown gate policy '{pol}'. Valid: {VALID_GATE_POLICIES}")
        self.lane_policies = list(lane_policies)

        self._pe = SplitPEGate(self.n_neurons, self.batch_size, params=self.params, device=self.device)
        self._mask_always = torch.tensor(
            [pol == "always_on" for pol in self.lane_policies],
            dtype=torch.bool,
            device=self.device,
        ).view(1, self.batch_size)
        self._mask_osc = torch.tensor(
            [pol == "pe_pulsed" for pol in self.lane_policies],
            dtype=torch.bool,
            device=self.device,
        ).view(1, self.batch_size)
        self._ones = torch.ones((self.n_neurons, self.batch_size), dtype=torch.float32, device=self.device)

    @property
    def r_fast(self) -> torch.Tensor:
        return self._pe.r_fast

    @property
    def r_pred(self) -> torch.Tensor:
        return self._pe.r_pred

    @torch.no_grad()
    def set_baseline_rates(self, r_base_n: torch.Tensor) -> None:
        self._pe.set_baseline_rates(r_base_n)

    @torch.no_grad()
    def step(self, spikes_nb: torch.Tensor, t_ms: float = 0.0) -> torch.Tensor:
        """Compute per-lane postsynaptic gate multiplier G_post [N, B] in [0, 1]."""
        g_pe = self._pe.step(spikes_nb, t_ms=t_ms)
        g_out = torch.where(self._mask_always, self._ones, g_pe)
        if bool(self._mask_osc.any().item()):
            w_osc = oscillatory_window(t_ms, theta_hz=self.params.theta_hz, gamma_hz=self.params.gamma_hz)
            if w_osc == 0.0:
                g_out = torch.where(self._mask_osc, torch.zeros_like(g_out), g_out)
        return g_out
