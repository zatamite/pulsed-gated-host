"""Vectorized CUDA 2D Gaussian odor-plume arena for EGHH Milestone C (eghh03).

Supports arbitrary batch_size (B) embodied flies running in parallel alongside
the FlyWire v783 LIF connectome. Pure kinematics and sensory sampling only --
ZERO hardcoded chemotaxis rules and ZERO autograd (@torch.no_grad()).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class ArenaParams:
    """Geometry and sensory parameters for the circular 2D odor-plume arena."""

    radius_mm: float = 100.0
    wall_pad_mm: float = 4.0
    plume0_xy: tuple[float, float] = (-45.0, 0.0)   # Odor D
    plume1_xy: tuple[float, float] = (45.0, 0.0)    # Odor E
    sigma_mm: float = 35.0
    core_radius_mm: float = 28.0
    ant_span_mm: float = 6.0
    ant_angle_deg: float = 45.0
    exploratory_sigma_rad_sqrt_s: float = 0.35
    max_omega_rad_s: float = 6.0


class OdorPlumeArena:
    """Batched 2D circular arena with 1 or 2 Gaussian odor plumes and bilateral antennae."""

    def __init__(
        self,
        batch_size: int,
        params: ArenaParams | None = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
        single_plume: bool = False,
    ) -> None:
        self.batch_size = int(batch_size)
        self.params = params or ArenaParams()
        self.device = torch.device(device)
        self.single_plume = bool(single_plume)
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))

        p = self.params
        self._max_r = p.radius_mm - p.wall_pad_mm
        self._ant_rad = math.radians(p.ant_angle_deg)
        self._inv_2sig2 = 1.0 / (2.0 * p.sigma_mm * p.sigma_mm)
        self._p0x, self._p0y = p.plume0_xy
        self._p1x, self._p1y = p.plume1_xy

        self.x = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        self.y = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        self.theta = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        self.tracks_x: list[np.ndarray] = []
        self.tracks_y: list[np.ndarray] = []
        self.tracks_c0: list[np.ndarray] = []
        self.tracks_c1: list[np.ndarray] = []

    @torch.no_grad()
    def reset(
        self,
        init_x: float | torch.Tensor = 0.0,
        init_y: float | torch.Tensor = 0.0,
        init_theta: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self.rng.manual_seed(int(seed))
        B = self.batch_size
        if isinstance(init_x, torch.Tensor):
            self.x.copy_(init_x.to(device=self.device, dtype=torch.float32))
        else:
            self.x.fill_(float(init_x))
        if isinstance(init_y, torch.Tensor):
            self.y.copy_(init_y.to(device=self.device, dtype=torch.float32))
        else:
            self.y.fill_(float(init_y))
        if init_theta is None:
            self.theta.copy_(torch.rand(B, generator=self.rng, device=self.device) * (2.0 * math.pi) - math.pi)
        else:
            self.theta.copy_(init_theta.to(device=self.device, dtype=torch.float32))
        self.tracks_x.clear()
        self.tracks_y.clear()
        self.tracks_c0.clear()
        self.tracks_c1.clear()

    @torch.no_grad()
    def sample_antennae(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (c0_L, c0_R, c1_L, c1_R, in_core0, in_core1), each shape [B]."""
        p = self.params
        ang_l = self.theta + self._ant_rad
        ang_r = self.theta - self._ant_rad
        xl = self.x + p.ant_span_mm * torch.cos(ang_l)
        yl = self.y + p.ant_span_mm * torch.sin(ang_l)
        xr = self.x + p.ant_span_mm * torch.cos(ang_r)
        yr = self.y + p.ant_span_mm * torch.sin(ang_r)

        d1_l2 = (xl - self._p1x).square() + (yl - self._p1y).square()
        d1_r2 = (xr - self._p1x).square() + (yr - self._p1y).square()
        c1_l = torch.exp(-d1_l2 * self._inv_2sig2)
        c1_r = torch.exp(-d1_r2 * self._inv_2sig2)
        d1_body = torch.sqrt((self.x - self._p1x).square() + (self.y - self._p1y).square())
        in_core1 = d1_body <= p.core_radius_mm

        if self.single_plume:
            c0_l = torch.zeros_like(c1_l)
            c0_r = torch.zeros_like(c1_r)
            in_core0 = torch.zeros_like(in_core1)
        else:
            d0_l2 = (xl - self._p0x).square() + (yl - self._p0y).square()
            d0_r2 = (xr - self._p0x).square() + (yr - self._p0y).square()
            c0_l = torch.exp(-d0_l2 * self._inv_2sig2)
            c0_r = torch.exp(-d0_r2 * self._inv_2sig2)
            d0_body = torch.sqrt((self.x - self._p0x).square() + (self.y - self._p0y).square())
            in_core0 = d0_body <= p.core_radius_mm

        return c0_l, c0_r, c1_l, c1_r, in_core0, in_core1

    @torch.no_grad()
    def step(
        self,
        omega_rad_s: torch.Tensor,
        speed_mm_s: torch.Tensor,
        dt_s: float,
        noise_override: torch.Tensor | None = None,
    ) -> None:
        """Advance heading and (x, y) with soft circular wall reflection."""
        p = self.params
        omega = omega_rad_s.clamp(-p.max_omega_rad_s, p.max_omega_rad_s)
        if noise_override is None:
            d_noise = (
                torch.randn(self.batch_size, generator=self.rng, device=self.device)
                * (p.exploratory_sigma_rad_sqrt_s * math.sqrt(dt_s))
            )
        else:
            d_noise = noise_override
        self.theta = self.theta + omega * dt_s + d_noise
        self.x = self.x + speed_mm_s * dt_s * torch.cos(self.theta)
        self.y = self.y + speed_mm_s * dt_s * torch.sin(self.theta)

        # Soft circular wall reflection keeping flies inside r <= radius_mm - wall_pad_mm
        r = torch.sqrt(self.x.square() + self.y.square())
        hit = r > self._max_r
        if bool(hit.any().item()):
            nx = self.x / r.clamp(min=1e-6)
            ny = self.y / r.clamp(min=1e-6)
            vx = torch.cos(self.theta)
            vy = torch.sin(self.theta)
            dot = vx * nx + vy * ny
            rx = vx - 2.0 * dot * nx
            ry = vy - 2.0 * dot * ny
            # Only reflect if heading outward
            outward = hit & (dot > 0.0)
            self.theta = torch.where(outward, torch.atan2(ry, rx), self.theta)
            self.x = torch.where(hit, nx * self._max_r, self.x)
            self.y = torch.where(hit, ny * self._max_r, self.y)

    @torch.no_grad()
    def record(self, in_core0: torch.Tensor, in_core1: torch.Tensor) -> None:
        self.tracks_x.append(self.x.detach().cpu().numpy().copy())
        self.tracks_y.append(self.y.detach().cpu().numpy().copy())
        self.tracks_c0.append(in_core0.detach().cpu().numpy().copy())
        self.tracks_c1.append(in_core1.detach().cpu().numpy().copy())

    def summarize(self) -> dict[str, Any]:
        """Return per-lane trajectory arrays and plume dwell / distance metrics."""
        tx = np.stack(self.tracks_x, axis=0)   # [T, B]
        ty = np.stack(self.tracks_y, axis=0)   # [T, B]
        tc0 = np.stack(self.tracks_c0, axis=0).astype(np.float64)
        tc1 = np.stack(self.tracks_c1, axis=0).astype(np.float64)
        d0 = np.sqrt((tx - self._p0x) ** 2 + (ty - self._p0y) ** 2)
        d1 = np.sqrt((tx - self._p1x) ** 2 + (ty - self._p1y) ** 2)
        return {
            "x": tx, "y": ty,
            "frac_core0": [float(v) for v in tc0.mean(axis=0)],
            "frac_core1": [float(v) for v in tc1.mean(axis=0)],
            "mean_dist0": [float(v) for v in d0.mean(axis=0)],
            "mean_dist1": [float(v) for v in d1.mean(axis=0)],
        }
