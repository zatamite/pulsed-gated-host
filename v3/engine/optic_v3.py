"""Volume 3 V3.0 Lamina ON-Pathway Bipolar Filter (`LaminaL1BipolarFilter`).

Fixes Volume 2's clipped `LaminaL1TrueBioFilter` ceiling:
In vivo *Drosophila* L1 (100% glutamatergic) receives histamine from R1-R6 photoreceptors:
  - At steady grey / rest it maintains a tonic baseline glutamatergic output (`rest=0.65`)
    that inhibits downstream Mi1/Tm3 ON-pathway neurons via GluCl.
  - On dark onset (`dark -> 1.0`), L1 depolarizes toward `1.0` (stronger inhibition).
  - On bright ON / light onset (`dark -> 0.0`), L1 **hyperpolarizes** toward `0.0`,
    disinhibiting tonic Mi1/Tm3 so they burst and drive T4a/T4b ON direction-selective cells.
"""

from __future__ import annotations

import math

import numpy as np

from v2.engine.optic_eye_map import (  # re-exported cleanly
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)


class LaminaL1BipolarFilter:
    """Bipolar resting-tonic graded L1 (Glu) filter: rest=0.65, dark->1.0, bright ON->0.0."""

    def __init__(
        self,
        n: int,
        frame_ms: float = 2.0,
        tau_adapt_ms: float = 80.0,
        rest: float = 0.65,
        sustain_gain: float = 0.70,
        trans_gain: float = 0.80,
        init_dark: float = 0.5,
    ) -> None:
        self.alpha = 1.0 - math.exp(-frame_ms / max(1.0, tau_adapt_ms))
        self.rest = float(rest)
        self.sustain_gain = float(sustain_gain)
        self.trans_gain = float(trans_gain)
        self.base = np.full(n, float(init_dark), dtype=np.float32)

    def reset(self, init_dark: float = 0.5) -> None:
        self.base.fill(float(init_dark))

    def step(self, dark: np.ndarray) -> np.ndarray:
        d = np.clip(dark, 0.0, 1.0).astype(np.float32)
        trans = d - self.base
        self.base += self.alpha * (d - self.base)
        out = self.rest + self.sustain_gain * (d - 0.5) + self.trans_gain * trans
        return np.clip(out, 0.0, 1.0).astype(np.float32)
