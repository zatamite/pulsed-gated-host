"""Volume 4.2 Continuous Sub-Resting Graded-Release Biophysical Simulator (`v4/engine/v4_graded_sim.py`).

Zero edits to frozen `v3/engine/v3_sim.py`. Subclasses `V3BiophysicalSimulator` to add
default-OFF continuous sigmoid analog release (`graded_mode = "sigmoid"`) for non-spiking
*Drosophila* neurons (`Delta7`, lamina `L1/L2/L3/L5`, medulla `Mi1/Tm3`), fixing the hard
zero-clamp at `v_rest = -52.0 mV` that silenced:
  1. `Delta7` surround inhibition when self-Glu holds `Delta7` near `-53.4 mV`, and
  2. Sign-inverting `L1 -> Mi1` contrast modulation around dark rest.

Strictly `@torch.no_grad()`, zero per-edge weight edits, zero backprop.
`verify_v42_parity()` asserts 0 spike mismatches over 200 steps vs `V3BiophysicalSimulator`
when `graded_mode == "relu_vrest"`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params


@dataclass
class V4GradedParams(V3Params):
    graded_mode: str = "relu_vrest"   # "relu_vrest" (exact V3 default) or "sigmoid"
    graded_v_half_mv: float = -54.0   # Sigmoid half-release voltage (mV)
    graded_k_mv: float = 2.5          # Sigmoid slope factor (mV)


class V4GradedBiophysicalSimulator(V3BiophysicalSimulator):
    """COBA simulator with optional per-group sigmoid sub-resting graded release."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: V4GradedParams,
        W_exc: torch.Tensor | None = None,
        W_inh: torch.Tensor | None = None,
        W_slow: torch.Tensor | None = None,
        epg_idx=None,
        graded_idx=None,
        graded_groups: list[tuple[np.ndarray | list[int], float, float, float]] | None = None,
        gap_pairs=None,
        silence_idx=None,
        gf_2comp_idx=None,
        sfa_idx=None,
        ih_idx=None,
        tonic_idx=None,
        tonic_groups=None,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> None:
        if params.graded_mode not in ("relu_vrest", "sigmoid"):
            raise ValueError(f"Unknown graded_mode: {params.graded_mode}")

        # Merge graded_groups indices into graded_idx so base class allocates graded_delay/mask
        if graded_groups:
            merged_parts = [np.asarray(g[0], dtype=np.int64) for g in graded_groups if len(g[0]) > 0]
            if graded_idx is not None and len(graded_idx) > 0:
                merged_parts.append(np.asarray(graded_idx, dtype=np.int64))
            graded_idx_all = np.unique(np.concatenate(merged_parts)) if merged_parts else None
        else:
            graded_idx_all = graded_idx

        super().__init__(
            n_neurons=n_neurons,
            batch_size=batch_size,
            params=params,
            W_exc=W_exc,
            W_inh=W_inh,
            W_slow=W_slow,
            epg_idx=epg_idx,
            graded_idx=graded_idx_all,
            gap_pairs=gap_pairs,
            silence_idx=silence_idx,
            gf_2comp_idx=gf_2comp_idx,
            sfa_idx=sfa_idx,
            ih_idx=ih_idx,
            tonic_idx=tonic_idx,
            tonic_groups=tonic_groups,
            device=device,
            seed=seed,
        )

        # Per-neuron sigmoid vectors aligned with self.graded_t
        self._gr_vhalf_t: torch.Tensor | None = None
        self._gr_k_t: torch.Tensor | None = None
        self._gr_gain_t: torch.Tensor | None = None
        if self.graded_t is not None and params.graded_mode == "sigmoid":
            gr_cpu = self.graded_t.detach().cpu().numpy()
            pos_map = {int(ix): pos for pos, ix in enumerate(gr_cpu)}
            k_n = len(gr_cpu)
            vh = np.full(k_n, float(params.graded_v_half_mv), dtype=np.float32)
            kk = np.full(k_n, max(1e-3, float(params.graded_k_mv)), dtype=np.float32)
            gn = np.full(k_n, float(params.graded_gain_hz), dtype=np.float32)
            if graded_groups:
                for grp_idx, g_vh, g_k, g_gain in graded_groups:
                    for ix in np.asarray(grp_idx, dtype=np.int64):
                        p = pos_map.get(int(ix))
                        if p is not None:
                            vh[p] = float(g_vh)
                            kk[p] = max(1e-3, float(g_k))
                            gn[p] = float(g_gain)
            self._gr_vhalf_t = torch.from_numpy(vh).to(self.device).unsqueeze(1)
            self._gr_k_t = torch.from_numpy(kk).to(self.device).unsqueeze(1)
            self._gr_gain_t = torch.from_numpy(gn).to(self.device).unsqueeze(1)

    @torch.no_grad()
    def _step_coba_v3(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.params.graded_mode == "relu_vrest" or self.graded_delay is None or self._gr_vhalf_t is None:
            return super()._step_coba_v3(poi_idx, poi_probs, graded_ext_idx, graded_ext_mv)

        # Save pointer written in step 8 (super() advances self.delay_ptr by +1)
        write_ptr = self.delay_ptr
        spikes = super()._step_coba_v3(poi_idx, poi_probs, graded_ext_idx, graded_ext_mv)

        # Override ONLY Step 8: continuous sub-resting sigmoid graded release
        v_gr = self.v.index_select(0, self.graded_t)
        sig = torch.sigmoid((v_gr - self._gr_vhalf_t) / self._gr_k_t)
        self.graded_delay[write_ptr].copy_(sig * (self._gr_gain_t * (self.params.dt * 1e-3)))
        return spikes


@torch.no_grad()
def verify_v42_parity(
    n_neurons: int,
    W_exc: torch.Tensor,
    W_inh: torch.Tensor,
    graded_idx: np.ndarray,
    poi_idx: torch.Tensor,
    poi_rates: torch.Tensor,
    dev: torch.device,
    steps: int = 200,
) -> dict[str, int]:
    """Assert 0 spike mismatches over `steps` vs `V3BiophysicalSimulator` in `relu_vrest` mode."""
    B = 2
    p3 = V3Params(mode="coba", g_unit_e=0.0053, g_unit_i=0.0080, graded_gain_hz=500.0)
    p4 = V4GradedParams(mode="coba", g_unit_e=0.0053, g_unit_i=0.0080, graded_gain_hz=500.0, graded_mode="relu_vrest")
    ref = V3BiophysicalSimulator(n_neurons, B, p3, W_exc=W_exc, W_inh=W_inh, graded_idx=graded_idx, device=dev, seed=4201)
    v4 = V4GradedBiophysicalSimulator(n_neurons, B, p4, W_exc=W_exc, W_inh=W_inh, graded_idx=graded_idx, device=dev, seed=4201)
    pi_r, pp_r = ref.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)
    pi_4, pp_4 = v4.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)

    mismatches = 0
    total_spk = 0
    for _ in range(steps):
        sr = ref.step(pi_r, pp_r)
        s4 = v4.step(pi_4, pp_4)
        mismatches += int((sr != s4).sum().item())
        total_spk += int(sr.sum().item())
    assert mismatches == 0, f"V4GradedBiophysicalSimulator parity failed: {mismatches} mismatches!"
    return {"steps": steps, "total_ref_spikes": total_spk, "mismatches": mismatches}
