"""Volume 4.2 Continuous Sub-Resting Graded-Release Biophysical Simulator (`v4/engine/v4_graded_sim.py`).

Zero edits to frozen `v3/engine/v3_sim.py`. Subclasses `V3BiophysicalSimulator` to add
default-OFF continuous sigmoid analog release (`graded_mode = "sigmoid"`) and optional
per-group mixed `sigmoid` / `relu_vrest` release (`graded_groups` accepting 4-tuples
`(idx, v_half, k, gain)` or 5-tuples `(idx, v_half, k, gain, mode)`) for non-spiking
*Drosophila* neurons (`Delta7`, lamina `L1/L2/L3/L5`, medulla `Mi1/Tm3`).

Strictly `@torch.no_grad()`, zero per-edge weight edits, zero backprop.
`verify_v42_parity()` asserts 0 spike mismatches over 200 steps vs `V3BiophysicalSimulator`
in both pure `relu_vrest` mode and mixed-group all-`relu_vrest` mode.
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
    preserve_g_slow_on_spike: bool = False  # Opt-in: real postsynaptic NMDA conductance persists across somatic spikes


class V4GradedBiophysicalSimulator(V3BiophysicalSimulator):
    """COBA simulator with optional per-group mixed sigmoid / relu_vrest graded release."""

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
        graded_groups: list[tuple] | None = None,
        gap_pairs=None,
        silence_idx=None,
        gf_2comp_idx=None,
        sfa_idx=None,
        ih_idx=None,
        tonic_idx=None,
        tonic_groups=None,
        tau_m_groups: list[tuple[np.ndarray, float]] | None = None,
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
        self._gr_is_sig_t: torch.Tensor | None = None
        if self.graded_t is not None and params.graded_mode == "sigmoid":
            gr_cpu = self.graded_t.detach().cpu().numpy()
            pos_map = {int(ix): pos for pos, ix in enumerate(gr_cpu)}
            k_n = len(gr_cpu)
            vh = np.full(k_n, float(params.graded_v_half_mv), dtype=np.float32)
            kk = np.full(k_n, max(1e-3, float(params.graded_k_mv)), dtype=np.float32)
            gn = np.full(k_n, float(params.graded_gain_hz), dtype=np.float32)
            is_sig = np.ones(k_n, dtype=bool)
            if graded_groups:
                for grp in graded_groups:
                    if len(grp) == 4:
                        grp_idx, g_vh, g_k, g_gain = grp
                        g_mode = "sigmoid"
                    elif len(grp) == 5:
                        grp_idx, g_vh, g_k, g_gain, g_mode = grp
                    else:
                        raise ValueError(f"graded_groups entry must be 4- or 5-tuple, got len={len(grp)}")
                    if g_mode not in ("sigmoid", "relu_vrest"):
                        raise ValueError(f"Unknown graded group mode: {g_mode}")
                    flag = (g_mode == "sigmoid")
                    for ix in np.asarray(grp_idx, dtype=np.int64):
                        p = pos_map.get(int(ix))
                        if p is not None:
                            vh[p] = float(g_vh)
                            kk[p] = max(1e-3, float(g_k))
                            gn[p] = float(g_gain)
                            is_sig[p] = flag
            self._gr_vhalf_t = torch.from_numpy(vh).to(self.device).unsqueeze(1)
            self._gr_k_t = torch.from_numpy(kk).to(self.device).unsqueeze(1)
            self._gr_gain_t = torch.from_numpy(gn).to(self.device).unsqueeze(1)
            self._gr_is_sig_t = torch.from_numpy(is_sig).to(self.device).unsqueeze(1)

        # Optional per-group membrane time constants (e.g., slow Mi1 vs fast Tm3 delay line)
        if tau_m_groups and params.mode == "coba":
            if self._tau_m_vec is None:
                self._tau_m_vec = torch.full((self.n_neurons, 1), float(params.tau_m), dtype=torch.float32, device=self.device)
            for grp_idx, tau_ms in tau_m_groups:
                if len(grp_idx) > 0:
                    ix_t = torch.as_tensor(np.asarray(grp_idx, dtype=np.int64), dtype=torch.int64, device=self.device)
                    self._tau_m_vec[ix_t, 0] = max(0.5, float(tau_ms))

    @torch.no_grad()
    def _step_coba_v3(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Opt-in: preserve slow postsynaptic NMDA conductance across somatic action potentials
        g_slow_expected: torch.Tensor | None = None
        if self.params.preserve_g_slow_on_spike and self.W_slow is not None and self.g_slow is not None:
            del_spk_pre = self.delay_buf[self.delay_ptr].to(torch.float32)
            syn_sl_pre = torch.sparse.mm(self.W_slow, del_spk_pre)
            g_slow_expected = self.g_slow.mul(self._a_slow).add(syn_sl_pre, alpha=float(self.params.g_unit_slow))

        if self.params.graded_mode == "relu_vrest" or self.graded_delay is None or self._gr_vhalf_t is None or self._gr_is_sig_t is None:
            spikes = super()._step_coba_v3(poi_idx, poi_probs, graded_ext_idx, graded_ext_mv)
            if g_slow_expected is not None and self.g_slow is not None:
                self.g_slow.copy_(g_slow_expected)
            return spikes

        # Save pointer written in step 8 (super() advances self.delay_ptr by +1)
        write_ptr = self.delay_ptr
        spikes = super()._step_coba_v3(poi_idx, poi_probs, graded_ext_idx, graded_ext_mv)
        if g_slow_expected is not None and self.g_slow is not None:
            self.g_slow.copy_(g_slow_expected)

        # Override Step 8 ONLY for rows marked sigmoid; preserve exact V3 relu_vrest elsewhere
        v_gr = self.v.index_select(0, self.graded_t)
        sig_out = torch.sigmoid((v_gr - self._gr_vhalf_t) / self._gr_k_t) * (self._gr_gain_t * (self.params.dt * 1e-3))
        if bool(self._gr_is_sig_t.all().item()):
            self.graded_delay[write_ptr].copy_(sig_out)
        else:
            self.graded_delay[write_ptr].copy_(torch.where(self._gr_is_sig_t, sig_out, self.graded_delay[write_ptr]))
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
    """Assert 0 spike mismatches over `steps` vs `V3BiophysicalSimulator` in `relu_vrest` and mixed-group all-`relu_vrest` modes."""
    B = 2
    p3 = V3Params(mode="coba", g_unit_e=0.0053, g_unit_i=0.0080, graded_gain_hz=500.0)
    p4 = V4GradedParams(mode="coba", g_unit_e=0.0053, g_unit_i=0.0080, graded_gain_hz=500.0, graded_mode="relu_vrest")
    p4m = V4GradedParams(mode="coba", g_unit_e=0.0053, g_unit_i=0.0080, graded_gain_hz=500.0, graded_mode="sigmoid")
    ref = V3BiophysicalSimulator(n_neurons, B, p3, W_exc=W_exc, W_inh=W_inh, graded_idx=graded_idx, device=dev, seed=4201)
    v4 = V4GradedBiophysicalSimulator(n_neurons, B, p4, W_exc=W_exc, W_inh=W_inh, graded_idx=graded_idx, device=dev, seed=4201)
    v4m = V4GradedBiophysicalSimulator(
        n_neurons, B, p4m, W_exc=W_exc, W_inh=W_inh,
        graded_groups=[(graded_idx, -54.0, 2.0, 500.0, "relu_vrest")],
        device=dev, seed=4201,
    )
    pi_r, pp_r = ref.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)
    pi_4, pp_4 = v4.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)
    pi_m, pp_m = v4m.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)

    mismatches = 0
    mismatches_mixed = 0
    total_spk = 0
    for _ in range(steps):
        sr = ref.step(pi_r, pp_r)
        s4 = v4.step(pi_4, pp_4)
        sm = v4m.step(pi_m, pp_m)
        mismatches += int((sr != s4).sum().item())
        mismatches_mixed += int((sr != sm).sum().item())
        total_spk += int(sr.sum().item())
    assert mismatches == 0, f"V4GradedBiophysicalSimulator relu_vrest parity failed: {mismatches} mismatches!"
    assert mismatches_mixed == 0, f"V4GradedBiophysicalSimulator mixed-group relu_vrest parity failed: {mismatches_mixed} mismatches!"
    return {"steps": steps, "total_ref_spikes": total_spk, "mismatches": mismatches, "mismatches_mixed": mismatches_mixed}
