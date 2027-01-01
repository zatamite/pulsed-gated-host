"""Volume 4 Per-Lane Synaptic Silencing Wrapper (`v4/engine/v4_brake_sim.py`).

Zero edits to frozen `v3/engine/v3_sim.py`. Subclasses `V3BiophysicalSimulator` to apply
independent per-lane outgoing synaptic silencing `(neuron_idx, lane_idx)` right before the
`W_exc` / `W_inh` SpMM step — identical semantics to `V3BiophysicalSimulator(silence_idx=...)`!

Verified by `verify_parity()` asserting 0 spike mismatches against `V3BiophysicalSimulator`.
"""

from __future__ import annotations

import torch

from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params


class V4PerLaneSilenceSimulator(V3BiophysicalSimulator):
    """COBA simulator allowing different silenced neuron sets in every batch lane simultaneously."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: V3Params,
        W_exc: torch.Tensor,
        W_inh: torch.Tensor,
        sfa_idx=None,
        sil_pairs_n: torch.Tensor | None = None,
        sil_pairs_b: torch.Tensor | None = None,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        super().__init__(
            n_neurons=n_neurons,
            batch_size=batch_size,
            params=params,
            W_exc=W_exc,
            W_inh=W_inh,
            sfa_idx=sfa_idx,
            silence_idx=None,
            device=device,
            seed=seed,
        )
        self.sil_pairs_n = sil_pairs_n.to(device=self.device, dtype=torch.int64) if (sil_pairs_n is not None and sil_pairs_n.numel() > 0) else None
        self.sil_pairs_b = sil_pairs_b.to(device=self.device, dtype=torch.int64) if (sil_pairs_b is not None and sil_pairs_b.numel() > 0) else None

    @torch.no_grad()
    def _step_coba_v3(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Exact copy of V3BiophysicalSimulator._step_coba_v3 for mode="coba" with per-lane mask
        # inserted right where `self._spk_del_f.index_fill_(0, self.silence_t, 0.0)` sits.
        p = self.params
        ptr = self.delay_ptr

        self._spk_del_f.copy_(self.delay_buf[ptr])
        if self.graded_delay is not None:
            self._spk_del_f.index_copy_(0, self.graded_t, self.graded_delay[ptr])
        if self.sil_pairs_n is not None and self.sil_pairs_b is not None:
            self._spk_del_f[self.sil_pairs_n, self.sil_pairs_b] = 0.0

        syn_e = torch.sparse.mm(self.W_exc, self._spk_del_f)
        syn_i = torch.sparse.mm(self.W_inh, self._spk_del_f)
        self.g_e.mul_(self._a_e).add_(syn_e, alpha=p.g_unit_e)
        self.g_i.mul_(self._a_i).add_(syn_i, alpha=p.g_unit_i)

        g_tot = 1.0 + self.g_e + self.g_i
        num = p.v_rest + self.g_e * p.E_e + self.g_i * p.E_i
        if self.sfa_t is not None and self.g_sfa is not None:
            self.g_sfa.mul_(self._a_sfa_gen)
            g_tot = g_tot.clone()
            num = num.clone()
            g_tot.index_add_(0, self.sfa_t, self.g_sfa)
            num.index_add_(0, self.sfa_t, self.g_sfa * p.E_k)

        v_inf = num / g_tot
        decay = torch.exp(-(p.dt / p.tau_m) * g_tot)
        v_next = v_inf + (self.v - v_inf) * decay
        active = self.ref_counter <= 0
        self.v = torch.where(active, v_next, self.v)

        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            u = torch.rand(poi_probs.shape, generator=self.rng, device=self.device, dtype=torch.float32)
            hits = (u < poi_probs).to(torch.float32)
            self.v.index_add_(0, poi_idx, hits * p.poisson_weight)

        spikes = (self.v > p.v_thresh) & active
        if spikes.any():
            self.v = torch.where(spikes, p.v_reset, self.v)
            self.g_e = torch.where(spikes, 0.0, self.g_e)
            self.g_i = torch.where(spikes, 0.0, self.g_i)
        if self.sfa_t is not None and self.g_sfa is not None:
            self.g_sfa.add_(spikes.index_select(0, self.sfa_t).to(torch.float32), alpha=float(p.delta_g_sfa))

        dec_ref = torch.clamp(self.ref_counter - 1, min=0)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, dec_ref)
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes


@torch.no_grad()
def verify_parity(
    n_neurons: int,
    W_exc: torch.Tensor,
    W_inh: torch.Tensor,
    sfa_idx,
    poi_idx: torch.Tensor,
    poi_rates: torch.Tensor,
    sil_idx: list[int],
    dev: torch.device,
    steps: int = 200,
) -> dict[str, int]:
    """Assert 0 spike mismatches across `steps` vs `V3BiophysicalSimulator(silence_idx=...)`."""
    p = V3Params(mode="coba", g_unit_e=0.0053, g_unit_i=0.0072, delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0)
    B = 2
    ref = V3BiophysicalSimulator(n_neurons, B, p, W_exc=W_exc, W_inh=W_inh, sfa_idx=sfa_idx, silence_idx=sil_idx, device=dev, seed=777)
    sn = torch.tensor(list(sil_idx) * B, dtype=torch.int64, device=dev)
    sb = torch.tensor([b for b in range(B) for _ in sil_idx], dtype=torch.int64, device=dev)
    v4 = V4PerLaneSilenceSimulator(n_neurons, B, p, W_exc=W_exc, W_inh=W_inh, sfa_idx=sfa_idx, sil_pairs_n=sn, sil_pairs_b=sb, device=dev, seed=777)
    pi_r, pp_r = ref.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)
    pi_4, pp_4 = v4.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)

    mismatches = 0
    total_spk = 0
    for _ in range(steps):
        sr = ref.step(pi_r, pp_r)
        s4 = v4.step(pi_4, pp_4)
        mismatches += int((sr != s4).sum().item())
        total_spk += int(sr.sum().item())
    assert mismatches == 0, f"V4PerLaneSilenceSimulator parity failed: {mismatches} mismatches!"
    return {"steps": steps, "total_ref_spikes": total_spk, "mismatches": mismatches}
