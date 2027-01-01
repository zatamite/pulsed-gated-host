"""Volume 4.3a MaleCNS COBA Keyed-Channel Mushroom Body Plasticity Engine (`v4/engine/v4_mb_coba_sim.py`).

Zero edits to frozen Volumes 1-3 (`src/`, `v2/`, `v3/`). Subclasses `V3BiophysicalSimulator`
to split ONLY the verified `MaleCNS v1.0` `KC_all -> (MBON_approach U MBON_avoid)` excitatory
edges (~58,025 edges) out of `W_exc` into a per-lane tensor `W_plastic [E_pl, B]`, leaving
all remaining ~24.57M edges of the connectome 100% frozen.

Strictly `@torch.no_grad()`, zero backprop, zero hand-coded arbiters.
Supports:
  - Per-lane plasticity policies: `"frozen"`, `"keyed"`, `"shuffled"`
  - Optional hemispheric graded GABAergic `APL` feedback (`apl_gain > 0`, silencing spiking
    `APL` outgoing edges to prevent double-counting)
  - `verify_v43_split_parity()` asserting 0 spike mismatches over 200 steps vs `V3BiophysicalSimulator`
    when `eta = 0.0` and `apl_gain = 0.0`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params


@dataclass
class V4MBPlasticityParams(V3Params):
    eta: float = 4e-3
    beta_rec: float = 0.6
    bound_mult: float = 2.0
    tau_e_ms: float = 80.0
    tau_dan_ms: float = 50.0
    dan_norm_hz: float = 100.0
    d_pam_base_hz: float = 0.0
    d_ppl1_base_hz: float = 0.0
    dan_burst_thresh_hz: float = 0.0
    apl_gain: float = 0.002
    tau_apl_ms: float = 5.0
    shuffle_seed: int = 4301
    use_wmax_recovery: bool = False
    homeo_alpha: float = 0.0


def split_raw_for_kc_mbon(
    raw_scaled: dict[str, Any],
    kc_idx: np.ndarray,
    mbon_app_idx: np.ndarray,
    mbon_av_idx: np.ndarray,
    w_syn: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Split verified KC -> (MBON_app U MBON_av) excitatory edges out of W_exc."""
    n = int(raw_scaled["n_neurons"])
    pre = raw_scaled["pre"]
    post = raw_scaled["post"]
    sc = raw_scaled["signed_cnt"].astype(np.float32)

    kc_mask = np.zeros(n, dtype=bool)
    kc_mask[np.asarray(kc_idx, dtype=np.int64)] = True
    app_mask = np.zeros(n, dtype=bool)
    app_mask[np.asarray(mbon_app_idx, dtype=np.int64)] = True
    av_mask = np.zeros(n, dtype=bool)
    av_mask[np.asarray(mbon_av_idx, dtype=np.int64)] = True
    # Strict disjointness check
    assert not np.any(app_mask & av_mask), "MBON_approach and MBON_avoid overlap!"

    is_pl = (sc > 0.0) & kc_mask[pre] & (app_mask[post] | av_mask[post])
    pl_pre = pre[is_pl].astype(np.int64)
    pl_post = post[is_pl].astype(np.int64)
    pl_w0 = sc[is_pl].astype(np.float32)  # unit-count conservation matching W_exc CSR!
    pl_is_app = app_mask[pl_post]
    pl_is_av = av_mask[pl_post]

    raw_fixed = dict(raw_scaled)
    raw_fixed["pre"] = pre[~is_pl]
    raw_fixed["post"] = post[~is_pl]
    raw_fixed["signed_cnt"] = sc[~is_pl]
    csrs_fixed = build_v2_csrs_from_raw(raw_fixed, w_syn=w_syn, device=device)

    pl_meta = {
        "pre": pl_pre,
        "post": pl_post,
        "w0": pl_w0,
        "is_app": pl_is_app,
        "is_av": pl_is_av,
    }
    return csrs_fixed, pl_meta


class V4MBPlasticitySimulator(V3BiophysicalSimulator):
    """COBA simulator with per-lane keyed-channel KC->MBON three-factor plasticity + graded APL."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        params: V4MBPlasticityParams,
        W_exc_fixed: torch.Tensor,
        W_inh: torch.Tensor,
        pl_meta: dict[str, np.ndarray],
        kc_idx: np.ndarray,
        pam_idx: np.ndarray,
        ppl1_idx: np.ndarray,
        lane_policies: list[str],
        apl_idx_lr: tuple[int, int] | None = None,
        raw_for_apl: dict[str, Any] | None = None,
        pam_readout_mat: np.ndarray | None = None,
        ppl1_readout_mat: np.ndarray | None = None,
        lane_d_pam_base_hz: np.ndarray | None = None,
        lane_d_ppl1_base_hz: np.ndarray | None = None,
        lane_dan_burst_thresh_hz: np.ndarray | None = None,
        lane_dan_norm_hz: np.ndarray | None = None,
        w_syn: float = 0.275,
        sfa_idx=None,
        silence_idx=None,
        device: str | torch.device = "cuda",
        seed: int = 42,
    ) -> None:
        assert len(lane_policies) == batch_size
        for pol in lane_policies:
            if pol not in ("frozen", "keyed", "shuffled"):
                raise ValueError(f"Unknown lane policy: {pol}")

        # Combine silence_idx with APL indices when graded APL is active (avoid double-counting)
        sil_parts = []
        if silence_idx is not None and len(silence_idx) > 0:
            sil_parts.append(np.asarray(silence_idx, dtype=np.int64))
        use_apl = (params.apl_gain > 0.0 and apl_idx_lr is not None and raw_for_apl is not None)
        if use_apl:
            sil_parts.append(np.asarray([apl_idx_lr[0], apl_idx_lr[1]], dtype=np.int64))
        sil_all = np.unique(np.concatenate(sil_parts)) if sil_parts else None

        super().__init__(
            n_neurons=n_neurons,
            batch_size=batch_size,
            params=params,
            W_exc=W_exc_fixed,
            W_inh=W_inh,
            sfa_idx=sfa_idx,
            silence_idx=sil_all,
            device=device,
            seed=seed,
        )

        # Plastic edge tensors [E_pl] & [E_pl, B]
        pl_pre = pl_meta["pre"]
        pl_post = pl_meta["post"]
        mbon_u = np.unique(pl_post)
        post_to_local = {int(g): i for i, g in enumerate(mbon_u)}
        pl_post_local = np.array([post_to_local[int(g)] for g in pl_post], dtype=np.int64)

        self.pl_pre_t = torch.from_numpy(pl_pre).to(self.device)
        self.pl_post_local_t = torch.from_numpy(pl_post_local).to(self.device)
        self.mbon_unique_t = torch.from_numpy(mbon_u).to(self.device)
        self.n_mbon_u = int(len(mbon_u))

        w0_t = torch.from_numpy(pl_meta["w0"]).to(self.device).unsqueeze(1)  # [E_pl, 1]
        self.w0_t = w0_t
        self.w_max_t = w0_t * float(params.bound_mult)
        self.W_plastic = w0_t.expand(-1, self.batch_size).clone()

        # Pre-map KC local indices for compact eligibility trace [N_kc, B]
        kc_arr = np.unique(np.asarray(kc_idx, dtype=np.int64))
        kc_to_local = {int(g): i for i, g in enumerate(kc_arr)}
        self.kc_t = torch.from_numpy(kc_arr).to(self.device)
        self.pl_kc_local_t = torch.tensor([kc_to_local[int(g)] for g in pl_pre], dtype=torch.int64, device=self.device)
        self.e_kc = torch.zeros((len(kc_arr), self.batch_size), dtype=torch.float32, device=self.device)

        # DAN state trackers [B] (raw smoothed Hz for baseline-subtracted phasic burst gating)
        self.pam_t = torch.from_numpy(np.unique(np.asarray(pam_idx, dtype=np.int64))).to(self.device)
        self.ppl1_t = torch.from_numpy(np.unique(np.asarray(ppl1_idx, dtype=np.int64))).to(self.device)
        self.d_pam_hz = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        self.d_ppl1_hz = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)

        # Optional per-lane custom DAN readout weights [N_dan, B] (rows aligned with sorted unique pam_idx/ppl1_idx)
        if pam_readout_mat is not None:
            assert pam_readout_mat.shape == (int(self.pam_t.numel()), self.batch_size)
            self._pam_w_mat: torch.Tensor | None = torch.from_numpy(pam_readout_mat.astype(np.float32)).to(self.device)
        else:
            self._pam_w_mat = None
        if ppl1_readout_mat is not None:
            assert ppl1_readout_mat.shape == (int(self.ppl1_t.numel()), self.batch_size)
            self._ppl1_w_mat: torch.Tensor | None = torch.from_numpy(ppl1_readout_mat.astype(np.float32)).to(self.device)
        else:
            self._ppl1_w_mat = None

        # Optional per-lane DAN baseline, burst threshold, and normalization vectors [B]
        self._pam_base_b = (
            torch.from_numpy(lane_d_pam_base_hz.astype(np.float32)).to(self.device)
            if lane_d_pam_base_hz is not None
            else torch.full((self.batch_size,), float(params.d_pam_base_hz), dtype=torch.float32, device=self.device)
        )
        self._ppl1_base_b = (
            torch.from_numpy(lane_d_ppl1_base_hz.astype(np.float32)).to(self.device)
            if lane_d_ppl1_base_hz is not None
            else torch.full((self.batch_size,), float(params.d_ppl1_base_hz), dtype=torch.float32, device=self.device)
        )
        self._burst_thresh_b = (
            torch.from_numpy(lane_dan_burst_thresh_hz.astype(np.float32)).to(self.device)
            if lane_dan_burst_thresh_hz is not None
            else torch.full((self.batch_size,), float(params.dan_burst_thresh_hz), dtype=torch.float32, device=self.device)
        )
        self._dan_norm_b = (
            torch.from_numpy(np.maximum(1.0, lane_dan_norm_hz).astype(np.float32)).to(self.device)
            if lane_dan_norm_hz is not None
            else torch.full((self.batch_size,), max(1.0, float(params.dan_norm_hz)), dtype=torch.float32, device=self.device)
        )

        # Initial per-MBON incoming plastic weight sums (for optional homeostatic normalization)
        self._mbon_w0_sum = torch.zeros((self.n_mbon_u, 1), dtype=torch.float32, device=self.device)
        self._mbon_w0_sum.index_add_(0, self.pl_post_local_t, self.w0_t)

        self._a_e_kc = math.exp(-params.dt / max(1.0, params.tau_e_ms))
        self._a_dan = math.exp(-params.dt / max(1.0, params.tau_dan_ms))
        self._dan_scale_hz = (1.0 - self._a_dan) * (1000.0 / params.dt)

        # Build keyed vs shuffled compartment masks [E_pl, B]
        is_app = pl_meta["is_app"].astype(np.float32)
        is_av = pl_meta["is_av"].astype(np.float32)
        rng_sh = np.random.default_rng(params.shuffle_seed)
        # Shuffle MBON compartment assignments uniformly over unique MBONs
        sh_labels = np.array([1 if g in set(pl_post[pl_meta["is_app"]].tolist()) else 0 for g in mbon_u], dtype=np.int32)
        rng_sh.shuffle(sh_labels)
        sh_app_m = np.array([float(sh_labels[post_to_local[int(g)]]) for g in pl_post], dtype=np.float32)
        sh_av_m = 1.0 - sh_app_m

        self.lane_policies = list(lane_policies)
        self._is_keyed_b = torch.tensor([p == "keyed" for p in lane_policies], dtype=torch.bool, device=self.device)
        self._is_shuf_b = torch.tensor([p == "shuffled" for p in lane_policies], dtype=torch.bool, device=self.device)
        self._app_keyed_t = torch.from_numpy(is_app).to(self.device).unsqueeze(1)
        self._av_keyed_t = torch.from_numpy(is_av).to(self.device).unsqueeze(1)
        self._app_shuf_t = torch.from_numpy(sh_app_m).to(self.device).unsqueeze(1)
        self._av_shuf_t = torch.from_numpy(sh_av_m).to(self.device).unsqueeze(1)

        # Hemispheric graded GABAergic APL feedback
        self.use_apl = use_apl
        if use_apl:
            aL, aR = int(apl_idx_lr[0]), int(apl_idx_lr[1])
            pre_a, post_a, sc_a = raw_for_apl["pre"], raw_for_apl["post"], raw_for_apl["signed_cnt"].astype(np.float32)
            kc_mask = np.zeros(n_neurons, dtype=bool)
            kc_mask[kc_arr] = True
            in_mat = np.zeros((2, n_neurons), dtype=np.float32)
            out_mat = np.zeros((n_neurons, 2), dtype=np.float32)
            for row, aidx in enumerate((aL, aR)):
                m_in = (post_a == aidx) & kc_mask[pre_a]
                m_out = (pre_a == aidx) & kc_mask[post_a] & (sc_a < 0.0)
                np.add.at(in_mat[row], pre_a[m_in], np.abs(sc_a[m_in]))
                np.add.at(out_mat[:, row], post_a[m_out], np.abs(sc_a[m_out]) * float(w_syn))
            self._apl_in_mat = torch.from_numpy(in_mat).to(self.device)    # [2, N]
            self._apl_out_mat = torch.from_numpy(out_mat).to(self.device)  # [N, 2]
            self._apl_decay = math.exp(-params.dt / max(0.5, params.tau_apl_ms))
            self._apl_scale = float(params.apl_gain) * float(params.dt)
            self._apl_state = torch.zeros((2, self.batch_size), dtype=torch.float32, device=self.device)
        else:
            self._apl_in_mat = None
            self._apl_out_mat = None
            self._apl_state = None

        self.plasticity_enabled = False

    @torch.no_grad()
    def reset_traces(self) -> None:
        self.e_kc.zero_()
        self.d_pam_hz.zero_()
        self.d_ppl1_hz.zero_()
        if self._apl_state is not None:
            self._apl_state.zero_()

    @torch.no_grad()
    def _step_coba_v3(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = self.params
        ptr = self.delay_ptr

        self._spk_del_f.copy_(self.delay_buf[ptr])
        if self.silence_t is not None:
            self._spk_del_f.index_fill_(0, self.silence_t, 0.0)

        syn_e = torch.sparse.mm(self.W_exc, self._spk_del_f)
        # Add per-lane plastic KC -> MBON excitatory contribution
        src_spk = self._spk_del_f.index_select(0, self.pl_pre_t)
        pl_sum = torch.zeros((self.n_mbon_u, self.batch_size), dtype=torch.float32, device=self.device)
        pl_sum.index_add_(0, self.pl_post_local_t, src_spk * self.W_plastic)
        syn_e.index_add_(0, self.mbon_unique_t, pl_sum)

        syn_i = torch.sparse.mm(self.W_inh, self._spk_del_f)
        self.g_e.mul_(self._a_e).add_(syn_e, alpha=p.g_unit_e)
        self.g_i.mul_(self._a_i).add_(syn_i, alpha=p.g_unit_i)

        # Graded hemispheric GABAergic APL conductance (non-negative added to g_i)
        if self.use_apl and self._apl_out_mat is not None and self._apl_state is not None:
            self.g_i.add_(self._apl_out_mat @ self._apl_state)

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

        # Update graded APL state from live KC spikes
        if self.use_apl and self._apl_in_mat is not None and self._apl_state is not None:
            kc_drv = self._apl_in_mat @ spikes.to(torch.float32)
            self._apl_state.mul_(self._apl_decay).add_(kc_drv, alpha=self._apl_scale)

        # Update eligibility trace & smoothed DAN rates (and plastic weights if enabled)
        if self.plasticity_enabled and p.eta > 0.0:
            kc_spk = spikes.index_select(0, self.kc_t).to(torch.float32)
            self.e_kc.mul_(self._a_e_kc).add_(kc_spk)
            pam_s = spikes.index_select(0, self.pam_t).to(torch.float32)
            ppl_s = spikes.index_select(0, self.ppl1_t).to(torch.float32)
            pam_r = (pam_s * self._pam_w_mat).sum(0) if self._pam_w_mat is not None else pam_s.mean(0)
            ppl_r = (ppl_s * self._ppl1_w_mat).sum(0) if self._ppl1_w_mat is not None else ppl_s.mean(0)
            self.d_pam_hz.mul_(self._a_dan).add_(pam_r, alpha=self._dan_scale_hz)
            self.d_ppl1_hz.mul_(self._a_dan).add_(ppl_r, alpha=self._dan_scale_hz)

            dp = ((self.d_pam_hz - self._pam_base_b - self._burst_thresh_b) / self._dan_norm_b).clamp(0.0, 2.5)
            dl = ((self.d_ppl1_hz - self._ppl1_base_b - self._burst_thresh_b) / self._dan_norm_b).clamp(0.0, 2.5)
            # Only apply weight update every 10 steps (1 ms) for fast GPU throughput
            if (self.step_idx % 10) == 0 and (dp.max().item() > 0.02 or dl.max().item() > 0.02):
                e_pre = self.e_kc.index_select(0, self.pl_kc_local_t)  # [E_pl, B]
                eta_step = float(p.eta) * 10.0 * (p.dt * 1e-3)
                beta = float(p.beta_rec)
                use_wmax = bool(p.use_wmax_recovery)
                # Keyed lanes
                if self._is_keyed_b.any():
                    kb = self._is_keyed_b
                    dpk = dp[kb].unsqueeze(0)
                    dlk = dl[kb].unsqueeze(0)
                    ek = e_pre[:, kb]
                    wk = self.W_plastic[:, kb]
                    if use_wmax:
                        wr = (wk / torch.clamp(self.w_max_t, min=1e-6)).clamp(0.0, 1.0)
                        dw = (
                            -eta_step * ek * dpk * self._av_keyed_t * wr
                            + beta * eta_step * ek * dpk * self._app_keyed_t * (1.0 - wr)
                            - eta_step * ek * dlk * self._app_keyed_t * wr
                            + beta * eta_step * ek * dlk * self._av_keyed_t * (1.0 - wr)
                        ) * self.w_max_t
                    else:
                        w0k = self.w0_t
                        dw = (
                            -eta_step * ek * dpk * self._av_keyed_t * wk
                            + beta * eta_step * ek * dpk * self._app_keyed_t * (w0k - wk)
                            - eta_step * ek * dlk * self._app_keyed_t * wk
                            + beta * eta_step * ek * dlk * self._av_keyed_t * (w0k - wk)
                        )
                    wn = torch.minimum((wk + dw).clamp_(min=0.0), self.w_max_t)
                    if p.homeo_alpha > 0.0:
                        wsum = torch.zeros((self.n_mbon_u, wn.shape[1]), dtype=torch.float32, device=self.device)
                        wsum.index_add_(0, self.pl_post_local_t, wn)
                        hfac = (1.0 + float(p.homeo_alpha) * (self._mbon_w0_sum / torch.clamp(wsum, min=1e-3) - 1.0)).clamp(0.85, 1.15)
                        wn = torch.minimum((wn * hfac.index_select(0, self.pl_post_local_t)).clamp_(min=0.0), self.w_max_t)
                    self.W_plastic[:, kb] = wn
                # Shuffled-lock control lanes
                if self._is_shuf_b.any():
                    sb = self._is_shuf_b
                    dps = dp[sb].unsqueeze(0)
                    dls = dl[sb].unsqueeze(0)
                    es = e_pre[:, sb]
                    ws = self.W_plastic[:, sb]
                    if use_wmax:
                        wr = (ws / torch.clamp(self.w_max_t, min=1e-6)).clamp(0.0, 1.0)
                        dw = (
                            -eta_step * es * dps * self._av_shuf_t * wr
                            + beta * eta_step * es * dps * self._app_shuf_t * (1.0 - wr)
                            - eta_step * es * dls * self._app_shuf_t * wr
                            + beta * eta_step * es * dls * self._av_shuf_t * (1.0 - wr)
                        ) * self.w_max_t
                    else:
                        w0s = self.w0_t
                        dw = (
                            -eta_step * es * dps * self._av_shuf_t * ws
                            + beta * eta_step * es * dps * self._app_shuf_t * (w0s - ws)
                            - eta_step * es * dls * self._app_shuf_t * ws
                            + beta * eta_step * es * dls * self._av_shuf_t * (w0s - ws)
                        )
                    wn = torch.minimum((ws + dw).clamp_(min=0.0), self.w_max_t)
                    if p.homeo_alpha > 0.0:
                        wsum = torch.zeros((self.n_mbon_u, wn.shape[1]), dtype=torch.float32, device=self.device)
                        wsum.index_add_(0, self.pl_post_local_t, wn)
                        hfac = (1.0 + float(p.homeo_alpha) * (self._mbon_w0_sum / torch.clamp(wsum, min=1e-3) - 1.0)).clamp(0.85, 1.15)
                        wn = torch.minimum((wn * hfac.index_select(0, self.pl_post_local_t)).clamp_(min=0.0), self.w_max_t)
                    self.W_plastic[:, sb] = wn

        dec_ref = torch.clamp(self.ref_counter - 1, min=0)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, dec_ref)
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes


@torch.no_grad()
def verify_v43_split_parity(
    n_neurons: int,
    csrs_full: dict[str, torch.Tensor],
    csrs_fixed: dict[str, torch.Tensor],
    pl_meta: dict[str, np.ndarray],
    kc_idx: np.ndarray,
    pam_idx: np.ndarray,
    ppl1_idx: np.ndarray,
    sfa_idx: np.ndarray,
    poi_idx: torch.Tensor,
    poi_rates: torch.Tensor,
    dev: torch.device,
    steps: int = 200,
) -> dict[str, int]:
    """Assert 0 spike mismatches over `steps` vs V3BiophysicalSimulator when eta=0, apl_gain=0."""
    B = 2
    p3 = V3Params(mode="coba", g_unit_e=0.0053, g_unit_i=0.0072, delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0)
    p4 = V4MBPlasticityParams(
        mode="coba", g_unit_e=0.0053, g_unit_i=0.0072, delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0,
        eta=0.0, apl_gain=0.0,
    )
    ref = V3BiophysicalSimulator(n_neurons, B, p3, W_exc=csrs_full["W_exc"], W_inh=csrs_full["W_inh"], sfa_idx=sfa_idx, device=dev, seed=4300)
    v4 = V4MBPlasticitySimulator(
        n_neurons, B, p4, W_exc_fixed=csrs_fixed["W_exc"], W_inh=csrs_fixed["W_inh"],
        pl_meta=pl_meta, kc_idx=kc_idx, pam_idx=pam_idx, ppl1_idx=ppl1_idx,
        lane_policies=["frozen", "frozen"], sfa_idx=sfa_idx, device=dev, seed=4300,
    )
    pi_r, pp_r = ref.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)
    pi_4, pp_4 = v4.configure_poisson_inputs(poi_idx, poi_rates.expand(-1, B), zero_refractory_on_active=True)

    mismatches = 0
    total_spk = 0
    for _ in range(steps):
        sr = ref.step(pi_r, pp_r)
        s4 = v4.step(pi_4, pp_4)
        mismatches += int((sr != s4).sum().item())
        total_spk += int(sr.sum().item())
    assert mismatches == 0, f"V4MBPlasticitySimulator split parity failed: {mismatches} mismatches!"
    return {"steps": steps, "total_ref_spikes": total_spk, "mismatches": mismatches}
