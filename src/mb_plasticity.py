"""Biologically grounded keyed-channel KC->MBON plasticity for Phase 3.0 (v3.0).

Operates strictly on the verified FlyWire v630 KC->MBON PlasticEdgeSet (51,172 edges)
under @torch.no_grad() (zero autograd / zero backprop), supporting 8 parallel arms x
2 counterbalanced twins (batch_size=16):

  - Lanes  0/ 1: frozen_ctrl        (eta = 0)
  - Lanes  2/ 3: unkeyed_global     (signed M_global = D_pam - D_ppl1 across all 83 MBONs)
  - Lanes  4/ 5: keyed_ltd_norm     (real PAM/PPL1 locks, LTD + norm only, AlwaysOn)
  - Lanes  6/ 7: keyed_bidir_nogate (real PAM/PPL1 locks, bidir + norm, AlwaysOn)
  - Lanes  8/ 9: keyed_local_pe     (real PAM/PPL1 locks, bidir + norm, local SplitPE only)
  - Lanes 10/11: keyed_valence_pe   (real PAM/PPL1 locks, bidir + norm, local + valence PE)
  - Lanes 12/13: keyed_pulsed_norm  (real PAM/PPL1 locks, bidir + norm, val PE + 6/40 Hz, eta/d_osc)
  - Lanes 14/15: shuffled_locks     (permuted 30/48/5 locks, bidir + norm, local + valence PE)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.connectome import PlasticEdgeSet
from src.gating import GateParams, SplitPEGate, oscillatory_window

ARM_NAMES = [
    "frozen_ctrl",
    "unkeyed_global",
    "keyed_ltd_norm",
    "keyed_bidir_nogate",
    "keyed_local_pe",
    "keyed_valence_pe",
    "keyed_pulsed_norm",
    "shuffled_locks",
]


@dataclass
class MBPlasticityParams:
    """Parameters for keyed-channel KC->MBON three-factor plasticity."""

    dt: float = 0.1
    tau_e: float = 500.0
    tau_dan: float = 100.0
    dan_norm_hz: float = 150.0
    eta: float = 2e-3
    beta_rec: float = 0.6
    bound_mult: float = 2.5
    w_syn: float = 0.275
    reinf_active_thresh: float = 0.05
    tau_fast: float = 150.0
    tau_pred: float = 600.0
    r_eps: float = 2.0
    pe_thresh: float = 0.55
    k_pe: float = 10.0
    theta_hz: float = 6.0
    gamma_hz: float = 40.0
    shuffle_seed: int = 42
    d_pam_base: float = 0.0
    d_ppl1_base: float = 0.0
    tau_dan_slow: float = 600.0
    dan_burst_thresh: float = 0.10
    local_mbon_r_half: float = 6.0


def measure_osc_duty_cycle(dt: float = 0.1, theta_hz: float = 6.0, gamma_hz: float = 40.0, window_ms: float = 1000.0) -> float:
    """Measure exact duty cycle of the nested theta/gamma window over window_ms."""
    n_steps = int(round(window_ms / dt))
    on_cnt = 0
    for s in range(n_steps):
        if oscillatory_window((s + 1) * dt, theta_hz=theta_hz, gamma_hz=gamma_hz) > 0.0:
            on_cnt += 1
    return float(on_cnt / max(n_steps, 1))


class GradedAPLFeedback:
    """Hemispheric graded non-spiking GABAergic APL feedback (FlyWire v783).

    Tracks APL_L and APL_R as two INDEPENDENT graded state variables [2, B] using
    each hemisphere's exact real v783 KC->APL_L/R and APL_L/R->KC synaptic weights.
    Spiking outgoing edges from APL_L/R must be zeroed in W_csr to avoid double-counting.
    """

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        apl_left_idx: int,
        apl_right_idx: int,
        kc_indices: list[int],
        pre_arr: np.ndarray,
        post_arr: np.ndarray,
        counts_arr: np.ndarray,
        w_syn: float = 0.275,
        apl_gain: float = 0.005,
        tau_apl: float = 5.0,
        dt: float = 0.1,
        device: str | torch.device = "cuda",
    ) -> None:
        self.n_neurons = int(n_neurons)
        self.batch_size = int(batch_size)
        self.apl_left_idx = int(apl_left_idx)
        self.apl_right_idx = int(apl_right_idx)
        self.apl_gain = float(apl_gain)
        self.tau_apl = float(tau_apl)
        self.dt = float(dt)
        self.device = torch.device(device)

        kc_mask = np.zeros(n_neurons, dtype=bool)
        kc_mask[np.array(kc_indices, dtype=np.int32)] = True

        # Separate hemispheric input (KC -> APL_L / APL_R) and output (APL_L / APL_R -> KC)
        in_mat = np.zeros((2, n_neurons), dtype=np.float32)
        out_mat = np.zeros((n_neurons, 2), dtype=np.float32)
        stats: dict[str, Any] = {}
        for row, (label, aidx) in enumerate([("left", self.apl_left_idx), ("right", self.apl_right_idx)]):
            m_in = (post_arr == aidx) & kc_mask[pre_arr]
            m_out = (pre_arr == aidx) & kc_mask[post_arr]
            np.add.at(in_mat[row], pre_arr[m_in], np.abs(counts_arr[m_in]))
            # Ensure inhibitory sign from real FlyWire weights (counts_arr is already negative)
            np.add.at(out_mat[:, row], post_arr[m_out], counts_arr[m_out] * float(w_syn))
            stats[label] = {
                "idx": aidx,
                "n_kc_to_apl_edges": int(m_in.sum()),
                "sum_kc_to_apl_syn": float(np.abs(counts_arr[m_in]).sum()),
                "n_apl_to_kc_edges": int(m_out.sum()),
                "sum_apl_to_kc_syn": float(np.abs(counts_arr[m_out]).sum()),
            }

        self.in_mat = torch.from_numpy(in_mat).to(device=self.device)     # [2, N]
        self.out_mat = torch.from_numpy(out_mat).to(device=self.device)   # [N, 2]
        self._decay = math.exp(-self.dt / self.tau_apl)
        self._scale = self.apl_gain * self.dt
        self.hemi_stats = stats
        self.state = torch.zeros((2, self.batch_size), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()

    @torch.no_grad()
    def inject_into_g(self, g_nb: torch.Tensor) -> None:
        """Add hemispheric graded GABAergic conductance into sim.g [N, B]."""
        g_nb.add_(self.out_mat @ self.state)

    @torch.no_grad()
    def update(self, spikes_nb: torch.Tensor) -> None:
        """Update independent APL_L (row 0) and APL_R (row 1) graded activities."""
        kc_drive = self.in_mat @ spikes_nb.to(torch.float32)  # [2, B]
        self.state.mul_(self._decay).add_(kc_drive, alpha=self._scale)


class MBKeyedPlasticity:
    """Vectorized keyed-channel KC->MBON plasticity engine (arbitrary even batch_size)."""

    def __init__(
        self,
        plastic_edges: PlasticEdgeSet,
        n_neurons: int,
        pam_dan_idx: list[int],
        ppl1_dan_idx: list[int],
        mbon_all_idx: list[int],
        mbon_pam_dom_idx: list[int],
        mbon_ppl1_dom_idx: list[int],
        params: MBPlasticityParams | None = None,
        lane_policy_override: list[str] | None = None,
    ) -> None:
        self.edges = plastic_edges
        self.n_neurons = int(n_neurons)
        self.batch_size = plastic_edges.batch_size
        self.device = plastic_edges.weights.device
        self.params = params or MBPlasticityParams()
        B = self.batch_size
        assert B >= 2 and (B % 2) == 0, f"MBKeyedPlasticity expects an even batch_size >= 2, got {B}"

        p = self.params
        self.d_osc = measure_osc_duty_cycle(p.dt, p.theta_hz, p.gamma_hz)

        # Indices for live DAN & real anatomical MBON valence readout
        self.pam_dan_t = torch.tensor(pam_dan_idx, dtype=torch.int64, device=self.device)
        self.ppl1_dan_t = torch.tensor(ppl1_dan_idx, dtype=torch.int64, device=self.device)
        self.mbon_pam_dom_t = torch.tensor(mbon_pam_dom_idx, dtype=torch.int64, device=self.device)
        self.mbon_ppl1_dom_t = torch.tensor(mbon_ppl1_dom_idx, dtype=torch.int64, device=self.device)

        # Build edge-level compartment lock masks [E_mb] for real and shuffled 30/48/5 MBON maps
        pam_real_node = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
        ppl1_real_node = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
        pam_real_node[self.mbon_pam_dom_t] = 1.0
        ppl1_real_node[self.mbon_ppl1_dom_t] = 1.0
        self._node_pam = pam_real_node.view(self.n_neurons, 1)
        self._node_ppl1 = ppl1_real_node.view(self.n_neurons, 1)
        self._is_pam_node = self._node_pam > 0.5
        self._is_ppl1_node = self._node_ppl1 > 0.5
        self._is_keyed_mbon_node = self._is_pam_node | self._is_ppl1_node

        # Randomly permute lock identity across the 83 verified MBONs (seed=42) for Arm 7
        rng = np.random.default_rng(p.shuffle_seed)
        mbon_arr = np.array(sorted(mbon_all_idx), dtype=np.int64)
        perm = rng.permutation(mbon_arr)
        n_pam = len(mbon_pam_dom_idx)
        n_ppl1 = len(mbon_ppl1_dom_idx)
        shuf_pam_idx = perm[:n_pam]
        shuf_ppl1_idx = perm[n_pam : n_pam + n_ppl1]
        self.mbon_pam_shuf_t = torch.from_numpy(shuf_pam_idx).to(dtype=torch.int64, device=self.device)
        self.mbon_ppl1_shuf_t = torch.from_numpy(shuf_ppl1_idx).to(dtype=torch.int64, device=self.device)
        pam_shuf_node = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
        ppl1_shuf_node = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
        pam_shuf_node[self.mbon_pam_shuf_t] = 1.0
        ppl1_shuf_node[self.mbon_ppl1_shuf_t] = 1.0

        e_pam_real = pam_real_node.index_select(0, self.edges.post_idx)
        e_ppl1_real = ppl1_real_node.index_select(0, self.edges.post_idx)
        e_pam_shuf = pam_shuf_node.index_select(0, self.edges.post_idx)
        e_ppl1_shuf = ppl1_shuf_node.index_select(0, self.edges.post_idx)

        # Determine per-lane policy tags (default = exact v3.0 8-arm x 2-twin layout)
        if lane_policy_override is None:
            assert B == 16, f"Default lane policies require batch_size=16, got {B}; pass lane_policy_override for B!=16"
            policies = [
                "frozen", "frozen",
                "unkeyed_global", "unkeyed_global",
                "keyed_ltd_norm", "keyed_ltd_norm",
                "keyed_bidir_nogate", "keyed_bidir_nogate",
                "keyed_local_pe", "keyed_local_pe",
                "keyed_valence_pe", "keyed_valence_pe",
                "keyed_pulsed_norm", "keyed_pulsed_norm",
                "shuffled_locks", "shuffled_locks",
            ]
        else:
            assert len(lane_policy_override) == B, f"Expected {B} lane policies, got {len(lane_policy_override)}"
            valid_policies = {
                "frozen", "unkeyed_global", "keyed_ltd_norm", "keyed_bidir_nogate",
                "keyed_local_pe", "keyed_valence_pe", "keyed_pulsed_norm",
                "keyed_local_mbon_pe", "keyed_local_mbon_pe_full_adapt",
                "keyed_local_mbon_pe_auto_rhalf", "shuffled_locks",
            }
            bad = [x for x in lane_policy_override if x not in valid_policies]
            assert not bad, f"Unknown lane policy tags: {bad}"
            policies = list(lane_policy_override)
        self.lane_policies = policies

        # Assemble [E_mb, B] lock tensors per lane
        E = self.edges.n_edges
        self.mask_pam = e_pam_real.unsqueeze(1).expand(E, B).clone().contiguous()
        self.mask_ppl1 = e_ppl1_real.unsqueeze(1).expand(E, B).clone().contiguous()
        etas_list: list[float] = []
        beta_list: list[float] = []
        is_glob_list: list[bool] = []
        loc_pe_list: list[bool] = []
        val_pe_list: list[bool] = []
        loc_mbon_pe_list: list[bool] = []
        loc_mbon_full_adapt_list: list[bool] = []
        loc_mbon_auto_rhalf_list: list[bool] = []
        osc_list: list[bool] = []
        shuf_lane_list: list[bool] = []

        for b, pol in enumerate(policies):
            if pol == "unkeyed_global":
                self.mask_pam[:, b] = 0.0
                self.mask_ppl1[:, b] = 0.0
            elif pol == "shuffled_locks":
                self.mask_pam[:, b] = e_pam_shuf
                self.mask_ppl1[:, b] = e_ppl1_shuf

            if pol == "frozen":
                etas_list.append(0.0)
            elif pol == "keyed_pulsed_norm":
                etas_list.append(p.eta / max(self.d_osc, 1e-6))
            else:
                etas_list.append(p.eta)

            beta_list.append(0.0 if pol in ("frozen", "unkeyed_global", "keyed_ltd_norm") else p.beta_rec)
            is_glob_list.append(pol == "unkeyed_global")
            loc_pe_list.append(pol in (
                "keyed_local_pe", "keyed_valence_pe", "keyed_pulsed_norm",
                "keyed_local_mbon_pe", "keyed_local_mbon_pe_full_adapt",
                "keyed_local_mbon_pe_auto_rhalf", "shuffled_locks",
            ))
            val_pe_list.append(pol in ("keyed_valence_pe", "keyed_pulsed_norm", "shuffled_locks"))
            loc_mbon_pe_list.append(pol == "keyed_local_mbon_pe")
            loc_mbon_full_adapt_list.append(pol == "keyed_local_mbon_pe_full_adapt")
            loc_mbon_auto_rhalf_list.append(pol == "keyed_local_mbon_pe_auto_rhalf")
            osc_list.append(pol == "keyed_pulsed_norm")
            shuf_lane_list.append(pol == "shuffled_locks")

        self.etas = torch.tensor(etas_list, dtype=torch.float32, device=self.device).view(1, B)
        self.beta_rec = torch.tensor(beta_list, dtype=torch.float32, device=self.device).view(1, B)
        self.is_global = torch.tensor(is_glob_list, dtype=torch.bool, device=self.device).view(1, B)
        self.use_local_pe = torch.tensor(loc_pe_list, dtype=torch.bool, device=self.device).view(1, B)
        self.use_val_pe = torch.tensor(val_pe_list, dtype=torch.bool, device=self.device).view(1, B)
        self.use_local_mbon_pe = torch.tensor(loc_mbon_pe_list, dtype=torch.bool, device=self.device).view(1, B)
        self.use_local_mbon_pe_full_adapt = torch.tensor(loc_mbon_full_adapt_list, dtype=torch.bool, device=self.device).view(1, B)
        self.use_local_mbon_pe_auto_rhalf = torch.tensor(loc_mbon_auto_rhalf_list, dtype=torch.bool, device=self.device).view(1, B)
        self.use_osc = torch.tensor(osc_list, dtype=torch.bool, device=self.device).view(1, B)
        self.is_shuf_lane = torch.tensor(shuf_lane_list, dtype=torch.bool, device=self.device)

        # Soft upper bound w_max = bound_mult * max(|w_init|, w_syn) [E_mb, 1]
        self._sign_col = self.edges.sign.unsqueeze(1)
        self._w_max = (p.bound_mult * torch.clamp(self.edges.w_init.abs(), min=p.w_syn)).unsqueeze(1).contiguous()
        self._w_init_norm = torch.linalg.vector_norm(self.edges.w_init).clamp(min=1e-12)

        # Traces & live DAN / PE state
        self._decay_e = math.exp(-p.dt / p.tau_e)
        self._decay_dan = math.exp(-p.dt / p.tau_dan)
        self._alpha_dan = 1000.0 / p.tau_dan
        self._decay_dan_slow = math.exp(-p.dt / p.tau_dan_slow)

        self.pe = SplitPEGate(
            self.n_neurons,
            B,
            params=GateParams(
                dt=p.dt,
                tau_fast=p.tau_fast,
                tau_pred=p.tau_pred,
                r_eps=p.r_eps,
                pe_thresh=p.pe_thresh,
                k_pe=p.k_pe,
                theta_hz=p.theta_hz,
                gamma_hz=p.gamma_hz,
            ),
            device=self.device,
        )
        self.d_pam_base = float(p.d_pam_base)
        self.d_ppl1_base = float(p.d_ppl1_base)
        self.reset_traces()

    @torch.no_grad()
    def set_dan_baselines(self, d_pam_base: float, d_ppl1_base: float) -> None:
        """Set Stage 0 tonic odor-evoked DAN baselines for phasic excess drive."""
        self.d_pam_base = float(min(max(d_pam_base, 0.0), 0.90))
        self.d_ppl1_base = float(min(max(d_ppl1_base, 0.0), 0.90))

    @torch.no_grad()
    def reset_traces(self) -> None:
        """Reset eligibility, DAN, and PE traces between blocks/probes (preserves weights!)."""
        B = self.batch_size
        self.e_kc = torch.zeros((self.n_neurons, B), dtype=torch.float32, device=self.device)
        self.r_pam_dan = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.r_ppl1_dan = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.d_pam_slow = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.d_ppl1_slow = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.pe.r_fast.zero_()
        self.pe.r_pred.zero_()

    @torch.no_grad()
    def update(
        self, spikes_nb: torch.Tensor, t_ms: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one zero-backprop keyed-channel KC->MBON plasticity step.

        Returns (g_post_mean_mbon [B], d_pam_eff [B], d_ppl1_eff [B], d_pam_raw [B], d_ppl1_raw [B]).
        """
        p = self.params
        B = self.batch_size
        spk_f = spikes_nb.to(torch.float32)

        # 1. Presynaptic KC eligibility trace (configurable tau_e)
        self.e_kc.mul_(self._decay_e).add_(spk_f)

        # 2. Live real DAN firing-rate traces (tau_dan = 100 ms), raw & phasic excess above Stage 0 baseline
        pam_rate_now = spk_f.index_select(0, self.pam_dan_t).mean(dim=0)
        ppl1_rate_now = spk_f.index_select(0, self.ppl1_dan_t).mean(dim=0)
        self.r_pam_dan.mul_(self._decay_dan).add_(pam_rate_now, alpha=self._alpha_dan)
        self.r_ppl1_dan.mul_(self._decay_dan).add_(ppl1_rate_now, alpha=self._alpha_dan)
        d_pam_raw = (self.r_pam_dan / p.dan_norm_hz).clamp(0.0, 1.0)
        d_ppl1_raw = (self.r_ppl1_dan / p.dan_norm_hz).clamp(0.0, 1.0)
        d_pam = ((d_pam_raw - self.d_pam_base) / max(1.0 - self.d_pam_base, 0.1)).clamp(0.0, 1.0)
        d_ppl1 = ((d_ppl1_raw - self.d_ppl1_base) / max(1.0 - self.d_ppl1_base, 0.1)).clamp(0.0, 1.0)
        # Slow local receptor adaptation trace for phasic burst detection (keyed_local_mbon_pe)
        self.d_pam_slow.mul_(self._decay_dan_slow).add_(d_pam, alpha=1.0 - self._decay_dan_slow)
        self.d_ppl1_slow.mul_(self._decay_dan_slow).add_(d_ppl1, alpha=1.0 - self._decay_dan_slow)

        # 3. Local SplitPE gate across all neurons [N, B]
        g_local = self.pe.step(spikes_nb, t_ms=t_ms)

        # 4. Compartment valence-mismatch surprise gate (real MBONs except shuffled_locks lanes)
        r_pam_live = self.pe.r_fast.index_select(0, self.mbon_pam_dom_t).mean(dim=0)
        r_ppl1_live = self.pe.r_fast.index_select(0, self.mbon_ppl1_dom_t).mean(dim=0)
        v_live = (r_ppl1_live - r_pam_live) / (r_ppl1_live + r_pam_live + 1.0)
        if bool(self.is_shuf_lane.any().item()):
            r_pam_shuf_live = self.pe.r_fast.index_select(0, self.mbon_pam_shuf_t).mean(dim=0)
            r_ppl1_shuf_live = self.pe.r_fast.index_select(0, self.mbon_ppl1_shuf_t).mean(dim=0)
            v_shuf_live = (r_ppl1_shuf_live - r_pam_shuf_live) / (r_ppl1_shuf_live + r_pam_shuf_live + 1.0)
            v_live = torch.where(self.is_shuf_lane, v_shuf_live, v_live)

        reinf_on = (d_pam + d_ppl1) > p.reinf_active_thresh
        target_sign = torch.where(d_pam >= d_ppl1, torch.ones_like(v_live), -torch.ones_like(v_live))
        surp_val = (target_sign - torch.tanh(2.0 * v_live)).abs()
        g_val_lane = torch.sigmoid(p.k_pe * (surp_val - p.pe_thresh))
        g_val_lane = torch.where(reinf_on, g_val_lane, torch.zeros_like(g_val_lane))

        # Assemble effective postsynaptic gate G_eff [N, B]
        g_eff = torch.where(self.use_local_pe, g_local, torch.ones_like(g_local))
        g_val_mat = torch.maximum(g_local, g_val_lane.view(1, B))
        g_eff = torch.where(self.use_val_pe, g_val_mat, g_eff)

        # 4b. Strictly local per-MBON mismatch gate (ZERO pooling/averaging across MBONs)
        if bool(self.use_local_mbon_pe.any().item()):
            dp_burst = (d_pam - 0.8 * self.d_pam_slow).clamp(min=0.0)
            dl_burst = (d_ppl1 - 0.8 * self.d_ppl1_slow).clamp(min=0.0)
            pam_b = (dp_burst > p.dan_burst_thresh).view(1, B)
            ppl1_b = (dl_burst > p.dan_burst_thresh).view(1, B)
            pam_dom_burst = (dp_burst >= dl_burst).view(1, B)
            a_nb = self.pe.r_fast / (self.pe.r_fast + p.local_mbon_r_half)
            # PAM-dom wants LOW on PAM burst (mis=2*a), HIGH on PPL1 burst (mis=2*(1-a))
            # PPL1-dom wants LOW on PPL1 burst (mis=2*a), HIGH on PAM burst (mis=2*(1-a))
            mis_pam_node = torch.where(pam_dom_burst, 2.0 * a_nb, 2.0 * (1.0 - a_nb))
            mis_ppl1_node = torch.where(pam_dom_burst, 2.0 * (1.0 - a_nb), 2.0 * a_nb)
            mismatch = torch.where(self._is_pam_node, mis_pam_node, mis_ppl1_node)
            active_mbon_b = self._is_keyed_mbon_node & (pam_b | ppl1_b)
            g_mbon_mis = torch.where(
                active_mbon_b,
                torch.sigmoid(p.k_pe * (mismatch - p.pe_thresh)),
                torch.zeros_like(g_local),
            )
            g_local_mbon_mat = torch.maximum(g_local, g_mbon_mis)
            g_eff = torch.where(self.use_local_mbon_pe, g_local_mbon_mat, g_eff)

        # 4c. Full tonic-adapted local per-MBON mismatch gates (1.0 * d_slow, zero 20% tonic leak)
        if bool((self.use_local_mbon_pe_full_adapt | self.use_local_mbon_pe_auto_rhalf).any().item()):
            dp_burst_full = (d_pam - self.d_pam_slow).clamp(min=0.0)
            dl_burst_full = (d_ppl1 - self.d_ppl1_slow).clamp(min=0.0)
            pam_bf = (dp_burst_full > p.dan_burst_thresh).view(1, B)
            ppl1_bf = (dl_burst_full > p.dan_burst_thresh).view(1, B)
            pam_dom_bf = (dp_burst_full >= dl_burst_full).view(1, B)
            active_mbon_bf = self._is_keyed_mbon_node & (pam_bf | ppl1_bf)

            if bool(self.use_local_mbon_pe_full_adapt.any().item()):
                a_nb_fa = self.pe.r_fast / (self.pe.r_fast + p.local_mbon_r_half)
                mis_pam_fa = torch.where(pam_dom_bf, 2.0 * a_nb_fa, 2.0 * (1.0 - a_nb_fa))
                mis_ppl1_fa = torch.where(pam_dom_bf, 2.0 * (1.0 - a_nb_fa), 2.0 * a_nb_fa)
                mis_fa = torch.where(self._is_pam_node, mis_pam_fa, mis_ppl1_fa)
                g_mis_fa = torch.where(
                    active_mbon_bf,
                    torch.sigmoid(p.k_pe * (mis_fa - p.pe_thresh)),
                    torch.zeros_like(g_local),
                )
                g_eff = torch.where(self.use_local_mbon_pe_full_adapt, torch.maximum(g_local, g_mis_fa), g_eff)

            if bool(self.use_local_mbon_pe_auto_rhalf.any().item()):
                r_half_nb = self.pe.r_pred.clamp(min=3.0)
                a_nb_ar = self.pe.r_fast / (self.pe.r_fast + r_half_nb)
                mis_pam_ar = torch.where(pam_dom_bf, 2.0 * a_nb_ar, 2.0 * (1.0 - a_nb_ar))
                mis_ppl1_ar = torch.where(pam_dom_bf, 2.0 * (1.0 - a_nb_ar), 2.0 * a_nb_ar)
                mis_ar = torch.where(self._is_pam_node, mis_pam_ar, mis_ppl1_ar)
                g_mis_ar = torch.where(
                    active_mbon_bf,
                    torch.sigmoid(p.k_pe * (mis_ar - p.pe_thresh)),
                    torch.zeros_like(g_local),
                )
                g_eff = torch.where(self.use_local_mbon_pe_auto_rhalf, torch.maximum(g_local, g_mis_ar), g_eff)

        if oscillatory_window(t_ms, theta_hz=p.theta_hz, gamma_hz=p.gamma_hz) == 0.0:
            g_eff = torch.where(self.use_osc, torch.zeros_like(g_eff), g_eff)

        # Mean effective gate across all real MBONs (for G_tot telemetry)
        g_mbon_mean = torch.cat([
            g_eff.index_select(0, self.mbon_pam_dom_t),
            g_eff.index_select(0, self.mbon_ppl1_dom_t),
        ], dim=0).mean(dim=0)

        # 5. Apply plastic weight update only when phasic DAN reinforcement is nonzero
        if bool(((d_pam + d_ppl1) > 1e-6).any().item()):
            e_edge = self.e_kc.index_select(0, self.edges.pre_idx)     # [E, B]
            g_edge = g_eff.index_select(0, self.edges.post_idx)        # [E, B]
            w_abs = self.edges.weights.abs()
            w_ratio = (w_abs / self._w_max).clamp(0.0, 1.0)
            dp = d_pam.view(1, B)
            dl = d_ppl1.view(1, B)

            # Keyed arms (LTD + optional opposing-valence recovery LTP)
            ltd_drive = dp * self.mask_pam + dl * self.mask_ppl1
            rec_drive = dl * self.mask_pam + dp * self.mask_ppl1
            d_mag_keyed = (
                -ltd_drive * w_ratio
                + self.beta_rec * rec_drive * (1.0 - w_ratio)
            ) * e_edge

            # Arm 1 (unkeyed_global): signed global scalar M_global = D_pam_eff - D_ppl1_eff
            m_glob = dp - dl
            d_mag_glob = torch.where(
                m_glob >= 0.0,
                m_glob * (1.0 - w_ratio),
                m_glob * w_ratio,
            ) * e_edge

            d_mag = torch.where(self.is_global, d_mag_glob, d_mag_keyed)
            step_scale = self.etas * p.dt * g_edge
            new_mag = torch.clamp(w_abs + step_scale * d_mag, min=0.0)
            self.edges.weights.copy_(new_mag * self._sign_col)

        return g_mbon_mean, d_pam, d_ppl1, d_pam_raw, d_ppl1_raw

    @torch.no_grad()
    def stats(self) -> dict[str, Any]:
        w = self.edges.weights
        w_init = self.edges.w_init.unsqueeze(1)
        rel_drift = torch.linalg.vector_norm(w - w_init, dim=0) / self._w_init_norm
        max_abs_w = w.abs().amax(dim=0)
        mean_abs_w = w.abs().mean(dim=0)
        zeroed = (w.abs() <= 1e-6).float().mean(dim=0)

        # Twin cosine distance for each (even=Clone 0, odd=Clone 1) pair
        twin_cos: list[float] = []
        for a in range(self.batch_size // 2):
            w0, w1 = w[:, 2 * a], w[:, 2 * a + 1]
            denom = (torch.linalg.vector_norm(w0) * torch.linalg.vector_norm(w1)).clamp(min=1e-12)
            cs = float((torch.dot(w0, w1) / denom).clamp(-1.0, 1.0).item())
            twin_cos.append(max(0.0, 1.0 - cs))

        return {
            "rel_l2_drift": [float(x) for x in rel_drift.cpu().tolist()],
            "max_abs_w": [float(x) for x in max_abs_w.cpu().tolist()],
            "mean_abs_w": [float(x) for x in mean_abs_w.cpu().tolist()],
            "zeroed_frac": [float(x) for x in zeroed.cpu().tolist()],
            "twin_cos_dist": twin_cos,
        }
