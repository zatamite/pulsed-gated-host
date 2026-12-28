"""Arc 4 Clean Riverbed Utilities (v4) — Fixes Job 21 Red-Team Defects RT-H2 & RT-H3
without mutating legacy Arc 3A / Arc 3B scripts.

Fixes included:
  1. RT-H2: Clean 20+20 100%-ACh FlyWire v783 Sugar/Bitter GRN root_id lists
     (drops the 2 stale missing root_ids and replaces the 6 serotonin LB1b/LB1d
     neurons with verified left-side ACh LB1e bitter GRNs).
  2. RT-H3: FullConnectomeGradedAPL retains ALL real signed incoming edges onto
     APL_L/R (KC->APL, DPM->APL, MBON11->APL, DAN->APL) and ALL real GABAergic
     outgoing edges from APL_L/R (APL->KC, APL->DPM, APL->MBON, APL->DAN).
  3. Zero-Bypass LocalPhasicDANPlasticity: strictly local fast-minus-slow phasic
     deviation inside DAN_ab_strict (r_fast - r_slow) driving KC_ab -> MBON_ab_only
     with per-lane active masking so frozen/inactive lanes remain bit-exact.
  4. max_loo_p: leave-one-out worst-case Welch p-value guard against RT-H1.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "experiments" / "arc3") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "arc3"))

import run_phase3_rtx as rtx

# RT-H2 fix: 20/20 matched, 100% acetylcholine LB3b/c/d + LB4b (left) Sugar GRNs
SUGAR_GRN_V783_CLEAN: list[int] = [
    720575940617937543, 720575940612670570, 720575940629176663, 720575940632425919,
    720575940630233916, 720575940621502051, 720575940633143833, 720575940616885538,
    720575940639198653, 720575940624963786, 720575940628853239, 720575940638202345,
    720575940632889389, 720575940639332736, 720575940640649691, 720575940621754367,
    720575940630797113, 720575940611875570, 720575940617000768, 720575940637568838,
]

# RT-H2 fix: 20/20 matched, 100% acetylcholine LB1a/c/d/e (left) Bitter GRNs (zero serotonin!)
BITTER_GRN_V783_CLEAN: list[int] = [
    720575940645743412, 720575940613061118, 720575940622298631, 720575940621008895,
    720575940602353632, 720575940630195909, 720575940610259370, 720575940629146711,
    720575940627692048, 720575940604027168, 720575940617094208, 720575940619197093,
    720575940619028208, 720575940626287336, 720575940610683315, 720575940612920386,
    720575940614211295, 720575940615274425, 720575940621375231, 720575940624079544,
]


def resolve_clean_grns_v783(fw) -> tuple[list[int], list[int]]:
    """Map clean 20+20 ACh GRN root_ids to FlyWire v783 indices with strict NT asserts."""
    id_to_idx = {rid: i for i, rid in enumerate(fw.ids)}
    sug_idx: list[int] = []
    bit_idx: list[int] = []
    for r in SUGAR_GRN_V783_CLEAN:
        rs = str(r)
        assert rs in id_to_idx, f"Missing clean Sugar GRN root_id: {rs}"
        assert fw.id_to_nt.get(rs, "") == "acetylcholine", f"Non-ACh Sugar GRN {rs}: {fw.id_to_nt.get(rs, '')}"
        sug_idx.append(id_to_idx[rs])
    for r in BITTER_GRN_V783_CLEAN:
        rs = str(r)
        assert rs in id_to_idx, f"Missing clean Bitter GRN root_id: {rs}"
        assert fw.id_to_nt.get(rs, "") == "acetylcholine", f"Non-ACh Bitter GRN {rs}: {fw.id_to_nt.get(rs, '')}"
        bit_idx.append(id_to_idx[rs])
    assert len(sug_idx) == 20 and len(bit_idx) == 20
    assert set(sug_idx).isdisjoint(bit_idx)
    return sorted(sug_idx), sorted(bit_idx)


class FullConnectomeGradedAPL:
    """RT-H3 fix: Graded hemispheric APL retaining ALL real signed incoming edges
    (KC->APL, DPM->APL, MBON11->APL, DAN->APL) and ALL real GABAergic outgoing edges
    (APL->KC, APL->DPM, APL->MBON, APL->DAN) from pre_raw/post_raw/cnt_raw."""

    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        apl_l: int,
        apl_r: int,
        pre_arr: np.ndarray,
        post_arr: np.ndarray,
        cnt_arr: np.ndarray,
        apl_gains_per_lane: list[float],
        w_syn: float = 0.275,
        tau_apl: float = 5.0,
        dt: float = 0.1,
        device: torch.device = rtx.DEVICE,
    ) -> None:
        assert len(apl_gains_per_lane) == batch_size
        in_mat = np.zeros((2, n_neurons), dtype=np.float32)
        out_mat = np.zeros((n_neurons, 2), dtype=np.float32)
        in_edges = 0
        out_edges = 0
        for row, aidx in enumerate([int(apl_l), int(apl_r)]):
            mi = (post_arr == aidx)
            mo = (pre_arr == aidx)
            in_edges += int(mi.sum())
            out_edges += int(mo.sum())
            np.add.at(in_mat[row], pre_arr[mi], cnt_arr[mi] * float(w_syn))
            np.add.at(out_mat[:, row], post_arr[mo], -np.abs(cnt_arr[mo]) * float(w_syn))
        self.in_edge_count = in_edges
        self.out_edge_count = out_edges
        self.in_mat = torch.from_numpy(in_mat).to(device)
        self.out_mat = torch.from_numpy(out_mat).to(device)
        self._decay = math.exp(-dt / tau_apl)
        self._scale_1b = torch.tensor(apl_gains_per_lane, dtype=torch.float32, device=device).view(1, batch_size) * dt
        self.state = torch.zeros((2, batch_size), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()

    @torch.no_grad()
    def inject_into_g(self, g_nb: torch.Tensor) -> None:
        g_nb.add_(self.out_mat @ self.state)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor) -> None:
        drive = self.in_mat @ spk_nb.to(torch.float32)
        self.state.mul_(self._decay).add_(drive * self._scale_1b).clamp_(min=0.0)


class LocalPhasicDANPlasticity:
    """Zero-bypass local 3-factor KC_ab -> MBON_ab_only plasticity reading ONLY
    presynaptic KC_ab eligibility and real endogenous DAN_ab_strict spikes using
    strictly local bidirectional fast-minus-slow phasic deviation (r_fast - r_slow)
    inside DAN_ab (PPL1 burst = punishment, PPL1 pause/relief = reward)."""

    def __init__(
        self,
        pe_ab: rtx.PlasticEdgeSet,
        n_neurons: int,
        pam_ab_idx: list[int],
        ppl1_ab_idx: list[int],
        mbon_ab_pam: list[int],
        mbon_ab_ppl1: list[int],
        etas_per_lane: list[float],
        shuffled_lanes: list[bool],
        dt: float = 0.1,
        tau_e: float = 80.0,
        tau_fast: float = 150.0,
        tau_slow: float = 4000.0,
        pam_deadzone_hz: float = 4.0,
        ppl1_deadzone_hz: float | list[float] | tuple[float, ...] = 0.5,
        pam_span_hz: float = 10.0,
        ppl1_span_hz: float = 5.0,
        beta_rec: float = 0.6,
        bound_mult: float = 2.5,
        w_syn: float = 0.275,
        shuf_seed: int = 42,
    ) -> None:
        self.edges = pe_ab
        self.n_neurons = int(n_neurons)
        self.B = pe_ab.batch_size
        self.device = pe_ab.weights.device
        self.dt = float(dt)
        self.pam_deadzone_hz = float(pam_deadzone_hz)
        self.ppl1_deadzone_hz = ppl1_deadzone_hz
        if isinstance(ppl1_deadzone_hz, (list, tuple, np.ndarray)):
            assert len(ppl1_deadzone_hz) == self.B, f"ppl1_deadzone_hz len {len(ppl1_deadzone_hz)} != B {self.B}"
            self._ppl1_dz_b = torch.tensor(ppl1_deadzone_hz, dtype=torch.float32, device=self.device)
        else:
            self._ppl1_dz_b = torch.full((self.B,), float(ppl1_deadzone_hz), dtype=torch.float32, device=self.device)
        self.pam_span_hz = float(pam_span_hz)
        self.ppl1_span_hz = float(ppl1_span_hz)
        self.beta_rec = float(beta_rec)

        assert len(etas_per_lane) == self.B
        assert len(shuffled_lanes) == self.B

        self.pam_dan_t = torch.tensor(pam_ab_idx, dtype=torch.int64, device=self.device)
        self.ppl1_dan_t = torch.tensor(ppl1_ab_idx, dtype=torch.int64, device=self.device)

        mbon_all = sorted(set(mbon_ab_pam) | set(mbon_ab_ppl1))
        assert len(mbon_all) == len(mbon_ab_pam) + len(mbon_ab_ppl1)
        pam_set = set(mbon_ab_pam)
        labels_real = [1 if m in pam_set else -1 for m in mbon_all]

        rng = np.random.default_rng(shuf_seed)
        labels_shuf = list(labels_real)
        rng.shuffle(labels_shuf)

        def _edge_masks(lbls: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            pn = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
            ln = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
            for m, lb in zip(mbon_all, lbls):
                if lb > 0:
                    pn[m] = 1.0
                else:
                    ln[m] = 1.0
            return pn.index_select(0, pe_ab.post_idx), ln.index_select(0, pe_ab.post_idx)

        ep_real, el_real = _edge_masks(labels_real)
        ep_shuf, el_shuf = _edge_masks(labels_shuf)

        E = pe_ab.n_edges
        self.mask_pam = ep_real.unsqueeze(1).expand(E, self.B).clone()
        self.mask_ppl1 = el_real.unsqueeze(1).expand(E, self.B).clone()
        for bi, is_sh in enumerate(shuffled_lanes):
            if is_sh:
                self.mask_pam[:, bi] = ep_shuf
                self.mask_ppl1[:, bi] = el_shuf

        self.etas = torch.tensor(etas_per_lane, dtype=torch.float32, device=self.device).view(1, self.B)
        self._sign_col = pe_ab.sign.unsqueeze(1)
        self._w_max = (bound_mult * torch.clamp(pe_ab.w_init.abs(), min=w_syn)).unsqueeze(1).contiguous()
        self._de = math.exp(-dt / tau_e)
        self._df = math.exp(-dt / tau_fast)
        self._af = 1000.0 / tau_fast
        self._ds = math.exp(-dt / tau_slow)
        self._as = 1000.0 / tau_slow
        self.reset_traces()

    @torch.no_grad()
    def reset_traces(self) -> None:
        self.e_kc = torch.zeros((self.n_neurons, self.B), dtype=torch.float32, device=self.device)
        self.r_pam_fast = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        self.r_pam_slow = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        self.r_ppl1_fast = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        self.r_ppl1_slow = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        self.ever_updated = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.last_active = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.pam_sum_hz = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.ppl1_sum_hz = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.n_steps_seen = 0

    @torch.no_grad()
    def lock_baseline_from_settle(self) -> None:
        """Initialize each lane's own slow & fast DAN_ab baseline from its unlabeled settle window."""
        den = max(self.n_steps_seen, 1)
        pam_m = (self.pam_sum_hz / den).to(torch.float32)
        ppl1_m = (self.ppl1_sum_hz / den).to(torch.float32)
        self.r_pam_slow.copy_(pam_m)
        self.r_pam_fast.copy_(pam_m)
        self.r_ppl1_slow.copy_(ppl1_m)
        self.r_ppl1_fast.copy_(ppl1_m)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor, plasticity_enabled: bool = True) -> None:
        self.last_active.zero_()
        sf = spk_nb.to(torch.float32)
        self.e_kc.mul_(self._de).add_(sf)
        pam_now = sf.index_select(0, self.pam_dan_t).mean(0)
        ppl1_now = sf.index_select(0, self.ppl1_dan_t).mean(0)
        self.r_pam_fast.mul_(self._df).add_(pam_now, alpha=self._af)
        self.r_pam_slow.mul_(self._ds).add_(pam_now, alpha=self._as)
        self.r_ppl1_fast.mul_(self._df).add_(ppl1_now, alpha=self._af)
        self.r_ppl1_slow.mul_(self._ds).add_(ppl1_now, alpha=self._as)
        self.pam_sum_hz.add_(pam_now.to(torch.float64) * (1000.0 / self.dt))
        self.ppl1_sum_hz.add_(ppl1_now.to(torch.float64) * (1000.0 / self.dt))
        self.n_steps_seen += 1
        if not plasticity_enabled:
            return
        ppl1_diff = self.r_ppl1_fast - self.r_ppl1_slow
        dl_pos = ((ppl1_diff - self._ppl1_dz_b) / self.ppl1_span_hz).clamp(0.0, 1.0)
        dl_neg = ((-ppl1_diff - self._ppl1_dz_b) / self.ppl1_span_hz).clamp(0.0, 1.0)
        dp_pos = ((self.r_pam_fast - self.r_pam_slow - self.pam_deadzone_hz) / self.pam_span_hz).clamp(0.0, 1.0)
        u_rew = (dp_pos + dl_neg).clamp(0.0, 1.0)
        u_pun = dl_pos
        active_lanes = ((u_rew > 0.0) | (u_pun > 0.0)) & (self.etas.squeeze(0) > 0.0)
        if not bool(active_lanes.any().item()):
            return
        self.ever_updated |= active_lanes
        self.last_active.copy_(active_lanes)
        e_pre = self.e_kc.index_select(0, self.edges.pre_idx).clamp(max=15.0)
        ur_v, up_v = u_rew.view(1, self.B), u_pun.view(1, self.B)
        drive = self.mask_pam * (up_v * self.beta_rec - ur_v) + self.mask_ppl1 * (ur_v * self.beta_rec - up_v)
        dw = self.etas * e_pre * drive * self._sign_col
        updated = self.edges.weights + dw
        mag = torch.minimum((updated * self._sign_col).clamp(min=0.0), self._w_max)
        self.edges.weights.copy_(torch.where(active_lanes.view(1, self.B), mag * self._sign_col, self.edges.weights))

    def telemetry(self) -> tuple[np.ndarray, np.ndarray]:
        den = max(self.n_steps_seen, 1)
        return (
            (self.pam_sum_hz / den).cpu().numpy(),
            (self.ppl1_sum_hz / den).cpu().numpy(),
        )


def max_loo_p(a_vals: list[float] | np.ndarray, b_vals: list[float] | np.ndarray) -> float:
    """Worst-case leave-one-out Welch p-value across dropping any single sample from a or b."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    worst = float(rtx._welch_d(a.tolist(), b.tolist())["p"])
    if a.size > 2:
        for i in range(a.size):
            p_i = float(rtx._welch_d(np.delete(a, i).tolist(), b.tolist())["p"])
            if p_i > worst:
                worst = p_i
    if b.size > 2:
        for j in range(b.size):
            p_j = float(rtx._welch_d(a.tolist(), np.delete(b, j).tolist())["p"])
            if p_j > worst:
                worst = p_j
    return worst
