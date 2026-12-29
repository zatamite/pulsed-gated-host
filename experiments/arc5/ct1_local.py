"""Shared Arc 5 optic-lobe helpers: Column-Local Compartmentalized CT1 & Retinotopy.

Zero hand-wired directionality: ColumnLocalCT1 pools left-eye Tm1 + Tm9 spikes strictly
within an isotropic (distance-only) circular radius around each target neuron's real
synapse-propagated (u, v) retinotopic coordinate, then multiplies by that target's real
published FlyWire v783 CT1_L (idx 90883, side='right' soma innervating LEFT optic lobe) GABAergic outgoing synapse weight.

All simulation updates run strictly under @torch.no_grad().
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

CT1_LEFT_OPTIC_IDX = 90883   # FlyWire v783 side='right' soma, innervates LEFT optic lobe (3,000/3,007 left T5, 56,087 syn)
CT1_RIGHT_OPTIC_IDX = 79529  # FlyWire v783 side='left' soma, innervates RIGHT optic lobe (0 hits on left T5)
CT1_LEFT_IDX = CT1_LEFT_OPTIC_IDX
CT1_RIGHT_IDX = CT1_RIGHT_OPTIC_IDX
T5_TYPES = ["T5a", "T5b", "T5c", "T5d"]

TAU_MAP_MS = {
    "L2": 10.0,
    "L3": 45.0,
    "Tm1": 12.0,
    "Tm2": 12.0,
    "Tm4": 12.0,
    "Tm9": 65.0,
    "CT1": 10.0,
}

# Transparent non-spiking lamina front-door calibration (from results/arc5/calibrate_lamina_front_door.json).
# W_csr connectome weights remain 100% untouched (min_w=1, w_syn=0.275 mV).
L2_SUST_HZ = 550.0
L2_EDGE_GAIN = 0.80
L3_HZ = 1500.0
CT1_GAIN_LOCKED = 0.25
FRONT_DOOR_CALIBRATION = {
    "source": "results/arc5/calibrate_lamina_front_door.json",
    "w_csr_modified": False,
    "w_syn_mV": 0.275,
    "l2_sustained_hz": 550.0,
    "l2_edge_gain": 0.80,
    "l2_formula": "r2 = 550.0 * (1.0 * dark2 + 0.80 * clip(dark2 - prev_dark2, 0, 1))",
    "l3_hz": 1500.0,
    "l3_formula": "r3 = 1500.0 * dark3",
    "l3_over_l2_rate_ratio": round(1500.0 / 550.0, 3),
    "anatomical_L2_Tm1_syn_per_cell": 104.12,
    "anatomical_L3_Tm9_syn_per_cell": 17.17,
    "anatomical_L2_Tm1_over_L3_Tm9": 6.063,
    "ct1_gain": 0.25,
    "rationale": (
        "L2 and L3 are non-spiking graded lamina monopolar cells in vivo. In FlyWire v783, "
        "L3->Tm9 has 6.063x fewer anatomical synapses/cell than L2->Tm1 (17.17 vs 104.12). "
        "Scaling ONLY the external Poisson input rates to L2/L3 (rate ratio 2.727x, strictly "
        "conservative vs 6.063x anatomy, W_csr 100% untouched) brings both fast (Tm1/2/4) "
        "and slow (Tm9) arms into an active spiking regime."
    ),
}


def build_left_eye_tm_uv(
    pre_arr: np.ndarray,
    post_arr: np.ndarray,
    cnt_arr: np.ndarray,
    idx_to_rid: list[str],
    id_to_ct: dict[str, str],
    id_to_side: dict[str, str],
    l2_uv: np.ndarray,
    l3_uv: np.ndarray,
    target_cts: tuple[str, ...] = ("Tm1", "Tm2", "Tm4", "Tm9"),
) -> dict[str, dict[str, np.ndarray]]:
    """Propagate (u, v) coordinates for left-eye Tm cells from real L2/L3 -> Tm synapses.

    Uses strictly positive synapse weights (|cnt| for L2/L3 -> Tm edges) without any
    directional offset. Returns {ct: {"idx": [M], "u": [M], "v": [M]}}.
    """
    src_u: dict[int, float] = {}
    src_v: dict[int, float] = {}
    for arr in (l2_uv, l3_uv):
        for row in arr:
            i = int(row[0])
            src_u[i] = float(row[1])
            src_v[i] = float(row[2])

    src_mask = np.isin(pre_arr, np.fromiter(src_u.keys(), dtype=np.int32))
    p_pre = pre_arr[src_mask]
    p_post = post_arr[src_mask]
    p_w = np.abs(cnt_arr[src_mask]).astype(np.float64)

    want_set = set(target_cts)
    tm_acc_w: dict[int, float] = {}
    tm_acc_u: dict[int, float] = {}
    tm_acc_v: dict[int, float] = {}

    for pr, po, w in zip(p_pre, p_post, p_w):
        if w <= 0.0:
            continue
        po_i = int(po)
        rid = idx_to_rid[po_i]
        if id_to_side.get(rid) != "left" or id_to_ct.get(rid, "") not in want_set:
            continue
        pr_i = int(pr)
        tm_acc_w[po_i] = tm_acc_w.get(po_i, 0.0) + w
        tm_acc_u[po_i] = tm_acc_u.get(po_i, 0.0) + w * src_u[pr_i]
        tm_acc_v[po_i] = tm_acc_v.get(po_i, 0.0) + w * src_v[pr_i]

    out: dict[str, dict[str, np.ndarray]] = {}
    for ct in target_cts:
        idxs, us, vs = [], [], []
        for po_i in sorted(tm_acc_w.keys()):
            if id_to_ct.get(idx_to_rid[po_i], "") == ct:
                tw = tm_acc_w[po_i]
                idxs.append(po_i)
                us.append(tm_acc_u[po_i] / tw)
                vs.append(tm_acc_v[po_i] / tw)
        out[ct] = {
            "idx": np.asarray(idxs, dtype=np.int64),
            "u": np.asarray(us, dtype=np.float64),
            "v": np.asarray(vs, dtype=np.float64),
        }
    return out


def build_biophysical_tau_vec(
    idx_to_rid: list[str],
    id_to_ct: dict[str, str],
    device: torch.device,
    tau_map_ms: dict[str, float] | None = None,
    default_tau_ms: float = 20.0,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Build per-neuron tau_m vector [N] on device with cell-type overrides."""
    tmap = tau_map_ms or TAU_MAP_MS
    tau_vec = torch.full((len(idx_to_rid),), float(default_tau_ms), dtype=torch.float32, device=device)
    counts: dict[str, int] = {}
    for i, rid in enumerate(idx_to_rid):
        ct = id_to_ct.get(rid, "")
        if ct in tmap:
            tau_vec[i] = float(tmap[ct])
            counts[ct] = counts.get(ct, 0) + 1
    return tau_vec, counts


class ColumnLocalCT1:
    """Strictly isotropic (direction-blind) compartmentalized CT1_L GABAergic inhibition.

    Replaces the giant global point-LIF soma of CT1 (idx 90883, side='right' soma innervating
    the LEFT optic lobe), which otherwise pools 10k+ synapses across the whole eye and blacks out
    T5a-d and Tm9. For each target (left-eye T5a-d and Tm9 receiving real CT1 synapses):
      - Pools local left-eye Tm1 + Tm9 spikes within circular radius r_col using Gaussian
        exp(-d^2 / (2 * sigma^2)), row-normalized so sum_j K_ij = 1 (zero directional bias).
      - Maintains per-target local bouton trace: s <- s * exp(-dt/tau_ct1) + (K @ spk_src).
      - Injects strictly negative GABAergic conductance:
          g[target] += -(ct1_gain * dt) * w_out * s
        where w_out_i = |cnt_v783(CT1_L -> target_i)| * w_syn.
    """

    def __init__(
        self,
        batch_size: int,
        pre_arr: np.ndarray,
        post_arr: np.ndarray,
        cnt_arr: np.ndarray,
        tm_uv: dict[str, dict[str, np.ndarray]],
        t5_left_uv: dict[str, list[list[float]]],
        w_syn: float = 0.275,
        dt: float = 0.1,
        tau_ct1: float = 10.0,
        tau_syn: float = 5.0,
        sigma: float = 0.08,
        r_col: float = 0.16,
        ct1_gain: float = 0.25,
        ct1_idx: int = CT1_LEFT_OPTIC_IDX,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        self.batch_size = int(batch_size)
        self.device = device
        self.dt = float(dt)
        self.ct1_gain = float(ct1_gain)
        self._decay = math.exp(-self.dt / float(tau_ct1))
        self._syn_decay = math.exp(-self.dt / float(tau_syn))

        # Source neurons: left-eye Tm1 + Tm9 with propagated (u, v)
        src_idx = np.concatenate([tm_uv["Tm1"]["idx"], tm_uv["Tm9"]["idx"]], axis=0)
        src_u = np.concatenate([tm_uv["Tm1"]["u"], tm_uv["Tm9"]["u"]], axis=0)
        src_v = np.concatenate([tm_uv["Tm1"]["v"], tm_uv["Tm9"]["v"]], axis=0)
        self.n_src = int(len(src_idx))

        # Candidate target (u, v) map: left-eye T5a-d + left-eye Tm9
        tgt_uv_map: dict[int, tuple[float, float, str]] = {}
        for st in T5_TYPES:
            for row in t5_left_uv[st]:
                tgt_uv_map[int(row[0])] = (float(row[1]), float(row[2]), st)
        for i, u, v in zip(tm_uv["Tm9"]["idx"], tm_uv["Tm9"]["u"], tm_uv["Tm9"]["v"]):
            tgt_uv_map[int(i)] = (float(u), float(v), "Tm9")

            # Real v783 CT1_L-optic (idx 90883) outgoing edges onto mapped targets
        m_out = pre_arr == int(ct1_idx)
        w_map: dict[int, float] = {}
        for po, cnt in zip(post_arr[m_out], cnt_arr[m_out]):
            po_i = int(po)
            if po_i in tgt_uv_map:
                w_map[po_i] = w_map.get(po_i, 0.0) + abs(float(cnt)) * float(w_syn)

        tgt_idx = np.asarray(sorted(w_map.keys()), dtype=np.int64)
        assert len(tgt_idx) > 0, (
            f"ColumnLocalCT1(ct1_idx={ct1_idx}) matched 0 targets in tgt_uv_map "
            f"(check FlyWire CT1 soma-side vs target optic-lobe side!)"
        )
        tgt_u = np.asarray([tgt_uv_map[i][0] for i in tgt_idx], dtype=np.float64)
        tgt_v = np.asarray([tgt_uv_map[i][1] for i in tgt_idx], dtype=np.float64)
        tgt_is_t5 = np.asarray([tgt_uv_map[i][2].startswith("T5") for i in tgt_idx], dtype=bool)
        w_out = np.asarray([w_map[i] for i in tgt_idx], dtype=np.float32)

        # Strictly isotropic (distance-only) circular Gaussian kernel K [M, N_src]
        du = tgt_u[:, None] - src_u[None, :]
        dv = tgt_v[:, None] - src_v[None, :]
        d2 = du * du + dv * dv
        mask = d2 <= (float(r_col) ** 2)
        K = np.where(mask, np.exp(-d2 / (2.0 * (float(sigma) ** 2))), 0.0).astype(np.float32)
        row_sum = K.sum(axis=1, keepdims=True)
        n_isolated = int((row_sum[:, 0] == 0.0).sum())
        K = np.where(row_sum > 0.0, K / np.maximum(row_sum, 1e-12), 0.0).astype(np.float32)

        # Verify strictly isotropic zero-bias mean offset across neighbors
        mean_du = float((K * du).sum(axis=1).mean())
        mean_dv = float((K * dv).sum(axis=1).mean())
        nn_per_tgt = (K > 0).sum(axis=1)

        self.src_idx_t = torch.from_numpy(src_idx).to(device=device, dtype=torch.int64)
        self.tgt_idx_t = torch.from_numpy(tgt_idx).to(device=device, dtype=torch.int64)
        self.w_out_t = torch.from_numpy(w_out).to(device=device, dtype=torch.float32).view(-1, 1)
        self.K_t = torch.from_numpy(K).to(device=device, dtype=torch.float32)
        self.tgt_is_t5_t = torch.from_numpy(tgt_is_t5).to(device=device)
        self.tgt_is_tm9_t = ~self.tgt_is_t5_t

        self.n_targets = int(len(tgt_idx))
        self.n_t5_targets = int(tgt_is_t5.sum())
        self.n_tm9_targets = int((~tgt_is_t5).sum())
        self.stats: dict[str, Any] = {
            "ct1_idx": int(ct1_idx),
            "n_src_tm1_tm9": self.n_src,
            "n_targets": self.n_targets,
            "n_t5_targets": self.n_t5_targets,
            "n_tm9_targets": self.n_tm9_targets,
            "n_isolated_targets": n_isolated,
            "mean_neighbors_per_target": float(nn_per_tgt.mean()),
            "median_neighbors_per_target": float(np.median(nn_per_tgt)),
            "mean_w_out_t5_mV": float(w_out[tgt_is_t5].mean()) if self.n_t5_targets else 0.0,
            "mean_w_out_tm9_mV": float(w_out[~tgt_is_t5].mean()) if self.n_tm9_targets else 0.0,
            "kernel_mean_du": mean_du,
            "kernel_mean_dv": mean_dv,
            "sigma": float(sigma),
            "r_col": float(r_col),
            "tau_ct1_ms": float(tau_ct1),
            "ct1_gain": float(ct1_gain),
        }

        self.state = torch.zeros((self.n_targets, self.batch_size), dtype=torch.float32, device=device)
        self.g_eq = torch.zeros((self.n_targets, self.batch_size), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()
        self.g_eq.zero_()

    @torch.no_grad()
    def inject_into_g(self, g_nb: torch.Tensor) -> None:
        if self.ct1_gain <= 0.0:
            self.g_eq.mul_(self._syn_decay)
            return
        # Strictly negative GABAergic inhibition
        inj = -(self.ct1_gain * self.dt) * (self.w_out_t * self.state)
        g_nb.index_add_(0, self.tgt_idx_t, inj)
        self.g_eq.mul_(self._syn_decay).add_(inj)

    @torch.no_grad()
    def update(self, spk_nb: torch.Tensor) -> None:
        spk_src = spk_nb.index_select(0, self.src_idx_t).to(torch.float32)
        local_drive = self.K_t @ spk_src
        self.state.mul_(self._decay).add_(local_drive)
