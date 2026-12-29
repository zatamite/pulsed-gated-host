"""True-Drosophila Central Complex biophysical simulator & NT-hygiene loader (Arc 6.5).

Clean subclass of LIFSimulator (ZERO edits to frozen src/neurons.py or src/connectome.py!).
Strictly @torch.no_grad() (zero autograd / zero backpropagation).

Mechanisms (100% Drosophila physiology, zero mammalian labels/shortcuts):
  1. build_nt_hygiene_v783(): Schlegel et al. (2024) top_nt sign hygiene on a separate CSR
     copy:
       - Flips mislabeled positive GABA/Glut edges to inhibitory (-1), incl. LPsP & Delta7.
       - Mutes non-ionotropic DA/OA/5HT fast EPSPs to 0 (with explicit mute_fc2_5ht option).
       - Zero synapse-count edits; supports matched min_w=5 comparison audit.
  2. Slowpoke (dSlo/dSK) spike-frequency adaptation (SFA) outward K+ current on EPG:
       a_sfa decays with tau_sfa (ms), increments by delta_sfa (mV) per EPG spike.
  3. Split slow Drosophila GluCla inhibitory conductance on Delta7 -> EPG outgoing edges:
       Separate g_glucl with decay tau_glucl (ms); exact zero-edit conservation verified.
  4. Optional near-threshold PFL3 resting baseline (v_rest_pfl3, mV) and optional
     in-loop ExR6/ExR5 hub clamp (clamp_idx).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.connectome import _scipy_csr_to_torch_csr
from src.neurons import LIFParams, LIFSimulator

EXR6_IDX = [41526, 111361]
EXR5_IDX = [48232, 109825, 113046, 120319]
HUB_CLAMP_IDX = EXR6_IDX + EXR5_IDX


@dataclass
class CXBioParams:
    tau_sfa_ms: float = 120.0
    delta_sfa_mv: float = 0.0
    tau_glucl_ms: float = 5.0
    v_rest_pfl3_mv: float = -52.0
    clamp_exr6_5: bool = False


def build_nt_hygiene_v783(
    data_dir: Path,
    w_syn: float = 0.275,
    device: str | torch.device = "cuda",
    min_w: int = 1,
    mute_fc2_5ht: bool = True,
    split_d7_to_epg: bool = False,
    delta7_idx: np.ndarray | None = None,
    epg_idx: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """Load FlyWire v783 with Schlegel et al. (2024) top_nt sign hygiene.

    If split_d7_to_epg=True, removes inhibitory Delta7->EPG edges from W_main and
    returns them in a separate W_glucl CSR matrix for slow GluCla conductance decay,
    verifying exact signed synapse conservation.
    """
    dev = torch.device(device)
    df_comp = pd.read_csv(data_dir / "Completeness_783.csv", index_col=0)
    df_con = pd.read_parquet(data_dir / "Connectivity_783.parquet")
    ann = pd.read_csv(
        data_dir / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type", "top_nt"],
        low_memory=False,
    )
    id_to_nt = dict(zip(ann["root_id"].astype(np.int64), ann["top_nt"].fillna("").astype(str).str.lower()))
    id_to_ct = dict(zip(ann["root_id"].astype(np.int64), ann["cell_type"].fillna("").astype(str)))

    rids = df_comp.index.to_numpy(dtype=np.int64)
    n = len(rids)
    node_nt = np.array([id_to_nt.get(int(r), "") for r in rids], dtype=object)
    node_ct = np.array([id_to_ct.get(int(r), "") for r in rids], dtype=object)

    raw_conn = df_con["Connectivity"].to_numpy(dtype=np.float32)
    keep = raw_conn >= float(min_w)
    pre = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)[keep]
    post = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)[keep]
    counts = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)[keep].copy()

    edge_nt = node_nt[pre]
    edge_ct = node_ct[pre]

    inh_bug = ((edge_nt == "gaba") | (edge_nt == "glutamate")) & (counts > 0)
    counts[inh_bug] = -np.abs(counts[inh_bug])

    is_mod = (edge_nt == "dopamine") | (edge_nt == "octopamine") | (edge_nt == "serotonin")
    is_fc2 = (edge_ct == "FC2A") | (edge_ct == "FC2B") | (edge_ct == "FC2C")
    mute_mask = is_mod if mute_fc2_5ht else (is_mod & ~is_fc2)
    counts[mute_mask] = 0.0

    # Zero-dropped-edges reference sum
    raw_sum_signed = float(np.sum(counts, dtype=np.float64))

    W_glucl: torch.Tensor | None = None
    n_glucl_edges = 0
    glucl_syn_sum = 0.0
    split_diff = 0.0

    if split_d7_to_epg and delta7_idx is not None and epg_idx is not None:
        d7_m = np.zeros(n, dtype=bool)
        epg_m = np.zeros(n, dtype=bool)
        d7_m[np.asarray(delta7_idx, dtype=np.int64)] = True
        epg_m[np.asarray(epg_idx, dtype=np.int64)] = True
        glucl_mask = d7_m[pre] & epg_m[post] & (counts < 0.0)
        n_glucl_edges = int(glucl_mask.sum())
        glucl_syn_sum = float(np.sum(counts[glucl_mask], dtype=np.float64))

        mat_gl = sp.csr_matrix(
            (counts[glucl_mask] * float(w_syn), (post[glucl_mask], pre[glucl_mask])),
            shape=(n, n),
            dtype=np.float32,
        )
        mat_gl.sum_duplicates()
        W_glucl = _scipy_csr_to_torch_csr(mat_gl, dev)

        main_mask = ~glucl_mask
        mat_main = sp.csr_matrix(
            (counts[main_mask] * float(w_syn), (post[main_mask], pre[main_mask])),
            shape=(n, n),
            dtype=np.float32,
        )
        mat_main.sum_duplicates()
        W_main = _scipy_csr_to_torch_csr(mat_main, dev)

        split_sum = float(np.sum(counts[main_mask], dtype=np.float64)) + glucl_syn_sum
        split_diff = abs(split_sum - raw_sum_signed)
    else:
        mat_main = sp.csr_matrix((counts * float(w_syn), (post, pre)), shape=(n, n), dtype=np.float32)
        mat_main.sum_duplicates()
        W_main = _scipy_csr_to_torch_csr(mat_main, dev)

    meta = {
        "n_neurons": n,
        "min_w": int(min_w),
        "w_syn": float(w_syn),
        "mute_fc2_5ht": bool(mute_fc2_5ht),
        "n_edges_kept": int(keep.sum()),
        "n_edges_total": int(len(raw_conn)),
        "inh_mislabeled_pos_flipped_edges": int(inh_bug.sum()),
        "mod_fast_epsp_muted_edges": int(mute_mask.sum()),
        "split_d7_to_epg": bool(split_d7_to_epg),
        "n_glucl_edges": n_glucl_edges,
        "glucl_signed_syn_sum": glucl_syn_sum,
        "split_conservation_diff_syn": split_diff,
    }
    return W_main, W_glucl, meta


class CXBiophysicalSimulator(LIFSimulator):
    """LIFSimulator subclass adding Slowpoke SFA on EPG, slow GluCla Delta7->EPG, and PFL3 v_rest."""

    @torch.no_grad()
    def __init__(
        self,
        n_neurons: int,
        batch_size: int,
        W_main: torch.Tensor,
        W_glucl: torch.Tensor | None,
        epg_idx: np.ndarray,
        pfl3_idx: np.ndarray,
        bio: CXBioParams,
        params: LIFParams | None = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
        clamp_idx: list[int] | None = None,
        ablate_idx: np.ndarray | None = None,
    ) -> None:
        self.bio = bio
        self.W_glucl = W_glucl
        super().__init__(n_neurons, batch_size, W_main, params=params, device=device, seed=seed)
        p = self.params

        self.epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=self.device)
        self.pfl3_t = torch.tensor(pfl3_idx, dtype=torch.int64, device=self.device)
        self.clamp_t = (
            torch.tensor(clamp_idx, dtype=torch.int64, device=self.device)
            if clamp_idx
            else None
        )
        self.ablate_t = (
            torch.tensor(ablate_idx, dtype=torch.int64, device=self.device)
            if ablate_idx is not None and len(ablate_idx) > 0
            else None
        )

        # Per-neuron resting potential vector (only PFL3 differs when v_rest_pfl3_mv != v_rest)
        self.v_rest_vec = torch.full((n_neurons, 1), p.v_rest, dtype=torch.float32, device=self.device)
        if abs(bio.v_rest_pfl3_mv - p.v_rest) > 1e-6:
            self.v_rest_vec[self.pfl3_t, 0] = float(bio.v_rest_pfl3_mv)

        # Slowpoke (dSlo/dSK) outward K+ spike-frequency adaptation on EPG
        self._a_sfa = math.exp(-p.dt / max(1.0, bio.tau_sfa_ms))
        self.sfa_epg = torch.zeros((len(epg_idx), batch_size), dtype=torch.float32, device=self.device)

        # Slow GluCla inhibitory conductance on Delta7 -> EPG
        self._use_glucl = W_glucl is not None and bio.tau_glucl_ms > 0.0
        self._a_gl = math.exp(-p.dt / max(0.5, bio.tau_glucl_ms))
        if abs(p.tau_m - bio.tau_glucl_ms) < 1e-6:
            self._c_ggl = (p.dt / p.tau_m) * self._a_m
        else:
            self._c_ggl = (bio.tau_glucl_ms / (p.tau_m - bio.tau_glucl_ms)) * (self._a_m - self._a_gl)
        self.g_glucl = torch.zeros((n_neurons, batch_size), dtype=torch.float32, device=self.device)

        # Initialize v at v_rest_vec
        self.v.copy_(self.v_rest_vec.expand(n_neurons, batch_size))

    @torch.no_grad()
    def reset_cx(self) -> None:
        self.reset_state()
        self.v.copy_(self.v_rest_vec.expand(self.n_neurons, self.batch_size))
        self.sfa_epg.zero_()
        self.g_glucl.zero_()

    @torch.no_grad()
    def step_cx(self, poi_idx: torch.Tensor | None = None, poi_rates_hz: torch.Tensor | None = None) -> torch.Tensor:
        p = self.params
        if self.clamp_t is not None:
            self.delay_buf[self.delay_ptr, self.clamp_t, :] = False
        if self.ablate_t is not None:
            self.delay_buf[self.delay_ptr, self.ablate_t, :] = False

        spk_del = self.delay_buf[self.delay_ptr].to(torch.float32)
        syn_main = torch.sparse.mm(self.W_csr, spk_del)

        if poi_idx is not None and poi_rates_hz is not None and poi_idx.numel() > 0:
            prob = (poi_rates_hz * (p.dt * 1e-3)).clamp_(max=1.0)
            poi = (torch.rand(prob.shape, generator=self.rng, device=self.device) < prob).to(torch.float32) * p.poisson_weight
            syn_main.index_add_(0, poi_idx, poi)

        self.g.mul_(self._a_s).add_(syn_main)

        if self._use_glucl:
            syn_gl = torch.sparse.mm(self.W_glucl, spk_del)
            self.g_glucl.mul_(self._a_gl).add_(syn_gl)

        # Subtract Slowpoke outward K+ SFA current on EPG inside voltage drive
        v_eff_rest = self.v_rest_vec.expand(self.n_neurons, self.batch_size)
        self.v.mul_(self._a_m).add_(v_eff_rest, alpha=(1.0 - self._a_m)).add_(self.g, alpha=self._c_gs)
        if self._use_glucl:
            self.v.add_(self.g_glucl, alpha=self._c_ggl)
        if self.bio.delta_sfa_mv > 0.0:
            self.sfa_epg.mul_(self._a_sfa)
            self.v.index_add_(0, self.epg_t, self.sfa_epg, alpha=-(1.0 - self._a_m))

        active = self.ref_counter <= 0
        self.ref_counter = torch.where(active, self.ref_counter, self.ref_counter - 1)
        spk = active & (self.v >= p.v_thresh)

        if self.clamp_t is not None:
            spk[self.clamp_t, :] = False
            self.v[self.clamp_t, :] = p.v_rest
            self.g[self.clamp_t, :] = 0.0
            if self._use_glucl:
                self.g_glucl[self.clamp_t, :] = 0.0
        if self.ablate_t is not None:
            spk[self.ablate_t, :] = False
            self.v[self.ablate_t, :] = p.v_rest
            self.g[self.ablate_t, :] = 0.0
            if self._use_glucl:
                self.g_glucl[self.ablate_t, :] = 0.0

        self.v = torch.where(spk, torch.full_like(self.v, p.v_reset), torch.where(active, self.v, torch.full_like(self.v, p.v_reset)))
        if abs(self.bio.v_rest_pfl3_mv - p.v_rest) > 1e-6:
            # Reset firing PFL3 to its own resting potential? Standard reset=-52 keeps refractory honest.
            pass
        if self.bio.delta_sfa_mv > 0.0:
            self.sfa_epg.add_(spk.index_select(0, self.epg_t).to(torch.float32), alpha=float(self.bio.delta_sfa_mv))

        self.ref_counter = torch.where(spk, self.ref_steps_nb, self.ref_counter)
        self.delay_buf[self.delay_ptr] = spk
        self.delay_ptr = (self.delay_ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spk
