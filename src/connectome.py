"""Batched sparse connectome loader and plastic-edge split utilities.

Loads the real FlyWire Drosophila connectome into a CUDA torch.sparse_csr_tensor
with layout W[post, pre] so synaptic integration is a single fused SpMM call:
    torch.sparse.mm(W_csr, spikes_nb)   # [N, N] @ [N, B] -> [N, B]

Provides PlasticEdgeSet (COO-style mutable container) for Phase 1 vectorized
STDP updates without rebuilding the CSR matrix at every timestep.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


@dataclass
class ConnectomeData:
    """Loaded FlyWire (or explicitly labeled synthetic) connectome container."""

    n_neurons: int
    n_edges_raw: int
    n_edges_csr: int
    w_syn: float
    version: str
    synthetic: bool
    W_csr: torch.Tensor
    # Deduplicated CPU arrays matching W_csr entries (signed synapse count, pre-w_syn scaling)
    csr_post: np.ndarray
    csr_pre: np.ndarray
    csr_counts: np.ndarray
    completeness_ids: np.ndarray
    metadata: dict[str, Any]


class PlasticEdgeSet:
    """Lightweight COO-style mutable edge container for vectorized CUDA plasticity.

    Weights are stored in mV units with shape [E, B] so multiple learning rates or
    experimental conditions can evolve in parallel within a single GPU batch.
    """

    def __init__(
        self,
        pre_idx: torch.Tensor,
        post_idx: torch.Tensor,
        w_init: torch.Tensor,
        batch_size: int,
    ) -> None:
        assert pre_idx.ndim == 1 and post_idx.ndim == 1 and w_init.ndim == 1
        assert pre_idx.shape == post_idx.shape == w_init.shape
        device = w_init.device
        self.pre_idx = pre_idx.to(device=device, dtype=torch.int64).contiguous()
        self.post_idx = post_idx.to(device=device, dtype=torch.int64).contiguous()
        self.w_init = w_init.to(device=device, dtype=torch.float32).contiguous()
        self.sign = torch.where(
            self.w_init >= 0.0,
            torch.ones_like(self.w_init),
            -torch.ones_like(self.w_init),
        ).contiguous()
        self.weights = self.w_init.unsqueeze(1).expand(-1, batch_size).clone().contiguous()
        self.n_edges = int(self.pre_idx.numel())
        self.batch_size = int(batch_size)

    @torch.no_grad()
    def compute_current(self, spikes_nb: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Accumulate weighted synaptic input from plastic edges into out [N, B]."""
        if out is None:
            out = torch.zeros_like(spikes_nb)
        if self.n_edges == 0:
            return out
        # [E, B] = [E, B] * [E, B]
        edge_drive = spikes_nb.index_select(0, self.pre_idx) * self.weights
        out.index_add_(0, self.post_idx, edge_drive)
        return out


def _scipy_csr_to_torch_csr(mat_csr: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    mat_csr = mat_csr.tocsr()
    mat_csr.sum_duplicates()
    mat_csr.sort_indices()
    crow = torch.from_numpy(mat_csr.indptr.astype(np.int64)).to(device=device)
    col = torch.from_numpy(mat_csr.indices.astype(np.int64)).to(device=device)
    val = torch.from_numpy(mat_csr.data.astype(np.float32)).to(device=device)
    return torch.sparse_csr_tensor(
        crow_indices=crow,
        col_indices=col,
        values=val,
        size=mat_csr.shape,
        dtype=torch.float32,
        device=device,
        check_invariants=False,
    )


def load_verified_ids(verified_ids_path: Path) -> dict[str, Any]:
    """Load verified FlyWire ID metadata JSON."""
    if not verified_ids_path.is_file():
        raise FileNotFoundError(
            f"Missing verified IDs file: {verified_ids_path}\n"
            "Run `.\\.venv\\Scripts\\python.exe scripts\\download_flywire.py` first."
        )
    return json.loads(verified_ids_path.read_text(encoding="utf-8"))


def load_flywire_connectome(
    verified_ids_path: Path,
    w_syn: float = 0.275,
    device: str | torch.device = "cuda",
) -> ConnectomeData:
    """Load the real published FlyWire connectome table into a CUDA CSR matrix."""
    dev = torch.device(device)
    meta = load_verified_ids(verified_ids_path)
    if meta.get("synthetic", False):
        raise ValueError("Refusing to load a synthetic file via load_flywire_connectome().")

    data_dir = verified_ids_path.parent
    comp_path = data_dir / meta["completeness_file"]
    con_path = data_dir / meta["connectivity_file"]

    df_comp = pd.read_csv(comp_path, index_col=0)
    df_con = pd.read_parquet(con_path)

    n_neurons = len(df_comp)
    pre = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    counts = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    # Deduplicate and sum repeated (post, pre) pairs
    mat_counts = sp.coo_matrix((counts, (post, pre)), shape=(n_neurons, n_neurons), dtype=np.float32).tocsr()
    mat_counts.sum_duplicates()
    mat_counts.sort_indices()
    mat_counts.eliminate_zeros()

    coo = mat_counts.tocoo()
    csr_post = coo.row.astype(np.int32)
    csr_pre = coo.col.astype(np.int32)
    csr_counts = coo.data.astype(np.float32)

    mat_weighted = mat_counts.copy()
    mat_weighted.data = (mat_weighted.data * float(w_syn)).astype(np.float32)
    W_csr = _scipy_csr_to_torch_csr(mat_weighted, dev)

    return ConnectomeData(
        n_neurons=n_neurons,
        n_edges_raw=int(len(df_con)),
        n_edges_csr=int(mat_counts.nnz),
        w_syn=float(w_syn),
        version=f"flywire_v{meta['active_version']}",
        synthetic=False,
        W_csr=W_csr,
        csr_post=csr_post,
        csr_pre=csr_pre,
        csr_counts=csr_counts,
        completeness_ids=df_comp.index.to_numpy(dtype=np.int64),
        metadata=meta,
    )


def load_flywire_version(
    data_dir: Path,
    version: str = "783",
    w_syn: float = 0.275,
    device: str | torch.device = "cuda",
    zero_out_pre_indices: list[int] | None = None,
    repair_al_nt_signs: bool = False,
) -> ConnectomeData:
    """Load an explicit FlyWire materialization (630 or 783) into a CUDA CSR matrix.

    If zero_out_pre_indices is provided, removes outgoing spiking edges from those
    presynaptic indices BEFORE building W_csr (e.g., to avoid double-counting APL
    when modeled as graded non-spiking feedback).

    If repair_al_nt_signs is True, cross-checks presynaptic neurons against Schlegel
    et al. (2024) Supplemental_file1_neuron_annotations.tsv:
      1. Flips mislabeled positive gaba/glutamate edges to inhibitory (-1).
      2. Mutes non-ionotropic fast EPSPs (serotonin/dopamine/octopamine) in ALLN
         (chiefly pan-glomerular serotonergic CSD neurons) to 0.
    """
    ver = version.lstrip("v")
    if ver == "630":
        comp_file = "2023_03_23_completeness_630_final.csv"
        con_file = "2023_03_23_connectivity_630_final.parquet"
    elif ver == "783":
        comp_file = "Completeness_783.csv"
        con_file = "Connectivity_783.parquet"
    else:
        raise ValueError(f"Unsupported FlyWire version '{version}'. Expected '630' or '783'.")

    dev = torch.device(device)
    df_comp = pd.read_csv(data_dir / comp_file, index_col=0)
    df_con = pd.read_parquet(data_dir / con_file)
    n_neurons = len(df_comp)
    pre = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    counts = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    nt_repair_meta: dict[str, Any] = {"enabled": False}
    if repair_al_nt_signs:
        annot_path = data_dir / "Supplemental_file1_neuron_annotations.tsv"
        if not annot_path.exists():
            raise FileNotFoundError(f"repair_al_nt_signs=True requires {annot_path}")
        tsv = pd.read_csv(annot_path, sep="\t", usecols=["root_id", "cell_class", "top_nt"], low_memory=False)
        id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))
        id_to_cc = dict(zip(tsv["root_id"].astype(str), tsv["cell_class"].fillna("").astype(str)))
        idx_to_rid = df_comp.index.astype(str).tolist()
        node_nt = np.array([id_to_nt.get(r, "") for r in idx_to_rid], dtype=object)
        node_cc = np.array([id_to_cc.get(r, "") for r in idx_to_rid], dtype=object)
        edge_nt = node_nt[pre]
        edge_cc = node_cc[pre]

        mag = np.abs(counts)
        sign = np.sign(counts)
        mask_inh_fix = ((edge_nt == "gaba") | (edge_nt == "glutamate")) & (sign > 0)
        n_inh_flipped_edges = int(mask_inh_fix.sum())
        n_inh_flipped_syn = float(mag[mask_inh_fix].sum())
        sign[mask_inh_fix] = -1.0

        mask_alln_mod = (edge_cc == "ALLN") & np.isin(edge_nt, ["serotonin", "dopamine", "octopamine"])
        n_alln_mod_edges = int(mask_alln_mod.sum())
        n_alln_mod_syn = float(mag[mask_alln_mod].sum())
        sign[mask_alln_mod] = 0.0

        counts = mag * sign
        keep_nz = counts != 0.0
        pre, post, counts = pre[keep_nz], post[keep_nz], counts[keep_nz]
        nt_repair_meta = {
            "enabled": True,
            "n_inh_flipped_edges": n_inh_flipped_edges,
            "n_inh_flipped_syn": n_inh_flipped_syn,
            "n_alln_mod_muted_edges": n_alln_mod_edges,
            "n_alln_mod_muted_syn": n_alln_mod_syn,
        }

    n_zeroed = 0
    if zero_out_pre_indices:
        keep = ~np.isin(pre, np.array(zero_out_pre_indices, dtype=np.int32))
        n_zeroed = int((~keep).sum())
        pre, post, counts = pre[keep], post[keep], counts[keep]

    mat_counts = sp.coo_matrix((counts, (post, pre)), shape=(n_neurons, n_neurons), dtype=np.float32).tocsr()
    mat_counts.sum_duplicates()
    mat_counts.sort_indices()
    mat_counts.eliminate_zeros()

    coo = mat_counts.tocoo()
    mat_weighted = mat_counts.copy()
    mat_weighted.data = (mat_weighted.data * float(w_syn)).astype(np.float32)
    W_csr = _scipy_csr_to_torch_csr(mat_weighted, dev)

    return ConnectomeData(
        n_neurons=n_neurons,
        n_edges_raw=int(len(df_con)),
        n_edges_csr=int(mat_counts.nnz),
        w_syn=float(w_syn),
        version=f"flywire_v{ver}",
        synthetic=False,
        W_csr=W_csr,
        csr_post=coo.row.astype(np.int32),
        csr_pre=coo.col.astype(np.int32),
        csr_counts=coo.data.astype(np.float32),
        completeness_ids=df_comp.index.to_numpy(dtype=np.int64),
        metadata={
            "active_version": ver,
            "completeness_file": comp_file,
            "connectivity_file": con_file,
            "zeroed_out_pre_indices": list(zero_out_pre_indices or []),
            "n_zeroed_out_edges": n_zeroed,
            "nt_sign_repair": nt_repair_meta,
        },
    )


def select_recurrent_plastic_mask(
    conn: ConnectomeData,
    seed_neuron_indices: list[int],
    max_edges: int = 200_000,
    exclude_neuron_indices: list[int] | None = None,
    max_hops: int = 2,
    min_abs_count: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically select a targeted recurrent sub-circuit mask for Phase 1 STDP.

    Expands outward from verified sensory/seed neurons via BFS along synaptic pathways
    (excluding raw sensory afferents if requested), then selects internal recurrent edges
    (pre in core, post in core, pre != post), prioritizing strongest |synapse count|
    edges when capping at max_edges for 12 GB VRAM safety.
    """
    n = conn.n_neurons
    exclude_set = set(int(i) for i in (exclude_neuron_indices or []))

    # Build lightweight outgoing adjacency list for BFS over strong edges
    adj_csr = sp.csr_matrix(
        (np.abs(conn.csr_counts), (conn.csr_pre, conn.csr_post)),
        shape=(n, n),
        dtype=np.float32,
    )

    visited = set(int(i) for i in seed_neuron_indices)
    frontier = deque((int(i), 0) for i in seed_neuron_indices)
    core_neurons: set[int] = set()

    while frontier:
        u, depth = frontier.popleft()
        if depth >= max_hops:
            continue
        start, end = adj_csr.indptr[u], adj_csr.indptr[u + 1]
        nbrs = adj_csr.indices[start:end]
        wts = adj_csr.data[start:end]
        for v, w in zip(nbrs, wts):
            if w < min_abs_count:
                continue
            vi = int(v)
            if vi not in exclude_set:
                core_neurons.add(vi)
            if vi not in visited:
                visited.add(vi)
                frontier.append((vi, depth + 1))

    # Include non-excluded seeds if any (usually seeds are sensory GRNs and excluded)
    for s in seed_neuron_indices:
        if int(s) not in exclude_set:
            core_neurons.add(int(s))

    core_mask_nodes = np.zeros(n, dtype=bool)
    if core_neurons:
        core_mask_nodes[np.fromiter(core_neurons, dtype=np.int32)] = True

    candidate_mask = (
        core_mask_nodes[conn.csr_pre]
        & core_mask_nodes[conn.csr_post]
        & (conn.csr_pre != conn.csr_post)
        & (np.abs(conn.csr_counts) >= min_abs_count)
    )
    cand_idx = np.flatnonzero(candidate_mask)
    total_candidates = int(cand_idx.size)

    # Cap deterministically by strongest |count| (ties broken stably by edge index)
    if total_candidates > max_edges:
        strength = np.abs(conn.csr_counts[cand_idx])
        order = np.argsort(-strength, kind="mergesort")[:max_edges]
        chosen = cand_idx[order]
    else:
        chosen = cand_idx

    plastic_mask = np.zeros(conn.n_edges_csr, dtype=bool)
    plastic_mask[chosen] = True

    sel_counts = conn.csr_counts[chosen]
    sel_info = {
        "rule": (
            f"BFS max_hops={max_hops} from {len(seed_neuron_indices)} seed sensory neurons "
            f"(excluding {len(exclude_set)} afferent sensory neurons), internal recurrent edges "
            f"(pre in core & post in core & pre != post & |count| >= {min_abs_count}), "
            f"capped by top |synapse count| to max_edges={max_edges}"
        ),
        "n_core_neurons": int(len(core_neurons)),
        "n_candidate_edges": total_candidates,
        "n_selected_edges": int(chosen.size),
        "n_excitatory": int((sel_counts > 0).sum()),
        "n_inhibitory": int((sel_counts < 0).sum()),
        "mean_abs_count": float(np.abs(sel_counts).mean()) if chosen.size else 0.0,
        "max_abs_count": float(np.abs(sel_counts).max()) if chosen.size else 0.0,
        "n_unique_pre": int(np.unique(conn.csr_pre[chosen]).size) if chosen.size else 0,
        "n_unique_post": int(np.unique(conn.csr_post[chosen]).size) if chosen.size else 0,
    }
    return plastic_mask, sel_info


def split_connectome(
    conn: ConnectomeData,
    plastic_edge_mask: np.ndarray,
    batch_size: int,
    device: str | torch.device = "cuda",
) -> tuple[torch.Tensor, PlasticEdgeSet]:
    """Split ConnectomeData into static W_frozen_csr and mutable PlasticEdgeSet."""
    dev = torch.device(device)
    if plastic_edge_mask.dtype != bool or plastic_edge_mask.shape != (conn.n_edges_csr,):
        raise ValueError(f"plastic_edge_mask must be bool array of shape ({conn.n_edges_csr},)")

    frozen_mask = ~plastic_edge_mask
    frozen_mat = sp.coo_matrix(
        (
            (conn.csr_counts[frozen_mask] * conn.w_syn).astype(np.float32),
            (conn.csr_post[frozen_mask], conn.csr_pre[frozen_mask]),
        ),
        shape=(conn.n_neurons, conn.n_neurons),
        dtype=np.float32,
    ).tocsr()
    W_frozen_csr = _scipy_csr_to_torch_csr(frozen_mat, dev)

    pre_t = torch.from_numpy(conn.csr_pre[plastic_edge_mask].astype(np.int64)).to(device=dev)
    post_t = torch.from_numpy(conn.csr_post[plastic_edge_mask].astype(np.int64)).to(device=dev)
    w_init_t = torch.from_numpy((conn.csr_counts[plastic_edge_mask] * conn.w_syn).astype(np.float32)).to(device=dev)
    plastic_edges = PlasticEdgeSet(pre_t, post_t, w_init_t, batch_size=batch_size)
    return W_frozen_csr, plastic_edges


@torch.no_grad()
def verify_split_equivalence(
    W_csr: torch.Tensor,
    W_frozen_csr: torch.Tensor,
    plastic_edges: PlasticEdgeSet,
    n_neurons: int,
    batch_size: int,
    device: str | torch.device = "cuda",
    tol: float = 1e-4,
    rtol: float = 1e-5,
    seed: int = 123,
) -> float:
    """Assert W_frozen_csr @ X + plastic_edges(X) == W_csr @ X within float32 tolerance."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.rand((n_neurons, batch_size), generator=gen, device=dev) < 0.05).float()
    ref = torch.sparse.mm(W_csr, x)
    got = torch.sparse.mm(W_frozen_csr, x)
    plastic_edges.compute_current(x, out=got)
    abs_diff = (ref - got).abs()
    max_diff = float(abs_diff.max().item())
    # Allow standard float32 reduction-order rounding (large summed mV currents at 5% active rate)
    allowed = tol + rtol * ref.abs()
    if bool((abs_diff > allowed).any().item()):
        max_rel = float((abs_diff / ref.abs().clamp(min=1e-6)).max().item())
        raise AssertionError(
            f"Split connectome mismatch: max_abs_diff={max_diff:.6e}, max_rel_diff={max_rel:.6e} "
            f"(tol={tol:.6e}, rtol={rtol:.6e})"
        )
    return max_diff


def build_synthetic_connectome(
    n_neurons: int = 2000,
    w_syn: float = 0.275,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> tuple[ConnectomeData, dict[str, list[int]]]:
    """Build a tiny SYNTHETIC graph strictly for --synthetic-smoke-test shape checks.

    NEVER used for real FlyWire experiments or lab log numbers.
    """
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    sugar = list(range(0, 20))
    bitter = list(range(20, 40))
    exc_inter = list(range(40, 80))
    inh_inter = list(range(80, 120))
    mn9_left = [120]
    mn9_right = [121]

    pre_l, post_l, cnt_l = [], [], []
    # Sugar -> excitatory interneurons -> MN9
    for s in sugar:
        for e in exc_inter:
            if rng.random() < 0.4:
                pre_l.append(s); post_l.append(e); cnt_l.append(float(rng.integers(5, 15)))
    for e in exc_inter:
        pre_l.append(e); post_l.append(mn9_left[0]); cnt_l.append(float(rng.integers(8, 16)))
        pre_l.append(e); post_l.append(mn9_right[0]); cnt_l.append(float(rng.integers(8, 16)))
    # Bitter -> inhibitory interneurons -> MN9 & exc_inter
    for b in bitter:
        for inh in inh_inter:
            if rng.random() < 0.4:
                pre_l.append(b); post_l.append(inh); cnt_l.append(float(rng.integers(5, 15)))
    for inh in inh_inter:
        pre_l.append(inh); post_l.append(mn9_left[0]); cnt_l.append(-float(rng.integers(12, 24)))
        pre_l.append(inh); post_l.append(mn9_right[0]); cnt_l.append(-float(rng.integers(12, 24)))
        for e in rng.choice(exc_inter, size=10, replace=False):
            pre_l.append(inh); post_l.append(int(e)); cnt_l.append(-float(rng.integers(6, 12)))
    # Sparse random background recurrence
    bg_e = 40_000
    pre_bg = rng.integers(122, n_neurons, size=bg_e, dtype=np.int32)
    post_bg = rng.integers(122, n_neurons, size=bg_e, dtype=np.int32)
    signs = rng.choice(np.array([1.0, -1.0], dtype=np.float32), size=bg_e, p=[0.8, 0.2])
    cnt_bg = signs * rng.integers(1, 6, size=bg_e).astype(np.float32)

    pre = np.concatenate([np.array(pre_l, dtype=np.int32), pre_bg])
    post = np.concatenate([np.array(post_l, dtype=np.int32), post_bg])
    counts = np.concatenate([np.array(cnt_l, dtype=np.float32), cnt_bg])

    mat_counts = sp.coo_matrix((counts, (post, pre)), shape=(n_neurons, n_neurons), dtype=np.float32).tocsr()
    mat_counts.sum_duplicates()
    mat_counts.sort_indices()
    mat_counts.eliminate_zeros()
    coo = mat_counts.tocoo()

    mat_weighted = mat_counts.copy()
    mat_weighted.data = (mat_weighted.data * float(w_syn)).astype(np.float32)
    W_csr = _scipy_csr_to_torch_csr(mat_weighted, dev)

    conn = ConnectomeData(
        n_neurons=n_neurons,
        n_edges_raw=int(len(counts)),
        n_edges_csr=int(mat_counts.nnz),
        w_syn=float(w_syn),
        version="SYNTHETIC_SMOKE_TEST",
        synthetic=True,
        W_csr=W_csr,
        csr_post=coo.row.astype(np.int32),
        csr_pre=coo.col.astype(np.int32),
        csr_counts=coo.data.astype(np.float32),
        completeness_ids=np.arange(n_neurons, dtype=np.int64),
        metadata={"synthetic": True},
    )
    groups = {
        "sugar_grn_right": sugar,
        "bitter_grn": bitter,
        "mn9_left": mn9_left,
        "mn9_right": mn9_right,
    }
    return conn, groups
