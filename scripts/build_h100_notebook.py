"""Generate self-contained Colab H100 Grand Finale notebook for Arc 2 (EGHH v1.0).

Outputs: notebooks/EGHH_H100_Grand_Finale.ipynb (nbformat 4.5)
Validates every Python code cell with ast.parse() before writing.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "EGHH_H100_Grand_Finale.ipynb"


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


CELL_0_MD = """# EGHH v1.0 — Grand Finale Colab H100 Validation Suite

**Embodied Gated-Host Hypothesis (Arc 2 Capstone)** — Zero-backprop (`@torch.no_grad()`), real connectome data only, fully self-contained (zero dependency on any private repo).

### 4-Rule Anti-Cheating Charter
1. **Zero Hidden Backprop:** Every simulation, plasticity, homeostasis, and arena step runs strictly inside `@torch.no_grad()`.
2. **Real Connectome Data Only:** Downloads verified public **FlyWire `v783`** (female whole brain, `138,639` neurons, `15.09M` edges) and **FlyEM `MaleCNS v1.0`** (male CNS, `164,587` active traced neurons, `25.56M` edges) straight from public repositories/GCS (`CC BY 4.0`).
3. **Log Real Numbers Only:** Every metric, `p`-value, Cohen's `d`, and PASS/FAIL gate verdict comes verbatim from executed GPU runs and checkpoints immediately to Google Drive (`/content/drive/MyDrive/Pulsed-Gated-Host/h100_grand_finale/`).
4. **Honest Interface Labeling:** Suite 3 explicitly labels `local_mbon_pfl3_interface` as a biophysical valence-sign interface because local probe `eghh03b` proved raw point-LIF `PFL3` (`0.2–1.3 Hz`) cannot override direct `LHPV10b1` (`55.5 Hz`) drive onto `DNa02`.

### Suites Included (Auto-Checkpoints After Each Suite)
- **Suite 1 — True Cross-Sex / Cross-Fly Replication (`MaleCNS v1.0`, `B = 32`):** Exact Milestone B (`keyed_local_mbon_pe`) protocol — **zero retuning** — on a completely independent **male** *Drosophila* connectome.
- **Suite 2A — `FlyWire v783` 3-Rung Distractor Interference Ladder (`B = 96` on H100 / `B = 48` on `<38 GB`):** `Odor F` (`J≈0.10`) → `Hard_Disjoint` (`J≈0.20`, 6 gloms) → `Blended_2D2E` (`J≈0.46`, stress ceiling) simultaneously in one GPU pass.
- **Suite 2B — `FlyWire v783` Perturbed-Connectome Robustness (`6 levels × B = 32 = 192 brains`):** `intact`, `jitter ±10/20/30%`, `dropout 10/20%` across the full `15M`-edge graph + final `MN9_L` Sugar/Bitter reflex.
- **Suite 3 — Fixed Closed-Loop 2D Embodied Arena (`LH_Odor1` vs `LH_Odor2`, `B = 64` [`N = 16`/arm] on H100 / `B = 32` on `<38 GB`):** Real `LHPV10b1`-coupled odors (`+45 Hz` `DNa02` asymmetry, `p=2.9e-5`), transparently measured symmetric `110L/110R` left-bias calibration, Stage 1 innate chemotaxis (`G_C1`), and Stage 2 foraging & plume-swap reversal (`G_C2`, `G_C3`).

> **How to run:** `Runtime → Change runtime type → H100 GPU` (or `A100`), then **`Runtime → Run all`**. Every suite saves its JSON + PNG straight to Google Drive as soon as it finishes.
"""


CELL_1_SETUP = r'''import os, sys, json, math, time, shutil, subprocess, urllib.request
from pathlib import Path
from datetime import datetime

# --- 1. Hardware & Batch-Tier Auto-Selection ---
import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No CUDA GPU detected! Select H100 / A100 / L4 GPU in Runtime -> Change runtime type."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} | Total VRAM: {vram_gb:.1f} GB")

IS_BIG_GPU = vram_gb >= 38.0
B_LADDER_PER_ARM = 8 if IS_BIG_GPU else 4     # B=96 (H100/A100) vs B=48 (<38 GB)
B_ARENA = 64 if IS_BIG_GPU else 32            # N=16/arm vs N=8/arm
print(f"Batch tier: {'FULL H100/A100' if IS_BIG_GPU else 'SAFE <38GB'} | Suite 2A B={3*4*B_LADDER_PER_ARM} | Suite 3 B={B_ARENA}")

# Ensure required packages
for pkg in ("pyarrow", "scipy", "pandas", "tqdm", "matplotlib"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# --- 2. Optional Google Drive Mount for Auto-Checkpointing ---
OUT_DIR = Path("/content/eghh_h100_outputs")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = Path("/content/drive/MyDrive/Pulsed-Gated-Host/h100_grand_finale")
    print("[OK] Google Drive mounted -> saving outputs to:", OUT_DIR)
except Exception as e:
    print(f"[WARN] Google Drive not mounted ({e}); saving locally to {OUT_DIR}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- 3. Download Public Verified Connectome Data (Cached in /content/data) ---
DATA_DIR = Path("/content/eghh_data")
FW_DIR = DATA_DIR / "flywire"
MC_DIR = DATA_DIR / "malecns_v1"
FW_DIR.mkdir(parents=True, exist_ok=True)
MC_DIR.mkdir(parents=True, exist_ok=True)

def _dl(url: str, dest: Path, min_bytes: int = 1024) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [Cached] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)")
        return dest
    print(f"  [Downloading] {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"  [OK] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)")
    return dest

# FlyWire v783 (philshiu/Drosophila_brain_model + Schlegel et al. annotations TSV)
SHIU_BASE = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main"
ANNOT_URL = "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv"
_dl(f"{SHIU_BASE}/Completeness_783.csv", FW_DIR / "Completeness_783.csv", 100_000)
_dl(f"{SHIU_BASE}/Connectivity_783.parquet", FW_DIR / "Connectivity_783.parquet", 1_000_000)
_dl(ANNOT_URL, FW_DIR / "Supplemental_file1_neuron_annotations.tsv", 1_000_000)

# MaleCNS v1.0 (login-free public GCS, CC BY 4.0)
MC_BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
MC_ANN_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
MC_NT_FILE = "body-neurotransmitters-male-cns-v1.0.feather"
MC_WT_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"
_dl(f"{MC_BASE}/{MC_ANN_FILE}", MC_DIR / MC_ANN_FILE, 1_000_000)
_dl(f"{MC_BASE}/{MC_NT_FILE}", MC_DIR / MC_NT_FILE, 1_000_000)
_dl(f"{MC_BASE}/{MC_WT_FILE}", MC_DIR / MC_WT_FILE, 10_000_000)

print("[OK] All public FlyWire v783 + MaleCNS v1.0 datasets ready.")
'''


CELL_2_ENGINE = r'''# === BIT-FOR-BIT INLINED ZERO-BACKPROP ENGINE (@torch.no_grad() EVERYWHERE) ===
from dataclasses import dataclass
from typing import Any

DEVICE = torch.device("cuda")

ARMS_4 = ["keyed_bidir_nogate", "keyed_local_pe", "keyed_valence_pe", "keyed_local_mbon_pe"]
ARM_COLORS = {
    "keyed_bidir_nogate": "#dc2626",
    "keyed_local_pe": "#f59e0b",
    "keyed_valence_pe": "#2563eb",
    "keyed_local_mbon_pe": "#059669",
}
cols = ARM_COLORS

# Verified Shiu et al. (2024) FlyWire v783 Sugar / Bitter GRNs & MN9_L root IDs
SUGAR_GRN_R_RIDS = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]
BITTER_GRN_RIDS = [
    720575940621778381, 720575940602353632, 720575940617094208, 720575940619197093,
    720575940626287336, 720575940618600651, 720575940627692048, 720575940630195909,
    720575940646212996, 720575940610483162, 720575940645743412, 720575940627578156,
    720575940622298631, 720575940621008895, 720575940629146711, 720575940610259370,
    720575940610481370, 720575940619028208, 720575940614281266, 720575940613061118,
    720575940604027168,
]
MN9_LEFT_RIDS = [720575940660219265]
DNA02_L_V783, DNA02_R_V783 = 92992, 904
FWD_DN_V783 = [124296, 97095, 60956, 85349, 5648, 84651]  # DNge053, DNa10, DNge037 (L/R)

ODOR_GLOMS = {
    "odor_d": ["VA5", "DM3", "VC2"],
    "odor_e": ["VC4", "DM5", "VA4"],
    "odor_f": ["VA1v", "VP1d+VP4", "DL1"],
    "hard_disjoint_v783": ["DC1", "DC3", "DM1", "DM2", "VA7m", "VL2p"],
    "hard_disjoint_malecns": ["DM1", "VM5d", "DP1m", "VA2", "VA7m", "DC3"],
    "blended_2d2e": ["VA5", "VC2", "VC4", "DM5"],
    "lh_odor1": ["DP1m", "DM4"],
    "lh_odor2": ["DP1l", "DL2v", "VA2"],
}


def _scipy_csr_to_torch_csr(mat_csr: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    mat = mat_csr.astype(np.float32)
    mat.sort_indices()
    crow = torch.from_numpy(mat.indptr.astype(np.int64)).to(device)
    col = torch.from_numpy(mat.indices.astype(np.int64)).to(device)
    val = torch.from_numpy(mat.data.astype(np.float32)).to(device)
    return torch.sparse_csr_tensor(crow, col, val, size=mat.shape, dtype=torch.float32, device=device, check_invariants=False)


class PlasticEdgeSet:
    def __init__(self, pre_idx: torch.Tensor, post_idx: torch.Tensor, w_init: torch.Tensor, batch_size: int) -> None:
        dev = w_init.device
        self.pre_idx = pre_idx.to(device=dev, dtype=torch.int64).contiguous()
        self.post_idx = post_idx.to(device=dev, dtype=torch.int64).contiguous()
        self.w_init = w_init.to(device=dev, dtype=torch.float32).contiguous()
        self.sign = torch.where(self.w_init >= 0.0, torch.ones_like(self.w_init), -torch.ones_like(self.w_init)).contiguous()
        self.weights = self.w_init.unsqueeze(1).expand(-1, batch_size).clone().contiguous()
        self.n_edges = int(self.pre_idx.numel())
        self.batch_size = int(batch_size)

    @torch.no_grad()
    def compute_current(self, spikes_nb: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            out = torch.zeros_like(spikes_nb)
        if self.n_edges == 0:
            return out
        pre_s = spikes_nb.index_select(0, self.pre_idx)
        edge_c = self.weights * pre_s
        out.index_add_(0, self.post_idx, edge_c)
        return out


@dataclass
class ConnectomeBundle:
    version: str
    n_neurons: int
    w_syn: float
    W_csr: torch.Tensor
    csr_post: np.ndarray
    csr_pre: np.ndarray
    csr_counts: np.ndarray
    pre_raw: np.ndarray
    post_raw: np.ndarray
    cnt_raw: np.ndarray
    ids: list[str]
    id_to_idx: dict[str, int]
    id_to_ct: dict[str, str]
    id_to_side: dict[str, str]
    kc_idx: list[int]
    mbon_idx: list[int]
    apl_l: int
    apl_r: int
    pam_dan_idx: list[int]
    pam_dan_top40: list[int]
    ppl1_dan_idx: list[int]
    pam_dom_idx: list[int]
    ppl1_dom_idx: list[int]
    bal_mbon_idx: list[int]
    alpn_ranked: list[int]
    glom_to_alpns: dict[str, list[int]]
    sugar_idx: list[int]
    bitter_idx: list[int]
    mn9_idx: list[int]
    meta: dict[str, Any]


def split_connectome(bundle: ConnectomeBundle, plastic_mask: np.ndarray, batch_size: int, device: torch.device):
    fmask = ~plastic_mask
    mat_f = sp.coo_matrix(
        (bundle.csr_counts[fmask] * bundle.w_syn, (bundle.csr_post[fmask], bundle.csr_pre[fmask])),
        shape=(bundle.n_neurons, bundle.n_neurons), dtype=np.float32,
    ).tocsr()
    mat_f.sum_duplicates(); mat_f.sort_indices(); mat_f.eliminate_zeros()
    W_f = _scipy_csr_to_torch_csr(mat_f, device)
    pe = PlasticEdgeSet(
        torch.from_numpy(bundle.csr_pre[plastic_mask].astype(np.int64)).to(device),
        torch.from_numpy(bundle.csr_post[plastic_mask].astype(np.int64)).to(device),
        torch.from_numpy((bundle.csr_counts[plastic_mask] * bundle.w_syn).astype(np.float32)).to(device),
        batch_size=batch_size,
    )
    return W_f, pe


@torch.no_grad()
def verify_split_equivalence(W_full: torch.Tensor, W_f: torch.Tensor, pe: PlasticEdgeSet, n_neurons: int, batch_size: int, device: torch.device) -> float:
    rng = torch.Generator(device=device).manual_seed(0)
    s = (torch.rand((n_neurons, batch_size), generator=rng, device=device) < 0.01).to(torch.float32)
    y_full = torch.sparse.mm(W_full, s)
    y_split = torch.sparse.mm(W_f, s)
    pe.compute_current(s, out=y_split)
    return float((y_full - y_split).abs().max().item())


@dataclass
class LIFParams:
    dt: float = 0.1
    v_rest: float = -52.0
    v_reset: float = -52.0
    v_thresh: float = -45.0
    tau_m: float = 20.0
    tau_syn: float = 5.0
    t_ref: float = 2.2
    t_delay: float = 1.8
    w_syn: float = 0.275
    f_poi: float = 250.0
    @property
    def ref_steps(self) -> int: return int(round(self.t_ref / self.dt))
    @property
    def delay_steps(self) -> int: return max(1, int(round(self.t_delay / self.dt)))
    @property
    def poisson_weight(self) -> float: return self.w_syn * self.f_poi


class LIFSimulator:
    def __init__(self, n_neurons: int, batch_size: int, W_csr: torch.Tensor, params: LIFParams | None = None,
                 plastic_edges: PlasticEdgeSet | None = None, device: torch.device = DEVICE, seed: int = 42) -> None:
        self.n_neurons = int(n_neurons); self.batch_size = int(batch_size)
        self.params = params or LIFParams(); self.device = device
        self.W_csr = W_csr; self.plastic_edges = plastic_edges
        p = self.params
        self._a_m = math.exp(-p.dt / p.tau_m); self._a_s = math.exp(-p.dt / p.tau_syn)
        self._c_gs = (p.dt / p.tau_m) * self._a_m if abs(p.tau_m - p.tau_syn) < 1e-9 else (p.tau_syn / (p.tau_m - p.tau_syn)) * (self._a_m - self._a_s)
        self.rng = torch.Generator(device=device).manual_seed(int(seed))
        self.reset_state()

    @torch.no_grad()
    def reset_state(self) -> None:
        p = self.params; N, B = self.n_neurons, self.batch_size
        self.v = torch.full((N, B), p.v_rest, dtype=torch.float32, device=self.device)
        self.g = torch.zeros((N, B), dtype=torch.float32, device=self.device)
        self.ref_counter = torch.zeros((N, B), dtype=torch.int32, device=self.device)
        self.ref_steps_nb = torch.full((N, B), p.ref_steps, dtype=torch.int32, device=self.device)
        self.delay_buf = torch.zeros((p.delay_steps, N, B), dtype=torch.bool, device=self.device)
        self.delay_ptr = 0; self.step_idx = 0
        self._spk_del_f = torch.zeros((N, B), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def configure_poisson_inputs(self, target_indices: list[int], rates_hz: torch.Tensor, zero_refractory_on_active: bool = True):
        idx = torch.tensor(target_indices, dtype=torch.int64, device=self.device)
        rates = rates_hz.to(device=self.device, dtype=torch.float32)
        probs = (rates * (self.params.dt / 1000.0)).clamp(0.0, 1.0)
        if zero_refractory_on_active and idx.numel() > 0:
            cur_ref = self.ref_steps_nb.index_select(0, idx)
            self.ref_steps_nb.index_copy_(0, idx, torch.where(rates > 0.0, torch.zeros_like(cur_ref), cur_ref))
        return idx, probs

    @torch.no_grad()
    def step(self, poi_idx: torch.Tensor | None = None, poi_probs: torch.Tensor | None = None) -> torch.Tensor:
        p = self.params; ptr = self.delay_ptr
        self._spk_del_f.copy_(self.delay_buf[ptr])
        syn = torch.sparse.mm(self.W_csr, self._spk_del_f)
        if self.plastic_edges is not None:
            self.plastic_edges.compute_current(self._spk_del_f, out=syn)
        self.g.add_(syn)
        active = self.ref_counter <= 0
        v_next = p.v_rest + (self.v - p.v_rest) * self._a_m + self.g * self._c_gs
        g_next = self.g * self._a_s
        self.v = torch.where(active, v_next, self.v)
        self.g = torch.where(active, g_next, self.g)
        if poi_idx is not None and poi_probs is not None and poi_idx.numel() > 0:
            hits = (torch.rand(poi_probs.shape, generator=self.rng, device=self.device) < poi_probs).to(torch.float32)
            self.v.index_add_(0, poi_idx, hits * p.poisson_weight)
        spikes = (self.v > p.v_thresh) & active
        if spikes.any():
            self.v = torch.where(spikes, p.v_reset, self.v)
            self.g = torch.where(spikes, 0.0, self.g)
        self.ref_counter = torch.where(spikes, self.ref_steps_nb, torch.clamp(self.ref_counter - 1, min=0))
        self.delay_buf[ptr].copy_(spikes)
        self.delay_ptr = (ptr + 1) % p.delay_steps
        self.step_idx += 1
        return spikes


@dataclass
class GateParams:
    dt: float = 0.1
    tau_fast: float = 150.0
    tau_pred: float = 600.0
    r_eps: float = 2.0
    pe_thresh: float = 0.55
    k_pe: float = 10.0


class SplitPEGate:
    def __init__(self, n_neurons: int, batch_size: int, params: GateParams, device: torch.device = DEVICE) -> None:
        self.params = params; self.device = device
        self._df = math.exp(-params.dt / params.tau_fast); self._dp = math.exp(-params.dt / params.tau_pred)
        self._af = 1000.0 / params.tau_fast; self._ap = 1000.0 / params.tau_pred
        self.r_fast = torch.zeros((n_neurons, batch_size), dtype=torch.float32, device=device)
        self.r_pred = torch.zeros((n_neurons, batch_size), dtype=torch.float32, device=device)

    @torch.no_grad()
    def step(self, spikes_nb: torch.Tensor) -> torch.Tensor:
        p = self.params; sf = spikes_nb.to(torch.float32)
        self.r_fast.mul_(self._df).add_(sf, alpha=self._af)
        self.r_pred.mul_(self._dp).add_(sf, alpha=self._ap)
        surp = (torch.clamp(self.r_fast - self.r_pred, min=0.0) + torch.clamp(self.r_pred - self.r_fast, min=0.0)) / (self.r_pred + p.r_eps)
        return torch.sigmoid(p.k_pe * (surp - p.pe_thresh))


class GradedAPLFeedback:
    def __init__(self, n_neurons: int, batch_size: int, apl_l: int, apl_r: int, kc_indices: list[int],
                 pre_arr: np.ndarray, post_arr: np.ndarray, counts_arr: np.ndarray,
                 w_syn: float = 0.275, apl_gain: float = 0.002, tau_apl: float = 5.0, dt: float = 0.1, device: torch.device = DEVICE) -> None:
        self.device = device
        kc_m = np.zeros(n_neurons, dtype=bool); kc_m[np.array(kc_indices, dtype=np.int32)] = True
        in_mat = np.zeros((2, n_neurons), dtype=np.float32)
        out_mat = np.zeros((n_neurons, 2), dtype=np.float32)
        for row, aidx in enumerate((int(apl_l), int(apl_r))):
            m_in = (post_arr == aidx) & kc_m[pre_arr]
            m_out = (pre_arr == aidx) & kc_m[post_arr]
            np.add.at(in_mat[row], pre_arr[m_in], np.abs(counts_arr[m_in]))
            np.add.at(out_mat[:, row], post_arr[m_out], -np.abs(counts_arr[m_out]) * float(w_syn))
        self.in_mat = torch.from_numpy(in_mat).to(device)
        self.out_mat = torch.from_numpy(out_mat).to(device)
        self._decay = math.exp(-dt / tau_apl); self._scale = apl_gain * dt
        self.state = torch.zeros((2, batch_size), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset(self) -> None: self.state.zero_()
    @torch.no_grad()
    def inject_into_g(self, g_nb: torch.Tensor) -> None: g_nb.add_(self.out_mat @ self.state)
    @torch.no_grad()
    def update(self, spikes_nb: torch.Tensor) -> None:
        self.state.mul_(self._decay).add_(self.in_mat @ spikes_nb.to(torch.float32), alpha=self._scale)


class SoftEINormBank:
    """Exact Mode='norm' soft E/I incoming synaptic budget normalization."""
    def __init__(self, pe: PlasticEdgeSet, n_neurons: int, alpha_norm: float = 0.5, dt: float = 0.1, interval_ms: float = 10.0, active_mask: list[bool] | None = None) -> None:
        self.pe = pe; self.n_neurons = int(n_neurons); self.B = pe.batch_size; self.device = pe.weights.device
        self.alpha = float(alpha_norm); self.interval_steps = max(1, int(round(interval_ms / dt)))
        self._is_exc = (pe.sign > 0.0).unsqueeze(1); self._sign_col = pe.sign.unsqueeze(1)
        w0 = pe.w_init.abs()
        self.S_exc0 = torch.zeros((self.n_neurons, 1), dtype=torch.float32, device=self.device)
        self.S_exc0[:, 0].index_add_(0, pe.post_idx, w0 * (pe.sign > 0.0).to(torch.float32))
        self._has_exc0 = self.S_exc0 > 0.0
        self.mask_norm = torch.tensor(active_mask if active_mask is not None else [True] * self.B, dtype=torch.bool, device=self.device).view(1, self.B)

    @torch.no_grad()
    def apply(self, step_num: int) -> None:
        if step_num % self.interval_steps != 0 or self.pe.n_edges == 0:
            return
        w_abs = self.pe.weights.abs()
        S_exc = torch.zeros((self.n_neurons, self.B), dtype=torch.float32, device=self.device)
        S_exc.index_add_(0, self.pe.post_idx, w_abs * self._is_exc.to(torch.float32))
        ones_n = torch.ones_like(S_exc)
        ratio = torch.where(self._has_exc0 & (S_exc > 1e-12), self.S_exc0 / (S_exc + 1e-6), ones_n)
        fac = (1.0 - self.alpha) + self.alpha * ratio.clamp(0.5, 2.0)
        fac = torch.where(self.mask_norm, fac, ones_n)
        edge_fac = torch.where(self._is_exc, fac.index_select(0, self.pe.post_idx), torch.ones_like(w_abs))
        self.pe.weights.mul_(edge_fac)
        self.pe.weights.copy_(torch.clamp(self.pe.weights * self._sign_col, min=0.0) * self._sign_col)


@dataclass
class MBPlasticityParams:
    dt: float = 0.1
    tau_e: float = 80.0
    tau_dan: float = 100.0
    dan_norm_hz: float = 150.0
    eta: float = 4.5e-2
    beta_rec: float = 0.6
    bound_mult: float = 2.5
    w_syn: float = 0.275
    reinf_active_thresh: float = 0.05
    tau_fast: float = 150.0
    tau_pred: float = 600.0
    r_eps: float = 2.0
    pe_thresh: float = 0.55
    k_pe: float = 10.0
    d_pam_base: float = 0.0
    d_ppl1_base: float = 0.0
    tau_dan_slow: float = 600.0
    dan_burst_thresh: float = 0.10
    local_mbon_r_half: float = 6.0


class MBKeyedPlasticity:
    def __init__(self, pe: PlasticEdgeSet, n_neurons: int, pam_dan_idx: list[int], ppl1_dan_idx: list[int],
                 mbon_pam_dom_idx: list[int], mbon_ppl1_dom_idx: list[int], lane_policies: list[str],
                 params: MBPlasticityParams | None = None, custom_mask_pam: torch.Tensor | None = None,
                 custom_mask_ppl1: torch.Tensor | None = None) -> None:
        self.edges = pe; self.n_neurons = int(n_neurons); self.B = pe.batch_size; self.device = pe.weights.device
        self.params = params or MBPlasticityParams(); p = self.params; B = self.B; E = pe.n_edges
        self.pam_dan_t = torch.tensor(pam_dan_idx, dtype=torch.int64, device=self.device)
        self.ppl1_dan_t = torch.tensor(ppl1_dan_idx, dtype=torch.int64, device=self.device)
        self.mbon_pam_dom_t = torch.tensor(mbon_pam_dom_idx, dtype=torch.int64, device=self.device)
        self.mbon_ppl1_dom_t = torch.tensor(mbon_ppl1_dom_idx, dtype=torch.int64, device=self.device)

        pam_n = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device); pam_n[self.mbon_pam_dom_t] = 1.0
        ppl1_n = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device); ppl1_n[self.mbon_ppl1_dom_t] = 1.0
        self._is_pam_node = (pam_n > 0.5).view(self.n_neurons, 1)
        self._is_keyed_mbon_node = ((pam_n > 0.5) | (ppl1_n > 0.5)).view(self.n_neurons, 1)
        e_pam = pam_n.index_select(0, pe.post_idx); e_ppl1 = ppl1_n.index_select(0, pe.post_idx)
        self.mask_pam = custom_mask_pam if custom_mask_pam is not None else e_pam.unsqueeze(1).expand(E, B).clone().contiguous()
        self.mask_ppl1 = custom_mask_ppl1 if custom_mask_ppl1 is not None else e_ppl1.unsqueeze(1).expand(E, B).clone().contiguous()

        self.etas = torch.tensor([0.0 if pol == "frozen" else p.eta for pol in lane_policies], dtype=torch.float32, device=self.device).view(1, B)
        self.beta_rec = torch.tensor([0.0 if pol == "frozen" else p.beta_rec for pol in lane_policies], dtype=torch.float32, device=self.device).view(1, B)
        self.use_local_pe = torch.tensor([pol in ("keyed_local_pe", "keyed_valence_pe", "keyed_local_mbon_pe") for pol in lane_policies], dtype=torch.bool, device=self.device).view(1, B)
        self.use_val_pe = torch.tensor([pol == "keyed_valence_pe" for pol in lane_policies], dtype=torch.bool, device=self.device).view(1, B)
        self.use_local_mbon_pe = torch.tensor([pol == "keyed_local_mbon_pe" for pol in lane_policies], dtype=torch.bool, device=self.device).view(1, B)
        self._sign_col = pe.sign.unsqueeze(1)
        self._w_max = (p.bound_mult * torch.clamp(pe.w_init.abs(), min=p.w_syn)).unsqueeze(1).contiguous()
        self._w_init_norm = torch.linalg.vector_norm(pe.w_init).clamp(min=1e-12)
        self._de = math.exp(-p.dt / p.tau_e); self._dd = math.exp(-p.dt / p.tau_dan); self._ad = 1000.0 / p.tau_dan
        self._dds = math.exp(-p.dt / p.tau_dan_slow)
        self.pe = SplitPEGate(self.n_neurons, B, GateParams(p.dt, p.tau_fast, p.tau_pred, p.r_eps, p.pe_thresh, p.k_pe), self.device)
        self.d_pam_base = float(p.d_pam_base); self.d_ppl1_base = float(p.d_ppl1_base)
        self.reset_traces()

    @torch.no_grad()
    def set_dan_baselines(self, dp: float, dl: float) -> None:
        self.d_pam_base = float(min(max(dp, 0.0), 0.90)); self.d_ppl1_base = float(min(max(dl, 0.0), 0.90))

    @torch.no_grad()
    def reset_traces(self) -> None:
        B = self.B
        self.e_kc = torch.zeros((self.n_neurons, B), dtype=torch.float32, device=self.device)
        self.r_pam_dan = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.r_ppl1_dan = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.d_pam_slow = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.d_ppl1_slow = torch.zeros(B, dtype=torch.float32, device=self.device)
        self.pe.r_fast.zero_(); self.pe.r_pred.zero_()

    @torch.no_grad()
    def update(self, spikes_nb: torch.Tensor):
        p = self.params; B = self.B; sf = spikes_nb.to(torch.float32)
        self.e_kc.mul_(self._de).add_(sf)
        self.r_pam_dan.mul_(self._dd).add_(sf.index_select(0, self.pam_dan_t).mean(dim=0), alpha=self._ad)
        self.r_ppl1_dan.mul_(self._dd).add_(sf.index_select(0, self.ppl1_dan_t).mean(dim=0), alpha=self._ad)
        dpr = (self.r_pam_dan / p.dan_norm_hz).clamp(0.0, 1.0)
        dlr = (self.r_ppl1_dan / p.dan_norm_hz).clamp(0.0, 1.0)
        dp = ((dpr - self.d_pam_base) / max(1.0 - self.d_pam_base, 0.1)).clamp(0.0, 1.0)
        dl = ((dlr - self.d_ppl1_base) / max(1.0 - self.d_ppl1_base, 0.1)).clamp(0.0, 1.0)
        self.d_pam_slow.mul_(self._dds).add_(dp, alpha=1.0 - self._dds)
        self.d_ppl1_slow.mul_(self._dds).add_(dl, alpha=1.0 - self._dds)

        g_loc = self.pe.step(spikes_nb)
        g_eff = torch.where(self.use_local_pe, g_loc, torch.ones_like(g_loc))

        if bool(self.use_val_pe.any().item()):
            rp = self.pe.r_fast.index_select(0, self.mbon_pam_dom_t).mean(dim=0)
            rl = self.pe.r_fast.index_select(0, self.mbon_ppl1_dom_t).mean(dim=0)
            vl = (rl - rp) / (rl + rp + 1.0)
            ts = torch.where(dp >= dl, torch.ones_like(vl), -torch.ones_like(vl))
            gv = torch.sigmoid(p.k_pe * ((ts - torch.tanh(2.0 * vl)).abs() - p.pe_thresh))
            gv = torch.where((dp + dl) > p.reinf_active_thresh, gv, torch.zeros_like(gv))
            g_eff = torch.where(self.use_val_pe, torch.maximum(g_loc, gv.view(1, B)), g_eff)

        if bool(self.use_local_mbon_pe.any().item()):
            dpb = (dp - 0.8 * self.d_pam_slow).clamp(min=0.0)
            dlb = (dl - 0.8 * self.d_ppl1_slow).clamp(min=0.0)
            active_b = self._is_keyed_mbon_node & ((dpb > p.dan_burst_thresh) | (dlb > p.dan_burst_thresh)).view(1, B)
            pam_dom_b = (dpb >= dlb).view(1, B)
            a_nb = self.pe.r_fast / (self.pe.r_fast + p.local_mbon_r_half)
            mis = torch.where(self._is_pam_node, torch.where(pam_dom_b, 2.0 * a_nb, 2.0 * (1.0 - a_nb)),
                              torch.where(pam_dom_b, 2.0 * (1.0 - a_nb), 2.0 * a_nb))
            gm = torch.where(active_b, torch.sigmoid(p.k_pe * (mis - p.pe_thresh)), torch.zeros_like(g_loc))
            g_eff = torch.where(self.use_local_mbon_pe, torch.maximum(g_loc, gm), g_eff)

        g_mbon = torch.cat([g_eff.index_select(0, self.mbon_pam_dom_t), g_eff.index_select(0, self.mbon_ppl1_dom_t)], dim=0).mean(dim=0)
        if bool(((dp + dl) > 1e-6).any().item()):
            ee = self.e_kc.index_select(0, self.edges.pre_idx)
            ge = g_eff.index_select(0, self.edges.post_idx)
            wa = self.edges.weights.abs(); wr = (wa / self._w_max).clamp(0.0, 1.0)
            dpv, dlv = dp.view(1, B), dl.view(1, B)
            ltd = dpv * self.mask_pam + dlv * self.mask_ppl1
            rec = dlv * self.mask_pam + dpv * self.mask_ppl1
            dm = (-ltd * wr + self.beta_rec * rec * (1.0 - wr)) * ee
            new_mag = torch.clamp(wa + (self.etas * p.dt * ge) * dm, min=0.0)
            self.edges.weights.copy_(new_mag * self._sign_col)
        return g_mbon, dp, dl, dpr, dlr

    @torch.no_grad()
    def stats(self) -> dict[str, Any]:
        w = self.edges.weights; w0 = self.edges.w_init.unsqueeze(1)
        rel = torch.linalg.vector_norm(w - w0, dim=0) / self._w_init_norm
        return {
            "rel_l2_drift": [float(x) for x in rel.cpu().tolist()],
            "max_abs_w": [float(x) for x in w.abs().amax(dim=0).cpu().tolist()],
        }


@dataclass
class ArenaParams:
    radius_mm: float = 100.0
    wall_pad_mm: float = 4.0
    plume0_xy: tuple[float, float] = (-45.0, 0.0)
    plume1_xy: tuple[float, float] = (45.0, 0.0)
    sigma_mm: float = 28.0
    core_radius_mm: float = 26.0
    ant_span_mm: float = 10.0
    ant_angle_deg: float = 45.0
    exploratory_sigma_rad_sqrt_s: float = 0.35
    max_omega_rad_s: float = 6.0


class OdorPlumeArena:
    def __init__(self, batch_size: int, params: ArenaParams, device: torch.device = DEVICE, seed: int = 42, single_plume: bool = False) -> None:
        self.B = int(batch_size); self.p = params; self.device = device; self.single = bool(single_plume)
        self.rng = torch.Generator(device=device).manual_seed(int(seed))
        self._max_r = params.radius_mm - params.wall_pad_mm
        self._ant_rad = math.radians(params.ant_angle_deg)
        self._inv2s2 = 1.0 / (2.0 * params.sigma_mm ** 2)
        self._p0x, self._p0y = params.plume0_xy; self._p1x, self._p1y = params.plume1_xy
        self.x = torch.zeros(self.B, device=device); self.y = torch.zeros(self.B, device=device); self.theta = torch.zeros(self.B, device=device)
        self.tx: list[np.ndarray] = []; self.ty: list[np.ndarray] = []; self.tc0: list[np.ndarray] = []; self.tc1: list[np.ndarray] = []

    @torch.no_grad()
    def reset(self, ix: float = 0.0, iy: float = 0.0, init_theta: torch.Tensor | None = None, seed: int | None = None) -> None:
        if seed is not None: self.rng.manual_seed(int(seed))
        self.x.fill_(float(ix)); self.y.fill_(float(iy))
        self.theta.copy_(torch.rand(self.B, generator=self.rng, device=self.device) * (2.0 * math.pi) - math.pi if init_theta is None else init_theta.to(self.device))
        self.tx.clear(); self.ty.clear(); self.tc0.clear(); self.tc1.clear()

    @torch.no_grad()
    def sample_antennae(self):
        p = self.p; al = self.theta + self._ant_rad; ar = self.theta - self._ant_rad
        xl, yl = self.x + p.ant_span_mm * torch.cos(al), self.y + p.ant_span_mm * torch.sin(al)
        xr, yr = self.x + p.ant_span_mm * torch.cos(ar), self.y + p.ant_span_mm * torch.sin(ar)
        c1L = torch.exp(-((xl - self._p1x).square() + (yl - self._p1y).square()) * self._inv2s2)
        c1R = torch.exp(-((xr - self._p1x).square() + (yr - self._p1y).square()) * self._inv2s2)
        in1 = torch.sqrt((self.x - self._p1x).square() + (self.y - self._p1y).square()) <= p.core_radius_mm
        if self.single:
            return torch.zeros_like(c1L), torch.zeros_like(c1R), c1L, c1R, torch.zeros_like(in1), in1
        c0L = torch.exp(-((xl - self._p0x).square() + (yl - self._p0y).square()) * self._inv2s2)
        c0R = torch.exp(-((xr - self._p0x).square() + (yr - self._p0y).square()) * self._inv2s2)
        in0 = torch.sqrt((self.x - self._p0x).square() + (self.y - self._p0y).square()) <= p.core_radius_mm
        return c0L, c0R, c1L, c1R, in0, in1

    @torch.no_grad()
    def step(self, omega: torch.Tensor, speed: torch.Tensor, dt_s: float, noise_override: torch.Tensor | None = None) -> None:
        p = self.p; om = omega.clamp(-p.max_omega_rad_s, p.max_omega_rad_s)
        dn = torch.randn(self.B, generator=self.rng, device=self.device) * (p.exploratory_sigma_rad_sqrt_s * math.sqrt(dt_s)) if noise_override is None else noise_override
        self.theta = self.theta + om * dt_s + dn
        self.x = self.x + speed * dt_s * torch.cos(self.theta)
        self.y = self.y + speed * dt_s * torch.sin(self.theta)
        r = torch.sqrt(self.x.square() + self.y.square()); hit = r > self._max_r
        if bool(hit.any().item()):
            nx, ny = self.x / r.clamp(min=1e-6), self.y / r.clamp(min=1e-6)
            vx, vy = torch.cos(self.theta), torch.sin(self.theta); dot = vx * nx + vy * ny
            outward = hit & (dot > 0.0)
            self.theta = torch.where(outward, torch.atan2(vy - 2.0 * dot * ny, vx - 2.0 * dot * nx), self.theta)
            self.x = torch.where(hit, nx * self._max_r, self.x); self.y = torch.where(hit, ny * self._max_r, self.y)

    @torch.no_grad()
    def record(self, in0: torch.Tensor, in1: torch.Tensor) -> None:
        self.tx.append(self.x.cpu().numpy().copy()); self.ty.append(self.y.cpu().numpy().copy())
        self.tc0.append(in0.cpu().numpy().copy()); self.tc1.append(in1.cpu().numpy().copy())

    def summarize(self) -> dict[str, Any]:
        tx = np.stack(self.tx, axis=0); ty = np.stack(self.ty, axis=0)
        tc0 = np.stack(self.tc0, axis=0).astype(np.float64); tc1 = np.stack(self.tc1, axis=0).astype(np.float64)
        d0 = np.sqrt((tx - self._p0x) ** 2 + (ty - self._p0y) ** 2)
        d1 = np.sqrt((tx - self._p1x) ** 2 + (ty - self._p1y) ** 2)
        return {"x": tx, "y": ty, "frac_core0": tc0.mean(0).tolist(), "frac_core1": tc1.mean(0).tolist(),
                "mean_dist0": d0.mean(0).tolist(), "mean_dist1": d1.mean(0).tolist()}


# --- Shared Statistics & MBON Partition Helpers ---
def _mbon_lock_partition(mbon_idx: list[int], pam_set: set[int], ppl1_set: set[int], pre: np.ndarray, post: np.ndarray, cnt: np.ndarray, dom_thresh: float = 0.70):
    m_set = set(mbon_idx)
    in_pam = {m: 0.0 for m in mbon_idx}; in_ppl1 = {m: 0.0 for m in mbon_idx}
    m_post = np.isin(post, np.array(mbon_idx, dtype=np.int32))
    p_arr, q_arr, w_arr = pre[m_post], post[m_post], np.abs(cnt[m_post])
    is_pam = np.isin(p_arr, np.array(sorted(pam_set), dtype=np.int32))
    is_ppl1 = np.isin(p_arr, np.array(sorted(ppl1_set), dtype=np.int32))
    for i in np.where(is_pam)[0]: in_pam[int(q_arr[i])] += float(w_arr[i])
    for i in np.where(is_ppl1)[0]: in_ppl1[int(q_arr[i])] += float(w_arr[i])
    pam_d, ppl1_d, bal = [], [], []
    for m in sorted(mbon_idx):
        sp_, sl_ = in_pam[m], in_ppl1[m]; tot = sp_ + sl_
        if tot == 0.0: continue
        if sp_ / tot >= dom_thresh: pam_d.append(m)
        elif sl_ / tot >= dom_thresh: ppl1_d.append(m)
        else: bal.append(m)
    return pam_d, ppl1_d, bal


def _top_pam_dans(pam_idx: list[int], kc_idx: list[int], mbon_idx: list[int], pre: np.ndarray, post: np.ndarray, cnt: np.ndarray, k: int = 40) -> list[int]:
    p_set = np.array(pam_idx, dtype=np.int32)
    t_set = np.array(sorted(set(kc_idx) | set(mbon_idx)), dtype=np.int32)
    m = np.isin(pre, p_set) & np.isin(post, t_set)
    df = pd.DataFrame({"pre": pre[m], "w": np.abs(cnt[m])})
    top = [int(i) for i in df.groupby("pre")["w"].sum().sort_values(ascending=False).index[:k].tolist()]
    for i in sorted(pam_idx):
        if len(top) >= k: break
        if i not in top: top.append(i)
    return top[:k]


def welch_d(a: list[float], b: list[float]) -> dict[str, float]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ma, mb = float(aa.mean()), float(bb.mean())
    va = float(aa.var(ddof=1)) if aa.size > 1 else 0.0
    vb = float(bb.var(ddof=1)) if bb.size > 1 else 0.0
    psd = math.sqrt(max(0.5 * (va + vb), 0.0)); diff = ma - mb
    d = 0.0 if psd < 1e-12 and abs(diff) < 1e-12 else (diff / psd if psd >= 1e-12 else float(np.sign(diff) * 1e9))
    if va < 1e-24 and vb < 1e-24:
        p = 1.0 if abs(diff) < 1e-12 else 0.0
    else:
        p = float(sp_stats.ttest_ind(aa, bb, equal_var=False).pvalue)
    return {"a_mean": ma, "a_sd": math.sqrt(va), "b_mean": mb, "b_sd": math.sqrt(vb), "diff": diff, "p": p, "d": d}


def _stat_dict(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "c0": float(a[0::2].mean()), "c1": float(a[1::2].mean()), "min": float(a.min()), "max": float(a.max())}


# --- Loader 1: Verified FlyWire v783 (with exact repair_al_nt_signs) ---
def load_flywire_v783(fw_dir: Path, w_syn: float = 0.275, device: torch.device = DEVICE) -> ConnectomeBundle:
    df_comp = pd.read_csv(fw_dir / "Completeness_783.csv", index_col=0)
    df_con = pd.read_parquet(fw_dir / "Connectivity_783.parquet")
    tsv = pd.read_csv(fw_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
                      usecols=["root_id", "cell_class", "cell_type", "hemibrain_type", "side", "top_nt"], low_memory=False)
    ids = df_comp.index.astype(str).tolist(); id_to_idx = {r: i for i, r in enumerate(ids)}
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_ht = dict(zip(tsv["root_id"].astype(str), tsv["hemibrain_type"].fillna("").astype(str)))
    id_to_cc = dict(zip(tsv["root_id"].astype(str), tsv["cell_class"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    n = len(ids)
    pre_r = df_con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    node_nt = np.array([id_to_nt.get(r, "") for r in ids], dtype=object)
    node_cc = np.array([id_to_cc.get(r, "") for r in ids], dtype=object)
    ent, ecc = node_nt[pre_r], node_cc[pre_r]
    mag, sgn = np.abs(cnt_r), np.sign(cnt_r)
    m_flip = ((ent == "gaba") | (ent == "glutamate")) & (sgn > 0)
    m_mute = (ecc == "ALLN") & np.isin(ent, ["serotonin", "dopamine", "octopamine"])
    sgn[m_flip] = -1.0; sgn[m_mute] = 0.0
    cnt_fix = mag * sgn
    nz = cnt_fix != 0.0
    pre_r, post_r, cnt_r = pre_r[nz], post_r[nz], cnt_fix[nz]

    # Classify MB populations from TSV
    kc_idx, mbon_idx, pam_idx, ppl1_idx, apl_l, apl_r = [], [], [], [], -1, -1
    for i, r in enumerate(ids):
        cc, ct, ht, sd = id_to_cc.get(r, ""), id_to_ct.get(r, ""), id_to_ht.get(r, ""), id_to_side.get(r, "")
        if cc == "Kenyon_Cell": kc_idx.append(i)
        elif cc == "MBON": mbon_idx.append(i)
        elif ct == "APL" or ht == "APL":
            if sd == "left": apl_l = i
            elif sd == "right": apl_r = i
        elif cc == "DAN" or "PAM" in ct or "PAM" in ht or "PPL1" in ct or "PPL1" in ht:
            if ct.startswith("PAM") or ht.startswith("PAM"): pam_idx.append(i)
            elif ct.startswith("PPL1") or ht.startswith("PPL1"): ppl1_idx.append(i)
    assert apl_l >= 0 and apl_r >= 0 and len(kc_idx) > 4000 and len(mbon_idx) > 80

    # Zero APL spiking outgoing edges for graded feedback
    keep = ~np.isin(pre_r, np.array([apl_l, apl_r], dtype=np.int32))
    mat = sp.coo_matrix((cnt_r[keep], (post_r[keep], pre_r[keep])), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates(); mat.sort_indices(); mat.eliminate_zeros()
    coo = mat.tocoo()
    mat_w = mat.copy(); mat_w.data = (mat_w.data * float(w_syn)).astype(np.float32)
    W_csr = _scipy_csr_to_torch_csr(mat_w, device)

    pam_d, ppl1_d, bal = _mbon_lock_partition(mbon_idx, set(pam_idx), set(ppl1_idx), pre_r, post_r, cnt_r, 0.70)
    pam_top40 = _top_pam_dans(pam_idx, kc_idx, mbon_idx, pre_r, post_r, cnt_r, 40)

    # Rank ALPN -> KC afferents
    kc_arr = np.array(kc_idx, dtype=np.int32)
    alpn_cand = [i for i, r in enumerate(ids) if id_to_cc.get(r, "") == "ALPN"]
    m_ak = np.isin(pre_r, np.array(alpn_cand, dtype=np.int32)) & np.isin(post_r, kc_arr) & (cnt_r > 0)
    agg = pd.DataFrame({"pre": pre_r[m_ak], "w": cnt_r[m_ak]}).groupby("pre")["w"].sum().sort_values(ascending=False)
    alpn_ranked = [int(i) for i in agg.index.tolist()]
    glom_map: dict[str, list[int]] = {}
    for i in alpn_ranked:
        ct = id_to_ct.get(ids[i], "")
        glom_map.setdefault(ct.split("_")[0] if "_" in ct else ct, []).append(i)

    sugar_idx = [id_to_idx[str(r)] for r in SUGAR_GRN_R_RIDS if str(r) in id_to_idx]
    bitter_idx = [id_to_idx[str(r)] for r in BITTER_GRN_RIDS if str(r) in id_to_idx]
    mn9_idx = [id_to_idx[str(r)] for r in MN9_LEFT_RIDS if str(r) in id_to_idx]
    meta = {"inh_flipped": int(m_flip.sum()), "alln_muted": int(m_mute.sum()), "apl_l": apl_l, "apl_r": apl_r}
    print(f"[FlyWire v783] N={n:,} | CSR={mat.nnz:,} | flip={meta['inh_flipped']:,} | mute={meta['alln_muted']:,} | "
          f"KC={len(kc_idx)} MBON={len(mbon_idx)} (PAM={len(pam_d)}/PPL1={len(ppl1_d)}/Bal={len(bal)}) | "
          f"PAM_DAN={len(pam_idx)} PPL1_DAN={len(ppl1_idx)} ALPN->KC={len(alpn_ranked)}")
    return ConnectomeBundle("flywire_v783", n, w_syn, W_csr, coo.row.astype(np.int32), coo.col.astype(np.int32),
                            coo.data.astype(np.float32), pre_r, post_r, cnt_r, ids, id_to_idx, id_to_ct, id_to_side,
                            kc_idx, mbon_idx, apl_l, apl_r, pam_idx, pam_top40, ppl1_idx, pam_d, ppl1_d, bal,
                            alpn_ranked, glom_map, sugar_idx, bitter_idx, mn9_idx, meta)


# --- Loader 2: Verified FlyEM MaleCNS v1.0 (Male Cross-Sex Replication) ---
def load_malecns_v1(mc_dir: Path, w_syn: float = 0.275, device: torch.device = DEVICE) -> ConnectomeBundle:
    ann = pd.read_feather(mc_dir / MC_ANN_FILE)
    nt_df = pd.read_feather(mc_dir / MC_NT_FILE)
    wt = pd.read_feather(mc_dir / MC_WT_FILE)

    # Restrict strictly to active traced neurons appearing in the traced-only connectome
    active_bodies = np.unique(np.concatenate([wt["body_pre"].to_numpy(np.int64), wt["body_post"].to_numpy(np.int64)]))
    active_bodies.sort()
    n = len(active_bodies)
    body_to_idx = {int(b): i for i, b in enumerate(active_bodies)}
    ids = [str(int(b)) for b in active_bodies]

    ann_sub = ann[ann["bodyId"].isin(active_bodies)].copy()
    id_to_ct = {}
    id_to_cc = {}
    id_to_side = {}
    id_to_fw = {}
    id_to_hb = {}
    for bid, t_v, fw_v, hb_v, cc_v, sd_v in zip(
        ann_sub["bodyId"], ann_sub["type"], ann_sub["flywireType"],
        ann_sub["hemibrainType"], ann_sub["class"], ann_sub["somaSide"],
    ):
        b = str(int(bid))
        t = "" if pd.isna(t_v) else str(t_v)
        fw = "" if pd.isna(fw_v) else str(fw_v)
        hb = "" if pd.isna(hb_v) else str(hb_v)
        cc = "" if pd.isna(cc_v) else str(cc_v)
        sd = "" if pd.isna(sd_v) else str(sd_v).lower()
        id_to_ct[b] = fw if fw else (t if t else hb)
        id_to_fw[b] = fw; id_to_hb[b] = hb; id_to_cc[b] = cc
        id_to_side[b] = "left" if sd.startswith("l") else ("right" if sd.startswith("r") else sd)

    # Presynaptic NT map (consensus_nt with predicted_nt fallback)
    nt_sub = nt_df[nt_df["body"].isin(active_bodies)][["body", "consensus_nt", "predicted_nt"]]
    body_nt = {}
    for row in nt_sub.itertuples(index=False):
        cn = "" if pd.isna(row.consensus_nt) else str(row.consensus_nt).lower().strip()
        pn = "" if pd.isna(row.predicted_nt) else str(row.predicted_nt).lower().strip()
        body_nt[str(int(row.body))] = cn if (cn and cn not in ("unclear", "none", "nan")) else pn

    node_nt = np.array([body_nt.get(b, "") for b in ids], dtype=object)
    node_cc = np.array([id_to_cc.get(b, "") for b in ids], dtype=object)
    pre_r = np.searchsorted(active_bodies, wt["body_pre"].to_numpy(np.int64)).astype(np.int32)
    post_r = np.searchsorted(active_bodies, wt["body_post"].to_numpy(np.int64)).astype(np.int32)
    raw_w = wt["weight"].to_numpy(np.float32)
    assert float(raw_w.min()) >= 0.0, "Expected unsigned weights in MaleCNS v1.0"

    ent, ecc = node_nt[pre_r], node_cc[pre_r]
    sgn = np.ones_like(raw_w)
    m_inh = (ent == "gaba") | (ent == "glutamate") | (ent == "histamine")
    m_mute = (ecc == "ALLN") & np.isin(ent, ["serotonin", "dopamine", "octopamine"])
    sgn[m_inh] = -1.0; sgn[m_mute] = 0.0
    cnt_r = raw_w * sgn
    nz = cnt_r != 0.0
    pre_r, post_r, cnt_r = pre_r[nz], post_r[nz], cnt_r[nz]
    del wt

    # Classify MaleCNS MB populations (matching Mac Job 3A verified counts)
    kc_idx, mbon_idx, pam_idx, ppl1_idx, apl_l, apl_r = [], [], [], [], -1, -1
    for i, b in enumerate(ids):
        cc, ct, fw, hb, sd = id_to_cc.get(b, ""), id_to_ct.get(b, ""), id_to_fw.get(b, ""), id_to_hb.get(b, ""), id_to_side.get(b, "")
        combo = f"{ct} {fw} {hb}"
        if cc == "Kenyon_Cell" or ct.startswith("KC"): kc_idx.append(i)
        elif cc == "MBON" or ct.startswith("MBON") or hb.startswith("MBON"): mbon_idx.append(i)
        elif b == "10977": apl_l = i
        elif b == "10540": apl_r = i
        elif ("APL" in combo.split()) and apl_l < 0 and sd == "left": apl_l = i
        elif ("APL" in combo.split()) and apl_r < 0 and sd == "right": apl_r = i
        elif ct.startswith("PAM") or fw.startswith("PAM") or hb.startswith("PAM"): pam_idx.append(i)
        elif ct.startswith("PPL1") or fw.startswith("PPL1") or hb.startswith("PPL1"): ppl1_idx.append(i)
    assert apl_l >= 0 and apl_r >= 0 and len(kc_idx) > 3500 and len(mbon_idx) > 85, (
        f"MaleCNS MB parse unexpected: KC={len(kc_idx)}, MBON={len(mbon_idx)}, APL={apl_l}/{apl_r}"
    )

    keep = ~np.isin(pre_r, np.array([apl_l, apl_r], dtype=np.int32))
    mat = sp.coo_matrix((cnt_r[keep], (post_r[keep], pre_r[keep])), shape=(n, n), dtype=np.float32).tocsr()
    mat.sum_duplicates(); mat.sort_indices(); mat.eliminate_zeros()
    coo = mat.tocoo()
    mat_w = mat.copy(); mat_w.data = (mat_w.data * float(w_syn)).astype(np.float32)
    W_csr = _scipy_csr_to_torch_csr(mat_w, device)

    pam_d, ppl1_d, bal = _mbon_lock_partition(mbon_idx, set(pam_idx), set(ppl1_idx), pre_r, post_r, cnt_r, 0.70)
    pam_top40 = _top_pam_dans(pam_idx, kc_idx, mbon_idx, pre_r, post_r, cnt_r, 40)

    kc_arr = np.array(kc_idx, dtype=np.int32)
    alpn_cand = [i for i, b in enumerate(ids) if id_to_cc.get(b, "") == "ALPN" or id_to_cc.get(b, "") == "olfactory_pn"]
    m_ak = np.isin(pre_r, np.array(alpn_cand, dtype=np.int32)) & np.isin(post_r, kc_arr) & (cnt_r > 0)
    agg = pd.DataFrame({"pre": pre_r[m_ak], "w": cnt_r[m_ak]}).groupby("pre")["w"].sum().sort_values(ascending=False)
    alpn_ranked = [int(i) for i in agg.index.tolist()]
    glom_map: dict[str, list[int]] = {}
    for i in alpn_ranked:
        b = ids[i]
        # Prefer flywireType for exact glomerulus label match (e.g., VA5_adPN -> VA5)
        raw_t = id_to_fw.get(b, "") or id_to_ct.get(b, "") or id_to_hb.get(b, "")
        g = raw_t.split("_")[0] if "_" in raw_t else raw_t
        glom_map.setdefault(g, []).append(i)

    # Sanity print KC->KC polarity
    kc_kc_m = np.isin(pre_r, kc_arr) & np.isin(post_r, kc_arr)
    kc_kc_neg = int((cnt_r[kc_kc_m] < 0).sum())
    meta = {"inh_flipped": int(m_inh.sum()), "alln_muted": int(m_mute.sum()), "apl_l": apl_l, "apl_r": apl_r,
            "kc_kc_edges": int(kc_kc_m.sum()), "kc_kc_neg": kc_kc_neg}
    print(f"[MaleCNS v1.0] N={n:,} | CSR={mat.nnz:,} | inh_flip={meta['inh_flipped']:,} | alln_mute={meta['alln_muted']:,} | "
          f"KC={len(kc_idx)} MBON={len(mbon_idx)} (PAM={len(pam_d)}/PPL1={len(ppl1_d)}/Bal={len(bal)}) | "
          f"PAM_DAN={len(pam_idx)} PPL1_DAN={len(ppl1_idx)} ALPN->KC={len(alpn_ranked)} | KC->KC neg={kc_kc_neg}")
    return ConnectomeBundle("malecns_v1", n, w_syn, W_csr, coo.row.astype(np.int32), coo.col.astype(np.int32),
                            coo.data.astype(np.float32), pre_r, post_r, cnt_r, ids, body_to_idx, id_to_ct, id_to_side,
                            kc_idx, mbon_idx, apl_l, apl_r, pam_idx, pam_top40, ppl1_idx, pam_d, ppl1_d, bal,
                            alpn_ranked, glom_map, [], [], [], meta)


@torch.no_grad()
def probe_odors_frozen(bundle: ConnectomeBundle, odor_dict: dict[str, list[int]], apl_gain: float = 0.002,
                       odor_hz: float = 150.0, dan_norm_hz: float = 150.0, probe_ms: float = 800.0, seed: int = 42):
    names = list(odor_dict.keys()); B = len(names)
    all_poi = sorted({i for v in odor_dict.values() for i in v})
    pos = {i: p for p, i in enumerate(all_poi)}
    rates = torch.zeros((len(all_poi), B), dtype=torch.float32, device=DEVICE)
    for b, nm in enumerate(names):
        for i in odor_dict[nm]: rates[pos[i], b] = odor_hz
    lif = LIFParams(w_syn=bundle.w_syn, t_delay=1.8)
    sim = LIFSimulator(bundle.n_neurons, B, bundle.W_csr, lif, device=DEVICE, seed=seed)
    apl = GradedAPLFeedback(bundle.n_neurons, B, bundle.apl_l, bundle.apl_r, bundle.kc_idx,
                            bundle.pre_raw, bundle.post_raw, bundle.cnt_raw, bundle.w_syn, apl_gain=apl_gain, device=DEVICE)
    pi, pp = sim.configure_poisson_inputs(all_poi, rates, True)
    kc_t = torch.tensor(bundle.kc_idx, dtype=torch.int64, device=DEVICE)
    pd_t = torch.tensor(bundle.pam_dom_idx, dtype=torch.int64, device=DEVICE)
    ld_t = torch.tensor(bundle.ppl1_dom_idx, dtype=torch.int64, device=DEVICE)
    pm_t = torch.tensor(bundle.pam_dan_top40, dtype=torch.int64, device=DEVICE)
    lm_t = torch.tensor(bundle.ppl1_dan_idx, dtype=torch.int64, device=DEVICE)
    ns = int(round(probe_ms / lif.dt)); ts = probe_ms / 1000.0
    kc_c = torch.zeros((len(bundle.kc_idx), B), device=DEVICE)
    cp = torch.zeros(B, device=DEVICE); cl = torch.zeros(B, device=DEVICE)
    cdp = torch.zeros(B, device=DEVICE); cdl = torch.zeros(B, device=DEVICE)
    for _ in range(ns):
        apl.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk); sf = spk.to(torch.float32)
        kc_c.add_(sf.index_select(0, kc_t))
        cp.add_(sf.index_select(0, pd_t).mean(0)); cl.add_(sf.index_select(0, ld_t).mean(0))
        cdp.add_(sf.index_select(0, pm_t).mean(0)); cdl.add_(sf.index_select(0, lm_t).mean(0))
    kc_hz = (kc_c / ts).cpu().numpy()
    active_sets = {nm: set(np.where(kc_hz[:, b] >= 2.0)[0].tolist()) for b, nm in enumerate(names)}
    per_cue = {}
    for b, nm in enumerate(names):
        rp, rl = float(cp[b].item() / ts), float(cl[b].item() / ts)
        dp_r, dl_r = float((cdp[b].item() / ts) / dan_norm_hz), float((cdl[b].item() / ts) / dan_norm_hz)
        per_cue[nm] = {"n_active_kc": len(active_sets[nm]), "r_pam_dom": rp, "r_ppl1_dom": rl,
                       "valence": (rl - rp) / (rl + rp + 1.0), "d_pam_raw": dp_r, "d_ppl1_raw": dl_r}
    jaccards = {}
    for i, a in enumerate(names):
        for b in names[i+1:]:
            sa, sb = active_sets[a], active_sets[b]
            jaccards[f"{a}__{b}"] = float(len(sa & sb) / max(len(sa | sb), 1))
    return per_cue, jaccards


@torch.no_grad()
def run_frozen_mbon_probe(sim: LIFSimulator, apl: GradedAPLFeedback, cues: dict[str, list[int]],
                          pd_t: torch.Tensor, ld_t: torch.Tensor, odor_hz: float, probe_ms: float, seed: int):
    B = sim.batch_size; ns = int(round(probe_ms / sim.params.dt)); ts = probe_ms / 1000.0
    out = {}
    for ci, (nm, idxs) in enumerate(cues.items()):
        sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed + 101 * ci)
        rates = torch.full((len(idxs), B), odor_hz, dtype=torch.float32, device=sim.device)
        pi, pp = sim.configure_poisson_inputs(idxs, rates, True)
        cp = torch.zeros(B, device=sim.device); cl = torch.zeros(B, device=sim.device)
        for _ in range(ns):
            apl.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk); sf = spk.to(torch.float32)
            cp.add_(sf.index_select(0, pd_t).mean(0)); cl.add_(sf.index_select(0, ld_t).mean(0))
        rp, rl = cp / ts, cl / ts
        out[nm] = ((rl - rp) / (rl + rp + 1.0)).cpu().tolist()
    return out


@torch.no_grad()
def run_mn9_reflex(sim: LIFSimulator, apl: GradedAPLFeedback, sugar_idx: list[int], bitter_idx: list[int],
                   mn9_idx: list[int], reflex_ms: float = 1000.0, seed: int = 999):
    B = sim.batch_size; ns = int(round(reflex_ms / sim.params.dt)); ts = reflex_ms / 1000.0
    mn9_t = torch.tensor(mn9_idx, dtype=torch.int64, device=sim.device)
    all_p = sorted(set(sugar_idx + bitter_idx)); pos = {i: p for p, i in enumerate(all_p)}
    def _one(bit: bool, soff: int):
        sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed + soff)
        r = torch.zeros((len(all_p), B), dtype=torch.float32, device=sim.device)
        for i in sugar_idx: r[pos[i], :] = 100.0
        if bit:
            for i in bitter_idx: r[pos[i], :] = 100.0
        pi, pp = sim.configure_poisson_inputs(all_p, r, True)
        c = torch.zeros(B, device=sim.device)
        for _ in range(ns):
            apl.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk)
            c.add_(spk.index_select(0, mn9_t).to(torch.float32).mean(0))
        return (c / ts).cpu().tolist()
    sh = _one(False, 1); sb = _one(True, 2)
    supp = [100.0 * (1.0 - b / max(s, 1e-6)) if s > 0 else 0.0 for s, b in zip(sh, sb)]
    return {"sugar_hz": sh, "sugar_bitter_hz": sb, "supp_pct": supp}


def _pair_score(probe, v_pre, c_pos, c_neg, B, rev=False):
    dp = [probe[c_pos][b] - v_pre[c_pos] for b in range(B)]
    dn = [probe[c_neg][b] - v_pre[c_neg] for b in range(B)]
    return [(-1.0 if rev else 1.0) * ((dn[b] - dp[b]) if (b % 2 == 1) else (dp[b] - dn[b])) for b in range(B)]


@torch.no_grad()
def run_mbon_stress_protocol(
    sim: LIFSimulator, apl: GradedAPLFeedback, mb_plast: MBKeyedPlasticity, homeo: SoftEINormBank,
    odor_d: list[int], odor_e: list[int], wash_odor_by_lane: list[list[int]], bg_alpn: list[int],
    v_pre: dict[str, float], probe_cues_map: dict[str, list[int]], d_pam_base: float, d_ppl1_base: float,
    n_cycles: int = 3, active_ms: float = 400.0, iti_ms: float = 500.0, wash_ms: float = 5000.0,
    probe_ms: float = 800.0, odor_hz: float = 150.0, dan_hz: float = 150.0, wash_alpn_hz: float = 5.0,
    n_rev_epochs: int = 3, seed: int = 42, label: str = "Stress",
):
    B = sim.batch_size; dt = sim.params.dt; dev = sim.device
    pam_t = mb_plast.mbon_pam_dom_t; ppl1_t = mb_plast.mbon_ppl1_dom_t
    all_wash = sorted({i for wl in wash_odor_by_lane for i in wl})
    all_poi = sorted(set(odor_d + odor_e + all_wash + bg_alpn + mb_plast.pam_dan_t.cpu().tolist() + mb_plast.ppl1_dan_t.cpu().tolist()))
    pos = {i: p for p, i in enumerate(all_poi)}
    pam_l = mb_plast.pam_dan_t.cpu().tolist(); ppl1_l = mb_plast.ppl1_dan_t.cpu().tolist()

    def _pack(ol: list[int], c0_r: str):
        r = torch.zeros((len(all_poi), B), dtype=torch.float32, device=dev)
        for i in ol: r[pos[i], :] = odor_hz
        c1_r = "ppl1" if c0_r == "pam" else "pam"
        for b in range(B):
            for i in (pam_l if (c1_r if b % 2 else c0_r) == "pam" else ppl1_l): r[pos[i], b] = dan_hz
        return sim.configure_poisson_inputs(all_poi, r, True)

    p_Dp = _pack(odor_d, "pam"); p_El = _pack(odor_e, "ppl1")
    p_Dl = _pack(odor_d, "ppl1"); p_Ep = _pack(odor_e, "pam")
    p_rest = sim.configure_poisson_inputs(all_poi, torch.zeros((len(all_poi), B), device=dev), True)
    wr = torch.zeros((len(all_poi), B), dtype=torch.float32, device=dev)
    for i in bg_alpn: wr[pos[i], :] = wash_alpn_hz
    for b in range(B):
        for i in wash_odor_by_lane[b]: wr[pos[i], b] = odor_hz
    p_wash = sim.configure_poisson_inputs(all_poi, wr, True)

    t0 = time.perf_counter()
    def _blk(trials, bname, bseed):
        sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sim.rng.manual_seed(bseed)
        na, ni = int(round(active_ms / dt)), int(round(iti_ms / dt)); sg = 0
        for pia, ppa in tqdm(trials, desc=f"{label} {bname}", leave=False):
            for pi, pp, ns in ((pia, ppa, na), (p_rest[0], p_rest[1], ni)):
                for _ in range(ns):
                    sg += 1; apl.inject_into_g(sim.g); spk = sim.step(pi, pp); apl.update(spk)
                    mb_plast.update(spk); homeo.apply(sg)
        assert bool(torch.isfinite(sim.plastic_edges.weights).all().item()), f"Non-finite weights after {bname}!"

    fwd = [p_Dp, p_El] * n_cycles; rev = [p_Dl, p_Ep] * n_cycles
    _blk(fwd, "B1_Acq", seed + 101)
    st1 = mb_plast.stats(); w_p1 = sim.plastic_edges.weights.clone()
    p1 = run_frozen_mbon_probe(sim, apl, probe_cues_map, pam_t, ppl1_t, odor_hz, probe_ms, seed + 1)

    # Un-baselined noisy wash (d_base = 0/0)
    sim.reset_state(); apl.reset(); mb_plast.reset_traces(); sim.rng.manual_seed(seed + 202)
    mb_plast.set_dan_baselines(0.0, 0.0)
    nw = int(round(wash_ms / dt)); g_sum = torch.zeros(B, device=dev); dpr_s = torch.zeros(B, device=dev); dlr_s = torch.zeros(B, device=dev)
    for sg in tqdm(range(1, nw + 1), desc=f"{label} B2_Wash", leave=False, mininterval=1.0):
        apl.inject_into_g(sim.g); spk = sim.step(p_wash[0], p_wash[1]); apl.update(spk)
        gm, _dp, _dl, dpr, dlr = mb_plast.update(spk); homeo.apply(sg)
        g_sum.add_(gm); dpr_s.add_(dpr); dlr_s.add_(dlr)
    mb_plast.set_dan_baselines(d_pam_base, d_ppl1_base)
    st2 = mb_plast.stats()
    b2_dl2 = (torch.linalg.vector_norm(sim.plastic_edges.weights - w_p1, dim=0) / mb_plast._w_init_norm).cpu().tolist()
    del w_p1
    p2 = run_frozen_mbon_probe(sim, apl, probe_cues_map, pam_t, ppl1_t, odor_hz, probe_ms, seed + 2)

    scores = {"p1": _pair_score(p1, v_pre, "odor_d", "odor_e", B, False),
              "p2": _pair_score(p2, v_pre, "odor_d", "odor_e", B, False)}
    drifts = {"p1": st1["rel_l2_drift"], "p2": st2["rel_l2_drift"]}
    maxws = {"p2": st2["max_abs_w"]}
    probes = {"p1": p1, "p2": p2}

    for ri in range(1, n_rev_epochs + 1):
        is_rev = (ri % 2 == 1)
        _blk(rev if is_rev else fwd, f"B{ri+2}_Rev{ri}", seed + 300 + ri * 17)
        st = mb_plast.stats(); pr = run_frozen_mbon_probe(sim, apl, probe_cues_map, pam_t, ppl1_t, odor_hz, probe_ms, seed + 2 + ri)
        pk = f"p{ri+2}"
        scores[pk] = _pair_score(pr, v_pre, "odor_d", "odor_e", B, is_rev)
        drifts[pk] = st["rel_l2_drift"]; maxws[pk] = st["max_abs_w"]; probes[pk] = pr

    return {
        "scores": scores, "drifts": drifts, "max_abs_w": maxws, "probes": probes,
        "b2_drift_delta": b2_dl2,
        "b2_mean_g_mbon": (g_sum / max(nw, 1)).cpu().tolist(),
        "b2_mean_d_pam_raw": (dpr_s / max(nw, 1)).cpu().tolist(),
        "b2_mean_d_ppl1_raw": (dlr_s / max(nw, 1)).cpu().tolist(),
        "wall_sec": float(time.perf_counter() - t0),
    }

print("[OK] Zero-backprop engine, FlyWire v783 loader, and MaleCNS v1.0 loader initialized.")
'''


CELL_3_SUITE1_MALECNS = r'''# === SUITE 1: TRUE CROSS-SEX / CROSS-FLY REPLICATION ON MaleCNS v1.0 (B=32, ZERO RETUNING) ===
print("=" * 96)
print("SUITE 1: MaleCNS v1.0 (MALE SECOND FLY, 164,587 NEURONS, 25.56M EDGES) — B=32 MILESTONE B REPLICATION")
print("=" * 96)

mc = load_malecns_v1(MC_DIR, w_syn=0.275, device=DEVICE)

def _glom_idxs(bundle: ConnectomeBundle, gloms: list[str]) -> list[int]:
    return sorted({i for g in gloms for i in bundle.glom_to_alpns.get(g, [])})

mc_d = _glom_idxs(mc, ODOR_GLOMS["odor_d"])
mc_e = _glom_idxs(mc, ODOR_GLOMS["odor_e"])
mc_f = _glom_idxs(mc, ODOR_GLOMS["odor_f"])
mc_bg = [i for i in mc.alpn_ranked if i not in set(mc_d + mc_e + mc_f)]
print(f"MaleCNS Odors: D={len(mc_d)} ALPNs | E={len(mc_e)} | F={len(mc_f)} | bg={len(mc_bg)}")
assert len(mc_d) >= 4 and len(mc_e) >= 4 and len(mc_f) >= 4, "Missing ALPNs for Odor D/E/F in MaleCNS!"

# Unsupervised anatomical FIB-SEM (MaleCNS) vs TEM (FlyWire v783) KC->MBON synapse density ratio
kc_m_s0 = np.zeros(mc.n_neurons, dtype=bool); kc_m_s0[mc.kc_idx] = True
mb_m_s0 = np.zeros(mc.n_neurons, dtype=bool); mb_m_s0[mc.mbon_idx] = True
_kcm_raw = kc_m_s0[mc.pre_raw] & mb_m_s0[mc.post_raw]
mean_syn_mc = float(np.abs(mc.cnt_raw[_kcm_raw]).sum() / max(int(_kcm_raw.sum()), 1))
V783_MEAN_KC_MBON_SYN = 4.123  # 256,719 syn / 62,261 edges in FlyWire v783
fibsem_to_tem_ratio = float(mean_syn_mc / V783_MEAN_KC_MBON_SYN)
w_syn_density_matched = round(0.275 * (V783_MEAN_KC_MBON_SYN / max(mean_syn_mc, 1e-6)), 4)
print(f"MaleCNS KC->MBON density: {mean_syn_mc:.3f} syn/edge vs v783 {V783_MEAN_KC_MBON_SYN:.3f} "
      f"(ratio={fibsem_to_tem_ratio:.2f}x) -> density-matched w_syn={w_syn_density_matched:.4f} mV")

def _rescale_mc_w_syn(new_w: float) -> None:
    if abs(new_w - mc.w_syn) < 1e-9:
        return
    ratio = float(new_w / mc.w_syn)
    mc.W_csr = torch.sparse_csr_tensor(
        mc.W_csr.crow_indices(), mc.W_csr.col_indices(), mc.W_csr.values() * ratio,
        size=mc.W_csr.size(), dtype=torch.float32, device=DEVICE, check_invariants=False,
    )
    mc.w_syn = float(new_w)

# Stage 0: test raw TEM (w_syn=0.275, apl_gain=0.002) FIRST honestly; only calibrate unsupervised scale if it fails
s0_candidates = [(0.275, 0.002)]
for ws in (w_syn_density_matched, 0.135, 0.175):
    for ag in (0.002, 0.004, 0.008):
        s0_candidates.append((ws, ag))
s0_log = []
chosen_w_syn_mc, chosen_apl_gain = None, None
v_pre_mc, d_pam_b_mc, d_ppl1_b_mc = None, 0.0, 0.0
for ws, ag in s0_candidates:
    _rescale_mc_w_syn(ws)
    pc, jj = probe_odors_frozen(mc, {"odor_d": mc_d, "odor_e": mc_e, "odor_f": mc_f}, apl_gain=ag, probe_ms=800.0)
    min_kc = min(v["n_active_kc"] for v in pc.values())
    max_j = max(jj.values())
    min_mbon = min(min(v["r_pam_dom"], v["r_ppl1_dom"]) for v in pc.values())
    ok = (min_kc >= 50) and (max_j <= 0.25) and (min_mbon >= 2.0)
    s0_log.append({"w_syn": ws, "apl_gain": ag, "per_cue": pc, "jaccards": jj, "ok": ok})
    print(f"  Stage 0 w_syn={ws:.4f} apl_gain={ag:.3f} | KC={[pc[k]['n_active_kc'] for k in ('odor_d','odor_e','odor_f')]} | "
          f"maxJ={max_j:.3f} | minMBON={min_mbon:.2f} Hz | ok={ok}")
    if ok:
        chosen_w_syn_mc, chosen_apl_gain = ws, ag
        v_pre_mc = {k: v["valence"] for k, v in pc.items()}
        d_pam_b_mc = float(min(0.90, max(v["d_pam_raw"] for v in pc.values()) + 0.05))
        d_ppl1_b_mc = float(min(0.90, max(v["d_ppl1_raw"] for v in pc.values()) + 0.05))
        break

if chosen_apl_gain is None:
    # Honest diagnostic fallback: pick lowest maxJ with >=50 KC and mark G_M0 = False
    valid = [r for r in s0_log if min(v["n_active_kc"] for v in r["per_cue"].values()) >= 50]
    best = min(valid or s0_log, key=lambda r: max(r["jaccards"].values()))
    chosen_w_syn_mc, chosen_apl_gain = best["w_syn"], best["apl_gain"]
    _rescale_mc_w_syn(chosen_w_syn_mc)
    v_pre_mc = {k: v["valence"] for k, v in best["per_cue"].items()}
    d_pam_b_mc = float(min(0.90, max(v["d_pam_raw"] for v in best["per_cue"].values()) + 0.05))
    d_ppl1_b_mc = float(min(0.90, max(v["d_ppl1_raw"] for v in best["per_cue"].values()) + 0.05))
    g_m0 = False
    print(f"  [WARN] G_M0 FAIL — proceeding transparently with w_syn={chosen_w_syn_mc:.4f}, apl_gain={chosen_apl_gain:.3f}.")
else:
    g_m0 = True
    print(f"  [G_M0 PASS] Selected w_syn={chosen_w_syn_mc:.4f} mV, apl_gain={chosen_apl_gain:.3f} (ZERO plasticity retuning).")

# Split KC->MBON plastic edges (61,210 expected in MaleCNS v1.0)
B_MC = 32
pol_32 = [a for a in ARMS_4 for _ in range(8)]
kc_m = kc_m_s0
mb_m = mb_m_s0
pm_mc = kc_m[mc.csr_pre] & mb_m[mc.csr_post]
W_f_mc, pe_mc = split_connectome(mc, pm_mc, batch_size=B_MC, device=DEVICE)
split_err_mc = verify_split_equivalence(mc.W_csr, W_f_mc, pe_mc, mc.n_neurons, B_MC, DEVICE)
print(f"MaleCNS plastic KC->MBON edges: {int(pm_mc.sum()):,} | split_max_abs_diff = {split_err_mc:.3e} mV")
del mc.W_csr; torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(DEVICE)
sim_mc = LIFSimulator(mc.n_neurons, B_MC, W_f_mc, LIFParams(w_syn=chosen_w_syn_mc, t_delay=1.8), pe_mc, DEVICE, seed=42)
apl_mc = GradedAPLFeedback(mc.n_neurons, B_MC, mc.apl_l, mc.apl_r, mc.kc_idx, mc.pre_raw, mc.post_raw, mc.cnt_raw,
                           w_syn=chosen_w_syn_mc, apl_gain=chosen_apl_gain, device=DEVICE)
mb_p_mc = MBKeyedPlasticity(pe_mc, mc.n_neurons, mc.pam_dan_top40, mc.ppl1_dan_idx, mc.pam_dom_idx, mc.ppl1_dom_idx,
                            pol_32, MBPlasticityParams(w_syn=chosen_w_syn_mc, d_pam_base=d_pam_b_mc, d_ppl1_base=d_ppl1_b_mc))
hom_mc = SoftEINormBank(pe_mc, mc.n_neurons, alpha_norm=0.5)

res_mc = run_mbon_stress_protocol(
    sim_mc, apl_mc, mb_p_mc, hom_mc, mc_d, mc_e, [mc_f] * B_MC, mc_bg,
    v_pre_mc, {"odor_d": mc_d, "odor_e": mc_e, "odor_f": mc_f}, d_pam_b_mc, d_ppl1_b_mc,
    n_cycles=3, active_ms=400.0, iti_ms=500.0, wash_ms=5000.0, probe_ms=800.0, n_rev_epochs=3, seed=42, label="MaleCNS",
)
peak_vram_mc = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))

# Summarize 4 arms + Welch t-tests
mc_arm_sum = []
print(f"\nWall={res_mc['wall_sec']:.1f} s | Peak VRAM={peak_vram_mc:.1f} MB | d_base=({d_pam_b_mc:.4f}, {d_ppl1_b_mc:.4f})")
print(f"{'Arm (N=8 MaleCNS)':22s} | {'P1':>7s} {'P2':>7s} {'P3':>7s} {'P4':>7s} {'P5':>7s} | {'RevMean':>7s} | {'B2dL2':>7s} {'G_B2':>6s} | {'|dF|P2':>7s} {'MaxW':>5s}")
for ai, nm in enumerate(ARMS_4):
    sl = slice(ai * 8, (ai + 1) * 8)
    revm = [float(np.mean([res_mc["scores"][k][b] for k in ("p3", "p4", "p5")])) for b in range(ai * 8, (ai + 1) * 8)]
    df_p2 = [abs(res_mc["probes"]["p2"]["odor_f"][b] - v_pre_mc["odor_f"]) for b in range(ai * 8, (ai + 1) * 8)]
    r = {
        "arm": nm,
        **{k: _stat_dict(res_mc["scores"][k][sl]) for k in ("p1", "p2", "p3", "p4", "p5")},
        "rev_mean": _stat_dict(revm),
        "b2_drift_delta": _stat_dict(res_mc["b2_drift_delta"][sl]),
        "b2_mean_g_mbon": _stat_dict(res_mc["b2_mean_g_mbon"][sl]),
        "abs_dval_f_p2": _stat_dict(df_p2),
        "drift_p5": _stat_dict(res_mc["drifts"]["p5"][sl]),
        "max_abs_w_p5": _stat_dict(res_mc["max_abs_w"]["p5"][sl]),
        "raw_rev_mean": revm, "raw_b2_dl2": res_mc["b2_drift_delta"][sl],
    }
    mc_arm_sum.append(r)
    print(f"{nm:22s} | {r['p1']['mean']:+7.3f} {r['p2']['mean']:+7.3f} {r['p3']['mean']:+7.3f} {r['p4']['mean']:+7.3f} {r['p5']['mean']:+7.3f} | "
          f"{r['rev_mean']['mean']:+7.3f} | {r['b2_drift_delta']['mean']:7.4f} {r['b2_mean_g_mbon']['mean']:6.3f} | "
          f"{r['abs_dval_f_p2']['mean']:7.3f} {r['max_abs_w_p5']['max']:5.1f}")

lm, vl, lp, ng = mc_arm_sum[3], mc_arm_sum[2], mc_arm_sum[1], mc_arm_sum[0]
w_lm_vs_vl_b2 = welch_d(lm["raw_b2_dl2"], vl["raw_b2_dl2"])
w_lm_vs_ng_b2 = welch_d(lm["raw_b2_dl2"], ng["raw_b2_dl2"])
w_lm_vs_lp_rev = welch_d(lm["raw_rev_mean"], lp["raw_rev_mean"])
w_lm_vs_vl_rev = welch_d(lm["raw_rev_mean"], vl["raw_rev_mean"])

gates_mc = {
    "G_M0_stage0_separability": g_m0,
    "G_M1_acq_and_rev_ge_015": bool(lm["p1"]["mean"] >= 0.15 and lm["rev_mean"]["mean"] >= 0.15 and lm["max_abs_w_p5"]["max"] < 500.0),
    "G_M2_wash_beats_nogate": bool(w_lm_vs_ng_b2["p"] < 0.01 and lm["b2_drift_delta"]["mean"] < 0.5 * ng["b2_drift_delta"]["mean"]),
    "G_M3_escapes_rigidity_matches_global": bool(lm["rev_mean"]["mean"] > lp["rev_mean"]["mean"] + 0.02 and w_lm_vs_lp_rev["p"] < 0.05),
}
print("\nSuite 1 MaleCNS v1.0 Cross-Sex Gates:", gates_mc)
print(f"  local_mbon_pe vs global V_live: b2_dl2 p={w_lm_vs_vl_b2['p']:.3e} (d={w_lm_vs_vl_b2['d']:+.2f}) | RevMean p={w_lm_vs_vl_rev['p']:.3e}")
print(f"  local_mbon_pe vs local_pe     : RevMean p={w_lm_vs_lp_rev['p']:.3e} (d={w_lm_vs_lp_rev['d']:+.2f})")
print(f"  local_mbon_pe vs nogate       : b2_dl2 p={w_lm_vs_ng_b2['p']:.3e} (d={w_lm_vs_ng_b2['d']:+.2f})")

# Save JSON + Plot directly to Drive
s1_payload = {
    "suite": "suite1_malecns_v1", "timestamp": datetime.now().isoformat(timespec="seconds"),
    "gpu": gpu_name, "batch_size": B_MC, "n_neurons": mc.n_neurons, "n_plastic_edges": int(pm_mc.sum()),
    "chosen_w_syn": chosen_w_syn_mc, "fibsem_to_tem_syn_ratio": fibsem_to_tem_ratio,
    "mean_kc_mbon_syn_malecns": mean_syn_mc, "w_syn_density_matched": w_syn_density_matched,
    "chosen_apl_gain": chosen_apl_gain, "stage0_log": s0_log, "split_max_abs_diff_mV": split_err_mc,
    "wall_sec": res_mc["wall_sec"], "peak_vram_mb": peak_vram_mc,
    "d_base": {"pam": d_pam_b_mc, "ppl1": d_ppl1_b_mc}, "v_pre": v_pre_mc,
    "arms": mc_arm_sum, "welch": {"lm_vs_vl_b2": w_lm_vs_vl_b2, "lm_vs_ng_b2": w_lm_vs_ng_b2, "lm_vs_lp_rev": w_lm_vs_lp_rev, "lm_vs_vl_rev": w_lm_vs_vl_rev},
    "gates": gates_mc,
}
(OUT_DIR / "suite1_malecns_v1_metrics.json").write_text(json.dumps(s1_payload, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=140)
fig.suptitle(f"Suite 1 — MaleCNS v1.0 Cross-Sex Replication (Male Fly, B=32, w_syn={chosen_w_syn_mc:.4f}, apl_gain={chosen_apl_gain})", fontsize=12, fontweight="bold")
xs = np.arange(5)
for r in mc_arm_sum:
    m = np.array([r[k]["mean"] for k in ("p1","p2","p3","p4","p5")]); s = np.array([r[k]["sd"] for k in ("p1","p2","p3","p4","p5")])
    axes[0].plot(xs, m, marker="o", lw=2, color=cols[r["arm"]], label=r["arm"])
    axes[0].fill_between(xs, m - s, m + s, color=cols[r["arm"]], alpha=0.14)
axes[0].axhline(0.15, color="#111", ls="--", lw=0.9); axes[0].axhline(0.0, color="#111", ls=":", lw=0.8)
axes[0].set_xticks(xs); axes[0].set_xticklabels(["P1 Acq","P2 Wash","P3 Rev1","P4 Rev2","P5 Rev3"])
axes[0].set_ylabel("Contingency Score"); axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.3)
xx = np.arange(4)
axes[1].bar(xx - 0.18, [r["b2_drift_delta"]["mean"] for r in mc_arm_sum], 0.36, yerr=[r["b2_drift_delta"]["sd"] for r in mc_arm_sum], capsize=3, color="#f59e0b", label="B2 Wash Drift Delta")
axes[1].bar(xx + 0.18, [r["abs_dval_f_p2"]["mean"] for r in mc_arm_sum], 0.36, yerr=[r["abs_dval_f_p2"]["sd"] for r in mc_arm_sum], capsize=3, color="#7c3aed", label="|dVal_F| P2")
axes[1].set_xticks(xx); axes[1].set_xticklabels([a.replace("keyed_", "") for a in ARMS_4], fontsize=8)
axes[1].legend(fontsize=7.5); axes[1].grid(axis="y", alpha=0.3); axes[1].set_title("Un-Baselined 5 s Wash Protection (Male Fly)")
fig.tight_layout(); fig.savefig(OUT_DIR / "suite1_malecns_v1.png", bbox_inches="tight"); plt.close(fig)
print(f"[OK] Saved Suite 1 to {OUT_DIR}")

# Free MaleCNS GPU memory cleanly before loading FlyWire v783
del mc, W_f_mc, pe_mc, sim_mc, apl_mc, mb_p_mc, hom_mc
torch.cuda.empty_cache()
'''


CELL_4_SUITE2A_LADDER = r'''# === SUITE 2A: FlyWire v783 3-RUNG DISTRACTOR INTERFERENCE LADDER (B=96 H100 / B=48 <38GB) ===
print("=" * 96)
print(f"SUITE 2A: FlyWire v783 3-RUNG DISTRACTOR LADDER (B={3*4*B_LADDER_PER_ARM}, N={B_LADDER_PER_ARM}/arm/rung)")
print("=" * 96)

fw = load_flywire_v783(FW_DIR, w_syn=0.275, device=DEVICE)

def _fw_glom(gloms: list[str]) -> list[int]:
    return sorted({i for g in gloms for i in fw.glom_to_alpns.get(g, [])})

fw_d = _fw_glom(ODOR_GLOMS["odor_d"])
fw_e = _fw_glom(ODOR_GLOMS["odor_e"])
rung_defs = [
    ("rung1_odorF_lowJ", _fw_glom(ODOR_GLOMS["odor_f"])),
    ("rung2_hard_disjoint", _fw_glom(ODOR_GLOMS["hard_disjoint_v783"])),
    ("rung3_blended_2d2e", _fw_glom(ODOR_GLOMS["blended_2d2e"])),
]
fw_all_used = set(fw_d + fw_e)
for _, ridxs in rung_defs: fw_all_used |= set(ridxs)
fw_bg = [i for i in fw.alpn_ranked if i not in fw_all_used]

# Stage 0: measure live KC Jaccard of every distractor against Odor D & E
pc_s2, jj_s2 = probe_odors_frozen(fw, {"odor_d": fw_d, "odor_e": fw_e, **{k: v for k, v in rung_defs}}, apl_gain=0.002, probe_ms=800.0)
for nm in ("odor_d", "odor_e", "rung1_odorF_lowJ", "rung2_hard_disjoint", "rung3_blended_2d2e"):
    print(f"  {nm:20s}: active_KC={pc_s2[nm]['n_active_kc']:3d} | V={pc_s2[nm]['valence']:+.3f} | "
          f"J(D)={jj_s2.get(f'odor_d__{nm}', 1.0):.3f} | J(E)={jj_s2.get(f'odor_e__{nm}', 1.0):.3f}")
v_pre_fw = {k: v["valence"] for k, v in pc_s2.items()}
d_pam_b_fw = float(min(0.90, max(pc_s2[k]["d_pam_raw"] for k in ("odor_d", "odor_e", "rung1_odorF_lowJ")) + 0.05))
d_ppl1_b_fw = float(min(0.90, max(pc_s2[k]["d_ppl1_raw"] for k in ("odor_d", "odor_e", "rung1_odorF_lowJ")) + 0.05))

# Keep raw CSR copy on CPU for Suite 2B perturbations; split KC->MBON once
K_ARM = B_LADDER_PER_ARM
B_2A = 3 * 4 * K_ARM
kc_m = np.zeros(fw.n_neurons, dtype=bool); kc_m[fw.kc_idx] = True
mb_m = np.zeros(fw.n_neurons, dtype=bool); mb_m[fw.mbon_idx] = True
pm_fw = kc_m[fw.csr_pre] & mb_m[fw.csr_post]
W_f_fw, pe_2a = split_connectome(fw, pm_fw, batch_size=B_2A, device=DEVICE)
split_err_fw = verify_split_equivalence(fw.W_csr, W_f_fw, pe_2a, fw.n_neurons, B_2A, DEVICE)
print(f"FlyWire v783 plastic KC->MBON={int(pm_fw.sum()):,} | split_max_abs_diff={split_err_fw:.3e} mV")
del fw.W_csr; torch.cuda.empty_cache()

pol_2a = []
wash_by_lane = []
for rname, ridxs in rung_defs:
    for arm in ARMS_4:
        pol_2a.extend([arm] * K_ARM)
        wash_by_lane.extend([ridxs] * K_ARM)

torch.cuda.reset_peak_memory_stats(DEVICE)
sim_2a = LIFSimulator(fw.n_neurons, B_2A, W_f_fw, LIFParams(w_syn=0.275, t_delay=1.8), pe_2a, DEVICE, seed=42)
apl_2a = GradedAPLFeedback(fw.n_neurons, B_2A, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
                           w_syn=0.275, apl_gain=0.002, device=DEVICE)
mb_2a = MBKeyedPlasticity(pe_2a, fw.n_neurons, fw.pam_dan_top40, fw.ppl1_dan_idx, fw.pam_dom_idx, fw.ppl1_dom_idx,
                          pol_2a, MBPlasticityParams(d_pam_base=d_pam_b_fw, d_ppl1_base=d_ppl1_b_fw))
hom_2a = SoftEINormBank(pe_2a, fw.n_neurons, alpha_norm=0.5)

res_2a = run_mbon_stress_protocol(
    sim_2a, apl_2a, mb_2a, hom_2a, fw_d, fw_e, wash_by_lane, fw_bg,
    v_pre_fw, {"odor_d": fw_d, "odor_e": fw_e, **{k: v for k, v in rung_defs}},
    d_pam_b_fw, d_ppl1_b_fw, n_cycles=3, active_ms=400.0, iti_ms=500.0, wash_ms=5000.0,
    probe_ms=800.0, n_rev_epochs=3, seed=42, label="Suite2A",
)
peak_vram_2a = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
print(f"\nSuite 2A Wall={res_2a['wall_sec']:.1f} s | Peak VRAM={peak_vram_2a:.1f} MB ({peak_vram_2a/1024:.2f} GB)")

s2a_summary = {}
for ri, (rname, _) in enumerate(rung_defs):
    print(f"\n  --- {rname} (J_D={jj_s2[f'odor_d__{rname}']:.3f}, J_E={jj_s2[f'odor_e__{rname}']:.3f}) ---")
    print(f"  {'Arm':22s} | {'P1':>7s} {'P2':>7s} {'Ret%':>6s} {'RevM':>7s} | {'B2dL2':>7s} {'G_B2':>6s} | {'|dDist|':>7s}")
    rows = []
    for ai, nm in enumerate(ARMS_4):
        b0 = (ri * 4 + ai) * K_ARM; b1 = b0 + K_ARM
        p1v = res_2a["scores"]["p1"][b0:b1]; p2v = res_2a["scores"]["p2"][b0:b1]
        revm = [float(np.mean([res_2a["scores"][k][b] for k in ("p3","p4","p5")])) for b in range(b0, b1)]
        ddist = [abs(res_2a["probes"]["p2"][rname][b] - v_pre_fw[rname]) for b in range(b0, b1)]
        row = {
            "arm": nm, "p1": _stat_dict(p1v), "p2": _stat_dict(p2v), "rev_mean": _stat_dict(revm),
            "ret_ratio_mean": float(np.mean(p2v) / max(np.mean(p1v), 1e-6)),
            "b2_drift_delta": _stat_dict(res_2a["b2_drift_delta"][b0:b1]),
            "b2_mean_g_mbon": _stat_dict(res_2a["b2_mean_g_mbon"][b0:b1]),
            "abs_ddist_p2": _stat_dict(ddist),
            "raw_b2_dl2": res_2a["b2_drift_delta"][b0:b1], "raw_rev": revm, "raw_ddist": ddist,
        }
        rows.append(row)
        print(f"  {nm:22s} | {row['p1']['mean']:+7.3f} {row['p2']['mean']:+7.3f} {100*row['ret_ratio_mean']:5.1f}% "
              f"{row['rev_mean']['mean']:+7.3f} | {row['b2_drift_delta']['mean']:7.4f} {row['b2_mean_g_mbon']['mean']:6.3f} | {row['abs_ddist_p2']['mean']:7.3f}")
    s2a_summary[rname] = {
        "j_d": jj_s2[f"odor_d__{rname}"], "j_e": jj_s2[f"odor_e__{rname}"], "arms": rows,
        "lm_vs_vl_b2": welch_d(rows[3]["raw_b2_dl2"], rows[2]["raw_b2_dl2"]),
        "lm_vs_ng_b2": welch_d(rows[3]["raw_b2_dl2"], rows[0]["raw_b2_dl2"]),
        "lm_vs_vl_ddist": welch_d(rows[3]["raw_ddist"], rows[2]["raw_ddist"]),
    }

(OUT_DIR / "suite2a_distractor_ladder_v783.json").write_text(json.dumps({
    "suite": "suite2a_distractor_ladder_v783", "timestamp": datetime.now().isoformat(timespec="seconds"),
    "batch_size": B_2A, "n_per_arm_per_rung": K_ARM, "wall_sec": res_2a["wall_sec"], "peak_vram_mb": peak_vram_2a,
    "stage0_live_jaccards": jj_s2, "rungs": s2a_summary,
}, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
fig.suptitle(f"Suite 2A — FlyWire v783 3-Rung Distractor Interference Ladder (B={B_2A})", fontsize=12, fontweight="bold")
x = np.arange(3); w = 0.19
rkeys = [k for k, _ in rung_defs]
xlbls = [f"Rung 1\nOdor F\n(J~{s2a_summary[rkeys[0]]['j_d']:.2f})", f"Rung 2\nHard Disjoint\n(J~{s2a_summary[rkeys[1]]['j_d']:.2f})", f"Rung 3\nBlended 2D+2E\n(J~{s2a_summary[rkeys[2]]['j_d']:.2f})"]
for ai, nm in enumerate(ARMS_4):
    off = (ai - 1.5) * w
    axes[0].bar(x + off, [s2a_summary[rk]["arms"][ai]["b2_drift_delta"]["mean"] for rk in rkeys], w, color=cols[nm], label=nm)
    axes[1].bar(x + off, [s2a_summary[rk]["arms"][ai]["ret_ratio_mean"] * 100.0 for rk in rkeys], w, color=cols[nm], label=nm)
    axes[2].bar(x + off, [s2a_summary[rk]["arms"][ai]["abs_ddist_p2"]["mean"] for rk in rkeys], w, color=cols[nm], label=nm)
axes[0].set_title("B2 Un-Baselined Wash Drift Delta"); axes[0].set_ylabel("L2 Drift Delta")
axes[1].set_title("Retention Ratio After 5 s Wash (%)"); axes[1].axhline(70, color="#111", ls="--", lw=0.9)
axes[2].set_title("False Distractor Carving |dVal| P2"); axes[2].axhline(0.08, color="#dc2626", ls="--", lw=0.9)
for ax in axes: ax.set_xticks(x); ax.set_xticklabels(xlbls, fontsize=8); ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=7.0)
fig.tight_layout(); fig.savefig(OUT_DIR / "suite2a_distractor_ladder_v783.png", bbox_inches="tight"); plt.close(fig)
print(f"[OK] Saved Suite 2A to {OUT_DIR}")

del pe_2a, sim_2a, apl_2a, mb_2a, hom_2a, res_2a; torch.cuda.empty_cache()
'''


CELL_5_SUITE2B_ROBUST = r'''# === SUITE 2B: FlyWire v783 PERTURBED-CONNECTOME ROBUSTNESS (6 LEVELS x B=32 = 192 BRAINS) ===
print("=" * 96)
print("SUITE 2B: FlyWire v783 WHOLE-BRAIN PERTURBED-CONNECTOME ROBUSTNESS (192 PERTURBED BRAINS)")
print("=" * 96)

# Perturbation levels preserve exact Dale's-law signs on all 15M frozen edges + 62k plastic w_init
pert_levels = [
    ("intact_0pct",  "none",    0.0),
    ("jitter_10pct", "jitter",  0.10),
    ("jitter_20pct", "jitter",  0.20),
    ("jitter_30pct", "jitter",  0.30),
    ("dropout_10pct","dropout", 0.10),
    ("dropout_20pct","dropout", 0.20),
]

fmask_fw = ~pm_fw
base_f_vals = torch.from_numpy((fw.csr_counts[fmask_fw] * fw.w_syn).astype(np.float32)).to(DEVICE)
base_p_vals = torch.from_numpy((fw.csr_counts[pm_fw] * fw.w_syn).astype(np.float32)).to(DEVICE)
base_crow = W_f_fw.crow_indices().clone()
base_col = W_f_fw.col_indices().clone()
p_pre_t = torch.from_numpy(fw.csr_pre[pm_fw].astype(np.int64)).to(DEVICE)
p_post_t = torch.from_numpy(fw.csr_post[pm_fw].astype(np.int64)).to(DEVICE)

# Map CSR frozen non-zero order cleanly via scipy once
_mat_f_ref = sp.coo_matrix(
    (fw.csr_counts[fmask_fw] * fw.w_syn, (fw.csr_post[fmask_fw], fw.csr_pre[fmask_fw])),
    shape=(fw.n_neurons, fw.n_neurons), dtype=np.float32,
).tocsr()
_mat_f_ref.sum_duplicates(); _mat_f_ref.sort_indices(); _mat_f_ref.eliminate_zeros()
base_f_csr_vals = torch.from_numpy(_mat_f_ref.data.astype(np.float32)).to(DEVICE)
del _mat_f_ref

B_2B = 32  # 16 keyed_local_mbon_pe vs 16 keyed_bidir_nogate (8 C0 / 8 C1 each)
pol_2b = ["keyed_local_mbon_pe"] * 16 + ["keyed_bidir_nogate"] * 16
odor_f_fw = _fw_glom(ODOR_GLOMS["odor_f"])
s2b_rows = []
t0_2b = time.perf_counter()

for li, (lname, lkind, lamt) in enumerate(pert_levels):
    pg = torch.Generator(device=DEVICE).manual_seed(1000 + li * 77)
    if lkind == "none":
        fv = base_f_csr_vals.clone(); pv = base_p_vals.clone()
    elif lkind == "jitter":
        fv = base_f_csr_vals * (1.0 + lamt * torch.randn(base_f_csr_vals.shape, generator=pg, device=DEVICE)).clamp(min=0.05)
        pv = base_p_vals * (1.0 + lamt * torch.randn(base_p_vals.shape, generator=pg, device=DEVICE)).clamp(min=0.05)
    else:
        fv = base_f_csr_vals * (torch.rand(base_f_csr_vals.shape, generator=pg, device=DEVICE) >= lamt).to(torch.float32)
        pv = base_p_vals * (torch.rand(base_p_vals.shape, generator=pg, device=DEVICE) >= lamt).to(torch.float32)

    W_p = torch.sparse_csr_tensor(base_crow, base_col, fv, size=(fw.n_neurons, fw.n_neurons), dtype=torch.float32, device=DEVICE, check_invariants=False)
    pe_p = PlasticEdgeSet(p_pre_t, p_post_t, pv, B_2B)
    sim_p = LIFSimulator(fw.n_neurons, B_2B, W_p, LIFParams(w_syn=0.275, t_delay=1.8), pe_p, DEVICE, seed=42 + li)
    apl_p = GradedAPLFeedback(fw.n_neurons, B_2B, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
                              w_syn=0.275, apl_gain=0.002, device=DEVICE)
    # Measure perturbed frozen baseline valence for unbiased Acq/Rev scoring
    vp_raw = run_frozen_mbon_probe(sim_p, apl_p, {"odor_d": fw_d, "odor_e": fw_e, "odor_f": odor_f_fw},
                                   torch.tensor(fw.pam_dom_idx, device=DEVICE), torch.tensor(fw.ppl1_dom_idx, device=DEVICE),
                                   150.0, 600.0, 700 + li)
    vp_l = {k: float(np.mean(v)) for k, v in vp_raw.items()}
    mb_p = MBKeyedPlasticity(pe_p, fw.n_neurons, fw.pam_dan_top40, fw.ppl1_dan_idx, fw.pam_dom_idx, fw.ppl1_dom_idx,
                             pol_2b, MBPlasticityParams(d_pam_base=d_pam_b_fw, d_ppl1_base=d_ppl1_b_fw))
    hom_p = SoftEINormBank(pe_p, fw.n_neurons, alpha_norm=0.5)
    rp = run_mbon_stress_protocol(
        sim_p, apl_p, mb_p, hom_p, fw_d, fw_e, [odor_f_fw] * B_2B, fw_bg,
        vp_l, {"odor_d": fw_d, "odor_e": fw_e, "odor_f": odor_f_fw},
        d_pam_b_fw, d_ppl1_b_fw, n_cycles=3, active_ms=400.0, iti_ms=500.0, wash_ms=5000.0,
        probe_ms=600.0, n_rev_epochs=2, seed=42 + li, label=lname,
    )
    rfx = run_mn9_reflex(sim_p, apl_p, fw.sugar_idx, fw.bitter_idx, fw.mn9_idx, 1000.0, seed=900 + li)

    lm_rev = [0.5 * (rp["scores"]["p3"][b] + rp["scores"]["p4"][b]) for b in range(16)]
    ng_rev = [0.5 * (rp["scores"]["p3"][b] + rp["scores"]["p4"][b]) for b in range(16, 32)]
    w_b2 = welch_d(rp["b2_drift_delta"][:16], rp["b2_drift_delta"][16:])
    row = {
        "level": lname, "kind": lkind, "amount": lamt, "v_pre": vp_l,
        "local_mbon_pe": {
            "p1": _stat_dict(rp["scores"]["p1"][:16]), "p2": _stat_dict(rp["scores"]["p2"][:16]),
            "rev_mean": _stat_dict(lm_rev), "b2_drift_delta": _stat_dict(rp["b2_drift_delta"][:16]),
            "mn9_sugar_hz": _stat_dict(rfx["sugar_hz"][:16]), "supp_pct": _stat_dict(rfx["supp_pct"][:16]),
        },
        "nogate": {
            "p1": _stat_dict(rp["scores"]["p1"][16:]), "rev_mean": _stat_dict(ng_rev),
            "b2_drift_delta": _stat_dict(rp["b2_drift_delta"][16:]),
            "supp_pct": _stat_dict(rfx["supp_pct"][16:]),
        },
        "welch_b2_lm_vs_ng": w_b2,
        "wall_sec": rp["wall_sec"],
    }
    s2b_rows.append(row)
    print(f"  {lname:14s} | LM P1={row['local_mbon_pe']['p1']['mean']:+.3f} Rev={row['local_mbon_pe']['rev_mean']['mean']:+.3f} "
          f"B2dL2={row['local_mbon_pe']['b2_drift_delta']['mean']:.4f} (vs NG {row['nogate']['b2_drift_delta']['mean']:.4f}, p={w_b2['p']:.2e}) | "
          f"MN9={row['local_mbon_pe']['mn9_sugar_hz']['mean']:.1f} Hz Supp={row['local_mbon_pe']['supp_pct']['mean']:.1f}%")
    del W_p, pe_p, sim_p, apl_p, mb_p, hom_p, fv, pv; torch.cuda.empty_cache()

(OUT_DIR / "suite2b_connectome_robustness_v783.json").write_text(json.dumps({
    "suite": "suite2b_connectome_robustness_v783", "timestamp": datetime.now().isoformat(timespec="seconds"),
    "total_brains": 6 * B_2B, "wall_sec": float(time.perf_counter() - t0_2b), "levels": s2b_rows,
}, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=140)
fig.suptitle("Suite 2B — FlyWire v783 Whole-Brain Perturbed-Connectome Robustness (192 Brains)", fontsize=12, fontweight="bold")
xl = np.arange(len(s2b_rows)); xn = [r["level"].replace("_", "\n") for r in s2b_rows]
axes[0].bar(xl - 0.18, [r["local_mbon_pe"]["b2_drift_delta"]["mean"] for r in s2b_rows], 0.36, color="#059669", label="local_mbon_pe")
axes[0].bar(xl + 0.18, [r["nogate"]["b2_drift_delta"]["mean"] for r in s2b_rows], 0.36, color="#dc2626", label="nogate")
axes[0].set_title("5 s Wash Drift Delta"); axes[0].legend(fontsize=7.5)
axes[1].plot(xl, [r["local_mbon_pe"]["p1"]["mean"] for r in s2b_rows], marker="o", lw=2, color="#2563eb", label="LM P1 Acq")
axes[1].plot(xl, [r["local_mbon_pe"]["rev_mean"]["mean"] for r in s2b_rows], marker="s", lw=2, color="#059669", label="LM Rev Mean")
axes[1].axhline(0.15, color="#111", ls="--", lw=0.9); axes[1].set_title("Learning & Reversal Under Damage"); axes[1].legend(fontsize=7.5)
axes[2].bar(xl, [r["local_mbon_pe"]["supp_pct"]["mean"] for r in s2b_rows], 0.55, color="#7c3aed")
axes[2].axhline(80, color="#dc2626", ls="--", lw=0.9); axes[2].set_ylim(0, 108); axes[2].set_title("MN9_L Bitter Suppression (%)")
for ax in axes: ax.set_xticks(xl); ax.set_xticklabels(xn, fontsize=8); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT_DIR / "suite2b_connectome_robustness_v783.png", bbox_inches="tight"); plt.close(fig)
print(f"[OK] Saved Suite 2B to {OUT_DIR}")

del base_f_vals, base_f_csr_vals, base_p_vals; torch.cuda.empty_cache()
'''


CELL_6_SUITE3_ARENA = r'''# === SUITE 3: FIXED CLOSED-LOOP 2D EMBODIED ARENA (LH_Odor1 vs LH_Odor2, B=64 H100 / B=32 <38GB) ===
print("=" * 96)
print(f"SUITE 3: FIXED CLOSED-LOOP 2D ARENA ON LHPV10b1 ODORS (LH_Odor1 vs LH_Odor2, B={B_ARENA})")
print("=" * 96)

def _bal_lr(gloms: list[str], max_per_side: int = 5):
    ls, rs = [], []
    for idx in fw.alpn_ranked:
        ct = fw.id_to_ct.get(fw.ids[idx], "")
        if (ct.split("_")[0] if "_" in ct else ct) not in gloms: continue
        sd = fw.id_to_side.get(fw.ids[idx], "")
        if sd == "left": ls.append(idx)
        elif sd == "right": rs.append(idx)
    k = min(len(ls), len(rs), max_per_side)
    return ls[:k], rs[:k]

lh1_L, lh1_R = _bal_lr(ODOR_GLOMS["lh_odor1"], 5)   # DP1m, DM4 (2L/2R)
lh2_L, lh2_R = _bal_lr(ODOR_GLOMS["lh_odor2"], 5)   # DP1l, DL2v, VA2 (5L/5R)
print(f"LH_Odor1: {len(lh1_L)}L/{len(lh1_R)}R | LH_Odor2: {len(lh2_L)}L/{len(lh2_R)}R")

pe_ar = PlasticEdgeSet(p_pre_t, p_post_t, torch.from_numpy((fw.csr_counts[pm_fw] * fw.w_syn).astype(np.float32)).to(DEVICE), B_ARENA)
sim_ar = LIFSimulator(fw.n_neurons, B_ARENA, W_f_fw, LIFParams(w_syn=0.275, t_delay=1.8), pe_ar, DEVICE, seed=42)
apl_ar = GradedAPLFeedback(fw.n_neurons, B_ARENA, fw.apl_l, fw.apl_r, fw.kc_idx, fw.pre_raw, fw.post_raw, fw.cnt_raw,
                           w_syn=0.275, apl_gain=0.002, device=DEVICE)

# Transparently measure v783's real innate DNa02 L-bias at symmetric 110L/110R
all_ar_poi = sorted(set(lh1_L + lh1_R + lh2_L + lh2_R + fw.sugar_idx + fw.bitter_idx + fw.pam_dan_top40 + fw.ppl1_dan_idx))
apos = {i: p for p, i in enumerate(all_ar_poi)}
poi_ar_t = torch.tensor(all_ar_poi, dtype=torch.int64, device=DEVICE)
l1L = torch.tensor([apos[i] for i in lh1_L], device=DEVICE); l1R = torch.tensor([apos[i] for i in lh1_R], device=DEVICE)
l2L = torch.tensor([apos[i] for i in lh2_L], device=DEVICE); l2R = torch.tensor([apos[i] for i in lh2_R], device=DEVICE)
sug_p = torch.tensor([apos[i] for i in fw.sugar_idx], device=DEVICE); bit_p = torch.tensor([apos[i] for i in fw.bitter_idx], device=DEVICE)
pam_p = torch.tensor([apos[i] for i in fw.pam_dan_top40], device=DEVICE); ppl1_p = torch.tensor([apos[i] for i in fw.ppl1_dan_idx], device=DEVICE)
fwd_t = torch.tensor(FWD_DN_V783, dtype=torch.int64, device=DEVICE)
pam_dom_t = torch.tensor(fw.pam_dom_idx, dtype=torch.int64, device=DEVICE)
ppl1_dom_t = torch.tensor(fw.ppl1_dom_idx, dtype=torch.int64, device=DEVICE)

def _calib_bias(lp, rp, seed_c):
    sim_ar.reset_state(); apl_ar.reset(); sim_ar.rng.manual_seed(seed_c)
    rb = torch.zeros((len(all_ar_poi), B_ARENA), device=DEVICE)
    rb[lp, :] = 110.0; rb[rp, :] = 110.0
    sim_ar.ref_steps_nb[poi_ar_t, :] = 0
    pr = (rb * (sim_ar.params.dt / 1000.0)).clamp(0.0, 1.0)
    cl = torch.zeros(B_ARENA, device=DEVICE); cr = torch.zeros(B_ARENA, device=DEVICE)
    ns = 10000  # 1,000 ms
    for _ in range(ns):
        apl_ar.inject_into_g(sim_ar.g); spk = sim_ar.step(poi_ar_t, pr); apl_ar.update(spk)
        cl.add_(spk[DNA02_L_V783, :].float()); cr.add_(spk[DNA02_R_V783, :].float())
    return float((cl - cr).mean().item())

bias_lh1 = _calib_bias(l1L, l1R, 701)
bias_lh2 = _calib_bias(l2L, l2R, 702)
print(f"Measured v783 innate symmetric DNa02 L-R bias (110/110 Hz): LH_Odor1={bias_lh1:+.2f} Hz | LH_Odor2={bias_lh2:+.2f} Hz")

vp_ar = run_frozen_mbon_probe(sim_ar, apl_ar, {"lh1": lh1_L + lh1_R, "lh2": lh2_L + lh2_R}, pam_dom_t, ppl1_dom_t, 150.0, 600.0, 710)
v_pre_lh1 = float(np.mean(vp_ar["lh1"])); v_pre_lh2 = float(np.mean(vp_ar["lh2"]))
print(f"Baseline MBON Valence: V_pre(LH1)={v_pre_lh1:+.3f} | V_pre(LH2)={v_pre_lh2:+.3f}")

ar_p = ArenaParams(sigma_mm=28.0, core_radius_mm=26.0, ant_span_mm=10.0, ant_angle_deg=45.0)
CTRL_MS = 10.0; CTRL_STEPS = 100; DT_S = CTRL_MS / 1000.0; K_TURN = 0.16; V_BASE = 25.0; R_FWD_REF = 40.0
DEC_DN = math.exp(-0.1 / 100.0); ALP_DN = 1000.0 / 100.0
rbuf = torch.zeros((len(all_ar_poi), B_ARENA), device=DEVICE)

def _run_arena(ar: OdorPlumeArena, dur_ms: float, blind_m, pfl3_m, plast_on: bool, mb_pl, hom, c0_is_lh1: bool, us_on: bool, seed_v: int, desc: str):
    sim_ar.reset_state(); apl_ar.reset(); sim_ar.rng.manual_seed(seed_v); sim_ar.ref_steps_nb[poi_ar_t, :] = 0
    if mb_pl is not None: mb_pl.reset_traces()
    rL = torch.zeros(B_ARENA, device=DEVICE); rR = torch.zeros(B_ARENA, device=DEVICE); rF = torch.zeros(B_ARENA, device=DEVICE)
    rPm = torch.zeros(B_ARENA, device=DEVICE); rPl = torch.zeros(B_ARENA, device=DEVICE)
    n_ctrl = int(round(dur_ms / CTRL_MS)); c0_t = torch.tensor([(b % 2 == 0) == c0_is_lh1 for b in range(B_ARENA)], device=DEVICE)
    nrng = torch.Generator(device=DEVICE).manual_seed(seed_v + 777); sg = 0
    for ci in tqdm(range(n_ctrl), desc=desc, leave=False, mininterval=1.0):
        c0L, c0R, c1L, c1R, in0, in1 = ar.sample_antennae()
        if ci % 5 == 0: ar.record(in0, in1)
        rbuf.zero_()
        rbuf[l2L, :] = c0L * 160.0; rbuf[l2R, :] = c0R * 160.0   # plume 0 = LH_Odor2
        rbuf[l1L, :] = c1L * 160.0; rbuf[l1R, :] = c1R * 160.0   # plume 1 = LH_Odor1
        if us_on:
            rh = ((in1 & c0_t) | (in0 & ~c0_t)).float()
            ph = ((in1 & ~c0_t) | (in0 & c0_t)).float()
            rbuf[sug_p, :] += rh * 100.0; rbuf[pam_p, :] += rh * 150.0
            rbuf[bit_p, :] += ph * 100.0; rbuf[ppl1_p, :] += ph * 150.0
        pr = (rbuf * 0.0001).clamp(0.0, 1.0)
        for _ in range(CTRL_STEPS):
            sg += 1; apl_ar.inject_into_g(sim_ar.g); spk = sim_ar.step(poi_ar_t, pr); apl_ar.update(spk); sf = spk.float()
            rL.mul_(DEC_DN).add_(sf[DNA02_L_V783, :], alpha=ALP_DN)
            rR.mul_(DEC_DN).add_(sf[DNA02_R_V783, :], alpha=ALP_DN)
            rF.mul_(DEC_DN).add_(sf.index_select(0, fwd_t).mean(0), alpha=ALP_DN)
            if pfl3_m is not None:
                rPm.mul_(DEC_DN).add_(sf.index_select(0, pam_dom_t).mean(0), alpha=ALP_DN)
                rPl.mul_(DEC_DN).add_(sf.index_select(0, ppl1_dom_t).mean(0), alpha=ALP_DN)
            if plast_on and mb_pl is not None and hom is not None:
                mb_pl.update(spk); hom.apply(sg)
        c1m = 0.5 * (c1L + c1R); c0m = 0.5 * (c0L + c0R); ctot = c1m + c0m + 1e-6
        b_off = (c1m * bias_lh1 + c0m * bias_lh2) / ctot
        # Subtract baseline-centered v783 handedness offset scaled by active plume intensity
        om = K_TURN * ((rL - rR) - b_off * ctot.clamp(0.0, 1.0))
        if pfl3_m is not None:
            vl = (rPl - rPm) / (rPl + rPm + 1.0)
            vr = (c1m * v_pre_lh1 + c0m * v_pre_lh2) / ctot
            om = torch.where(pfl3_m, om * torch.tanh(6.0 * (vl - vr)), om)
        if blind_m is not None:
            om = torch.where(blind_m, torch.zeros_like(om), om)
        spd = V_BASE * (0.35 + 0.65 * (rF / R_FWD_REF)).clamp(0.15, 1.8)
        if blind_m is not None:
            hn = torch.randn(B_ARENA // 2, generator=nrng, device=DEVICE) * (ar_p.exploratory_sigma_rad_sqrt_s * math.sqrt(DT_S))
            ar.step(om, spd, DT_S, noise_override=torch.cat([hn, hn], 0))
        else:
            ar.step(om, spd, DT_S)
    return ar.summarize()

# Stage 1: Innate LH_Odor1 Chemotaxis (baseline-centered DNa02_live vs DNa02_blind)
ar1 = OdorPlumeArena(B_ARENA, ar_p, DEVICE, seed=42, single_plume=True)
th_h = torch.rand(B_ARENA // 2, generator=ar1.rng, device=DEVICE) * (2.0 * math.pi) - math.pi
ar1.reset(0.0, 0.0, init_theta=torch.cat([th_h, th_h], 0))
blind_m = torch.tensor([b >= B_ARENA // 2 for b in range(B_ARENA)], device=DEVICE)
s1_ar = _run_arena(ar1, 6000.0, blind_m, None, False, None, None, True, False, 100, "S3 Stage1 Innate LH1")
ldw, bdw = s1_ar["frac_core1"][:B_ARENA//2], s1_ar["frac_core1"][B_ARENA//2:]
lds, bds = s1_ar["mean_dist1"][:B_ARENA//2], s1_ar["mean_dist1"][B_ARENA//2:]
wdw = welch_d(ldw, bdw); wds = welch_d(lds, bds)
g_c1 = bool((wdw["p"] < 0.05 or wds["p"] < 0.05) and (np.mean(ldw) >= 1.5 * max(np.mean(bdw), 1e-4) or np.mean(lds) < np.mean(bds) - 8.0))
print(f"Stage 1 LH_Odor1 (N={B_ARENA//2} vs {B_ARENA//2}): live dwell={100*np.mean(ldw):.1f}% dist={np.mean(lds):.1f}mm | "
      f"blind dwell={100*np.mean(bdw):.1f}% dist={np.mean(bds):.1f}mm | p_dw={wdw['p']:.3e} p_ds={wds['p']:.3e} -> G_C1={'PASS' if g_c1 else 'FAIL'}")

# Stage 2: 4-Arm Associative Foraging & Plume-Swap Reversal
K_A = B_ARENA // 4
AR_ARMS = ["frozen_ctrl", "ortho_shuf_direct_dn", "local_mbon_direct_dn", "local_mbon_pfl3_interface"]
pol_ar = ["frozen"] * K_A + ["keyed_local_mbon_pe"] * (3 * K_A)
mb_ar = MBKeyedPlasticity(pe_ar, fw.n_neurons, fw.pam_dan_top40, fw.ppl1_dan_idx, fw.pam_dom_idx, fw.ppl1_dom_idx,
                          pol_ar, MBPlasticityParams(d_pam_base=0.0503, d_ppl1_base=0.1054))
# True orthogonal 50/50 lock partition on Arm 2 (lanes K_A .. 2*K_A)
ro = np.random.default_rng(123)
pp_perm = ro.permutation(fw.pam_dom_idx).tolist(); ll_perm = ro.permutation(fw.ppl1_dom_idx).tolist()
op_s = set(pp_perm[:len(fw.pam_dom_idx)//2] + ll_perm[:len(fw.pam_dom_idx)//2])
ol_s = set(pp_perm[len(fw.pam_dom_idx)//2:] + ll_perm[len(fw.pam_dom_idx)//2:])
pnp = pe_ar.post_idx.cpu().numpy()
mb_ar.mask_pam[:, K_A:2*K_A] = torch.tensor([1.0 if int(p) in op_s else 0.0 for p in pnp], device=DEVICE).unsqueeze(1)
mb_ar.mask_ppl1[:, K_A:2*K_A] = torch.tensor([1.0 if int(p) in ol_s else 0.0 for p in pnp], device=DEVICE).unsqueeze(1)
hom_ar = SoftEINormBank(pe_ar, fw.n_neurons, alpha_norm=0.5, active_mask=[b >= K_A for b in range(B_ARENA)])
pfl3_m = torch.tensor([b >= 3 * K_A for b in range(B_ARENA)], device=DEVICE)

ar2 = OdorPlumeArena(B_ARENA, ar_p, DEVICE, seed=99, single_plume=False)
ar2.reset(25.0, 0.0, seed=201); _run_arena(ar2, 4000.0, None, pfl3_m, True, mb_ar, hom_ar, True, True, 201, "S3 2A Acq near LH1")
ar2.reset(-25.0, 0.0, seed=202); _run_arena(ar2, 4000.0, None, pfl3_m, True, mb_ar, hom_ar, True, True, 202, "S3 2A Acq near LH2")
st_a1 = mb_ar.stats()
vp1 = run_frozen_mbon_probe(sim_ar, apl_ar, {"lh1": lh1_L + lh1_R, "lh2": lh2_L + lh2_R}, pam_dom_t, ppl1_dom_t, 150.0, 500.0, 300)
th1 = torch.rand(K_A, generator=ar2.rng, device=DEVICE) * (2.0 * math.pi) - math.pi
ar2.reset(0.0, 0.0, init_theta=th1.repeat(4))
t1_ar = _run_arena(ar2, 6000.0, None, pfl3_m, False, None, None, True, False, 310, "S3 2B Test1")

ar2.reset(25.0, 0.0, seed=401); _run_arena(ar2, 4000.0, None, pfl3_m, True, mb_ar, hom_ar, False, True, 401, "S3 2C Rev near LH1")
ar2.reset(-25.0, 0.0, seed=402); _run_arena(ar2, 4000.0, None, pfl3_m, True, mb_ar, hom_ar, False, True, 402, "S3 2C Rev near LH2")
st_a2 = mb_ar.stats()
vp2 = run_frozen_mbon_probe(sim_ar, apl_ar, {"lh1": lh1_L + lh1_R, "lh2": lh2_L + lh2_R}, pam_dom_t, ppl1_dom_t, 150.0, 500.0, 500)
th2 = torch.rand(K_A, generator=ar2.rng, device=DEVICE) * (2.0 * math.pi) - math.pi
ar2.reset(0.0, 0.0, init_theta=th2.repeat(4))
t2_ar = _run_arena(ar2, 6000.0, None, pfl3_m, False, None, None, False, False, 510, "S3 2D Test2")

# Compute contingency-aligned behavioral PI & MBON Acq/Rev
pi1 = []; pi2 = []; macq = []; mrev = []
for b in range(B_ARENA):
    is_c1 = (b % 2) == 1
    f1_0, f1_1 = t1_ar["frac_core0"][b], t1_ar["frac_core1"][b]   # core1=LH1, core0=LH2
    f2_0, f2_1 = t2_ar["frac_core0"][b], t2_ar["frac_core1"][b]
    pi1.append(((f1_0 - f1_1) if is_c1 else (f1_1 - f1_0)) / (f1_0 + f1_1 + 1e-6))
    pi2.append(((f2_1 - f2_0) if is_c1 else (f2_0 - f2_1)) / (f2_0 + f2_1 + 1e-6))
    d1_1, d1_2 = vp1["lh1"][b] - v_pre_lh1, vp1["lh2"][b] - v_pre_lh2
    d2_1, d2_2 = vp2["lh1"][b] - v_pre_lh1, vp2["lh2"][b] - v_pre_lh2
    macq.append((d1_2 - d1_1) if is_c1 else (d1_1 - d1_2))
    mrev.append((d2_1 - d2_2) if is_c1 else (d2_2 - d2_1))

ar_sum = []
print(f"\n{'Arm (N='+str(K_A)+')':28s} | {'PI_1 (Acq)':>10s} {'PI_2 (Rev)':>10s} | {'MBON Acq':>9s} {'MBON Rev':>9s} | {'Drift':>6s}")
for ai, nm in enumerate(AR_ARMS):
    sl = slice(ai * K_A, (ai + 1) * K_A)
    row = {"arm": nm, "pi_1": _stat_dict(pi1[sl]), "pi_2": _stat_dict(pi2[sl]),
           "mbon_acq": _stat_dict(macq[sl]), "mbon_rev": _stat_dict(mrev[sl]),
           "drift_p2": _stat_dict(st_a2["rel_l2_drift"][sl]), "max_abs_w": float(np.max(st_a2["max_abs_w"][sl]))}
    ar_sum.append(row)
    print(f"{nm:28s} | {row['pi_1']['mean']:+10.3f} {row['pi_2']['mean']:+10.3f} | {row['mbon_acq']['mean']:+9.3f} {row['mbon_rev']['mean']:+9.3f} | {row['drift_p2']['mean']:6.3f}")

gates_ar = {
    "G_C1_innate_chemotaxis": g_c1,
    "G_C2_learning_direct": bool(ar_sum[2]["mbon_acq"]["mean"] >= 0.10 and ar_sum[2]["mbon_rev"]["mean"] >= 0.10),
    "G_C2_learning_pfl3_iface": bool(ar_sum[3]["mbon_acq"]["mean"] >= 0.10 and ar_sum[3]["mbon_rev"]["mean"] >= 0.10),
    "G_C3_behav_direct_dn": bool(ar_sum[2]["pi_1"]["mean"] >= 0.15 and ar_sum[2]["pi_2"]["mean"] >= 0.15),
    "G_C3_behav_pfl3_iface": bool(ar_sum[3]["pi_1"]["mean"] >= 0.15 and ar_sum[3]["pi_2"]["mean"] >= 0.15),
}
print("\nSuite 3 Embodied Arena Gates:", gates_ar)

(OUT_DIR / "suite3_embodied_arena_v783.json").write_text(json.dumps({
    "suite": "suite3_embodied_arena_v783", "timestamp": datetime.now().isoformat(timespec="seconds"),
    "batch_size": B_ARENA, "n_per_arm": K_A, "bias_lh1_hz": bias_lh1, "bias_lh2_hz": bias_lh2,
    "v_pre": {"lh1": v_pre_lh1, "lh2": v_pre_lh2},
    "stage1": {"live_dwell": ldw, "blind_dwell": bdw, "live_dist": lds, "blind_dist": bds, "welch_dwell": wdw, "welch_dist": wds},
    "arms": ar_sum, "gates": gates_ar,
}, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=140)
fig.suptitle(f"Suite 3 — Fixed Closed-Loop 2D Arena on LHPV10b1 Odors (B={B_ARENA}, N={K_A}/arm)", fontsize=12, fontweight="bold")
axes[0].add_patch(plt.Circle((0,0), 100, fill=False, color="#111", lw=1.3))
axes[0].add_patch(plt.Circle((45,0), 26, color="#dc2626", alpha=0.18, label="LH_Odor1"))
for b in range(min(8, B_ARENA//2)): axes[0].plot(s1_ar["x"][:, b], s1_ar["y"][:, b], color="#2563eb", lw=1.1, alpha=0.75, label="DNa02_live" if b==0 else None)
for b in range(B_ARENA//2, min(B_ARENA//2+8, B_ARENA)): axes[0].plot(s1_ar["x"][:, b], s1_ar["y"][:, b], color="#94a3b8", ls="--", lw=1.0, alpha=0.7, label="DNa02_blind" if b==B_ARENA//2 else None)
axes[0].set_xlim(-105,105); axes[0].set_ylim(-105,105); axes[0].set_aspect("equal"); axes[0].set_title(f"Stage 1 Innate LH1 ({'PASS' if g_c1 else 'FAIL'})"); axes[0].legend(fontsize=7.2)
x3 = np.arange(4); w3 = 0.2
axes[1].bar(x3 - w3, [r["pi_1"]["mean"] for r in ar_sum], w3, yerr=[r["pi_1"]["sd"] for r in ar_sum], capsize=2, color="#059669", label="PI_1 Acq")
axes[1].bar(x3, [r["pi_2"]["mean"] for r in ar_sum], w3, yerr=[r["pi_2"]["sd"] for r in ar_sum], capsize=2, color="#10b981", hatch="//", label="PI_2 Rev")
axes[1].bar(x3 + w3, [r["mbon_rev"]["mean"] for r in ar_sum], w3, yerr=[r["mbon_rev"]["sd"] for r in ar_sum], capsize=2, color="#7c3aed", label="MBON Rev")
axes[1].axhline(0.15, color="#059669", ls="--", lw=0.9); axes[1].axhline(0.0, color="#111", lw=0.8)
axes[1].set_xticks(x3); axes[1].set_xticklabels(["frozen","ortho_shuf","direct_dn","pfl3_iface"], fontsize=8); axes[1].legend(fontsize=7.2); axes[1].grid(axis="y", alpha=0.3); axes[1].set_title("Behavioral PI vs MBON Reversal")
# Sample C0 Test 2 tracks
acol3 = {"frozen_ctrl": "#64748b", "ortho_shuf_direct_dn": "#f59e0b", "local_mbon_direct_dn": "#2563eb", "local_mbon_pfl3_interface": "#059669"}
axes[2].add_patch(plt.Circle((0,0), 100, fill=False, color="#111", lw=1.3))
axes[2].add_patch(plt.Circle((45,0), 26, color="#dc2626", alpha=0.16, label="LH1 (Pun)"))
axes[2].add_patch(plt.Circle((-45,0), 26, color="#059669", alpha=0.16, label="LH2 (NEW Rew)"))
for ai, nm in enumerate(AR_ARMS):
    for off in (0, 2):
        b = ai * K_A + off
        axes[2].plot(t2_ar["x"][:, b], t2_ar["y"][:, b], color=acol3[nm], lw=1.2, alpha=0.85, label=nm if off==0 else None)
axes[2].set_xlim(-105,105); axes[2].set_ylim(-105,105); axes[2].set_aspect("equal"); axes[2].set_title("Stage 2D Test 2 Post-Swap (C0)"); axes[2].legend(fontsize=6.8)
fig.tight_layout(); fig.savefig(OUT_DIR / "suite3_embodied_arena_v783.png", bbox_inches="tight"); plt.close(fig)
print(f"[OK] Saved Suite 3 to {OUT_DIR}")
'''


CELL_7_SUMMARY = r'''# === MASTER GRAND FINALE SUMMARY ===
summary = {"timestamp": datetime.now().isoformat(timespec="seconds"), "gpu": gpu_name, "vram_gb": round(vram_gb, 2), "out_dir": str(OUT_DIR), "suites": {}}
for fn in ("suite1_malecns_v1_metrics.json", "suite2a_distractor_ladder_v783.json", "suite2b_connectome_robustness_v783.json", "suite3_embodied_arena_v783.json"):
    fp = OUT_DIR / fn
    if fp.exists():
        d = json.loads(fp.read_text(encoding="utf-8"))
        summary["suites"][fn] = {"gates": d.get("gates"), "wall_sec": d.get("wall_sec"), "peak_vram_mb": d.get("peak_vram_mb")}
(OUT_DIR / "h100_grand_finale_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("=" * 96)
print("EGHH v1.0 GRAND FINALE COMPLETE — ALL CHECKPOINTS IN:", OUT_DIR)
print("=" * 96)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:44s} ({p.stat().st_size / 1024:7.1f} KB)")
print("\nAggregate Gate Summary:")
print(json.dumps(summary["suites"], indent=2))
'''


def main() -> None:
    code_cells = [
        ("Cell 1 Setup", CELL_1_SETUP),
        ("Cell 2 Engine", CELL_2_ENGINE),
        ("Cell 3 Suite 1 MaleCNS", CELL_3_SUITE1_MALECNS),
        ("Cell 4 Suite 2A Ladder", CELL_4_SUITE2A_LADDER),
        ("Cell 5 Suite 2B Robustness", CELL_5_SUITE2B_ROBUST),
        ("Cell 6 Suite 3 Arena", CELL_6_SUITE3_ARENA),
        ("Cell 7 Summary", CELL_7_SUMMARY),
    ]
    for name, src in code_cells:
        ast.parse(src, filename=name)
        print(f"[AST OK] {name} ({len(src.splitlines())} lines)")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "EGHH_H100_Grand_Finale.ipynb",
                "provenance": [],
                "gpuType": "H100",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [_md_cell(CELL_0_MD)] + [_code_cell(src) for _, src in code_cells],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
