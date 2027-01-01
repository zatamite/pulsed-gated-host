"""Volume 5 — V5.2: Full 283K-Neuron Coupled Two-Fly Brain-to-Brain Dyad.

Simultaneously simulates BOTH complete adult Drosophila EM connectomes LIVE in VRAM on the
RTX 5070 Ti under strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits:
  - Male:   MaleCNS v1.0 (`min_w=1 NT_HYGIENE`, 164,587 traced Brain+VNC neurons, COBA + SFA)
  - Female: FlyWire v783 (138,639 whole-brain neurons, Shiu LIF + NT_HYGIENE)

Physical Acoustic Coupling (Zero Direct Brain Bypass):
  Every 10 ms frame, reads live male wing-song output (`dPR1 + vPR6` firing rate), converts it
  through a monotonic Hill near-field acoustic transducer:
      `job_hz = 240.0 * r_song / (r_song + 35.0)`
  and injects `job_hz` into female `JO-B` Johnston's organ auditory neurons!

4 Pre-Registered Dyadic Conditions (n = 16 paired dyads/cond, 2 batches x 8, 2,000 ms):
  1. `Virgin_Coupled`:          male sees female (LC10a+DNge035+DNpe050), female SAG=120 Hz, live song->JO-B ON.
  2. `Mated_Rejected`:          male sees mated female (DA1_lPN cVA=200 Hz, female SAG=0, pC1d/e=100 Hz), live song->JO-B ON.
  3. `Muted_Male_Control`:      causal ablation — identical to Virgin_Coupled, EXCEPT song->JO-B severed (0 Hz).
  4. `Predator_Loom_Interrupt`: Virgin_Coupled for [0, 1000 ms], overhead LPLC2=180 Hz hits BOTH brains [1000, 1500 ms], recovery [1500, 2000 ms].
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v4_00_471dn_nonlinear_atlas import ALPHA_RIN, DELTA_G_SFA, GE, GI, _build_rosters, _scale_csr_rows_by_motor_rin
from src.connectome import _scipy_csr_to_torch_csr
from src.neurons import LIFParams, LIFSimulator
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params

OUT_JSON = REPO_ROOT / "v5" / "results" / "exp_v5_02_dual_283k_brain_dyad.json"
CONDS = ["Virgin_Coupled", "Mated_Rejected", "Muted_Male_Control", "Predator_Loom_Interrupt"]
BATCH_SEEDS = [52001, 52002]
N_PER_BATCH = 8
DUR_MS = 2000.0
FRAME_MS = 10.0
DT_MS = 0.1
FRAME_STEPS = int(round(FRAME_MS / DT_MS))
N_FRAMES = int(round(DUR_MS / FRAME_MS))
ST0_FRAME = 20      # ignore first 200 ms warmup
LOOM_START_F = 100  # 1,000 ms
LOOM_END_F = 150    # 1,500 ms


def _build_male_dyad(dev: torch.device):
    raw = mcl.load_malecns_raw(min_w=1)
    v32b = load_v32b_embodied_rosters(raw)
    bilat_dn, core_mods, rate_pools, _ = _build_rosters(raw, v32b)
    rb: dict[str, np.ndarray] = {}
    rb.update(rate_pools)
    rb.update(core_mods)
    rb.update(bilat_dn)

    id_to_idx = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    ann = pd.read_feather(REPO_ROOT / "data" / "malecns_v1" / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    ann = ann[ann["bodyId"].isin(id_to_idx)].drop_duplicates("bodyId", keep="first").copy()
    ann["idx"] = ann["bodyId"].map(id_to_idx).astype(np.int64)

    def pick(key: str, fallback_fn) -> np.ndarray:
        if key in rb and len(rb[key]) > 0:
            return np.asarray(rb[key], dtype=np.int64)
        return np.asarray(sorted(set(ann.loc[fallback_fn(ann["type"].fillna("").astype(str)), "idx"].astype(int).tolist())), dtype=np.int64)

    ro = {
        "LC10a": pick("LC10a", lambda s: s == "LC10a"),
        "DNge035": pick("DNge035", lambda s: s == "DNge035"),
        "DNpe050": pick("DNpe050", lambda s: s == "DNpe050"),
        "DA1_lPN": np.asarray(sorted(set(np.where(nt == "DA1_lPN")[0].tolist())), dtype=np.int64),
        "LPLC2": pick("LPLC2", lambda s: s == "LPLC2"),
        "P1_strict": pick("P1_strict", lambda s: s.str.startswith("P1")),
        "dPR1": pick("dPR1", lambda s: s == "dPR1"),
        "vPR6": pick("vPR6", lambda s: s == "vPR6"),
        "wSteer": pick("wing_steering_MNs", lambda s: s.str.contains("wing", case=False)),
        "GF": pick("GF", lambda s: s == "DNp01"),
    }
    for k, v in ro.items():
        assert len(v) > 0, f"Empty MaleCNS dyad roster: {k}"
    csrs, rin_meta = _scale_csr_rows_by_motor_rin(raw, ALPHA_RIN, dev)
    n_m = int(raw["n_neurons"])
    return n_m, csrs, ro, v32b["vnc_sfa_idx"], rin_meta


def _build_female_dyad(dev: torch.device):
    fw_dir = REPO_ROOT / "data" / "flywire"
    comp = pd.read_csv(fw_dir / "Completeness_783.csv", index_col=0)
    con = pd.read_parquet(fw_dir / "Connectivity_783.parquet")
    ann = pd.read_csv(fw_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    comp_ids = comp.index.to_numpy(dtype=np.int64)
    n_f = int(len(comp_ids))
    id_to_idx = {int(r): i for i, r in enumerate(comp_ids)}
    pre = con["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = con["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    sw = con["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

    ann["root_id"] = ann["root_id"].astype(np.int64)
    ann = ann[ann["root_id"].isin(id_to_idx)].drop_duplicates("root_id", keep="first").copy()
    ann["idx"] = ann["root_id"].map(id_to_idx).astype(np.int64)

    def idx_col(col: str, fn) -> np.ndarray:
        return np.asarray(sorted(set(ann.loc[fn(ann[col].fillna("").astype(str)), "idx"].astype(int).tolist())), dtype=np.int64)

    pc1a = idx_col("cell_type", lambda s: s.isin(["pC1a"]))
    pc1de = idx_col("cell_type", lambda s: s.isin(["pC1d", "pC1e"]))
    if len(pc1a) == 0:
        pc1a = idx_col("hemibrain_type", lambda s: s == "pC1a")
    if len(pc1de) == 0:
        pc1de = idx_col("hemibrain_type", lambda s: s.isin(["pC1d", "pC1e"]))
    vpodn = idx_col("cell_type", lambda s: s.str.startswith("vpoDN"))
    if len(vpodn) == 0:
        vpodn = idx_col("hemibrain_type", lambda s: s.str.startswith("vpoDN"))
    if len(vpodn) == 0:
        vpodn = idx_col("cell_type", lambda s: s == "DNp37")

    ro = {
        "JO_B": idx_col("cell_type", lambda s: s.str.startswith("JO-B")),
        "SAG": idx_col("hemibrain_type", lambda s: s == "SAG"),
        "LPLC2": idx_col("cell_type", lambda s: s == "LPLC2"),
        "pC1a": pc1a,
        "pC1de": pc1de,
        "vpoDN": vpodn,
        "DNp13": idx_col("cell_type", lambda s: s == "DNp13"),
        "aIPg": idx_col("hemibrain_type", lambda s: s.isin(["aIPg1", "aIPg2", "aIPg3", "aIPg4"])),
        "GF": idx_col("cell_type", lambda s: s == "DNp01"),
    }
    for k, v in ro.items():
        assert len(v) > 0, f"Empty FlyWire v783 dyad roster: {k}"

    w_syn = 0.275
    mat = sp.coo_matrix((sw * w_syn, (post, pre)), shape=(n_f, n_f), dtype=np.float32).tocsr()
    mat.sum_duplicates()
    mat.sort_indices()
    W_f = _scipy_csr_to_torch_csr(mat, dev)
    del mat, con, pre, post, sw
    return n_f, W_f, w_syn, ro


def _pack_idx_map(ro: dict[str, np.ndarray], keys: list[str]):
    all_idx = np.unique(np.concatenate([ro[k] for k in keys])).astype(np.int64)
    imap = {int(x): i for i, x in enumerate(all_idx)}
    return all_idx, imap


def _fill_rates(rates: np.ndarray, imap: dict[int, int], ro: dict[str, np.ndarray], key: str, b0: int, b1: int, hz: float) -> None:
    if hz <= 0.0:
        return
    for x in ro[key]:
        ii = imap[int(x)]
        rates[ii, b0:b1] = np.maximum(rates[ii, b0:b1], hz)


def _abort_latency_ms(trace_f: np.ndarray, pre_mean: float, switch_f: int = LOOM_START_F) -> float | None:
    if pre_mean <= 0.5:
        return None
    thresh = 0.15 * pre_mean
    for fi in range(switch_f, len(trace_f)):
        win = trace_f[fi:min(fi + 5, len(trace_f))]
        if np.all(win <= thresh):
            return float((fi - switch_f) * FRAME_MS)
    return None


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V5.2] Loading BOTH full adult EM connectomes simultaneously onto {dev} ...", flush=True)
    n_m, csrs_m, ro_m, sfa_m, rin_meta = _build_male_dyad(dev)
    n_f, W_f, w_syn_f, ro_f = _build_female_dyad(dev)
    mem_loaded_mb = torch.cuda.memory_allocated(dev) / (1024 ** 2) if dev.type == "cuda" else 0.0
    print(f"  Loaded Male ({n_m:,}n) + Female ({n_f:,}n) = {n_m + n_f:,} total neurons | VRAM={mem_loaded_mb:.1f} MB", flush=True)
    print(f"  Male rosters:   { {k: int(len(v)) for k, v in ro_m.items()} }", flush=True)
    print(f"  Female rosters: { {k: int(len(v)) for k, v in ro_f.items()} }", flush=True)

    m_stim_keys = ["LC10a", "DNge035", "DNpe050", "DA1_lPN", "LPLC2"]
    f_stim_keys = ["JO_B", "SAG", "pC1de", "LPLC2"]
    m_poi_np, m_imap = _pack_idx_map(ro_m, m_stim_keys)
    f_poi_np, f_imap = _pack_idx_map(ro_f, f_stim_keys)
    m_poi_t = torch.from_numpy(m_poi_np).to(dev)
    f_poi_t = torch.from_numpy(f_poi_np).to(dev)

    m_read_keys = ["LC10a", "P1_strict", "dPR1", "vPR6", "wSteer", "DA1_lPN", "GF"]
    f_read_keys = ["JO_B", "SAG", "pC1a", "vpoDN", "DNp13", "aIPg", "GF"]
    m_ro_t = {k: torch.from_numpy(ro_m[k]).to(dev) for k in m_read_keys}
    f_ro_t = {k: torch.from_numpy(ro_f[k]).to(dev) for k in f_read_keys}

    # Accumulators across both batches (n_total = 16 dyads / cond)
    n_tot = N_PER_BATCH * len(BATCH_SEEDS)
    m_pre = {c: {k: [] for k in m_read_keys + ["pop_hz"]} for c in CONDS}
    m_loom = {c: {k: [] for k in m_read_keys + ["pop_hz"]} for c in CONDS}
    f_pre = {c: {k: [] for k in f_read_keys + ["pop_hz"]} for c in CONDS}
    f_loom = {c: {k: [] for k in f_read_keys + ["pop_hz"]} for c in CONDS}
    # Frame-by-frame mean traces (for cross-corr & loom abort latency)
    trace_m_song = {c: np.zeros((n_tot, N_FRAMES), dtype=np.float64) for c in CONDS}
    trace_m_dpr1 = {c: np.zeros((n_tot, N_FRAMES), dtype=np.float64) for c in CONDS}
    trace_m_vpr6 = {c: np.zeros((n_tot, N_FRAMES), dtype=np.float64) for c in CONDS}
    trace_f_job = {c: np.zeros((n_tot, N_FRAMES), dtype=np.float64) for c in CONDS}
    trace_f_vpo = {c: np.zeros((n_tot, N_FRAMES), dtype=np.float64) for c in CONDS}

    peak_vram_mb = mem_loaded_mb
    frame_s = FRAME_MS * 1e-3

    for bi, seed in enumerate(BATCH_SEEDS):
        B = len(CONDS) * N_PER_BATCH
        print(f"\n  [Batch {bi+1}/{len(BATCH_SEEDS)} seed={seed}] B={B} male + {B} female ({2*B} full brains live)...", flush=True)
        sim_m = V3BiophysicalSimulator(
            n_m, B,
            V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_g_sfa=DELTA_G_SFA, tau_sfa_gen_ms=120.0, E_k=-75.0),
            W_exc=csrs_m["W_exc"], W_inh=csrs_m["W_inh"], sfa_idx=sfa_m,
            device=dev, seed=seed,
        )
        sim_f = LIFSimulator(
            n_f, B, W_f, params=LIFParams(dt=DT_MS, w_syn=w_syn_f, f_poi=250.0),
            device=dev, seed=seed + 1000,
        )
        m_rates = np.zeros((len(m_poi_np), B), dtype=np.float32)
        f_rates = np.zeros((len(f_poi_np), B), dtype=np.float32)
        prev_song_hz = np.zeros(B, dtype=np.float32)

        m_pre_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in m_read_keys + ["pop_hz"]}
        m_lm_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in m_read_keys + ["pop_hz"]}
        f_pre_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in f_read_keys + ["pop_hz"]}
        f_lm_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in f_read_keys + ["pop_hz"]}

        for fi in range(N_FRAMES):
            loom_on = (LOOM_START_F <= fi < LOOM_END_F)
            m_rates.fill(0.0)
            f_rates.fill(0.0)
            for ci, c in enumerate(CONDS):
                b0, b1 = ci * N_PER_BATCH, (ci + 1) * N_PER_BATCH
                # Male visual + courtship drive (present in all 4 dyads)
                _fill_rates(m_rates, m_imap, ro_m, "LC10a", b0, b1, 150.0)
                _fill_rates(m_rates, m_imap, ro_m, "DNge035", b0, b1, 120.0)
                _fill_rates(m_rates, m_imap, ro_m, "DNpe050", b0, b1, 120.0)
                if c == "Mated_Rejected":
                    _fill_rates(m_rates, m_imap, ro_m, "DA1_lPN", b0, b1, 200.0)
                    _fill_rates(f_rates, f_imap, ro_f, "pC1de", b0, b1, 100.0)
                else:
                    _fill_rates(f_rates, f_imap, ro_f, "SAG", b0, b1, 120.0)

                if c == "Predator_Loom_Interrupt" and loom_on:
                    _fill_rates(m_rates, m_imap, ro_m, "LPLC2", b0, b1, 180.0)
                    _fill_rates(f_rates, f_imap, ro_f, "LPLC2", b0, b1, 180.0)

                # Physical acoustic coupling: Male live wing-song (dPR1 + vPR6) -> Hill SPL -> Female JO-B
                if c != "Muted_Male_Control":
                    for loc in range(N_PER_BATCH):
                        rs = float(prev_song_hz[b0 + loc])
                        job_hz = 240.0 * rs / (rs + 35.0)
                        _fill_rates(f_rates, f_imap, ro_f, "JO_B", b0 + loc, b0 + loc + 1, job_hz)

            mpi, mpp = sim_m.configure_poisson_inputs(m_poi_t, torch.from_numpy(m_rates).to(dev), zero_refractory_on_active=True)
            fpi, fpp = sim_f.configure_poisson_inputs(f_poi_t, torch.from_numpy(f_rates).to(dev), zero_refractory_on_active=True)

            fm_cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in m_read_keys + ["pop_hz"]}
            ff_cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in f_read_keys + ["pop_hz"]}
            for _ in range(FRAME_STEPS):
                sm = sim_m.step(mpi, mpp).to(torch.float32)
                sf = sim_f.step(fpi, fpp).to(torch.float32)
                fm_cnt["pop_hz"].add_(sm.mean(0))
                ff_cnt["pop_hz"].add_(sf.mean(0))
                for k, tix in m_ro_t.items():
                    fm_cnt[k].add_(sm.index_select(0, tix).mean(0))
                for k, tix in f_ro_t.items():
                    ff_cnt[k].add_(sf.index_select(0, tix).mean(0))

            # Update acoustic coupling for next 10 ms frame strictly from live spikes!
            dpr1_f = (fm_cnt["dPR1"] / frame_s).cpu().numpy()
            vpr6_f = (fm_cnt["vPR6"] / frame_s).cpu().numpy()
            job_f = (ff_cnt["JO_B"] / frame_s).cpu().numpy()
            vpo_f = (ff_cnt["vpoDN"] / frame_s).cpu().numpy()
            prev_song_hz = (dpr1_f + vpr6_f).astype(np.float32)

            i0 = bi * N_PER_BATCH
            for ci, c in enumerate(CONDS):
                b0, b1 = ci * N_PER_BATCH, (ci + 1) * N_PER_BATCH
                trace_m_song[c][i0:i0 + N_PER_BATCH, fi] = prev_song_hz[b0:b1]
                trace_m_dpr1[c][i0:i0 + N_PER_BATCH, fi] = dpr1_f[b0:b1]
                trace_m_vpr6[c][i0:i0 + N_PER_BATCH, fi] = vpr6_f[b0:b1]
                trace_f_job[c][i0:i0 + N_PER_BATCH, fi] = job_f[b0:b1]
                trace_f_vpo[c][i0:i0 + N_PER_BATCH, fi] = vpo_f[b0:b1]

            if ST0_FRAME <= fi < LOOM_START_F:
                for k in m_pre_acc:
                    m_pre_acc[k].add_(fm_cnt[k])
                for k in f_pre_acc:
                    f_pre_acc[k].add_(ff_cnt[k])
            elif LOOM_START_F <= fi < LOOM_END_F:
                for k in m_lm_acc:
                    m_lm_acc[k].add_(fm_cnt[k])
                for k in f_lm_acc:
                    f_lm_acc[k].add_(ff_cnt[k])

        if dev.type == "cuda":
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(dev) / (1024 ** 2))

        pre_s = (LOOM_START_F - ST0_FRAME) * frame_s
        lm_s = (LOOM_END_F - LOOM_START_F) * frame_s
        for ci, c in enumerate(CONDS):
            b0, b1 = ci * N_PER_BATCH, (ci + 1) * N_PER_BATCH
            for k in m_pre_acc:
                m_pre[c][k].extend((m_pre_acc[k][b0:b1] / pre_s).cpu().numpy().tolist())
                m_loom[c][k].extend((m_lm_acc[k][b0:b1] / lm_s).cpu().numpy().tolist())
            for k in f_pre_acc:
                f_pre[c][k].extend((f_pre_acc[k][b0:b1] / pre_s).cpu().numpy().tolist())
                f_loom[c][k].extend((f_lm_acc[k][b0:b1] / lm_s).cpu().numpy().tolist())

        del sim_m, sim_f
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Summarize conditions & statistics
    summary: dict[str, Any] = {}
    for c in CONDS:
        summary[c] = {
            "male_pre_hz": {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v, ddof=1)), 3)} for k, v in m_pre[c].items()},
            "male_loom_hz": {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v, ddof=1)), 3)} for k, v in m_loom[c].items()},
            "female_pre_hz": {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v, ddof=1)), 3)} for k, v in f_pre[c].items()},
            "female_loom_hz": {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v, ddof=1)), 3)} for k, v in f_loom[c].items()},
        }
        mp = summary[c]["male_pre_hz"]
        fp = summary[c]["female_pre_hz"]
        print(
            f"  [{c:24s}] M: dPR1={mp['dPR1']['mean']:5.1f} vPR6={mp['vPR6']['mean']:4.1f} GF={mp['GF']['mean']:5.1f} | "
            f"F: JO_B={fp['JO_B']['mean']:5.1f} vpoDN={fp['vpoDN']['mean']:5.1f} DNp13={fp['DNp13']['mean']:4.1f} aIPg={fp['aIPg']['mean']:4.1f} GF={fp['GF']['mean']:5.1f}",
            flush=True,
        )

    # Key causal contrasts
    stats = {
        "virgin_vs_muted_F_JOB": welch_or_exact(f_pre["Virgin_Coupled"]["JO_B"], f_pre["Muted_Male_Control"]["JO_B"]),
        "virgin_vs_muted_F_vpoDN": welch_or_exact(f_pre["Virgin_Coupled"]["vpoDN"], f_pre["Muted_Male_Control"]["vpoDN"]),
        "virgin_vs_mated_F_vpoDN": welch_or_exact(f_pre["Virgin_Coupled"]["vpoDN"], f_pre["Mated_Rejected"]["vpoDN"]),
        "virgin_vs_mated_F_aIPg": welch_or_exact(f_pre["Virgin_Coupled"]["aIPg"], f_pre["Mated_Rejected"]["aIPg"]),
        "virgin_vs_mated_F_DNp13": welch_or_exact(f_pre["Virgin_Coupled"]["DNp13"], f_pre["Mated_Rejected"]["DNp13"]),
        "virgin_vs_mated_M_dPR1": welch_or_exact(m_pre["Virgin_Coupled"]["dPR1"], m_pre["Mated_Rejected"]["dPR1"]),
        "virgin_vs_mated_M_vPR6": welch_or_exact(m_pre["Virgin_Coupled"]["vPR6"], m_pre["Mated_Rejected"]["vPR6"]),
        "loom_vs_pre_M_dPR1": welch_or_exact(m_loom["Predator_Loom_Interrupt"]["dPR1"], m_pre["Predator_Loom_Interrupt"]["dPR1"]),
        "loom_vs_pre_M_vPR6": welch_or_exact(m_loom["Predator_Loom_Interrupt"]["vPR6"], m_pre["Predator_Loom_Interrupt"]["vPR6"]),
        "loom_vs_pre_M_GF": welch_or_exact(m_loom["Predator_Loom_Interrupt"]["GF"], m_pre["Predator_Loom_Interrupt"]["GF"]),
        "loom_vs_pre_F_vpoDN": welch_or_exact(f_loom["Predator_Loom_Interrupt"]["vpoDN"], f_pre["Predator_Loom_Interrupt"]["vpoDN"]),
        "loom_vs_pre_F_GF": welch_or_exact(f_loom["Predator_Loom_Interrupt"]["GF"], f_pre["Predator_Loom_Interrupt"]["GF"]),
    }

    # Dyadic time-course cross-correlation (mean song -> mean vpoDN during Virgin_Coupled & Loom)
    ms_loom = trace_m_song["Predator_Loom_Interrupt"].mean(axis=0)
    fv_loom = trace_f_vpo["Predator_Loom_Interrupt"].mean(axis=0)
    r_loom = float(pearsonr(ms_loom[ST0_FRAME:], fv_loom[ST0_FRAME:])[0]) if np.std(ms_loom[ST0_FRAME:]) > 1e-6 and np.std(fv_loom[ST0_FRAME:]) > 1e-6 else 0.0
    if not math.isfinite(r_loom):
        r_loom = 0.0

    # Exact loom abort latency (ms)
    lat_m_dpr1 = _abort_latency_ms(trace_m_dpr1["Predator_Loom_Interrupt"].mean(axis=0), float(np.mean(m_pre["Predator_Loom_Interrupt"]["dPR1"])))
    lat_m_vpr6 = _abort_latency_ms(trace_m_vpr6["Predator_Loom_Interrupt"].mean(axis=0), float(np.mean(m_pre["Predator_Loom_Interrupt"]["vPR6"])))
    lat_f_vpo = _abort_latency_ms(trace_f_vpo["Predator_Loom_Interrupt"].mean(axis=0), float(np.mean(f_pre["Predator_Loom_Interrupt"]["vpoDN"])))

    # Pre-registered verdict gates
    g_couple = stats["virgin_vs_muted_F_vpoDN"]["p"] < 0.05 and stats["virgin_vs_muted_F_vpoDN"]["diff"] > 0
    g_mated = stats["virgin_vs_mated_F_vpoDN"]["p"] < 0.05 and stats["virgin_vs_mated_F_vpoDN"]["diff"] > 0
    g_loom_m = stats["loom_vs_pre_M_dPR1"]["p"] < 0.05 and stats["loom_vs_pre_M_dPR1"]["diff"] < 0 and stats["loom_vs_pre_M_GF"]["diff"] > 50
    g_loom_f = stats["loom_vs_pre_F_GF"]["diff"] > 20
    n_pass = sum([g_couple, g_mated, g_loom_m, g_loom_f])
    status = "PASS" if n_pass == 4 else ("PARTIAL" if n_pass >= 2 else "NO_GO")

    verdict = {
        "STATUS": status,
        "GATES_PASSED": f"{n_pass}/4",
        "G1_ACOUSTIC_COUPLING_VPO_PASS": bool(g_couple),
        "G2_VIRGIN_VS_MATED_VPO_PASS": bool(g_mated),
        "G3_LOOM_ABORTS_MALE_SONG_PASS": bool(g_loom_m),
        "G4_LOOM_TRIGGERS_FEMALE_GF_PASS": bool(g_loom_f),
        "DYADIC_LOOM_SONG_VPO_R": round(r_loom, 4),
        "ABORT_LATENCY_MS": {"male_dPR1": lat_m_dpr1, "male_vPR6": lat_m_vpr6, "female_vpoDN": lat_f_vpo},
        "PEAK_VRAM_MB": round(peak_vram_mb, 1),
    }

    save_json_finite({
        "experiment": "exp_v5_02_dual_283k_brain_dyad",
        "milestone": "V5.2",
        "total_neurons_coupled": int(n_m + n_f),
        "male_neurons": int(n_m),
        "female_neurons": int(n_f),
        "n_dyads_per_cond": n_tot,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "rin_meta": rin_meta,
        "male_rosters": {k: int(len(v)) for k, v in ro_m.items()},
        "female_rosters": {k: int(len(v)) for k, v in ro_f.items()},
        "summary": summary,
        "stats": stats,
        "traces_mean": {
            c: {
                "m_song_hz": [round(float(x), 2) for x in trace_m_song[c].mean(axis=0)],
                "m_dPR1_hz": [round(float(x), 2) for x in trace_m_dpr1[c].mean(axis=0)],
                "m_vPR6_hz": [round(float(x), 2) for x in trace_m_vpr6[c].mean(axis=0)],
                "f_JO_B_hz": [round(float(x), 2) for x in trace_f_job[c].mean(axis=0)],
                "f_vpoDN_hz": [round(float(x), 2) for x in trace_f_vpo[c].mean(axis=0)],
            }
            for c in CONDS
        },
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"\n[V5.2] VERDICT={verdict} | wall={time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
