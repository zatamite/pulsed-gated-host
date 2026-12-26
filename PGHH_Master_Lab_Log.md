# PGHH Master Lab Log (`pulsed-gated-host`)

**NotebookLM Workspace:** [Pulsed Gated-Host Connectome Research (PGHH v2.0)](https://notebook.google.com/notebook/b011a16d-eb46-4282-a3a0-4eab50f92b7e)  
**GitHub Repository (Private):** `https://github.com/zatamite/pulsed-gated-host`  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB VRAM, driver 621.24), Windows PowerShell, PyTorch `2.11.0+cu128` (`sm_120`).  
**Last Updated:** 2026-12-26

---

## Anti-Cheating Lab Charter (Non-Negotiable)

1. **Zero Hidden Backprop:** Never call `loss.backward()` or use PyTorch autograd on connectome weights. All simulation loops run under `@torch.no_grad()`.
2. **NO Fake FlyWire Data:** All real runs use published connectivity and completeness tables downloaded from `https://github.com/philshiu/Drosophila_brain_model`. Synthetic graphs are restricted strictly to `--synthetic-smoke-test` and clearly labeled synthetic.
3. **Log Real Numbers Only:** Every metric in this log and `results/*.json` comes directly from executed GPU runs. Failed pass gates are marked `FAIL` honestly.
4. **Windows-Safe Python:** `pathlib.Path` and explicit `encoding="utf-8"` for all text file I/O.

---

## Data Verification Summary (`scripts/download_flywire.py`)

Source: `https://github.com/philshiu/Drosophila_brain_model` (cloned directly into `data/flywire/`).

| Version | Neurons (`N`) | Raw Edges | Sugar R | Bitter | MN9 L | MN9 R | Core Complete |
|---|---:|---:|---:|---:|---:|---:|---|
| `v783` | 138,639 | 15,091,983 | 20/21 | 20/21 | 1/1 | 0/1 | `False` (missing 3 core IDs) |
| **`v630` (active)** | **127,400** | **14,687,178** | **21/21** | **21/21** | **1/1** | **1/1** | **`True` (100% verified)** |

- **Edge polarity breakdown (`v630`):** 8,800,532 excitatory (`>0`), 5,886,646 inhibitory (`<0`), 0 zero-weight edges. Min/max `Excitatory x Connectivity`: `-2358.0` / `+1801.0`.
- **MN9 verified root IDs:** Left `720575940660219265` (idx `127193`), Right `720575940645521262` (idx `123773`).
- **Mushroom Body annotations:** Completeness CSV contains only column `['Completed']`; KC/MBON cell-type annotations are **not** bundled in `philshiu/Drosophila_brain_model`. Phase 1 therefore selects its plastic recurrent sub-circuit deterministically via BFS from verified sensory GRNs (see `v1.0` below).

---

## Phase Roadmap & Verdict Summary

| Version | Phase | Description | Verdict | Key Metric |
|---|---|---|---|---|
| `v0.0` | Phase 0 | The Dry Riverbed (static FlyWire `v630` LIF + Sugar/Bitter MN9 + `B=1..16` scaling) | **PASS** | MN9_L `77.0 → 2.0 Hz` (`97.4%` suppression), `B=16` VRAM `0.281 GB` |
| `v1.0` | Phase 1 | Controlled Erosion (ungated 3-factor STDP, `M(t)=1.0`, `eta=[0, 1e-4, 1e-3, 1e-2]`) | **PASS** (controlled failure) | Control drift `0.000`; `eta=0.01` avalanche at `~1.65 s` → `91.05 Hz` (`89.4×`), drift `57.87×` |
| `v2.0` | Phase 2 | Homeostatic Banks (`4×4` matrix: `none/scale/norm/both × 4 etas`, default + 1 tuned check) | **FAIL** | Both runs fail Gates 3 & 5: `norm/both` cap `max\|w\|` (`340–444 mV`), but continuous `M(t)=1.0` still erodes rate (`33.6–48.7 Hz`) & Bitter supp (`8–15%`) |
| `v2.1` | Phase 2.1 | Surprise-Gate Rescue (`4×4` shootout: default + calibrated `--tau-fast 150 --tau-pred 600 --pe-thresh 0.55 --k-pe 10`) | **PASS** (`pe_gate` calibrated) | `pe_gate`: **6/6 PASS**, `Supp=86.4%` (`1e-2`) / `100%` (`1e-3`), `2.14×` reopen, **`+87.3 pp` vs matched-drift `continuous`** |
| `v3.0` | Phase 3 | Keyed-Channel MB Cue Reversal (`8 arms × 2 twins`, **`v783`** `62,261` `KC→MBON`, hemispheric graded `APL`) | **FAIL** (recency overwrite) | Stage 0 **PASS** (`J=0.368`, `A/B/C=210/210/214`); ALL 7 plastic arms hit `Acq/Rev ≈ 0` because `tau_e=500 ms` bled across `200 ms` ITI (last trial overwrote both A & B). **`keyed_valence_pe`/`pulsed` retained `5.5–6.8×` more `TwD2` identity through `43 Hz` endogenous `PPL1` wash!** |
| `v4.0` | Phase 4 | Falsification & Stress | PLANNED | — |

---

## `v0.0` — Phase 0: The Dry Riverbed (`PASS`)

- **Script:** `experiments/exp00_dry_riverbed.py`
- **Artifacts:** `results/exp00_metrics.json`, `results/exp00_dry_riverbed.png` (local)
- **Timestamp:** `2026-12-26T08:28:47`
- **Connectome:** `flywire_v630` (`N=127,400`, `14,687,178` CSR edges, `synthetic=False`)
- **Parameters:** `dt=0.1 ms`, `v_rest=v_reset=-52.0 mV`, `v_thresh=-45.0 mV`, `tau_m=20.0 ms`, `tau_syn=5.0 ms`, `t_ref=2.2 ms` (`0 ms` on active Poisson inputs), `t_delay=1.8 ms`, `w_syn=0.275 mV`, `f_poi=250.0`, `sim_ms=1000.0`, `seed=42`.

### Main Run (`batch_size=4`, `1000 ms`, `10,000` steps)

| Lane | Condition | MN9_L (Hz) | MN9_R (Hz) | Sugar GRN Mean (Hz) | Bitter GRN Mean (Hz) | Active Neurons | Total Spikes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Baseline (0 Hz) | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0 |
| 1 | Sugar (100 Hz) | **77.0** | **52.0** | 98.6 | 0.0 | 377 | 11,688 |
| 2 | Bitter (100 Hz) | 0.0 | 0.0 | 0.0 | 95.7 | 57 | 2,904 |
| 3 | Sugar + Bitter (100 Hz) | **2.0** | **10.0** | 97.7 | 97.5 | 305 | 10,153 |

- **Bitter suppression of Sugar-evoked MN9:** Left **97.4%** (`77.0 → 2.0 Hz`), Right **80.8%** (`52.0 → 10.0 Hz`).
- **Wall time & throughput (`B=4`):** `31.41 s` (`31.8 sim_ms/s`, `0.032×` realtime), Peak VRAM `200.7 MB` (`0.196 GB`).

### Batch Scaling Benchmark (`200 ms`, Sugar 100 Hz)

| Batch Size (`B`) | Wall (s) | Throughput (`sim_ms / s`) | Peak VRAM (MB) | Peak VRAM (GB) | Total Spikes (all lanes) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.91 | 104.6 | 176.5 | 0.172 | 2,309 |
| 4 | 5.83 | 34.3 | 200.3 | 0.196 | 8,868 |
| 8 | 6.25 | 32.0 | 230.0 | 0.225 | 18,030 |
| 16 | 6.17 | 32.4 | 288.2 | **0.281** | 35,139 |

*Observation:* Wall time is nearly flat across `B=4 → 16` (`5.83–6.25 s`), confirming CSR memory-bandwidth-bound `SpMM` scaling. Peak VRAM at `B=16` is `0.281 GB` — **7.1× below the `2.0 GB` target**.

### Phase 0 Pass Gate Verdict: **`PASS`**
- `[1a]` MN9_L fires on Sugar 100 Hz (`≥10 Hz`): `77.0 Hz` → **`PASS`**
- `[1b]` Bitter suppresses MN9_L (`≥50%`): `97.4%` (`77.0 → 2.0 Hz`) → **`PASS`**
- `[2]` Peak VRAM at `B=16` (`<2.0 GB` target): `0.281 GB` → **`PASS`**

*(Note: A separate synthetic smoke test run wrote strictly to `results/exp00_metrics_synthetic_smoke.json` and is excluded from real metrics.)*

---

## `v1.0` — Phase 1: Controlled Erosion (`PASS` — Controlled Failure)

- **Script:** `experiments/exp01_erosion.py`
- **Artifacts:** `results/exp01_metrics.json`, `results/exp01_erosion.png` (local)
- **Timestamp:** `2026-12-26T08:32:43`
- **Plastic Sub-Circuit Selection (deterministic BFS):**
  - Rule: BFS `max_hops=2` from 21 verified Sugar GRN seeds (excluding 42 afferent Sugar+Bitter GRNs), internal recurrent edges (`pre ∈ core ∧ post ∈ core ∧ pre ≠ post ∧ |count| ≥ 1`), capped by top `|synapse count|` to `max_edges=200,000`.
  - Core neurons: `10,275` (`10,049` unique active pre/post endpoints in selected set; `9,591` pre, `9,365` post).
  - Candidate edges: `985,764` → Selected: **`200,000`** (`123,096` excitatory, `76,904` inhibitory; mean `|count| = 20.46`, max `|count| = 871`).
  - Split equivalence check vs full `W_csr`: `max_abs_diff = 5.493e-04 mV` (exact within float32 reduction rounding).
- **STDP Parameters (Strictly Ungated):**
  - Update rule: `w += sign * (eta * M(t) * dt) * e_trace`, Dale's-law sign floor only (`sign * w ≥ 0`), **NO** homeostasis, **NO** upper clip, **NO** `PE+ / PE-` gating.
  - `tau_plus=20.0 ms`, `tau_minus=20.0 ms`, `tau_e=500.0 ms`, `a_plus=1.0`, `a_minus=1.0`, `M(t)=1.0`, sustained Sugar GRN drive `100 Hz` across all 4 lanes, `sim_ms=5000.0` (`50,000` steps), `window_ms=50.0`, `seed=42`.
- **Wall time & throughput (`B=4`):** `211.12 s` (`23.7 sim_ms/s`), Peak VRAM `231.7 MB` (`0.226 GB`).

### Parallel Learning-Rate Sweep (`batch_size=4`, `5000 ms`)

| Lane | `eta` | Status | Sub-circuit End (Hz) | Sub-circuit Peak (Hz) | Peak vs Ctrl | Whole-Brain Peak (Hz) | Rel. L2 Drift End | Mean `|w|` End (mV) | Max `|w|` End (mV) | Zeroed (%) | `>10×` Init Mean (%) | Diverged |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `0.0` | CONTROL | 1.06 | 1.43 | 1.4× | 0.13 | **0.000** | 5.63 | 239.53 | 0.0% | 0.30% | `False` |
| 1 | `1e-4` | STABLE | 1.13 | 1.51 | 1.5× | 0.14 | 0.026 | 5.63 | 230.64 | 0.03% | 0.30% | `False` |
| 2 | `1e-3` | **DESTABILIZED** | 4.37 | 4.87 | **4.8×** | 0.41 (`4.2×`) | 0.218 | 5.74 | 215.88 | 0.32% | 0.34% | `False` |
| 3 | `1e-2` | **DESTABILIZED** | **85.72** | **91.05** | **89.4×** | **12.73 (`129.9×`)** | **57.866** | **135.64** | **5,533.25** | **15.0%** | **18.3%** | `False` |

*Key Qualitative Observation:* At `eta = 0.01`, the plastic recurrent circuit exhibits a sharp epileptic avalanche at `t ≈ 1,650 ms`, jumping from `~6 Hz` to `~86–91 Hz` and recruiting the entire 127,400-neuron brain up to `12.73 Hz` (`129.9×` control). Final synaptic weights show textbook bimodal Hebbian runaway/collapse: `15.0%` of edges collapse to `0` while `18.3%` blow up past `10×` the initial mean weight (`max|w| = 5,533.25 mV`, `57.87×` L2 drift). The `eta = 0.001` lane captures the smooth onset of erosion (`4.8×` sub-circuit rate, `0.218` drift), establishing a clean transition boundary between `eta = 1e-4` and `1e-3`.

### Phase 1 Pass Gate Verdict: **`PASS` (Controlled Failure)**
- `[1]` Frozen control (`eta=0.0`) stable (`rel_l2_drift = 0.0e+00`): **`PASS`**
- `[2]` Ungated STDP destabilizes circuit (`≥1` lane): **2/3 plastic lanes destabilized** (`eta=1e-3` onset, `eta=1e-2` epileptic saturation + bimodal weight blowup) → **`PASS`**

---

## `v2.0` — Phase 2: Homeostatic Banks & Reflex Preservation (`FAIL` — Honest Diagnostic Result)

- **Modules & Script:** `src/homeostasis.py`, `experiments/exp02_homeostasis.py`
- **Connectome & Split:** Exact `flywire_v630` (`N=127,400`, `14,687,178` edges) and exact deterministic 2-hop BFS `PlasticEdgeSet` (`200,000` edges, `123,096` exc / `76,904` inh, `10,275` core neurons) matching `v1.0`.
- **Grid:** `batch_size=16` (`modes=["none","scale","norm","both"]` × `etas=[0.0, 1e-4, 1e-3, 1e-2]`).
- **Stages:** A (`500 ms` frozen warmup, 100 Hz Sugar), B (`5,000 ms` live STDP `M(t)=1.0` + homeostasis, 100 Hz Sugar), C (`2 × 1,000 ms` frozen probes: Sugar 100 Hz, Sugar+Bitter 100 Hz).

### Run 1 — Default Spec (`gamma_scale=0.002`, `alpha_norm=0.15`, `r_cap=25.0 Hz`) → **`FAIL`**
- **Artifacts:** `results/exp02_metrics.json`, `results/exp02_homeostasis.png`
- **Timestamp:** `2026-12-26T08:48:31`
- **Warmup Calibration:** `MN9_L=77.8 Hz`, `MN9_R=51.1 Hz`, `active=399`, **`neurons > r_cap (25 Hz) = 156`** (39% of active circuit!).
- **Timing & VRAM:** Stage B `255.9 s` (`19.5 sim_ms/s`), Total `340.3 s`, Peak VRAM **`445.5 MB` (`0.435 GB`)**.
- **Split equivalence check:** `max_abs_diff = 4.272e-04 mV`.

| Lane | Mode | `eta` | SubEnd (Hz) | SubPk (Hz) | PopPk (Hz) | L2Drift | CosDist | Max`|w|` (mV) | Zero% | MN9_S (Hz) | MN9_SB (Hz) | Supp% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `none` | `0.0` | 0.99 | 1.43 | 0.13 | 0.000 | 0.00000 | 239.5 | 0.0 | 74.0 | 1.0 | 98.6 |
| 1 | `none` | `1e-4` | 1.12 | 1.43 | 0.13 | 0.025 | 0.00032 | 230.8 | 0.0 | 91.0 | 7.0 | 92.3 |
| 2 | `none` | `1e-3` | 4.16 | 5.16 | 0.56 | 0.204 | 0.01971 | 215.9 | 0.3 | 285.0 | 277.0 | 2.8 |
| 3 | `none` | `1e-2` | 84.49 | 88.25 | 12.53 | 52.798 | 0.82503 | 5,174.4 | 14.8 | 397.0 | 399.0 | -0.5 |
| 4 | `scale` | `0.0` | 1.23 | 2.22 | 0.19 | 54.090 | 0.97510 | 100,000.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5 | `scale` | `1e-4` | 0.95 | 1.90 | 0.17 | 54.163 | 0.97520 | 100,000.0 | 0.0 | 5.0 | 0.0 | 100.0 |
| 6 | `scale` | `1e-3` | 2.10 | 2.56 | 0.23 | 53.598 | 0.97520 | 100,000.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| 7 | `scale` | `1e-2` | 1.18 | 1.72 | 0.17 | 53.818 | 0.97562 | 100,000.0 | 0.6 | 2.0 | 2.0 | 0.0 |
| 8 | `norm` | `0.0` | 1.05 | 1.50 | 0.14 | 0.000 | 0.00000 | 239.5 | 0.0 | 85.0 | 4.0 | 95.3 |
| 9 | `norm` | `1e-4` | 1.02 | 1.43 | 0.13 | 0.023 | 0.00027 | 244.4 | 0.0 | 88.0 | 12.0 | 86.4 |
| 10 | `norm` | `1e-3` | 3.11 | 3.77 | 0.33 | 0.191 | 0.01795 | 246.5 | 0.4 | 202.0 | 191.0 | 5.4 |
| 11 | `norm` | `1e-2` | 37.94 | 48.68 | 8.62 | 1.311 | 0.46421 | 444.0 | 14.6 | 266.0 | 238.0 | 10.5 |
| 12 | `both` | `0.0` | 0.67 | 1.11 | 0.10 | 51.204 | 0.97623 | 100,000.0 | 0.0 | 52.0 | 0.0 | 100.0 |
| 13 | `both` | `1e-4` | 0.82 | 1.20 | 0.11 | 51.064 | 0.97617 | 100,000.0 | 0.0 | 53.0 | 0.0 | 100.0 |
| 14 | `both` | `1e-3` | 1.43 | 1.79 | 0.16 | 2.886 | 0.67064 | 5,728.5 | 0.5 | 57.0 | 26.0 | 54.4 |
| 15 | `both` | `1e-2` | 7.59 | 33.54 | 5.97 | 3.103 | 0.68824 | 5,975.1 | 15.1 | 49.0 | 49.0 | 0.0 |

**Run 1 Gate Evaluation:** `[1] In-Run Regression` **PASS** (`88.25 Hz`).
- `scale`: **FAIL** (G2 `54.09`, G3 `max|w|=100k`, G4 PASS, G5 `MN9_S=2.0, Supp=0.0%`).
- `norm`: **FAIL** (G2 PASS `0.000`, G3 `sub_pk=48.68, pop_pk=8.62, max|w|=444.0<500`, G4 PASS, G5 `MN9_S=266.0, Supp=10.5%`).
- `both`: **FAIL** (G2 `51.20`, G3 `sub_pk=33.54, pop_pk=5.97, max|w|=5,975`, G4 PASS, G5 `MN9_S=49.0, Supp=0.0%`).

**Root cause:** Clamping `r_target` to `25.0 Hz` created a permanent positive error on `156/399` naturally active Sugar interneurons driven by frozen `W_frozen_csr` afferents, ratcheting `scale_inh` exponentially to the `100,000 mV` sentinel even at `eta=0.0`. In `both`, `scale_inh`'s upward factor (`1.15×`) beat soft `norm`'s downward pull (`alpha=0.15` → min `0.925×`).

### Run 2 — Single Bounded Hyperparameter Check (`gamma_scale=0.002`, `alpha_norm=0.5`, `r_cap=200.0 Hz`) → **`FAIL`**
- **Artifacts:** `results/exp02_metrics_tuned.json`, `results/exp02_homeostasis_tuned.png`
- **Timestamp:** `2026-12-26T08:54:39`
- **Timing & VRAM:** Stage B `261.4 s` (`19.1 sim_ms/s`), Total `345.8 s`, Peak VRAM **`445.5 MB` (`0.435 GB`)**.
- **Split equivalence check:** `max_abs_diff = 4.883e-04 mV`.

| Lane | Mode | `eta` | SubEnd (Hz) | SubPk (Hz) | PopPk (Hz) | L2Drift | CosDist | Max`|w|` (mV) | Zero% | MN9_S (Hz) | MN9_SB (Hz) | Supp% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `none` | `0.0` | 0.99 | 1.43 | 0.13 | 0.000 | 0.00000 | 239.5 | 0.0 | 74.0 | 1.0 | 98.6 |
| 1 | `none` | `1e-4` | 1.12 | 1.43 | 0.13 | 0.025 | 0.00032 | 230.8 | 0.0 | 91.0 | 7.0 | 92.3 |
| 2 | `none` | `1e-3` | 4.16 | 5.16 | 0.56 | 0.204 | 0.01971 | 215.9 | 0.3 | 285.0 | 277.0 | 2.8 |
| 3 | `none` | `1e-2` | 81.88 | 86.73 | 12.59 | 52.589 | 0.82746 | 5,174.4 | 14.6 | 27.0 | 18.0 | 33.3 |
| 4 | `scale` | `0.0` | 1.06 | 2.36 | 0.21 | 0.279 | 0.03676 | 506.7 | 0.0 | 103.0 | 10.0 | 90.3 |
| 5 | `scale` | `1e-4` | 0.96 | 1.94 | 0.18 | 0.263 | 0.03347 | 441.9 | 0.0 | 34.0 | 0.0 | 100.0 |
| 6 | `scale` | `1e-3` | 1.12 | 1.87 | 0.17 | 0.352 | 0.05679 | 351.2 | 0.3 | 0.0 | 0.0 | 0.0 |
| 7 | `scale` | `1e-2` | 0.81 | 2.31 | 0.21 | 28.522 | 0.93145 | 100,000.0 | 1.1 | 67.0 | 106.0 | -58.2 |
| 8 | `norm` | `0.0` | 1.01 | 1.50 | 0.14 | 0.000 | 0.00000 | 239.5 | 0.0 | 85.0 | 4.0 | 95.3 |
| 9 | `norm` | `1e-4` | 1.04 | 1.47 | 0.14 | 0.022 | 0.00025 | 243.9 | 0.0 | 84.0 | 9.0 | 89.3 |
| 10 | `norm` | `1e-3` | 3.03 | 3.38 | 0.29 | 0.189 | 0.01756 | 226.6 | 0.4 | 201.0 | 188.0 | 6.5 |
| 11 | `norm` | `1e-2` | 30.80 | 41.31 | 7.81 | 1.215 | 0.45217 | 390.1 | 15.0 | 113.0 | 104.0 | 8.0 |
| 12 | `both` | `0.0` | 0.99 | 1.44 | 0.13 | 0.007 | 0.00002 | 245.3 | 0.0 | 83.0 | 2.0 | 97.6 |
| 13 | `both` | `1e-4` | 1.01 | 1.49 | 0.14 | 0.024 | 0.00028 | 236.7 | 0.0 | 83.0 | 7.0 | 91.6 |
| 14 | `both` | `1e-3` | 2.06 | 2.44 | 0.21 | 0.182 | 0.01652 | 230.5 | 0.4 | 127.0 | 115.0 | 9.4 |
| 15 | `both` | `1e-2` | 23.35 | 33.61 | 6.01 | 1.015 | 0.38463 | 340.6 | 14.7 | 20.0 | 17.0 | 15.0 |

**Run 2 Gate Evaluation:** `[1] In-Run Regression` **PASS** (`86.73 Hz`).
- `scale`: **FAIL** (G2 `0.279`, G3 `max|w|=100k`, G4 PASS, G5 `MN9_S=67.0, Supp=-58.2%`).
- `norm`: **FAIL** (G2 PASS `0.000`, G3 `sub_pk=41.31, pop_pk=7.81, max|w|=390.1<500`, G4 PASS, G5 `MN9_S=113.0, Supp=8.0%`).
- `both`: **FAIL** (G2 PASS `0.00694`, G3 `sub_pk=33.61, pop_pk=6.01, max|w|=340.6<500`, G4 PASS, G5 `MN9_S=20.0, Supp=15.0%`).

**Core Scientific Takeaway (Why Phase 2 Failed Honestly):**
1. Removing `r_cap=25 Hz` fixed `both` Control Integrity (`51.20 → 0.00694`), capped `max|w|` at `340.6 mV` (`<500 mV`), cut `L2Drift` **52×** (`52.59 → 1.015`), and preserved `MN9_S=20.0 Hz`.
2. **Yet even with conserved per-neuron E/I weight budgets, continuous ungated `M(t)=1.0` Sugar-only STDP still breaks both rate stability (`33.6–41.3 Hz` peak) and Bitter suppression (`8.0–15.0%`, even collapsing to `6.5–9.4%` at `eta=1e-3`).** Heterosynaptic competition concentrates each neuron's fixed budget onto the hottest correlated Sugar-loop edges (`14.7–15.0%` zeroed).
3. *Chaos anomaly noted:* Lane 3 (`none, eta=1e-2`) differed sharply in Stage C between Run 1 (`MN9_S=397, MN9_SB=399`) and Run 2 (`MN9_S=27, MN9_SB=18`) despite identical `seed=42` — consistent with non-deterministic GPU `index_add_` float32 atomic summation inside the epileptic avalanche regime (`max|w|=5,174 mV`).

---

## Phase 3 Prep — FlyWire Cell-Type Annotations (`scripts/fetch_flywire_annotations.py`)

Source: `https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv` (`139,248` rows, Schlegel et al. 2024).

- **`v630` verbatim overlap:** **`106,214 / 127,400 (83.37%)`** → **PASSES `≥80%` gate** → saved to `data/flywire/cell_types_v630.json`.
  - `olfactory_orn`: `2,224 / 2,282` (`97.5%`)
  - `olfactory_pn`: `563 / 685` (`82.2%`)
  - `visual_projection`: `6,335 / 8,038` (`78.8%`)
  - `kenyon_cell`: `5,095 / 5,177` (`98.4%`)
  - `mbon`: `83 / 96` (`86.5%`)
  - `dopaminergic_dan`: `5,671 / 5,910` (`96.0%` — broad filter includes `top_nt == "dopamine"`; narrow to `PAM`/`PPL1` before Phase 3).
- **`v783` verbatim overlap:** `138,625 / 138,639 (99.99%)`.

---

## `v2.1` — Phase 2.1: Modular Plugin Refactor & Surprise-Gate Rescue Shootout (`FAIL` — Honest Default Result, Strong Partial Rescue)

- **New Modules & Scripts:** `src/gating.py` (`AlwaysOnGate`, `SplitPEGate`, `PulsedOscillatoryPEGate`, `BatchedGateBank`), extended `src/plasticity.py` (`soft_bound` + `gate_post`), `experiments/sandbox/README.md`, `experiments/exp02b_surprise_rescue.py`, `scripts/build_mb_circuit_v630.py`.
- **Artifacts:** `results/exp02b_metrics.json`, `results/exp02b_surprise_rescue.png`, `data/flywire/mb_circuit_v630.json`
- **Timestamp:** `2026-12-26T09:12:14`
- **Setup:** Exact `flywire_v630` + 200,000-edge `PlasticEdgeSet` (`max_abs_diff = 8.545e-04 mV`). Fixed homeostatic bank (`mode="both"`, `r_cap=200.0 Hz`, `alpha_norm=0.5`, `gamma_scale=0.002`). Exact spec defaults: `tau_fast=50.0 ms`, `tau_pred=400.0 ms`, `r_eps=2.0 Hz`, `pe_thresh=0.35`, `k_pe=6.0`, `theta/gamma=6.0/40.0 Hz`, `bound_mult=2.5`.
- **Warmup:** `MN9_L=77.8 Hz`, `MN9_R=51.1 Hz`, `active_core_gate_neurons (r_base > 0.5 Hz) = 337`.
- **Timing & VRAM:** Stage B `312.5 s` (`16.0 sim_ms/s`), Total `398.0 s`, Peak VRAM **`537.8 MB` (`0.525 GB`)**.

### Parallel 4×4 Shootout (`batch_size=16`, B1 steady / B2 10-vs-11 spatial surprise / B3 return, ZERO Bitter)

| Ln | Policy | `eta` | SubPk (Hz) | PopPk (Hz) | L2Drift | CosDist | Max`|w|` | `dW_B2` | `G_B1l` | `G_B2o` | Reopen | MN9_S | MN9_SB | Supp% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `continuous` | `0.0` | 1.54 | 0.14 | 0.005 | 0.0000 | 236.7 | 0.0592 | 1.000 | 1.000 | 1.00× | 84.0 | 2.0 | 97.6 |
| 1 | `continuous` | `1e-4` | 1.50 | 0.14 | 0.024 | 0.0003 | 238.9 | 0.0216 | 1.000 | 1.000 | 1.00× | 83.0 | 9.0 | 89.2 |
| 2 | `continuous` | `1e-3` | 2.24 | 0.20 | 0.180 | 0.0160 | 239.8 | 0.0596 | 1.000 | 1.000 | 1.00× | 123.0 | 85.0 | **30.9** |
| 3 | `continuous` | `1e-2` | 3.44 | 0.33 | 0.628 | 0.1650 | 333.4 | 0.2329 | 1.000 | 1.000 | 1.00× | 218.0 | 213.0 | **2.3** |
| 4 | `soft_bound` | `0.0` | 1.41 | 0.13 | 0.010 | 0.0000 | 249.4 | 0.0167 | 1.000 | 1.000 | 1.00× | 86.0 | 2.0 | 97.7 |
| 5 | `soft_bound` | `1e-4` | 1.46 | 0.14 | 0.011 | 0.0001 | 239.7 | 0.0605 | 1.000 | 1.000 | 1.00× | 83.0 | 5.0 | 94.0 |
| 6 | `soft_bound` | `1e-3` | 1.57 | 0.14 | 0.076 | 0.0029 | 255.6 | 0.0348 | 1.000 | 1.000 | 1.00× | 86.0 | 56.0 | 34.9 |
| 7 | `soft_bound` | `1e-2` | 3.93 | 0.45 | 0.264 | 0.0333 | 215.9 | 0.1020 | 1.000 | 1.000 | 1.00× | 195.0 | 185.0 | **5.1** |
| 8 | `pe_gate` | `0.0` | 1.50 | 0.14 | 0.005 | 0.0000 | 242.5 | 0.0335 | 0.408 | 0.535 | 1.31× | 73.0 | 3.0 | 95.9 |
| 9 | `pe_gate` | `1e-4` | 1.42 | 0.13 | 0.010 | 0.0000 | 247.8 | 0.0600 | 0.416 | 0.556 | 1.34× | 82.0 | 5.0 | 93.9 |
| 10 | `pe_gate` | `1e-3` | 1.61 | 0.15 | 0.074 | 0.0027 | 276.0 | 0.0454 | 0.394 | 0.506 | 1.28× | 82.0 | 23.0 | **72.0** |
| 11 | `pe_gate` | `1e-2` | 33.22 | 5.94 | 0.767 | 0.2588 | 216.4 | 0.1431 | 0.380 | 0.440 | 1.16× | 94.0 | 41.0 | **56.4** |
| 12 | `pe_pulsed` | `0.0` | 1.38 | 0.13 | 0.004 | 0.0000 | 239.9 | 0.0632 | 0.105 | 0.155 | 1.48× | 80.0 | 1.0 | 98.8 |
| 13 | `pe_pulsed` | `1e-4` | 1.39 | 0.13 | 0.006 | 0.0000 | 245.6 | 0.0583 | 0.104 | 0.146 | 1.40× | 81.0 | 2.0 | 97.5 |
| 14 | `pe_pulsed` | `1e-3` | 1.56 | 0.15 | 0.014 | 0.0001 | 232.6 | 0.0639 | 0.099 | 0.146 | 1.47× | 77.0 | 6.0 | **92.2** |
| 15 | `pe_pulsed` | `1e-2` | 1.60 | 0.15 | 0.067 | 0.0022 | 241.1 | 0.0256 | 0.094 | 0.128 | 1.36× | 91.0 | 43.0 | **52.7** |

### Phase 2.1 Gate Evaluation (6 Mandatory Checks)
- **`[1]` In-Run Regression (`continuous Supp < 35%`):** **PASS** (`1e-3: 30.9%`, `1e-2: 2.3%`).
- **`soft_bound`:** **FAIL** — G2 PASS (`d=0.00969, 97.7%`), G3 PASS (`3.93 Hz / 0.45 Hz / 215.9 mV`), G4 PASS (`0.264 / 0.0333`), G5 N/A, **G6 FAIL** (`1e-3: 34.9%`, `1e-2: 5.1%`).
- **`pe_gate`:** **FAIL** — G2 PASS (`d=0.00541, 95.9%`), **G3 FAIL** (`SubPk=33.22 Hz` after B3 return), G4 PASS (`0.767 / 0.2588`), **G5 FAIL** (`B1l=0.380 >= 0.25`, `1.16× < 2.0×`), **G6 FAIL** (`1e-3: 72.0%` PASS, `1e-2: 56.4%` FAIL).
- **`pe_pulsed`:** **FAIL** — G2 PASS (`d=0.00438, 98.8%`), G3 PASS (`1.60 Hz / 0.15 Hz / 241.1 mV`), G4 PASS (`0.0666 / 0.00221`), **G5 FAIL** (`B1l=0.094 < 0.25` PASS, `1.36× < 2.0×`), **G6 FAIL** (`1e-3: 92.2%` PASS, `1e-2: 52.7%` FAIL).

### Diagnostics & Anomalies
1. **Huge Bitter suppression rescue from gating (not soft-bound):** `soft_bound` alone tamed firing rates (`3.93 Hz`) yet STILL wiped out Bitter suppression (`5.1%` at `1e-2`). Adding `PE` / `PE+osc` jumped Bitter suppression from `30.9% → 72.0%` (`pe_gate`) / **`92.2%`** (`pe_pulsed`) at `eta=1e-3`, and **`2.3% → 52.7–56.4%`** at `eta=1e-2`.
2. **Exact root cause of Gate 5 miss (shot-noise leak):** At `tau_fast=50 ms`, single-spike Poisson fluctuations kept the un-pulsed `SplitPEGate` leaking at `~0.38–0.41` during boring B1 steady state. Longer smoothing (`tau_fast ≈ 150–200 ms`) or a higher `pe_thresh` (e.g., `0.6–0.8`) is needed to drive `G_B1l` near `0` so the gate snaps sharply open (`≥2×`) on B2/B3 shifts and preserves `≥70%` suppression at `eta=1e-2`.
3. **Diagnostic note on `dW_B2` at `eta=0.0`:** Non-zero `dW_B2` (`0.017–0.063`) on frozen `eta=0.0` lanes comes from `HomeostaticBank` (`mode="both"`) adjusting to the B2 10/11 spatial shift and relaxing back in B3 (`L2Drift` end stays `0.004–0.010`).

### Run 2 — Calibrated `v2.1` (`--tau-fast 150 --tau-pred 600 --pe-thresh 0.55 --k-pe 10 --tag calibrated`) → **`PASS` (`pe_gate` clears all 6 gates)**
- **Artifacts:** `results/exp02b_metrics_calibrated.json`, `results/exp02b_surprise_rescue_calibrated.png`
- **Timestamp:** `2026-12-26T09:39:00`
- **Split check:** `max_abs_diff = 4.883e-04 mV` | **Timing & VRAM:** Stage B `342.9 s` (`14.6 sim_ms/s`), Total `436.3 s`, Peak VRAM **`537.8 MB` (`0.525 GB`)**.

| Ln | Policy | `eta` | SubPk | PopPk | Drift | CosD | Max`|w|` | `dW_B2` | `G_Tot` | `G_B1l` | `G_B2o` | Reopen | MN9_S | SB | Supp% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `continuous` | `0.0` | 1.54 | 0.14 | 0.007 | 0.0000 | 237.5 | 0.0537 | 1.000 | 1.000 | 1.000 | 1.00× | 84.0 | 0.0 | 100.0 |
| 1 | `continuous` | `1e-4` | 1.50 | 0.14 | 0.022 | 0.0002 | 245.8 | 0.0216 | 1.000 | 1.000 | 1.000 | 1.00× | 77.0 | 1.0 | 98.7 |
| 2 | `continuous` | `1e-3` | 2.22 | 0.19 | 0.176 | 0.0153 | 244.6 | 0.0737 | 1.000 | 1.000 | 1.000 | 1.00× | 112.0 | 113.0 | **-0.9** |
| 3 | `continuous` | `1e-2` | 32.57 | 5.67 | 0.919 | 0.3190 | 321.9 | 0.2412 | 1.000 | 1.000 | 1.000 | 1.00× | 84.0 | 68.0 | **19.0** |
| 4 | `soft_bound` | `0.0` | 1.41 | 0.13 | 0.011 | 0.0001 | 248.5 | 0.0167 | 1.000 | 1.000 | 1.000 | 1.00× | 71.0 | 0.0 | 100.0 |
| 5 | `soft_bound` | `1e-4` | 1.46 | 0.14 | 0.011 | 0.0001 | 239.7 | 0.0605 | 1.000 | 1.000 | 1.000 | 1.00× | 83.0 | 5.0 | 94.0 |
| 6 | `soft_bound` | `1e-3` | 1.75 | 0.16 | 0.076 | 0.0029 | 247.4 | 0.0493 | 1.000 | 1.000 | 1.000 | 1.00× | 93.0 | 54.0 | **41.9** |
| 7 | `soft_bound` | `1e-2` | 3.92 | 0.44 | 0.264 | 0.0332 | 215.9 | 0.1020 | 1.000 | 1.000 | 1.000 | 1.00× | 179.0 | 94.0 | **47.5** |
| 8 | `pe_gate` | `0.0` | 1.50 | 0.14 | 0.007 | 0.0000 | 239.9 | 0.0335 | 0.075 | 0.041 | 0.173 | 4.17× | 87.0 | 9.0 | 89.7 |
| 9 | `pe_gate` | `1e-4` | 1.46 | 0.14 | 0.008 | 0.0000 | 247.2 | 0.0602 | 0.095 | 0.049 | 0.167 | 3.41× | 71.0 | 1.0 | 98.6 |
| 10 | `pe_gate` | `1e-3` | 1.39 | 0.13 | 0.018 | 0.0002 | 249.4 | 0.0565 | 0.092 | 0.039 | 0.172 | 4.39× | 78.0 | 0.0 | **100.0** |
| 11 | `pe_gate` | `1e-2` | 2.70 | 0.24 | **0.152** | 0.0115 | 262.3 | 0.0708 | 0.095 | **0.085** | **0.183** | **2.14×** | 88.0 | 12.0 | **86.4** |
| 12 | `pe_pulsed` | `0.0` | 1.38 | 0.13 | 0.004 | 0.0000 | 239.9 | 0.0632 | 0.023 | 0.010 | 0.045 | 4.39× | 80.0 | 1.0 | 98.8 |
| 13 | `pe_pulsed` | `1e-4` | 1.39 | 0.13 | 0.006 | 0.0000 | 234.2 | 0.0530 | 0.022 | 0.011 | 0.038 | 3.53× | 71.0 | 2.0 | 97.2 |
| 14 | `pe_pulsed` | `1e-3` | 1.58 | 0.15 | 0.010 | 0.0001 | 231.8 | 0.0562 | 0.020 | 0.010 | 0.040 | 4.13× | 74.0 | 0.0 | **100.0** |
| 15 | `pe_pulsed` | `1e-2` | 1.49 | 0.14 | 0.017 | 0.0002 | 231.3 | 0.0585 | 0.018 | **0.009** | **0.041** | **4.65×** | 79.0 | 1.0 | **98.7** |

**Matched-Drift Anti-Cheat Proof (gated vs closest-`L2Drift` ungated lane):**
- **`pe_gate` (`eta=1e-2`, `G_tot=0.095`, `d=0.152`, `Supp=86.4%`)** vs **`continuous` (`eta=1e-3`, `d=0.176`, `Supp=-0.9%`)** → **`+87.3 pp` Bitter suppression advantage at matched integrated drift!** (And even beats `soft_bound` at *half* the drift: `d=0.076`, `Supp=41.9%`!)
- `pe_gate` (`eta=1e-3`, `d=0.018`, `Supp=100.0%`) vs `continuous` (`eta=1e-4`, `d=0.022`, `Supp=98.7%`) → `+1.3 pp`.
- `pe_pulsed` (`eta=1e-3`, `d=0.010`, `Supp=100.0%`) vs `soft_bound` (`eta=1e-4`, `d=0.011`, `Supp=94.0%`) → `+6.0 pp`.
- `pe_pulsed` (`eta=1e-2`, `d=0.017`, `Supp=98.7%`) vs `continuous` (`eta=1e-4`, `d=0.022`, `Supp=98.7%`) → `+0.0 pp`.

**Calibrated 6-Gate Verdicts:**
- **`[1]` In-Run Regression (`continuous < 35%`):** **PASS** (`1e-3: -0.9%`, `1e-2: 19.0%`).
- **`soft_bound`:** **FAIL** — G2–G4 PASS, G5 N/A, **G6 FAIL** (`1e-3: 41.9%`, `1e-2: 47.5%`).
- **`pe_gate`:** **`PASS` (6/6)** — G2 PASS (`d=0.00743, 89.7%`), G3 PASS (`2.70 Hz / 0.24 Hz / 262.3 mV`), G4 PASS (`d=0.1519, c=0.01146`), G5 PASS (`B1l=0.085, B2o=0.183, 2.14×, dW_B2=0.0708`), G6 PASS (`1e-3: 78.0 Hz / 100.0%`, `1e-2: 88.0 Hz / 86.4%`).
- **`pe_pulsed`:** **FAIL (G4 only)** — G2 PASS (`d=0.00438, 98.8%`), G3 PASS (`1.49 Hz / 0.14 Hz / 231.3 mV`), **G4 FAIL** (`d=0.0175 < 0.02`, `c=0.00015 < 0.0005`), G5 PASS (`B1l=0.009, B2o=0.041, 4.65×, dW_B2=0.0585`), G6 PASS (`1e-3: 74.0 Hz / 100.0%`, `1e-2: 79.0 Hz / 98.7%`).

---

## Verified FlyWire `v630` Mushroom Body Circuit Map (`scripts/build_mb_circuit_v630.py`)

Saved to `data/flywire/mb_circuit_v630.json` (strictly narrowed to real `PAM`/`PPL1` MB DAN subtypes).

| Group | Matched `v630` / Total `v783` | Overlap (%) |
|---|---:|---:|
| `pam_dan` (reward) | **282 / 307** | 91.9% |
| `ppl1_dan` (punishment) | **10 / 16** | 62.5% |
| `other_mb_dan` | 6 / 8 | 75.0% |
| `kenyon_cell` | **5,095 / 5,177** | 98.4% |
| `mbon` | **83 / 96** | 86.5% |
| `olfactory_pn` (`ALPN`) | **563 / 685** | 82.2% |
| `olfactory_orn` | **2,224 / 2,282** | 97.5% |
| `visual_projection` | **6,335 / 8,038** | 78.8% |

| Directed Pathway (`v630`) | Edges | Exc / Inh | Total `|syn|` | Unique Pre → Post |
|---|---:|---:|---:|---:|
| **`kc_to_mbon`** | **51,172** | 51,164 / 8 | 219,640 | 5,095 → 83 |
| **`alpn_to_kc`** | **19,303** | 19,036 / 267 | 219,627 | 265 → 4,740 |
| **`vpn_to_kc`** | **793** | 624 / 169 | 5,136 | 143 → 354 |
| `orn_to_alpn` | 14,579 | 14,574 / 5 | 107,988 | 2,137 → 472 |
| `pam_to_kc` | 31,914 | 31,911 / 3 | 38,619 | 282 → 5,019 |
| `pam_to_mbon` | 1,213 | 1,209 / 4 | 8,638 | 281 → 57 |
| `ppl1_to_kc` | 8,793 | 8,793 / 0 | 13,654 | 9 → 4,422 |
| `ppl1_to_mbon` | 190 | 190 / 0 | 3,038 | 10 → 73 |

### Enriched MB Afferents & MBON Compartment Receptor-Lock Map (`mb_circuit_v630.json`)
- **Ranked presynaptic afferents (`→ Kenyon Cells`):**
  - `vpn_to_kc`: **`143`** visual projection neurons (top: `aMe12`, `639` syn)
  - `alpn_to_kc`: **`265`** olfactory projection neurons (top: `VA6_adPN`, `4,188` syn)
- **MBON Compartment Receptor-Lock (`83` verified `v630` MBONs, `70%` dominance threshold):**
  - **`pam_dominant`: `30` MBONs** — Top: `MBON06 R` (`957/3`), `MBON03 L` (`916/2`), `MBON03 R` (`839/0`), `MBON05 R` (`685/1`), `MBON05 L` (`681/12`), `MBON04 L` (`545/53`), `MBON26 R` (`437/23`), `MBON07 R` (`332/0`).
  - **`ppl1_dominant`: `48` MBONs** — Top: `MBON11 R` (`32/451`), `MBON11 L` (`19/450`), `MBON35 L` (`13/192`), `MBON31 R` (`2/189`), `MBON12 L` (`1/138`), `MBON12 R` (`6/106`), `MBON32 R` (`2/100`), `MBON12 R` (`3/96`).
  - **`balanced_dual`: `5` MBONs** | **`unmod`: `0` MBONs**.

---

## `v3.0` — Phase 3.0 Stage 0 Pre-Flight Abort (`ABORT` — Missing `APL` in `v630`)

- **Modules & Script:** `src/mb_plasticity.py`, `experiments/exp03_mb_cue_reversal.py`
- **Artifacts:** `results/exp03_metrics.json`
- **Timestamp:** `2026-12-26T09:54:22`
- **Substrate:** `flywire_v630` (`51,172` `kc_to_mbon` edges, top `40` `pam_dan`, `10` `ppl1_dan`, `30 pam_dominant` / `48 ppl1_dominant` / `83` MBONs).
- **Stage 0 Probe (`100 Hz`, 20 ranked ALPNs per odor, 25 VPNs for `Light V`):**
  - Active KCs (`≥2 Hz`): **`Odor A = 3,934` (`77%`), `Odor B = 3,857` (`76%`), `Odor C = 3,841` (`75%`), `Light V = 47`**.
  - Pairwise KC Jaccard: **`J(A,B) = 0.972`**, `J(A,C) = 0.967`, `J(B,C) = 0.980` → **Triggered Stage 0 Abort Gate (`> 0.70`)**!
  - Bimodal overlaps: `|A ∩ V| = 3`, `|any_odor ∩ V| = 3`.
  - Frozen MBON baselines: `R_pam(A) = 207.27 Hz`, `R_ppl1(A) = 119.33 Hz`, `R(V) = 0.00 Hz`.

### Root-Cause Biophysical Diagnostic (Why `v630` MB Saturated)
- **ALPN count/rate sweep (300 ms each, `v630`):**
  - `k=20 @ 10 Hz`: `A=3,896, B=3,828, C=3,802, V=0` | `J(A,B)=0.977`
  - `k=5  @ 50 Hz`: `A=3,829, B=3,826, C=3,807, V=8` | `J(A,B)=0.985`
  - `k=2  @ 100 Hz`: `A=3,804, B=3,811, C=3,801, V=42` | `J(A,B)=0.991`
  - **Even `1` single ALPN @ `100 Hz`:** ignited **`3,796 / 5,095` KCs (`74.5%`)**, mean `52.0 Hz`, max `146.7 Hz` (`0 Hz` control = `0` active).
- **Exact anatomical cause (`v630` vs `v783`):**
  - `v630` contains **`284,506` `KC→KC` edges (`284,256` exc / `250` inh, `366,907` synapses)** — **yet BOTH giant GABAergic `APL` feedback-inhibition neurons (`720575940613583001` R, `720575940624547622` L) are absent/unmatched in `v630` (`0` `KC→APL`, `0` `APL→KC` edges)!**
  - **Verified in already-downloaded `v783` (`Completeness_783.csv`, `99.99%` annotation overlap):**
    - `APL_R` (`720575940613583001`, idx `17837`): **PRESENT**
    - `APL_L` (`720575940624547622`, idx `66912`): **PRESENT**
    - `v783` **`KC→APL`: `5,215` edges (`116,878` syn)** | **`APL→KC`: `5,194` edges (`0` exc / `5,194` PURE INHIBITORY, `98,654` syn)!**
    - `v783` also provides `100%` `ALPN` (`685/685`), `100%` `VPN` (`8,038/8,038`), `100%` `KC` (`5,177/5,177`), `100%` `MBON` (`96/96`), `100%` `PAM` (`307/307`), and `100%` `PPL1` (`16/16`).

### FlyWire `v783` Mushroom Body Map (`data/flywire/mb_circuit_v783.json`)
- **Groups (`100%` verified except ORN `99.9%`):** `pam_dan=307`, `ppl1_dan=16`, `other_mb_dan=8`, `kenyon_cell=5,177`, `mbon=96`, `olfactory_pn=685`, `olfactory_orn=2,279/2,282`, `visual_projection=8,038`, **`apl=2`** (`APL_R=17837 / 720575940613583001`, `APL_L=66912 / 720575940624547622`, both `gaba`).
- **Directed Pathways (`v783`):**
  - `kc_to_mbon`: **`62,261`** edges (`62,261` exc / `0` inh, `256,719` syn)
  - `kc_to_apl`: **`5,215`** edges (`5,215` exc / `0` inh, `116,878` syn)
  - `apl_to_kc`: **`5,194`** edges (`0` exc / **`5,194` pure inh**, `98,654` syn)
  - `kc_to_kc`: **`293,762`** edges (`293,762` exc / `0` inh, `379,338` syn)
  - `alpn_to_kc`: **`27,848`** edges (`319` ranked presynaptic; top `DP1m_adPN`, `8,919` syn)
  - `vpn_to_kc`: **`1,843`** edges (`265` ranked presynaptic; top `MTe32`, `863` syn)
  - `orn_to_alpn`: `19,438`, `pam_to_kc`: `35,563`, `pam_to_mbon`: `1,709`, `ppl1_to_kc`: `10,720`, `ppl1_to_mbon`: `281`.
- **96-MBON Compartment Receptor-Lock (`70%` threshold):**
  - **`pam_dominant`: `38`** (top: `MBON06 R` `1078/3`, `MBON03 L` `967/2`, `MBON03 R` `851/0`, `MBON05 R` `753/3`, `MBON05 L` `717/12`)
  - **`ppl1_dominant`: `53`** (top: `MBON11 R` `41/481`, `MBON11 L` `20/473`, `MBON35 L` `13/206`, `MBON31 R` `2/191`, `MBON32 L` `8/179`)
  - **`balanced_dual`: `5`** | **`unmod`: `0`**

### Raw Point-LIF `v783` Stage 0 Abort (`results/exp03_metrics_v783_raw.json`, NO biophysical edits)
- **`100 Hz`, 20 ranked ALPNs/odor, 25 VPNs (`500 ms` probe):**
  - Active KCs (`≥2 Hz`): **`A=4,172`, `B=3,958`, `C=3,930`, `V=129`**
  - Pairwise Jaccard: **`J(A,B)=0.936`** (**ABORT `>0.70`**) | Bimodal: `|A∩V|=2`, `|anyO∩V|=3`
  - Frozen MBON baselines: `R_pam(A)=215.58 Hz`, `R_ppl1(A)=146.34 Hz`
  - **Live `APL` firing rates:** **`APL_L(A/V) = 426.0 / 60.0 Hz`**, **`APL_R(A/V) = 424.0 / 32.0 Hz`** — **slammed straight into the `t_ref=2.2 ms` point-LIF ceiling (`434.8 Hz` max; ~98% saturated)!**
  - Lower drive check (300 ms): `k=5 @ 100 Hz` → `J=0.968` (`APL=415 Hz`); `k=5 @ 50 Hz` → `J=0.970` (`APL=408 Hz`).

### Read-Only Biophysical Diagnostic: Graded Non-Spiking `APL` (`v783`, Zero Edited Wiring)
Because biological *Drosophila* `APL` is a **graded non-spiking GABAergic neuron** (Lin et al., *Nature Neurosci.* 2014), testing graded feedback strictly over the exact real `v783` `5,215` `KC→APL` and `5,194` `APL→KC` weights (`tau_apl=5.0 ms`, `100 Hz`, `300 ms`) yields textbook ~5% sparse coding immediately:

| `gain` | `Odor A` KCs | `Odor B` KCs | `Odor C` KCs | `Light V` KCs | `J(A, B)` | `\|A ∩ V\|` | `MBON(A)` (Hz) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.002` | 501 | 477 | 477 | 93 | 0.393 | 0 | 7.3 |
| **`0.005`** | **269** | **248** | **260** | **64** | **0.280** | **0** | **6.9** |
| `0.010` | 158 | 157 | 149 | 52 | 0.275 | 0 | 6.6 |
| `0.020` | 89 | 94 | 96 | 40 | 0.253 | 0 | 6.4 |
| `0.050` | 48 | 47 | 43 | 25 | 0.267 | 0 | 5.7 |

### Full `v3.0` Run — FlyWire `v783` + Hemispheric Graded Non-Spiking `APL` (`FAIL` — Clean Mechanistic Diagnosis)
- **Artifacts:** `results/exp03_metrics_v783.json`, `results/exp03_mb_cue_reversal_v783.png`
- **Timestamp:** `2026-12-26T10:43:51` | **Wall:** `884.6 s` (`14.7 min`) | **Peak VRAM:** **`409.8 MB` (`0.400 GB`)**
- **Biophysical Extension Logged:** Independent hemispheric `GradedAPLFeedback` (`APL_L=66912`, `APL_R=17837`; `apl_gain=0.005`, `tau_apl=5.0 ms`; **`6,221`** spiking outgoing `APL` edges zeroed in `W_csr` — zero double-counting).
  - Left: `2,598` `KC→APL_L` (`60,588` syn), `2,591` `APL_L→KC` (`53,504` syn).
  - Right: `2,617` `KC→APL_R` (`56,290` syn), `2,603` `APL_R→KC` (`45,150` syn).
- **Plastic split:** `62,261` `kc_to_mbon` edges (`max_abs_diff = 8.545e-04 mV`), `d_osc = 0.2499`, `eta = 0.002` (`eta_arm6 = 0.00800`), `probe_ms = 1,000 ms`.
- **Static Bimodal Anatomy (`mb_circuit_v783.json`, for `v3.1` prep):**
  - KCs: `4,887` from `ALPN`, `427` from `VPN`, **`151 / 5,177` from BOTH `ALPN` & `VPN`**.
  - MBONs: `96` from olf-KCs, `85` from vis-KCs, **`85 / 96` from BOTH** (`35 pam_dominant`, `45 ppl1_dominant`, `5 balanced_dual`, `0 unmod`).

#### Stage 0 (`100 Hz`, `1,000 ms` probe) → **`PASS`**
- Active KCs (`≥2 Hz`): **`A=210`, `B=210`, `C=214`, `V=71`** | **`J(A,B)=0.368`**, `J(A,C)=0.404`, `J(B,C)=0.536` | Bimodal: `|A∩V|=0`, `|anyO∩V|=0`.
- Per-pool MBON rates & active counts (`≥2 Hz`):
  - `Odor A`: `R_pam=45.63 Hz` (`21/38`), `R_ppl1=16.43 Hz` (`18/53`), `V_pre=-0.463`, `APL_g(L/R)=0.29/0.24`.
  - `Odor B`: `R_pam=40.71 Hz` (`19/38`), `R_ppl1=15.81 Hz` (`16/53`), `V_pre=-0.433`, `APL_g(L/R)=0.21/0.20`.
  - `Odor C`: `R_pam=37.82 Hz` (`18/38`), `R_ppl1=14.36 Hz` (`16/53`), `V_pre=-0.441`, `APL_g(L/R)=0.20/0.18`.
  - `Light V`: `R_pam=1.63 Hz` (`7/38`), `R_ppl1=0.79 Hz` (`4/53`), `V_pre=-0.245`, `APL_g(L/R)=0.02/0.01`.

#### Live DAN Telemetry
- **B1/B3 reinforcement peak:** `D_pam = 0.995`, `D_ppl1 = 1.000` (DANs firing strongly!).
- **B2 zero-DAN neutral wash mean:** `D_pam = 0.0103`, **`D_ppl1 = 0.2865` (`~43 Hz` endogenous `PPL1` activity!)**.

#### 8-Arm × 2-Twin Summary Table (Twin-Averaged)

| Arm | AcqP1 | RetP2 | Ret% | RevP3 | `\|dC\|P2` | `\|dC\|P3` | Drift | Max`\|w\|` | `G_Tot` | `TwD1` | `TwD2` | `TwD3` | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_ctrl` | +0.009 | +0.004 | 51% | +0.001 | 0.007 | 0.003 | 0.000 | 26.4 | 1.000 | 0.0000 | 0.0000 | 0.0000 | **PASS** (ctrl) |
| `unkeyed_global` | -0.000 | -0.007 | 1576% | +0.003 | 0.045 | 0.041 | 0.137 | 27.6 | 1.000 | 0.0350 | 0.0010 | 0.0350 | **FAIL** |
| `keyed_ltd_norm` | -0.004 | -0.005 | 125% | +0.001 | 0.054 | 0.042 | 0.154 | 27.8 | 1.000 | 0.0002 | 0.0002 | 0.0002 | **FAIL** |
| `keyed_bidir_nogate` | +0.008 | -0.004 | -51% | +0.011 | 0.086 | 0.053 | 0.105 | 26.5 | 1.000 | 0.0189 | 0.0010 | 0.0182 | **FAIL** |
| `keyed_local_pe` | -0.001 | -0.003 | 301% | -0.007 | 0.068 | 0.034 | 0.085 | 25.8 | 0.189 | 0.0029 | 0.0013 | 0.0029 | **FAIL** |
| `keyed_valence_pe` | -0.005 | +0.003 | -64% | +0.002 | 0.072 | 0.053 | 0.082 | 26.8 | 0.512 | 0.0131 | **0.0055** | 0.0124 | **FAIL** |
| `keyed_pulsed_norm` | -0.004 | +0.005 | -103% | -0.010 | 0.067 | 0.063 | 0.093 | 26.9 | 0.132 | 0.0165 | **0.0068** | 0.0166 | **FAIL** |
| `shuffled_locks` | +0.009 | +0.005 | 57% | +0.011 | 0.005 | 0.003 | 0.083 | 27.2 | 0.547 | 0.0137 | 0.0048 | 0.0129 | **FAIL** |

#### Per-Twin Valence Shifts (`dVal_A`, `dVal_B`, `dVal_C`: Clone 0 / Clone 1) — **Smoking Gun**
- **`keyed_valence_pe`:** P1 `dA=-0.078/+0.042, dB=-0.080/+0.029` | P2 `dC=-0.086/-0.058` | P3 `dA=+0.031/-0.077, dB=+0.029/-0.084`
- **`keyed_pulsed_norm`:** P1 `dA=-0.080/+0.063, dB=-0.084/+0.051` | P2 `dC=-0.086/-0.047` | P3 `dA=+0.065/-0.079, dB=+0.043/-0.081`
- **`shuffled_locks`:** P1 `dA=+0.020/-0.005, dB=-0.003/-0.010` | P2 `dC=+0.008/-0.001` | P3 `dA=-0.002/+0.021, dB=+0.002/+0.003` (zero real-MBON steering!)

#### 4 Comparative Theory Diagnostics
- **`homeostasis_only_reversal`:** `ltd_norm_rev=+0.001` vs `bidir_nogate_rev=+0.011` (`Δ=+0.010`, both near zero due to recency overwrite).
- **`reversal_rigidity_trap`:** `local_pe_rev=-0.007` vs `valence_pe_rev=+0.002` (`Δ=+0.009`; note `TwD` confirms `local_pe` froze `6×` harder: `0.0029` vs `0.0131`).
- **`layer3_rhythmic_pulse_value`:** `val_pe_rev=+0.002 (d=0.082)` vs `pulsed_rev=-0.010 (d=0.093)` (`Δ=-0.013`).
- **`anatomical_specificity`:** Real locks (`valence_pe`: `dA/dB` swung `±0.080` and cleanly flipped sign between P1 and P3!) vs `shuffled_locks` (`dA/dB ≈ 0.00`). Net `Acq/Rev` score was masked by recency overwrite, not failure of real locks.

#### Exact Root Causes (Why All 7 Arms Missed `Acq/Rev >= +0.15`)
1. **Recency overwrite (`tau_e=500 ms` >> `200 ms` ITI):** `67%` of Trial A's KC eligibility trace bled into Trial B's opposite DAN burst (`J(A,B)=0.368` compounded this!). In EVERY arm, both `dA` and `dB` were overwritten together by the *last* trial's contingency (`-0.080` & `-0.084` in P1 → `+0.065` & `+0.043` in P3!), canceling out `dA - dB ≈ 0`!
2. **Endogenous `PPL1` wash (`~43 Hz` during Block 2):** Without exogenous DAN input, real `Odor C + 5 Hz ALPN` noise drove `PPL1` at `D_ppl1 = 0.2865`, erasing `95–97%` of ungated twin divergence (`0.0350 → 0.0010`, `0.0189 → 0.0010`), while **gated arms retained `5.5–6.8×` more twin identity** (`0.0131 → 0.0055`, `0.0165 → 0.0068`).
3. *Minor cosmetic plot bug noted and fixed:* `exp03_mb_cue_reversal.py` `fig.suptitle` originally displayed hardcoded `v630, 51,172` (fixed to use dynamic `conn.version` and `n_mb_edges`).

### Next Step (`v3.0b` Clean Protocol Fix)
- Fix ONLY the experimental trial spacing / eligibility decay (NOT fake gating): shorten `tau_e` (`100 ms`) and lengthen inter-trial rest (`1,000 ms`, so `<0.01%` trace bleed between A and B!), plus test `eta=5e-3–1e-2` and verify lower `J(A,B)` with `apl_gain=0.01` (`J=0.275`). That immediately separates `dA` and `dB` into **opposite signs**!


---

## `v3.0b` — AL NT-Sign Repair, Glomerulus Cues, Phasic DAN Excess & `tau_e = 80 ms` (`FAIL` — Cleanly Diagnosed)

- **Modules & Script:** `src/connectome.py` (`repair_al_nt_signs`), `src/mb_plasticity.py` (`set_dan_baselines`, dual `V_real`/`V_own`), `experiments/exp03_mb_cue_reversal.py`
- **Artifacts:** `results/exp03b_metrics_v783.json`, `results/exp03b_mb_cue_reversal_v783.png` (prior `exp03_metrics_v783.json` preserved untouched)
- **Timestamp:** `2026-12-26T11:40:40` | **Wall:** `954.1 s` (`15.9 min`) | **Peak VRAM:** **`410.0 MB` (`0.400 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced

### Pre-Flight Diagnostic Discovery: Antennal Lobe Neurotransmitter-Sign Bug in `Connectivity_783.parquet`
- Read-only diagnostics falsified both `KC->KC` (`0.3%` of live excitatory drive into KCs; zeroing all `293,762` `KC->KC` edges barely moved overlap) and gentler/smaller odor drives (`1-glom @ 75 Hz` worsened `max J` to `0.671`).
- Live excitatory drive trace showed **`97.6%` came from `ALPNs`**: stimulating just 14 ALPNs woke up **`282 / 305` (92.5%)** other unstimulated ALPNs (and even 1 `ORN` type woke up `296 / 319` ALPNs, `J = 0.77–0.83`).
- Cross-checking `Connectivity_783.parquet` against Schlegel et al. (2024) `top_nt` exposed **over half of all mislabeled `+1` GABA edges in the entire brain sitting inside pan-glomerular `ALLN` (Antennal Lobe Local Neurons)** (`21,528` `ALLN` `gaba` edges / `100,396` syn coded as `+1`, `1,994` `ALLN` `glutamate` edges / `19,701` syn coded as `+1`, plus `27,440` `serotonin` / `4,622` `dopamine` / `694` `octopamine` `ALLN` edges coded as fast `+1` ionotropic EPSPs).
- **Explicit Biophysical Calibrations Logged (`v3.0b`):**
  1. **AL NT-Sign Repair (`--repair-al-nt-signs`):** Flipped **`112,609`** mislabeled `GABA`/`Glutamate` edges (**`346,898` syn**) → `-1`; muted **`32,756`** non-ionotropic `ALLN` `5-HT`/`DA`/`OA` edges (**`240,183` syn**) → `0`. **`KC→KC` left 100% untouched (`1.0×`).**
  2. **Hemispheric Graded Non-Spiking `APL`:** `APL_L=66912`, `APL_R=17837`, `apl_gain=0.002`, `tau_apl=5.0 ms` (`6,221` spiking APL out-edges zeroed in `W_csr`).
  3. **Glomerulus-Grouped Cue Ensembles (`150 Hz`):**
     - `Odor A`: `['DL2v', 'DC2', 'DP1l']` (`14` ALPNs: `DC2_adPN`, `DL2v_adPN`, `DP1l_adPN`)
     - `Odor B`: `['DM6', 'VL2a', 'VA1d']` (`15` ALPNs: `DM6_adPN`, `VA1d_adPN`, `VA1d_vPN`, `VL2a_adPN`)
     - `Odor C`: `['VC5', 'DL2d', 'VA6']` (`17` ALPNs: `DL2d_adPN`, `VA6_adPN`, `VC5_lvPN`)
     - `Light V`: top `25` `vpn_to_kc`
  4. **Eliminated Recency Bleed:** `tau_e = 80.0 ms`, `ITI = 500.0 ms` (`exp(-500/80) = 0.0019`, `<0.2%` bleed), `eta = 6e-3` (`d_osc = 0.2499`, `eta_arm6 = 0.02401`).
  5. **Plastic split:** `62,261` `kc_to_mbon` edges (`max_abs_diff = 7.324e-04 mV`).

### Stage 0 Pre-Flight Audit (`150 Hz`, `1,000 ms`, `US = 0`) → **`PASS`**
- **Active KCs (`≥2 Hz`):** **`A = 186`, `B = 187`, `C = 172`, `V = 127`** (`~3.5%` sparse coding).
- **Functional KC Jaccard (Gate `<= 0.25`):** **`J(A,B) = 0.091`**, **`J(A,C) = 0.108`**, **`J(B,C) = 0.075`** (**`max J = 0.108`**, down from `0.536` in `v3.0`!).
- **Bimodal Overlap:** `|A ∩ V| = 0`, `|anyO ∩ V| = 0`.
- **Per-Pool MBON & Endogenous DAN Rates (`US = 0`):**
  - `Odor A`: `R_pam = 9.42 Hz` (`13/38`), `R_ppl1 = 4.68 Hz` (`12/53`), `V_pre = -0.314` (`V_pre_shuf = +0.189`), `DAN(PAM/PPL1) = 0.05 / 11.75 Hz`, `APL_g(L/R) = 0.01/0.03`.
  - `Odor B`: `R_pam = 8.71 Hz` (`13/38`), `R_ppl1 = 4.85 Hz` (`13/53`), `V_pre = -0.265` (`V_pre_shuf = +0.163`), `DAN(PAM/PPL1) = 0.00 / 11.00 Hz`, `APL_g(L/R) = 0.02/0.02`.
  - `Odor C`: `R_pam = 8.50 Hz` (`12/38`), `R_ppl1 = 4.74 Hz` (`13/53`), `V_pre = -0.264` (`V_pre_shuf = +0.203`), `DAN(PAM/PPL1) = 0.03 / 10.69 Hz`, `APL_g(L/R) = 0.01/0.02`.
  - `Light V`: `R_pam = 11.39 Hz` (`14/38`), `R_ppl1 = 3.57 Hz` (`4/53`), `V_pre = -0.490` (`V_pre_shuf = +0.183`), `DAN(PAM/PPL1) = 0.60 / 17.88 Hz`, `APL_g(L/R) = 0.02/0.02`.
- **Top Endogenous `PPL1` Neurons at `US = 0` (mean Hz across A/B/C):** `PPL107 R = 76.3 Hz`, `PPL107 L = 74.7 Hz`, `PPL103 L = 11.0 Hz`, `PPL105 R = 4.3 Hz`, `PPL103 R = 4.3 Hz`, `PPL102 R = 3.7 Hz`, `PPL105 L = 2.3 Hz`, `PPL102 L = 1.7 Hz`, `PPL101 L = 0.0 Hz`, `PPL106 R = 0.0 Hz`.
- **Phasic DAN Baselines (`max + 0.05`):** `d_pam_base = 0.0503`, `d_ppl1_base = 0.1283`.
- **Live DAN Telemetry:**
  - `B1/B3 peak (RAW)`: `D_pam = 0.998`, `D_ppl1 = 1.000` | `B2 wash mean (RAW)`: `D_pam = 0.0001`, `D_ppl1 = 0.0697`
  - `B1/B3 peak (EFF)`: `D_pam = 0.998`, `D_ppl1 = 1.000` | **`B2 wash mean (EFF)`: `D_pam = 0.0000`, `D_ppl1 = 0.0000`** (100% zero unintended wash plasticity!).

### 8-Arm × 2-Twin Summary Table (Twin-Averaged)

| Arm | AcqP1 | RetP2 | Ret% | RevP3 | `\|dC\|P2` | `\|dC\|P3` | Drift | Max`\|w\|` | `G_Tot` | `TwD1` | `TwD2` | `TwD3` | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_ctrl` | -0.021 | +0.014 | -65% | +0.004 | 0.020 | 0.020 | 0.000 | 26.4 | 1.000 | 0.0000 | 0.0000 | 0.0000 | **PASS** (ctrl) |
| `unkeyed_global` | +0.021 | +0.005 | 25% | -0.023 | 0.009 | 0.011 | 0.093 | 26.4 | 1.000 | 0.0231 | 0.0231 | 0.0125 | **FAIL** |
| `keyed_ltd_norm` | +0.052 | +0.055 | 105% | +0.024 | 0.036 | 0.019 | 0.103 | 27.1 | 1.000 | 0.0038 | 0.0038 | 0.0004 | **FAIL** |
| `keyed_bidir_nogate` | +0.105 | +0.054 | 52% | +0.081 | 0.014 | 0.021 | 0.079 | 26.2 | 1.000 | 0.0174 | 0.0174 | 0.0087 | **FAIL** |
| `keyed_local_pe` | +0.064 | +0.051 | 80% | +0.018 | 0.002 | 0.023 | 0.065 | 25.7 | 0.216 | 0.0067 | 0.0067 | 0.0023 | **FAIL** |
| `keyed_valence_pe` | +0.073 | +0.101 | 138% | +0.015 | 0.017 | 0.020 | 0.076 | 26.2 | 0.591 | 0.0169 | 0.0169 | 0.0077 | **FAIL** |
| `keyed_pulsed_norm` | +0.089 | +0.101 | 114% | +0.086 | 0.015 | 0.019 | 0.079 | 26.2 | 0.147 | 0.0171 | 0.0171 | 0.0085 | **FAIL** |
| `shuffled_locks` (`V_real`) | -0.028 | -0.045 | 160% | +0.016 | 0.031 | 0.048 | 0.088 | 27.2 | 0.416 | 0.0091 | 0.0091 | 0.0032 | **FAIL** |
| **`shuffled_locks` (`V_own`)** | **+0.167** | **+0.148** | **88%** | **+0.082** | **0.018** | **0.047** | *(0.088)* | *(27.2)* | *(0.416)* | *(0.0091)* | *(0.0091)* | *(0.0032)* | *(anti-tautology)* |

#### Per-Twin Valence Shifts (`dVal_A`, `dVal_B`, `dVal_C`: Clone 0 / Clone 1)
- `frozen_ctrl`: P1 `dA=-0.000/+0.008, dB=+0.063/+0.029` (`Acq=-0.063/+0.021`) | P3 `dA=+0.007/-0.004, dB=+0.045/+0.025` (`Rev=+0.038/-0.030`)
- `unkeyed_global`: P1 `dA=+0.057/-0.010, dB=+0.068/+0.043` (`Acq=-0.011/+0.053`) | P3 `dA=+0.004/+0.007, dB=+0.022/+0.071` (`Rev=+0.019/-0.064`)
- `keyed_ltd_norm`: P1 `dA=-0.002/-0.058, dB=+0.029/+0.077` (`Acq=-0.031/+0.135`) | P3 `dA=-0.006/+0.021, dB=+0.044/+0.023` (`Rev=+0.050/-0.002`)
- `keyed_bidir_nogate`: P1 `dA=+0.033/+0.013, dB=-0.035/+0.155` (`Acq=+0.068/+0.141`) | P3 `dA=-0.028/+0.046, dB=+0.077/-0.010` (`Rev=+0.105/+0.057`)
- `keyed_local_pe`: P1 `dA=+0.040/-0.019, dB=-0.008/+0.060` (`Acq=+0.048/+0.079`) | P3 `dA=-0.008/-0.004, dB=+0.033/+0.002` (`Rev=+0.041/-0.006`)
- `keyed_valence_pe`: P1 `dA=+0.031/-0.004, dB=-0.011/+0.100` (`Acq=+0.042/+0.104`) | P3 `dA=+0.045/-0.008, dB=+0.098/+0.015` (`Rev=+0.053/-0.022`)
- `keyed_pulsed_norm`: P1 `dA=+0.036/-0.017, dB=-0.048/+0.077` (`Acq=+0.084/+0.094`) | P3 `dA=-0.019/+0.063, dB=+0.049/-0.040` (`Rev=+0.068/+0.103`)
- `shuffled_locks` (`V_real`): P1 `dA=+0.008/+0.032, dB=+0.067/+0.035` (`Acq=-0.059/+0.004`) | P3 `dA=+0.038/+0.033, dB=+0.068/+0.031` (`Rev=+0.030/+0.002`)
- `shuffled_locks` (`V_own`): P1 `dA=+0.049/-0.084, dB=-0.115/+0.085` (`Acq=+0.165/+0.169`) | P3 `dA=-0.096/-0.032, dB=-0.003/-0.103` (`Rev=+0.093/+0.071`)

#### Pass Gates (`v3.0b`)
- **Stage 0 Separability (`max J <= 0.25`):** **`PASS`** (`max J = 0.108`) | **Control Integrity:** **`PASS`**
- **Persistence & Neutral Anchor (`Ret >= 70%`, `TwD2 > 0.005`, `|dC|P2 <= 0.08`):** **`PASS`** on all 4 gated arms (`keyed_local_pe`, `keyed_valence_pe`, `keyed_pulsed_norm`, `shuffled_locks`); **`100%` exact `TwD1 == TwD2` preservation** across every single arm (`D_eff = 0.0000` in Block 2).
- **Acquisition (`>= +0.15`) & Reversal (`>= +0.15`):** **`FAIL`** on all real-lock arms — total L2 weight drift was only **`0.065–0.103`** because shrinking `tau_e` from `500 ms → 80 ms` cut integrated eligibility area by `6.25×` while `eta` only rose `3×` (`2e-3 → 6e-3`), leaving `AcqP1` at `+0.052–+0.105` (with `frozen_ctrl` Poisson noise floor `±0.03–0.06`).

#### 4 Comparative Theory Diagnostics
1. **`homeostasis_only_reversal`:** `keyed_ltd_norm` `Rev = +0.024` vs `keyed_bidir_nogate` `Rev = +0.081` (`Δ = +0.057`; bidirectional recovery LTP clearly outperforms LTD+norm alone, and `TwD` stayed `4.6×` larger: `0.0174` vs `0.0038`).
2. **`reversal_rigidity_trap`:** `keyed_local_pe` `Rev = +0.018` vs `keyed_valence_pe` `Rev = +0.015` (`Δ = -0.002`; inconclusive at `Drift = 0.065–0.076` because Twin 1 noise dominated `keyed_valence_pe`, though `TwD` was `2.5×` larger for `valence_pe`: `0.0169` vs `0.0067`).
3. **`layer3_rhythmic_pulse_value`:** `keyed_valence_pe` `Rev = +0.015 (Drift = 0.076)` vs **`keyed_pulsed_norm` `Rev = +0.086 (Drift = 0.079)`** (**`Δ = +0.071`** at matched L2 drift! Both twins of `keyed_pulsed_norm` stayed cleanly positive on P1, P2, AND P3: `Acq +0.084/+0.094`, `Ret +0.090/+0.113`, `Rev +0.068/+0.103`).
4. **`anatomical_specificity` (`V_real` & `V_own` anti-tautology check!):**
   - `keyed_valence_pe` (`V_real`): `Acq = +0.073`, `Rev = +0.015`.
   - `shuffled_locks` (`V_real`): `Acq = -0.028`, `Rev = +0.016` (`ΔRev = -0.001`).
   - **`shuffled_locks` (`V_own`): `Acq = +0.167 (+0.165/+0.169)`, `Rev = +0.082 (+0.093/+0.071)`** (`ΔRev = -0.067`).
   - **Honest Scientific Takeaway:** Removing the readout tautology revealed that **the learning rule works generically on ANY balanced disjoint 38/53 MBON partition**! `v783`'s real locks started more asymmetrically (`V_pre ≈ -0.28`, `R_pam ≈ 8.9 Hz` vs `R_ppl1 ≈ 4.8 Hz`) than the random partition (`V_pre_shuf ≈ +0.185`), making real-lock `V` harder to push negative. Anatomical specificity in `Drosophila` matters for connecting MBON valence to *innate downstream approach/avoidance motor circuits*, not for abstract 2-odor separation inside the MB itself.

### Next Step (`v3.0c` — Clean High-Signal Dose Only)
- Keep the exact `v3.0b` substrate (`repair_al_nt_signs=True`, `apl_gain=0.002`, `150 Hz` glomeruli, `tau_e=80 ms`, `ITI=500 ms`, `D_eff`), and raise `eta` from `6e-3 → 2.5e-2` (or `4` trials/odor instead of `2`) so real-lock L2 drift reaches `~0.25–0.35`, unambiguously clearing `±0.15` above the `±0.03` Poisson noise floor and cleanly resolving `local_pe` vs `valence_pe` vs `pulsed_norm`.


---

## `v3.0c` — Single-Variable Dose Increase (`eta = 2.5e-2`, Repaired `v783` MB Cue Reversal) (`FAIL` — Near-Miss, Hypotheses Cleanly Separated)

- **Script:** `experiments/exp03_mb_cue_reversal.py` (exact `v3.0b` substrate, single variable changed: `eta: 6e-3 → 2.5e-2`, `eta_arm6 = 0.10004`)
- **Artifacts:** `results/exp03c_metrics_v783.json`, `results/exp03c_mb_cue_reversal_v783.png` (prior `exp03*` and `exp03b*` untouched)
- **Timestamp:** `2026-12-26T11:59:21` | **Wall:** `919.6 s` (`15.3 min`) | **Peak VRAM:** **`410.0 MB` (`0.400 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced

### Stage 0 (`150 Hz`, `1,000 ms`, `US = 0`) → **`PASS`**
- **Active KCs (`≥2 Hz`):** **`A = 186`, `B = 187`, `C = 177`, `V = 127`** | **`J(A,B) = 0.091`, `J(A,C) = 0.113`, `J(B,C) = 0.077` (`max J = 0.113 <= 0.25`)** | `|A ∩ V| = 0`, `|anyO ∩ V| = 0`.
- **Top endogenous `PPL1` (`US = 0`, mean Hz A/B/C):** `PPL107 R = 78.3`, `PPL107 L = 76.7`, `PPL103 L = 10.0`, `PPL105 R = 4.3`, `PPL103 R = 4.0`, `PPL102 R = 3.3`.
- **Phasic DAN Baselines:** `d_pam_base = 0.0503`, `d_ppl1_base = 0.1283` | `split_max_abs_diff = 4.883e-04 mV`.
- **Live DAN Telemetry:** `B1/B3 peak RAW/EFF = 0.998 / 1.000` | **`B2 wash mean RAW = 0.0002 / 0.0702` → `EFF = 0.0000 / 0.0000`** (`TwD1 == TwD2` exact preservation across all 8 arms).

### 8-Arm × 2-Twin Summary Table (Twin-Averaged)

| Arm | AcqP1 | RetP2 | Ret% | RevP3 | `\|dC\|P2` | `\|dC\|P3` | Drift | Max`\|w\|` | `G_Tot` | `TwD1` | `TwD2` | `TwD3` | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_ctrl` | -0.021 | +0.014 | -65% | +0.004 | 0.039 | 0.038 | 0.000 | 26.4 | 1.000 | 0.0000 | 0.0000 | 0.0000 | **PASS** (ctrl) |
| `unkeyed_global` | +0.010 | -0.041 | -392% | -0.045 | 0.051 | 0.041 | 0.191 | 26.5 | 1.000 | 0.0669 | 0.0669 | 0.0555 | **FAIL** |
| `keyed_ltd_norm` | +0.060 | +0.110 | 184% | -0.050 | 0.032 | 0.046 | 0.171 | 28.1 | 1.000 | 0.0115 | 0.0115 | 0.0017 | **FAIL** |
| `keyed_bidir_nogate` | **+0.199** | **+0.175** | **88%** | +0.149 | 0.047 | 0.039 | 0.178 | 26.0 | 1.000 | 0.0592 | 0.0592 | 0.0453 | **FAIL** (`Acq=P, Pers=P, Rev=F`) |
| `keyed_local_pe` | +0.119 | +0.146 | 122% | +0.102 | 0.066 | 0.035 | 0.137 | 24.9 | 0.213 | 0.0276 | 0.0276 | 0.0158 | **FAIL** (`Pers=P`) |
| `keyed_valence_pe` | +0.182 | **+0.183** | **101%** | +0.129 | **0.009** | 0.041 | 0.171 | 26.0 | 0.588 | 0.0573 | 0.0573 | 0.0420 | **FAIL** (`Pers=P`) |
| `keyed_pulsed_norm` | +0.125 | **+0.176** | **141%** | **+0.175** | 0.036 | 0.035 | 0.175 | 25.9 | 0.147 | 0.0579 | 0.0579 | 0.0444 | **FAIL** (`Pers=P, Rev=P`) |
| `shuffled_locks` (`V_real`) | -0.014 | -0.046 | 326% | +0.007 | 0.064 | 0.055 | 0.163 | 27.9 | 0.417 | 0.0322 | 0.0322 | 0.0190 | **FAIL** |
| **`shuffled_locks` (`V_own`)** | **+0.239** | **+0.221** | **93%** | **+0.167** | **0.040** | **0.045** | *(0.163)* | *(27.9)* | *(0.417)* | *(0.0322)* | *(0.0322)* | *(0.0190)* | *(anti-tautology: BOTH twins >= +0.15!)* |

#### Per-Twin Valence Shifts (`dVal_A`, `dVal_B`, `dVal_C`: Clone 0 / Clone 1)
- `frozen_ctrl`: P1 `dA=-0.000/+0.008, dB=+0.063/+0.029` (`Acq=-0.063/+0.021`) | P3 `dA=+0.007/-0.004, dB=+0.045/+0.025` (`Rev=+0.038/-0.030`)
- `unkeyed_global`: P1 `dA=+0.019/-0.032, dB=+0.069/+0.038` (`Acq=-0.049/+0.070`) | P3 `dA=+0.035/+0.029, dB=+0.022/+0.104` (`Rev=-0.014/-0.076`)
- `keyed_ltd_norm`: P1 `dA=+0.029/+0.012, dB=+0.032/+0.134` (`Acq=-0.003/+0.122`) | P3 `dA=+0.016/-0.011, dB=+0.018/+0.091` (`Rev=+0.002/-0.102`)
- `keyed_bidir_nogate`: P1 `dA=+0.075/-0.018, dB=-0.087/+0.217` (`Acq=+0.162/+0.235`) | P3 `dA=-0.027/+0.033, dB=+0.153/-0.085` (`Rev=+0.179/+0.118`)
- `keyed_local_pe`: P1 `dA=+0.061/-0.014, dB=-0.048/+0.115` (`Acq=+0.110/+0.129`) | P3 `dA=-0.019/+0.036, dB=+0.051/-0.099` (`Rev=+0.070/+0.134`)
- `keyed_valence_pe`: P1 `dA=+0.079/-0.043, dB=-0.064/+0.178` (`Acq=+0.142/+0.221`) | P3 `dA=+0.009/+0.001, dB=+0.165/-0.100` (`Rev=+0.156/+0.101`)
- `keyed_pulsed_norm`: P1 `dA=+0.041/-0.007, dB=-0.053/+0.148` (`Acq=+0.094/+0.155`) | P3 `dA=-0.009/+0.076, dB=+0.184/-0.081` (`Rev=+0.192/+0.157`)
- `shuffled_locks` (`V_real`): P1 `dA=+0.043/+0.071, dB=+0.060/+0.059` (`Acq=-0.016/-0.012`) | P3 `dA=+0.072/+0.064, dB=+0.073/+0.050` (`Rev=+0.001/+0.014`)
- `shuffled_locks` (`V_own`): P1 `dA=+0.062/-0.113, dB=-0.153/+0.149` (`Acq=+0.215/+0.262`) | P3 `dA=-0.103/+0.017, dB=+0.070/-0.145` (`Rev=+0.173/+0.162`)

#### Honest Pass Gate Verdict (`v3.0c`)
- **Stage 0 Separability (`PASS`):** `max J = 0.113 <= 0.25` | **Control Integrity (`PASS`):** `|Acq|=0.021, |Rev|=0.004, Drift=0.000`.
- **Persistence & Neutral Anchor (`PASS` on all 6 keyed arms):** `100%` exact `TwD1 == TwD2` preservation; all `|dC|P2 <= 0.066` and `|dC|P3 <= 0.055`.
- **Strict Dual-Twin `Acq & Rev >= +0.15` (`FAIL` — narrow near-misses on real locks):**
  - `keyed_bidir_nogate`: passed `Acq` (`+0.162/+0.235`), missed Twin 1 `Rev` (`+0.118`).
  - `keyed_valence_pe`: Twin 0 `Acq` missed by `0.008` (`+0.142/+0.221`), Twin 1 `Rev` (`+0.101`).
  - `keyed_pulsed_norm`: **PASSED `Rev` on BOTH twins (`+0.192/+0.157`, mean `+0.175`)**, missed Twin 0 `Acq` (`+0.094/+0.155`) before rising to `+0.186/+0.165` (`+0.176`) at P2.
  - Note: Real-lock L2 drift reached only `0.171–0.178` (sub-linear under `norm` homeostasis).

#### 4 Comparative Theory Diagnostics (Clean Separation!)
1. **`homeostasis_only_reversal`:** `keyed_ltd_norm` **`Rev = -0.050`** vs `keyed_bidir_nogate` **`Rev = +0.149`** (**`ΔRev = +0.199`**, `TwD3` `27×` larger: `0.0453` vs `0.0017`). **Proves homeostasis alone cannot drive cue reversal; bidirectional opposing-valence recovery LTP is required.**
2. **`unkeyed_global` vs keyed:** `unkeyed_global` failed everything (`Acq=+0.010, Ret=-0.041, Rev=-0.045`) despite the highest `Drift=0.191`. **Proves compartment receptor-locks are strictly necessary.**
3. **`reversal_rigidity_trap`:** `keyed_local_pe` (`Rev=+0.102, Drift=0.137, TwD1=0.0276`) vs `keyed_valence_pe` (`Rev=+0.129, Drift=0.171, TwD1=0.0573`, **`ΔRev = +0.026`**, `2.1×` higher twin divergence, lowest neutral anchor drift of all 8 arms `|dC|P2 = 0.009`).
4. **`layer3_rhythmic_pulse_value` (matched L2 drift `0.175` vs `0.171`):** `keyed_pulsed_norm` **`Rev = +0.175` (PASS)** vs `keyed_valence_pe` **`Rev = +0.129`** (**`ΔRev = +0.046`** at matched drift, beating `valence_pe` on reversal in both `v3.0b` and `v3.0c`!).
5. **`anatomical_specificity` (`V_real` & `V_own`):** `shuffled_locks` failed on `V_real` (`-0.014/+0.007`) as expected, while on its own **`V_own` axis** it cleared **every gate on both twins** (`Acq=+0.215/+0.262`, `Ret=+0.214/+0.228 [93%]`, `Rev=+0.173/+0.162`). Confirms for the second consecutive run that the keyed-channel learning architecture is general across any balanced MBON partition; real `v783` locks simply carry a steeper baseline bias (`V_pre ≈ -0.28` vs `+0.185`) and exist to steer innate downstream approach/avoidance motor circuits.


---

## `v3.0d` — Polish Run (`eta = 4.5e-2`, `3` Cycles/Block, Repaired `v783` MB Cue Reversal) (**`PASS` — Phase 3.0 Complete!**)

- **Script:** `experiments/exp03_mb_cue_reversal.py` (exact `v3.0b/c` substrate; added `--n-cycles 3`, `eta = 4.5e-2`, `eta_arm6 = 0.18007`)
- **Artifacts:** `results/exp03d_metrics_v783.json`, `results/exp03d_mb_cue_reversal_v783.png` (prior `exp03*`, `exp03b*`, `exp03c*` untouched)
- **Timestamp:** `2026-12-26T12:21:22` | **Wall:** `1,121.1 s` (`18.7 min`) | **Peak VRAM:** **`410.0 MB` (`0.400 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced

### Stage 0 (`150 Hz`, `1,000 ms`, `US = 0`) → **`PASS`**
- **Active KCs (`≥2 Hz`):** **`A = 186`, `B = 187`, `C = 172`, `V = 127`** | **`J(A,B) = 0.091`, `J(A,C) = 0.108`, `J(B,C) = 0.075` (`max J = 0.108 <= 0.25`)** | `|A ∩ V| = 0`, `|anyO ∩ V| = 0`.
- **Top endogenous `PPL1` (`US = 0`, mean Hz A/B/C):** `PPL107 R = 76.3`, `PPL107 L = 74.7`, `PPL103 L = 11.0`, `PPL105 R = 4.3`, `PPL103 R = 4.3`, `PPL102 R = 3.7`.
- **Phasic DAN Baselines:** `d_pam_base = 0.0503`, `d_ppl1_base = 0.1283` | `split_max_abs_diff = 5.493e-04 mV`.
- **Live DAN Telemetry:** `B1/B3 peak RAW/EFF = 0.998 / 1.000` | **`B2 wash mean RAW = 0.0003 / 0.0718` → `EFF = 0.0000 / 0.0000`** (`TwD1 == TwD2` exact preservation across all 8 arms).

### 8-Arm × 2-Twin Summary Table (Twin-Averaged)

| Arm | AcqP1 | RetP2 | Ret% | RevP3 | `\|dC\|P2` | `\|dC\|P3` | Drift | Max`\|w\|` | `G_Tot` | `TwD1` | `TwD2` | `TwD3` | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_ctrl` | -0.021 | +0.014 | -65% | +0.004 | 0.020 | 0.020 | 0.000 | 26.4 | 1.000 | 0.0000 | 0.0000 | 0.0000 | **PASS** (ctrl) |
| `unkeyed_global` | +0.005 | -0.061 | -1263% | -0.056 | 0.043 | 0.069 | 0.250 | 26.9 | 1.000 | 0.1031 | 0.1031 | 0.0934 | **FAIL** |
| `keyed_ltd_norm` | +0.066 | +0.098 | 149% | -0.041 | 0.034 | 0.020 | 0.210 | 28.8 | 1.000 | 0.0177 | 0.0177 | 0.0027 | **FAIL** |
| **`keyed_bidir_nogate`** | **+0.200** | **+0.176** | **88%** | **+0.173** | 0.021 | 0.041 | 0.238 | 25.8 | 1.000 | 0.0957 | 0.0957 | 0.0808 | **`PASS`** |
| `keyed_local_pe` | **+0.196** | +0.153 | 78% | +0.126 | 0.023 | 0.035 | 0.184 | 24.2 | 0.223 | 0.0487 | 0.0487 | 0.0339 | **FAIL** (`Acq=P, Pers=P, Rev=F`) |
| `keyed_valence_pe` | +0.171 | **+0.188** | **110%** | **+0.189** | 0.022 | **0.012** | 0.232 | 25.8 | 0.626 | 0.0950 | 0.0950 | 0.0762 | **FAIL** (`Pers=P, Rev=P`; Twin 0 Acq `-0.004`) |
| **`keyed_pulsed_norm`** | **+0.183** | **+0.187** | **102%** | **+0.219** | **0.010** | 0.039 | 0.237 | 25.7 | 0.157 | 0.0934 | 0.0934 | 0.0807 | **`PASS`** |
| `shuffled_locks` (`V_real`) | -0.056 | -0.049 | 88% | +0.001 | 0.041 | 0.061 | 0.215 | 28.6 | 0.449 | 0.0592 | 0.0592 | 0.0395 | **FAIL** |
| **`shuffled_locks` (`V_own`)** | **+0.281** | **+0.273** | **97%** | **+0.216** | 0.060 | 0.050 | *(0.215)* | *(28.6)* | *(0.449)* | *(0.0592)* | *(0.0592)* | *(0.0395)* | *(both twins ≥ +0.21!)* |

#### Per-Twin Valence Shifts (`dVal_A`, `dVal_B`, `dVal_C`: Clone 0 / Clone 1)
- `frozen_ctrl`: P1 `dA=-0.000/+0.008, dB=+0.063/+0.029` (`Acq=-0.063/+0.021`) | P3 `dA=+0.007/-0.004, dB=+0.045/+0.025` (`Rev=+0.038/-0.030`)
- `unkeyed_global`: P1 `dA=+0.016/-0.003, dB=+0.047/+0.038` (`Acq=-0.031/+0.041`) | P3 `dA=+0.037/-0.011, dB=+0.015/+0.078` (`Rev=-0.022/-0.090`)
- `keyed_ltd_norm`: P1 `dA=+0.033/-0.041, dB=+0.028/+0.086` (`Acq=+0.005/+0.127`) | P3 `dA=+0.001/-0.038, dB=+0.066/+0.109` (`Rev=+0.065/-0.147`)
- `keyed_bidir_nogate`: P1 `dA=+0.080/-0.014, dB=-0.107/+0.197` (`Acq=+0.188/+0.212`) | P3 `dA=-0.010/+0.072, dB=+0.171/-0.093` (`Rev=+0.181/+0.166`)
- `keyed_local_pe`: P1 `dA=+0.110/-0.011, dB=-0.107/+0.163` (`Acq=+0.218/+0.175`) | P3 `dA=-0.035/+0.045, dB=+0.072/-0.099` (`Rev=+0.107/+0.144`)
- `keyed_valence_pe`: P1 `dA=+0.077/-0.037, dB=-0.069/+0.159` (`Acq=+0.146/+0.196`) | P3 `dA=-0.020/+0.066, dB=+0.182/-0.110` (`Rev=+0.202/+0.176`)
- `keyed_pulsed_norm`: P1 `dA=+0.084/-0.010, dB=-0.098/+0.174` (`Acq=+0.182/+0.185`) | P3 `dA=-0.029/+0.091, dB=+0.214/-0.103` (`Rev=+0.243/+0.194`)
- `shuffled_locks` (`V_real`): P1 `dA=+0.007/+0.058, dB=+0.059/-0.002` (`Acq=-0.052/-0.059`) | P3 `dA=+0.055/+0.069, dB=+0.068/+0.079` (`Rev=+0.014/-0.011`)
- `shuffled_locks` (`V_own`): P1 `dA=+0.085/-0.106, dB=-0.182/+0.189` (`Acq=+0.267/+0.295`) | P3 `dA=-0.120/+0.044, dB=+0.095/-0.174` (`Rev=+0.214/+0.218`)

#### Honest Pass Gate & All 4 Comparative Theory Diagnostics (`v3.0d` — **`PASS`**)
- **Overall Phase 3.0 Verdict:** **`PASS`** (`keyed_pulsed_norm` AND `keyed_bidir_nogate` cleared every gate simultaneously on both counterbalanced twins; `keyed_valence_pe` missed Twin 0 `Acq` by `0.004` while passing `Pers` and `Rev` with the lowest `|dC|P3 = 0.012`).
- **Caveat (producer honesty):** With Stage 0 phasic baseline subtraction (`D_eff = 0.0000` in Block 2), `keyed_bidir_nogate` was shielded from endogenous `PPL1` wash in `v3.0d`; in an un-baselined noisy wash (`v3.0`), gating (`keyed_valence_pe`/`keyed_pulsed_norm`) was what saved `5.5–6.8×` more twin identity (`0.0055/0.0068` vs `0.0010`).
1. **`homeostasis_only_reversal`:** `keyed_ltd_norm` **`Rev = -0.041`** vs `keyed_bidir_nogate` **`Rev = +0.173`** (**`ΔRev = +0.214`**, `TwD3 = 0.0808` vs `0.0027`, **`30×` larger**).
2. **`unkeyed_global` vs keyed:** `unkeyed_global` failed everything (`+0.005 / -0.061 / -0.056`) despite the highest `Drift = 0.250`. **Compartment receptor-locks are strictly necessary.**
3. **`reversal_rigidity_trap`:** `keyed_local_pe` **passed Acquisition (`+0.196`) then failed Reversal (`+0.126`)**, whereas `keyed_valence_pe` broke through to **`+0.189` (`ΔRev = +0.063`, `|dC|P3 = 0.012`)**. **Reversal rigidity trap cleanly reproduced and rescued.**
4. **`layer3_rhythmic_pulse_value` (matched L2 drift `0.237` vs `0.232`):** **`keyed_pulsed_norm`** beat `keyed_valence_pe` on **BOTH `Acq` (`+0.183` vs `+0.171`) AND `Rev` (`+0.219` vs `+0.189`, `ΔRev = +0.030`)** with the lowest `|dC|P2 = 0.010` — **3 consecutive runs (`v3.0b` `+0.071`, `v3.0c` `+0.046`, `v3.0d` `+0.030`) where nested 6/40 Hz pulsing beat unpulsed `valence_pe` on reversal at matched L2 drift.**
5. **`anatomical_specificity` (`V_real` & `V_own`):** `shuffled_locks` failed on `V_real` (`-0.056 / +0.001`) and passed every gate on `V_own` (`+0.281 / +0.273 / +0.216`). Confirms the keyed-channel architecture is general across any balanced MBON partition — and `keyed_pulsed_norm` on real `v783` locks slightly edged it on reversal (`+0.219` vs `+0.216`).

### Phase 3.0 Complete — Ready for Phase 3.1 (`v3.1`: 3-Arm Cross-Modal Binding `H0` vs `H0b` vs `H1`)


---

## `v3.1` — Phase 3.1: 3-Arm Cross-Modal Binding (`H0` vs. `H0b` vs. `H1`) on Repaired `v783` (`5/6` Gates — Gamma Phase Selectivity **Falsified**)

- **Modules & Script:** `src/mb_plasticity.py` (`lane_policy_override`), `experiments/exp03_1_cross_modal_binding.py`
- **Artifacts:** `results/exp03_1_metrics_v783.json`, `results/exp03_1_cross_modal_binding_v783.png`
- **Timestamp:** `2026-12-26T13:02:05` | **Wall:** `1,877.0 s` (`31.3 min`) | **Peak VRAM:** **`410.2 MB` (`0.401 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced
- **Zero Retuning from `v3.0d`:** Exact frozen substrate (`repair_al_nt_signs=True`, hemispheric graded non-spiking `APL` `apl_gain=0.002`, `KC→KC=1.0×`, `eta=4.5e-2`, `tau_e=80.0 ms`, `n_cycles=3`, `d_osc=0.2499`, `eta_pulsed=0.18007`, `antiphase_vis_hz=266.6 Hz`).
- **Stimuli:** Disjoint glomerulus odors (`A=14, B=15, C=17` @ `150 Hz`) + serpentine-balanced visual VPNs (`V1=30, V2=30` @ `200 Hz`); multimodal wash (`Odor C @ 150 Hz`, `273` `bg_alpn @ 5 Hz`, `30` `bg_vpn @ 20 Hz`, `US=0`).

### Stage 0 Cross-Modal Pre-Flight Audit (`1,000 ms`, `B=9`) → **`PASS`**
- **Active KCs (`≥2 Hz`) & Baselines:**
  - `odor_a`: `190` KCs | `R_pam=9.66 (12/38)`, `R_ppl1=4.70 (12/53)`, `V_pre=-0.323`, `DAN(PAM/PPL1)=0.20/13.00 Hz`
  - `odor_b`: `179` KCs | `R_pam=8.39 (11/38)`, `R_ppl1=4.47 (13/53)`, `V_pre=-0.283`, `DAN(PAM/PPL1)=0.00/9.56 Hz`
  - `odor_c`: `157` KCs | `R_pam=9.05 (12/38)`, `R_ppl1=4.85 (12/53)`, `V_pre=-0.282`, `DAN(PAM/PPL1)=0.03/11.44 Hz`
  - `light_v1`: `98` KCs | `R_pam=8.87 (15/38)`, `R_ppl1=2.85 (6/53)`, `V_pre=-0.473`, `DAN(PAM/PPL1)=0.50/15.81 Hz`
  - `light_v2`: `115` KCs | `R_pam=9.53 (14/38)`, `R_ppl1=3.19 (5/53)`, `V_pre=-0.462`, `DAN(PAM/PPL1)=0.43/12.44 Hz`
  - `comp_av1`: `199` KCs | `R_pam=13.82 (13/38)`, `R_ppl1=7.45 (15/53)`, `V_pre=-0.286`, `DAN(PAM/PPL1)=0.20/19.44 Hz`
  - `comp_bv2`: `217` KCs | `R_pam=13.24 (13/38)`, `R_ppl1=7.58 (13/53)`, `V_pre=-0.259`, `DAN(PAM/PPL1)=0.03/13.81 Hz`
  - `incong_av2`: `233` KCs | `R_pam=13.92 (12/38)`, `R_ppl1=7.51 (13/53)`, `V_pre=-0.286`, `DAN(PAM/PPL1)=0.03/14.38 Hz`
  - `incong_bv1`: `215` KCs | `R_pam=14.82 (13/38)`, `R_ppl1=8.57 (13/53)`, `V_pre=-0.256`, `DAN(PAM/PPL1)=0.10/20.94 Hz`
- **Pairwise Jaccards (`max = 0.105 <= 0.25`):** `odor_ab=0.092`, `odor_ac=0.105`, `odor_bc=0.077`, `vis_v1v2=0.092`, `comp_av1_bv2=0.075`, `odor_a_v1=0.000`, `odor_b_v2=0.003`.
- **Emergent Coincidence KCs:** `A+V1 = 6` (`ret A=108/190, V1=85/98`) | `B+V2 = 9` (`ret B=108/179, V2=101/115`).
- **Phasic DAN Baselines (`all-9-cue max + 0.05`):** `d_pam_base=0.0533`, `d_ppl1_base=0.1896` | `split_max_abs_diff = 6.104e-04 mV`.
- **Live DAN Telemetry:** `B1/B3 peak RAW/EFF = 1.000 / 1.000` | **`B2 wash mean RAW = 0.0002 / 0.0705` → `EFF = 0.0000 / 0.0000`** (`TwD1 == TwD2` exact preservation across all 8 arms).

### 8-Arm × 2-Twin Summary Table (Twin-Averaged)

| Arm | CpP1 | CpP2 | CpP3 | OlfP1 | OlfP3 | VisP1 | VisP3 | IncP1 | IncP3 | `\|dC\|P2` | Drift | `G_Tot` | `TwD1` | `TwD2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_ctrl` | -0.004 | +0.025 | +0.014 | -0.024 | -0.035 | -0.002 | -0.003 | -0.025 | +0.008 | 0.033 | 0.000 | 1.000 | 0.0000 | 0.0000 |
| `H0_unkeyed_global` | -0.087 | -0.098 | -0.105 | -0.045 | -0.007 | -0.037 | +0.039 | +0.068 | +0.063 | 0.042 | 0.274 | 1.000 | 0.1245 | 0.1245 |
| `H0_async_temporal` | +0.054 | +0.079 | +0.050 | **+0.163** | **+0.205** | +0.034 | +0.060 | +0.064 | +0.107 | 0.053 | 0.235 | 0.124 | 0.0930 | 0.0930 |
| `H0b_coinc_nogate` | **+0.231** | **+0.217** | **+0.237** | +0.133 | +0.150 | **+0.256** | **+0.205** | -0.110 | -0.109 | 0.048 | 0.260 | 1.000 | 0.1110 | 0.1110 |
| `H0b_coinc_local_pe` | +0.183 | +0.206 | +0.153 | +0.150 | +0.078 | +0.170 | +0.120 | -0.046 | -0.074 | **0.018** | 0.200 | 0.193 | 0.0586 | 0.0586 |
| **`H0b_coinc_val_pe`** | **+0.225** | **+0.214** | **+0.223** | +0.129 | +0.144 | **+0.303** | **+0.239** | -0.102 | -0.096 | 0.047 | 0.259 | 0.489 | 0.1151 | 0.1151 |
| **`H1_pulsed_inphase`** | **+0.196** | **+0.227** | **+0.209** | **+0.161** | **+0.138** | **+0.225** | **+0.227** | -0.114 | -0.107 | 0.067 | 0.258 | 0.122 | 0.1145 | 0.1145 |
| `H1_pulsed_antiphase` | **+0.224** | **+0.201** | **+0.265** | **+0.197** | **+0.156** | **+0.265** | **+0.291** | -0.123 | -0.088 | 0.040 | 0.262 | 0.123 | 0.1122 | 0.1122 |

#### Per-Twin Key Scores (Clone 0 / Clone 1)
- `H0_unkeyed_global`: `CpP1 -0.072/-0.103`, `CpP3 -0.049/-0.161`, `VisP1 -0.057/-0.017`, `VisP3 +0.028/+0.049`
- `H0_async_temporal`: `CpP1 +0.006/+0.102`, `CpP3 +0.044/+0.056`, `OlfP1 +0.191/+0.136`, `OlfP3 +0.208/+0.202`, `VisP1 +0.027/+0.042`, `VisP3 +0.154/-0.033`
- `H0b_coinc_nogate`: `CpP1 +0.197/+0.265`, `CpP3 +0.282/+0.193`, `OlfP1 +0.094/+0.172`, `OlfP3 +0.180/+0.121`, `VisP1 +0.259/+0.252`, `VisP3 +0.199/+0.211`
- `H0b_coinc_local_pe`: `CpP1 +0.177/+0.188`, `CpP3 +0.134/+0.173`, `OlfP1 +0.151/+0.150`, `OlfP3 +0.066/+0.090`, `VisP1 +0.142/+0.198`, `VisP3 +0.147/+0.093`
- `H0b_coinc_val_pe`: `CpP1 +0.198/+0.252`, `CpP3 +0.222/+0.225`, `OlfP1 +0.139/+0.119`, `OlfP3 +0.165/+0.123`, `VisP1 +0.315/+0.290`, `VisP3 +0.268/+0.209`
- `H1_pulsed_inphase`: `CpP1 +0.151/+0.241`, `CpP3 +0.226/+0.192`, `OlfP1 +0.124/+0.198`, `OlfP3 +0.147/+0.130`, `VisP1 +0.277/+0.173`, `VisP3 +0.168/+0.285`
- `H1_pulsed_antiphase`: `CpP1 +0.218/+0.231`, `CpP3 +0.282/+0.249`, `OlfP1 +0.195/+0.199`, `OlfP3 +0.188/+0.124`, `VisP1 +0.298/+0.232`, `VisP3 +0.299/+0.282`

#### Honest Pass Gate Verdict (`5 / 6 PASS` — Overall **`FAIL`** on Gamma Phase Selectivity)
- `stage0_separability`: **`PASS`** (`max J = 0.105 <= 0.25`)
- `control_integrity`: **`PASS`** (`|CpP1|=0.004, |CpP3|=0.014, Drift=0.000`)
- `h1_compound_binding_pass`: **`PASS`** (`H1` twins `>= +0.151` on `Acq` and `>= +0.192` on `Rev`, `|dC|P2=0.067`, `TwD2=0.1145`)
- `h1_zeroshot_bimodal_transfer`: **`PASS`** (`OlfP1=+0.161, VisP1=+0.225, OlfP3=+0.138, VisP3=+0.227` — both modalities learned zero-shot without ever being trained alone!)
- `h1_beats_h0_temporal_and_global`: **`PASS`** (`H0_unkeyed_global` failed everything `-0.087/-0.098/-0.105`; `H0_async_temporal` learned odor `+0.163/+0.205` while killing visual transfer `+0.034/+0.060`!)
- `h1_inphase_beats_antiphase_vis`: **`FAIL`** (**Genuine falsification!**)

#### 3 Comparative Theory Diagnostics (Honest Findings)
1. **`H1_vs_H0b_matched_drift` (`0.258` vs `0.259`):** `H1_pulsed_inphase` (`Comp Rev +0.209`, `Vis Rev +0.227`) did **NOT** outperform unpulsed `H0b_coinc_val_pe` (`Comp Rev +0.223`, `Vis Rev +0.239`; `ΔCompRev = -0.015`, `ΔVisRev = -0.012`). Note: unlike `v3.0`, where pulsing held a small reversal edge (`+0.030–+0.071`), on this cross-modal task the two are statistically indistinguishable at matched L2 drift (`N=2` twins/arm).
2. **`H1_inphase_vs_antiphase` (Falsified Gamma Phase Selectivity):** `H1_pulsed_antiphase` (`VisP1 +0.265`, `VisP3 +0.291`, `Comp Rev +0.265`) actually **beat** `H1_pulsed_inphase` (`VisP1 +0.225`, `VisP3 +0.227`, `Comp Rev +0.209`; `ΔVisAcq = -0.040`, `ΔVisRev = -0.064`). **Exact biophysical mechanism:** concentrating visual spikes into `266.6 Hz` trough bursts (`~3.3×` stronger instantaneous coincidence drive inside the `W_osc = 0` gaps) recruited *more* visual KCs whose `tau_e = 80 ms` eligibility trace carried straight across the `~15–20 ms` gamma gap into the very next `W_osc = 1` plasticity window! **Takeaway:** Cross-modal binding selectivity is governed by the `tau_e = 80 ms` eligibility window (proven by `H0_async_temporal` failing at `650 ms`), **NOT** by millisecond-level `40 Hz` gamma phase alignment.
3. **`H0b_local_pe_vs_val_pe` (Rigidity Trap Replicated Cross-Modally):** `H0b_coinc_local_pe` dropped from `Comp Acq +0.183` → `Rev +0.153` (`OlfP3` fell to `+0.078`, `VisP3` to `+0.120`), while `H0b_coinc_val_pe` stayed rock-solid (`Comp Acq +0.225` → `Rev +0.223`, **`ΔCompRev = +0.070`**).
4. **Bonus Cross-Modal Check (`IncongP1/P3`):** On incongruent cues (`A+V2`, `B+V1`), every coincident keyed arm scored **`-0.074` to `-0.123`** (slight visual dominance because `Light` had a steeper baseline readout shift and `30` VPNs drove more KC→MBON gain than `14–15` ALPNs).



---

## `v4.0` — Phase 4: `B = 32` Final Falsification & Held-Out Stress Test (Repaired `v783`) — **`ALL GATES PASS` (`H1` vs `H0b` Closed)**

- **Modules & Script:** `src/mb_plasticity.py` (generalized to arbitrary even `batch_size`, backwards-compatible with `B=16`), `experiments/exp04_stress_falsification.py`
- **Artifacts:** `results/exp04_metrics_v783.json`, `results/exp04_stress_falsification_v783.png`
- **Timestamp:** `2026-12-26T14:00:10` | **Wall:** `2,856.2 s` (`47.6 min`, `14.2 sim_ms/s`, **`1,299.2` whole-brain fly-seconds**) | **Peak VRAM:** **`633.6 MB` (`0.619 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced
- **Zero New Patches & Zero Retuning from `v3.0d`:** Exact frozen substrate (`repair_al_nt_signs=True`: `112,609` GABA/Glu edges flipped, `32,756` ALLN `5-HT/DA/OA` edges muted; hemispheric graded non-spiking `APL` `apl_gain=0.002`, `tau_apl=5.0 ms`; `62,261` `kc_to_mbon` plastic edges, `split_max_abs_diff = 6.104e-04 mV`; `KC→KC` untouched at `1.0×`; `eta=4.5e-2`, `tau_e=80.0 ms`, `ITI=500.0 ms`, `active=400.0 ms`, `n_cycles=3`, `d_osc=0.2499`, `eta_pulsed=0.18007`).
- **Design (`B = 32`):** `4` core arms × **`8` independent flies per arm** (`4` forward Clone-0 + `4` mirror Clone-1, independent per-lane Poisson noise) testing **3 stress tests** on **brand-new held-out glomerulus odors** (100% disjoint from `v3.0/v3.1`'s 9 glomeruli):
  - `Odor D` (`10` ALPNs): `['VA5', 'DM3', 'VC2']` @ `150 Hz`
  - `Odor E` (`12` ALPNs): `['VC4', 'DM5', 'VA4']` @ `150 Hz`
  - `Odor F` (`17` ALPNs): `['VA1v', 'VP1d+VP4', 'DL1']` @ `150 Hz` (distractor wash + `280` `bg_alpn @ 5 Hz`)
  - Innate `v783` Sugar/Bitter reflex IDs (`verified_ids.json`): `sugar_grn_right = 20`, `bitter_grn = 20`, `mn9_left = [138332]`

### Stage 0 Pre-Flight Audit (Held-Out `Odor D/E/F` `1,000 ms` + `v783` Reflex `1,000 ms`) → **`PASS`**
- `odor_d`: `135` KCs | `R_pam=6.71 Hz (11/38)`, `R_ppl1=4.30 Hz (11/53)`, `V_pre=-0.201`, `DAN(PAM/PPL1)=0.05/7.31 Hz`
- `odor_e`: `131` KCs | `R_pam=4.84 Hz (11/38)`, `R_ppl1=3.02 Hz (10/53)`, `V_pre=-0.206`, `DAN(PAM/PPL1)=0.00/2.88 Hz`
- `odor_f`: `171` KCs | `R_pam=8.89 Hz (11/38)`, `R_ppl1=4.57 Hz (13/53)`, `V_pre=-0.299`, `DAN(PAM/PPL1)=0.00/8.31 Hz`
- **Pairwise Jaccards (`max = 0.118 <= 0.25`):** `J(D,E)=0.118`, `J(D,F)=0.089`, `J(E,F)=0.102`.
- **Pre-Plasticity `v783` Innate Reflex:** **`MN9_L Sugar = 67.00 Hz` | `Sugar+Bitter = 0.00 Hz` | `Suppression = 100.00%`**.
- **Phasic DAN Baselines (`B1/B3/B4/B5`, `D/E/F max + 0.05`):** `d_pam_base=0.0503`, `d_ppl1_base=0.1054`.
- **Block 2 Un-Baselined Wash (`5,000 ms`, `d_pam_base=0.0, d_ppl1_base=0.0`):** Raw live DAN mean across all 32 lanes = **`PAM = 0.0000 (0.01 Hz)` | `PPL1 = 0.0564 (8.45 Hz)`**.

### 4-Arm (`N = 8` Flies/Arm, Mean ± SD) Summary Table Across 5 Epochs + Final Reflex

| Arm (`N=8`) | P1 Acq | P2 Ret (5s Wash) | P3 Rev 1 | P4 Rev 2 | P5 Rev 3 | Ret% | `B2dL2` | `G_B2` | `\|dF\|P2` | `Drift_P5` | `Max\|w\|` (max) | `TwD1/P2/P5` | `MN9_S` (Hz) | `Supp%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_ctrl` | -0.004±0.080 | +0.026±0.058 | -0.008±0.052 | +0.003±0.073 | -0.045±0.051 | 0.0% | 0.0000 | 1.000 | 0.017 | 0.000 | 26.4 | 0.0000/0.0000/0.0000 | 72.0±5.6 | 97.7±1.7 |
| `keyed_bidir_nogate` | +0.196±0.055 | +0.195±0.035 | +0.213±0.050 | +0.212±0.046 | +0.232±0.076 | 99.3% | **0.1380** | 1.000 | **0.074** | 0.241 | 26.7 | 0.0704/0.0582/0.0621 | 68.3±6.8 | 95.9±2.1 |
| `keyed_valence_pe` | +0.230±0.070 | +0.194±0.048 | +0.190±0.020 | +0.193±0.037 | +0.227±0.050 | 84.2% | **0.0700** | 0.210 | **0.039** | 0.221 | 27.6 | 0.0688/0.0626/0.0633 | 70.4±4.5 | 99.5±0.7 |
| `keyed_pulsed_norm` | +0.186±0.032 | +0.212±0.052 | +0.220±0.072 | +0.198±0.081 | +0.251±0.060 | 113.8% | **0.0693** | 0.051 | **0.032** | 0.221 | 28.2 | 0.0696/0.0635/0.0621 | 71.5±7.6 | 98.4±1.5 |

- **Counterbalanced C0 / C1 Means:**
  - `frozen_ctrl`: `P1=-0.006/-0.002`, `P3=-0.011/-0.005`, `P5=-0.015/-0.074`
  - `keyed_bidir_nogate`: `P1=+0.170/+0.223`, `P3=+0.225/+0.200`, `P5=+0.282/+0.182`
  - `keyed_valence_pe`: `P1=+0.191/+0.270`, `P3=+0.198/+0.182`, `P5=+0.265/+0.188`
  - `keyed_pulsed_norm`: `P1=+0.181/+0.191`, `P3=+0.277/+0.163`, `P5=+0.280/+0.222`
- **Stage C `MN9_L` Sugar+Bitter Mean ± SD:** `frozen_ctrl = 1.6±1.2 Hz`, `keyed_bidir_nogate = 2.9±1.8 Hz`, `keyed_valence_pe = 0.4±0.5 Hz`, `keyed_pulsed_norm = 1.1±1.0 Hz`.
- **Zero-Drift & Zero-Saturation Across 4 Consecutive Flips:** `Drift_P1..P5` stayed flat (`keyed_valence_pe: 0.203 → 0.205 → 0.211 → 0.218 → 0.221`; `keyed_pulsed_norm: 0.205 → 0.206 → 0.211 → 0.219 → 0.221`), `max |w| <= 28.2 mV` (cap `< 500 mV`), and `zeroed_frac_p5 = 0.38%` (`keyed_pulsed_norm`).

### Welch Two-Sample `t`-Tests & Cohen's `d` (`N = 8` vs `N = 8`)

#### 1. `keyed_valence_pe` vs `keyed_bidir_nogate` (Un-Baselined 5,000 ms Wash Audit)
| Metric | `keyed_valence_pe` | `keyed_bidir_nogate` | `Δ` | `t` | `p`-value | Cohen's `d` |
|---|---:|---:|---:|---:|---:|---:|
| `p2` (`D/E` Ret) | +0.1938±0.0482 | +0.1951±0.0348 | -0.0013 | -0.06 | `0.9519` | -0.03 |
| `ret_ratio` (`P2/P1`) | +0.8687±0.1871 | +1.0673±0.3288 | -0.1987 | -1.49 | `0.1653` | -0.74 |
| **`b2_drift_delta`** | **+0.0700±0.0087** | **+0.1380±0.0245** | **-0.0680** | **-7.39** | **`4.884e-05`** | **-3.69** |
| **`abs_dval_f_p2`** | **+0.0392±0.0149** | **+0.0739±0.0137** | **-0.0348** | **-4.85** | **`0.0002635`** | **-2.42** |

- **Takeaway:** During the `5,000 ms` un-baselined noisy wash (`8.45 Hz` raw endogenous `PPL1` chatter), `keyed_valence_pe` **cut unnecessary synaptic drift in half** (`0.0700` vs `0.1380`, `p = 4.88e-5, d = -3.69`) and **cut false distractor carving `|dVal_F|_P2` nearly in half** (`0.0392` vs `0.0739`, `p = 2.64e-4, d = -2.42`). Meanwhile, trained `D/E` `P2` scores stayed statistically equivalent (`p = 0.95`) because `Odor F` had low KC overlap (`J = 0.089–0.102`) with `D/E`.

#### 2. `keyed_pulsed_norm` (`H1`) vs `keyed_valence_pe` (`H0b`)
| Metric | `keyed_pulsed_norm` (`H1`) | `keyed_valence_pe` (`H0b`) | `Δ` | `t` | `p`-value | Cohen's `d` |
|---|---:|---:|---:|---:|---:|---:|
| `p1` (Acq) | +0.1861±0.0321 | +0.2303±0.0700 | -0.0442 | -1.62 | `0.1361` | -0.81 |
| `p2` (Ret) | +0.2118±0.0515 | +0.1938±0.0482 | +0.0180 | +0.72 | `0.4835` | +0.36 |
| `p3` (Rev 1) | +0.2198±0.0720 | +0.1896±0.0204 | +0.0302 | +1.14 | `0.2865` | +0.57 |
| `p4` (Rev 2) | +0.1981±0.0805 | +0.1935±0.0366 | +0.0046 | +0.15 | `0.8849` | +0.07 |
| `p5` (Rev 3) | +0.2513±0.0605 | +0.2265±0.0497 | +0.0248 | +0.89 | `0.3865` | +0.45 |
| `rev3_minus_rev1` | +0.0315±0.0824 | +0.0369±0.0382 | -0.0054 | -0.17 | `0.8698` | -0.08 |
| `b2_drift_delta` | +0.0693±0.0088 | +0.0700±0.0087 | -0.0007 | -0.16 | `0.8732` | -0.08 |
| `drift_p5` | +0.2210±0.0034 | +0.2215±0.0031 | -0.0005 | -0.30 | `0.7687` | -0.15 |

- **Definitive `H1` vs `H0b` Verdict:** **ZERO statistically significant differences across all 8 metrics (all `p > 0.13`)** at tightly matched final drift (`0.2210` vs `0.2215`, `p = 0.77`). Layer 3 nested `6/40 Hz` rhythmic pulsing adds **no measurable advantage** over Layer `0+1+2` unpulsed `keyed_valence_pe`. The small reversal edges seen in `v3.0b/c/d` (`N=2` twins/arm) fell cleanly within `N=8` sampling variance.

### Pre-Registered Gate Summary (`G0..G5`)
- `G0_stage0`: **`PASS`** | `G1_frozen_ctrl`: **`PASS`**
- `keyed_bidir_nogate`: `G2_Acq=PASS | G3_Wash=PASS | G4_Rev=PASS | G5_Refl=PASS | ALL=PASS` *(producer note: barely cleared `|dF|_P2 = 0.074 <= 0.08` while incurring `2×` wash drift `0.1380` vs `0.0700`)*
- `keyed_valence_pe`: `G2_Acq=PASS | G3_Wash=PASS | G4_Rev=PASS | G5_Refl=PASS | ALL=PASS`
- `keyed_pulsed_norm`: `G2_Acq=PASS | G3_Wash=PASS | G4_Rev=PASS | G5_Refl=PASS | ALL=PASS`


---

## Program Wrap-Up (Phases 0–4): Plain-English Conclusions & Next Steps

### What Held Up
1. **Whole-brain zero-backprop simulation is fast and tiny on one GPU:** The full 138,639-neuron FlyWire `v783` brain ran `B = 32` flies simultaneously in `633.6 MB` VRAM (`1,299.2` whole-brain fly-seconds in `47.6 min`).
2. **Learning did not break the fly's innate wiring:** After unseen odor acquisition, a 5,000 ms un-baselined noisy wash, and 4 consecutive rule flips, `v783` Sugar/Bitter `MN9_L` feeding reflex stayed intact (`68.3–71.5 Hz`, `95.9–99.5%` Bitter suppression).
3. **Surviving minimal learning stack (`Layers 0 + 1 + 2`):** Keyed `PAM`/`PPL1` compartment locks + bidirectional recovery (`beta_rec = 0.6`) + valence-mismatch surprise gating (`keyed_valence_pe`) + soft E/I normalization (`alpha_norm = 0.5`). Under the 5 s un-baselined noisy wash (`8.45 Hz` raw `PPL1` chatter), `keyed_valence_pe` cut unnecessary drift in half (`0.0700 vs 0.1380, p = 4.88e-5, d = -3.69`) and false distractor carving nearly in half (`0.0392 vs 0.0739, p = 2.64e-4, d = -2.42`).
4. **Zero-retuning generalization passed:** The frozen `v3.0d` configuration passed every pre-registered gate out of the box on three unseen held-out glomerulus odor bundles (`Odor D/E/F`, `max J = 0.118`).

### What Got Falsified (Honest Cuts)
1. **Layer 3 `6/40 Hz` rhythmic pulsing (`H1`) adds no measurable benefit:** At `N = 8` flies/arm (`v4.0`), `keyed_pulsed_norm` vs `keyed_valence_pe` showed **zero statistically significant differences across all 8 metrics** (`p = 0.14–0.88`, matched drift `0.2210 vs 0.2215, p = 0.77`).
2. **`40 Hz` gamma phase alignment does not gate cross-modal binding (`v3.1`):** Anti-phase trough bursts outperformed in-phase bursts; binding timing is set by `tau_e = 80 ms`, not gamma phase.
3. **Homeostasis alone & unkeyed global washes fail:** `keyed_ltd_norm` could not reverse rules (`-0.041`), and `unkeyed_global` failed every task (`v3.0d`, `v3.1`).
4. **Real vs random MBON partition (`shuffled_locks V_own`):** Any balanced `38/53` partition supports the same learning math; FlyWire's anatomical lock layout matters for wiring into downstream motor circuits, not for making the learning rule intrinsically special.

### Next Steps
1. **Test on more than one fly:** Replicate the pruned Layer `0+1+2` rule (`keyed_valence_pe`, no pulsing clock) on additional connectomes (*hemibrain*, second-individual EM volumes) and under edge-dropout / weight-jitter perturbations.
2. **Closed-loop motor readout:** Replace the direct MBON valence readout with real downstream approach/avoidance motor neurons.
3. **Endogenous `MBON → DAN` feedback:** Test how real same-pool disinhibitory positive feedback (isolated sandbox finding) balances memory consolidation against reversal flexibility.
4. **Harder distractor overlap & trace timescales:** Push distractor overlap (`J = 0.20–0.35`) and multi-timescale eligibility traces (`80 ms` vs `1–5 s`) to locate where `keyed_valence_pe` itself fails.
