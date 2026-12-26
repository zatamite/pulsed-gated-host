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
| `v2.0` | Phase 2 | Homeostatic Banks | PLANNED | — |
| `v3.0` | Phase 3 | Pulsed PE Gating (`PE+ / PE-`) | PLANNED | — |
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

## Next Steps (`v2.0`+)

- Sync refreshed v2.1 `README.md` / `THEORY.md` from NotebookLM into local repo if desired.
- Design and execute **Phase 2 (`v2.0` — Homeostatic Banks)** on the exact same `v630` connectome and 200,000-edge `PlasticEdgeSet` baseline to test stabilization without erasing sugar/bitter MN9 selectivity.
