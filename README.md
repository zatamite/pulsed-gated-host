# pulsed-gated-host (`PGHH` — Phases 0–4 Complete)

Computational neuroscience falsification lab testing the **Pulsed Gated-Host Hypothesis (PGHH)** on the full adult *Drosophila* connectome (FlyWire, Shiu et al. 2024) using pure PyTorch CUDA sparse matrix-matrix (`SpMM`) simulation.

- **GitHub Repository (Private):** `https://github.com/zatamite/pulsed-gated-host`
- **NotebookLM Workspace:** [Pulsed Gated-Host Connectome Research (PGHH v2.0)](https://notebook.google.com/notebook/b011a16d-eb46-4282-a3a0-4eab50f92b7e)
- **Master Lab Log:** [PGHH_Master_Lab_Log.md](PGHH_Master_Lab_Log.md)
- **Formal Theory & Post-Phase-4 Synthesis:** [THEORY.md](THEORY.md)

## Non-Negotiable Anti-Cheating Lab Charter

1. **Zero Hidden Backprop:** No `loss.backward()` or PyTorch autograd anywhere on connectome weights. All simulation loops execute under `@torch.no_grad()`.
2. **No Fake FlyWire Data:** Real published FlyWire connectivity and completeness tables are fetched from `https://github.com/philshiu/Drosophila_brain_model`. Any download failure exits loudly with manual instructions. A separate `--synthetic-smoke-test` CLI flag exists strictly for tensor-shape checks and labels all output as synthetic.
3. **Log Real Numbers Only:** Every metric in `PGHH_Master_Lab_Log.md` and `results/*.json` comes directly from executed GPU runs. Failed gates are logged honestly as `FAIL`.
4. **Windows-Safe Python:** All file I/O uses `pathlib.Path` and explicit `encoding="utf-8"`.

## FlyWire Connectome Lineages

- **`v630` (127,400 neurons, 14,687,178 CSR edges):** Used strictly for the Sugar/Bitter proboscis extension reflex lineage (**Phases 0–2.1**), matching Shiu et al. (2024).
- **Repaired `v783` (138,639 neurons, 62,261 `KC → MBON` plastic edges):** Used for the Mushroom Body learning, cross-modal binding, and Phase 4 stress-test lineage (**Phases 3.0–4.0**), with two explicitly documented biophysical calibrations:
  1. Hemispheric graded non-spiking `APL_L` / `APL_R` inhibition (`apl_gain = 0.002`, `tau_apl = 5.0 ms`; spiking APL out-edges zeroed in `W_csr`).
  2. Antennal Lobe neurotransmitter-sign repair (`repair_al_nt_signs=True`: `112,609` mislabeled GABA/Glutamate edges flipped to `-1`; `32,756` non-ionotropic ALLN `5-HT/DA/OA` edges muted to `0`; `KC→KC` untouched at `1.0×`).

## Repository Layout

```text
pulsed-gated-host/
├── README.md
├── THEORY.md
├── PGHH_Master_Lab_Log.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── master_log_drive.json
├── data/
│   └── .gitkeep
├── scripts/
│   ├── download_flywire.py
│   ├── fetch_flywire_annotations.py
│   ├── build_mb_circuit_v630.py
│   └── sync_master_log.py
├── src/
│   ├── __init__.py
│   ├── connectome.py
│   ├── neurons.py
│   ├── plasticity.py
│   ├── homeostasis.py
│   ├── gating.py
│   └── mb_plasticity.py
├── experiments/
│   ├── exp00_dry_riverbed.py
│   ├── exp01_erosion.py
│   ├── exp02_homeostasis.py
│   ├── exp02b_surprise_rescue.py
│   ├── exp03_mb_cue_reversal.py
│   ├── exp03_1_cross_modal_binding.py
│   ├── exp04_stress_falsification.py
│   └── sandbox/
│       └── README.md
└── results/
    ├── .gitkeep
    └── exp*_metrics*.json
```

## 5-Phase Falsification Roadmap & Verdicts

| Phase | Lineage | Purpose | Executed Verdict & Headline Result |
|---|---|---|---|
| **Phase 0 (`v0.0`)** | `v630` | **The Dry Riverbed:** Verify static FlyWire LIF connectome reproduces Shiu et al. (2024) sugar-evoked MN9 extension & bitter suppression on CUDA (`SpMM`). | **`PASS`** — `MN9_L = 77.0 → 2.0 Hz` (`97.4%` Bitter suppression); `B=16` VRAM `0.281 GB`. |
| **Phase 1 (`v1.0`)** | `v630` | **Controlled Erosion:** Unfreeze 200k recurrent edges under ungated 3-factor STDP (`M(t) = 1.0`, no homeostasis). | **`PASS` (destabilization confirmed)** — `eta=1e-2` epileptic avalanche at `~1.65 s` (`91.05 Hz`, `drift = 57.87`, `max \|w\| = 5,533 mV`). |
| **Phase 2 (`v2.0`)** | `v630` | **Homeostatic Banks:** Test rate scaling & soft E/I normalization against ungated `M(t) = 1.0` wash. | **`FAIL`** — Weight blowup tamed (`max \|w\| = 340.6 mV`), but continuous `M(t)=1.0` eroded Bitter suppression (`8–15%`). |
| **Phase 2.1 (`v2.1`)** | `v630` | **Surprise-Gate Rescue:** Add local `SplitPEGate` (`PE+/PE-`) + soft bounds. | **`PASS` (`6/6` gates)** — Calibrated `pe_gate` held `Supp = 86.4%` (`1e-2`) / `100%` (`1e-3`), `+87.3 pp` vs `continuous` at matched drift. |
| **Phase 3.0 (`v3.0–v3.0d`)** | `v783` | **Keyed-Channel MB Cue Reversal:** `8 arms × 2 twins` (`B=16`) learning, neutral wash, and reversal on `62,261` `KC→MBON` edges. | **`v3.0/b/c FAIL → v3.0d PASS`** — AL NT-sign repair dropped `max J` to `0.108`. `keyed_pulsed_norm` passed all gates (`Acq +0.183`, `Ret +0.187 [102%]`, `Rev +0.219`); `keyed_local_pe` reproduced rigidity trap (`Rev +0.126` vs `val_pe +0.189`); `unkeyed_global` & `ltd_norm` failed. |
| **Phase 3.1 (`v3.1`)** | `v783` | **Cross-Modal Binding (`H0` vs `H0b` vs `H1`):** Compound odor+light training, zero-shot unimodal transfer, in-phase vs anti-phase gamma test. | **`5/6 PASS` (`FAIL` Gate 6: gamma phase falsified)** — Both `H0b_coinc_val_pe` & `H1_pulsed_inphase` passed compound binding, zero-shot transfer, wash, and reversal; `H1_pulsed_antiphase` beat `inphase` (`Vis +0.265/+0.291` vs `+0.225/+0.227`), showing `tau_e = 80 ms` sets binding, not `40 Hz` gamma phase. |
| **Phase 4 (`v4.0`)** | `v783` | **`B=32` Held-Out Stress & Final Falsification:** Zero retuning from `v3.0d`, `N=8` flies/arm, brand-new `Odor D/E/F`, 4 consecutive flips (`Acq→Rev1→Rev2→Rev3`), 5 s un-baselined noisy wash, final innate `MN9_L` reflex check. | **`ALL GATES PASS` (`H1` vs `H0b` closed)** — `633.6 MB` VRAM, `1,299.2` fly-seconds. `valence_pe` cut wash drift (`0.0700 vs 0.1380`, `p = 4.88e-5, d = -3.69`) & false distractor carving (`0.0392 vs 0.0739`, `p = 2.64e-4, d = -2.42`) in half vs `nogate`. `H1` vs `H0b` showed **zero significant difference across all 8 metrics (`p = 0.14–0.88`)**. Final `MN9_L` preserved (`68–72 Hz`, `96–99.5%` Bitter supp). |

## Human-Readable Conclusions

### What Held Up
1. **A real whole-brain fly connectome runs fast on a single laptop GPU:** The full 138,639-neuron FlyWire `v783` brain runs 32 flies in parallel in just **`633.6 MB` of VRAM** (~`1,299` simulated fly-seconds per `47.6 min` run) with zero backpropagation.
2. **Innately wired behavior is rock-solid and separable from learning:** Even after learning new smells, enduring 5 seconds of noisy chatter, and flipping rules 4 times in a row, the fly's Sugar/Bitter feeding reflex stayed virtually identical (`68–72 Hz`, `96–99.5%` Bitter suppression).
3. **Four local ingredients are genuinely required for flexible, durable, zero-backprop memory:**
   - **Keyed compartment locks** (`PAM` reward vs `PPL1` punishment channels — a single global chemical wash failed every test).
   - **Bidirectional plasticity** (LTD + opposing-valence recovery LTP — homeostasis alone could not reverse learned rules).
   - **Valence-mismatch surprise gating** (local neuron-level PE gating got trapped in reversal rigidity; adding compartment valence mismatch broke out cleanly and cut unnecessary wash drift and false distractor carving in half during un-baselined chatter, `p < 0.0003`).
   - **Soft separate E/I normalization** (kept `max |w| <= 28.2 mV` and drift flat across 4 consecutive rule epochs with zero runaway saturation).
4. **Zero-retuning generalization works:** The exact rule tuned on `Odor A/B/C` passed every gate out of the box on three unseen held-out glomerulus bundles (`Odor D/E/F`).

### What Got Falsified (Honest Cuts)
1. **The `6/40 Hz` rhythmic pulsing clock (`H1`) is NOT needed:** Across `v3.1` and `v4.0` (`N = 8` flies/arm), adding nested theta/gamma pulsing produced **no measurable gain** over unpulsed `keyed_valence_pe` (`H0b`) across all 8 metrics (`p = 0.14–0.88`, matched drift `0.2210 vs 0.2215`). The apparent small edge in `v3.0b/c/d` (`N = 2` twins/arm) was small-sample noise.
2. **Millisecond `40 Hz` gamma phase alignment does NOT gate cross-modal binding (`v3.1`):** Anti-phase trough bursts outperformed in-phase visual bursts because the `tau_e = 80 ms` eligibility trace bridges `~15–20 ms` gamma gaps; temporal binding is governed by `tau_e`, not gamma phase.
3. **Specificity lives at the motor readout, not inside the MB partition (`v3.0b–d`):** A randomly permuted `38/53` MBON lock partition (`shuffled_locks`, measured on its own `V_own` axis) learned and reversed just as well as real FlyWire locks. Real anatomy matters for hooking those MBONs into downstream approach/avoidance motor circuits, not for making the learning math special.
4. **Data hygiene beats ad-hoc tuning:** The single biggest modeling bug was not `KC→KC` recurrence—it was inverted inhibitory/modulatory signs on `ALLN` neurons in `Connectivity_783.parquet` (`145k+` edges). Auditing real connectivity caught it cleanly.

## Next Steps

1. **Test Beyond One Fly (Connectome Generalization):** FlyWire `v783` is a single adult female *Drosophila* brain. Validate the surviving Layer `0+1+2` rule (`keyed_valence_pe` + soft E/I norm, **no** pulsing clock) on independent connectomes (e.g., Janelia *hemibrain* or upcoming male *Drosophila* / second-individual EM datasets) and under controlled structural perturbations (edge dropout / weight jitter) to confirm results aren't fragile artifacts of one specimen.
2. **Close the Loop (`MBON → Downstream Motor`):** Replace our direct MBON valence readout (`V = (R_ppl1 - R_pam) / (R_ppl1 + R_pam + 1)`) with actual downstream fly locomotion / steering / proboscis-extension motor neurons inside the full connectome.
3. **Model Endogenous `MBON → DAN` Feedback Carefully:** An isolated sandbox audit indicated native `v783` `MBON → DAN` pathways are strong and skewed toward *same-pool disinhibitory positive feedback* (consolidation/lockup) rather than opposite-pool extinction. Any future closed-loop neuromodulation work should test how real feedback balances memory locking vs flexibility without breaking reversal.
4. **Explore Multi-Timescale Eligibility & Harder Distractors:** Test `Odor F` distractors with *higher* KC overlap against `D/E` (`J = 0.20–0.35`) and multi-timescale eligibility traces (fast `80 ms` vs slower `1–5 s` trace conditioning) to probe where `keyed_valence_pe` itself hits its limits.

## Quick Start (Windows / RTX 5070 Ti 12 GB)

```powershell
# 1. Create virtual environment with CUDA 12.8 PyTorch (Blackwell sm_120)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Fetch real FlyWire connectome tables and verify neuron IDs
.\.venv\Scripts\python.exe scripts\download_flywire.py

# 3. Phases 0–2.1 (v630 Sugar/Bitter reflex lineage)
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py
.\.venv\Scripts\python.exe experiments\exp01_erosion.py
.\.venv\Scripts\python.exe experiments\exp02_homeostasis.py --device cuda
.\.venv\Scripts\python.exe experiments\exp02b_surprise_rescue.py --device cuda --tau-fast 150 --tau-pred 600 --pe-thresh 0.55 --k-pe 10 --tag calibrated

# 4. Phases 3.0–4.0 (repaired v783 Mushroom Body lineage)
.\.venv\Scripts\python.exe experiments\exp03_mb_cue_reversal.py --version v783 --repair-al-nt-signs --apl-gain 0.002 --eta 0.045 --tau-e 80 --iti-ms 500 --n-cycles 3 --device cuda --tag v783
.\.venv\Scripts\python.exe experiments\exp03_1_cross_modal_binding.py --device cuda
.\.venv\Scripts\python.exe experiments\exp04_stress_falsification.py --device cuda
```

Smoke test (synthetic graph strictly for shape verification, never logged as FlyWire):

```powershell
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py --synthetic-smoke-test
```
