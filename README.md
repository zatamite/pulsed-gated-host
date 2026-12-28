# pulsed-gated-host — *Putting the River in the Riverbed* (Arcs 1–4 Complete)

Computational neuroscience falsification lab testing zero-backpropagation learning, surprise gating, compass steering, and multi-timescale consolidation on real published adult *Drosophila* connectomes (**FlyWire `v630` / `v783`** and **MaleCNS `v1.0 r2_floor5`**) using pure PyTorch CUDA sparse matrix-matrix (`SpMM`) simulation.

- **GitHub Repository (Public):** `https://github.com/zatamite/pulsed-gated-host`
- **Zenodo Preprint:** `https://zenodo.org/records/25674035`
- **Live Browser Observatory (`v4.0`, Zero-Backend):** `https://zatamite.github.io/pulsed-gated-host/`
- **NotebookLM Workspace:** [Pulsed Gated-Host Connectome Research (PGHH v2.0)](https://notebook.google.com/notebook/b011a16d-eb46-4282-a3a0-4eab50f92b7e)
- **Arc Documents:**
  - **Arc 1 (`PGHH v0.0–v4.0`, SEALED):** [THEORY.md](THEORY.md) · [PGHH_Master_Lab_Log.md](PGHH_Master_Lab_Log.md)
  - **Arc 2 (`EGHH v1.0`):** [THEORY_EGHH.md](THEORY_EGHH.md) · [EGHH_Master_Lab_Log.md](EGHH_Master_Lab_Log.md)
  - **Arc 3A (CX Compass & `FB1H` Goal Memory):** [THEORY_ARC3.md](THEORY_ARC3.md) · [ARC3_Master_Lab_Log.md](ARC3_Master_Lab_Log.md)
  - **Arc 3B (Sleep Replay & `γ → α/β` Closure):** [THEORY_ARC3B.md](THEORY_ARC3B.md) · [ARC3B_Master_Lab_Log.md](ARC3B_Master_Lab_Log.md) · [ARC3_Summary.md](ARC3_Summary.md)
  - **Arc 4 (Zero-Bypass Biophysical Riverbed Upgrade):** [THEORY_ARC4.md](THEORY_ARC4.md) · [ARC4_Master_Lab_Log.md](ARC4_Master_Lab_Log.md) · [ARC4_Summary.md](ARC4_Summary.md)

## Program-Wide Arc Ledger (Passes, Proxy Bridges & Honest Fails)

| Arc | Scope | Connectome(s) | Headline Result | Status |
|---|---|---|---|---|
| **Arc 1 (`PGHH v0.0–v4.0`)** | Erosion control, homeostasis, `SplitPEGate`, MB reversal, cross-modal binding, `B=32` stress test | `FlyWire v630`, `v783` | `v4.0` `valence_pe` halved wash drift (`0.0700 vs 0.1380, p=4.88e-5`) & preserved `MN9_L` (`96–99.5%` supp); **`6/40 Hz` pulsing clock (`H1`) falsified** (`p=0.14–0.88`) | **SEALED** *(Connectome-Routed PASS)* |
| **Arc 2 (`EGHH v1.0`)** | Wet riverbed (`eghh01`), local per-MBON mismatch gate (`eghh02`), closed-loop 2D arena (`eghh03`), `MaleCNS` Suites 1/1B/3 | `v783`, `MaleCNS v1.0` | `eghh02` **`5/5 PASS`** (`2.5×` lower wash drift than `V_live`, `p=1.50e-7`); `Suite 1B MaleCNS` **`3/4 PASS`**; `Suite 3 LH_Odor1/2` **`3/5 PASS` (`G_C1` PASS)**; `eghh01`, `eghh03`, `Suite 1` **`FAIL`** | **COMPLETE** *(mixed honest verdicts)* |
| **Arc 3A (Compass & Goal Memory)** | `EPG/FC2 → PFL3/DNa03 → DNa02` steering (`exp_a3_04–07`) & endogenous `FB1H` 2D homing (`exp_a3_08–12`) | `v783`, `MaleCNS v1.0` | 3-route steering bias **`PASS`** (`+5.12 Hz, p=0.0041`); `MaleCNS` bypass closure **`PASS`** (`p=0.254`); `exp_a3_12` Stage-1 zero-bridge homing **`PASS`** (`8/8 FC2 cos=+0.959, PI_dwell=+0.750, p=3.39e-3`); Stage-2 1s reversal & `MaleCNS FB1H` silence **`FAIL`** | **COMPLETE** *(Connectome-Routed)* |
| **Arc 3B (Sleep Replay & `γ → α/β`)** | Unlabeled `DAN_αβ` replay (`G_B1`), `DPM+MBON11` consolidation (`G_B2–B4`), unlocked Wake-2 test (`exp_b3_05`) | `v783`, `MaleCNS v1.0` | `G_B1` **`FAIL`** (uniform `w_syn`); `exp_b3_04a` `MaleCNS` clone-centered `PPL106` hit (`p=3.78e-4`, raw null); **`Proxy Bridge`** `exp_b3_03b` **`G_B3 PASS`** (`η_αβ=0` coexistence, `p≤2.26e-5`); `G_B2` (`exp_b3_02/02b`), `G_B4` (`exp_b3_04b`, neg `drate_ab`), & `exp_b3_05` (`dpm110_protected=False`, Wake-2 `DPM=111–113 Hz`) **`FAIL`** — proxy retired | **CLOSED** *(see [ARC3_Summary.md](ARC3_Summary.md))* |
| **Arc 4 (Zero-Bypass Riverbed)** | Clean `20+20` ACh GRNs (`RT-H2`), `FullConnectomeGradedAPL` (`RT-H3`), zero-bypass `DAN_αβ` sleep consolidation (`G_4_2c/d`), `MaleCNS W5_mod` (`G_4_3/3b`), 2D continuous reversal (`G_4_4`) | `v783`, `MaleCNS v1.0 W5_mod` | **`G_4_4 PASS`** (`strict_all3_cs_loo`, `HCos2=+0.478, p=5.29e-5`); **`G_4_3b MaleCNS DPM=−1 PASS`** (`7/8 DAN_ab` pools + `FB1H p=1.12e-19`); `G_4_2c` unanimous `M_ab`/`dVal`/cc-`drate PASS` after exact `E_γ` wipe (`SoftEINorm` Wake-2 bug caught); `G_4_2d v783 DPM=−1` **`FAIL`**; **Mac Job 27 audit `PASS`** (`0` bypasses, `31/31` stats) | **COMPLETE** *(see [ARC4_Summary.md](ARC4_Summary.md))* |

## Non-Negotiable Anti-Cheating Lab Charter

1. **Zero Hidden Backprop:** No `loss.backward()` or PyTorch autograd anywhere on connectome weights. All simulation loops execute under `@torch.no_grad()`.
2. **Zero Proxy Teaching Bridges (Enforced in Arc 4):** No Python direct-readout bypasses between compartments, and no per-odor baseline oracles. All teaching signals flow through real connectome synapses.
3. **No Fake FlyWire Data:** Real published connectomes fetched from `https://github.com/philshiu/Drosophila_brain_model` and `MaleCNS v1.0`.
4. **Log Real Numbers Only:** Every metric in `*_Master_Lab_Log.md` and `results/*.json` comes directly from executed runs. Failed gates are logged honestly as `FAIL` with matching-sign checks on both `dVal` and raw `drate`.
5. **Windows-Safe Python:** All file I/O uses `pathlib.Path` and explicit `encoding="utf-8"`.

---

## Arc 1 Archive — `PGHH` Phases 0–4 (Sealed)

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
