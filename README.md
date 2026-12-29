# pulsed-gated-host — *Putting the River in the Riverbed* (Arcs 1–4.5 Complete)

Computational neuroscience falsification lab testing zero-backpropagation learning, surprise gating, Central Complex compass steering, continuous spatial goal reversal, and zero-bypass sleep consolidation on real published adult *Drosophila* connectomes (**FlyWire `v630` / `v783`**, **Hemibrain `v1.2`**, and **MaleCNS `v1.0 r2_floor5 / W5_mod`**) using pure PyTorch CUDA sparse matrix-matrix (`SpMM`) simulation.

- **GitHub Repository (Public):** `https://github.com/zatamite/pulsed-gated-host`
- **Preprint v2.1 (Arcs 1–4.5 Complete):** [paper/River_in_the_Riverbed_Zenodo_Preprint.md](paper/River_in_the_Riverbed_Zenodo_Preprint.md) · [Release `v4.1` PDF Download](https://github.com/zatamite/pulsed-gated-host/releases/tag/v4.1)
- **Zenodo Preprint Record:** `https://zenodo.org/records/25674035`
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
| **Arc 4.5 (Clean-Up Closures)** | `DPM` sign-divergence CPU audit, `exp_a4_02e` Wake-2 `SoftEINormBank` surgical fix, `exp_a4_05` `1.0·d_slow` cross-pipeline local adaptation | `v783`, `MaleCNS v1.0` | `DPM` feedback loop ratio (`v783 APL 11.1%` vs `MC KC 3.3×`) mapped; `02e` `CD 95.6% / ABRev 50.7%` (active Wake-2 plasticity, not `SoftEINorm` alone); `05` `full_adapt` **halved `MaleCNS G_B2` (`0.224→0.114`)**, **cleared orig `eghh04 G_M2` (`0.1058 < 0.1095`)**, strict `< 0.08 FAIL`, **`v783 4/4 ALL_PASS`** | **COMPLETE** *(Release `v4.1`)* |

## Non-Negotiable Anti-Cheating Lab Charter

1. **Zero Hidden Backprop:** No `loss.backward()` or PyTorch autograd anywhere on connectome weights. All simulation loops execute under `@torch.no_grad()`.
2. **Zero Proxy Teaching Bridges (Enforced in Arc 4):** No Python direct-readout bypasses between compartments, and no per-odor baseline oracles. All teaching signals flow through real connectome synapses.
3. **No Fake FlyWire Data:** Real published connectomes fetched from `https://github.com/philshiu/Drosophila_brain_model` and `MaleCNS v1.0`.
4. **Log Real Numbers Only:** Every metric in `*_Master_Lab_Log.md` and `results/*.json` comes directly from executed runs. Failed gates are logged honestly as `FAIL` with matching-sign checks on both `dVal` and raw `drate`.
5. **Windows-Safe Python:** All file I/O uses `pathlib.Path` and explicit `encoding="utf-8"`.

---

## Plain-English Summary — What Held Up Across Arcs 1–4

1. **Whole-brain speed on a laptop GPU:** Running `32` parallel adult `FlyWire v783` brains (`138,639` neurons, `~15.05M` active edges) takes just **`634–736 MB` of VRAM** on an RTX 5070 Ti with `@torch.no_grad()` and zero backpropagation.
2. **The surviving 4-layer local rule (`keyed_local_mbon_pe`):** Freezing the innate sensorimotor scaffold (`Layer 0`), adding soft separate E/I normalization (`Layer 1`), keyed `PAM`/`PPL1` bidirectional plasticity (`Layer 2a`), and a **strictly local per-MBON outcome-mismatch gate** (`Layer 2b`, zero global pooling) cleared `5/5` Phase 4 gates:
   - **`2.5×` lower wash drift** than Arc 1's global `V_live` supervisor (`0.0278 vs 0.0700, p = 1.50e-7, d = -6.06`) and **`5.0×` below ungated plasticity** (`p = 2.52e-6`).
   - **`96.6%` retention at `41%` live KC overlap** (`Suite 2A`, `Blended 2D+2E`, `p = 1.92e-13, d = -14.88` vs global `V_live`) — the only intact arm.
   - **Structural robustness across `192` perturbed whole brains (`Suite 2B`):** learning and the innate `MN9_L` Sugar/Bitter feeding reflex stayed intact through **`±20%` global weight jitter** across all `15.05M` edges (`96.1%` Bitter suppression).
3. **3-fly audit & cross-sex replication:** Comparing `FlyWire v783` (F, TEM), `Hemibrain v1.2` (F, FIB-SEM), and `MaleCNS v1.0` (M, FIB-SEM) proved the `~1.7–1.9×` synapse density gap is a **microscope-pipeline effect, not sex**. Named `MBON` receptor locks agree **`97.1%` (`r = 0.998`)**, `369` shared bilateral descending neurons correlate at **`r = 0.923–0.994`**, and Central Complex opponent steering valves (`FB4O/FB4X → PFL3 → contra DNa02`) are **`100%` conserved**. On male `MaleCNS v1.0 W5_mod` (`G_4_3 / G_4_3b PASS`), clean `34+32` ACh GRNs revived `FB1H` Sugar-pause/Bitter-burst gating from `0.00 Hz` to **`+109.25 Hz` (`p = 1.12e-19`)**, and apples-to-apples inhibitory `DPM = −1` cleared **`7/8` `DAN_ab` replay pools**.
4. **Zero-bridge continuous 180° spatial goal reversal (`G_4_4 PASS`, `strict_all3_cs_loo`):** Clean `20+20` 100%-ACh GRNs (`RT-H2`, boosting `BITTER → FB1H` 3-hop drive **`2.71×`**) paired with `FullConnectomeGradedAPL(0.0008)` (`RT-H3`) cleared Stage-1 homing (`HCos1 = +0.524, PI_ds1 = +0.280, FC_c1 = +0.927`) and continuous 180° Stage-2 reversal (`HCos2 = +0.478, PI_ds2 = +0.226, FC_c2 = +0.834`, `p < 6e-04` vs all 3 controls, `max_loo_p < 1.3e-03`). *Caveat: driven primarily by the Bitter-burst anti-goal gate (`dgP = 0.993–0.999`) because `APL = 0.0008` suppressed Col 1 `FB1H` baseline to `1.25/0.94 Hz`.*
5. **Zero-bypass `γ → α/β` sleep consolidation (`G_4_2c`, `v783`, `DPM = +1`):** Turning off food/taste inputs, loosening `APL`, and replaying learned odors drives real `DAN_αβ` neurons through actual connectome wires to stamp a lasting copy into `α/β` that survives **exact `E_γ` wipe (`max|ΔE_γ| == 0.0`)** — clearing all 4 controls (`p < 0.01`, `12/12` `clone_same_sign = True`) on `M_ab`, `dVal`, and clone-centered `drate`.
6. **Independent cross-machine audit (`Mac Job 27 #557 PASS`):** Across all `12` scripts in `experiments/arc4/*.py`: `12/12` compile cleanly, **`0` hidden backprop / proxy bypasses / direct `FB1H` or `FC2AB` Poisson writes**, **`0` numerical discrepancies `> 1e-4`**, and **`31/31` lab-log spot-checks matched**.
7. **Coarse-riverbed sufficiency & `0.8 → 1.0` tonic-leak fix (Arc 4.5):** Treating `MaleCNS v1.0` (`N=1` FIB-SEM) as an **out-of-distribution cross-pipeline stress test** against `FlyWire v783` (`N=1` TEM) exposed a real 20% tonic leak in `keyed_local_mbon_pe` (`d - 0.8·d_slow`). Upgrading to `full_adapt` (`1.0·d_slow`) halved `MaleCNS` wash gate-open fraction (`0.224 → 0.114`), cut wash drift **`−51.7%` vs `nogate`** (`0.1058 < 0.1095`, clearing the original `eghh04` `G_M2` bar; strict `< 0.08` logged honestly as `FAIL`), and passed **`4/4 ALL_PASS`** on `v783` (`99.5%` `MN9_L` suppression). Pruning 76% of 1–4 synapse edges (`min_w = 5.0`) demonstrates **coarse-riverbed sufficiency for point-LIF / neuromorphic builds** (combining reduced FIB-SEM weak-edge static with point-LIF's lack of dendritic cable decay) rather than claiming real flies ignore fine contacts.

## What Got Falsified (Honest Cuts Across Arcs 1–4)

1. **`6/40 Hz` rhythmic pulsing clock (`H1`) & `40 Hz` gamma phase binding (`Arc 1`):** Zero significant gain over unpulsed `keyed_valence_pe` across all 8 metrics (`p = 0.14–0.88`), and anti-phase trough bursts beat in-phase bursts (`τe = 80 ms` sets binding, not gamma phase).
2. **Global homeostasis alone (`Arc 1`) & uncorrelated Gaussian "wet-brain" noise (`Arc 2`):** Homeostasis alone eroded Bitter suppression to `8–15%`; adding random membrane noise wiped out FDR-significant downstream steering from **`22 → 0` neurons**.
3. **`KC→KC` recurrence as cross-sex culprit & unverified `Odor D/E` steering (`Arc 2`):** Zeroing `KC→KC` still gave `maxJ = 0.637` (the real culprits were `ALLN` neurotransmitter sign inversions and FIB-SEM density). `Odor D/E` bypassed `LHPV10b1` (`0.00 Hz` on `DNa02`), fixed by `LH_Odor1/2` (`G_C1 PASS: p_dist = 1.42e-4`).
4. **`MaleCNS` `G_M2` hard female-calibrated `0.08` cutoff & `±30%` jitter cliff (`Arc 2`):** `keyed_local_mbon_pe` cut male wash drift dramatically (`0.1240` vs `0.2191 nogate`, `p = 1.99e-10, d = -8.17`) without retuning, yet missed the female `0.08` cutoff under `54.84 Hz` male `PPL1` wash. In `Suite 2B`, `MN9_L` Bitter suppression hit a cliff at `±30%` global jitter (`96.1% → 63.4%`).
5. **Arc 3B Python proxy sleep bridge (`SleepDPMMBON11Plasticity`) & Wake-2 `DPM` gating:** Demonstrated disjoint `γ`/`α/β` readout coexistence when `η_αβ = 0` (`exp_b3_03b`), **then failed unlocked Wake-2 (`exp_b3_05`)**: `DPM = 111.4–113.3 Hz` breached both `dpm_lo = 60` and `110` (`dpm110_protected = False`). *Formally retired.*
6. **`G_4_2c` raw-`drate` miss, `SoftEINormBank` Wake-2 bug, & `G_4_2d` (`v783 DPM = −1`):** Strict un-centered raw `drate` missed in `G_4_2c` due to an innate `±16.5 Hz` `B > A` offset, and `SoftEINormBank` (`alpha_norm = 0.5` every `10 ms`, `416.7×` larger than `eta_ab_wake = 0.0012`, `τ = 14.43 ms`) erased post-sleep Wake-2 weights (fixed in Web `v4.0` via per-lane `S_excAbAnchor` at `alpha = 0.02`). Flipping `DPM = −1` in `v783` (`exp_a4_02d`) pushed `DPM` to `108–146 Hz`, over-suppressed `MBON11`/`MBON_g_PAM`, and abolished replay/consolidation (`dVal r = 0.70–0.97`).

## Live Browser Observatory (`v4.0` — "Window Into the Mind", `FLYSUB03`)

Run the surviving zero-bypass `v783` subconnectome live in any desktop or mobile browser with **zero backend**:

- **Live App:** `https://zatamite.github.io/pulsed-gated-host/`
- **`FLYSUB03` Binary Subconnectome (`4.736 MB`):** `9,385` real `FlyWire v783` neurons, `811,786` static synapses, `62,261` plastic `KC → MBON` synapses, **`839` real excitatory `hDelta_ab → FC2AB` Central Complex goal synapses**, `FullConnectomeGradedAPL`, verified clean `20+20` ACh GRNs, and explicit axonal/dendritic `st_dan_role` tags.
- **Interactive Features:** Real zero-bypass `DAN_αβ` Sleep consolidation (`g_ax = 0.15, g_de = 3.0, i_ton = 0.18, APL = 0.0003, etaAbSleep = 0.001`), `25×` Wake timescale separation with post-sleep `S_excAbAnchor` (`alpha = 0.02`), one-click **`⚡ Wipe Short-Term (γ) Memory`** (`26,386` synapses — visually proves `α/β LT` stays intact), portable `.fly` snapshot export/import, and **`9/9 PASS`** automated engine verification (`demo/scripts/test_browser_engine_v4.mjs`).

## Current Open Frontiers (Post-Arc-4)

1. **Unsupervised per-specimen baseline adaptation:** Replace fixed female-calibrated `Hz` constants so cross-specimen wash gates (`G_M2` on `MaleCNS v1.0`) adapt automatically to each connectome's tonic baseline.
2. **Balanced bidirectional `FB1H` teaching in `G_4_4`:** Lift Col 1 `FB1H` baseline above `1 Hz` without losing `KC` sparsity so Stage-2 goal reversal uses both Sugar-pause *and* Bitter-burst signals equally.
3. **Cross-connectome `DPM` sign & raw-`drate` asymmetry:** Resolve why inhibitory `DPM = −1` rescues `MaleCNS W5_mod` yet collapses `v783`, and characterize the innate `B > A` `MBON_αβ_PAM` baseline offset.
4. **Full articulated 3D `NeuroMechFly v2` closed-loop control:** Expand the browser observatory's embodied kinematics toward full multi-leg micro-CT articulation driven by live descending neurons.

## Repository Layout (Arcs 1–4)

```text
pulsed-gated-host/
├── README.md
├── THEORY.md · PGHH_Master_Lab_Log.md            # Arc 1 (SEALED)
├── THEORY_EGHH.md · EGHH_Master_Lab_Log.md       # Arc 2
├── THEORY_ARC3.md · ARC3_Master_Lab_Log.md       # Arc 3A
├── THEORY_ARC3B.md · ARC3B_Master_Lab_Log.md     # Arc 3B
├── ARC3_Summary.md                               # Arc 3A & 3B honest summary
├── THEORY_ARC4.md · ARC4_Master_Lab_Log.md       # Arc 4 (zero-bypass riverbed)
├── ARC4_Summary.md                               # Arc 4 headline gate summary
├── requirements.txt
├── configs/
├── scripts/                                      # Connectome download & annotation tools
├── src/                                          # Shared CUDA LIF / SpMM / plasticity modules
├── experiments/
│   ├── exp00..exp04*.py                          # Arc 1 (PGHH Phases 0–4)
│   ├── eghh01..eghh04*.py                        # Arc 2 (EGHH v1.0)
│   ├── arc3/                                     # Arc 3A (CX compass & FB1H homing)
│   ├── arc3b/                                    # Arc 3B (sleep replay & proxy retirement)
│   ├── arc4/                                     # Arc 4 (12 audited zero-bypass scripts)
│   └── sandbox/                                  # Scratch audits (unlogged)
├── results/                                      # Verified JSON metrics & Arc 4 figures
├── paper/
│   ├── River_in_the_Riverbed_Zenodo_Preprint.md  # Preprint v2.1 (Arcs 1–4.5 Complete)
│   ├── River_in_the_Riverbed_Zenodo_Preprint.pdf # Rebuilt PDF (Release v4.1)
│   ├── build_pdf.py                              # Markdown -> HTML -> Edge headless PDF
│   ├── generate_figures.py
│   └── figures/fig1..fig11*.png
└── demo/
    ├── assets/                                   # Exported FLYSUB subconnectomes
    ├── scripts/
    │   ├── export_v783_subconnectome_v4.py       # Builds FLYSUB03 (v4.0)
    │   └── test_browser_engine_v4.mjs            # 9/9 automated engine tests
    └── web/                                      # Vite + Three.js + WebWorker app
```

## Quick Start (Windows PowerShell / RTX 5070 Ti 12 GB)

```powershell
# 1. Create virtual environment with CUDA 12.8 PyTorch (Blackwell sm_120)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Fetch real FlyWire connectome tables
.\.venv\Scripts\python.exe scripts\download_flywire.py

# 3. Run Arc 4 headline zero-bypass experiments
.\.venv\Scripts\python.exe experiments\arc4\exp_a4_02c_phasic_dan_consolidation.py
.\.venv\Scripts\python.exe experiments\arc4\exp_a4_03b_malecns_dpm_minus1_replay.py
.\.venv\Scripts\python.exe experiments\arc4\exp_a4_04a_stage2_reversal_arena.py

# 4. Browser Observatory v4.0 — run engine tests & local dev server
node demo\scripts\test_browser_engine_v4.mjs
cd demo\web; npm run dev

# 5. Rebuild Preprint v2.0 PDF (requires Edge headless on Windows)
.\.venv\Scripts\python.exe paper\build_pdf.py
```

---

<details>
<summary><strong>Arc 1 Archive — PGHH Phases 0–4 (Sealed Record)</strong></summary>

### FlyWire Connectome Lineages

- **`v630` (127,400 neurons, 14,687,178 CSR edges):** Sugar/Bitter proboscis extension reflex lineage (**Phases 0–2.1**), matching Shiu et al. (2024).
- **Repaired `v783` (138,639 neurons, 62,261 `KC → MBON` plastic edges):** Mushroom Body learning, cross-modal binding, and Phase 4 stress-test lineage (**Phases 3.0–4.0**), with hemispheric graded non-spiking `APL_L`/`APL_R` (`apl_gain = 0.002`, `tau_apl = 5.0 ms`) and Antennal Lobe NT-sign repair (`112,609` mislabeled GABA/Glutamate edges flipped to `-1`; `32,756` non-ionotropic ALLN `5-HT/DA/OA` edges muted to `0`).

### 5-Phase Falsification Roadmap & Verdicts

| Phase | Lineage | Purpose | Executed Verdict & Headline Result |
|---|---|---|---|
| **Phase 0 (`v0.0`)** | `v630` | **The Dry Riverbed:** Reproduce Shiu et al. (2024) sugar-evoked MN9 extension & bitter suppression on CUDA (`SpMM`). | **`PASS`** — `MN9_L = 77.0 → 2.0 Hz` (`97.4%` Bitter supp); `B=16` VRAM `0.281 GB`. |
| **Phase 1 (`v1.0`)** | `v630` | **Controlled Erosion:** Unfreeze 200k recurrent edges under ungated 3-factor STDP (`M(t) = 1.0`, no homeostasis). | **`PASS` (destabilization confirmed)** — `eta=1e-2` avalanche at `~1.65 s` (`91.05 Hz`, `max \|w\| = 5,533 mV`). |
| **Phase 2 (`v2.0`)** | `v630` | **Homeostatic Banks:** Rate scaling & soft E/I normalization vs ungated `M(t) = 1.0` wash. | **`FAIL`** — Blowup tamed (`340.6 mV`), but Bitter supp eroded to `8–15%`. |
| **Phase 2.1 (`v2.1`)** | `v630` | **Surprise-Gate Rescue:** Local `SplitPEGate` (`PE+/PE-`) + soft bounds. | **`PASS` (`6/6` gates)** — `Supp = 86.4%` (`1e-2`) / `100%` (`1e-3`), `+87.3 pp` vs `continuous`. |
| **Phase 3.0 (`v3.0–v3.0d`)** | `v783` | **Keyed-Channel MB Cue Reversal:** `8 arms × 2 twins` (`B=16`) on `62,261` `KC→MBON` edges. | **`v3.0/b/c FAIL → v3.0d PASS`** — AL NT-sign repair dropped `max J` to `0.108`; `Acq +0.183`, `Ret +0.187 [102%]`, `Rev +0.219`. |
| **Phase 3.1 (`v3.1`)** | `v783` | **Cross-Modal Binding (`H0` vs `H0b` vs `H1`):** Compound training, zero-shot transfer, gamma phase test. | **`5/6 PASS` (`FAIL` gamma phase)** — Anti-phase beat in-phase (`+0.265/+0.291` vs `+0.225/+0.227`). |
| **Phase 4 (`v4.0`)** | `v783` | **`B=32` Held-Out Stress & Final Falsification:** Zero retuning, `Odor D/E/F`, 4 flips, 5 s noisy wash, `MN9_L` check. | **`ALL GATES PASS` (`H1` retired)** — `633.6 MB` VRAM; `valence_pe` halved wash drift (`p = 4.88e-5`); `H1` vs `H0b` `p = 0.14–0.88`; `MN9_L 68–72 Hz (96–99.5% supp)`. |

### Sealed Arc 1 Commands

```powershell
# Phases 0–2.1 (v630 Sugar/Bitter reflex lineage)
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py
.\.venv\Scripts\python.exe experiments\exp01_erosion.py
.\.venv\Scripts\python.exe experiments\exp02_homeostasis.py --device cuda
.\.venv\Scripts\python.exe experiments\exp02b_surprise_rescue.py --device cuda --tau-fast 150 --tau-pred 600 --pe-thresh 0.55 --k-pe 10 --tag calibrated

# Phases 3.0–4.0 (repaired v783 Mushroom Body lineage)
.\.venv\Scripts\python.exe experiments\exp03_mb_cue_reversal.py --version v783 --repair-al-nt-signs --apl-gain 0.002 --eta 0.045 --tau-e 80 --iti-ms 500 --n-cycles 3 --device cuda --tag v783
.\.venv\Scripts\python.exe experiments\exp03_1_cross_modal_binding.py --device cuda
.\.venv\Scripts\python.exe experiments\exp04_stress_falsification.py --device cuda

# Synthetic shape-only smoke test (never logged as FlyWire)
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py --synthetic-smoke-test
```

</details>
