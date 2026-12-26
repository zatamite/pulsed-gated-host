# THEORY_EGHH — Embodied Gated-Host Hypothesis (`EGHH v1.0`, Arc 2)

> **Thesis 2 Pre-Registration (Separate from Sealed Arc 1):**
> This document launches **Arc 2 (`EGHH v1.0`)** — *"Putting the River in the Riverbed."*
> Arc 1 (`PGHH`, [THEORY.md](THEORY.md), [PGHH_Master_Lab_Log.md](PGHH_Master_Lab_Log.md)) is **sealed verbatim** as our completed falsification record (`v0.0–v4.0`). Nothing in Arc 1 is rewritten here.

---

## 1. Lineage & Inheritance from Arc 1 (`PGHH`)

### Carried Forward Verbatim (Survived Arc 1 Falsification)
- **Substrate:** Repaired FlyWire `v783` adult *Drosophila* connectome (`138,639` neurons, `15.09M` edges) with two explicitly documented biophysical calibrations:
  1. Hemispheric graded non-spiking `APL_L` / `APL_R` inhibition (`apl_gain = 0.002`, `tau_apl = 5.0 ms`; `6,221` spiking APL out-edges zeroed in `W_csr`).
  2. Antennal Lobe neurotransmitter-sign repair (`repair_al_nt_signs=True`: `112,609` mislabeled `GABA`/`Glutamate` edges flipped to `-1`; `32,756` non-ionotropic ALLN `5-HT/DA/OA` edges muted to `0`; `KC→KC` left untouched at `1.0×`).
- **Plastic Canal (`Layer 0`):** Frozen innate sensorimotor brainstem; targeted plasticity restricted to the `62,261` verified `KC → MBON` synapses (innate `MN9_L` Sugar/Bitter reflex preserved at `68–72 Hz`, `96–99.5%` Bitter suppression).
- **Homeostatic Bank (`Layer 1`):** Soft separate E/I incoming synaptic budget normalization (`alpha_norm = 0.5`, `10 ms` cadence) + soft weight ceiling (`2.5× max(|w_init|, w_syn)`) + Dale's-law sign floor (`max |w| <= 28.2 mV` across 4 rule flips).
- **Keyed Bidirectional Plasticity (`Layer 2a`):** `PAM`-dominant (`38` MBONs) vs `PPL1`-dominant (`53` MBONs) compartment locks with LTD + opposing-valence recovery LTP (`beta_rec = 0.6`, `tau_e = 80 ms`, `eta = 4.5e-2`).
- **Surprise & Mismatch Gating (`Layer 2b`):** Local `SplitPEGate` (`tau_fast = 150 ms`, `tau_pred = 600 ms`, `pe_thresh = 0.55`, `k_pe = 10`) + mismatch gating (halved un-baselined wash drift `0.0700 vs 0.1380`, `p = 4.88e-5, d = -3.69`, and false distractor carving `0.0392 vs 0.0739`, `p = 2.64e-4, d = -2.42` in `v4.0`).

### Retired from Arc 1 (Honestly Falsified)
- **Layer 3 Nested `6/40 Hz` Rhythmic Pulsing Clock (`H1`):** Retired. `v3.1` falsified `40 Hz` gamma phase selectivity (anti-phase beat in-phase), and `v4.0` (`N = 8` flies/arm) showed zero statistically significant gain across all 8 metrics (`p = 0.14–0.88`).
- **Naive Somatic `MBON → DAN` Self-Regulation:** Retired as an off-the-shelf omission/extinction engine. On repaired `v783`, extreme carving only nudged `PPL1` by `±1.6 Hz` (`±1%` of US burst) and `PAM` by `±0.13 Hz` (`task-824`).

---

## 2. Core Thesis 2 Problem Statement ("Putting the River in the Riverbed")

Arc 1 solved **erosion control for one plastic canal** — it did **not** put a living river in the riverbed. Four gaps remain:

1. **Dry Brain:** Unplug our external `150 Hz` Poisson hoses and all `138,639` neurons collapse to `0.00 Hz` within `20 ms`. A real brain maintains low, stable, non-epileptic tonic arousal hovering near firing threshold.
2. **Middle-Layer Grading:** Arc 1 scored pooled MBON firing rates in Python rather than actual downstream motor or descending steering neurons (`DNs`). Because `shuffled_locks` proved any random `38/53` split steers its own average, real anatomical lock specificity remains unproven at the behavioral output.
3. **Python God-Eye Gate:** `keyed_valence_pe` currently computes `V_live` in Python by pooling all 91 MBONs. Biological neurons do not have a global Python supervisor.
4. **Open-Loop Stimuli:** Arc 1 fed canned `400 ms` odor clips instead of placing the connectome in a world where bilateral senses, steering, movement, and reward/punishment close the loop continuously.

**EGHH v1.0 Hypothesis:**
A repaired whole-brain *Drosophila* connectome equipped with **(1) mild spontaneous tonic arousal ("wet riverbed")**, **(2) strictly local outcome-mismatch gating (zero global 91-MBON pooling)**, and **(3) closed-loop bilateral sensory-to-`DN` embodiment** will convert modest, biologically realistic `KC → MBON` carving into coherent **downstream steering and real-time adaptive behavior** — while `frozen_ctrl` and `shuffled_locks` controls fail to steer toward the rewarded plume.

---

## 3. Three Pre-Registered Falsifiable Milestones

### Milestone A (`eghh01`) — Wetting the Riverbed & Downstream Steering Coupling
- **Mechanism:** Add independent per-neuron Gaussian membrane noise (tonic arousal / spontaneous background flow):
  $$v_i(t) \leftarrow v_i(t) + \sigma_{\text{bg}}\sqrt{\Delta t}\,\xi_i(t), \qquad \xi_i(t) \sim \mathcal{N}(0, 1)$$
  across a swept $\sigma_{\text{bg}}$ grid with **zero sensory input**, verifying stable non-epileptic ongoing flow (`0.3–4.0 Hz` whole-brain mean, second half `<= 1.5×` first half).
- **Primary Test (`N = 8` flies/arm):** Under realistic `KC → MBON` carving (matching actual `v4.0` weight shifts, not extreme `×0.2 / ×2.0`), measure whether **real `v783` `PAM/PPL1` locks** significantly shift real downstream Descending Neurons (`1,299` DNs) or `MN9_L` (`p < 0.01`, `|ΔR| >= 2.0 Hz`) in a coherent, target-aligned pattern that `shuffled_locks` fails to match.
- **Falsification Criterion:** Record `FAIL` honestly if wetting triggers seizures before activating DNs, OR if real locks fail to steer DNs above `N = 8` shot noise / fail to separate from `shuffled_locks`.

### Milestone B (`eghh02`) — Dropping the Python God-Eye Gate
- **Mechanism:** Replace Python's global 91-MBON `V_live` scalar inside `MBKeyedPlasticity` with a **strictly local mismatch gate** (each synapse/MBON uses only local firing-rate prediction error and/or local compartment-level signals — zero global pooling across all 91 MBONs).
- **Primary Test:** Exact Phase 4 (`v4.0`) stress benchmark (`B = 32`, `N = 8` flies/arm, held-out `Odor D/E/F`, `5,000 ms` un-baselined noisy wash, `4` consecutive rule flips `Acq → Rev1 → Rev2 → Rev3`, final `MN9_L` reflex check).
- **Pass Gate:** Clear `Acq >= +0.15`, `Rev1/2/3 >= +0.15`, wash drift reduction vs `nogate` (`p < 0.01`), `|dF|_P2 <= 0.08`, and `MN9_L >= 40 Hz` / `Supp >= 80%`.
- **Falsification Criterion:** If strictly local gating collapses back into the reversal rigidity trap (`Rev < +0.15`) or loses wash protection vs `nogate`, report `FAIL` and identify the minimal cross-compartment signal required.

### Milestone C (`eghh03`) — Closed-Loop 2D Virtual Arena Driven by Real `DNs`
- **Mechanism:** Embed the wet, locally gated `v783` connectome inside a continuous 2D odor/sugar/bitter arena:
  - **Senses:** Left/right antennae sample bilateral concentration plumes of two odors (`D`, `E`) → drive left/right `ALPNs` continuously.
  - **Motor:** Read real **left vs right Descending Steering Neurons** (selected from Milestone A's validated steering DNs, e.g., `DNa01`, `DNa02`, `DNa10`, forward-walking DNs) directly from the connectome to control heading and speed.
  - **Consequences:** Stepping onto Sugar fires real `Sugar GRNs` → `PAM`; stepping onto Bitter fires real `Bitter GRNs` → `PPL1`.
- **Pass Gate:** Statistically significant approach to rewarded plume, avoidance of punished plume, and behavioral reversal when plumes swap — outperforming BOTH `frozen_ctrl` and `shuffled_locks`.
- **Falsification Criterion:** Failure of real-lock closed-loop flies to outperform `frozen_ctrl` and `shuffled_locks` in navigation performance.

---

## 4. Non-Negotiable Anti-Cheating Charter (Unchanged from Arc 1)

1. **Zero Hidden Backprop:** Strictly `@torch.no_grad()` everywhere; no `loss.backward()` or autograd on connectome weights.
2. **Real FlyWire `v783` Data Only:** No synthetic stand-ins or invented neuron IDs logged as real results.
3. **Real GPU Numbers & Honest `FAIL`s Only:** Every metric in `EGHH_Master_Lab_Log.md` and `results/eghh*.json` comes from actual executed GPU runs. Failed gates are logged verbatim as `FAIL`.
4. **Windows-Safe Python:** `pathlib.Path` and explicit `encoding="utf-8"` for all text I/O.
