# THEORY — Pulsed Gated-Host Hypothesis (PGHH v2.0)

## 1. Core Metaphor & Hypothesis

The **Dry Riverbed** is the innate, evolutionarily sculpted *Drosophila* connectome (FlyWire; ~139,000 neurons, millions of directed signed synapses). Even with frozen weights, routing sensory flow across the riverbed produces adaptive sensorimotor behavior (e.g., sugar-driven proboscis extension via MN9 and bitter-driven suppression).

**PGHH v2.0** asks how a biological spiking connectome can remain plastic enough to learn **without erasing its innate riverbed or collapsing into epileptic saturation**:

- **Continuous ungated plasticity ("erosion")** under sustained sensory drive steadily destabilizes recurrent feedback loops (Phase 1 hypothesis: either runaway saturation or weight blowup/collapse).
- **Pulsed, error-gated neuromodulation** ($M(t)$ gated by prediction-error pulses $\text{PE}^+ / \text{PE}^-$) combined with structural banks (freezing core innate pathways, restricting plasticity to adaptive sub-circuits, and homeostatic regulation) is hypothesized to carve new channels only when surprise occurs while preserving baseline sensorimotor competence.

This repository treats PGHH v2.0 strictly as a **falsifiable** empirical program: every phase specifies quantitative Pass/Fail gates executed on the real FlyWire connectome without hidden backpropagation.

## 2. Phase 0 Dynamics — Shiu et al. (2024) LIF Model

Matching `philshiu/Drosophila_brain_model/model.py`, each neuron $i \in \{0,\dots,N-1\}$ across batch lanes $b \in \{0,\dots,B-1\}$ evolves under discrete-time Leaky Integrate-and-Fire (LIF) equations with $\Delta t = 0.1\,\text{ms}$:

$$\frac{dv}{dt} = \frac{v_{\text{rest}} - v + g}{\tau_m}, \qquad \frac{dg}{dt} = -\frac{g}{\tau_{\text{syn}}}$$

- **Resting / Reset potential:** $v_{\text{rest}} = v_{\text{reset}} = -52.0\,\text{mV}$
- **Spike threshold:** $v_{\text{th}} = -45.0\,\text{mV}$
- **Membrane time constant:** $\tau_m = 20.0\,\text{ms}$
- **Synaptic decay time constant:** $\tau_{\text{syn}} = 5.0\,\text{ms}$
- **Absolute refractory period:** $t_{\text{ref}} = 2.2\,\text{ms}$ (set to $0\,\text{ms}$ on externally Poisson-stimulated sensory neurons, matching Shiu et al.)
- **Axonal/synaptic delay:** $t_{\text{delay}} = 1.8\,\text{ms}$ (18 steps at $\Delta t = 0.1\,\text{ms}$)
- **Unit synaptic weight:** $w_{\text{syn}} = 0.275\,\text{mV}$ per FlyWire synapse count, signed by neurotransmitter polarity (`Excitatory x Connectivity`).
- **On spike:** $v \leftarrow v_{\text{reset}}$, $g \leftarrow 0\,\text{mV}$ (exact Shiu et al. reset rule).
- **External Poisson input:** Direct voltage impulse $v \leftarrow v + w_{\text{syn}} \cdot f_{\text{poi}}$ with $f_{\text{poi}} = 250$ ($68.75\,\text{mV}$), matching `PoissonInput(target_var='v', weight=w_syn*f_poi)` in Shiu et al.

Synaptic integration is computed as a single batched sparse matrix-matrix multiply (`SpMM`) on CUDA:

$$I_{\text{syn}}(t) = W_{\text{csr}} \, s(t - t_{\text{delay}}), \qquad W_{\text{csr}} \in \mathbb{R}^{N \times N}, \; s \in \{0, 1\}^{N \times B}$$

## 3. Phase 1 Dynamics — Raw Ungated 3-Factor STDP ("Controlled Erosion")

To split static and plastic synapses without rebuilding the CSR matrix at every step:

$$W(t) = W_{\text{frozen, csr}} + W_{\text{plastic, coo}}(t)$$

On each plastic edge $k = (j \to i)$ with Dale's-law sign $\sigma_k \in \{+1, -1\}$:

- **Pre-synaptic trace** ($\tau_+ = 20\,\text{ms}$): $x_{\text{pre}}[j] \leftarrow x_{\text{pre}}[j] e^{-\Delta t / \tau_+} + s_j(t)$
- **Post-synaptic trace** ($\tau_- = 20\,\text{ms}$): $x_{\text{post}}[i] \leftarrow x_{\text{post}}[i] e^{-\Delta t / \tau_-} + s_i(t)$
- **Eligibility trace** ($\tau_e = 500\,\text{ms}$):
  $$e_k(t) \leftarrow e_k(t) e^{-\Delta t / \tau_e} + A_+ x_{\text{pre}}[j] s_i(t) - A_- x_{\text{post}}[i] s_j(t)$$
- **Ungated weight update** (constant neuromodulatory wash $M(t) = 1.0$, NO homeostasis, NO $\text{PE}^+ / \text{PE}^-$ gating, NO upper weight clipping; optional Dale's-law sign floor $\sigma_k w_k \ge 0$):
  $$\Delta w_k = \sigma_k \cdot \eta \cdot M(t) \cdot e_k(t)$$

Under sustained sensory drive, positive feedback between potentiated recurrent excitatory loops and elevated firing rates drives uncontrolled drift—verifying that raw 3-factor STDP must be stabilized before associative learning can be attempted.

## 4. Roadmap for Phases 2–4

- **Phase 2 (Homeostatic Banks):** Synaptic scaling / intrinsic rate homeostasis and structural anchoring relative to $w_{\text{init}}$ (testing stability without losing sugar/bitter selectivity).
- **Phase 3 (Pulsed PE Gating):** Sparse temporal modulation $M(t) = g(\text{PE}^+(t), \text{PE}^-(t))$ comparing continuous wash vs pulsed gating on credit assignment and catastrophic forgetting.
- **Phase 4 (Falsification & Stress):** Reversal learning, distractor robustness, long-horizon drift, and negative controls.

## 5. Primary Reference

- Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A., Zhou, J., Simha, N., Yu, C. H., Reimann, M., Jefferis, G. S. X. E., Murthy, M., Dorkenwald, S., & Scott, K. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature / `https://github.com/philshiu/Drosophila_brain_model`.


---

## 6. Empirical Refinements, Biophysical Calibrations & Honest Falsifications (Post-Phase 4 Synthesis)

> *Anti-revisionist note: Sections 1–5 above are preserved verbatim as originally pre-registered in `PGHH v2.0`. This section records what actually survived, what was calibrated biophysically, and what was falsified across real FlyWire GPU runs (`v0.0` through `v4.0`).*

### 6.1 Biophysical Simulator Calibrations (FlyWire `v783` Lineage, `v3.0–v4.0`)

Three explicit, documented biophysical calibrations were required to run Mushroom Body associative plasticity on FlyWire `v783` (`138,639` neurons, `62,261` verified `KC → MBON` edges) without distorting `KC → KC` recurrence (`1.0×` untouched):

1. **Hemispheric Graded Non-Spiking `APL_L` / `APL_R` Inhibition:** Point-LIF refractory ceilings (`t_ref = 2.2 ms`) saturated somatic APL firing at `426 Hz`, failing to enforce sparse Kenyon Cell coding (`J = 0.936`). Tracking `APL_L` and `APL_R` as two independent graded state variables (`apl_gain = 0.002`, `tau_apl = 5.0 ms`) using real `v783` `KC→APL` / `APL→KC` weights (and zeroing `6,221` spiking APL out-edges in `W_csr` to avoid double-counting) restored biologically realistic sparse coding (`~3%` KCs).
2. **Antennal Lobe Neurotransmitter-Sign Repair (`repair_al_nt_signs=True`):** Cross-checking `Connectivity_783.parquet` against Schlegel et al. (2024) `top_nt` exposed `112,609` mislabeled `GABA`/`Glutamate` edges (`346,898` syn, including pan-glomerular `ALLN` inhibition) coded as `+1`, plus `32,756` non-ionotropic `ALLN` `5-HT/DA/OA` edges (`240,183` syn) coded as fast `+1` ionotropic EPSPs—which ignited `282 / 305` unstimulated ALPNs. Flipping the inhibitory signs to `-1` and muting the metabotropic edges dropped functional KC overlap from `max J = 0.562 → 0.108` (`v3.0d`) and `0.118` (`v4.0` held-out odors).
3. **Phasic DAN Baseline Subtraction (`D_eff`):** Native odor presentation drives tonic `PPL1` background chatter (chiefly `PPL107`, `~75–78 Hz`, pool mean `~3–13 Hz` at `US = 0`). Training blocks use phasic excess `D_eff = clamp((D_raw - D_base) / max(1 - D_base, 0.1), 0, 1)`. In `v4.0` Block 2 (the 5,000 ms un-baselined noisy wash), `D_base` was **explicitly disabled (`0.0`)** to stress-test gating against real endogenous `PPL1` chatter (`8.45 Hz` mean).

### 6.2 Surviving Mathematical Mechanisms (Zero Backprop, `@torch.no_grad()`)

The minimal architecture that passed every pre-registered gate through `v4.0` (`B = 32`, `N = 8` flies/arm, zero retuning) consists of **Layers 0 + 1 + 2** — **without** Layer 3 rhythmic pulsing:

- **Layer 0 (Frozen Substrate + Targeted `KC → MBON` Plasticity):** All non-MB connectome edges stay frozen, preserving innate reflexes (`MN9_L = 68.3–72.0 Hz`, `95.9–99.5%` Bitter suppression after 5 learning/reversal epochs).
- **Layer 1 (Soft Separate E/I Normalization):** Every `10 ms`, postsynaptic incoming plastic budgets relax toward initial sums (`alpha_norm = 0.5`) with soft upper weight ceiling `w_max = 2.5 × max(|w_init|, w_syn)` and strict Dale's-law sign floor (`max |w| <= 28.2 mV` across 4 consecutive flips).
- **Layer 2a (Keyed Compartment Locks + Bidirectional Recovery):** `PAM`-dominant (`38` MBONs) and `PPL1`-dominant (`53` MBONs) compartments receive separate LTD (`-eta * gate * D_match * e_kc * (w/w_max) * dt`) and opposing-valence recovery LTP (`+eta * beta_rec * gate * D_opp * e_kc * (1 - w/w_max) * dt`, `beta_rec = 0.6`, `tau_e = 80 ms`, `eta = 4.5e-2`).
- **Layer 2b (Local `SplitPEGate` + Compartment Valence-Mismatch Gate):** Local `PE+/PE-` (`tau_fast = 150 ms`, `tau_pred = 600 ms`, `pe_thresh = 0.55`, `k_pe = 10`) prevents erosion during boring steady-state/un-baselined chatter; during active reinforcement, `G_eff = max(G_local, G_valence)` opens on compartment valence mismatch `|target_sign - tanh(2 V_live)|` to prevent reversal rigidity.

### 6.3 Hypothesis Scorecard (Pre-Registered Predictions vs. Empirical Verdicts)

| Prediction / Mechanism | Phase Tested | Verdict | Key Empirical Evidence |
|---|---|---|---|
| Static FlyWire LIF reproduces innate Sugar/Bitter reflex | `v0.0` (`v630`), `v4.0` (`v783`) | **SUPPORTED** | `v630`: `77.0 → 2.0 Hz` (`97.4%` supp); `v783` post-Phase-4: `68.3–71.5 Hz` (`95.9–99.5%` supp). |
| Ungated 3-factor STDP destabilizes recurrent circuits | `v1.0` (`v630`) | **SUPPORTED** | Epileptic avalanche at `t ≈ 1.65 s` (`91.05 Hz`, `drift = 57.87`, `max \|w\| = 5,533 mV`). |
| Homeostasis alone preserves reflexes under continuous wash | `v2.0` (`v630`) | **FALSIFIED** | Weight blowup tamed (`340.6 mV`), but Bitter suppression collapsed to `8–15%`. |
| Homeostasis alone drives cue reversal (LTD + `norm`) | `v3.0c/d` (`v783`) | **FALSIFIED** | `keyed_ltd_norm` failed reversal (`-0.050` in `v3.0c`, `-0.041` in `v3.0d`) vs `bidir` (`+0.149/+0.173`). |
| Single global unkeyed wash suffices for MB cue learning | `v3.0d`, `v3.1` (`v783`) | **FALSIFIED** | `unkeyed_global` failed every task (`+0.005/-0.061/-0.056` in `v3.0d`; `-0.087/-0.098/-0.105` in `v3.1`). |
| Local `SplitPE` gating alone causes reversal rigidity | `v3.0d`, `v3.1` (`v783`) | **SUPPORTED** | `local_pe` passed `Acq` (`+0.196`) then failed `Rev` (`+0.126`); `valence_pe` rescued (`+0.189`, `Δ=+0.063`). Replicated cross-modally (`+0.153` vs `+0.223`, `Δ=+0.070`). |
| Valence-PE gating suppresses noise drift vs ungated | `v2.1` (`v630`), `v4.0` (`v783`) | **SUPPORTED** | `v2.1`: `+87.3 pp` Bitter supp at matched drift. `v4.0` 5s un-baselined wash: `b2_drift_delta` **`0.0700 vs 0.1380` (`p = 4.88e-5, d = -3.69`)**; `\|dVal_F\|_P2` **`0.0392 vs 0.0739` (`p = 2.64e-4, d = -2.42`)**. |
| Real `v783` locks beat random balanced partition *intrinsically* | `v3.0b/c/d` (`v783`) | **REFINED / FALSIFIED (intrinsic)** | `shuffled_locks` passed every gate on its own `V_own` axis (`+0.281/+0.273/+0.216`). Specificity lives in downstream motor coupling, not MB partition math. |
| `40 Hz` gamma phase alignment gates cross-modal binding | `v3.1` (`v783`) | **FALSIFIED** | `H1_pulsed_antiphase` (`266.6 Hz` trough bursts) beat `inphase` (`Vis +0.265/+0.291` vs `+0.225/+0.227`); binding is governed by `tau_e = 80 ms`, not gamma phase. |
| Nested `6/40 Hz` pulsing (`H1`) outperforms `valence_pe` (`H0b`) | `v4.0` (`v783`, `N=8`/arm) | **FALSIFIED (null result)** | **Zero statistically significant differences across all 8 metrics** (`p = 0.14–0.88`; `drift_p5 = 0.2210 vs 0.2215, p = 0.77`). |

### 6.4 Plain-English Conclusions & Next Steps

**Bottom line:** The original "Dry Riverbed + Keyed Locks + Surprise Gate + Homeostatic Banks" half of PGHH survived full-scale, zero-backprop falsification on FlyWire with strong effect sizes and zero-retuning generalization to unseen odors (`D/E/F`). The "Nested `6/40 Hz` Pulsed Clock" (`H1`) hypothesis **did not survive**: once tested with proper statistical power (`N = 8` flies/arm), rhythmic pulsing bought nothing over plain unpulsed `keyed_valence_pe` (`H0b`). Following our anti-cheating charter, Layer 3 pulsing should be **retired from the core model** rather than kept as decorative complexity.

**Next Steps:**
1. **Cross-specimen validation:** Test the pruned Layer `0+1+2` rule on additional connectomes (e.g., *hemibrain*, male CNS / second-individual EM volumes) and under edge-dropout/jitter perturbations—FlyWire `v783` is a single adult female fly.
2. **Closed-loop motor readout:** Replace the direct MBON valence index with real downstream *Drosophila* steering/approach/avoidance motor neurons.
3. **Endogenous `MBON → DAN` dynamics:** Study how native disinhibitory positive-feedback loops (flagged in the isolated sandbox audit) interact with reversal plasticity without causing premature memory lockup.
4. **Harder distractor & timescale stress tests:** Probe high-overlap distractors (`J = 0.20–0.35`) and multi-timescale eligibility traces (`80 ms` vs `1–5 s` trace conditioning) to map the true failure boundary of `keyed_valence_pe`.
