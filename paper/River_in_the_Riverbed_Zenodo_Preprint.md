# Putting the River in the Riverbed: Zero-Backpropagation Continual Learning, Cross-Sex Replication, and Embodied Steering on Whole-Brain *Drosophila* Connectomes

**Author:** Zatamite *(Independent Computational Neuroscience Research — replace with legal name / ORCID prior to Zenodo deposit if desired)*  
**Date:** December 26, 2026  
**Version:** Preprint v1.0 (`PGHH` Arc 1 Sealed + `EGHH v1.0` Arc 2 Complete)  
**License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)  
**Code & Lab Logs:** Private repository `https://github.com/zatamite/pulsed-gated-host` (release snapshot recommended on Zenodo deposit)  
**Keywords:** *Drosophila melanogaster*, whole-brain connectome, FlyWire `v783`, `MaleCNS v1.0`, `Hemibrain v1.2`, continual learning, catastrophic forgetting, biological plausibility, zero backpropagation, local synaptic gating, spiking neural networks, embodied chemotaxis

---

## Abstract

Static whole-brain wiring diagrams (*connectomes*) now map every neuron and synapse in adult *Drosophila melanogaster*, yet a wiring diagram alone is a **dry riverbed**: it reveals every channel without explaining how adaptive, lifelong learning flows through it without eroding innate reflexes or succumbing to catastrophic forgetting. Here we present a two-arc, strictly pre-registered computational neuroscience study (`PGHH` Phases 0–4 and `EGHH v1.0`) executing pure PyTorch CUDA sparse spiking simulations (`@torch.no_grad()`, zero backpropagation) across **three independent published *Drosophila* connectomes**: female TEM `FlyWire v783` (`138,639` neurons, `~15.09M` edges), female FIB-SEM `Hemibrain v1.2` (`21,739` neurons), and male FIB-SEM `MaleCNS v1.0` (`164,587` neurons, `25.56M` raw traced edges).

We show that running 32 whole adult fly brains in parallel requires only **`634–736 MB` of GPU VRAM** on a single laptop RTX 5070 Ti. By enforcing an explicit four-rule anti-cheating charter, we systematically **falsified** several attractive hypotheses — including nested `6/40 Hz` rhythmic brainwave pulsing (`p = 0.14–0.88`), millisecond `40 Hz` gamma phase binding, global homeostasis alone (`8–15%` reflex survival), uncorrelated Gaussian "wet-brain" noise (collapsed downstream steering from `22 → 0` FDR-significant neurons), a `KC→KC` recurrence explanation for cross-sex divergence (`maxJ = 0.637` even at zero `KC→KC`), and unverified odor steering choices (`Odor D/E` drove `0.00 Hz` on `DNa02`).

In their place, four minimal local ingredients survived every stress test: **(1)** freezing the innate sensorimotor scaffold (`Layer 0`) while restricting plasticity to the `62,261` (`v783`) or `33,496` (`MaleCNS`) `KC→MBON` synapses; **(2)** soft separate E/I synaptic normalization (`Layer 1`); **(3)** keyed `PAM`/`PPL1` bidirectional plasticity (`Layer 2a`); and **(4)** a **strictly local per-MBON outcome-mismatch gate** (`keyed_local_mbon_pe`, `Layer 2b`) requiring zero global readout pooling. On `FlyWire v783`, this local gate passed `5/5` pre-registered Phase 4 gates, cutting un-baselined `5,000 ms` wash drift **`2.5×` below Arc 1's global `V_live` supervisor** (`p = 1.50e-7, d = -6.06`) and **`5.0×` below ungated plasticity** (`p = 2.52e-6, d = -6.33`), while surviving **`41%` live KC overlap stress** as the only intact arm (`96.6%` retention vs `53.8%` global `V_live`, `p = 1.92e-13, d = -14.88`). Across **`192` perturbed whole brains**, learning and the innate `MN9_L` Sugar/Bitter feeding reflex remained intact through **`±20%` global weight jitter** across all `15.05M` edges (`96.1%` Bitter suppression), revealing an honest cliff at `±30%` jitter (`63.4%`). A 3-fly audit resolved the density gap between `v783` and `MaleCNS` as a microscope-pipeline effect (FIB-SEM vs TEM) plus `ALLN` neurotransmitter sign inversions, uncovering **`97.1%` (`r = 0.998`) conservation** of named MBON receptor locks, **`r = 0.923–0.994`** correlation across `369` shared bilateral descending neurons, and **`100%` conservation** of Central Complex opponent steering valves (`FB4O/FB4X → PFL3 → contralateral DNa02`). On the independent male `MaleCNS v1.0` connectome with zero gate retuning, `keyed_local_mbon_pe` replicated every qualitative ordering (`B2dL2 = 0.1240` vs `0.2191` `nogate`, `p = 1.99e-10, d = -8.17`; gate-open `0.212` vs `0.879` global `V_live`, `p = 2.09e-9, d = -8.89`), while honestly logging `G_M2 = FAIL` on the female-calibrated `0.08` cutoff under `54.84 Hz` male `PPL1` wash. Finally, substituting real `LHPV10b1`-coupled odors cleared closed-loop 2D innate chemotaxis (`G_C1 = PASS`: `17.4%` vs `7.2%` dwell, `p_dist = 1.42e-4`) and self-foraged learning/reversal (`G_C2 = PASS × 2`), while isolating single-shot behavioral preference variance (`G_C3 = FAIL`) and the unclosed live `EPG/FC2 → PFL3` heading loop as the concrete next engineering frontier.

---

## Plain-English Summary: If You Only Read One Page, Read This

Imagine someone handed you the complete blueprint of every pipe, valve, and ditch in a city — down to the last millimeter — **with zero water in it**. That is what modern neuroscience just accomplished for the adult fruit fly: we mapped all **138,639 brain cells** and **15 million connections** in a female fly (`FlyWire v783`), and then did it again in a male fly (`MaleCNS v1.0`).

The problem is that a blueprint does not tell you how to **put the river in the riverbed** without flooding the town. When you turn on learning in a realistic brain, two ugly things happen right away:
1. **Runaway floods (seizures):** If connections keep getting stronger with no guardrails, the whole brain lights up like a fire alarm and breaks within two seconds.
2. **Erosion (catastrophic forgetting):** Even if you cap the total strength of connections, random everyday noise slowly washes away both newly learned memories *and* lifelong survival reflexes (like knowing *not* to eat bitter poison).

Modern AI solves learning with **backpropagation** — a mathematical "god's-eye rewind button" that compares an answer at the end to a spreadsheet and adjusts millions of numbers backward. Real brains do not have a rewind button or a global spreadsheet. Every brain cell only knows what touches *it*, right *now*.

This study asks one simple question: **Can we get a real, digitized fruit fly brain to learn new smell rules, forget and re-learn them when the rules flip four times in a row, ignore distracting chatter, keep its survival reflexes safe, and steer itself in a virtual world — using zero backpropagation and zero cheating?**

**What we found — in five bullet points:**
1. **It fits on a laptop:** Thirty-two full adult fruit fly brains run simultaneously in less than **750 megabytes** of GPU memory on a single consumer laptop graphics card.
2. **Simple beats fancy:** We tried adding brainwave rhythms (`6/40 Hz` theta/gamma pulsing), random "background static," and complex global monitors. **All of those failed or added nothing.** What actually worked was a surprisingly simple rule built directly into each output cell: *"Only update my incoming connections when my local chemical reward/punishment burst surprises what I was already expecting."*
3. **It protects memories under brutal overlap:** When we threw a confusing distractor smell sharing **41%** of the same brain cells at the fly, Arc 1's global supervisor lost nearly half its memory (`53.8%` retained). Our strictly local gate kept **`96.6%`** intact and still flipped cleanly when the rule reversed.
4. **It works in a completely different (male) fly — and after shaking 15 million wires:** Comparing three separate fly brains showed the core learning and steering blueprint is **97–100% conserved** across individuals and sexes. Even when we randomly shook every single connection in the brain by **±20%**, the fly kept learning and still refused bitter poison **`96.1%`** of the time.
5. **The honest boundaries matter just as much as the wins:** When we put the fly in a live 2D arena with smells that actually connect to its steering wires (`LHPV10b1`), it steered toward the smell plume accurately (`17.4%` vs `7.2%` dwell, `p = 0.0059`) and learned/reversed inside its memory center. However, single-shot foraging preference (`G_C3`) stayed noisy (`FAIL`), and the brain's internal compass loop (`EPG/FC2 → PFL3`) still needs to be closed live.

---

## 1. Introduction: Putting the River in the Riverbed

For decades, computational neuroscience and artificial intelligence grew apart. Deep learning achieved extraordinary performance by stacking artificial neurons and training them with **backpropagation** — an algorithm that requires exact global error gradients, symmetric backward weights, and offline batch optimization. Biological brains operate under completely different constraints: they are **sparse**, **asynchronous**, **strictly local** (a synapse cannot read the firing rate of a distant neuron across the head), **energy-starved**, and forced to **learn continually** in real time without erasing innate survival circuits.

The publication of adult *Drosophila melanogaster* whole-brain connectomes — notably `Hemibrain v1.2` (Scheffer et al., 2020), `FlyWire v630/v783` (Dorkenwald et al., 2024; Schlegel et al., 2024; Shiu et al., 2024), and `MaleCNS v1.0` (FlyEM / Janelia) — changed the playing field. For the first time, researchers could instantiate a **full-scale animal brain** using actual measured anatomy instead of hand-drawn toy circuits.

Yet as Shiu et al. (2024) demonstrated, a static spiking connectome reproduces innate sensorimotor reflexes remarkably well (like extending the tongue to sugar and suppressing extension to bitter food), but it stays **frozen**. In our lab's metaphor, the connectome is a **dry riverbed**:
- **The banks and channels** (anatomy and innate reflexes) are carved by evolution.
- **The water** (live spiking activity and adaptive memory) must flow through those channels continuously without **bursting the banks** (epileptic runaway), **silting the channel** (over-damped silence), or **washing away the old riverbed** (forgetting survival reflexes during irrelevant noise).

This paper synthesizes **two cleanly separated research arcs** run under a strict, pre-registered falsification protocol:
- **Arc 1 (`PGHH` — Pulsed Gated-Host Hypothesis, Phases 0–4, *sealed verbatim*):** Established the whole-brain simulator, diagnosed erosion and homeostasis failure, rescued reflexes with surprise gating, fixed a critical neurotransmitter sign bug in the antennal lobe, achieved multi-reversal continual learning on `Odor A/B/C` and held-out `Odor D/E/F`, and **honestly falsified** its own flagship `6/40 Hz` rhythmic brainwave clock hypothesis (`H1`).
- **Arc 2 (`EGHH v1.0` — Embodied Gated-Host Hypothesis, *active & newly completed*):** Replaced Arc 1's global Python readout supervisor with a **strictly local per-MBON gate**, tested it under escalating distractor stress (`B = 96`) and `192` structurally perturbed brains, audited **three independent connectomes** across sexes and microscope pipelines, replicated learning on an independent male brain (`MaleCNS v1.0`), and pushed into a closed-loop 2D embodied arena driven by real steering descending neurons (`DNa02`).

> **Why keep Arc 1 sealed instead of rewriting it?**  
> In science, hindsight makes everything look neat. Keeping Arc 1's failed hypotheses and original numbers locked verbatim prevents *HARKing* (Hypothesizing After the Results are Known) and lets readers see exactly which ideas survived contact with GPU reality and which got **chopped from the block**.

---

## 2. Jargon Decoded: A Plain-English Glossary

Technical terms make scientific writing precise, but they often shut out curious readers. Every term used in this paper is translated below into everyday language.

| Technical Term | Plain-English Translation | Why It Matters Here |
|---|---|---|
| **Connectome** | A complete, neuron-by-neuron wiring map of a brain, sliced by electron microscopes and traced into 3D. | Our fixed "dry riverbed." We use real maps of three different flies instead of invented neural layers. |
| **TEM vs. FIB-SEM** | Two different high-power electron microscope methods (thin-slice transmission vs. focused-ion-beam block scanning). | Explains why `MaleCNS` and `Hemibrain` (both FIB-SEM) look nearly **`2×` denser** than `FlyWire` (TEM) — it is the camera, not male vs. female! |
| **LIF Neuron** *(Leaky Integrate-and-Fire)* | A simple mathematical brain cell: electricity leaks in, leaks out, and when it hits a threshold it fires one sharp pulse (*spike*) and resets. | Runs fast enough on one GPU to simulate all `138,639–164,587` real neurons in parallel. |
| **SpMM** *(Sparse Matrix-Matrix Multiplication)* | A GPU math trick that updates only the connections that actually exist (skipping the 99.9%+ empty space between neurons). | Lets **32 whole fly brains** fit inside **~700 MB** of laptop VRAM. |
| **`ALPN`** *(Antennal Lobe Projection Neuron)* | The fly's "smell cable" carrying odor signals from the antennae into the learning center. | Left vs. right `ALPN` strength tells the fly which side a smell is coming from. |
| **`ALLN`** *(Antennal Lobe Local Neuron)* | Local "traffic cops" in the smell hub that normally dampen strong smells so they don't blur together. | Mislabeled signs on these traffic cops caused the single biggest bug in both `v783` and `MaleCNS`! |
| **`KC`** *(Kenyon Cell)* | One of ~4,000–5,177 smell-encoding neurons in the Mushroom Body. Only ~3% light up for any given odor. | Sparse tags keep different memories from stepping on each other's toes. |
| **`APL`** *(Anterior Paired Lateral Neuron)* | A giant inhibitory "dimmer switch" touching nearly every `KC`. | Clamps `KC` activity to ~3% so every smell stays crisp instead of blurring into a crowd. |
| **Jaccard Overlap (`J`)** | A 0-to-1 score measuring how many active cells two smells share (`0` = totally different, `1` = identical). | Below `~0.15` = crisp smells. At `0.41` (`Blended 2D+2E`) = brutal stress test! |
| **`MBON`** *(Mushroom Body Output Neuron)* | The ~91–97 "voting neurons" downstream of `KC`s that vote *approach (good)* or *avoid (bad)*. | The **`KC→MBON`** synapses are the **only** wires we let learn (`62,261` in `v783`; `33,496` in `MaleCNS`). |
| **`PAM` / `PPL1` `DAN`s** | Two separate dopamine "teacher" teams: **`PAM`** signals **reward (sugar)**; **`PPL1`** signals **punishment (bitter/shock)**. | Separate chemical locks prevent a reward lesson from wiping a punishment lesson blindly. |
| **Eligibility Trace (`τe`)** | A short-lived "sticky note" (`80 ms`) left on a synapse after a `KC` fires, waiting to see if reward or punishment shows up. | Bridges the tiny delay between smelling something and tasting sugar or poison. |
| **Homeostatic Scaling** | An automatic volume knob keeping a neuron's total incoming wire strength within a healthy budget. | Stops epileptic seizures, though by itself it **cannot** stop forgetting. |
| **Surprise / Mismatch Gate** | A local smart valve that asks: *"Did the outcome surprise me?"* High surprise opens learning; boring noise slams the valve shut. | Our core breakthrough — `keyed_local_mbon_pe` runs this strictly **per-MBON** with zero global pooling. |
| **`LHPV10b1`** | A real left/right neuron pair in the Lateral Horn acting as a fast **smell-to-turn express lane**. | Explains why `Odor A`/`LH_Odor1` steer cleanly while `Odor D/E` drive `0.00 Hz` turns. |
| **`FB4O / FB4X → PFL3`** | Central Complex steering valves that combine memory valence with the fly's internal compass (`EPG/FC2`). | 100% sign-conserved across female and male flies — routes left/right decisions to `DNa02`. |
| **`DNa02` & `MN9_L`** | Real motor-side outputs: **`DNa02` (L/R)** steers left/right turns; **`MN9_L`** extends the fly's tongue (proboscis) to eat. | `MN9_L` is our safety canary: even after heavy learning, Bitter **must** still block feeding. |
| **Welch's *t*-test (`p`) & Cohen's *d*** | Statistical checks: **`p`** asks *"could this gap be pure luck?"* (`< 0.01` = very unlikely); **`d`** measures *"how big is the gap?"* (`0.8` = large, `3+` = massive). | Lets us distinguish genuine breakthroughs from tiny random fluctuations. |
| **FDR (`q < 0.05`)** | *False Discovery Rate* correction — tightens the bar when checking hundreds of neurons at once so random winners don't sneak through. | Prevented us from being fooled by noise across `1,299` Descending Neurons in Milestone A. |

---

## 3. Experimental Design, Biophysical Model & Anti-Cheating Charter

### 3.1 The Four-Rule Anti-Cheating Charter

To keep our results trustworthy even as an independent study, every script across Arc 1 and Arc 2 obeyed four hard rules:
1. **Zero Hidden Backpropagation:** No `loss.backward()` or PyTorch autograd touches connectome weights. Every simulation step runs inside `@torch.no_grad()`.
2. **Real Published Connectomes Only:** All neuron indices and edge weights are parsed directly from public datasets (`FlyWire v630/v783`, `Hemibrain v1.2`, and `MaleCNS v1.0`). Synthetic flags exist solely for unit tensor-shape checks and are never logged as results.
3. **Log Real GPU Numbers & Honest `FAIL`s Only:** Every number in this paper comes verbatim from executed JSON checkpoints and master lab logs. Pre-registered thresholds are **never moved** after seeing results; missed gates stay logged as `FAIL`.
4. **Cross-Platform Reproducibility:** All paths use `pathlib.Path` and explicit `encoding="utf-8"`, runnable on Windows 11 CUDA 12.8 (`RTX 5070 Ti`, `12 GB`) and Google Colab Blackwell (`G4 / RTX PRO 6000`, `95 GB`).

### 3.2 Three Independent Whole-Brain Connectomes

| Connectome Specimen | Sex | Microscope Pipeline | Neurons (`N`) | Traced / Active CSR Edges | Plastic `KC→MBON` | Key Calibrations Applied |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FlyWire v630`** *(Phases 0–2.1)* | Female | TEM | `127,400` | `14,687,178` | N/A *(reflex lineage)* | Exact Shiu et al. (2024) LIF parameters |
| **`FlyWire v783`** *(Phases 3–4, Arc 2)* | Female | TEM | `138,639` | `~15.05M` *(6,221 APL zeroed)* | `62,261` | Hemispheric graded non-spiking `APL` (`0.002`, `τ=5 ms`) + AL NT-sign repair (`112,609` flipped, `32,756` ALLN aminergic muted) |
| **`Hemibrain v1.2`** *(Job 5A audit)* | Female | FIB-SEM | `21,739` *(central)* | Static audit | Static audit | Same NT sign rules (`21,709/21,739` NTs matched) |
| **`MaleCNS v1.0`** *(Suites 1/1B, Job 5)* | Male | FIB-SEM | `164,587` | `6,085,860` *(`min_w = 5.0`)* | `33,496` | `min_w = 5.0` FIB-SEM parity + non-ionotropic mute (`938,454`) + `ALLN ACh` mute (`77,657`) + raw-weight anatomical lock partition (`41 PAM / 54 PPL1 / 2 Bal`) |

![Digitized whole-brain Drosophila connectome (FlyWire v783) showing 138,625 real neuron 3D coordinates, illuminated learning and steering circuits, and plain-English circuit flow diagram.](figures/fig1_digitized_brain_connectome.png)
*Figure 1. **The Real Digitized Fruit Fly Brain (`FlyWire v783`).** **A.** Anterior (front) X–Y projection of all `138,625` real neurons with published 3D EM coordinates, rendered as a faint starfield silhouette. Highlighted circuits show the olfactory input (`ALPN`, cyan), sparse odor encoders (`5,177` Kenyon Cells, emerald), global dimmer clamp (`APL`, lime), reward/punishment memory voters (`38` `PAM` gold & `53` `PPL1` coral `MBON`s), Central Complex compass/turning valves (`FB4O/FB4X` & `PFL3`, violet), the innate smell-to-turn express lane (`LHPV10b1`, yellow stars), steering output (`DNa02 L/R`, orange crosses), and the feeding reflex motor neuron (`MN9_L`, white/orange ring). **B.** Dorsal (top-down) X–Z projection showing real anterior–posterior depth. **C.** Plain-English schematic of the "River in the Riverbed" 4-layer architecture: `15.0M+` innate synapses stay frozen while **only** the `62,261` `KC→MBON` synapses learn via strictly local per-MBON mismatch gating.*

### 3.3 The Surviving Learning Rule (`keyed_local_mbon_pe`) in Plain English

Instead of updating millions of wires backward from a loss function, our final rule operates inside **one single synaptic canal** (`KC → MBON`) using four intuitive local mechanisms:

1. **Frozen Highway (`Layer 0`):** Every non-MBON synapse in the fly brain stays locked. Survival reflexes (`MN9_L`) cannot be overwritten by learning.
2. **Soft Separate E/I Budget (`Layer 1`):** Every `10 ms`, each `MBON` gently rescales its incoming excitatory and inhibitory weights separately (`alpha_norm = 0.5`, soft ceiling `2.5 × max(|w_init|, w_syn)`), keeping maximum weights bounded (`27.7 mV` on `v783`; `48.2 mV` on `MaleCNS`) across four consecutive rule flips.
3. **Keyed Bidirectional Plasticity (`Layer 2a`):** Each `MBON` is anatomically assigned to either the **`PAM` (reward)** lock or the **`PPL1` (punishment)** lock based on real dopamine synapse counts (`>= 70%` dominance). When a `KC` fires, it drops an `80 ms` eligibility trace (*"I was just active"*). A matching dopamine burst depresses that synapse (`LTD`, `η = 0.045`), while an opposing dopamine burst drives recovery potentiation (`LTP`, `β_rec = 0.6`), allowing learned associations to reverse cleanly.
4. **Strictly Local Per-MBON Mismatch Gate (`Layer 2b` — New in Arc 2):** Arc 1's `keyed_valence_pe` computed a single global valence number `V_live` by pooling **all 91 MBONs** inside Python — a subtle "god's-eye" shortcut. In Arc 2 (`eghh02`), we threw out global pooling completely. Now each individual `MBON` *m* tracks only two local signals:
   - Its **own firing rate** (`r_m`, smoothed locally, half-saturation `local_mbon_r_half = 6.0 Hz`), and
   - Its **own receptor-adapted phasic dopamine burst** (`d_phasic = max(0, d_fast - d_slow)`, with `τ_dan_slow = 600 ms` and `dan_burst_thresh = 0.10`).

   **Plain-English intuition:** When noisy chatter happens during a 5-second quiet wash, dopamine might trickle continuously (`PPL1 = 8.5 Hz` in `v783`, `54.8 Hz` in `MaleCNS`). Because `d_slow` adapts to the steady trickle, **`d_phasic` drops nearly to zero and slams the learning gate shut** (`G_B2 = 0.040` on `v783`, `0.212` on `MaleCNS`). The moment a *real, surprising* sugar or bitter burst arrives, `d_phasic` spikes and opens the gate wide for that specific `MBON`, letting the fly learn and reverse flexibly without any global Python supervisor.

---

## 4. Hypothesis → Falsification → Eureka: What We Chopped From the Block

Good science is shaped as much by what you cut away as by what remains. Figure 2 summarizes the **five major ideas we honestly falsified and retired** alongside the **five breakthroughs** that replaced them.

![Visual comparison of the 5 hypotheses falsified and retired vs the 5 breakthroughs that survived and replicated across 3 fly connectomes.](figures/fig2_chopped_from_the_block.png)
*Figure 2. **Hypothesis → Falsification → Eureka.** Left column: ideas that failed real pre-registered GPU tests and were retired without moving goalposts. Right column: the cleaner, simpler, empirically verified mechanisms that took their place.*

1. **Chopped #1 — Nested `6/40 Hz` Rhythmic Brainwave Clock (`H1`, Arc 1 `v3.1` & `v4.0`):**  
   Early small-sample runs (`N = 2` twins/arm) hinted that pulsing the brain at `6 Hz` theta / `40 Hz` gamma might help bind memories. When we scaled to `B = 32` (`N = 8` flies/arm, `v4.0`) and tested in-phase vs. anti-phase `40 Hz` bursts (`v3.1`), **both claims collapsed**: anti-phase beat in-phase (proving the `τe = 80 ms` eligibility trace sets temporal binding, not gamma phase), and adding the pulsing clock produced **zero statistically significant benefit across all 8 metrics (`p = 0.14–0.88`)**. *Retired cleanly.*
2. **Chopped #2 — Global Homeostasis Alone (Arc 1 `Phase 2`):**  
   Scaling synaptic weights down kept the brain from seizing (`max |w|` dropped from `5,533 → 340.6 mV`), but leaving plasticity ungated (`M(t) = 1.0`) let constant chatter erode the innate Bitter feeding block down to **`8–15%`**. Homeostasis tames floods; it cannot tell signal from noise.
3. **Chopped #3 — Uncorrelated Gaussian "Wet-Brain" Noise (Arc 2 `Milestone A`):**  
   Because unplugging external inputs dropped all `138,639` neurons to `0.00 Hz` in `20 ms`, we tried adding independent random membrane noise (`σ = 0.35–0.70`). Every single noisy regime **wiped out FDR-significant downstream steering from `22 → 0` neurons**, and `σ = 0.65` broke Bitter suppression (`32.4%`). *Eureka:* realistic `KC→MBON` carving *without* random static already drove **22 FDR-significant Descending Neurons** (`p = 8.29e-5, d = +2.77`), including three exact bilateral pairs (`DNa10`, `DNae002`, `DNge037`).
4. **Chopped #4 — `KC→KC` Recurrence as the Male-Fly Divergence Culprit:**  
   When the male `MaleCNS v1.0` connectome initially failed Stage 0 (`maxJ = 0.62–0.67`, `0/4` gates), our first guess was its `2.79×` denser `KC→KC` recurrent wiring. Testing `kckc = 0.0` falsified that immediately (**still `maxJ = 0.637`**). Auditing the raw annotations caught the real culprit: **`ALLN` neurotransmitter sign inversions** (aminergic `DA/5HT/OA` mapped to `+1`, plus `lLN1_bc` relabeled `ACh` in `MaleCNS`) combined with FIB-SEM's `~2×` higher synapse density.
5. **Chopped #5 — Assuming Any Two Separated Smells Can Steer Left/Right (`Odor D/E`):**  
   Milestone C (`eghh03`) passed internal learning (`G_C2`) but failed closed-loop chemotaxis (`G_C1`, `p = 0.89`). Static bilateral tracing explained why instantly: `Odor D` (`+72`) and `Odor E` (`-7`) completely bypass the `LHPV10b1` lateral-horn express lane (**`7,579×` weaker** than `Odor A = +53,056`), driving **`0.00 Hz`** on `DNa02`. Switching to real `LHPV10b1`-coupled odors (`LH_Odor1`, `LH_Odor2`) cleared `G_C1` on the very first test (`p_dist = 1.42e-4`).

---

## 5. Results

### 5.1 Arc 1 Foundation (`PGHH v0.0–v4.0`, Sealed Record)

Before launching Arc 2, Arc 1 established the core feasibility and falsification ladder:

| Phase | Connectome | Core Question | Verdict & Key Measured Result |
| :--- | :---: | :--- | :--- |
| **Phase 0 (`v0.0`)** | `v630` | Does GPU `SpMM` reproduce Shiu et al. (2024)? | **`PASS`** — `MN9_L = 77.0 → 2.0 Hz` (`97.4%` Bitter supp); `0.281 GB` VRAM (`B=16`) |
| **Phase 1 (`v1.0`)** | `v630` | What happens with ungated 3-factor STDP? | **`PASS` (avalanche confirmed)** — Seizure at `~1.65 s` (`91.05 Hz`, `max \|w\| = 5,533 mV`) |
| **Phase 2 (`v2.0`)** | `v630` | Can homeostasis alone stop forgetting? | **`FAIL`** — Tamed blowup (`340.6 mV`), but Bitter supp eroded to `8–15%` |
| **Phase 2.1 (`v2.1`)** | `v630` | Does local surprise gating rescue reflexes? | **`PASS` (`6/6`)** — Bitter supp `86.4–100%` (`+87.3 pp` vs ungated) |
| **Phase 3.0 (`v3.0d`)** | `v783` | Cue reversal after `ALLN` NT-sign repair? | **`PASS`** — `max J = 0.108`; `Acq +0.183`, `Ret +0.187 (102%)`, `Rev +0.219` |
| **Phase 3.1 (`v3.1`)** | `v783` | Cross-modal binding & gamma phase? | **`5/6` (`FAIL` gamma)** — Anti-phase beat in-phase (`+0.265/+0.291` vs `+0.225/+0.227`) |
| **Phase 4 (`v4.0`)** | `v783` | `B=32` held-out `Odor D/E/F` stress & `H1` vs `H0b`? | **`ALL PASS` (`H1` retired)** — `633.6 MB` VRAM; `H1` vs `H0b` `p = 0.14–0.88`; `MN9_L 68–72 Hz (96–99.5% supp)` |

*Note on anatomical specificity (`v3.0b–d`):* Randomly shuffled `38/53` MBON lock partitions learned and reversed just as well as real locks *when scored on their own shuffled axis (`V_own`)*. That honest finding motivated Arc 2's push downstream into actual Descending Neurons and real motor output.

---

### 5.2 Strictly Local Per-MBON Gating & Distractor Stress (`Milestone B` + `Suite 2A`)

In **Milestone B (`eghh02`, RTX 5070 Ti, `3,232 s`, `736.3 MB` VRAM, `B = 32`)**, we dropped Python's global 91-MBON `V_live` readout and reran the exact held-out `Odor D/E/F` Phase 4 stress test (`4` consecutive flips, `5,000 ms` un-baselined noisy wash). **`keyed_local_mbon_pe` passed `5/5` pre-registered gates** — and did not merely tie the global supervisor, it **crushed it on noise protection**:

| Arm (`N = 8/arm`, `eghh02`) | `P1` Acq | `P2` Post-Wash | `RevMean` (`P3–P5`) | `Ret%` | `B2dL2` Wash Drift | `G_B2` Gate Open | `MN9_L` Sugar / Supp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `keyed_bidir_nogate` | `+0.208` | `+0.186` | `+0.218` | `89.6%` | `0.1392` | `1.000` | `72.0 Hz / 97.7%` |
| `keyed_local_pe` *(rigid)* | `+0.183` | `+0.173` | `+0.138` | `94.7%` | `0.0286` | `0.037` | `68.2 Hz / 95.9%` |
| `keyed_valence_pe` *(global `V_live`)* | `+0.230` | `+0.194` | `+0.202` | `84.2%` | `0.0700` | `0.210` | `70.4 Hz / 99.5%` |
| **`keyed_local_mbon_pe` *(EGHH local)*** | `+0.170` | **`+0.210`** | **`+0.191`** | **`123.3%`** | **`0.0278`** | **`0.040`** | **`71.5 Hz / 98.4%`** |

- **`local_mbon_pe` vs. global `V_live`:** **`2.5×` lower wash drift** (`0.0278` vs `0.0700`, `p = 1.501e-7`, `d = -6.06`), matched reversal (`+0.191` vs `+0.202`, `p = 0.356`), lower final `drift_p5` (`0.2155` vs `0.2215`, `p = 7.04e-4`, `d = -2.19`).
- **`local_mbon_pe` vs. `local_pe` (escaped rigidity trap):** `RevMean +0.191` vs `+0.138` (`p = 6.827e-5`, `d = +2.84`); `P5 Rev3` hit `+0.236` (highest of all 4 arms).
- **`local_mbon_pe` vs. `nogate`:** **`5.0×` lower wash drift** (`0.0278` vs `0.1392`, `p = 2.52e-6`, `d = -6.33`).

We then pushed `keyed_local_mbon_pe` up a **3-Rung Distractor Interference Ladder (`Suite 2A`, Colab G4 Blackwell, `B = 96`, `1,854 s`, `1.46 GB` VRAM)** — from low-overlap `Odor F` (`J ≈ 0.10`) to a disjoint 6-glomerulus bundle (`Hard_Disjoint`, live `J = 0.094/0.087`) to a brutal **blended distractor (`Blended 2D+2E`, live `J = 0.412/0.322`)** that shares 41% of the trained odor's active Kenyon Cells!

![Suite 2A 3-rung distractor interference ladder comparing retention, wash weight drift, and reversal score across 4 plasticity arms.](figures/fig3_distractor_stress_ladder.png)
*Figure 3. **Suite 2A — Escalating Distractor Stress (`B = 96` Whole Brains, Zero Retuning).** Under low-to-moderate overlap (Rungs 1–2), `local_mbon_pe` stays tightest on wash drift (`0.028` and `0.060`). At the **Rung 3 stress ceiling (`Blended 2D+2E`, `J = 0.41`)**, `keyed_local_mbon_pe` is the **only arm** that survives both wash and reversal: **`96.6%` retention** (`+0.192 → +0.185`), **`RevM = +0.183`**, and **`B2dL2 = 0.0454`**, crushing Arc 1's global `V_live` (`53.8%`, `B2dL2 = 0.1149`, **`p = 1.92e-13, d = -14.88`**) and `nogate` (`35.3%`, `B2dL2 = 0.1739`, **`p = 3.93e-15`**). Even false distractor carving (`|dDist|`) stayed lower than global `V_live` (`0.109` vs `0.145`, `p = 0.037`).*

**Plain-English takeaway:** Global supervision averages across every memory neuron at once, so when a heavily overlapping distractor confuses half the circuit, the global alarm stays stuck half-open. Giving *each* output cell its own receptor-adapted local valve keeps the quiet wires shut even when a noisy look-alike walks through the door.

---

### 5.3 Beyond One Fly: 3-Fly Audit & Cross-Sex Replication (`Job 5A/5B` + `MaleCNS v1.0`)

A fair skeptic asks: *"What if `FlyWire v783` is just one weird female fly?"* To answer that directly, we audited **three independent connectomes** (`v783` Female TEM, `Hemibrain v1.2` Female FIB-SEM, `MaleCNS v1.0` Male FIB-SEM — CPU-only `62.2 s`) and ran a **live cross-sex replication** on the entire `164,587`-neuron male brain.

![3-fly microscope-vs-sex density comparison and live MaleCNS v1.0 cross-sex replication results.](figures/fig4_three_fly_cross_sex.png)
*Figure 4. **Beyond One Fly.** **A.** Synapse density across 3 independent brains normalized to `v783` female TEM (`1.0×`). Female `Hemibrain v1.2` (FIB-SEM, purple) clusters directly on top of male `MaleCNS v1.0` (FIB-SEM, orange), proving the `~1.7–1.9×` density gap (and `3.9–4.5×` `KC→KC` gap) is a **microscope-pipeline effect, not sex**. Across all three specimens, named `MBON` receptor locks agree **`97.1%` (`r = 0.998`)**, `369` shared bilateral descending neurons correlate at **`r = 0.923–0.994`**, and Central Complex opponent valves (`FB4O/X → PFL3 → contra DNa02`) are **`100%` conserved**. **B.** Live `MaleCNS v1.0` cross-sex replication (`r2_f5_parity`, `B = 32`, zero gate retuning). Even though male tonic `PPL1` wash firing (`54.84 Hz`) forced Arc 1's global `V_live` gate to stay **`88%` open** (`B2dL2 = 0.2025`), EGHH's local gate shut down to **`21%`** (`B2dL2 = 0.1240`, **`p = 2.09e-9, d = -8.89`** vs global; **`p = 1.99e-10, d = -8.17`** vs `nogate`) while avoiding `local_pe`'s reversal rigidity (`+0.929` vs `+0.626`, `p = 0.0121, d = +1.44`).*

#### Key 3-Fly Audit Findings (`Job 5A + 5B`, CPU-Only)
- **Microscope vs. Sex:** At `min_w = 1`, `syn/neuron` = `393.1` (`v783` F TEM) vs **`659.1`** (`Hemibrain` F FIB-SEM) vs **`753.5`** (`MaleCNS` M FIB-SEM). `KC→MBON` = `2,674` vs **`4,670`** vs **`4,780`**.
- **Two Separate `ALLN` Artifacts:** Muting aminergic (`DA/5HT/OA`) edges restores *both* female brains from excitatory to net inhibitory (`v783 −133.1`, `Hemibrain −57.4/alpn`), proving aminergic leak is a universal FIB-SEM/Shiu bug. In contrast, `MaleCNS` stays `+64.6/alpn` until `ALLN ACh` (`77,657` edges) is muted because `lLN1_bc` is labeled `30/30 ACh` in `MaleCNS` (vs `14/14 5HT` in `Hemibrain`, mixed in `v783`).
- **`97.1%` MBON Lock Conservation:** Across `34` shared `hemibrain_type` MBONs (`min_w = 1`), **`33/34 = 97.06%`** match exactly (**`33/33 = 100.0%`** non-balanced; `pam_frac r = 0.9974–0.9985`). The lone edge case (`MBON33`) misses the `0.30` cutoff by **`0.0022`**. At `min_w = 5`, `v783` vs `MaleCNS` is **`33/33 = 100.0%`** (`r = 0.9989`).
- **Conserved Steering Atlas (`369` Shared Bilateral DNs):** `1-hop PAM r = 0.9937` (`100%` sign), `1-hop contrast r = 0.9455` (`95.0%`), `2-hop PPL1 r = 0.9621`, `2-hop contrast r = 0.9230` (`80.1%` sign across `276` DNs). All 6 top `DNa02` 2-hop relays (`DNa03`, `LAL051`, `LAL171`, `LAL172`, `LAL018`, `LAL173`) and `CX` valves (`PFL3_L → DNa02_R`: `v783 +258` vs `MaleCNS +380`, `0` ipsi in both) are conserved. `LHPV10b1` carries **`90.1%` of `DP1m`**, **`100.2%` of `DM4`**, **`86.0%` of `DP1l`**, **`85.2%` of `Odor A`**, and **`0.0%` of `Odor D/E`** in both sexes — while individual `DNa02` anatomical handedness flips (`v783 L−R = −75` vs `MaleCNS +543`).

#### Live `MaleCNS v1.0` Cross-Sex Replication (`r2_f5_parity`, RTX 5070 Ti, `48.9 min`, `659.7 MB` VRAM)

| Arm (`N = 8` Male Flies) | `P1` | `P2` | `RevMean` | `Ret%` | `B2dL2` | `G_B2` | `Max\|w\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `keyed_bidir_nogate` | `+1.103` | `+1.021` | `+1.009` | `92.5%` | `0.2191` | `1.000` | `46.0 mV` |
| `keyed_local_pe` | `+0.820` | `+0.854` | `+0.626` | `104.1%` | `0.0724` | `0.038` | `48.4 mV` |
| `keyed_valence_pe` *(Arc 1 global)* | `+0.933` | `+0.873` | `+0.829` | `93.6%` | `0.2025` | `0.879` | `45.4 mV` |
| **`keyed_local_mbon_pe` *(EGHH local)*** | **`+0.986`** | **`+0.953`** | **`+0.929`** | **`96.6%`** | **`0.1240`** | **`0.212`** | **`48.2 mV`** |

- **Pre-registered Gates (`3 / 4` `PASS`):** `G_M0_stage0_separability` (`maxJ = 0.067`) **`PASS`** | `G_M1_acq_and_rev_ge_015` **`PASS`** | `G_M2_wash_beats_nogate` **`FAIL`** *(honest accounting: female-calibrated `B2dL2 < 0.08` cutoff missed under `54.84 Hz` male `PPL1` wash, despite `d = -8.17` vs `nogate` and `d = -8.89` vs global `V_live`)* | `G_M3_escapes_rigidity` **`PASS`**.

---

### 5.4 Perturbed-Connectome Robustness Across 192 Whole Brains (`Suite 2B`)

Real electron microscopy is never 100% error-free — synapses get missed or miscounted. In **`Suite 2B` (Colab G4, `3,128.8 s`)**, we ran **6 levels of whole-brain structural damage** across all `15.05M` edges of `FlyWire v783` (`N = 16` `local_mbon_pe` vs `16` `nogate` per level = **`192` perturbed whole brains**).

![Suite 2B robustness curves across 192 perturbed FlyWire v783 brains showing memory, wash drift, and MN9_L Sugar/Bitter reflex stability.](figures/fig5_perturbation_robustness.png)
*Figure 5. **Suite 2B — Shaking All 15.05 Million Synapses.** **A.** `keyed_local_mbon_pe` preserves acquisition (`P1`), reversal (`Rev`), and dramatically lower wash drift (`B2dL2`) across `0–30%` global weight jitter and `10–20%` synapse dropout. At `20%` dropout, global tonic `PPL1` wash drive drops nearly to zero (shrinking both arms' drift), yet `LM` stays **`8×` tighter** (`0.00077` vs `0.00623`, `p = 1.39e-5`). **B.** The innate `MN9_L` Sugar/Bitter feeding reflex remains rock-solid through `±20%` jitter (`96.1%` Bitter suppression) and `20%` dropout (`90.8%`), hitting an honest **cliff at `±30%` global jitter** (`118.1 Hz` Sugar, Bitter suppression `63.4%`).*

| Perturbation Level (`N = 16/arm`) | `LM P1` | `LM P2` | `LM Rev` | `LM B2dL2` | `NG B2dL2` | `p`-value | `MN9_L` Sugar | Bitter Supp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `intact_0pct` | `+0.202` | `+0.214` | `+0.206` | `0.0276` | `0.1371` | `2.20e-12` | `70.2 Hz` | `97.8%` |
| `jitter_10pct` | `+0.157` | `+0.124` | `+0.164` | `0.0355` | `0.1468` | `2.83e-12` | `66.6 Hz` | `94.7%` |
| `jitter_20pct` | `+0.172` | `+0.174` | `+0.188` | `0.0312` | `0.1444` | `1.48e-11` | `62.2 Hz` | `96.1%` |
| `jitter_30pct` | `+0.143` | `+0.142` | `+0.137` | `0.0445` | `0.1540` | `4.21e-11` | `118.1 Hz` | **`63.4%`** *(cliff)* |
| `dropout_10pct` | `+0.129` | `+0.097` | `+0.104` | `0.0366` | `0.1463` | `1.34e-12` | `69.5 Hz` | `90.5%` |
| `dropout_20pct` | `+0.153` | `+0.120` | `+0.113` | `0.0008` | `0.0062` | `1.39e-05` | `52.1 Hz` | `90.8%` |

---

### 5.5 Closing the Embodied Loop (`eghh03`, `eghh03b`, `Suite 3`)

After our initial closed-loop test (`eghh03`) exposed `Odor D/E`'s `LHPV10b1` blind spot, probe **`eghh03b` (`357.9 s`, `403.4 MB` VRAM)** identified real bilateral steering pairs (`LH_Odor1`: `DP1m, DM4`, `2L/2R`, `+45.00 ± 4.08 Hz` `DNa02` asymmetry, `p = 2.92e-5`; `LH_Odor2`: `DP1l, DL2v, VA2`, `5L/5R`, `+26.75 ± 15.02 Hz`; live `J = 0.142`) and measured `v783`'s individual left-handedness (`+17.25 Hz` / `+7.88 Hz` at symmetric `110L/110R` in `Suite 3`). It also probed live `CX/PFL3` polarity: with `EPG (140L/40R)` + `FC2 (100 Hz)`, `FB4X` responded significantly to `MBON` carving (`Real_Reward 5.88` vs `Real_Shock 3.25 Hz`, `p = 0.0125`), but downstream `FB4O` stayed at `0.00 Hz`, `PFL3` stayed faint (`0.2–1.3 Hz`), and `DNa02 (L−R)` did not yet flip (`Δ = 0.00 Hz`).

We then ran **`Suite 3` (Colab G4, `B = 64`, `N = 16/arm`)** with those real `LHPV10b1`-coupled odors and transparent symmetric bias calibration:

![Suite 3 closed-loop 2D embodied arena results (Stage 1 chemotaxis PASS, Stage 2 learning PASS x2, honest G_C3 note) alongside the 69-part EPFL NeuroMechFly v2 micro-CT 3D fly model.](figures/fig6_embodied_arena_and_fly.png)
*Figure 6. **Suite 3 — Fixed Closed-Loop 2D Arena & Next-Phase 3D Body.** **A.** Stage 1 innate chemotaxis (`N = 32` live `DNa02` vs `32` blind control): **`G_C1 = PASS`** — live flies spent **`2.4×` longer inside the plume core** (`17.4%` vs `7.2%`, `p = 5.92e-3`) and stayed **`23.5 mm` closer** (`49.4` vs `72.9 mm`, `p = 1.42e-4`). **B.** Stage 2 self-foraged learning & plume-swap reversal (`N = 16/arm`): **`G_C2 = PASS × 2`** (`local_mbon_direct_dn`: `+0.177 / +0.128`, `local_mbon_pfl3_interface`: `+0.157 / +0.183` vs `frozen` `-0.001 / +0.003` and `ortho_shuf` `+0.013 / -0.002`). Honest `G_C3` behavioral preference remained `FAIL` (high binary `SD ≈ 0.85–0.98` at `N = 16/arm`). **C.** EPFL `NeuroMechFly v2` (`69` real micro-CT articulated parts, `54,905` vertices) prepared as the target 3D embodiment body.*

| Arm (`N = 16`, Suite 3 Stage 2) | `PI_1` (Acq ± SD) | `PI_2` (Rev ± SD) | `MBON Acq` | `MBON Rev` | `Drift_P2` | `Max\|w\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen_ctrl` | `-0.063 ± 0.929` | `+0.188 ± 0.911` | `-0.001` | `+0.003` | `0.000` | `26.4 mV` |
| `ortho_shuf_direct_dn` | `+0.188 ± 0.911` | `+0.063 ± 0.929` | `+0.013` | `-0.002` | `0.274` | `25.2 mV` |
| `local_mbon_direct_dn` | `+0.148 ± 0.851` | `+0.240 ± 0.930` | **`+0.177`** | **`+0.128`** | `0.269` | `32.9 mV` |
| `local_mbon_pfl3_interface` | `+0.188 ± 0.981` | `-0.000 ± 0.966` | **`+0.157`** | **`+0.183`** | `0.278` | `34.1 mV` |

---

## 6. Honest Limitations & What Remains Unsolved

To keep this preprint useful for follow-up researchers, we state four clear limitations plainly:
1. **`MaleCNS v1.0` `G_M2` Hard-Threshold Miss (`0.1240` vs `0.08`):** We did not retune `local_mbon_r_half = 6.0 Hz` or move the `0.08` female-calibrated threshold when testing the male brain. Under `54.84 Hz` male tonic `PPL1` wash, `keyed_local_mbon_pe` cut drift nearly in half (`d = -8.17`) and beat global `V_live` dramatically (`d = -8.89`), yet stayed above `0.08`. Future cross-specimen work should test **unsupervised per-specimen baseline adaptation** rather than fixed Hz constants.
2. **Closed-Loop Behavioral Variance (`G_C3 = FAIL`) & Unclosed Live `EPG/FC2 → PFL3` Loop:** Single-shot binary arena preference (`-1 / 0 / +1`) produces `SD ≈ 0.85–0.98` at `N = 16/arm`, masking modest positive shifts (`+0.148 / +0.240`). Closing the loop through **continuous multi-visit foraging time** (rather than binary first-choice outcomes) and properly energizing the **`FB4O → PFL3 → contra DNa02`** compass-gated steering loop remain open engineering steps.
3. **The `±30%` Jitter Cliff on `MN9_L`:** While learning stayed functional at `±30%` global weight jitter, the innate feeding reflex lost Bitter suppression (`96.1% → 63.4%`). Innate brainstem circuits appear tuned tighter than plastic Mushroom Body loops.
4. **Endogenous `MBON → DAN` Feedback:** In an isolated static audit, native `v783` `MBON → DAN` feedback leaned toward same-pool disinhibitory consolidation rather than opposite-pool extinction, and extreme carving only nudged `PPL1` by `±1.6 Hz` (`±1%` of a real burst). Modelling realistic modulatory feedback without triggering memory lockup remains an active open question.

---

## 7. What We Can Do With This: Implications & Future Roadmap

Even with those honest boundaries, putting a stable, locally gated, zero-backprop "river" inside **real whole-brain connectomes** opens three practical frontiers:

1. **An In-Silico Neuroscience Falsification Lab:** Instead of guessing why a mutant fly fails to reverse a smell rule or why two connectomes disagree, researchers can run **hundreds of controlled whole-brain ablations and cross-sex checks in an afternoon on a single GPU** — spotting data artifacts (like `ALLN` NT inversions and `lLN1_bc` relabels) before spending years on wet-lab experiments.
2. **Continual-Learning Neuromorphic AI Without Backpropagation:** The surviving `Layer 0 + 1 + 2` recipe needs **zero global loss gradients**, **zero replay buffers**, and **under `1 GB` of memory** for 32 parallel brains. Its core design pattern — *frozen innate highway + sparse random-like expansion (`KCs`) + receptor-adapted per-channel local mismatch gating* — translates directly to edge robotics, low-power neuromorphic chips (e.g., Loihi-class hardware), and continual-learning agents that must never forget safety reflexes while adapting on the fly.
3. **"Window Into the Mind" — Live 3D Web Embodiment:** Using EPFL's open-source **`NeuroMechFly v2`** micro-CT scanned *Drosophila* (`69` already-articulated exoskeleton parts, `54,905` vertices, Figure 6C) rigged into a lightweight WebGL / Three.js `.glb` and hosted statically (e.g., Cloudflare Pages), we can let anyone watch a simulated fruit fly walk, turn via live `DNa02`, extend its proboscis via `MN9_L`, and **see its real `KC`, `MBON`, and `DAN` neurons light up and rewire in real time**.

---

## 8. Conclusions

We tested whether a real, whole-brain *Drosophila* connectome can maintain stable, flexible, zero-backpropagation continual learning and closed-loop steering without losing innate survival reflexes. Through strict pre-registered falsification across **three published fly brains** (`FlyWire v783`, `Hemibrain v1.2`, `MaleCNS v1.0`), **hundreds of simulated whole brains**, and **no moved goalposts**, we cut away rhythmic pulsing, global homeostasis alone, random Gaussian static, and global supervision — leaving a compact, biologically grounded core: **a frozen innate scaffold, sparse `APL`-clamped coding, soft E/I normalization, keyed `PAM/PPL1` locks, and strictly local per-MBON mismatch gating**. That minimal "river" protects memories through **`41%` distractor overlap** (`96.6%` retained, `p = 1.92e-13`), survives **`±20%` global wiring jitter** (`96.1%` Bitter suppression), transfers across sexes without gate retuning (`MaleCNS v1.0`), and powers innate closed-loop chemotaxis (`G_C1 = PASS`). Closing the live Central Complex compass loop and embodying it inside a 3D interactive `NeuroMechFly v2` fly are the clear next steps.

---

## Reproducibility & Key Artifacts

- **Repository Snapshot:** `https://github.com/zatamite/pulsed-gated-host` (latest logged commit: `f835098`, branch `main`)
- **Sealed Arc 1 Record:** `THEORY.md`, `PGHH_Master_Lab_Log.md`, `README.md`
- **Active Arc 2 Record:** `THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`
- **Primary Result Files:** `results/eghh01_metrics_v783.json`, `results/eghh02_metrics_v783.json`, `results/eghh03_metrics_v783.json`, `results/eghh03b_steering_bridge_probe_v783.json`, `results/eghh04_malecns_metrics_r2_f5_parity.json`, `results/suite2a_distractor_ladder_v783_g4.json`, `results/suite2b_connectome_robustness_v783_g4.json`, `results/suite3_embodied_arena_v783_g4.json`
- **Figures & Build Scripts:** `paper/generate_figures.py`, `paper/figures/fig1..fig6*.png`, `paper/build_pdf.py`

## References

1. Shiu, P. K., et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* **Nature**, 634, 210–219. (`https://github.com/philshiu/Drosophila_brain_model`)
2. Dorkenwald, S., et al. (2024). *Neuronal wiring diagram of an adult brain.* **Nature**, 634, 124–138. (FlyWire `v783`)
3. Schlegel, P., et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* **Nature**, 634, 139–152. (`Supplemental_file1_neuron_annotations.tsv`)
4. Scheffer, L. K., et al. (2020). *A connectome and analysis of the adult Drosophila central brain.* **eLife**, 9, e57443. (`Hemibrain v1.2`)
5. FlyEM / HHMI Janelia Research Campus (2025/2026). *MaleCNS v1.0 Adult Male Drosophila Central Nervous System Connectome* (Public GCS release, `CC BY 4.0`).
6. Wang-Chen, S., et al. (2024). *NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila.* **Nature Methods**, 21, 2353–2362. (`https://github.com/NeLy-EPFL/flygym`)
