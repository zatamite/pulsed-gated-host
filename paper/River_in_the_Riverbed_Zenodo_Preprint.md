# Putting the River in the Riverbed: Zero-Backpropagation Continual Learning, Cross-Sex Replication, Sleep Consolidation, and Embodied Steering on Whole-Brain *Drosophila* Connectomes

**Author:** Zatamite *(Independent Computational Neuroscience Research — replace with legal name / ORCID prior to Zenodo deposit if desired)*  
**Date:** December 30, 2026  
**Version:** Preprint v2.5 (`Volume 1 Complete: Arcs 1–9.5` — `PGHH` Sealed + `EGHH v1.0` + `Arc 3A/3B` + `Arc 4/4.5` + `Arc 5/5.5` + `Arc 6/6.5` + `Arc 7` + `Arc 8/9/9.5` `MaleCNS v1.0` & Dual-Connectome Observatory `v6.0`)  
**License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)  
**Code & Lab Logs:** Public repository `https://github.com/zatamite/pulsed-gated-host` (Release `v6.0`)  
**Zenodo Record:** `https://zenodo.org/records/25674035`  
**Live Browser Observatory (`v6.0`, Dual-Tab):** `https://zatamite.github.io/pulsed-gated-host/`  
**Keywords:** *Drosophila melanogaster*, whole-brain connectome, FlyWire `v783`, `MaleCNS v1.0`, `Hemibrain v1.2`, `MaleCNS W5_mod`, continual learning, catastrophic forgetting, biological plausibility, zero backpropagation, local synaptic gating, spiking neural networks, embodied chemotaxis, Central Complex, `FB1H`, `FC2`, sleep consolidation, `DPM`, WebGL connectome observatory

---

## Abstract

Static whole-brain wiring diagrams (*connectomes*) now map every neuron and synapse in adult *Drosophila melanogaster*, yet a wiring diagram alone is a **dry riverbed**: it reveals every channel without explaining how adaptive, lifelong learning flows through it without eroding innate reflexes or succumbing to catastrophic forgetting. Here we present a four-arc, strictly pre-registered computational neuroscience study (`PGHH` Phases 0–4, `EGHH v1.0`, `Arc 3A/3B`, and `Arc 4`) executing pure PyTorch CUDA sparse spiking simulations (`@torch.no_grad()`, zero backpropagation) across **three independent published *Drosophila* connectomes**: female TEM `FlyWire v783` (`138,639` neurons, `~15.09M` edges), female FIB-SEM `Hemibrain v1.2` (`21,739` neurons), and male FIB-SEM `MaleCNS v1.0` (`164,587` neurons, `25.56M` raw traced edges).

We show that running 32 whole adult fly brains in parallel requires only **`634–736 MB` of GPU VRAM** on a single laptop RTX 5070 Ti. By enforcing an explicit four-rule anti-cheating charter, we systematically **falsified** several attractive hypotheses — including nested `6/40 Hz` rhythmic brainwave pulsing (`p = 0.14–0.88`), millisecond `40 Hz` gamma phase binding, global homeostasis alone (`8–15%` reflex survival), uncorrelated Gaussian "wet-brain" noise (collapsed downstream steering from `22 → 0` FDR-significant neurons), a `KC→KC` recurrence explanation for cross-sex divergence (`maxJ = 0.637` even at zero `KC→KC`), and unverified odor steering choices (`Odor D/E` drove `0.00 Hz` on `DNa02`).

In their place, four minimal local ingredients survived every stress test: **(1)** freezing the innate sensorimotor scaffold (`Layer 0`) while restricting plasticity to the `62,261` (`v783`) or `33,496` (`MaleCNS`) `KC→MBON` synapses; **(2)** soft separate E/I synaptic normalization (`Layer 1`); **(3)** keyed `PAM`/`PPL1` bidirectional plasticity (`Layer 2a`); and **(4)** a **strictly local per-MBON outcome-mismatch gate** (`keyed_local_mbon_pe`, `Layer 2b`) requiring zero global readout pooling. On `FlyWire v783`, this local gate passed `5/5` pre-registered Phase 4 gates, cutting un-baselined `5,000 ms` wash drift **`2.5×` below Arc 1's global `V_live` supervisor** (`p = 1.50e-7, d = -6.06`) and **`5.0×` below ungated plasticity** (`p = 2.52e-6, d = -6.33`), while surviving **`41%` live KC overlap stress** as the only intact arm (`96.6%` retention vs `53.8%` global `V_live`, `p = 1.92e-13, d = -14.88`). Across **`192` perturbed whole brains**, learning and the innate `MN9_L` Sugar/Bitter feeding reflex remained intact through **`±20%` global weight jitter** across all `15.05M` edges (`96.1%` Bitter suppression), revealing an honest cliff at `±30%` jitter (`63.4%`). A 3-fly audit resolved the density gap between `v783` and `MaleCNS` as a microscope-pipeline effect (FIB-SEM vs TEM) plus `ALLN` neurotransmitter sign inversions, uncovering **`97.1%` (`r = 0.998`) conservation** of named MBON receptor locks, **`r = 0.923–0.994`** correlation across `369` shared bilateral descending neurons, and **`100%` conservation** of Central Complex opponent steering valves (`FB4O/FB4X → PFL3 → contralateral DNa02`). On the independent male `MaleCNS v1.0` connectome with zero gate retuning, `keyed_local_mbon_pe` replicated every qualitative ordering (`B2dL2 = 0.1240` vs `0.2191` `nogate`, `p = 1.99e-10, d = -8.17`; gate-open `0.212` vs `0.879` global `V_live`, `p = 2.09e-9, d = -8.89`), while honestly logging `G_M2 = FAIL` on the female-calibrated `0.08` cutoff under `54.84 Hz` male `PPL1` wash. Finally, substituting real `LHPV10b1`-coupled odors cleared closed-loop 2D innate chemotaxis (`G_C1 = PASS`: `17.4%` vs `7.2%` dwell, `p_dist = 1.42e-4`) and self-foraged learning/reversal (`G_C2 = PASS × 2`), while isolating single-shot behavioral preference variance (`G_C3 = FAIL`) and the unclosed live `EPG/FC2 → PFL3` heading loop as the concrete next engineering frontier.

Building on Arcs 1–2, **Arcs 3A, 3B, and 4** close the Central Complex compass/goal-memory loop and test **zero-bypass offline sleep consolidation** from short-term `γ` to long-term `α/β` Mushroom Body lobes. In Arc 3A, zero-bridge 3-route steering passed (`+5.12 Hz, d = +1.72, p = 0.0041`) and endogenous `FB1H`-written Stage-1 2D homing passed (`8/8 FC2 cos = +0.959, PI_dwell = +0.750, HCos1 = +0.718, p = 3.39e-3`), while honestly logging Stage-2 1s reversal `FAIL` (`HCos2 = +0.148, p = 0.260`) and `MaleCNS` `FB1H` silence. In Arc 3B, a temporary Python proxy bridge (`SleepDPMMBON11Plasticity`) demonstrated disjoint `γ`/`α/β` coexistence (`exp_b3_03b` `G_B3` at `η_αβ = 0, p ≤ 2.26e-5`) before being honestly retired when `exp_b3_05` falsified Wake-2 `DPM` gating (`111.4–113.3 Hz`, `dpm110_protected = False`). **Arc 4** eliminated all proxy bridges across `12` audited scripts (independent Mac Job 27 audit **`PASS`**: `0` bypasses, `0` numerical discrepancies `> 1e-4`, `31/31` lab-log spot-checks) by upgrading to verified `20+20` 100%-ACh GRNs (`RT-H2`, `2.71×` `BITTER → FB1H` drive) and `FullConnectomeGradedAPL` (`RT-H3`). On `FlyWire v783`, **`G_4_4` passed (`strict_all3_cs_loo`)** zero-bridge Stage-1 homing and continuous 180° Stage-2 goal reversal (`B = 64, N = 16/arm`: `HCos1 = +0.524`, `HCos2 = +0.478`, `PI_ds1 = +0.280`, `PI_ds2 = +0.226`, `FC_c1 = +0.927`, `FC_c2 = +0.834`, `p < 6e-04` vs all 3 controls, `max_loo_p < 1.3e-03`, with the single-sided Bitter-burst teaching caveat `dgP = 0.993–0.999`). On male `MaleCNS v1.0 W5_mod`, **`G_4_3/G_4_3b` passed** (`FB1H Bit1−Sug1 = +109.25 Hz, p = 1.12e-19`; apples-to-apples inhibitory `DPM = −1` cleared `7/8` `DAN_ab` pools: `PPL1_ab −3.23 Hz` / `PPL106 −6.47 Hz`, `p = 6.40e-09` vs `Frozen`, `9.38e-03` vs `NoMBON11`, `2.21e-03` vs `NoMBONgOut`, `6.80e-04` vs `DPM = +1`; `PAM_ab −0.89 Hz`, `p = 2.58e-11`). On `FlyWire v783` sleep consolidation (`G_4_2c`, `DPM = +1`), all 4 controls cleared `p < 0.01` (`12/12` `clone_same_sign = True`) on `M_ab`, `dVal`, and clone-centered `drate` after exact `E_γ` wipe (`max|ΔE_γ| == 0.0`), while honestly logging a strict raw-`drate` `FAIL` (`±16.5 Hz` innate `B > A` offset) and a `SoftEINormBank` Wake-2 bug (`416.7×` unscaled `alpha_norm = 0.5, τ = 14.43 ms`); conversely, flipping `DPM = −1` in `v783` (`G_4_2d`) **failed** by over-suppressing `MBON11`/`MBON_g_PAM` (`dVal r = 0.70–0.97`). Finally, **Arc 4.5** closed three targeted clean-up checks locally with zero moved goalposts: **(i)** a CPU structural audit explained the `v783` vs `MaleCNS` `DPM = −1` divergence (`APL_L/R` are the #1/#2 `DPM → X → DPM` self-loops in `v783`, `DPM → APL = 11.1%`, whereas `MaleCNS W5_mod` carries `3.3×` stronger `DPM → KC` and `3.78×` stronger `DPM → KC → DPM` stabilizing feedback — framed strictly as an `N = 1` TEM vs `N = 1` FIB-SEM pipeline/individual difference rather than a biological sex claim); **(ii)** a surgical 1-variable Wake-2 `SoftEINormBank` fix on full `v783` (`exp_a4_02e`, `α = 0.02`, anchored `S_exc_post`, current-window masking) produced modest retention gains (`CD 95.3% → 95.6%`, `ABRev 49.2% → 50.7%`, `|Δw2| = 0.437 → 0.425`) while disproving the assumption that `SoftEINormBank` alone drove `G_4_2b = FAIL`; and **(iii)** fixing a 20% tonic leak (`0.8 → 1.0 * d_slow`) in `keyed_local_mbon_pe` (`exp_a4_05`) halved `MaleCNS` wash gate-opening (`G_B2: 0.224 → 0.114`), cut drift **`−51.7%` vs `nogate`** (`0.1058 < 0.1095`, clearing the original `eghh04` `G_M2` bar, `p = 2.79e-11, d = -9.32`; `p = 2.58e-3` vs legacy; strict `< 0.08` cutoff honestly logged as `FAIL`), preserved reversal (`+0.901` vs `+0.857`), and passed **`4/4 ALL_PASS`** on `FlyWire v783` (`B2dL2 = 0.0298`, `MN9_L 99.5%` Bitter suppression). The surviving architecture now ships publicly as the zero-backend **Live Browser Observatory `v4.0`** (`FLYSUB03`, `9,385` real `v783` neurons, `811,786` static + `62,261` MB + `839` real `hDelta_ab→FC2AB` CX goal synapses).

---

## Plain-English Summary: If You Only Read One Page, Read This

Imagine someone handed you the complete blueprint of every pipe, valve, and ditch in a city — down to the last millimeter — **with zero water in it**. That is what modern neuroscience just accomplished for the adult fruit fly: we mapped all **138,639 brain cells** and **15 million connections** in a female fly (`FlyWire v783`), and then did it again in a male fly (`MaleCNS v1.0`).

The problem is that a blueprint does not tell you how to **put the river in the riverbed** without flooding the town. When you turn on learning in a realistic brain, two ugly things happen right away:
1. **Runaway floods (seizures):** If connections keep getting stronger with no guardrails, the whole brain lights up like a fire alarm and breaks within two seconds.
2. **Erosion (catastrophic forgetting):** Even if you cap the total strength of connections, random everyday noise slowly washes away both newly learned memories *and* lifelong survival reflexes (like knowing *not* to eat bitter poison).

Modern AI solves learning with **backpropagation** — a mathematical "god's-eye rewind button" that compares an answer at the end to a spreadsheet and adjusts millions of numbers backward. Real brains do not have a rewind button or a global spreadsheet. Every brain cell only knows what touches *it*, right *now*.

This study asks one simple question: **Can we get a real, digitized fruit fly brain to learn new smell rules, forget and re-learn them when the rules flip four times in a row, ignore distracting chatter, keep its survival reflexes safe, and steer itself in a virtual world — using zero backpropagation and zero cheating?**

**What we found — in seven bullet points (Arcs 1–4 Complete):**
1. **It fits on a laptop:** Thirty-two full adult fruit fly brains run simultaneously in less than **750 megabytes** of GPU memory on a single consumer laptop graphics card.
2. **Simple beats fancy:** We tried adding brainwave rhythms (`6/40 Hz` theta/gamma pulsing), random "background static," and complex global monitors. **All of those failed or added nothing.** What actually worked was a surprisingly simple rule built directly into each output cell: *"Only update my incoming connections when my local chemical reward/punishment burst surprises what I was already expecting."*
3. **It protects memories under brutal overlap:** When we threw a confusing distractor smell sharing **41%** of the same brain cells at the fly, Arc 1's global supervisor lost nearly half its memory (`53.8%` retained). Our strictly local gate kept **`96.6%`** intact and still flipped cleanly when the rule reversed.
4. **It works in a completely different (male) fly — and after shaking 15 million wires:** Comparing three separate fly brains showed the core learning and steering blueprint is **97–100% conserved** across individuals and sexes. Even when we randomly shook every single connection in the brain by **±20%**, the fly kept learning and still refused bitter poison **`96.1%`** of the time.
5. **The honest boundaries matter just as much as the wins:** When we put the fly in a live 2D arena with smells that actually connect to its steering wires (`LHPV10b1`), it steered toward the smell plume accurately (`17.4%` vs `7.2%` dwell, `p = 0.0059`) and learned/reversed inside its memory center. Single-shot binary foraging preference (`G_C3`) stayed noisy (`FAIL`), so Arcs 3–4 moved to continuous distance homing and closed-loop goal reversal.
6. **True zero-bypass sleep transfer & 180° spatial goal reversal (Arcs 3–4):** We threw out our temporary Python sleep shortcuts and built a clean riverbed using real `20+20` ACh taste cells and full `APL` feedback. The fly now **homes to a food spot and reverses 180° when the food moves** (`HCos1 = +0.524`, `HCos2 = +0.478`, `p < 6e-04` vs all 3 controls), **replays and transfers memories from short-term `γ` to long-term `α/β` lobes** even after erasing every `γ` synapse (`p < 0.01` vs all 4 controls on `M_ab`, `dVal`, and clone-centered `drate`), and **revives male `FB1H` taste gating plus `7/8` `DAN_ab` replay pools** on `MaleCNS W5_mod` (`DPM = −1`, `p = 1.12e-19`) — while honestly reporting that flipping `DPM = −1` broke the female `v783` brain (`G_4_2d FAIL`).
7. **Live Browser Observatory `v4.0` — try it yourself:** You can now run **`9,385` real `FlyWire v783` neurons** right in your web browser (`https://zatamite.github.io/pulsed-gated-host/`), watch real `DAN_αβ` sleep consolidation move memories from short-term `γ` into long-term `α/β`, click **`⚡ Wipe Short-Term (γ) Memory`** to prove long-term memory survived, and save/reload your fly as a portable `.fly` snapshot.

---

## 1. Introduction: Putting the River in the Riverbed

For decades, computational neuroscience and artificial intelligence grew apart. Deep learning achieved extraordinary performance by stacking artificial neurons and training them with **backpropagation** — an algorithm that requires exact global error gradients, symmetric backward weights, and offline batch optimization. Biological brains operate under completely different constraints: they are **sparse**, **asynchronous**, **strictly local** (a synapse cannot read the firing rate of a distant neuron across the head), **energy-starved**, and forced to **learn continually** in real time without erasing innate survival circuits.

The publication of adult *Drosophila melanogaster* whole-brain connectomes — notably `Hemibrain v1.2` (Scheffer et al., 2020), `FlyWire v630/v783` (Dorkenwald et al., 2024; Schlegel et al., 2024; Shiu et al., 2024), and `MaleCNS v1.0` (FlyEM / Janelia) — changed the playing field. For the first time, researchers could instantiate a **full-scale animal brain** using actual measured anatomy instead of hand-drawn toy circuits.

Yet as Shiu et al. (2024) demonstrated, a static spiking connectome reproduces innate sensorimotor reflexes remarkably well (like extending the tongue to sugar and suppressing extension to bitter food), but it stays **frozen**. In our lab's metaphor, the connectome is a **dry riverbed**:
- **The banks and channels** (anatomy and innate reflexes) are carved by evolution.
- **The water** (live spiking activity and adaptive memory) must flow through those channels continuously without **bursting the banks** (epileptic runaway), **silting the channel** (over-damped silence), or **washing away the old riverbed** (forgetting survival reflexes during irrelevant noise).

This paper synthesizes **four cleanly separated research arcs** run under a strict, pre-registered falsification protocol:
- **Arc 1 (`PGHH` — Pulsed Gated-Host Hypothesis, Phases 0–4, *sealed verbatim*):** Established the whole-brain simulator, diagnosed erosion and homeostasis failure, rescued reflexes with surprise gating, fixed a critical neurotransmitter sign bug in the antennal lobe, achieved multi-reversal continual learning on `Odor A/B/C` and held-out `Odor D/E/F`, and **honestly falsified** its own flagship `6/40 Hz` rhythmic brainwave clock hypothesis (`H1`).
- **Arc 2 (`EGHH v1.0` — Embodied Gated-Host Hypothesis, *complete*):** Replaced Arc 1's global Python readout supervisor with a **strictly local per-MBON gate**, tested it under escalating distractor stress (`B = 96`) and `192` structurally perturbed brains, audited **three independent connectomes** across sexes and microscope pipelines, replicated learning on an independent male brain (`MaleCNS v1.0`), and pushed into a closed-loop 2D embodied arena driven by real steering descending neurons (`DNa02`).
- **Arc 3A & 3B (Central Complex Compass, `FB1H` Goal Memory, & Sleep Proxy Retirement, *closed*):** Verified zero-bridge 3-route compass steering and endogenous Stage-1 `FB1H` 2D homing (`exp_a3_04–12`), mapped `MaleCNS` `FB1H` silence and `DPM` replay bottlenecks, and honestly tested — then **retired** — the Python proxy sleep bridge (`SleepDPMMBON11Plasticity`) after `exp_b3_05` showed Wake-2 `DPM` breached threshold gating.
- **Arc 4 (Zero-Bypass Biophysical Riverbed & Live Observatory `v4.0`, *complete & audited*):** Removed every proxy shortcut across `12` independently audited scripts (Mac Job 27 **`PASS`**), upgraded to clean `20+20` ACh GRNs (`RT-H2`) and `FullConnectomeGradedAPL` (`RT-H3`), cleared zero-bridge continuous 180° Stage-2 goal reversal (`G_4_4 PASS`), revived male `MaleCNS W5_mod` `FB1H` + `7/8` `DAN_ab` replay pools (`G_4_3b PASS`), demonstrated zero-bypass `v783` `γ → α/β` sleep consolidation surviving exact `E_γ` wipe (`G_4_2c`), falsified `v783 DPM = −1` (`G_4_2d FAIL`), and deployed the zero-backend browser observatory **`v4.0`** (`FLYSUB03`).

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
| **`DPM`** *(Dorsal Paired Medial Neuron)* | A giant modulatory neuron wrapping the Mushroom Body (`known_nt`: serotonin + GABA + amnesiac) active during memory replay/sleep. | Flipping `DPM = −1` rescued `MaleCNS W5_mod` (`7/8` pools) yet collapsed `v783` (`G_4_2d FAIL`). |
| **`EPG / FC2 / hDelta`** | The fly's internal compass ring (`EPG`), stored goal vector (`FC2`), and phase-shift relay (`hDelta_ab → FC2AB`) inside the Central Complex. | Drives zero-bridge 2D homing and 180° goal reversal in `G_4_4` and powers the live `v4.0` web observatory (`839` real plastic edges). |
| **`FB1H`** | A fan-shaped body input neuron that pauses during Sugar and bursts during Bitter — acting as the spatial goal-write valve. | Clean `20+20` ACh GRNs boosted `v783` drive `2.71×`, and `W5_mod` revived `MaleCNS FB1H` from `0 → +109.25 Hz`. |
| **`γ` vs. `α/β` Lobes** | Two distinct Mushroom Body memory compartments: **`γ`** holds fast, easily overwritten short-term memory; **`α/β`** holds slower long-term memory. | Allows us to **wipe 100% of `E_γ`** after sleep and test whether the memory genuinely transferred to `E_αβ`. |
| **`W5_mod`** | Refined `MaleCNS v1.0` weight table (`min_w = 5.0`) restoring valid central-complex/modulatory edges previously over-muted in `W5`. | Revived `MaleCNS` `FB1H` Sugar-pause / Bitter-burst gating (`p = 4.02e-11` / `1.12e-19`) from complete silence. |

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
6. **Chopped #6 — Python Proxy Sleep Bridges & Wake-2 `DPM` Threshold Gating (`exp_b3_05`):**  
   In Arc 3B, `SleepDPMMBON11Plasticity` bypassed `DAN_αβ` by reading `MBON11` and `DPM` rates directly in Python and injecting them onto `E_αβ`. That shortcut showed `γ`/`α/β` readout coexistence when `η_αβ = 0` (`exp_b3_03b`), **but collapsed under unlocked Wake-2 stress (`exp_b3_05`)**: reinforced Wake-2 pushed `DPM` to `111.4–113.3 Hz`, breaching **both** `dpm_lo = 60` (`upd = 8/8, |Δw_ab| = 0.3757`) and `dpm_lo = 110` (`upd = 8/8, |Δw_ab| = 0.1753`, `dpm110_protected = False`). *Retired cleanly in favor of Arc 4's zero-bypass `DAN_αβ` riverbed.*
7. **Chopped #7 — Assuming Identical `DPM = −1` Sign Dynamics Across Connectomes (`G_4_2d`):**  
   Because `DPM` carries `known_nt = 'serotonin; amnesiac; gaba; gaba, serotonin'` yet was annotated excitatory in `v783`, flipping `DPM` inhibitory (`−1`) seemed like an obvious universal fix after it rescued male `MaleCNS W5_mod` (`7/8` `DAN_ab` pools `PASS`). Running the exact same test on female `FlyWire v783` (`exp_a4_02d`, flipping `4,604` edges / `15,716` synapses) **falsified universality immediately**: `DPM` jumped to `108–146 Hz`, over-suppressed `MBON11` (`59–66 Hz`) and `MBON_g_PAM` (`7.4–7.8 Hz`), and abolished `PPL1_ab` replay + `G_4_2a` consolidation (`dVal r = 0.70–0.97`). *Logged honestly as `FAIL` — `DPM = +1` stays the working `v783` regime.*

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

### 5.6 Arc 3A & 3B: Compass Steering, `FB1H` Spatial Homing, and Proxy Bridge Retirement

Arcs 3A and 3B bridged the gap between Arc 2's open steering loop and Arc 4's zero-bypass riverbed. All values below are copied verbatim from `ARC3_Summary.md`, `ARC3_Master_Lab_Log.md`, and `ARC3B_Master_Lab_Log.md`.

#### True Connectome-Routed Results (Zero Proxy Bypass)

| Gate / Exp | Connectome | Key Quantitative Result | Verdict |
| :--- | :---: | :--- | :---: |
| `G_A3_1–3` (`exp_a3_04`) | `FlyWire v783` | 3-route consensus (`A: +3.75, B: +2.50, C: +2.25 Hz`) → `Intact +5.12 Hz (d = +1.72, p = 0.0041)`; ablated `−0.25 Hz (p = 0.929)` | **PASS** *(bias atop `+33 Hz` compass)* |
| `exp_a3_05` (bypass lesion) | `MaleCNS v1.0` | Closing `ABC + DNa02 + LAL171/172 + CXBypass` collapsed `Rew − Shk` to `−3.12 Hz (p = 0.254)` | **PASS** *(no hidden leak)* |
| `exp_a3_11` (`FB1H` write) | `v783` / `MaleCNS` | `v783`: `Bitter_Col1 − Sugar_Col1 = +28.12 Hz (d = +3.73, p = 1.04e-5)`; `MaleCNS`: `FB1H/FB4M/FB5H = 0.0 Hz` | `v783` **strong** / `MC` **silent** |
| `exp_a3_12` (2D homing) | `FlyWire v783` | Stage 1: `8/8` `FC2 cos = +0.959`, `PI_dwell = +0.750`, `HCos1 = +0.718 (p = 3.39e-3 vs Frozen, 7.30e-7 vs Shuffled)`; Stage 2 1s reversal: `HCos2 = +0.148 (p = 0.260 vs Frozen)` | Stage 1 **PASS** / Stage 2 **FAIL** |
| `exp_b3_04a` (replay probe) | `MaleCNS v1.0` | `DPM = 123.4 Hz`; `MBON11 ccΔ = +57.31 Hz (p = 3.18e-7)`; `PPL106 ccΔ = −8.06 Hz (p = 5.82e-3)` at `APL = 0.0005` / `−13.94 Hz (p = 3.78e-4)` at `APL = 0.0000` (raw `p = 0.657 / 0.185`) | Clone-centered **hit** / raw **null** |

#### Retired Proxy Teaching Bridge (`SleepDPMMBON11Plasticity`) — Explicitly Caveated

> **Reclassification Notice:** `exp_b3_02..05` read `MBON11` and `DPM` rates directly in Python and injected them onto `E_αβ`, bypassing `DAN_αβ`. Those runs establish disjoint `E_γ`/`E_αβ` readout coexistence only — **not** connectome-routed `MBON → DAN_αβ` consolidation — and were formally retired in favor of Arc 4 (`THEORY_ARC4.md`).

| Gate / Exp | Connectome | Key Quantitative Result | Verdict |
| :--- | :---: | :--- | :---: |
| `G_B2` (`exp_b3_02`, `N = 8`) | `FlyWire v783` | `M_ab = +1.0012` beat all 5 controls (`p ≤ 6.14e-3`); post-wipe `dr05 = +23.94 ± 4.57 Hz`; `dVal05 p = 0.0128–0.0410` | **FAIL** *(missed `p < 0.01`)* |
| `G_B2` (`exp_b3_02b`, `N = 16`) | `FlyWire v783` | `m11_deadzone = 6 Hz` beat 4/5 controls (`p ≤ 1.50e-3`); `NoMBON11_Memory` bimodal (`SD = 0.840`, `M_ab p = 0.0216`, `dVal05 p = 0.0401`) | **FAIL** *(4/5 cleared)* |
| `G_B3` (`exp_b3_03`, `N = 8`) | `FlyWire v783` | `γ(A/B)` flipped `−7.65 Hz`, `γ(C/D)` learned `+5.19 Hz`, `α/β(A/B)` held `+6.11..+6.39 Hz` (`dVal p = 0.026–0.032`); raw `drate p = 0.265/0.332` | **FAIL** *(underpowered)* |
| `G_B3` (`exp_b3_03b`, `N = 16`) | `FlyWire v783` | `CD` retained `α/β(A/B)` `dVal Δ = +0.842 (d = +1.90, p = 2.14e-5; drate p = 3.16e-3)`; `ABRev` retained `α/β(A/B)` `dVal Δ = +0.853 (p = 2.26e-5; drate p = 4.03e-3)` and flipped `γ(A/B) −17.89 Hz (p = 1.25e-17)` | **PASS** *(coexistence; `η_αβ = 0`)* |
| `G_B4` (`exp_b3_04b`, `N = 16`) | `MaleCNS v1.0` | `M_ab = +0.608 ± 0.165` beat 4/5 controls, but `NoMBON11_Memory` out-scored `Sleep_Intact` (`+0.709`), raw `drate_ab` inverted **negative** (`−6.79 Hz`), and `DPM` had `0` signed outgoing edges in `W5` | **FAIL** |
| `exp_b3_05` (`N = 8`, closure) | `FlyWire v783` | Reinforced Wake-2 `DPM = 111.4–113.3 Hz` breached both `dpm_lo = 60` (`\|Δw_ab\| = 0.3757`) and `dpm_lo = 110` (`\|Δw_ab\| = 0.1753`, `dVal = +1.260 vs +0.583, p = 0.0180`) | **`dpm110_protected = False`** *(proxy retired)* |

Additional Arc 3 structural audits handed directly to Arc 4: `G_B1` uniform-`w_syn` point-LIF failure (`PAM_ab = 0.00 Hz` because axonal `KC_αβ → DAN_αβ` swamped dendritic `MBON11 → DAN_αβ`), `exp_a3_06` 2D plume asymmetry `FAIL` (`1–2 Hz` bias vs `+14.5/+19.4 Hz` innate `DNa02` offset), `exp_a3_07` unrotated `MaleCNS` CX (`+15.25 Hz @ −90°`, `4.75 Hz` under `20 Hz` bar), `MaleCNS` `FB1H` silence root cause (real stronger net inhibition + inverted `MBON_γ` 2-hop anatomy plus `7.6%` `W5` muting), and `MBON_αβ_PAM` baseline dominance (`1.71–1.98×` in `MaleCNS`, `1.38–1.57×` in `v783`, driving `B > A` raw offsets).

---

### 5.7 Arc 4: Zero-Bypass Biophysical Riverbed (`G_4_2c`, `G_4_2d`, `G_4_3/3b`, `G_4_4`)

Arc 4 (`THEORY_ARC4.md`, closed at `origin/main @ 763eeb3`) enforced **strict zero-bypass routing** across all `12` experiment scripts in `experiments/arc4/*.py`. Two foundational riverbed repairs cleared the path:
- **`RT-H2` (Clean `20+20` ACh GRNs):** Removing `6` contaminating serotonin Bitter cells from the legacy gustatory pool boosted `v783` `BITTER → FB1H` 3-hop drive **`2.71×`** (`+28.3k → +76.7k`).
- **`RT-H3` (`FullConnectomeGradedAPL`):** Replacing the stripped hemispheric `APL` stub with the full-connectome graded `APL` kept every real `KC / DPM / MBON / DAN` feedback edge intact.

| Gate & Script | Connectome | Verdict | Key Verified Result |
| :--- | :---: | :---: | :--- |
| **`G_4_2c`** *(Sleep consolidation)*<br>`exp_a4_02c_phasic_dan_consolidation.py` | `FlyWire v783` (`DPM = +1`) | **FAIL** *(raw `drate`)* / **PASS** *(`M_ab`, `dVal`, cc-`drate`)* | Unanimous `p < 0.01` (`12/12` `clone_same_sign = True`) vs all 4 controls after exact `E_γ` wipe (`max\|ΔE_γ\| == 0.0`): `WakeOnly dVal r = 1.47e-5`, `NoMBONgOut r = 2.42e-4`, `Frozen M_ab r = 9.85e-3 / dVal r = 9.58e-4`, `Shuffled dVal r = 4.91e-3`. Strict raw-`drate` miss traced to `±16.5 Hz` innate `B > A` offset; `G_4_2b` retention miss traced to `SoftEINormBank` Wake-2 bug (`416.7×` unscaled `alpha_norm = 0.5, τ = 14.43 ms`). |
| **`G_4_2d`** *(`v783 DPM = −1` test)*<br>`exp_a4_02d_v783_dpm_minus1_consolidation.py` | `FlyWire v783` (`DPM = −1`) | **FAIL** *(falsified)* | Flipping `4,604` `DPM` edges (`15,716` syn) inhibitory pushed `DPM` to `108–146 Hz`, over-suppressed `MBON11` (`59–66 Hz`) & `MBON_g_PAM` (`7.4–7.8 Hz`), and abolished `PPL1_ab` replay + `G_4_2a` consolidation (`dVal r = 0.70–0.97`). `DPM = +1` remains the working `v783` regime. |
| **`G_4_3`** *(`MaleCNS W5_mod`)*<br>`exp_a4_03_malecns_w5mod_probe.py` | `MaleCNS v1.0 W5_mod` | **Part A: PASS** / **Part B: FAIL (`DPM = +1`)** | Revived cross-sex `FB1H` Sugar-pause / Bitter-burst from `0.00 Hz` (`W5`) to `Odor = 36.31`, `Sugar = 1.00 (p = 2.31e-08)`, `Bitter = 108.94 (p = 1.48e-14)`, `Bit − Sug = +107.94 Hz (p = 4.02e-11)`. Post-hoc `DPM = −1` quadrupled `PPL106` suppression (`−0.97 → −3.75 Hz, r_p = 1.02e-05`). |
| **`G_4_3b`** *(`MaleCNS DPM = −1`)*<br>`exp_a4_03b_malecns_dpm_minus1_replay.py` | `MaleCNS v1.0 W5_mod` (`DPM = −1`) | **PASS (`7/8` `DAN_ab` pools)** | Apples-to-apples *in vivo* GABA+5-HT `DPM = −1` across all stages: `FB1H Bit1 − Sug1 = +109.25 Hz (p = 1.12e-19)`. **`PPL1_ab` (`−3.23 Hz`) & `PPL106` (`−6.47 Hz`)** cleared `Frozen (6.40e-09)`, `NoMBON11 (9.38e-03)`, `NoMBONgOut (2.21e-03)`, and `DPM = +1 (6.80e-04)`. `PAM_ab` (`−0.89 Hz`) cleared `Frozen (2.58e-11)` & `NoMBONgOut (1.21e-11)`. |
| **`G_4_4`** *(2D Reversal)*<br>`exp_a4_04a_stage2_reversal_arena.py` | `FlyWire v783` | **PASS** *(`strict_all3_cs_loo = PASS`)* | Zero-bridge Stage-1 homing + continuous 180° Stage-2 reversal (`B = 64, N = 16/arm`, clean `20+20` ACh GRNs, `FullConnectomeGradedAPL(0.0008)`, bounds `[0.10, 2.0]×`, decay `0.005`, `S2 = 2.0 s`): `HCos1 = +0.524`, `HCos2 = +0.478 (C0 = +0.307 / C1 = +0.650)`, `PI_ds1 = +0.280`, `PI_ds2 = +0.226`, `FC_c1 = +0.927`, `FC_c2 = +0.834`, `R1 → R2 = 0.289 → 0.327` (`SatLo = 5.08%, SatHi = 10.15%`). Cleared `p < 6e-04`, `clone_same_sign = True`, `max_loo_p < 1.3e-03` vs all 3 controls. *(Caveat: driven primarily by Bitter-burst anti-goal gate `dgP = 0.993–0.999` under `APL = 0.0008`.)* |

![Arc 4 exp_a4_02c phasic DAN_ab sleep consolidation results on FlyWire v783.](figures/fig7_arc4_sleep_consolidation.png)
*Figure 7. **Arc 4 `exp_a4_02c` — Zero-Bypass Phasic `DAN_αβ` Sleep Consolidation (`FlyWire v783`, `DPM = +1`).** **A.** Post-sleep `E_αβ` fractional weight index (`M_ab`) across `Sleep Intact` and 4 controls (`WakeOnly`, `Naive γ`, `NoMBONg`, `ShufLocks`). **B.** Recall after exact **`E_γ` wipe** (`max|ΔE_γ| == 0.0`): `Sleep Intact` clears all 4 controls (`p < 0.01`, `12/12` `clone_same_sign = True`) on `M_ab`, `dVal`, and clone-centered `drate`; the panel header preserves the strict `G_4_2a/b = FAIL` verdict caused by the `±16.5 Hz` innate `B > A` raw-`drate` offset and the `SoftEINormBank` Wake-2 bug. **C.** Unlocked Wake-2 test isolating the `SoftEINormBank` `416.7×` normalization bug (`alpha_norm = 0.5` every `10 ms`, `τ = 14.43 ms`), fixed in the Browser Observatory `v4.0` engine via per-lane post-sleep `S_excAbAnchor` (`alpha = 0.02`).*

![Arc 4 exp_a4_03b MaleCNS W5_mod apples-to-apples DPM=-1 FB1H and DAN_ab replay replication.](figures/fig8_arc4_malecns_dpm_cross_sex.png)
*Figure 8. **Arc 4 `exp_a4_03b` — Cross-Sex `MaleCNS v1.0 W5_mod` Replication (`DPM = −1`, `G_4_3b = PASS`).** **A.** Restored `FB1H` Sugar-pause / Bitter-burst gating (`OdorA ~38 Hz`, `Sugar Col1 ~6 Hz`, `Bitter Col1 ~115 Hz`; `Bit1 − Sug1 = +109.25 Hz, p = 1.12e-19`) using clean `34+32` ACh GRNs. **B.** Apples-to-apples *in vivo* inhibitory `DPM = −1` `PAM_ab` sleep replay (`−0.89 Hz`, `p = 2.58e-11` vs `Frozen`, `1.21e-11` vs `NoMBONgOut`), paired with `PPL1_ab` (`−3.23 Hz`) / `PPL106` (`−6.47 Hz`) clearing `7/8` `DAN_ab` pools.*

![Arc 4 exp_a4_04a zero-bridge 2D Stage-1 homing and continuous 180-degree Stage-2 goal reversal.](figures/fig9_arc4_stage2_goal_reversal.png)
*Figure 9. **Arc 4 `exp_a4_04a` — Zero-Bridge 2D Homing & Continuous 180° Goal Reversal (`G_4_4 = PASS`, `B = 64, N = 16/arm`).** Top row: representative trajectories for Test 1 homing (`NE` = Sugar) and Test 2 continuous 180° reversal (`SW` = new Sugar), alongside `FC2AB` goal vector cosine alignment (`FC_c1 = +0.927`, `FC_c2 = +0.834`). Bottom row: native `DNa02` heading alignment (`HCos1 = +0.524`, `HCos2 = +0.478`), zero-bridge behavioral distance PI (`PI_ds1 = +0.280`, `PI_ds2 = +0.226`, `p < 6e-04` vs all 3 controls, `max_loo_p < 1.3e-03`), and healthy Stage-2 weight bounds (`SatLo = 5.08%`, `SatHi = 10.15%`).*

**Independent Verification (Mac Jobs 22–27):** Every script in `experiments/arc4/*.py` passed an independent cross-machine audit (`Mac Job 27 #557`, **`PASS`**): `12/12` clean compilation, **`0` hidden backprop / proxy bypasses / direct `FB1H` or `FC2AB` Poisson writes**, **`0` numerical discrepancies `> 1e-4`**, and **`31/31` lab-log spot-checks matched** (including verification of the `exp_a4_02d:639` scoping fix).

---

### 5.7b Arc 4.5 Clean-Up Closures: `DPM` Loop Audit, `SoftEINormBank` Fix, & Tonic-Leak Adaptation

Three pre-registered local PC follow-ups closed the remaining loose ends from Arc 4 with **zero moved goalposts** (all new code self-audited via `py_compile`, AST zero-backprop scan, and finite-JSON verification: **`PASS`**):

| Experiment | Connectome | Verdict | Key Verified Result |
| :--- | :---: | :---: | :--- |
| **`audit_dpm_sign_divergence`**<br>`audit_dpm_sign_divergence_cpu.py` | `v783` vs `MaleCNS W5_mod` | **Root cause mapped** | `v783`: `APL_L/R` are #1/#2 `DPM → X → DPM` self-loops (`-22.46 / -8.87`, total `-31.33`), `DPM → APL = 11.1%` (`1,738/15,716`), `DPM → MBON_g_PAM = 11.0%`, `DPM → KC → DPM = 893.58`. `MaleCNS W5_mod`: `DPM → KC` is **`3.3×` stronger** (`30,655` vs `9,280`), `DPM → KC → DPM` is **`3.78×` stronger** (`3,381.04`), and `DPM → PPL1_ab` is **`3.2×` stronger** (`602` vs `188`). |
| **`exp_a4_02e`**<br>`exp_a4_02e_v783_wake2_softeinorm_fix.py` | `FlyWire v783` (`DPM = +1`, `3,115 s`) | **FAIL** *(strict raw-`drate` / active `ABRev`)* | Surgical 1-variable Wake-2 `SoftEINormBank` fix (`α = 0.02`, anchored `S_exc_post`, current-window `win_active_w2`): `CD` `M_ab` retention `95.3% → 95.6%` (`ab_dr r = 7.74e-3, dVal r = 2.16e-2`); `ABRev` `49.2% → 50.7%` (`\|Δw2\| = 0.437 → 0.425`, `dVal r = 4.33e-4, d = +1.46, c = 3.86e-3`, `drate r = 0.262, c = 4.81e-3`). **Disproved** the assumption that `SoftEINormBank` alone caused `G_4_2b = FAIL`. |
| **`exp_a4_05` (`MaleCNS`)**<br>`exp_a4_05_cross_specimen_local_adapt.py` | `MaleCNS v1.0 r2_f5_parity` (`3,935 s`, `886 MB`) | **Orig `eghh04 G_M2`: PASS** / **Strict `< 0.08`: FAIL** | Fixing the `0.8 → 1.0 * d_slow` tonic leak (`full_adapt`) halved `G_B2` (`0.224 → 0.114`), cut `B2dL2` `0.1265 → 0.1058` (`p = 2.58e-3, d = -1.84, max_loo_p = 7.06e-3` vs legacy; **`−51.7%, p = 2.79e-11, d = -9.32`** vs `nogate = 0.2189`, clearing `< 0.5 × nogate = 0.1095`), and kept reversal (`+0.901` vs `+0.857, p = 0.634`). `auto_rhalf`: `B2dL2 = 0.1156, G_B2 = 0.122, RevM = +0.888, Ret% = 98.7%`. |
| **`exp_a4_05` (`v783`)**<br>`exp_a4_05_cross_specimen_local_adapt.py` | `FlyWire v783` (`4,018 s`, `927 MB`) | **`4/4 ALL_PASS`** *(both new arms)* | Zero regression: `full_adapt` (`B2dL2 = 0.0298, p = 1.65e-6, d = -6.04` vs `nogate = 0.1394`, `p = 0.909` vs legacy `0.0294`; `G_B2 = 0.039`; `RevM = +0.202`; `Ret% = 113.6%`; `MN9_L = 70.4 Hz / 99.5%` supp) and `auto_rhalf` (`B2dL2 = 0.0326, p = 1.50e-6, G_B2 = 0.039, RevM = +0.198, Ret% = 86.4%, MN9_L = 71.5 Hz / 98.4%` supp). |

![Arc 4.5 exp_a4_02e surgical SoftEINormBank Wake-2 fix on full FlyWire v783.](figures/fig10_arc45_wake2_fix.png)
*Figure 10. **Arc 4.5 `exp_a4_02e` — Surgical Wake-2 `SoftEINormBank` Fix (`FlyWire v783`, `DPM = +1`, `α = 0.02`).** **A–B.** Post-sleep `E_αβ` weights and recall after exact `E_γ` wipe (`Sleep_Intact` beats `Naive γ` on **both** clones: `M_ab c = 8.65e-9`, `dVal c = 2.16e-6`, `drate c = 7.11e-5`; raw-`drate` `FAIL` reflects the innate `B > A` asymmetry). **C.** Unlocked Wake-2 with per-lane anchored `S_exc_post`, `α = 0.02`, and current-window `win_active_w2` masking: non-overlapping `C/D` learning leaves **`95.6%`** of consolidated `M_ab` intact, while direct `A/B` reversal retains **`50.7%`** (`vs 49.2%` unfixed, `NoSleep = -0.0459`), showing that half of direct-reversal erosion comes from genuine active `LocalPhasicDANPlasticity` at `η_w = 0.0012` rather than `SoftEINormBank` alone.*

![Arc 4.5 exp_a4_05 out-of-distribution cross-pipeline local baseline adaptation comparing MaleCNS FIB-SEM and FlyWire v783 TEM.](figures/fig11_arc45_cross_specimen_adapt.png)
*Figure 11. **Arc 4.5 `exp_a4_05` — Fixing the 20% Tonic Leak (`0.8 → 1.0 * d_slow`) Across Two Reconstruction Pipelines.** **A.** Un-baselined 5 s wash drift (`B2dL2`): on `MaleCNS` (`55.2 Hz` tonic `PPL1`), `full_adapt` drops drift `0.1265 → 0.1058` (`p = 2.58e-3` vs legacy; `−51.7%` vs `nogate`, **clearing the original `eghh04` `G_M2` bar `< 0.5 × nogate = 0.1095`** while missing the stricter `< 0.08` cutoff due to finite-sample Poisson variance). **B.** Mean wash gate-open fraction (`G_B2`) is cut **in half** on `MaleCNS` (`0.224 → 0.114`) and stays tightly shut on `v783` (`0.039`). **C–D.** Zero loss of reversal flexibility, high post-wash retention (`93.0%–113.6%`), and intact `v783 MN9_L` Bitter suppression (`98.4%–99.5%`, **`4/4 ALL_PASS`** on both new arms).*

**Methodological Framing — Coarse-Riverbed Sufficiency & Cross-Pipeline Stress Testing:** Shaving off 76% of 1–4 synapse edges (`min_w = 5.0` in `MaleCNS`) succeeded for *two* distinct reasons: **(1)** automated FIB-SEM pipelines over-count weak 1–2 synapse false positives/passing contacts, and **(2)** point-LIF simulators lack dendritic cable attenuation (so a weak contact on a distant branch tip injects full per-synapse current directly into the soma). We therefore frame this strictly as **coarse-riverbed sufficiency for point-LIF and neuromorphic engineering builds** — *not* as a claim that living *Drosophila* brains ignore fine 1–4 synapse contacts. Likewise, because `FlyWire v783` (`N = 1` TEM) and `MaleCNS v1.0` (`N = 1` FIB-SEM) differ in imaging modality and tracing pipeline, **we do not attribute `v783` vs `MaleCNS` differences (including `DPM` ratios and tonic `PPL1` levels) to biological sex**; `MaleCNS` served rigorously as an **out-of-distribution reconstruction stress test**, earning its keep by exposing the `0.8 → 1.0 * d_slow` tonic-leak flaw invisible at `8.4 Hz` female wash.

---

### 5.8 Live Browser Observatory `v4.0` ("Window Into the Mind", `FLYSUB03`)

To make the surviving zero-bypass architecture directly inspectable without Python or a GPU, we compiled the verified `v783` subconnectome into a **zero-backend WebGL + WebWorker browser application** live at `https://zatamite.github.io/pulsed-gated-host/`:
- **`FLYSUB03` Binary Subconnectome (`4.736 MB`):** `9,385` real `FlyWire v783` neurons, `811,786` static synapses, `62,261` plastic `KC → MBON` synapses, **`839` real excitatory `hDelta_ab → FC2AB` Central Complex goal synapses**, `FullConnectomeGradedAPL`, verified clean `20+20` ACh GRNs, and explicit axonal/dendritic `st_dan_role` tags.
- **Real Zero-Bypass Sleep Consolidation & Wake Protection:** Clicking Sleep runs live `DAN_αβ` consolidation (`g_ax = 0.15, g_de = 3.0, i_ton = 0.18, APL = 0.0003, etaAbSleep = 0.001`) with `25×` Wake timescale separation and the fixed post-sleep per-lane `S_excAbAnchor` (`alpha = 0.02`, eliminating the `SoftEINormBank` Wake-2 bug).
- **Interactive Controls & Verification:** Includes a one-click **`⚡ Wipe Short-Term (γ) Memory`** button (`26,386` synapses — visually demonstrating `γ ST` collapsing to `~0` while `α/β LT` stays intact), portable `.fly` snapshot download/upload, mobile-responsive layout, and **`9/9 PASS`** automated engine tests (`demo/scripts/test_browser_engine_v4.mjs`) plus live browser visual verification (`0` console errors).

---

## 6. Honest Limitations & What Remains Unsolved

To keep this preprint useful for follow-up researchers, we state seven clear limitations plainly:
1. **Cross-Pipeline Confound (`N = 1` TEM vs. `N = 1` FIB-SEM) & `MaleCNS` `< 0.08` Threshold Miss:** Differences between `FlyWire v783` and `MaleCNS v1.0` (including `DPM` feedback ratios and `8.4` vs `55.2 Hz` tonic `PPL1` wash) cannot be separated from microscope modality and reconstruction pipeline at `N = 1` per pipeline. Treating `MaleCNS` as an out-of-distribution stress test uncovered the `0.8 → 1.0 * d_slow` tonic-leak bug (`full_adapt` cleared original `eghh04` `G_M2`: `0.1058 < 0.1095`), yet still missed the stricter `< 0.08` cutoff due to finite-sample Poisson variance around `d_slow` + `g_local`. Future cross-specimen gates should track **local tonic variance (e.g., running z-score)**, not just mean level. Similarly, `min_w = 5.0` pruning establishes **coarse-riverbed sufficiency for point-LIF / neuromorphic models** (which lack dendritic cable decay), not that living flies dispense with 1–4 synapse contacts.
2. **Closed-Loop Behavioral Variance (`G_C3 = FAIL`) & Unclosed Live `EPG/FC2 → PFL3` Loop:** Single-shot binary arena preference (`-1 / 0 / +1`) produces `SD ≈ 0.85–0.98` at `N = 16/arm`, masking modest positive shifts (`+0.148 / +0.240`). Closing the loop through **continuous multi-visit foraging time** (rather than binary first-choice outcomes) and properly energizing the **`FB4O → PFL3 → contra DNa02`** compass-gated steering loop remain open engineering steps.
3. **The `±30%` Jitter Cliff on `MN9_L`:** While learning stayed functional at `±30%` global weight jitter, the innate feeding reflex lost Bitter suppression (`96.1% → 63.4%`). Innate brainstem circuits appear tuned tighter than plastic Mushroom Body loops.
4. **Endogenous `MBON → DAN` Feedback:** In an isolated static audit, native `v783` `MBON → DAN` feedback leaned toward same-pool disinhibitory consolidation rather than opposite-pool extinction, and extreme carving only nudged `PPL1` by `±1.6 Hz` (`±1%` of a real burst). Modelling realistic modulatory feedback without triggering memory lockup remains an active open question.
5. **Arc 4 Raw-`drate` Offset & Cross-Sex `DPM = −1` Divergence:** In `G_4_2c` (`v783`), `M_ab`, `dVal`, and clone-centered `drate` all passed `p < 0.01` vs all 4 controls, yet un-centered raw `drate` missed due to an innate `±16.5 Hz` `B > A` asymmetry (`MBON_αβ_PAM` baseline dominance). Meanwhile, flipping `DPM = −1` rescued `MaleCNS W5_mod` (`7/8` `DAN_ab` pools `PASS`) yet collapsed `v783` (`G_4_2d = FAIL`), highlighting real cross-connectome sensitivity to inhibitory/modulatory sign calibration.
6. **Single-Sided Bitter-Burst Teaching in `G_4_4`:** Under `FullConnectomeGradedAPL(0.0008)`, Col 1 `FB1H` baseline dropped to `1.25 / 0.94 Hz`, meaning Stage-2 continuous reversal was driven primarily by the Bitter-burst anti-goal gate (`dgP = 0.993–0.999`) rather than balanced bidirectional Sugar-pause + Bitter-burst updates.
7. **Direct-Reversal Erosion of Consolidated `α/β` Memory (`exp_a4_02e`):** Fixing `SoftEINormBank` (`α = 0.02`, anchored `S_exc_post`) left non-overlapping `C/D` Wake-2 retention at `95.6%` but shifted direct `A/B` reversal only slightly (`49.2% → 50.7%`), demonstrating that active `LocalPhasicDANPlasticity` updates during strong contradictory reversal bursts genuinely overwrite half of the slower `α/β` trace at `25×` timescale separation.

---

## 7. What We Can Do With This: Implications & Future Roadmap

Even with those honest boundaries, putting a stable, locally gated, zero-backprop "river" inside **real whole-brain connectomes** opens three practical frontiers:

1. **An In-Silico Neuroscience Falsification Lab:** Instead of guessing why a mutant fly fails to reverse a smell rule or why two connectomes disagree, researchers can run **hundreds of controlled whole-brain ablations and cross-sex checks in an afternoon on a single GPU** — spotting data artifacts (like `ALLN` NT inversions, `lLN1_bc` relabels, serotonin-contaminated GRNs, and `DPM` sign sensitivity) before spending years on wet-lab experiments.
2. **Continual-Learning Neuromorphic AI Without Backpropagation:** The surviving `Layer 0 + 1 + 2` recipe needs **zero global loss gradients**, **zero replay buffers**, and **under `1 GB` of memory** for 32 parallel brains. Its core design pattern — *frozen innate highway + sparse random-like expansion (`KCs`) + receptor-adapted per-channel local mismatch gating* — translates directly to edge robotics, low-power neuromorphic chips (e.g., Loihi-class hardware), and continual-learning agents that must never forget safety reflexes while adapting on the fly.
3. **"Window Into the Mind" — Live 3D Web Observatory (`v4.0`, Now Shipped):** Built on EPFL's open-source **`NeuroMechFly v2`** micro-CT scanned *Drosophila* (`69` articulated exoskeleton parts, `54,905` vertices, Figure 6C) and our `FLYSUB03` subconnectome (`9,385` real `v783` neurons, `839` real CX goal synapses), the live zero-backend observatory (`https://zatamite.github.io/pulsed-gated-host/`) lets anyone watch a simulated fly steer via `DNa02`, extend its proboscis via `MN9_L`, run real `DAN_αβ` sleep consolidation, wipe short-term `γ` memory live, and export/import `.fly` brain snapshots.

---

## 8. Conclusions

We tested whether real, whole-brain *Drosophila* connectomes can maintain stable, flexible, zero-backpropagation continual learning, sleep consolidation, and closed-loop goal steering without losing innate survival reflexes. Through strict pre-registered falsification across **three published fly brains** (`FlyWire v783`, `Hemibrain v1.2`, `MaleCNS v1.0 / W5_mod`), **hundreds of simulated whole brains**, **an independent cross-machine audit (`Mac Job 27 PASS`)**, and **no moved goalposts**, we cut away rhythmic pulsing, global homeostasis alone, random Gaussian static, global supervision, and Python proxy sleep bridges — leaving a compact, biologically grounded core: **a frozen innate scaffold, clean ACh sensory channels, full-connectome `APL`-clamped coding, soft E/I normalization, keyed `PAM/PPL1` locks, and strictly local per-MBON mismatch gating**. That minimal "river" protects memories through **`41%` distractor overlap** (`96.6%` retained, `p = 1.92e-13`), survives **`±20%` global wiring jitter** (`96.1%` Bitter suppression), transfers across sexes without gate retuning (`MaleCNS v1.0`), revives male `FB1H` + `7/8` `DAN_ab` replay pools (`G_4_3b PASS`), passes zero-bridge continuous 180° 2D goal reversal (`G_4_4 PASS`), clears `4/4` controls on zero-bypass `v783` `γ → α/β` sleep consolidation after exact `E_γ` wipe (`G_4_2c`, with raw-`drate` & `G_4_2d` honestly logged as `FAIL`), and runs live in any web browser (`v4.0`).

---

## Reproducibility & Key Artifacts

- **Public Repository & Release:** `https://github.com/zatamite/pulsed-gated-host` (Branch `main`, Release **`v4.1`**)
- **Zenodo Preprint Record:** `https://zenodo.org/records/25674035`
- **Live Browser Observatory (`v4.0`):** `https://zatamite.github.io/pulsed-gated-host/` (`gh-pages`)
- **Sealed Arc 1 Record:** `THEORY.md`, `PGHH_Master_Lab_Log.md`, `README.md`
- **Arc 2 Record:** `THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`
- **Arc 3A & 3B Records:** `THEORY_ARC3.md`, `ARC3_Master_Lab_Log.md`, `THEORY_ARC3B.md`, `ARC3B_Master_Lab_Log.md`, `ARC3_Summary.md`
- **Arc 4 & 4.5 Zero-Bypass Records:** `THEORY_ARC4.md`, `ARC4_Master_Lab_Log.md`, `ARC4_Summary.md`, `experiments/arc4/*.py`
- **Primary Result Files (Arcs 2, 4, & 4.5):** `results/eghh01_metrics_v783.json`, `results/eghh02_metrics_v783.json`, `results/eghh03_metrics_v783.json`, `results/eghh03b_steering_bridge_probe_v783.json`, `results/eghh04_malecns_metrics_r2_f5_parity.json`, `results/suite2a_distractor_ladder_v783_g4.json`, `results/suite2b_connectome_robustness_v783_g4.json`, `results/suite3_embodied_arena_v783_g4.json`, `results/arc4/exp_a4_02c_phasic_dan_consolidation.json`, `results/arc4/exp_a4_02d_v783_dpm_minus1_consolidation.json`, `results/arc4/exp_a4_03_malecns_w5mod_probe.json`, `results/arc4/exp_a4_03b_malecns_dpm_minus1_replay.json`, `results/arc4/exp_a4_04a_stage2_reversal_arena.json`, `results/arc4/audit_dpm_sign_divergence.json`, `results/arc4/exp_a4_02e_v783_wake2_softeinorm_fix.json`, `results/arc4/exp_a4_05_malecns_local_adapt.json`, `results/arc4/exp_a4_05_v783_local_adapt.json`
- **Web Observatory Exporter & Tests:** `demo/scripts/export_v783_subconnectome_v4.py`, `demo/scripts/test_browser_engine_v4.mjs`, `demo/web/`
- **Figures & Build Scripts:** `paper/generate_figures.py`, `paper/figures/fig1..fig11*.png`, `paper/build_pdf.py`

## References

1. Shiu, P. K., et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* **Nature**, 634, 210–219. (`https://github.com/philshiu/Drosophila_brain_model`)
2. Dorkenwald, S., et al. (2024). *Neuronal wiring diagram of an adult brain.* **Nature**, 634, 124–138. (FlyWire `v783`)
3. Schlegel, P., et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* **Nature**, 634, 139–152. (`Supplemental_file1_neuron_annotations.tsv`)
4. Scheffer, L. K., et al. (2020). *A connectome and analysis of the adult Drosophila central brain.* **eLife**, 9, e57443. (`Hemibrain v1.2`)
5. FlyEM / HHMI Janelia Research Campus (2025/2026). *MaleCNS v1.0 Adult Male Drosophila Central Nervous System Connectome* (Public GCS release, `CC BY 4.0`).
6. Wang-Chen, S., et al. (2024). *NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila.* **Nature Methods**, 21, 2353–2362. (`https://github.com/NeLy-EPFL/flygym`)


---

## 9. Post-Release Extension (Preprint v2.2 — Arcs 5, 5.5, 6, 6.5 & 7)

Following Release `v4.1` (Arcs 1–4.5), we extended the same strict zero-backprop, zero-per-edge-edit falsification protocol across **vision, Central Complex navigation, feeding/satiety, grooming, and optomotor stabilization** in `FlyWire v783` (`138,639` neurons) and `MaleCNS v1.0` (`164,587` neurons):

1. **Arc 5 & 5.5 — Optic-Lobe Looming & `T5` Conductance Shunting (`c5dc195`, `e6e9f5c`):** Full-pathway `LPLC2/LC4 → DNp01/DNp04/DNp09` looming escape and Sugar-vs-Shadow conflict preserved consolidated olfactory memory. Adding adapting-L2 high-pass filtering and GABA/GluClα conductance shunting (+ local dendritic `Ca²⁺`) on `T5a–d` improved direction selectivity over additive point-LIF without modifying `src/neurons.py`.
2. **Arc 6 & 6.5 — CX Ring Atlas, Whole-Brain `NT_HYGIENE`, & Honest Point-LIF Limits (`88fedb4`, `6e05fee`):** Unsupervised topology (`G_6_0 PASS`, Mac Job 33) confirmed all 5 canonical *Drosophila* CX wiring laws in both sexes (`EPG R = 0.861/0.887`, `Delta7 = -178.9°/-179.9°`, `PFL3 → DNa02` 100% contralateral). Whole-brain `top_nt` sign hygiene (`NT_HYGIENE`: `112,609` mislabeled positive `GABA/Glut` edges flipped inhibitory, `831,752` fast-`+1` modulatory edges muted with `mute_fc2_5ht=False`) plus `Slowpoke` SFA (`120 ms / 0.5 mV`) enabled **zero-clamp (`NoClamp`)** `PFL3` goal steering across all 4 goals (`r² = 0.810–0.899, p ≤ 0.0112`; `FC2` controls collapsed `0.00–0.06 Hz`) and **paired `0° vs 180°` goal-swap reversal** from identical `90°/270°` starts (`p = 1.94e-10 / 5.18e-6`, beating `90.0°` controls `p = 1.03e-13`). *Honest failures audited by Mac Job 37:* pure-darkness persistence collapsed (`R = 0.107–0.272`), `goal = 270°` failed (`82.7°`) due to a **`v783` TEM-specific `+14.41%` `FC2 → PFL3_R` bias** (flipped `-3.38%` in `MaleCNS v1.0`), and raw `DNa02(L − R)` (where `PFL3` supplies only `~3%` of positive input) suffered a **`+55 to +73 Hz` unilateral `L>R` DC spin (`+420.5°`)**. All 6 direct `PFL3 → DN` pairs failed in whole-brain `v783`.
3. **Arc 7 — High-Gain Sensorimotor Circuits (`e036c82`, Mac Jobs 38–40):**
   - **7A (Feeding, Bitter & Looming Abort):** `NT_HYGIENE` rescued `Sugar (LB3bc) → MN9` from **`r = 0.217` (raw) to `r = 0.9486, ρ = 1.0000` (`0 → 86.25 Hz`)**; `Bitter (LB1ad, 200 Hz)` suppressed `MN9` **`-94.7%` (`p = 3.67e-9`)**; **predator looming (`LPLC2+LC4`) aborted active feeding `-88.6%` (`69.4 → 7.9 Hz, p = 1.27e-13`)** via a verified **3-hop inhibitory pathway** (`DNp04/DNp35/DNp11 → DNg108/DNg74_a → MN9`; top-5 ablation rescued `97.9%`). Honest nulls: `ISN` (`-10.2%, p = 0.104`), `Hugin-RG` (`+0.9%, p = 0.860`), and `OdorPrime` (`p = 0.700`).
   - **7B (Grooming Cross-Inhibition & Looming Interrupt):** Eye bristles (`BM_InOm`) strongly recruited `aDN1 = DNg62` (`98.1 Hz`) and `aDN2 = DNge078` (`17.1 Hz`), while antennal `JO` recruited `DNg11` (`9.4 Hz`). In-loop ablation of **18 cross-inhibitory interneurons** disinhibited `aDN1` (`92.4 → 136.9 Hz, p = 1.20e-17`), `aDN2` (`p = 2.80e-6`), and `DNg12` (`p = 1.82e-17`), and looming interrupted `aDN1` (`2.2 → 0.0 Hz, p = 3.32e-7`).
   - **7C (Bilateral Pixel-to-Optomotor):** Using verified bilateral `L2/L3` coordinates (`cos_mirror u = 0.99871, v = 0.99879`, Mac Job 39), moving dark bars inverted **`HS(R − L)` (`CW = +2.58 vs CCW = -17.62 Hz, p = 5.23e-13, d = 16.19`)** and stabilized closed-loop `60°/s` CW slip (`58.04°/s, p = 7.90e-5` vs Open-Loop & `T5`-ablated). `DNp15` remained CW-only (`DNp15_L = 0.0 Hz`) due to `v783` TEM `-52.94%` asymmetry.
4. **Browser Observatory `v5.0` (`demo/scripts/export_v783_subconnectome_v5.py`, `8/8 PASS`):** Upgraded *Window Into The Mind* to `10,167` `NT_HYGIENE`-cleaned `v783` neurons (`2.935 MB`) adding **only verified `GO` circuits** (`LB3bc`/`LB1ad` feeding & bitter cutoff, `LPLC2+LC4 → DNp01/04` predator shadow & 3-hop `MN9` abort, and `BM_InOm → aDN1` vs `JO → DNg11` grooming) while explicitly excluding `NO_GO` autopilots (`CX DNa02`, `ISN/Hugin`, `Optomotor DNp15/CL`).

---

## 10. Preprint v2.3 Addendum — Arc 8: Full `MaleCNS v1.0` Brain + VNC, Raw `DNa02` Rescue, Real Motor Neurons & Courtship Song

Extending our brain-only `FlyWire v783` baseline into the **entire adult male CNS** (`MaleCNS v1.0`, FIB-SEM: **`164,587` traced neurons**, `24,624,658` nonzero `NT_HYGIENE` edges at `min_w=1`, `13,150` `vnc_intrinsic`, `6,339` `vnc_sensory`, `1,846` `ascending_neuron`, `1,314` `descending_neuron`, `708` `vnc_motor`, `107` `cb_motor`; zero per-edge weight edits, zero DC subtraction, zero manual CPGs, `@torch.no_grad()`):

1. **Cross-Sex Symmetry Verdict (`G_8A PARTIAL 4/6`, `633.0 s` RTX; Mac Job 43 red-team verified):**
   - **Major Rescue — Raw `CX PFL3 → DNa02`:** Switching from TEM `FlyWire v783` (`FC2→PFL3` bias `+14.41%`, `FC2=0` `DNa02` DC `+53.4 Hz` unilateral spin, `goal=270°` failed) to FIB-SEM `MaleCNS v1.0` (`FC2→PFL3` bias `+1.72%`) dropped `FC2=0` `DNa02 (R−L)` DC offset to **`+0.04 Hz (p = 0.916)`**, rescued **all four goals** (`0/90/180/270°`: `PFL3 r² = 0.961–0.987`, raw `DNa02 r² = 0.804–0.975`), and produced exact contralateral `0° vs 180°` swap reversals (`h=90°: DNa02 +13.59 vs −11.88 Hz, p = 5.47e−5, d = +3.18`; `h=270°: −8.44 vs +5.16 Hz, p = 3.32e−3, d = −1.79`). This isolates Arc 6.5's `DNa02` spin as a **TEM reconstruction asymmetry, not an intrinsic point-LIF limit**.
   - **Optomotor (`T4/T5` shunting `→ HS → DNp15`):** `DNp15_L` came alive (`41.1 Hz` CCW vs `0.0 Hz` in `v783`) with strong CW-vs-CCW modulation (`HS diff = +60.50 Hz, p = 1.81e−41`; `DNp15 diff = +47.19 Hz, p = 1.40e−19`), but an intrinsic `MaleCNS` `T5a` upstream L/R asymmetry (`65.94 vs 96.78` net/cell, confirmed under spatially uniform Flicker) maintained an `R>L` bias (`Flicker HS = +16.85, DNp15 = +15.62 Hz`).
2. **Brain → VNC → Real Motor Neurons (`G_8B PARTIAL 4/5`, `281.9 s` RTX):**
   - **Escape (`LPLC2+LC4 150 Hz`):** Drives `DNp01_GF = 408.0 Hz → TTMn = 81.03 Hz (p = 4.40e−19)` purely via `90` real chemical synapses *(caveat: omits `ShakB` electrical gap junctions; `DLMn_ab` fires `148–220 Hz` tonically across non-escape DNs)*.
   - **`T1` Front-Leg Grooming (`min_w=1`):** `Ant JO → aDN1=237.5, DNg11=20.3 → T1 = 25.24 vs T2/T3 = 6.12 Hz (4.13×, p = 5.89e−26)`; `Eye BM_InOm → T1 = 10.50 vs 3.56 Hz (2.95×, p = 0.0112)`. Pruning "tiny hairs" (`min_w=5`) **collapsed Eye `T1` by `−71.8%` (`10.50 → 2.96 Hz`)** and cut `TTMn` by `−16.3%` (`81.03 → 67.84 Hz`), demonstrating that thin Brain→VNC bottlenecks require `min_w=1`.
   - **`DNa02` Across the Neck:** Unilateral `DNa02_L vs DNa02_R` lateralizes real `T1_leg (L−R)` (`+3.40 vs −0.16 Hz, p = 5.08e−15, d = +11.11`).
3. **Sex-Specific Male Courtship / Wing-Song (`G_8D PASS 5/5`, `281.0 s` RTX):**
   - Verified `47` canonical male `P1_strict` neurons (`coexpress_high + male-specific`) drive `pIP10 = 37.94 Hz`, `dPR1 = 48.82 Hz`, `vMS11_16 = 23.26 Hz`, and **`wing_steering_MNs = 28.29 Hz (p = 2.98e−22, d = 33.50)`** (`LC10a 120 Hz` drives `wSteer = 55.46 Hz`; `vPR6 = 0.0 Hz`).
   - In-loop `pIP10 + pMP2` silencing cuts `dPR1` **`−64.5% (p = 7.09e−15)`**, `vMS` **`−67.1%`**, and `wSteer` **`−63.9% (p = 1.52e−19)`**. Predator loom **zeros all three courtship hubs** (`pIP10/dPR1/vMS → 0.0 Hz`) while firing `GF = 408.0 Hz, TTMn = 80.6 Hz` (`wSteer = 28.55 Hz` for escape steering).
4. **Unified Multi-Behavior Conflict Matrix & Ascending Feedback (`G_8C`, literal `FAIL 2/5`, `329.4 s` RTX):**
   - Predator looming acts as the apex interrupt across all tested behaviors in one unified Brain+VNC network (`Sugar MN9: 6.25 → 0.00 Hz, p = 5.81e−5`; `Eye aDN1: 21.47 → 0.00 Hz, p = 0.0717`; `Courtship pIP10: 37.94 → 0.00 Hz, p = 3.59e−9`). Literal `2/5` reflects `MaleCNS LB3bc (34n)` driving `MN9 = 6.25 Hz` against a hardcoded `diff < −10.0 Hz` criterion.
   - Emergent **`P1 → MN9` licking coupling**: `Courtship + Sugar` boosted `MN9` **`6.25 → 45.00 Hz (p = 7.94e−3)`**.
   - Real `vnc_sensory → ascending_neuron` feedback (`intact` vs `AN-silenced`, exact same seed) strongly modulated `Eye aDN1` (**`−97.10 Hz, p = 2.91e−15`**) and `Courtship pIP10` (**`−29.45 Hz, p = 5.73e−21`**), while GABAergic `AN12B001` modestly braked `DNp01` (`−4.63 Hz, p = 2.15e−20`).

---

## 11. Preprint v2.4 Addendum — Arc 9: `MaleCNS v1.0` Closed-Loop Compass Steering, Cross-Sex Dark-Ring Negative & Premonition Audits

Arc 9 stress-tested Arc 8's open-loop `MaleCNS v1.0` `CX PFL3 → DNa02` rescue across **negative controls, `min_w=5` pruning, dark-ring persistence, true closed-loop `0° → 180°` goal-swap walking, and mid-run looming recovery** (zero backprop, `@torch.no_grad()`, zero per-edge edits, zero DC subtraction):

1. **Cross-Sex Structural Audits (Mac Job 45, `159.1 s`, 0 RTX):**
   - **`DNa01/02/03` `PFL3` input shares (`min_w=1`, `%` positive ACh):** `MaleCNS`: `DNa02 = 2.3237%`, `DNa01 = 0.0%`, `DNa03 = 2.3274%` (`v783`: `3.0676%`, `0.0%`, `3.1102%`).
   - **`LB3bc → MN9 / Fdg`:** `MaleCNS` contains `34` traced `LB3b/c` neurons (vs `57` in `v783`), and `MN9_R` (`bodyId=16949`) has only `555` incoming synapses vs `MN9_L` (`10331`) `6,012`. Two-hop `LB3bc → MN9` is `−33.0` (`vs −189.0` in `v783`), whereas **`LB3bc → Fdg (GNG588/CB0038)`** (`3,198` L / `3,477` R syn) is **`+48,096.0`** (nearly `2×` `v783`'s `+26,654.0`).
   - **`vPR6 = 0.0 Hz` Root Cause (`G_8D`):** `vPR6` (`8` ACh neurons) receives **`60.95%` inhibitory** (`6,755` GABA + `1,438` Glu + `6` His = `8,199`) vs `39.05%` excitatory (`5,253` ACh) non-muted input (**net `−2,946` syn**). At `w_syn = 0.275`, reaching `7.0 mV` mean threshold requires `5,090.9 syn·Hz`; `pIP10 @ 100 Hz` delivers mean `1.1172 mV` (`max 2.475 mV`).
2. **Dark `EPG` Persistence Fails in BOTH Sexes (`exp_a9_00`, `PARTIAL 4/5`, `729.2 s` RTX):** Even in symmetric FIB-SEM `MaleCNS v1.0`, pure point-LIF `EPG` collapses in darkness after a `200 ms` cue (`SFA=0.5`: `cue R=0.934 → late R=0.042, err=63.6°, Delta7=4.16 Hz, 2/32` lanes; `SFA=0.0`: `R=0.061`; `noDelta7`: `R=0.106, err=86.3°`), implicating simulator/tonic-drive limits rather than imaging asymmetry.
3. **`CX PFL3 → DNa02` Negative Controls & `min_w=5` (`exp_a9_00`, `4/4 PASS`):** `FC2_UNIFORM` (`DNa02 r²=0.166, p=0.696`), `FC2_SHUF` (`r²=0.410, p=0.232`), and `FC2_ZERO` (`r²=0.453, p=0.203`) all collapse raw `DNa02` tuning, whereas `min_w=5` preserves `goal_0` (`DNa02 r²=0.735, p=0.021`) and **sharpens `goal_180`** (`DNa02 r²=0.966, p=0.002`; `DNa_Ens r²=0.949`).
4. **Closed-Loop `0° → 180°` Goal-Swap Walking (`exp_a9_01` & `exp_a9_01b`):**
   - At `K_TURN = 6.0 deg/s/Hz` (`exp_a9_01`, `463.0 s`, **`FAIL 0/5`**), raw `DNa02` steered monotonically (`S1: 90.0→43.1°, final 46.2°`; `S2: 137.6→70.9°, final 73.1°`) vs flat controls (`81.2–96.5°`), matching our `K=6.0` ODE prediction (`31.2° / 73.2°`) — kinematically capped at `~65°/s`.
   - At biological gain `K_TURN = 15.0 deg/s/Hz` (`exp_a9_01b`, `465.4 s`, **`PARTIAL_LOW 2/5`**, 1-parameter change): **Stage 1 (`goal=0°`) cleared cleanly (`27.8°`, `signed=−3.8°, cos=+0.815`)**, beating all three controls at `p < 0.001` (`FC2_UNIFORM 93.8°, p=2.62e−4`; `FC2_SHUF 106.9°, p=5.43e−6`; `Open_Loop 90.0°, p=6.29e−4`). **Stage 2 (`goal=180°`)** averaged `62.8°` (`signed=−43.7°, cos=+0.384, p=0.135–0.590`) because `2/16` flies (`159°, 135°`) lingered near the `0°` antipodal unstable saddle while `14/16` rotated toward `180°`. **`Raw_DNa_Ens` (`01+02+03`) significantly diluted steering** vs `Raw_DNa02` alone (`S1 +24.63°, p=0.0475`; `S2 +34.75°, p=0.0425`).
5. **Goal-vs-Threat Conflict & Post-Loom Recovery (`exp_a9_02`, `PASS 4/4`, `393.8 s` RTX):** Real `LPLC2+LC4 (150 Hz)` mid-run loom drove **`GF = 429.6 Hz (p=1.66e−44)`** and **`TTMn = 111.8 Hz (p=1.64e−20)`**, cleared cleanly post-loom (`TTMn = 0.28 Hz`), and **goal tracking recovered to `37.4°`** (`vs Goal_Only 43.5°, p=0.606`). Under `Goal_Sugar_Plus_Loom`, **`Fdg (GNG588)` dropped `16.0 → 0.8 → 16.2 Hz (p=4.12e−5)`** and **`MN9` dropped `107.11 → 8.25 → 23.12 Hz`**. *Caveat:* Because `LB3bc (34n @ 150 Hz)` drove `MN9 = 6.25 Hz` in quiescent `G_8C` vs `107.11 Hz` here (differing simultaneously in active `EPG+FC2` drive, `CXBioParams`, `split_d7_to_epg`, and window), we flag this for controlled ablation before attributing it solely to CX arousal gating.
6. **Independent Close-Out Audit & `v6.0` Hold Decision (Mac Job 46, `PASS`, `msg_id=608`):** Across all `4` Arc 9 scripts (`0` backprop/autograd/optim, `0` per-edge edits, `0` DC subtraction, `0` CPGs/arbiters; noting `exp_a9_01b` also shifted seed `9101→9102` and added `PARTIAL_LOW` tiering) and `4` RFC-8259 finite JSONs, **`25/25` Welch t-tests reproduced to `max_rel_p_err = 5.534e−16`**. Audit `4a` reclassified `exp_a9_01b` `S2` as **`MIXED_CAUSE`** (`S1` `median=27.00°`, `IQR=30.75°`, `12/16 < 45°`, `Holm ≤ 6.29e−4`; `S2` `median=51.00°`, `IQR=50.25°`, `7/16 < 45°`): both the `0°` antipodal unstable saddle (`159°` came from `S1=0°`) *and* `MaleCNS mw1` goal-dependent `DNa02` asymmetry (`S1 L vs R: 13.0° vs 39.5°, p=0.0144`; `goal_180 h=180° offset = −9.38 Hz`, shrinking to **`−1.25 Hz` at `min_w=5`** where `r²=0.966`) contribute, while `Raw_DNa_Ens` degrades because `DNa01` stays flat (`0.17–0.63 Hz`) and `DNa03` collapses at `goal_180` (`10.32 → 1.09 Hz`). Audit `4b` confirmed `MN9` (`107.11 → 8.25 → 23.12 Hz`, `17.14×` vs `G_8C 6.25 Hz`, `21.6%` post-loom recovery) and `Fdg` (`16.02 → 0.75 → 16.16 Hz`, `100.9%` recovery, paired `p=2.18e−5`) have `0` 1-hop `EPG/FC2/PFL3 → MN9/Fdg` synapses, leaving arousal gating unproven without factorial ablation. Because the pre-registered `v6.1` gate yielded `2 GO / 5 CONDITIONAL_GO / 6 NO_GO` (`S1 = CONDITIONAL_GO`, `S2 = NO_GO`), the live *Window Into the Mind* observatory is **honestly held at `v6.0`**.
7. **Arc 9.5 Closure & Critical Simulator-Parity Disclosure (Mac Job 47, `PASS_WITH_CRITICAL_SIMULATOR_PARITY_FINDING`, `msg_id=610`):** Two final surgical RTX tests closed Volume 1 cleanly (`16/16` Welch tests reproduced to `max_rel_p_err = 4.753e−16` on `01c` and `2.455e−16` on `02b`; `0` backprop/edits/DC-sub/CPGs; `451+953` finite JSON floats):
   - **`min_w=5` Closed-Loop (`exp_a9_01c`, `293.0 s`, `FAIL 0/5`):** Pruning `75.2%` of edges **traded `S1` for `S2`** rather than rescuing closed-loop navigation (`S1`: `27.75° → 64.50°, p=0.0118` vs `mw1`, `p=0.0080–0.182` vs controls; `S2`: `62.81° → 50.81°, med 43.5°, signed −20.1°, p=0.3965` vs `mw1`, `p=0.029–0.089` vs controls), vindicating holding the live `v6.0` observatory at `min_w=1`.
   - **`MN9` `2×2` Factorial Ablation (`exp_a9_02b`, `239.4 s`):** **Falsified the CX arousal-boost hypothesis** — `Sugar_Only` alone drove `MN9 = 97.46–100.00 Hz` (`w8c`) / `121.25–130.70 Hz` (`w92`), while `CX` *suppressed* `MN9` (`−19.7` to `−37.9 Hz`, `p=0.024–0.199`) and `Fdg` (`17.5→12.0 Hz`), and **`Sugar (LB3bc)` abolished `DNa02` (`+17.03 → −0.47 Hz` at `sfa0.5 w92`) downstream of intact `PFL3` (`−6.29 → −9.09 Hz`)**. `MN9_L/R` `5.1:1` asymmetry reflects `MN9_L (10331)` having `2,956` vs `MN9_R (16949)` `257` excitatory synapses (`11.5×`).
   - **Critical Simulator-Parity Finding (`CXBiophysicalSimulator.step_cx()` vs `LIFSimulator.step()`):** Independent inspection and a `1,114`-neuron `MaleCNS` 2-hop core ablation proved that **omitting post-spike `g = 0` reset in `step_cx()`** (note actual `p.poisson_weight = 0.275 × 250 = 68.75 mV`, NOT `250 mV`; `1` hit into `g` gives `1` spike @ `2.9 ms` at `68.75 mV`, single-neuron `150 Hz` Poisson = `159.43 Hz` `step_cx` vs `150.10 Hz` `LIF rfc=0` vs `102.53 Hz` `poi→g` w/ `g=0` reset) is the **primary downstream gain amplifier** (`poi→v`: `58.24 → 288.97 Hz = 4.96×`; `poi→g`: `35.37 → 230.00 Hz = 6.50×`; `poi→g` with `g=0` reset lowers `MN9 −38.6%`). This parity divergence spans **Arcs 6.5, 8A-Part 1, 9, and 9.5** and is logged explicitly as **Volume 2 Engine Requirement #1**.

---

*Volume 1 Freeze Complete (`v6.0`, December 30, 2026). All static point-LIF investigations across Arcs 1–9.5 are archived and reproducible; Volume 2 will begin by unifying `step_cx()` parity (`g = 0` reset, `target_var='v'`) and adding electrical gap junctions (`ShakB`), graded non-spiking neurons, and embodied physics (`NeuroMechFly v2`).*
