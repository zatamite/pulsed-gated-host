# Putting the River in the Riverbed — Volumes 3 & 4
## Zero-Shortcut Embodied Control, Graded ON/OFF Vision, Cross-Sex Scaling, Larval Compartment Plasticity, and Slow-NMDA Pitch-Dark Compass Persistence Across Three Real *Drosophila* EM Connectomes

**Repository:** `https://github.com/zatamite/pulsed-gated-host` (Release `v10.2`)  
**Live Browser Observatory & Dual-Fly Gym:** `https://zatamite.github.io/pulsed-gated-host/`  
**Volume 1 Zenodo Record:** `https://zenodo.org/records/25674035`  
**Date:** January 2027 · **Compute:** Local RTX 5070 Ti (12 GB) + Colab A100-SXM4-80GB Atlas · **Verification:** 5-Gate Local Red-Team Audit (`OVERALL_PASS = True`)

---

## Abstract

We report the completion and full red-team falsification audit of **Volumes 3 and 4 (`V3.0–V4.12`)** of *pulsed-gated-host*, extending our zero-backpropagation, zero-shortcut whole-connectome spiking simulation platform across **three published electron-microscopy (EM) *Drosophila* connectomes**: Adult Female **FlyWire `v783`** (`138,639` neurons), Adult Male **`MaleCNS v1.0`** (`144,743–164,587` traced neurons including the ventral nerve cord), and L1 Larva **`Winding et al. (2023)`** (`2,956` neurons, `110,140` deduplicated edges). All simulations execute strictly under `@torch.no_grad()` with zero backpropagation, zero per-edge weight tuning (outside explicit biological 3-factor `KC → MBON` STDP plasticity experiments), and zero thorax force shortcuts.

Key validated milestones include: (1) **Volume 3 zero-shortcut MuJoCo `4.2.0` closed-loop walking** (`dx = +2.37 ± 1.19 mm / 1.5 s`, `upright = 0.973`, beating open-loop proprioception `p = 0.0071` and no-DN `p = 2.60e-7`) and **upright `T1L` eye-grooming** (`prox_max = 0.516`, `upright = 1.000`, `p = 1.11e-23`); (2) **`vPR6` courtship song and `10–20 ms` predator-loom abort** (`4/4 PASS`); (3) **ON-pathway `T4a/T4b` Flicker Gate cracked** via real `Mi4` (GABA) and `Mi9` (GluCl) medulla inhibition (`T4a DSI = +0.975`, `T4b DSI = +1.000`, `p = 1.20e-24`); (4) **Compartment-annotated L1 larval Mushroom Body 3-factor STDP** (`5/5 PASS`, zero wash drift, reversal `-45.01 Hz`, `p = 2.24e-18`); (5) **Cross-Sex Rosetta Stone** separating a conserved survival scaffold (`cos = 0.814`) from dimorphic social circuits (`cos = 0.446`, Procrustes residual `0.754`); and (6) **Intact-brain pitch-dark `EPG` compass persistence** (`V4.11b PASS` at `1,200 ms`: `R = 0.807` vs `NoCue 0.177`, `err = 22.14°`, `pers = 22/32`, `p = 3.35e-18`; `2,000 ms` confirm: `R = 0.784`, `err = 31.70°`, `pers = 17/32`, `p = 7.38e-15`; zero `Delta7` silencing), backed by causal ablations proving slow NMDA decay (`150 ms`) and postsynaptic spike-preservation are required. We equally document decisive **honest failures (`NO_GO` / `PARTIAL`)**: `PEN_a` L/R dark turn tracking (`V4.11c NO_GO`: `+14.8°, p = 0.204` due to real `±6°` offset vs 4 discrete basin walls), and 3D MuJoCo optomotor yaw (`V4.8a` & `V4.12 PARTIAL`: `up = 1.000` and `DNa02 = +13.25 Hz, p = 5.52e-5`, masked by chaotic rigid-contact variance `sd_diff = 52.3°`).

---

## 1. Anti-Cheating Charter & Three-Connectome Scope

Every script across Volumes 3 and 4 adheres to a machine-enforced charter audited by `v4/experiments/audit_v4_00_full_v4_redteam.py`:

- **Strictly `@torch.no_grad()`:** Zero `.backward()`, `autograd`, `torch.optim`, `nn.Parameter`, or `xfrc_applied` physics shortcuts anywhere in `v4/`.
- **Zero Per-Edge Weight Editing:** Homeostatic scaling uses exclusively uniform per-postsynaptic-cell or per-receptor-class row multipliers clipped to bounded physiological ranges (`[0.5, 2.0]` for CX, `[0.3, 10.0]` for `α_Rin` motor scaling).
- **Exact Default Engine Parity:** All three Volume 4 simulators (`v4_brake_sim`, `v4_graded_sim`, `v4_mb_coba_sim`) pass `0`-mismatch spike-for-spike parity against their frozen Volume 2/3 references (`1,003`, `320`, and `13,350` spikes respectively over `200` steps).
- **Frozen Archive Immutability:** `git diff --name-only a74abd0 -- src experiments results v2 v3 paper` evaluates to `[]`.

| Connectome | Developmental Stage / Sex | Neurons | Key Role in Volumes 3–4 | NT Prediction Status |
|---|---|---:|---|---|
| **Winding et al. (2023)** | L1 Larva (mixed) | `2,956` | Sparse `KC`, compartment-annotated MB STDP (`5/5 PASS`), maturation morph | Class-signed (explicit caveat; vs all-exc control) |
| **FlyWire `v783`** | Adult Female (TEM) | `138,639` | `SAG→pC1a→vpoDN`, `pC1d/e→aIPg`, Cross-Sex Rosetta Stone, Live Gym ♀ | Published EM `top_nt` predictions (`NT_HYGIENE`) |
| **`MaleCNS v1.0`** | Adult Male Brain+VNC (FIB-SEM) | `144,743–164,587` | Embodied MuJoCo, `ON/OFF` vision, `vPR6` song, MB reversal, Dark NMDA Compass, Live Gym ♂ | Published EM `top_nt` predictions (`NT_HYGIENE`) |

---

## 2. Volume 3 Summary — Zero-Shortcut Embodied MuJoCo `4.2.0` (`V3.0–V3.3`)

Volume 3 coupled the full `164,587`-neuron `MaleCNS v1.0` conductance-based (`COBA`) simulator with a 2-compartment active-AP Giant Fiber (`GF`), KCL-exact symmetric `ShakB` gap junctions, `Slowpoke K_Ca` spike-frequency adaptation, and an articulated splayed-leg `NeuroMechFly v2` body inside MuJoCo `4.2.0` with **zero force cheats**.

- **Directional `SNpp` Forward Walking (`exp_v3_16`):** Uniform Turrigiano `R_in` scaling (`α = 0.85`) plus Henneman `top2` pool readout and directional `CO/HP` leg proprioception yielded **`dx = +2.37 ± 1.19 mm / 1.5 s` (`1.30 mm/s`, `upright = 0.973`, `9.0` tripod cycles)**, significantly outperforming open-loop proprioception (`+1.35 mm, p = 0.0071`), no-DN drive (`−0.15 mm, p = 2.60e-7`), and `AN+SA`-silenced control (`+0.44 mm, p = 8.06e-6`). Removing `R_in` homeostasis (`α = 0.00`) caused immediate flipping.
- **Upright `T1L` Eye Grooming (`exp_v3_08b`):** Dust-driven `BM_InOm → aDN` (`138.7 Hz`) lifted `T1L` to **`t1l_prox_max = 0.516 ± 0.043` (`upright = 1.000`, `roll_max = 15.5°`)** vs no-dust control `0.083 ± 0.036` (`p = 1.11e-23`).
- **Counterbalanced `CX` Goal Swap (`exp_v3_12`, `PARTIAL 2/4`):** `S1 = 24.2°`, `S2 = 22.3°`, reducing DC bias `31.7×` down to `+1.81 Hz`.
- **Smart Capability Matrix (`v3_smart_capability_matrix.json`):** Steady-state `V_inf_hi` / `E/I` ratios separated `GO` vs `FAIL` circuits with **`AUROC = 0.767 (p = 0.0130)`**.

![Volume 3 Embodied Walking and Grooming](figures/fig1_vol3_embodied_walk_groom.png)
*Figure 1. Volume 3 zero-shortcut embodied MuJoCo `4.2.0` + `MaleCNS v1.0 COBA` controls. (A) Directional `SNpp` intact walking (`exp_v3_16`) outperforms open-loop proprioception, `AN+SA`-silenced, no-DN, and raw `α_Rin = 0` controls. (B) Upright `T1L` eye-grooming (`exp_v3_08b`) achieves `upright = 1.000` with `6.2×` higher eye-proximity than no-dust control.*

---

## 3. Volume 4 Breakthroughs: Courtship `vPR6` & ON-Pathway `T4a/T4b` Flicker Gate

### 3.1 `vPR6` Courtship Song & `10–20 ms` Predator-Loom Abort (`V4.1`, `exp_v4_05`)
Using publishable `A100` (`n_reps = 8`) descending-neuron atlas rankings (`DNge035`, `DNpe050`), paired stimulation super-linearly woke male courtship command `vPR6` (**`15.65 ± 4.53 Hz`** vs baseline `0.00 Hz`, `p = 6.12e-10, d = +4.89`; vs additive sum `+6.63 Hz, p = 3.08e-5`). Injecting overhead looming mid-song aborted `vPR6` completely: **`LPLC2` dropped `vPR6` `-98.6%` (`15.70 → 0.22 Hz`, latency `10.0 ms`, `p = 9.70e-9`)** and **`LC4` dropped `vPR6` `-99.3%` (`16.91 → 0.12 Hz`, latency `20.0 ms`, `p = 9.11e-9`)**, clearing `4/4` gates.

### 3.2 Cracking the ON-Pathway `T4a/T4b` Flicker Gate (`V4.2–V4.5d`, `exp_v4_16`)
Sub-resting sigmoid graded release in `V4GradedBiophysicalSimulator` revived previously silent `ON` `T4a/T4b` neurons (`V4.2b`: `T4a DSI = +0.443`, `T4b DSI = +0.704`), and asymmetric `Mi1` (`30 ms`) vs `Tm3` (`3 ms`) delay lines halved the flicker gap (`21% → 9.8%`). Adding real `MaleCNS` medulla inhibitors **`Mi4` (`1,772n`, GABA)** and **`Mi9` (`1,775n`, GluCl driven by `L3`)** crushed non-directional flicker completely: **`T4a_R = 0.24 / 0.00 / F0.01 Hz (DSI = +0.975, vs Flicker p = 1.20e-24, d = +47.00)`** and **`T4b_R = 0.00 / 0.10 / F0.00 Hz (DSI = +1.000, vs Flicker p = 1.40e-32)`** (`max_pop = 8.10 Hz`). As an honest tradeoff, `Mi9` (`g = 200`) lowered `OFF` `T5a` to `+0.252`, whereas `plus_Mi4_C3_strong_t4g10` kept full `T5a = +0.816 / T5b = +0.827` while narrowing the `T4a` flicker gap to `2.4%`.

![vPR6 Dynamic Loom Abort and ON T4a Flicker Gate](figures/fig2_vpr6_and_on_t4_flicker.png)
*Figure 2. (A) `vPR6` courtship firing drops `98.6%` (`10 ms`) under `LPLC2` loom and `99.3%` (`20 ms`) under `LC4` loom (`exp_v4_05`). (B) Direction Selectivity Index (DSI) across `ON` `T4a/T4b` and `OFF` `T5a` showing `Mi4 + Mi9` GluCl inhibition cracking the `T4a` flicker gate (`exp_v4_16`).*

---

## 4. Associative Plasticity: Adult `MaleCNS` & L1 Larval Compartment STDP

- **Adult `MaleCNS` MB Reversal & `Fdg`/`GNG` Taste Gate (`V4.4a`, `V4.5a`, `V4.8b`):** Baseline-subtracted `SplitPEGate` eliminated wash drift verbatim (`dw_rel` unchanged across `1,200 ms` neutral wash). `keyed_phasic_dan` passed **post-wash retention** (`V4.4a`: `+1.204 Hz` vs frozen `p = 0.0201`) and **cue reversal vs both controls** (`V4.5a`: `+1.54 Hz`, vs frozen `p = 4.06e-3, d = +1.74`, vs shuffled `p = 0.0219, d = +1.29`). Pure-CPU/RTX tracing (`exp_v4_19`) showed why natural `LB3bc_sugar_250` alone failed to wake `PAM_sub` (`0.00 Hz`): **high sugar (`400 Hz → 29.46 Hz`), `Fdg` feeding command (`+150 Hz → 29.58 Hz`), and top 2-hop `GNG` bridges (`GNG322/289/664/321 → 119.26 Hz`)** unlock the reward pathway cleanly while `LB1ad_bitter_250` selectively drives `PPL1` (`109.89 Hz`).
- **Winding et al. (2023) L1 Larval Compartment MB STDP (`V4.10b`, `exp_v4_22b`, `5/5 PASS`):** Mapping the exact published larval MB compartments (`24` approach MBONs, `14` avoidance MBONs, `2,583` real `KC → MBON` edges) at calibrated sparse-KC operating point `w_syn = 0.48 mV`, `orn_hz = 260 Hz` (`14.8%` active `KC`, `pop = 3.04 Hz`) cleared **every** plasticity gate: **Acquisition `+22.86 Hz`** (vs frozen `p = 1.38e-16, d = +8.52`, vs shuffled `p = 1.62e-18`), **Post-Wash Retention `+20.23 Hz`** (`ZERO_WASH_DRIFT = True`, `p = 1.66e-17, d = +7.95`), **Cue Reversal `-45.01 Hz`** (`p = 2.24e-18, d = +13.79`), and **Odor C drift `-0.316 Hz`**.

![Winding 2023 Larval MB Compartment STDP](figures/fig3_larva_mb_stdp.png)
*Figure 3. Real `Winding et al. (2023)` L1 larval compartment-annotated Mushroom Body 3-factor STDP (`exp_v4_22b`, `2,583` plastic edges). All `5/5` preregistered gates pass against both frozen and compartment-shuffled controls with zero wash drift.*

---

## 5. Cross-Sex Rosetta Stone & Isola Functional Experts Atlas (`V4.9`)

- **A100 `533`-Node + `30×30` Atlas (`exp_v4_00_h100_*`, `3,071.3 s`):** Cross-GPU reproducibility vs RTX 5070 Ti reached `r = +0.9451` to `+1.0000` across all 10 behavioral readouts (`vPR6 r = +1.0000`, `GF r = +0.9995`, `walk_stance_hz r = +0.9961`).
- **Isola Functional Experts (`exp_v4_20`):** `348/533` nodes are significantly active (`p < 0.01`), compressing into low effective rank **`k_eff = 4.41 / 12`** (`5` PCs capture `82.2%` of behavioral variance). Top synergy: `LPLC2 + GF` (`z = +14.09`); top conflict: `LPLC2 + LB3bc_sugar` (`z = -5.84`).
- **Cross-Sex Rosetta Stone (`exp_v4_21`, `72` brains per sex):** Comparing Adult Female `FlyWire v783` vs Adult Male `MaleCNS v1.0` across identical sensory panels cleanly separates a **shared survival scaffold (`mean cos = 0.814`: `LPLC2 = 0.921`, `conflict_LPLC2_LC10a = 0.814`, `BM_InOm = 0.707`)** from **sexually dimorphic circuits (`mean cos = 0.446`: `SAG_120 = 0.026` [`F_pC1 = 52.4 / M_pC1 = 0.0`], `JO_B_150 = 0.330`, `LC10a_150 = 0.635` [`F_pC1 = 0.0 / M_pC1 = 18.5`])**, with orthogonal Procrustes residual **`0.754`**.

![Cross-Sex Rosetta Stone and Isola Functional Experts](figures/fig4_rosetta_stone_and_experts.png)
*Figure 4. (A) Per-condition cosine similarity between adult female (`FlyWire v783`) and male (`MaleCNS v1.0`) connectome responses (`exp_v4_21`). (B) Scree and cumulative variance curves of the A100 `533`-node functional experts atlas (`exp_v4_20`), showing low effective dimensionality `k_eff = 4.41 / 12`.*

---

## 6. Intact-Brain Pitch-Dark `EPG` Compass & Discrete-Basin Limit (`V4.11–V4.11c`)

Earlier attempts (`V4.2–V4.5c`) placed slow synapses exclusively on `PEN_a → EPG` and inadvertently reset postsynaptic `g_slow = 0` on every somatic spike. In `V4.11` (`exp_v4_23`), we fixed two bugs (`zero_refractory_on_active = False` restoring the `2.2 ms` `EPG` refractory period; exact charge-matched `tau_syn / tau_slow` conductance scaling) and added opt-in `preserve_g_slow_on_spike = True` (preserving `0`-mismatch default parity), driving `12/32` persistence (`R = 0.378, err = 65.1°, p = 2.39e-4`).

In **`V4.11b` (`exp_v4_23b`)**, separating `EPG` postsynaptic receptor pools (`e2e`: `EPG→EPG`, `pp2e`: `(PEG+PEN_a)→EPG`, `inh2e`: `ER+D7+GLNO→EPG`, flattening `ER/cell` from `-3,416..-2,442` to `-2,675..-2,616`, clamp `[0.5, 2.0]`) and removing excessive extra graded `Delta7` sigmoid inhibition (`d7_gain = 0.0`, spiking-only `Delta7`, `silence_idx = None`) achieved **full intact-brain persistence**:

- **`1,200 ms` (`700–1,200 ms` dark window):** **`R_late = 0.807` vs `NoCue 0.177 (p = 3.35e-18)`, `err = 22.14°`, `pers = 22/32`, `EPG = 16.8 Hz`, `pop = 1.04 Hz` (`PASS`, `6/8` wedges `≥ 2/4`).**
- **`2,000 ms` Long-Hold (`1,500–2,000 ms` dark window):** **`R_late = 0.784` vs `NoCue 0.184 (p = 7.38e-15)`, `err = 31.70°`, `pers = 17/32`, `EPG = 17.9 Hz`, `pop = 0.98 Hz` (`PASS`).**
- **3 Causal Ablations:** `abl_spike_resets_gslow` collapsed to **`0/32` (`R = 0.117, err = 90.22°`)**; `abl_fast_synapses_only (5 ms)` blew up to `115.9 Hz` and collapsed to **`5/32` (`err = 63.35°`)**; `abl_no_inh_homeostasis` stayed **`22/32` (`R = 0.782, err = 30.63°`)** — showing honestly that `inh2e` lowered mean error by `8.5°` and rescued `90°` (`0/4 → 3/4`) at the cost of `270°` (`4/4 → 2/4`), while splitting `e2e/pp2e` and removing graded `Delta7` over-inhibition produced the primary jump (`12/32 → 22/32`).
- **Real Anatomy Limit (`V4.11c`, `exp_v4_24`, `NO_GO`):** At `2,000 ms`, sharp bumps (`R = 0.90–0.93`) on intermediate headings drift `40.7°–43.6°` into **4 dominant discrete basins (`0° / 90° / 180° / 315°`)**. Driving push-pull `PEN_a_L` vs `PEN_a_R` (`8.0 mV`, achieving a `7×` firing split `28.6 vs 4.0 Hz`) sharpened the bump (`R_post = 0.868–0.880`) without sweeping it (`P − N = +14.8°, p = 0.204`); a balanced random `5L+5R` split shifted `-43.6° (p = 0.0147)`. Direct CPU measurement explains why: `MaleCNS` `EPG → PEN_a → EPG` carries only a **`+5.77° / −6.23°`** 2-hop offset, far below the `45°` wedge spacing and pinned by `150 ms` `e2e` NMDA basin walls.

![Intact-Brain Pitch-Dark EPG Compass](figures/fig5_dark_compass_nmda.png)
*Figure 5. (A) Pitch-dark NMDA compass persistence and causal ablations (`exp_v4_23b`, intact brain, zero `Delta7` silencing). (B) Per-wedge breakdown at `1,200 ms` and `2,000 ms`, showing sharp persistent basins at `0°`, `90°`, `180°`, and `315°`.*

---

## 7. CRN Paired-Seed 3D Optomotor Yaw (`V4.8a` & `V4.12`, `PARTIAL` Closeout)

Using bit-exact common-random-numbers (CRN) pairing (`init_pose_max_diff = 0.000e+00`, identical CUDA RNG across `[Bright_CW, Bright_CCW, Static_Grey]`):

- **`V4.8a` (`exp_v4_18`, `ALPHA_RIN = 0.85, n = 32` paired):** Neural cascade rock-solid (`HS +110.85 Hz p = 2.72e-62`, `DNp15 +66.03 Hz p = 1.26e-41`, `DNa02 +11.00 Hz p = 5.42e-8`), `up = 0.973–1.000`, yet 3D yaw stayed `+9.40° ± 51.14° (p = 0.307)`.
- **`V4.12` (`exp_v4_25`, `ALPHA_RIN = 1.0, n = 16` paired):** A CPU 2-hop audit refuted `DNge037` symmetry (`−20.7%` L>R); the most balanced walking DNs `DNp45 (+4.6%)` and `DNp06 (−0.6%)` spun left (`Grey = −101.11°, CW−CCW = +21.34° ± 115.16°, p = 0.470`), while `low_trio_rin1.0` (`oDN1=100, BDN2=70, DNg16=80`) reached **`up = 1.000` across all 48 flies**, `dx = +1.30–1.78 mm`, and **`DNa02_RL = +13.25 Hz (p = 5.52e-5)`**, yet yaw remained `−12.76° ± 52.34° (p = 0.345)`. In both runs, **`sd_diff` (`51–52°`) exceeds individual SD (`33–38°`)**, demonstrating that chaotic MuJoCo foot-ground contact divergence masks the genuine `+11–13 Hz` `DNa02` steering signal.

![CRN Paired-Seed Embodied 3D Optomotor Yaw](figures/fig6_crn_optomotor_yaw.png)
*Figure 6. (A) Unbroken neural steering cascade (`HS → DNp15 → DNa02`, all `p < 1e-4`). (B) Paired 3D MuJoCo yaw `CW − CCW` differences with `±SD_diff` error bars showing contact-noise dominance even at `up = 1.000`.*

---

## 8. Complete Honest Milestone Ledger (`V3.0–V4.12`)

| Milestone | Experiment | Headline Outcome | Verdict |
|---|---|---|---|
| `V3.2b` Walk | `exp_v3_16` | `dx=+2.37 mm, up=0.973`, beats open-loop `p=0.0071` & no-DN `p=2.60e-7` | **`GO`** |
| `V3.2b` Groom | `exp_v3_08b` | `T1L prox_max=0.516, up=1.000, p=1.11e-23` vs no-dust | **`GO`** |
| `V3.2c` CX Swap | `exp_v3_12` | `S1=24.2°, S2=22.3°, bias=+1.81 Hz` (`31.7×` reduction) | **`PARTIAL`** |
| `V4.1` `vPR6` | `exp_v4_05` | Song `+15.65 Hz`, `LPLC2` `10 ms` / `LC4` `20 ms` abort | **`PASS (4/4)`** |
| `V4.5a` Adult MB | `exp_v4_12` | Zero wash drift; Cue reversal `+1.54 Hz` vs both ctrls (`p≤0.022`) | **`PARTIAL`** |
| `V4.5d` `ON` `T4` | `exp_v4_16` | `Mi4+Mi9`: `T4a DSI=+0.975, T4b=+1.000, p=1.20e-24` | **`PARTIAL`** |
| `V4.8b` Taste Gate | `exp_v4_19` | `Fdg +150 Hz → PAM_sub=29.58 Hz`; `GNG` bridges `→ 119.26 Hz` | **`PASS`** |
| `V4.9a` Experts | `exp_v4_20` | `348/533` active, `k_eff=4.41/12` | **`PASS`** |
| `V4.9b` Rosetta | `exp_v4_21` | Survival `cos=0.814` vs dimorphic `0.446`, Procrustes `0.754` | **`PASS`** |
| `V4.10b` Larva MB | `exp_v4_22b` | `2,583` edges: Acq `+22.86`, Ret `+20.23`, Rev `-45.01 Hz` | **`PASS (5/5)`** |
| `V4.11b` Dark EPG | `exp_v4_23b` | `1.2s: 22/32 (22.1°), p=3.35e-18`; `2.0s: 17/32 (31.7°), p=7.38e-15` | **`PASS`** |
| `V4.11c` `PEN_a` | `exp_v4_24` | `28.6 vs 4.0 Hz` split; `+14.8°, p=0.204` (`±6°` vs 4 basins) | **`NO_GO`** |
| `V4.12` 3D Yaw | `exp_v4_25` | `up=1.000, DNa02=+13.25 Hz (p=5.52e-5)`; yaw `-12.76° (p=0.345)` | **`PARTIAL`** |
| `V4.6` Red-Team | `audit_v4_00` | `47/47` AST, `39/39` JSON, `126/126` stats `0.0` err, `0` parity mm, `changed=[]` | **`OVERALL_PASS`** |

---

## 9. Interactive Living Browser Observatory (`v10.2`)

All findings ship as zero-backend WebGL/WebWorker experiences at **`https://zatamite.github.io/pulsed-gated-host/`**:

- **Living Dual-Fly Gym (`index.html` / `gym.html`):** Real-time dual EM sub-connectomes (`MaleCNS` `1,767n` + `FlyWire v783` `1,647n`), `Egg → L1/L2/L3 Larva → Puparium → Golden wᵃ Firstborn Adult` lifecycle, clickable **Winding 2023** larval brain morph window, zoomable two-photon MB **Synapse Microscope**, Day/Pitch-Dark toggle, live 8-wedge **`EPG` 4-Basin NMDA Compass**, and non-mating female territorial fencing (`pC1d/e → aIPg`).
- **Scholarship Lab (`scholarship.html`):** Best-first interactive **"Evolution of Reality"** tuning timeline (`V4.11b Latest ★` back to `V1 Shiu LIF`).
- **Fly World (`world.html`):** Click-on-world sandbox prototype evolving toward Volume 5 native multi-fly simulation.

---

## References

1. Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain (*FlyWire v783*). *Nature*.
2. Shiu, P. K. et al. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*.
3. Winding, M. et al. (2023). The connectome of an insect brain (*Drosophila* L1 larva). *Science*.
4. Janelia FlyEM `MaleCNS v1.0` Connectome Release (brain + ventral nerve cord).
5. Seelig, J. D., & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. *Nature*.
6. Crickmore, M. A., & Vosshall, L. B. (2013). Opposing dopaminergic and octopaminergic pathways regulate copulation persistence. *Cell*.
