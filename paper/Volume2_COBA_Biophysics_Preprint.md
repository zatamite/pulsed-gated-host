# Putting the River in the Riverbed — Volume 2: Conductance-Based Biophysics (`COBA`), KCL-Exact `ShakB` Gap Junctions, Graded Lamina Vision, and Whole-CNS Ascending Gain Control

**Author:** Zatamite *(Independent Computational Neuroscience Research — replace with legal name / ORCID prior to Zenodo deposit if desired)*  
**Date:** December 30, 2026  
**Version:** Preprint v3.0 — **Volume 2 Companion Manuscript** *(Volume 1 `v2.5` / Release `v6.0` frozen verbatim)*  
**License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)  
**Code, Data & Audits:** `https://github.com/zatamite/pulsed-gated-host` (Release `v7.0`)  
**Live Browser Observatory (`v7.0`, 3-Tab):** `https://zatamite.github.io/pulsed-gated-host/coba.html`  
**Independent Audits:** Mac M4 (`--model pro`) Jobs 48–54 (`v2/results/audit_v2_job*.json`)  
**Keywords:** *Drosophila melanogaster*, `MaleCNS v1.0`, conductance-based LIF (`COBA`), `ShakB` electrical gap junctions, graded non-spiking neurons, `T5` OFF-pathway optomotor, `LPLC2`/`LC4` looming, ascending neurons (`AN`), `sensory_ascending` (`SA`), `MDN`, MuJoCo `4.2`, zero backpropagation

---

## Abstract

Volume 1 (`Preprint v2.5`, Release `v6.0`) mapped the operating ceiling of static current-based point-LIF (`CUBA`) whole-brain simulation across `FlyWire v783` and `MaleCNS v1.0`, concluding with Mac Job 47's discovery that a missing post-spike conductance reset (`g = 0`) in `CXBiophysicalSimulator.step_cx()` had inflated downstream firing gain `4.96–6.50×` across Arcs `6.5–9.5`. Here we present **Volume 2 (`V2.0–V2.3`)**, executed strictly on an isolated `volume-2` branch with `@torch.no_grad()`, zero backpropagation, zero per-edge weight edits, zero DC-offset subtraction, and zero hand-coded CPG oscillators or `if/else` action arbiters.

First (**V2.0–V2.1**), we build an exact unified CUDA SpMM simulator (`v2/engine/coba_sim.py`) supporting bitwise `CUBA-exact` parity (`0/1,000` step mismatches, `0.0 Hz` max difference vs frozen `LIFSimulator.step()`), legacy comparison (`cuba_legacy` seizure `40.75 Hz` vs `cuba_exact` `2.49 Hz`), and unconditionally stable exponential-Euler conductance-based LIF (`COBA`: `E_e = 0`, `E_i = −70`, `E_L = −52 mV`; `B = 64` full `164,587`-neuron CNS in `1,453.6 MB` VRAM, `11.43 ms/step`). Under `COBA`, closed-loop `S1 (0°)` heading stabilization clears `16/16 (100%) < 45°` (`mean 17.8°`, `p ≤ 1.32e-4`), `Sugar` boosts `MN9` (`5.63 → 32.65 Hz`) and still suppresses `DNa02` (`−39.5%`, `p = 7.09e-8` vs `−95.9%` `CUBA-exact`), and `COBA` shunting cuts non-escape `DLMn_ab` tonic firing `−81.5%` (`P1: 161.0 → 29.8 Hz`), while **honestly logging persistent failures**: dark `EPG` persistence (`0/32` lanes without tonic drive), `S2 (180°)` bimodal saddle (`med 31.5°`, `9/16 < 45°`), and `vPR6 = 0.00 Hz`.

Second (**V2.2–V2.3**), fixing Job 50's two-stage lamina collapse (`inverted L1 Glu polarity`, `207.4/98.0 inh/cell` feedback shunting, and `tau_m = 20 ms` transient damping) via `LaminaL1TrueBioFilter`, `tau_m_graded_ms = 3.0 ms`, and `graded_ext_g = 20.0` rescues the **OFF-pathway graded `L1/L2/L3 → T5 → HS/DNp15` optomotor circuit** with stochastic noise (`graded_noise_mv_std = 0.35 mV`, `n_eff = 16`, **`6/6 PASS`**): `T5a_R DSI = +0.703`, `T5b_R DSI = +0.798`, `HS(R−L)` `CW = +53.09 ± 1.39` vs `CCW = −4.14 ± 0.38 Hz` (`p = 1.19e-28, d = 56.01`), `DNp15(R−L)` `CW = +8.24 ± 2.01` vs `CCW = −17.35 ± 2.99 Hz` (`p = 3.01e-21, d = 10.03`), `pop = 7.51 Hz` — while **honestly reporting `T4a/T4b = 0.00 Hz`** (100% OFF/`T5`-driven rescue). Pixel-driven chemical-only looming separates `LC4` (`5.22 / 0.00 / 0.00 Hz`, `p = 4.44e-24`), `LPLC2` (`6.51 / 0.06 / 5.67 Hz`, weak `L/S = 1.15×`), and `GF` (`2.05 / 0.00 Hz`), with inverted `DLMn_ab` (`144.8 < 199.3 Hz`). Crucially, correcting Job 51's asymmetric one-way rectifying `ShakB` implementation to **KCL-exact symmetric current conservation** (`residual = 0.0`) produces a clean mechanistic negative result: single-compartment point-LIF `GF` (capped at `7 mV` pre-spike excursion) collapses monotonically (`2.05 → 0.31 → 0.09 → 0.00 Hz`) while `TTMn` stays flat (`4.1–5.1 Hz`) and `PSI = 0.00 Hz`.

Third (**V2.3**), closing a `MaleCNS v1.0` sensorimotor loop through an isolated **MuJoCo `4.2.0`** 6-leg articulated body (`.venv_v2`) using Job 52's exact disjoint MN rosters (`0` overlaps) and `rootSide` `vnc_sensory` rosters (`CO T1` EM asymmetry `L = 45 / R = 18`; `38.2%` proprioceptive bypass via `sensory_ascending`) reveals our headline Volume 2 discovery: **tonic ascending-neuron (`AN+SA`) gain braking matches `8/8` non-clamped Brain hubs against Job 52's 3-hop anatomical EI signs.** Silencing `1,846` `AN`s (`+533` `SA`s) via causal post-delay `silence_idx` disinhibits **`MDN`** (`14.52 → 120.22 → 126.61 Hz`, `p = 2.03e-28` vs `sham_shuffled = 12.72 Hz`, `open_loop = 70.77 Hz`), **`DNa02`** (`8.75 → 28.25 → 29.84 Hz`, `p = 4.34e-23`), **`DNa03`** (`4.7 → 41.3 → 44.4 Hz`), **`GF`** (`0.28 → 3.69` in `07`; `1.15 → 25.31` in `08`), and **`aDN1/2`** (`103.5 → 191.4 Hz` while `T1_fl` collapses `5.71 → 0.84 Hz`, `p = 1.31e-27`), and suppresses **`DNp09`** (`5.09 → 0.78 Hz`, `p = 6.16e-4`). We log **honest kinematic nulls and confounds** throughout: MuJoCo slip/displacement/roll (`p = 0.41–0.99`), passive righting spring (`0.18 N·m/rad`), Lane-10 contact solver outlier (`896.82 mm`; `15/16` mean `23.24 ± 6.09 mm`), and `j_flex` grooming axis bug (`prox_max = 0.010`). Mac Job 53 passed **`11/11` core integrity checks** (`122/122` stats recomputed, `max_rel_p_err = 9.549e-16`), approving **`v7.0` Web Observatory = `CONDITIONAL_GO` (`3 GO / 2 CONDITIONAL_GO / 5 NO_GO`)** and **Volume 2 Preprint = `GO_WITH_HONEST_NEGATIVE_RESULTS` (`4 GO / 2 CONDITIONAL_GO / 4 NO_GO`)**.

---

## Plain-English Summary

Volume 1 proved you can run a real fruit-fly connectome with zero AI training tricks — and honestly hit the ceiling of a simple "add-and-subtract" (`CUBA`) spiking equation. **Volume 2 asks what happens when we upgrade the physics where Volume 1 broke**, without cheating:

1. **Fix the parity baseline first:** Fixing a missing reset (`g = 0`) eliminated an artificial `40.75 Hz` seizure and gave us a clean `2.49 Hz` (`CUBA-exact`) vs `1.66 Hz` (`COBA`) starting line.
2. **Real shunting & graded eyes work — for OFF motion:** Once we fixed `L1`'s inverted sign and gave lamina eye cells realistic fast membrane timing (`3 ms`) and photoreceptor coupling (`g = 20`), the connectome drove clean `CW/CCW` `T5 → HS / DNp15` optomotor reversal under stochastic noise (`p ≤ 3.0e-21`) — though the ON pathway (`T4`) remained silent (`0 Hz`).
3. **Why a toy point-neuron can't fake a real electrical jump:** Earlier V2.2b code accidentally made rectifying `ShakB` gap junctions one-way (violating Kirchhoff's current law). Once we made current flow symmetrically, the single-point Giant Fiber (`GF`) neuron *drained itself* (`2.05 → 0.00 Hz`) instead of launching the jump muscle (`TTMn`). Real flies use thick, multi-compartment axons to avoid that drain.
4. **The body keeps the brain's brakes on:** Even without a walking-gaits CPG, plugging real leg sensors (`CO/CS/HP/haltere`) into the connectome revealed that **ascending neurons (`AN+SA`) act as a giant tonic brake** keeping backward walking (`MDN`), steering (`DNa02/03`), escape (`GF`), and grooming (`aDN`) hubs calm during movement. Silence the `AN`s and `MDN` jumps **`8.3×` (`14.5 → 120.2 Hz`)** — and shuffling the sensory signal still holds the brake (`12.7 Hz`), proving it's tonic gain rather than patterned leg timing.

---

## 1. Methods & Anti-Cheat Charter

All Volume 2 code lives strictly inside `v2/` on branch `volume-2`, leaving Volume 1 (`src/`, `experiments/arc1..9/`, `results/arc1..9/`, `paper/River_in_the_Riverbed_Zenodo_Preprint.*`) frozen at tag `v6.0` (`72984df`).

### 1.1 Exponential-Euler `COBA` Simulator (`v2/engine/coba_sim.py`)
Every step (`dt = 0.1 ms`, `t_delay = 1.8 ms`, `t_ref = 2.2 ms`, `@torch.no_grad()`) solves:
- `g_tot = 1 + g_e + g_i + g_slow + g_gap_tot + g_ext`
- `v_inf = (v_rest + g_e E_e + g_i E_i + g_slow E_e + num_gap + g_ext(v_rest + ext_mv) - sfa) / g_tot`
- `v_next = v_inf + (v - v_inf) * exp(-(dt / tau_m_vec) * g_tot)`

Global scalars only: `E_e = 0.0 mV`, `E_i = −70.0 mV`, `v_rest = v_reset = −52.0 mV`, `v_thresh = −45.0 mV`, `tau_m = 20.0 ms` (`tau_m_graded_ms = 3.0 ms` on graded lamina cells), `graded_ext_g = 20.0`, `graded_noise_mv_std = 0.35 mV`. In **V2.3**, `ShakB` gap junctions split `g_gap_ohmic` (`GF↔AMMC-A1`) vs `g_gap_rect` (`GF→TTMn/PSI`) with `rect_gap_symmetric = True` (instantaneous KCL residual `0.0`). Causal ablation uses post-delay output masking (`silence_idx`): delayed spikes and graded outputs from silenced cells are zeroed prior to SpMM while their somas continue integrating and firing.

### 1.2 Exact `MaleCNS v1.0` Rosters (Mac Jobs 48 & 52)
- **`MaleCNS v1.0` (`min_w = 1`, `NT_HYGIENE`, `164,587` active traced neurons).**
- **Bilateral side-column discipline (Job 52):** `rootSide` is populated for `6,326 / 6,339` `vnc_sensory` neurons (`somaSide` only `2/6,339`), whereas `somaSide` is populated for `708/708` `vnc_motor + PSI` and `1,846/1,846` `ascending_neuron`.
- **Zero-overlap MN check:** `0` pairwise overlaps across all 12 canonical MN pools (`T1 50/8`, `T2 40/8`, `T3 51/7`, `TTMn=2`, `PSI=2`, `DLMn_ab=2`, `DLMn_cf=8`, `DVMn=14`, `wSteer=32`).
- **EM coverage asymmetry & `SA` bypass:** `CO T1` shows `L = 45 / R = 18`; `sensory_ascending` (`533` cells) supplies `79,216` direct-to-brain proprioceptive synapses vs `127,945` `vnc_sensory → AN` (**`38.2%` bypass share**; `4.39%` of total ascending-to-brain raw synapses).

---

## 2. Milestones V2.0–V2.1: Parity Reset, `COBA` Scaling & Volume 1 Ceilings

![Volume 2 Parity Reset, COBA Scaling, and Steering/Feeding Baselines](figures_vol2/fig_v2_1_parity_and_coba_scaling.png)

*Figure 1. (A) Fixing the missing `g = 0` reset (`cuba_legacy` Loom `40.75 Hz` seizure vs `cuba_exact` `2.49 Hz` and `COBA` sweep). (B) Full `164,587`-neuron `COBA` RTX 5070 Ti scaling (`B = 16: 791.1 MB / 5.31 ms`, `B = 32: 1,011.4 MB / 6.80 ms`, `B = 64: 1,453.6 MB / 11.43 ms`). (C) Closed-loop `S1`/`S2` error and `Sugar → DNa02` suppression (`CUBA-exact` `−95.9%` vs `COBA` `−39.5%`).*

- **`exp_v2_00` (`GATE_PASS=True`, `700.2 s`):** `0/1,000` `CUBA-exact` mismatches (`max_abs_diff = 0.0 Hz`), `exc_conservation_diff_syn = 0.0`. Locked Phase 1 `coba_0.0040` (`ge = 0.0040, gi = 0.0080`): `pop = 1.66 Hz`, `DNa02 = +29.85`, `MN9 = 34.56`, `Fdg = 11.58`, `TTMn = 108.9`, `dPR1 = 72.9 Hz`.
- **`exp_v2_01` (Dark `EPG`, `FAIL 0/4`, `381.1 s`):** `0.0 Hz` (`0/32` lanes) across `CUBA-exact`, `COBA`, graded `Delta7`, and slow `PEN_a→EPG` (`tau_slow = 80 ms`, `14,398` syn) without tonic background drive.
- **`exp_v2_02` (Closed-loop `0°→180°` & `Sugar→DNa02`, `PARTIAL 2/4`, `838.1 s`):** **`COBA S1 = 17.8° (16/16 = 100% < 45°, p ≤ 1.32e-4 vs all 3 controls)`**; `S2 = 67.3° (med 31.5°, 9/16 < 45°)` bimodal saddle (`FC2_SHUF seed=777` artifact disclosed by Job 49). `Sugar` suppresses `DNa02` in both regimes (`CUBA-exact: +14.41 → +0.59 Hz, −95.9%, p = 4.47e-11`; `COBA: +29.78 → +18.01 Hz, −39.5%, p = 7.09e-8`).
- **`exp_v2_03` (`ShakB` latency & `DLMn_ab`/`vPR6`, `335.7 s`):** `TTMn_lat` `8.74 → 8.07 ms (p = 8.77e-8)` (point-LIF `7 mV` pre-spike cap misses `< 5 ms`); `PSI_lat` `134.4 → 8.26 ms (16.3×)` (under pre-V2.3 asymmetric gap); `COBA` slashes non-escape `DLMn_ab` tonicity (`P1: 161.0 → 29.8 Hz [−81.5%]`, `JO: 182.7 → 69.3 Hz [−62.1%]`); `vPR6 = 0.00 Hz` (`60.95%` inh, net `−2,946` syn).

---

## 3. Milestones V2.2–V2.3: True-Biology Graded `L1/L2/L3` Rescue & Pixel Looming

![Volume 2 Graded OFF-Pathway Optomotor Rescue and Pixel Looming](figures_vol2/fig_v2_2_graded_optomotor_and_looming.png)

*Figure 2. (A) Collapse of V2.2 graded `COBA` (`1.14 Hz`, inverted `L1` Glu polarity + `207.4/98.0 inh/cell` feedback shunting + `tau_m = 20 ms`) rescued to `7.51 Hz` in V2.3. (B) Stochastic `n_eff = 16` (`noise = 0.35 mV`) OFF-pathway optomotor reversal (`T5a = +0.703`, `T5b = +0.798`, `HS +53.09/−4.14`, `DNp15 +8.24/−17.35`; `T4a/T4b = 0.00 Hz`). (C) Chemical-only `COBA` pixel looming (`LC4 5.22/0/0`, `LPLC2 6.51/0.06/5.67`, `GF 2.05/0/0`; inverted `DLMn_ab 144.8 < 199.3 Hz`).*

- **Mac Job 50 (`msg_id=617`) diagnosed the V2.2 collapse** (`1.14 / 0.35 Hz`). Applying true in-vivo `L1` polarity (`LaminaL1TrueBioFilter`: depolarizes on dark, hyperpolarizes on light), `tau_m_graded_ms = 3.0 ms`, and `graded_ext_g = 20.0` (`tau_eff ≤ 0.143 ms`, `94.6%` PR clamp) at `ge = 0.0053, gi = 0.0080` rescued V2.2b (`exp_v2_04c` `5/5 PASS`, `exp_v2_05b` `4/4 PASS × 3`, Job 51 `10/10 PASS`) and cleared stochastic **`exp_v2_06` `STOCH_OPTO` (`6/6 PASS`, `n_eff = 16`, `noise = 0.35 mV`)**:
  - `T5a_R DSI = +0.703`, `T5b_R DSI = +0.798`, **`T4a_R = T4b_R = 0.00 Hz`** (OFF/`T5`-only rescue because `L1_truebio` clips `≥ 0.0` without spontaneous `Mi1/Tm3` baseline).
  - `HS(R−L)`: `CW = +53.09 ± 1.39` vs `CCW = −4.14 ± 0.38 Hz` (`p = 1.19e-28, d = 56.01`, `Flicker = +6.64 Hz`).
  - `DNp15(R−L)`: `CW = +8.24 ± 2.01` vs `CCW = −17.35 ± 2.99 Hz` (`p = 3.01e-21, d = 10.03`, `Flicker = +4.93 Hz`).
- **Chemical-only Looming (`exp_v2_06`, `ohm = 0.0, rect = 0.0`):** `LC4 = 5.22 ± 0.17 / 0.00 / 0.00 Hz` (`p = 4.44e-24`), `LPLC2 = 6.51 ± 0.16 / 0.06 / 5.67 Hz` (`L/S = 1.15×`, `p = 4.96e-16`), `GF = 2.05 ± 0.97 / 0.00 Hz` (`p = 4.33e-7`), `TTMn = 5.09 Hz`, `PSI = 0.00 Hz`, **`DLMn_ab` inverted (`144.8 < 199.3 Hz`, ratio `0.73×`)**.

---

## 4. Mechanistic Negative Result: KCL-Exact Symmetric `ShakB` Shunts Point-LIF `GF`

![Job 51 5-Arm Ablation and KCL-Exact Symmetric ShakB GF Shunting](figures_vol2/fig_v2_3_symmetric_shakb_gf_shunting.png)

*Figure 3. (A) Mac Job 51's 5-arm CPU ablation disproved direct `GF→TTMn` rectifying drive in V2.2b: `rect_ttmn_psi_only` was 100% spike-identical to `chem_only`, whereas `ohmic_ammc_only` (`15*g_L/GF`) quenched `GF` and drove the entire `TTMn` jump (`10.71 Hz`) via `AMMC-A1` (`10,767 LC4` syn). (B) Once `coba_sim.py` enforced KCL-exact symmetric current conservation on rectifying pairs (`exp_v2_06`, `n_eff = 16` RTX), `GF` collapsed monotonically (`2.05 → 0.31 → 0.09 → 0.00 Hz`) while `TTMn` stayed flat (`4.11–5.13 Hz`).*

| Split `(g_gap_ohmic, g_gap_rect)` | `GF` Loom (Hz ± SD) | `TTMn` Loom (Hz) | `PSI` (Hz) | `AMMC_A1` (Hz) | `LC4` L/C/S (Hz) | `pop` (Hz) |
|---|---|---|---|---|---|---|
| `(0.0, 0.0)` *(selected)* | **`2.05 ± 0.97`** | `5.09` | `0.00` | `3.68` | `5.22 / 0.00 / 0.00` | `4.10` |
| `(0.0, 5.0)` | `0.31 ± 0.37` | `5.04` | `0.00` | `2.99` | `5.35 / 0.00 / 0.00` | `4.09` |
| `(0.0, 15.0)` | `0.09 ± 0.24` | `4.11` | `0.00` | `3.20` | `5.24 / 0.00 / 0.00` | `4.07` |
| `(0.5, 5.0)` | `0.13 ± 0.29` | `5.04` | `0.00` | `2.53` | `5.27 / 0.00 / 0.00` | `4.08` |
| `(0.5, 15.0)` | `0.00 ± 0.00` | `5.13` | `0.00` | `2.29` | `5.28 / 0.00 / 0.00` | `4.08` |
| `(5.0, 5.0)` | `0.00 ± 0.00` | `4.96` | `0.00` | `0.49` | `5.32 / 0.00 / 0.00` | `4.08` |

*Biophysical takeaway:* Single-compartment point-LIF `GF` (capped at `7 mV` pre-spike `dv` vs `+70 mV` in vivo AP) cannot source current into sub-threshold `TTMn`/`AMMC-A1` across high-conductance symmetric gap junctions without collapsing itself. This directly motivates multi-compartment axon/dendrite modeling in Volume 3.

---

## 5. Headline Discovery (`exp_v2_07`–`08`): `AN+SA` Tonic Gain Braking vs Honest Kinematic Nulls

![Whole-CNS AN+SA Tonic Gain Brake and Honest Kinematic Null](figures_vol2/fig_v2_4_an_sa_tonic_gain_brake.png)

*Figure 4. (A) `exp_v2_07` 5-arm causal comparison (`n_eff = 16`): silencing `1,846` `AN`s (`+533` `SA`s) disinhibits `MDN` (`14.5 → 120.2 → 126.6 Hz`), `DNa02` (`8.8 → 28.3 → 29.8 Hz`), and `DNa03` (`4.7 → 41.3 → 44.4 Hz`) while suppressing `DNp09` (`5.1 → 0.8 Hz`). `sham_shuffled` preserves the `MDN` brake (`12.7 Hz`), isolating tonic non-specific ascending gain. (B) `exp_v2_08` escape `GF` (`1.15 → 25.31 Hz`) and grooming `aDN1/2` (`103.5 → 191.4 Hz`) vs `T1_flex` (`5.71 → 0.84 Hz`) dissociation. (C) Honest MuJoCo kinematic null (`p = 0.41–0.99`).*

- **`8/8` Brain hub sign match (Job 53):** Every non-clamped hub matches Job 52's 3-hop anatomical EI sign prediction (`DNa02` and `aDN1/2` are missed by 2-hop counts alone and captured at 3 hops).
- **`exp_v2_07` (`340.3 s`):** Real lateral slip recruits `AN`s (`9.55 → 16.10 → 11.87 Hz`, `+68.6%` vs `open_loop` `5.53 → 5.90 → 5.91 Hz`), and proprioception doubles whole-CNS baseline (`1.11 → 2.55 Hz`). Note `silence_idx` masks outgoing chemical outputs while `AN` somas continue firing (`11.79 → 15.86 → 16.13 Hz`).
- **`exp_v2_08` (`397.8 s`):** Resting stance proprioception primes `TTMn` `4.5×` over disembodied `exp_v2_06` (`5.09 → 23.12 Hz`). Silencing `AN`s jumps `GF` `22×` (`1.15 → 25.31 Hz`) and `aDN` (`103.5 → 191.4 Hz, p = 8.76e-23`) while collapsing `T1_fl` (`5.71 → 0.84 Hz, p = 1.31e-27`). `proprio_open_loop` halves `T2/T3` postural extensor tone (`50.6 → 26.1 Hz`).
- **Honest MuJoCo `4.2` Kinematic Nulls & Confounds (Job 53):**
  1. `exp_v2_07` kinematics null (`disp` `19.28` vs `19.15–21.59 mm`, `p ≥ 0.63`; `yaw_rec` `p ≥ 0.41`; `roll_rms` `p ≥ 0.59`).
  2. `mujoco_fly_worker.py` passive stance righting spring (`0.18 N·m/rad`, `~1.12·W·0.1 m`, `roll f_n = 52.5 Hz`, `ζ = 18.3`), direct `fwd_thrust`/`yaw_torque` & `aDN` shortcuts, aggressive `TTMn` impulse (`up to 26.4·W`) + airborne `DLMn` lift (`0.65–0.975·W`), `obs[27:30]` units docstring mismatch (`g` not `m/s²`), and exogenous `EPG` yaw oracle.
  3. `exp_v2_08` escape raw `z_L = 77.84 ± 218.47 mm` is skewed by a single Lane-10 contact solver outlier (`896.82 mm`); excluding Lane-10 yields `23.24 ± 6.09 mm` (median `22.70 mm`) vs Cloud `23.68 mm` & Shrink `23.92 mm` (`p = 0.34`, no behavioral Loom specificity).
  4. `exp_v2_08` grooming `prox_max = 0.010–0.012` (null head sweep; `j_flex` axis swings `T1L` outward `+Y` away from midline).

---

## 6. Independent Mac Job 53 Audit & Final Volume 2 Gate Table

All 11 core integrity checks **passed** (`audit_v2_job53_v23_mac.json`): zero backprop, zero per-edge edits, zero DC subtraction, zero neural CPGs, KCL-exact `ShakB`, causal `silence_idx`, strict RFC-8259 finite JSONs, **`122/122` stats recomputed (`max_rel_p_err = 9.549e-16`, `max_abs_d_err = 7.105e-15`)**.

- **Overall `v7.0` Web Observatory:** **`CONDITIONAL_GO`** (`3 GO / 2 CONDITIONAL_GO / 5 NO_GO`)
- **Overall Volume 2 Preprint:** **`GO_WITH_HONEST_NEGATIVE_RESULTS`** (`4 GO / 2 CONDITIONAL_GO / 4 NO_GO`)

| # | Circuit | `v7.0` Web | Vol 2 Preprint | Mandatory Caveat |
|---|---|---|---|---|
| 1 | Core `COBA` + `CUBA-exact` Engine & CSR Conservation | **`GO`** | **`GO`** | `silence_idx` masks post-delay chemical outputs while somas fire. |
| 2 | Graded OFF-Pathway Optomotor (`L2/L3 → T5 → HS/DNp15`) | **`GO`** | **`GO`** | Flicker nonzero (`HS=+6.64, DNp15=+4.93`); `graded_ext_g=20, tau_m_graded=3 ms`. |
| 3 | Graded ON-Pathway Motion (`L1_truebio → T4a/T4b`) | **`NO_GO`** | **`NO_GO`** | `T4a/T4b = 0.00 Hz` across all conditions. |
| 4 | `COBA` Pixel-Looming Sensory (`LPLC2/LC4/GF`, chem-only) | **`CONDITIONAL_GO`** | **`GO`** | `LPLC2 L/S=1.15×`, `PSI=0.0`, `DLMn_ab` inverted (`144.8 < 199.3 Hz`). |
| 5 | Symmetric `ShakB` Escape (`GF → TTMn/PSI/AMMC-A1`) | **`NO_GO`** | **`NO_GO`** | Point-LIF `GF` shunts (`2.05→0.00 Hz`) under KCL-exact symmetric gap. |
| 6 | `AN+SA` Neural Gain-Control & Brain Sign Predictions | **`GO`** | **`GO`** | `8/8` hubs match Job 52 3-hop EI sign; `CO T1 L=45/R=18` EM asymmetry. |
| 7 | MuJoCo `4.2` Locomotion & Slip Recovery Kinematics | **`NO_GO`** | **`CONDITIONAL_GO`** | `p=0.41–0.99`; passive righting spring `0.18 N·m/rad`, thrust shortcut. |
| 8 | MuJoCo `4.2` Escape Takeoff Kinematics | **`NO_GO`** | **`NO_GO`** | Lane-10 outlier `896.82 mm`; median `22.70` vs Cloud `23.68` / Shrink `23.92 mm`. |
| 9 | MuJoCo `4.2` Dust Grooming Kinematics | **`NO_GO`** | **`NO_GO`** | `prox_max=0.010`; `j_flex` axis swings `T1L` outward (`+Y`). |
| 10 | Sugar `MN9` / Goal `S1` / Dark `EPG` / `S2` / `vPR6` (Job 49) | **`CONDITIONAL_GO`** | **`CONDITIONAL_GO`** | `GO`: Sugar `MN9`, `S1`; `NO_GO`: Dark `EPG`, `S2 180°`, `vPR6`. |

---

## 7. Volume 3 Roadmap

1. **Multi-compartment `GF` + active AP spike-waveform coupling:** Replace single-point `7 mV` `GF` with a 2-compartment dendrite/axon model (`+70 mV` peak) so symmetric KCL-exact `ShakB` drives `TTMn`/`PSI` takeoff `< 5 ms` without draining `GF`.
2. **Spontaneous ON-pathway (`Mi1/Tm3`) & `EPG` tonic baseline:** Add biologically measured spontaneous `R`/`LNO`/`Mi1` baseline conductance to test whether both `T4a/T4b` ON motion and dark `EPG` ring persistence recover without per-edge edits.
3. **True articulated `NeuroMechFly v2` (`flygym`) biomechanics:** Remove passive righting springs and `fwd_thrust` shortcuts, fix `T1` flexion axis sign, calibrate `TTMn` jump impulse & `DLMn` wing lift, and close live vision (`L1–L3`) + proprioception (`CO/CS/HP`) simultaneously.

---

## References

1. Shiu, P. K. et al. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634, 210–219.
2. Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain (`FlyWire v783`). *Nature*, 634, 124–138.
3. FlyEM / Janelia Research Campus (2024–2025). `MaleCNS v1.0` whole-brain + ventral nerve cord connectome annotations and weights.
4. Scheffer, L. K. et al. (2020). A connectome and analysis of the adult *Drosophila* central brain (`Hemibrain v1.2`). *eLife*, 9, e57443.
5. Zatamite (2026). *Putting the River in the Riverbed — Volume 1 (Preprint v2.5, Arcs 1–9.5)*. Zenodo `https://zenodo.org/records/25674035`.
