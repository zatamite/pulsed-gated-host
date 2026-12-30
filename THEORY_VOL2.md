# Volume 2 Theory & Pre-Registered Charter — Biophysical Conductance Engine (`COBA`), Electrical Gap Junctions (`ShakB`), Graded Neurons & Embodied VNC Feedback

**Status:** **VOLUME 2 COMPLETE (V2.0–V2.3, 2026-12-30)** — Independently audited by Mac Jobs 48–53 (**`ALL 11 CORE INTEGRITY CHECKS PASS`** in Job 53; `v7.0` Web = **`3 GO / 2 CONDITIONAL_GO / 5 NO_GO`**, Volume 2 Preprint = **`4 GO / 2 CONDITIONAL_GO / 4 NO_GO` (`GO_WITH_HONEST_NEGATIVE_RESULTS`)**)  
**Branch:** `volume-2` (cleanly branched from frozen Volume 1 tag `v6.0` / `72984df`)  
**Frozen Volume 1 (DO NOT MODIFY):** `src/`, `experiments/arc1..9/`, `results/arc1..9/`, `demo/` (*Window Into the Mind `v6.0`*).  
**Primary Connectomes:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, FIB-SEM) & `FlyWire v783` (`138,639` neurons, TEM).

---

## Why Volume 2 Exists
Volume 1 (`Arcs 1–9.5`, Release `v6.0`) mapped the **physical ceiling of the static point-LIF simulator (`Shiu et al. 2024`)** and ended with a critical parity finding from Mac Job 47: `CXBiophysicalSimulator.step_cx()` omitted the post-spike `g = 0` reset (`4.96–6.50×` downstream gain inflation across Arcs `6.5 / 8A-P1 / 9 / 9.5`). Volume 2 fixes that parity baseline first, then upgrades the biophysics **strictly where Volume 1 broke** — zero per-edge tuning, zero backprop, zero DC subtraction, zero manual CPGs or `if/else` arbiters.

---

## Anti-Cheat Charter (Unchanged From Volume 1)
1. **`@torch.no_grad()` & Zero Backprop:** No autograd, optimizers, or loss gradients anywhere on connectome weights.
2. **Global Biophysical Scalars Only:** Only `g_unit_e`, `g_unit_i`, `g_unit_slow`, `E_e`, `E_i`, `tau_slow`, `g_gap`, and `graded_gain_hz` may vary globally — zero per-edge edits.
3. **Zero DC Subtraction & Zero Arbiters:** Raw population differences only; no hand-coded CPG phase oscillators or `if/else` action switches.
4. **Explicit Toggleable `W_gap`:** Every `ShakB` electrical synapse lives in a separate `W_gap` matrix restricted strictly to literature-documented anatomical pairs (`GF↔TTMn/PSI/GCI`, never silently blended into chemical weights), always paired with a `g_gap = 0` control.

---

## Staged Milestone Ladder

| Milestone | Scope | Pass / Falsification Gate |
|---|---|---|
| **V2.0 — Parity Reset & `COBA` Kernel** | `v2/engine/coba_sim.py` (`CUBA-exact`, `CUBA-legacy`, `COBA`, `graded_mask`, `W_gap`) + `exp_v2_00` + Mac Job 48 rosters | **`GATE_PASS=True` (`700.2 s`):** `0/1000` parity mismatches (`max_abs_diff = 0.0 Hz`), `exc_conservation_diff_syn = 0.0`, `COBA B=64 = 1,453.6 MB (< 2,500 MB)`, `cuba_legacy pop=40.75 Hz` → `cuba_exact 2.49 Hz` → locked **`coba_0.0040` (`1.66 Hz`)**. |
| **V2.1 — Breaking 3 Volume 1 Ceilings** | `exp_v2_01` (dark `EPG`), `exp_v2_02` (closed-loop `0°→180°` & `Sugar→DNa02`), `exp_v2_03` (`ShakB` latency + `DLMn_ab` / `vPR6`) | **`exp_v2_01` `FAIL (0/4)`** (`0.0 Hz` dark without tonic drive). **`exp_v2_02` `PARTIAL (2/4)`** (**`COBA S1 = 17.8°, 16/16 < 45°, p ≤ 1.32e-4`**; `S2 = 67.3° med 31.5°, 9/16 < 45°` bimodal saddle; `Sugar→DNa02` `−95.9% CUBA-exact / −39.5% COBA`). **`exp_v2_03` `SHAKB_PASS=False`** (`TTMn 8.07 ms, p = 8.77e-8` vs `g_gap=0`; **`PSI 134.4 → 8.26 ms [16.3×]`**; **`DLMn_ab P1 161.0 → 29.8 Hz [−81.5%]`**; `vPR6 = 0.0 Hz`). |
| **Phase 1 Gate (`Job 49`)** | Mac M4 (`--model pro`, `msg_id=614`) + local `audit_v2_phase1_verify.py` | **`ALL 10 CORE CHECKS PASS`** (`0` AST/hygiene violations, `20/20` Welch `max_rel_p_err = 5.584e-16`, `10/10 ShakB` pairs match Job 48). **`V2.2 = CONDITIONAL_GO`, `V2.3 = CONDITIONAL_GO`** (`4 GO / 4 CONDITIONAL_GO / 4 NO_GO`). |
| **V2.2 — Graded Optic-Lobe Front-End** | `optic_eye_map.py` (`901/901` lamina recovered), `coba_sim.py` exact `i_gap` denom + `graded_ext_mv`, `exp_v2_04/04b` (optomotor), `exp_v2_05` (pixel looming), **Mac Job 50** | **`ALL CORE CHECKS PASS` (`72/72` stats, `22/22` Welch `max_rel_p_err=6.078e-16`):** zero-hack `cuba_exact_spiking_L2L3` hits **`HS CW=+14.19 vs CCW=−0.44 (p=8.37e-27)`**, **`DNp15 CW=+0.22 vs CCW=−1.84 (p=7.92e-5)`**, **`LC4 L/C/S = 3.38 / 0 / 0`**, **`GF = 4.60 / 0 / 0.89`**. `coba_spiking` sharpens `T5` DSI (`0.895 / 0.960`). `coba_graded_L1L2L3` **collapses** (`pop = 1.14 / 0.35 Hz`) due to **inverted `L1` Glu polarity** (`Mi1 −43.2→−56.9, Tm3 −51.9→−61.6, L5 −46.8→−58.8 mV`), feedback shunting (`207.4/98.0` inh/cell on `L2/L3`), and `tau_m=20 ms` transient damping. **`V2.3 = CONDITIONAL_GO` (spiking baseline; fix V2.2b before wiring graded `L1–L3`).** |
| **V2.2b — True-Biology Graded `L1/L2/L3` Rescue** | `LaminaL1TrueBioFilter`, `tau_m_graded_ms=3.0`, `graded_ext_g=20.0`, `exp_v2_04c` (optomotor), `exp_v2_05b` (pixel looming), **Mac Job 51** | **`PASS (5/5)` + `PASS (4/4) × 3`**; Job 51 **`10/10 CORE CHECKS PASS`**, **`54/54` stats (`max_rel_p_err=2.264e-16`)**: `coba_gr_L1L2L3_ge53_gi80` hits **`HS CW=+52.55 / CCW=−3.53 (Fl=+4.31)`**, **`DNp15 CW=+9.41 / CCW=−18.82 (Fl=+1.18)`**, **`pop=7.51 Hz`**, **`LC4 L/C/S=4.94/0/0`**, **`LPLC2=6.31/0.05/5.65`**, **`TTMn=2.14→7.14 Hz` (`ShakB`)**. **Honest caveats:** OFF/`T5`-only (`T4a/T4b=0.0 Hz`), `n_eff=1` deterministic repeats (`46 MW zero-var p=2.9225e-8`), `ohmic_ammc_only` (`15*g_L/GF`) quenched `GF` (`2.14→0.71/0.00 Hz`) and drove the `TTMn` jump (`3.57→10.71 Hz`) while `rect_ttmn_psi_only` == `chem_only`, `PSI=0.0`, inverted `DLMn_ab` (`145–154` Loom vs `195–206` Shrink), and `04c` L266 auto-selector quirk (bypassed via CLI in `05b`). **`V2.3 = CONDITIONAL_GO`.** |
| **V2.3 — Split `ShakB`, Stochastic `n_eff=16` & Embodied `AN+SA` Feedback** | Job 51 engine polish (`coba_sim.py` KCL-exact symmetric rectifying `ShakB`, split `g_gap_ohmic`/`g_gap_rect`, `graded_noise_mv_std`, `silence_idx`), `04c` auto-selector fix, isolated `.venv_v2` MuJoCo `4.2.0` (`mujoco_fly_worker.py`), Job 52 rosters, `exp_v2_06..08`, **Mac Job 53** | **`ALL 11 CORE CHECKS PASS`**, **`122/122` stats (`max_rel_p_err=9.549e-16`)**. **3 Headline Results:** (1) `STOCH_OPTO 6/6 PASS` (`HS +53.09/−4.14 p=1.19e-28`, `DNp15 +8.24/−17.35 p=3.01e-21`, `n_eff=16`); (2) **Symmetric `ShakB` `GF`-shunting** (`GF 2.05→0.31→0.09→0.00 Hz`, `TTMn` flat `4.1–5.1 Hz`, disproving V2.2b asymmetric lift); (3) **Massive `AN+SA` tonic gain braking matching `8/8` Job 52 3-hop EI signs** (`MDN 14.5→120.2→126.6 Hz`, `sham=12.7`, `open=70.8`; `DNa02 8.8→28.3→29.8`; `DNa03 4.7→41.3→44.4`; `DNp09 5.1→0.8`; `GF 0.28→3.69` & `1.15→25.31`; `aDN 103.5→191.4` while `T1_fl 5.7→0.8`). **Honest `NO_GO`s:** `T4=0.0 Hz`, `PSI=0.0 Hz` (optic-only), `DLMn_ab` inverted (`144.8/199.3`), MuJoCo kinematics (`exp_v2_07 p=0.41–0.99`, `exp_v2_08 z_L` Lane-10 outlier `896.82 mm`, grooming `prox_max=0.010`), plus passive righting spring confound (`0.18 N·m/rad`). |

---

## Final Volume 2 Gate Table (Mac Job 53 — `audit_v2_job53_v23_mac.json`)

| # | Circuit | `v7.0` Web | Vol 2 Preprint | Mandatory Caveat |
|---|---|---|---|---|
| 1 | Core `COBA` + `CUBA-exact` Engine & CSR Conservation | **`GO`** | **`GO`** | `silence_idx` masks post-delay chemical outputs while somas keep firing. |
| 2 | Graded OFF-Pathway Optomotor (`L2/L3 → T5 → HS / DNp15`) | **`GO`** | **`GO`** | Flicker nonzero (`HS=+6.64, DNp15=+4.93`); `graded_ext_g=20, tau_m_graded=3 ms`. |
| 3 | Graded ON-Pathway Motion (`L1_truebio → T4a/T4b`) | **`NO_GO`** | **`NO_GO`** | `T4a/T4b = 0.00 Hz` across all conditions. |
| 4 | `COBA` Pixel-Looming Sensory (`LPLC2 / LC4 / GF`, chem-only) | **`CONDITIONAL_GO`** | **`GO`** | `LPLC2 L/S=1.15×`, `PSI=0.0`, `DLMn_ab` inverted (`144.8 < 199.3 Hz`). |
| 5 | Symmetric `ShakB` Escape (`GF → TTMn / PSI / AMMC-A1`) | **`NO_GO`** | **`NO_GO`** | Point-LIF `GF` collapses (`2.05→0.00 Hz`) under KCL-exact symmetric rectifying gap. |
| 6 | **`AN+SA` Neural Gain-Control & Brain Sign Predictions** | **`GO`** | **`GO`** | `8/8` hubs match Job 52 3-hop EI sign; `CO T1 L=45/R=18` EM asymmetry. |
| 7 | MuJoCo `4.2` Locomotion & Slip Recovery Kinematics | **`NO_GO`** | **`CONDITIONAL_GO`** | `p=0.41–0.99`; passive righting spring `0.18 N·m/rad`, thrust shortcut, exogenous yaw. |
| 8 | MuJoCo `4.2` Escape Takeoff Kinematics | **`NO_GO`** | **`NO_GO`** | Lane-10 outlier `896.82 mm`; median `22.70` vs Cloud `23.68` vs Shrink `23.92 mm`. |
| 9 | MuJoCo `4.2` Dust Grooming Kinematics | **`NO_GO`** | **`NO_GO`** | `prox_max=0.010`; `j_flex` sign swings `T1L` outward (`+Y`). |
| 10 | Sugar `MN9` / Goal `S1` / Dark `EPG` / `S2` / `vPR6` (Job 49) | **`CONDITIONAL_GO`** | **`CONDITIONAL_GO`** | `GO`: Sugar `MN9`, `S1`; `NO_GO`: Dark `EPG`, `S2 180°`, `vPR6`. |
