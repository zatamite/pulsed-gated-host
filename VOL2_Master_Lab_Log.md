# Volume 2 Master Lab Log — `COBA`, `ShakB`, Graded Neurons & Embodied VNC

**Charter:** [THEORY_VOL2.md](THEORY_VOL2.md)  
**Branch:** `volume-2` (branched from frozen Volume 1 `v6.0` / `72984df`)  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`--model pro` over direct Ethernet `:8770`)

---

## Milestone V2.0 — Parity Reset, `COBA` Kernel & Job 48 Rosters
- **Mac Job 48 (`audit_v2_job48_biophysics_rosters_mac.json`, `3.68 MB`, `ARCHIVED`):** Exact `MaleCNS v1.0` & `v783` rosters verified (`EPG=46`, `PEN_a=20` [`PEN_a→EPG = 14,398` syn], `PEN_b=22`, `PEG=18`, `Delta7=42` [`4,294` syn]; `ShakB` GF pairs: `DNp01 L=10010/R=10001`, `TTMn L=804642/R=800146`, `PSI L=802401/R=903327`, `AMMC-A1` 3L/3R, `DLMn_a_b` 1L/1R, `DLMn_c_f` 4L/4R; `vnc_sensory` `6,339` active traced).
- **`exp_v2_00` (`GATE_PASS=True`, `700.2 s`, [v2/results/exp_v2_00_parity_and_coba_bench.json](v2/results/exp_v2_00_parity_and_coba_bench.json)):**
  - **Exact bitwise parity:** `mismatches = 0 | max_abs_diff = 0 Hz | PASS = True` vs frozen `LIFSimulator.step()`.
  - **`COBA` RTX benchmark:** `B=16: 5.313 ms (791.1 MB)` | `B=32: 6.801 ms (1,011.4 MB)` | **`B=64: 11.428 ms (1,453.6 MB < 2,500 MB)`**.
  - **4-circuit baseline shift (`cuba_legacy` vs `cuba_exact` vs `COBA`):**
    - `cuba_legacy` (NO `g=0` reset): **`pop=40.75 Hz` (seizure!)** | `CX PFL3=+17.40, DNa02=−56.62` (inverted) | `Sug MN9=221.18, Fdg=21.32` | `Loom GF=435.2, TTMn=58.0` | `P1 pIP10=43.4, dPR1=56.5, wSt=68.1`
    - `cuba_exact` (Shiu exact): **`pop=2.49 Hz`** | `CX PFL3=−10.74, DNa02=+14.26` | `Sug MN9=6.03, Fdg=16.91` | `Loom GF=411.3, TTMn=87.5` | `P1 pIP10=35.7, dPR1=49.5, wSt=27.5`
    - **`coba_0.0040` (LOCKED `g_unit_e=0.0040, g_unit_i=0.0080`):** **`pop=1.66 Hz`** | `CX PFL3=−7.31, DNa02=+29.85` | `Sug MN9=34.56, Fdg=11.58` | `Loom GF=388.8, TTMn=108.9` | `P1 pIP10=38.2, dPR1=72.9, wSt=32.6` (`score=(5/5, 3.949)`)
    - `coba_0.0053`: `pop=2.29 Hz` | `DNa02=+20.51` | `Sug MN9=20.15, Fdg=19.67` | `TTMn=110.6` | `wSt=39.9`
    - `coba_0.0070`: `pop=3.32 Hz` | `DNa02=+12.21` | `Sug MN9=67.54, Fdg=29.56` | `TTMn=108.5` | `wSt=49.8`
    - `coba_0.0090`: `pop=11.49 Hz` | `DNa02=+10.59` | `Sug MN9=80.22, Fdg=28.86` | `TTMn=93.3` | `wSt=64.7`

## Milestone V2.1 — Breaking the 3 Volume 1 Physics Ceilings
- **`exp_v2_01` (Dark `EPG` persistence: `CUBA-exact` vs `COBA` + graded `Delta7` + slow `PEN_a`):** **`FAIL (0/4)`** (`381.1 s`, [v2/results/exp_v2_01_dark_epg_coba.json](v2/results/exp_v2_01_dark_epg_coba.json))
  - `cuba_exact_sfa05`: `cue=19.5 Hz (R=0.807) → early=0.0 (R=0.018) → late=0.0 (R=0.000, err=180.0°, D7=0.0, PENa=0.0, pers=0/32)`
  - `coba_spiking_d7`: `cue=19.6 (R=0.806) → late=0.0 (pers=0/32)`
  - `coba_graded_d7`: `cue=19.5 (R=0.806) → late=0.0 (pers=0/32)`
  - `coba_graded_d7_slow_pena` (`tau_slow=80 ms`, `14,398` syn conserved): `cue=19.5 (R=0.806) → late=0.0 (pers=0/32)`
  - **Takeaway:** Without tonic background / spontaneous drive (unlike in vivo `R`/`LNO` baseline), neither `COBA` shunting, graded `Delta7`, nor slow `PEN_a→EPG` decay can sustain a dark ring attractor past cue offset. No `v783` follow-up triggered per gate.
- **`exp_v2_03` (`ShakB` escape latency + `DLMn_ab` & `vPR6` under `COBA`):** **`SHAKB_PASS=False` (partial win on `PSI` & `DLMn_ab`!)** (`335.7 s`, [v2/results/exp_v2_03_shakb_escape_and_vnc.json](v2/results/exp_v2_03_shakb_escape_and_vnc.json))
  - `Part A` (`10` documented `ShakB` pairs): `TTMn_lat`: `cuba_exact=6.96 ms (16/16)` | `coba_gap_0.0=8.74 ms` → `0.5=8.66` → `1.5=8.54` → `3.0=8.30` → `5.0=8.07 ms (16/16)` *(point-LIF caps pre-spike `dv` at `7 mV` vs in vivo `+70 mV` AP, hence misses `<5 ms` gate)*. **`PSI_lat` rescued `16.3×`:** `134.38 ms (13/16)` → **`8.26 ms (16/16)`** (`2.6 → 5.5 Hz`).
  - `Part B` (`DLMn_ab` tonicity & `vPR6`): **`COBA` slashed non-escape `DLMn_ab` tonic firing:** `P1_100: 161.0 → 29.8 Hz (−81.5%)`, `Ant_JO_120: 182.7 → 69.3 Hz (−62.1%)` vs `Loom_150: 226.4 Hz` (`7.6×` Loom/P1 selectivity vs `1.9×` in `cuba_exact`). **`vPR6 = 0.00 Hz` in BOTH** (honest structural inhibition: `60.95%` inh, net `−2,946` syn).
- **`exp_v2_02` (Closed-loop `0°→180°` & `Sugar→DNa02` conflict: `CUBA-exact` vs `COBA`):** **`PARTIAL (2/4)` both; `COBA S1 = 16/16 (100%) < 45°`!** (`838.1 s`, [v2/results/exp_v2_02_closed_loop_and_sugar_conflict.json](v2/results/exp_v2_02_closed_loop_and_sugar_conflict.json))
  - `Part A` (`K_TURN=15.0`, zero DC subtraction):
    - `cuba_exact`: **`S1 = 19.1° (med 15.0°, 15/16 < 45°, p ≤ 2.02e-4 vs all 3 controls)`** | `S2 = 62.8° (med 60.0°, 6/16 < 45°; vs SHUF +50.44° p=5.63e-4)`
    - **`COBA` (`ge=0.0040, gi=0.0080`):** **`S1 = 17.8° (med 15.0°, 16/16 = 100% < 45°, max=42.0°; vs UNIF −72.75° p=5.19e-5, vs SHUF −72.00° p=2.38e-8, vs OPEN −72.19° p=1.32e-4)`** | **`S2 = 67.3° (med 31.5°, 9/16 < 45°)`** — bimodal saddle (`[0,9,18,24,15,27,12,36,9]` converged cleanly; `[168,177,153,156]` pinned at the `0°` unstable saddle; `FC2_SHUF` drifted away from `0°` during `S1`, creating `+46.88°` / `p=0.012`).
  - `Part B` (`Sugar LB3bc 150 Hz` vs `CX h=90°, g=0°`):
    - `cuba_exact`: `MN9: 5.63 → 7.32 Hz (p=0.025)`, `Fdg: 16.29 → 17.17 Hz`, **`DNa02: +14.41 → +0.59 Hz (−13.82 Hz, p=4.47e-11, −95.9%)`**
    - **`COBA`:** `MN9: 32.65 → 32.87 Hz (p=0.895)`, `Fdg: 10.74 → 11.10 Hz`, **`DNa02: +29.78 → +18.01 Hz (−11.76 Hz, p=7.09e-8, −39.5%)`**

## Audit Gate — Mac Job 49 & Local Verifier (`v2_phase1_audit.json`)
- **Status:** **`PASS` (`ALL 10 CORE CHECKS PASS`)** — Mac Job 49 (`msg_id=614`, `t_a7b18e47`, `--model pro`) archived at [v2/results/audit_v2_job49_phase1_mac.json](v2/results/audit_v2_job49_phase1_mac.json) + local verifier [v2/results/v2_phase1_audit.json](v2/results/v2_phase1_audit.json).
- **Verified Integrity:** `0` AST/hygiene violations; `0/1000` `CUBA-exact` mismatches (`max_abs_diff = 0.0 Hz`); `exc_conservation_diff_syn = 0.0` vs local `MaleCNS v1.0` (`PEN_a→EPG`: `426` edges / `14,398` syn); `B=64` VRAM `1,453.6 MB < 2,500 MB`; `10/10` `ShakB` pairs match Job 48; `4/4` JSONs strictly RFC-8259 finite; **`20/20` Welch t-tests reproduced (`max_rel_p_err = 5.584e-16` [v202=`5.584e-16`, v203=`4.580e-16`], `max_abs_d_err = 4.441e-16`)**.
- **Red-Team Caveats Logged Before V2.2:**
  1. `FC2_SHUF seed=777` artifact (`goal_0 = 120.0°, goal_180 = 220.3°`) explains why `FC2_SHUF` drifted off the `0°` saddle in `S2`.
  2. `i_gap` is in `num`-only (not `g_tot`) in `coba_sim.py` (`~1.2%` LOW severity at `g_gap=5.0`) — clean fix recommended before V2.2/V2.3.
  3. Gap-only equilibrium `v_eq = −46.17 mV < −45.0 mV` threshold (proves why point-LIF `TTMn` cannot fire from `ShakB` alone without chemical/AP surge).
  4. `g_unit_e = 0.0040` locked by `< 2.0 Hz` cutoff excluded Shiu-matched `0.0053` (`loom pop = 2.29 Hz`); `Ant_JO → GF` cross-talk = `4.52 Hz` under `COBA`.
- **Milestone Gate Decision:** **`V2.2 = CONDITIONAL_GO`**, **`V2.3 = CONDITIONAL_GO`** (`4 GO / 4 CONDITIONAL_GO / 4 NO_GO`).

---

## Summary Comparison Table (`CUBA-legacy` vs `CUBA-exact` vs `COBA` vs `COBA+ShakB`)

| Metric | `CUBA-legacy` | `CUBA-exact` | `COBA` (`ge=0.0040`) | `COBA + ShakB` (`g_gap=5.0`) |
|---|---|---|---|---|
| Whole-CNS pop rate (Loom) | `40.75 Hz` *(seizure)* | `2.49 Hz` | **`1.66 Hz`** | — |
| `CX` open-loop `DNa02 (R−L)` | `−56.62 Hz` *(inverted)* | `+14.26 Hz` | **`+29.85 Hz`** | — |
| Closed-loop `S1 (0°)` err | — | `19.1°` (`15/16 < 45°`) | **`17.8°` (`16/16 < 45°`)** | — |
| Closed-loop `S2 (180°)` err | — | `62.8°` (`med 60.0°, 6/16`) | `67.3°` (`med 31.5°, 9/16`) | — |
| `Sugar` `MN9` / `Fdg` | `221.18 / 21.32 Hz` | `5.63 / 16.29 Hz` | **`32.65 / 10.74 Hz`** | — |
| `Sugar → DNa02` suppression | — | `−95.9%` (`p = 4.47e-11`) | `−39.5%` (`p = 7.09e-8`) | — |
| Dark `EPG` persistence | — | `0/32` (`0.0 Hz`) | `0/32` (`0.0 Hz`) | — |
| `GF → TTMn` latency | — | `6.96 ms` (`16/16`) | `8.74 ms` (`16/16`) | **`8.07 ms` (`p = 8.77e-8`)** |
| `GF → PSI` latency | — | `7.08 ms` (`16/16`) | `134.38 ms` (`13/16`) | **`8.26 ms` (`16/16`, `16.3×`)** |
| `DLMn_ab` non-escape (`P1` / `JO`) | — | `161.0 / 182.7 Hz` | **`29.8 / 69.3 Hz`** | — |
| `vPR6` (`P1_100`) | — | `0.00 Hz` | `0.00 Hz` | — |

---

## Milestone V2.2 — Graded Optic-Lobe Front-End (`L1/L2/L3` under `COBA`)
- **`coba_sim.py` polish:** Exact `i_gap` conductance moved into `g_tot` denominator (Job 49 `~1.2%` note fixed) + analog `graded_ext_idx`/`graded_ext_mv` drive; parity regression = **`0` mismatches**.
- **`optic_eye_map.py`:** `901/901` missing lamina hex coords recovered (`L1: 884/892, L2: 886/893, L3: 880/892`).
- **`exp_v2_04` (`150 Hz` sub-threshold baseline, `355.1 s`, [v2/results/exp_v2_04_graded_optomotor.json](v2/results/exp_v2_04_graded_optomotor.json)):** **`FAIL (1/5)` all 3 arms** (`HS=0.00 Hz`, `pop=1.54 / 1.20 / 0.10 Hz` — confirmed `150 Hz` is `~10×` below Arc 5/8A lamina vesicle-release scale).
- **`exp_v2_04b` (calibrated `L1/L2=990 Hz-eq / 7.0 mV`, `L3=1500 Hz-eq / 10.5 mV`, `FRAME_STEPS=20`, `356.7 s`, [v2/results/exp_v2_04b_graded_optomotor_cal.json](v2/results/exp_v2_04b_graded_optomotor_cal.json)):**
  - **`cuba_exact_spiking_L2L3` = `PARTIAL (4/5)`** *(zero manual `T5` shunting hack!)*: `T5a_R DSI = +0.811`, `T5b_R DSI = +0.851`, **`HS(R−L)` `CW=+14.19` vs `CCW=−0.44` (`Fl=+5.69`, `p=8.37e-27`)**, **`DNp15(R−L)` `CW=+0.22` vs `CCW=−1.84` (`Fl=+4.26`, `p=7.92e-5`)**, `pop=14.55 Hz` (missed `<10 Hz`).
  - `coba_spiking_L2L3` = `FAIL (0/5)`: **sharpened `T5` DSI (`T5a_R=+0.895, T5b_R=+0.960`)**, `pop=12.46 Hz`, yet `ge=0.0040` shunted `HS/DNp15` to `0.00 Hz`.
  - `coba_graded_L1L2L3` = `FAIL (1/5)`: `pop=1.14 Hz`, `T5/HS/DNp15=0.00 Hz` (tonic `L1` Glut inhibition + `tau_m=20 ms` damped fast `L2` transient).
- **`exp_v2_05` (true pixel-driven `Loom_Expand / Cloud_Dim / Shrink_Contract / Static_Bright`, `296.0 s`, [v2/results/exp_v2_05_graded_looming_specificity.json](v2/results/exp_v2_05_graded_looming_specificity.json)):**
  - **`cuba_exact_spiking_L2L3` = `PARTIAL (3/4)`**: **`LC4` `L/C/S = 3.4 / 0.0 / 0.0`**, `LPLC2` `3.1 / 0.0 / 3.2`, **`GF` `4.6 / 0.0 / 0.9`** (`TTMn=1.1 Hz`, `pop=6.58 Hz < 10 Hz`).
  - `coba_graded_L1L2L3_chem` & `_shakb` = `FAIL (1/4)` (`pop=0.35 Hz`, all readouts `0.0 Hz`).
- **Mac Job 50 (`msg_id=617`, `t_ae2534bb`, `--model pro`, [v2/results/audit_v2_job50_v22_mac.json](v2/results/audit_v2_job50_v22_mac.json)):** **`PASS (ALL CORE CHECKS PASS)`**
  - **Verified Integrity:** AST/hygiene `PASS` (zero hacks/edits/autograd/DC-sub/CPG); **Job 49 `i_gap` denominator fix `PASS`** (symmetric ohmic+rectifying, stable at `g_gap=1000`); `graded_ext_mv` unit-consistent; `3/3` JSONs strict RFC-8259 finite; **`72/72` stats & `22/22` Welch recomputed (`max_rel_p_err = 6.078e-16`)**; `901/901` missing lamina recovered (`880 L3_L, 12 L2_L, 9 L1_L`).
  - **Two-Stage Collapse Root Cause (`coba_graded_L1L2L3`):**
    1. Stage 1 (`cuba_exact → coba_spiking_L2L3`, no `L1`/graded): cuts `T5a_R` `6.4×` (`0.636 → 0.099`), `T5b_R` `9.4×`, `HS/DNp15 → 0.0` (locked `ge=0.0040` = `0.76×` CUBA EPSP + `2×` inh shunting).
    2. Stage 2 (`coba_spiking → coba_graded_L1L2L3`): cuts `pop` **`11.0×`** (`12.46 → 1.14 Hz` in `04b`, `0.35 Hz` in `05`) via **(a) inverted `L1` polarity** (`LaminaL1ONFilter` depolarized `100%`-Glu `L1` on light, slamming `Mi1 −43.2→−56.9 mV`, `Tm3 −51.9→−61.6 mV`, `L5 −46.8→−58.8 mV` — in vivo, `L1` *hyperpolarizes* to light via `R1–R6` His for double-inversion!), **(b) feedback shunting** of `graded_ext_mv` onto `L2` (`207.4` inh/cell: `C3/Dm15/Dm6/C2`) & `L3` (`98.0` inh/cell: `Dm12/C2`), **(c) `tau_m = 20 ms` `L2` transient attenuation** (`990 → 587 Hz-eq = 59.3%`, `30 ms` lag), and **(d) lost shot-noise crossings**.
  - **Additional Honest Caveats:** `cuba_exact` baseline carries `Flicker` R-bias (`HS=+5.69, DNp15=+4.26`), `pop = 14.55–15.38 Hz (>10 Hz)`, `LPLC2 Shrink=3.25 > Loom=3.15 (p=0.0091)`, `TTMn` non-selective, `Static_Dark` passed `dark=0.0` (treated as bright to `L1`), and `exp_v2_05` `chem == shakb` bit-identical (`GF=0`).
  - **Gate Verdict:** **`V2.3 = CONDITIONAL_GO`** on verified spiking baseline (**do NOT wire collapsed `coba_graded_L1L2L3` until a V2.2b fix corrects `L1` polarity, `ge/inh_ratio`, and `tau_m`/shunting**).

---

## Milestone V2.2b — True-Biology Graded `L1/L2/L3` Rescue (`PASS 5/5` + `PASS 4/4`!)
- **Biophysical Fixes:** `LaminaL1TrueBioFilter` (depolarizes on dark, hyperpolarizes on light → true `R1–R6` His / `L1` Glu double-inversion), `tau_m_graded_ms = 3.0 ms`, `graded_ext_g = 20.0` (conductance-based photoreceptor synapse preventing `207.4/98.0` inh/cell feedback collapse), `Static_Dark → Static_Bright` (`dark=0.0`). Regression: **`PARITY_MM = 0`**, fast lamina `1 ms` `V = −45.34 mV`.
- **`exp_v2_04c` (Optomotor, `384.7 s`, [v2/results/exp_v2_04c_graded_optomotor_v22b.json](v2/results/exp_v2_04c_graded_optomotor_v22b.json)):**
  - `coba_gr_L2L3_ge53_gi80` = **`PASS (5/5)`**: `T5a_R DSI=+0.746, T5b_R=+0.839` | **`HS CW=+44.31 / CCW=−1.96 (Fl=+5.49, p=2.92e-8)`** | **`DNp15 CW=+5.88 / CCW=−5.88 (Fl=+3.53, p=2.92e-8)`** | `pop=8.13 Hz`
  - **`coba_gr_L1L2L3_ge53_gi80` = `PASS (5/5)`**: `T5a_R DSI=+0.706, T5b_R=+0.802` | **`HS CW=+52.55 / CCW=−3.53 (Fl=+4.31, p=2.92e-8)`** | **`DNp15 CW=+9.41 / CCW=−18.82 (Fl=+1.18, p=2.92e-8)`** | **`pop=7.51 Hz`**
  - `coba_gr_L1L2L3_ge53_gi106` = `FAIL (2/5)`: `T5a_R DSI=+0.858, T5b_R=+0.966` | `HS=+0.78 / 0.00` | `DNp15=0.00` | `pop=5.76 Hz` *(auto-selector quirk picked `gi=0.0106`; `exp_v2_05b` explicitly invoked winning `5/5` `ge=0.0053, gi=0.0080` via CLI).*
- **`exp_v2_05b` (Pixel Looming, `317.2 s`, [v2/results/exp_v2_05b_graded_looming_v22b.json](v2/results/exp_v2_05b_graded_looming_v22b.json)):** **`PASS (4/4)` ON ALL 3 ARMS!**
  - `coba_gr_L2L3_chem`: `LPLC2 L/C/S = 6.2 / 0.0 / 5.6` | **`LC4 = 5.7 / 0.0 / 0.0`** | **`GF = 1.4 / 0.0 / 0.0`** | `TTMn = 3.6` | `pop = 4.43 Hz`
  - `coba_gr_L1L2L3_chem`: `LPLC2 = 6.3 / 0.1 / 5.7` | **`LC4 = 4.9 / 0.0 / 0.0`** | **`GF = 1.4 / 0.0 / 0.0`** | `TTMn = 2.1` | `pop = 4.16 Hz`
  - `coba_gr_L1L2L3_shakb` (`g_gap=5.0`): `LPLC2 = 6.4 / 0.1 / 5.3` | **`LC4 = 4.9 / 0.0 / 0.0`** | `GF = 0.0 / 0.0 / 0.0` | **`TTMn = 7.1 Hz` (`3.4×`!)** | `pop = 4.11 Hz`
- **Mac Job 51 (`msg_id=619`, `--model pro`, [v2/results/audit_v2_job51_v22b_mac.json](v2/results/audit_v2_job51_v22b_mac.json), `112,672 B`):** **`ALL CORE INTEGRITY CHECKS PASS (10/10)`** — **`V2.3 = CONDITIONAL_GO`** *(upgraded from Job 50's `NO_GO` graded front-end)*; local verifier [v2/results/v2_phase1_audit.json](v2/results/v2_phase1_audit.json) **`PASS` (`hygiene=PASS | json=PASS | j48=True | j49=True | j50=True | j51=True`)**.
  - **Hygiene & Stats:** `0` violations across `coba_sim.py`, `optic_eye_map.py`, `exp_v2_04c`, `exp_v2_05b` (zero backprop / per-edge edits / DC-sub / T4-T5 hacks / CPGs); strict RFC-8259 finite `TRUE` on both JSONs; **`54/54` stats recomputed (`max_rel_p_err = 2.264e-16`)**: `46` `mannwhitney_zero_var` (`p = 2.9225e-8` asym / exact `3.3273e-9`), `8` `identical_zero_var`. **Honest caveat:** all 16 trials are bit-identical deterministic copies (`n_eff = 1`, zero Poisson shot noise), so `p = 2.92e-8` overstates inferential confidence on small margins (e.g., `LPLC2 Loom=6.31 vs Shrink=5.65 Hz`, `+11.7%`).
  - **Math & Polarity:** `tau_m_graded_ms=3.0 + graded_ext_g=20.0` is unconditionally stable and isolated (`tau_eff <= 0.143 ms`, empirical mean `94.6%` photoreceptor clamp, mean `g_i = 0.132 / max 1.93`). `L1_truebio` polarity verified (`0.0` bright, `1.0` dark onset → `0.25` sustained). **Honest caveat:** **OFF/`T5`-only rescue** — `T4a/T4b = 0.0 Hz` everywhere because `L1_truebio` clips `≥ 0.0` and `Mi1/Tm3` lack spontaneous baseline activity to disinhibit. Note also bilateral optomotor asymmetry (`HS_R CW=52.55 vs HS_L CCW=3.53`, `14.9×`; `DNp15_L CCW=18.82 vs DNp15_R CW=9.41`, `2.0×`) and heavy global scalar calibration (`GRADED_GAIN_HZ=1000.0`, `L3_DEPOL_MV=10.5`, `tau_m_graded_ms=3.0`, `graded_ext_g=20.0`).
  - **SURPRISING 5-Arm CPU `ShakB` Ablation (`30`-step parity `3.815e-6 mV`):** Disproves naive "direct `GF→TTMn` rectifying drive"!
    - `chem_only`: `GF = 2.14 Hz (3 spk)` | `TTMn = 3.57 Hz (5 spk)` | `PSI = 0.00 Hz (0 spk)` | `AMMC_A1 = 20 spk` | `LPLC2 = 6.76 Hz` | `LC4 = 5.34 Hz` | `DLMn_ab = 137.9 Hz`
    - `rect_ttmn_psi_only` (`4` one-way pairs, no `AMMC-A1` ohmic): **100% spike-identical to `chem_only`!** `GF = 2.14 Hz (3 spk)` | `TTMn = 3.57 Hz (5 spk)` | `PSI = 0.00 Hz` | `AMMC_A1 = 20 spk` | `LPLC2 = 6.76 Hz` *(even though `TTMn` mean `v` rose `−51.33 → −50.84 mV`)*
    - **`ohmic_ammc_only`** (`6 GF↔AMMC-A1` pairs = `15.0*g_L` load/GF, **zero `GF→TTMn` gap junction!**): **`GF = 0.71 Hz (1 spk)`** | **`TTMn = 10.71 Hz (15 spk)`** | `AMMC_A1 = 3 spk` | `LPLC2 = 6.29 Hz` | `LC4 = 5.14 Hz` *(quenched `GF` & `AMMC-A1` AND drove the entire `TTMn` jump + shifted `LPLC2/LC4` via `AMMC-A1`'s `10,767 LC4` synapses and recurrent brain pathways!)*
    - `full_shakb_as_coded`: `GF = 0.00 Hz (0 spk)` | `TTMn = 9.29 Hz (13 spk)` | `PSI = 0.00 Hz` | `DLMn_ab = 138.6 Hz`
    - `full_shakb_sym_rect`: `GF = 0.00 Hz (0 spk)` | `TTMn = 10.00 Hz (14 spk)` | `PSI = 0.00 Hz` | `DLMn_ab = 140.0 Hz`
  - **Code & Readout Defects Flagged:** Rectifying `ShakB` pairs in `coba_sim.py` (L425–439) are one-way voltage followers (zero reverse load onto `GF`; ohmic pairs are symmetric & denominator-fixed); `PSI = 0.00 Hz` everywhere; `DLMn_ab` is hyperactive & inverted (`Shrink 195–206 Hz > Loom 145–154 Hz`, `Cloud 24–32 Hz`); `exp_v2_04c` L266 auto-selector quirk picked `FAIL 2/5 gi=0.0106` (bypassed via CLI in `exp_v2_05b`).
  - **Job 51 Pre-V2.3 Polish List:** (1) fix `exp_v2_04c` L266 auto-selector to require `verdict == 'PASS'` & freeze `(ge=0.0053, gi=0.0080)`; (2) make rectifying `ShakB` current-conserving symmetrically on `pre`/`post` (or document voltage-follower semantics); (3) split ohmic `GF↔AMMC-A1` vs rectifying `GF→TTMn/PSI` `g_gap` sweeps; (4) add stochastic photoreceptor/conductance noise across multi-seed runs (`n_eff ≥ 16`); (5) expand V2.3 check suites (`GF > 0`, `PSI`, `DLMn_ab` Loom vs Shrink, `LPLC2` Loom/Shrink ratio, `T4a/T4b`).

---

## Milestone V2.3 — Job 51 Engine Polish, Split `ShakB`, Isolated MuJoCo `4.2` & Closed-Loop `AN+SA` Feedback
- **Engine Polish & Isolated MuJoCo Setup:**
  - [coba_sim.py](v2/engine/coba_sim.py): added `g_gap_ohmic`, `g_gap_rect`, KCL-exact `rect_gap_symmetric=True` (instantaneous KCL residual `0.0`), `graded_noise_mv_std`, and causal post-delay `silence_idx` (outputs masked; somas keep firing). All 5 unit tests PASS (`TEST_A_PARITY_MM=0`, symmetric rect load `−0.1474 mV`, reverse bias `PASS`, split independence `PASS`, `v_std=0.2627 mV`, `silence_idx spk1=0/spk3=1`).
  - [exp_v2_04c_graded_optomotor_v22b.py](v2/experiments/exp_v2_04c_graded_optomotor_v22b.py): line 278 auto-selector fixed to require `a106["verdict"] == "PASS"`.
  - Isolated `.venv_v2` (`mujoco 4.2.0`, `numpy 2.6.0`; `.venv` untouched; `.venv_v2/` added to `.gitignore`): [mujoco_fly_worker.py](v2/engine/mujoco_fly_worker.py) & [embodied_fly_body.py](v2/engine/embodied_fly_body.py) (`1.23 s` wall-clock for `B=16 × 1.0 s`).
- **Mac Job 52 (`msg_id=620`, `--model pro`, [v2/results/audit_v2_job52_v23_embodied_wiring_mac.json](v2/results/audit_v2_job52_v23_embodied_wiring_mac.json), `1.48 MB`):**
  - `zero_overlap_check = True` (`0` overlaps across 12 canonical MN pools: `T1 50/8`, `T2 40/8`, `T3 51/7`, `TTMn=2`, `PSI=2`, `DLMn_ab=2`, `DLMn_cf=8`, `DVMn=14`, `wSteer=32`).
  - `rootSide` populated on `6,326/6,339` `vnc_sensory` (`somaSide` only `2/6,339`); `somaSide` on `708/708` `vnc_motor+PSI` and `1,846/1,846` `ascending_neuron`. **EM asymmetry disclosed:** `CO T1 L=45 / R=18`.
  - **`SA` bypass discovery:** `SA_proprio_direct_to_brain_raw_syn = 79,216` vs `vnc_sensory_proprio_to_AN_raw_syn = 127,945` (**`38.2%` bypass share**; `SA` = `4.39%` of total ascending→brain raw syn). `vnc_sensory → AN` is strongly excitatory (`ei_index = 0.952`, `58.2%` contra / `41.8%` ipsi).
- **`exp_v2_06` (`770.8 s`, [v2/results/exp_v2_06_shakb_split_and_stochastic_check.json](v2/results/exp_v2_06_shakb_split_and_stochastic_check.json)):**
  - **`STOCH_OPTO` (`n_eff=16`, `noise=0.35 mV`): `PASS (6/6)`** — `T5a=+0.703, T5b=+0.798` | **`HS CW=+53.09 (sd=1.39) vs CCW=−4.14 (p=1.19e-28, d=56.01)`** | **`DNp15 CW=+8.24 (sd=2.01) vs CCW=−17.35 (sd=2.99, p=3.01e-21, d=10.03)`** | `Flicker HS=+6.64, DNp15=+4.93` | `pop=7.51 Hz`.
  - **Split Symmetric `ShakB` Looming Sweep (`BEST_SPLIT = ohm_0.0_rect_0.0`):**
    - `ohm_0.0_rect_0.0`: **`GF=2.05 (sd=0.97, p=4.33e-7 vs Cloud)`** | `TTMn=5.09` | `PSI=0.00` | `AMMC=3.68` | **`LC4=5.22/0.00/0.00 (p=4.44e-24)`** | `LPLC2 L/S=1.15× (6.51/0.06/5.67, p=4.96e-16)` | `DLMn L/S=144.8/199.3` (inverted) | `T4=0.00 Hz` | `pop=4.10 Hz`.
    - `ohm_0.0_rect_5.0`: `GF=0.31 (sd=0.37)` | `TTMn=5.04` | `AMMC=2.99` *(symmetric rectifying `ShakB` drains `GF` `6.6×` with NO jump boost!)*
    - `ohm_0.0_rect_15.0`: `GF=0.09 (sd=0.24)` | `TTMn=4.11` | `ohm_0.5_rect_5.0`: `GF=0.13, TTMn=5.04` | `ohm_0.5_rect_15.0`: `GF=0.00, TTMn=5.13` | `ohm_5.0_rect_5.0`: `GF=0.00, TTMn=4.96, AMMC=0.49`.
    - **Mechanism:** Proves V2.2b's `TTMn 2.14→7.14 Hz` depended on Job 51's asymmetric one-way voltage follower; under KCL-exact symmetric rectifying `ShakB`, single-compartment point-LIF `GF` (capped at `7 mV` pre-spike `dv`) drains into sub-threshold `TTMn`/`AMMC-A1` instead of driving takeoff.
- **`exp_v2_07` (`340.3 s`, 5 causal arms, [v2/results/exp_v2_07_embodied_locomotion_an_feedback.json](v2/results/exp_v2_07_embodied_locomotion_an_feedback.json)):**
  - **Headline Neural `AN+SA` Tonic Gain Brake (`n_eff=16` Welch `t`):**
    - `intact_closed_loop`: `AN=9.55→16.10→11.87 Hz` (`+68.6%` slip surge) | `MDN=14.52` | `DNa02=8.75` | `DNp09=5.09` | `GF=0.28` | `oDN1=139.9` | `pop=2.55 Hz`.
    - `an_silenced` (`1,846` ANs): **`MDN=120.22 (8.3×, p=1.10e-10)`** | **`DNa02=28.25 (3.2×, p=9.48e-19)`** | `DNp09=0.78 (p=6.16e-4)` | `GF=3.69` | `AN_soma=15.86` | `pop=2.59 Hz`.
    - `an_plus_sa_silenced` (`2,379` cells): **`MDN=126.61 (p=2.03e-28, d=−17.33)`** | **`DNa02=29.84 (p=4.34e-23)`** | `DNp09=0.94 (p=8.45e-4)` | `GF=4.16` | `AN_soma=16.13` | `pop=2.25 Hz`.
    - `proprio_open_loop`: `MDN=70.77 (p=2.27e-20)` | `DNa02=13.91 (p=2.74e-8)` | `DNp09=0.88` | `AN=5.76` | `pop=1.11 Hz`.
    - `sham_shuffled_feedback`: **`MDN=12.72`** | `DNa02=10.53` | `DNp09=2.22 (p=1.28e-2)` | `AN=9.94` | `pop=2.62 Hz` *(proves tonic non-specific ascending gain, not patterned proprioception, maintains the `MDN` brake!)*.
  - **Honest Kinematic NULL (`p = 0.41–0.99`):** `disp` (`19.28` vs `19.15–21.59 mm`), `up` (`0.94–0.95`), `roll_rms` (`26.7°–28.8°`), `yaw_rec` (`+18.3°` vs `+11.8°..+41.1°`) showed no statistically significant closed-loop advantage.
- **`exp_v2_08` (`397.8 s`, [v2/results/exp_v2_08_embodied_escape_and_grooming_loop.json](v2/results/exp_v2_08_embodied_escape_and_grooming_loop.json)):**
  - **Part A — Escape (`ohm=0.0, rect=0.0`):** `intact_closed_loop` hits `LC4=5.15/0/0 (p=1.29e-16)`, `LPLC2=6.22/0.04/5.41 (p=5.49e-22)`, `GF=1.15`, `TTMn=23.12 Hz` (`4.5×` disembodied `5.09 Hz` via stance load), `DLMn=196.4`, raw **`z_L=77.84 ± 218.47 mm`** *(driven by **Lane-10 MuJoCo contact outlier `896.82 mm`**; 15/16 mean `23.24 ± 6.09 mm`, median `22.70 mm`, vs Cloud `23.68 mm` `p=0.338` & Shrink `23.92 mm` `p=0.339`)*. `an_silenced`: **`GF` jumps `22×` (`1.15→25.31 Hz`)**, `TTMn=45.68`, `DLMn=110.8`, `z_L=18.25 ± 6.12 mm`. `sym_rect_5_0`: `GF=0.00`, `TTMn=27.81`, `z_L/C/S=19.60/19.73/22.42 mm`.
  - **Part B — Grooming (`BM_InOm=743, JO=595`):** `intact`: `aDN=103.5, T1_fl=5.71, T23_ext=50.6, prox_max=0.010, oDN1=2.50` | `an_silenced`: **`aDN=191.4 (p=8.76e-23)`**, **`T1_fl=0.84 (p=1.31e-27)`**, `oDN1=0.00` | `proprio_open_loop`: `aDN=179.9`, `T1_fl=6.53`, **`T23_ext=26.1` (halved!)**, `oDN1=0.00`. Honest kinematic NULL (`prox_max=0.010–0.012`).
- **Mac Job 53 Final Red-Team Audit (`msg_id=622`, `--model pro`, [v2/results/audit_v2_job53_v23_mac.json](v2/results/audit_v2_job53_v23_mac.json), `186,243 B`) & Local Verifier ([v2/results/v2_phase1_audit.json](v2/results/v2_phase1_audit.json)):**
  - **`ALL 11 CORE INTEGRITY CHECKS PASS`** | Local verifier: `hygiene=PASS | json=PASS | j48..j53=True | e06..e08=True`.
  - **`122/122` stats recomputed:** `104 welch_t` (`83` both `sd>0`, `21` one-sided zero-var), `18` zero-var MW; **`max_rel_p_err = 9.549e-16`**, **`max_abs_d_err = 7.105e-15`**.
  - **`8/8` non-clamped Brain hubs match Job 52 3-hop anatomical EI sign** (note: `DNa02`/`aDN1-2` missed by 2-hop, captured by 3-hop).
  - **MuJoCo Confounds Audited Honestly:** passive stance righting spring `0.18 N·m/rad` (`~1.12·W·0.1 m`, `roll f_n=52.5 Hz`, `ζ=18.3`), direct `fwd_thrust`/`yaw_torque` & `aDN` shortcuts, aggressive `TTMn` jump impulse (`up to 26.4·W`) + airborne `DLMn` lift (`0.65–0.975·W`), `j_flex` axis swinging `T1L` outward (`+Y`), exogenous `EPG` yaw oracle, `DNa02_L` fallback bug in `exp_v2_07`, `obs[27:30]` units docstring mismatch (`g` not `m/s²`), and `silence_idx` somatic-vs-output readout caveat.
  - **Overall Decisions:** **`v7.0` Web Observatory = `CONDITIONAL_GO` (`3 GO / 2 CONDITIONAL_GO / 5 NO_GO`)**; **Volume 2 Preprint = `GO_WITH_HONEST_NEGATIVE_RESULTS` (`4 GO / 2 CONDITIONAL_GO / 4 NO_GO`)**.
- **Mac Job 54 Final Release Audit (`msg_id=624`, `--model pro`, [v2/results/audit_v2_job54_release_v7_mac.json](v2/results/audit_v2_job54_release_v7_mac.json), `2,213 B`):** **`overall_release_v7_verdict = "PASS_WITH_CAVEATS"`** — **`10/10` core checks `TRUE`** (`metrics_match_jobs_48_53_verbatim = true`, zero backprop/per-edge/DC-sub/CPG, KCL-exact `ShakB`, causal `silence_idx`, strict RFC-8259 finite JSON). Shipped **Preprint v3.0 PDF** (`1.65 MB`, `4 × 300 DPI` figures) & **Window Into the Mind `v7.0`** (`coba.html`, `3.372 MB COBASUB1`, `27,368 N / 667,131 E / 3,551 graded`, `0` browser console errors, `v6.0` `6/6 PASS` zero regressions).
