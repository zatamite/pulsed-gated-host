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
