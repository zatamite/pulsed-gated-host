# Arc 8 Master Lab Log — Full `MaleCNS v1.0` Brain + VNC (`8A`, `8B`, `8C`, `8D`)

**Charter:** [THEORY_ARC8.md](THEORY_ARC8.md)  
**Frozen Baselines:** Arcs 1–7 (`e036c82`), *Window Into the Mind `v5.0`* (`29b6f64` / `gh-pages 78bb43b`), `src/neurons.py`, `src/connectome.py`  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`--model pro` over direct 1 Gbps Ethernet)

---

## Stage 0 (`G_8_0`) — Mac Job 42 Blueprint, `min_w` VNC Audit & `fruDsx` Roster
- **Status:** **`PASS`** — [audit_arc8_malecns_blueprint_mac.json](results/arc8/audit_arc8_malecns_blueprint_mac.json) (`904,180 B`, `msg_id=597`, `thread_id=t_ed0b8eea`, Mac M4 `pro`, `43.03 s`, strict RFC-8259 finite).
  - **Global `MaleCNS v1.0`:** `164,587` traced neurons, `25,563,197` raw `min_w=1` edges (`24,624,743` nonzero under `NT_HYGIENE`) vs `6,235,682` at `min_w=5` (`75.61%` edges / `27.65%` synapses dropped, `4.1×` compression). `48` `DN → VNC → MN` pathways lose `> 25%` drive at `min_w=5` → **primary truth runs at `min_w=1`, with matched `min_w=5` comparisons**.
  - **8A Symmetry (`CONDITIONAL_GO`):** `FC2→PFL3` L−R asym **`+1.717%`** (vs `v783` `+14.41%`); `T4a/T5a→HS` **`-1.635%`**; `HS→DNp15` **`-12.974%`** (vs `v783` `-52.94%`). `L3_L` missing `880/880` raw `assignedOlHex1/2` (`880/880` recoverable via outgoing medulla targets, `med w = 72`).
  - **8B Brain → VNC → MN (`CONDITIONAL_GO`):** `GF (DNp01) → TTMn` chem = `90` syn (`2` edges, `100%` `min_w=5`; **`ShakB` electrical gap-junction caveat documented**), 2-hop = `10,607` (`31.29%` loss at `min_w=5`). `groom_DNs → T1/T2/T3` 2-hop = **`1.51M / 37.5k / 30.8k` (`40.3×` `T1` selectivity)**.
  - **8D Male Courtship / Wing-Song (`GO`):** `47` canonical `P1_strict` (`coexpress_high + male-specific`), `pIP10 (2)`, `pMP2 (2)`, `vPR6 (8)`, `dPR1 (2)`, `vMS11-16 (36)`. `P1→pIP10=344`, `pIP10→dPR1=1,112`, `pIP10→vPR6=65`, `vPR6→wing_steer` 1-hop=`1,186` / 2-hop=`3.998M`. CPU LIF (`n=1,129`, `min_w=1`): `P1(100 Hz)` drives `pIP10=21.25, dPR1=42.19, vMS11-16=24.54, wSteer=23.42 Hz`; `+looming` drops `dPR1 -15.31 Hz (p=1.75e-3)` & `vMS11-16 -17.81 Hz (p=7.55e-11)` while `GF=411.6 Hz / TTMn=85.9 Hz`.
  - **8C Ascending Neurons (`GO`):** `6,339` `vnc_sensory` + `1,846` `ascending_neuron` verified; top GABAergic AN into Escape is **`AN12B001`** (`10797/10689`).
- **Deliverables expected:** `results/arc8/audit_arc8_malecns_blueprint_mac.json` (`bodyId`-verified `8A/8B/8C/8D` rosters, `NT_HYGIENE`, `min_w=1` vs `5` bottleneck audit, `GF → TTMn` chemical vs missing-`ShakB` inventory, `assignedOlHex1/2` bilateral eye symmetry, `pC1` `fru+ dsx+` / `LC10a` IDs).

## Stage 1 (`G_8A`) — Cross-Sex Symmetry Verdict (`CX PFL3 → DNa02` & `Optomotor T4/T5 → HS → DNp15`)
- **Status:** **`PARTIAL` (`4/6` checks — HUGE `CX DNa02` RESCUE!)** — [exp_a8_01_malecns_cx_and_optomotor.json](results/arc8/exp_a8_01_malecns_cx_and_optomotor.json) (`633.0 s` total RTX, `164,587` traced neurons, `min_w=1`, `NT_HYGIENE`, `NoClamp`, `Slowpoke SFA`, zero weight edits, zero DC subtraction).
  - **Part 1 (`496.5 s`, `reps=8` per `(goal, heading)`): `MaleCNS` FIB-SEM COMPLETELY RESCUES RAW `DNa02`!**
    - `FC2=0` `DNa02 (R−L)` baseline DC offset: **`+0.04 Hz`** (vs `FlyWire v783` `+55 to +73 Hz` unilateral spin!).
    - `goal=  0°`: `PFL3 r²=0.961 (p=0.004)` | **Raw `DNa02 r²=0.804`, `[-11.6, +13.6] Hz`**
    - `goal= 90°`: `PFL3 r²=0.985 (p=0.001)` | **Raw `DNa02 r²=0.975`, `[-10.9, +7.5] Hz`**
    - `goal=180°`: `PFL3 r²=0.976 (p=0.003)` | **Raw `DNa02 r²=0.918`, `[-11.9, +8.3] Hz`**
    - `goal=270°`: `PFL3 r²=0.987 (p=0.004)` | **Raw `DNa02 r²=0.918`, `[-10.6, +5.9] Hz`**
    - Paired `0° vs 180°` swap (`NoClamp`, contralateral sign exact!): `h=90°` `PFL3 -7.16 vs +10.07 (p=1.37e-13, d=-13.83)` → **`DNa02 +13.59 vs -11.88 (p=5.47e-5, d=+3.18)`**; `h=270°` `PFL3 +5.47 vs -12.64 (p=4.04e-13, d=+13.13)` → **`DNa02 -8.44 vs +5.16 (p=3.32e-3, d=-1.79)`**.
  - **Part 2 (`136.5 s`, `reps=16`, `CT1=[5, 141]` zeroed, `L3_L 880/880` recovered):** Strong directional modulation, **but R>L DC bias prevents strict zero-cross sign inversion:**
    - `CW`: `T5a=5.16/12.80 | HS=144.9/233.7 (R-L=+88.77) | DNp15=18.8/114.8 (R-L=+96.06)`
    - `CCW`: `T5a=6.88/9.57 | HS=174.6/202.9 (R-L=+28.27) | DNp15=41.1/90.0 (R-L=+48.88)` (`DNp15_L` alive at `41.1 Hz`, vs `0.0 Hz` dead in `v783`!)
    - `Flicker`: `HS R-L=+16.85 | DNp15 R-L=+15.62` | `Static_Dark`: `0.00 Hz` everywhere.
    - `CW vs CCW`: `HS diff=+60.50 Hz (p=1.81e-41, d=48.98)`, `DNp15 diff=+47.19 Hz (p=1.40e-19, d=11.28)`.
  - **Mac Job 43 (`--model pro`, `343,054 B`, [audit_arc8_job43_8a_redteam_mac.json](results/arc8/audit_arc8_job43_8a_redteam_mac.json)):** Zero backprop/edits/DC-sub verified; `py_compile` OK; recomputed `FC2=0` DC = **`+0.039 Hz (p=0.916)`** vs `v783 +53.4 Hz`. Ruled out `L3_L` propagation as optomotor bias (`L3_R` leave-all-out **`r=1.0000`**; `Flicker` still shows `T5a R/L=1.790×`, `HS=1.337×`, `DNp15=2.397×`) — root cause is intrinsic **`MaleCNS` `T5a` upstream L/R asymmetry** (`65.94 vs 96.78` net/cell) compounded by `HS→DNp15` gain (`0.224 vs 0.401`). Graded `CX PFL3→DNa02` **`CONDITIONAL_GO`** (honest goal-probe readout, not unconditional autopilot yet).

## Stage 2 (`G_8B`) — Brain → VNC → Real Motor Neurons (`Escape`, `T1 Grooming`, `Locomotion`)
- **Status:** **`PARTIAL` (`4/5` checks)** — [exp_a8_02_vnc_escape_groom_loco.json](results/arc8/exp_a8_02_vnc_escape_groom_loco.json) (`281.9 s` total RTX, `reps=12`, `min_w=1` primary + `min_w=5` comparison, `NT_HYGIENE`, zero weight edits, zero manual CPGs).
  - **Escape (`LPLC2+LC4 150 Hz`):** `DNp01_GF = 408.0 Hz` → **`TTMn = 81.03 Hz (p=4.40e-19, d=55.35)`**, `DLMn_ab = 307.75 Hz`, `DLMn_cf = 286.23 Hz`, `DVMn = 154.89 Hz` *(purely chemical; `ShakB` electrical gap-junction caveat documented; note `DLMn_ab` also fires `148–220 Hz` tonically across non-escape DNs)*.
  - **Front-Leg (`T1`) Grooming Selectivity (`min_w=1`):**
    - `groom_ant_120 (JO)`: `aDN1=237.5, DNg11=20.3 Hz` → **`T1=25.24 vs T2/T3=7.69/4.55 Hz (4.13×, p=5.89e-26, d=25.00)`**.
    - `groom_eye_120 (BM_InOm)`: `aDN1=44.1, DNg11=3.4 Hz` → **`T1=10.50 vs T2/T3=2.73/4.39 Hz (2.95×, p=0.0112, d=1.24)`** *(high trial SD missed strict `p < 0.001`)*.
    - `groom_eye_plus_ant_120`: `aDN1=205.6, DNg11=20.0 Hz`, `T1=24.39 vs T2/T3=6.35/3.70 Hz (4.85×)`.
  - **Locomotion & `DNa02` L/R Lateralization:** `oDN1 vs MDN cos = 0.712`, `oDN1 vs DNp09 cos = 0.665`. **Unilateral `DNa02_L` vs `DNa02_R` lateralizes real `T1_leg (L−R)`: `+3.40 vs -0.16 Hz (diff=+3.56 Hz, p=5.08e-15, d=11.11)`!**
  - **`min_w=5` ("tiny hairs") casualty:** `TTMn` dropped **`81.03 → 67.84 Hz (-16.3%, p=3.01e-12)`**; `groom_eye T1` collapsed **`10.50 → 2.96 Hz (-71.8%, p=7.00e-3)`** (inverting selectivity to `T3=7.12 Hz`); `groom_ant T1` dropped `25.24 → 22.04 Hz (-12.7%, p=0.0114)`.

## Stage 3 (`G_8D`) — Sex-Specific Male Courtship / Wing-Song Circuit (`fruDsx → pIP10/pMP2 → vPR6/dPR1 → Wing MNs`)
- **Status:** **`PASS` (`5/5` checks)** — [exp_a8_04_malecns_courtship_song.json](results/arc8/exp_a8_04_malecns_courtship_song.json) (`281.0 s` total RTX, `reps=16`, `min_w=1` primary + `min_w=5` comparison, `NT_HYGIENE`, zero weight edits, zero manual CPGs).
  - **`P1_strict (47n @ 100 Hz)`:** `pIP10 = 37.94 Hz (p=6.96e-17, d=14.64)`, `dPR1 = 48.82 Hz (p=1.60e-15, d=11.86)`, `vPR6 = 0.0 Hz`, `vMS11_16 = 23.26 Hz`, **`wing_steering_MNs = 28.29 Hz (p=2.98e-22, d=33.50)`** (`GF=0.0, TTMn=0.0`).
  - **`LC10a (275n @ 120 Hz)`:** `pIP10=89.7, dPR1=192.5, vMS=69.5, wSteer=55.46 Hz` (`LC10a+P1`: `pIP10=101.9, dPR1=58.1, wSteer=31.13 Hz`).
  - **Causal `pIP10 + pMP2` Silencing (in-loop, zero `W_csr` edits):** `dPR1 48.82 → 17.35 Hz (-64.5%, p=7.09e-15, d=-5.08)`, `vMS 23.26 → 7.65 Hz (-67.1%, p=5.55e-17, d=-6.18)`, **`wSteer 28.29 → 10.21 Hz (-63.9%, p=1.52e-19, d=-10.16)`**.
  - **Predator Loom Interrupt (`LPLC2+LC4 150 Hz`):** **Zeros ALL 3 courtship hubs** (`pIP10 37.94→0.00, p=6.96e-17`; `dPR1 48.82→0.00, p=1.60e-15`; `vMS 23.26→0.00, p=9.61e-17`) while firing `GF=408.0 Hz, TTMn=80.6 Hz` (`wSteer=28.55 Hz`, `p=0.473`, escape flight wing steering).
  - **`min_w=5` Stability:** Preserved cleanly (`pIP10=38.3, dPR1=51.7, vMS=25.1, wSteer=27.79 Hz`; loom `TTMn=69.7 Hz`).

## Stage 4 (`G_8C`) — Unified Multi-Behavior Action Selection & Ascending Proprioceptive Feedback
- **Status:** **Literal `FAIL` (`2/5` checks — rich biological signal!)** — [exp_a8_03_unified_action_selection_an.json](results/arc8/exp_a8_03_unified_action_selection_an.json) (`329.4 s` total RTX, `reps_p1=8, reps_p2=16`, `min_w=1`, single unified Brain+VNC network, zero `if/else` arbiters).
  - **Predator Looming as Apex Interrupt:** `Sugar+Loom`: `MN9 6.25 → 0.00 Hz (p=5.81e-5, d=-4.29)`, `TTMn 0.88 → 72.06 Hz (p=1.62e-18)`; `Eye+Loom`: `aDN1 21.47 → 0.00 Hz (p=0.0717, d=-1.06)`, `TTMn=108.9 Hz`; `Courtship+Loom`: `pIP10 37.94 → 0.00 Hz (p=3.59e-9, d=-17.79)`, `TTMn=80.7 Hz`.
  - **Bitter Cutoff (`MaleCNS LB3bc=34n`):** `MN9 6.25 → 3.60 Hz (-42.4%, p=0.0617)` (missed hardcoded `diff < -10.0 Hz` & `p < 0.001`).
  - **Emergent `P1 → MN9` Licking Coupling:** `Courtship (P1_100)` alone fired `MN9=21.6 Hz`, and `Courtship+Sugar` boosted `MN9` **`6.25 → 45.00 Hz (p=7.94e-3, d=+1.83)`**!
  - **Ascending Proprioceptive Feedback (`AN` intact vs in-loop silenced, exact same seed):** `AN12B001` brakes `DNp01` (`392.76 vs 397.39 Hz, p=2.15e-20`); `sensANhub` strongly modulates `Eye aDN1` (**`133.38 vs 230.48 Hz, -97.10 Hz, p=2.91e-15`**) and `Courtship pIP10` (**`17.46 vs 46.91 Hz, -29.45 Hz, p=5.73e-21`**) while boosting `T1` (`+4.89 Hz, p=2.45e-8`) and `wSteer` (`+7.99 Hz, p=6.68e-7`).

## Close-Out (`G_8_AUDIT`) & `Window Into the Mind v6.0` Tab Gate List
- **Status:** **`PASS`** — Local [audit_arc8_closeout_verify.py](experiments/arc8/audit_arc8_closeout_verify.py) (`hygiene=PASS`, `json=PASS`) + **Mac Job 44 (`msg_id=601`, `--model pro`, `113,717 B`, [audit_arc8_job44_closeout_mac.json](results/arc8/audit_arc8_job44_closeout_mac.json))**:
  - **Code & JSON Integrity:** `overall_audit_integrity_verdict = PASS`; `0` backprop/autograd/optimizer hits, `0` per-edge weight edits, `0` DC-offset subtractions, `ZERO_MANUAL_CPGS`, `ZERO_ACTION_ARBITERS`, `all_strict_rfc8259_finite = true`; `max_relative_p_value_error = 4.05e-7`, `exp_a8_01_part1_max_sin_r2_error = 1.11e-16`.
  - **Strict Mac Job 44 `v6.0` `MaleCNS +VNC` Gate List (`1 GO`, `4 CONDITIONAL_GO`, `5 NO_GO`):**
    - **`GO`:** `Courtship_Looming_Interrupt`.
    - **`CONDITIONAL_GO`:** `Escape_GF_to_TTMn_DLMn` (`ShakB` caveat; don't show raw `DLMn` as escape-only), `Grooming_JO_BM_InOm_to_T1_leg` (`min_w=1`), `Courtship_P1_LC10a_to_pIP10_dPR1_vMS_wingMNs`, `CX_PFL3_DNa02_Goal_Probe` (open-loop probe only).
    - **`NO_GO` (excluded from `malecns.html`):** `Feeding_LB3bc_LB1ad_MN9`, `Courtship_P1_to_MN9_Licking`, `Optomotor_DNp15_Autopilot`, `Locomotion_CPG_Autopilot`, `AN_Proprioceptive_Autopilot`.
