# pulsed-gated-host — *Putting the River in the Riverbed* (Volumes 1–4 Complete — Release `v10.3`)

Computational neuroscience falsification lab testing zero-backpropagation learning, surprise gating, conductance-based biophysics (`COBA`), KCL-exact `ShakB` gap junctions, graded lamina/medulla vision (`ON` `T4` + `OFF` `T5` with `Mi4/Mi9/C3`), Central Complex compass persistence (`V4.11b` slow NMDA), cross-sex connectome scaling (`♀` vs `♂` Rosetta Stone), larval compartment-annotated MB learning, whole-CNS ascending-neuron (`AN+SA`) tonic gain braking, and **zero-shortcut embodied MuJoCo `4.2.0` closed-loop walking, grooming, and escape** across **three real published *Drosophila* EM connectomes** (**Adult ♀ `FlyWire v783`**, **Adult ♂ `MaleCNS v1.0`**, and **Larva L1 `Winding et al. 2023`**) using pure PyTorch CUDA sparse matrix-matrix (`SpMM`) simulation.

- **GitHub Repository (Public):** `https://github.com/zatamite/pulsed-gated-host`
- **Live Living Dual-Fly Gym (`v10.3`, Default Landing Page):** `https://zatamite.github.io/pulsed-gated-host/` (also `/gym.html`) · [Scholarship Lab & Tuning Timeline](https://zatamite.github.io/pulsed-gated-host/scholarship.html)
- **Desktop Multi-Fly Colony (`FlyWorld`, Private CUDA App):** `https://github.com/zatamite/FlyWorld` (12 simultaneous real EM brains on RTX GPU)
- **Legacy 4-Tab Observatory (`v8.0`):** `v783.html` (`v783 Brain` `v5.0`) · `malecns.html` (`MaleCNS +VNC` `v6.0`) · `coba.html` (`COBA v7.0`) · `embodied.html` (`Embodied v8.0`)
- **Volume 3 & 4 Preprint PDF (`V3.0–V4.12`, 6 Figures, Release `v10.2`):** [v4/paper/Volume3_Volume4_Preprint.pdf](v4/paper/Volume3_Volume4_Preprint.pdf) · [Markdown](v4/paper/Volume3_Volume4_Preprint.md)
- **Volume 4 Charter & Lab Log (`V4.0–V4.12`, 5/5 Red-Team PASS):** [THEORY_VOL4.md](THEORY_VOL4.md) · [VOL4_Master_Lab_Log.md](VOL4_Master_Lab_Log.md)
- **Volume 5 Game Blueprint (Fly World Alpha):** [VOLUME5_FLY_WORLD_DESIGN.md](VOLUME5_FLY_WORLD_DESIGN.md)
- **Volume 2 Preprint v3.0 (`COBA`, `ShakB`, Graded Vision & `AN+SA` Brake PDF):** [paper/Volume2_COBA_Biophysics_Preprint.pdf](paper/Volume2_COBA_Biophysics_Preprint.pdf) · [Markdown](paper/Volume2_COBA_Biophysics_Preprint.md) · [Release `v7.0`](https://github.com/zatamite/pulsed-gated-host/releases/tag/v7.0)
- **Volume 1 Preprint v2.5 (Frozen Arcs 1–9.5 PDF):** [paper/River_in_the_Riverbed_Zenodo_Preprint.pdf](paper/River_in_the_Riverbed_Zenodo_Preprint.pdf) · [Markdown](paper/River_in_the_Riverbed_Zenodo_Preprint.md) · [Release `v6.0`](https://github.com/zatamite/pulsed-gated-host/releases/tag/v6.0)
- **Zenodo Preprint Record:** `https://zenodo.org/records/25674035`
- **NotebookLM Workspace:** [Pulsed Gated-Host Connectome Research (PGHH v2.0)](https://notebook.google.com/notebook/b011a16d-eb46-4282-a3a0-4eab50f92b7e)
- **Arc Documents:**
  - **Arc 1 (`PGHH v0.0–v4.0`, SEALED):** [THEORY.md](THEORY.md) · [PGHH_Master_Lab_Log.md](PGHH_Master_Lab_Log.md)
  - **Arc 2 (`EGHH v1.0`):** [THEORY_EGHH.md](THEORY_EGHH.md) · [EGHH_Master_Lab_Log.md](EGHH_Master_Lab_Log.md)
  - **Arc 3A (CX Compass & `FB1H` Goal Memory):** [THEORY_ARC3.md](THEORY_ARC3.md) · [ARC3_Master_Lab_Log.md](ARC3_Master_Lab_Log.md)
  - **Arc 3B (Sleep Replay & `γ → α/β` Closure):** [THEORY_ARC3B.md](THEORY_ARC3B.md) · [ARC3B_Master_Lab_Log.md](ARC3B_Master_Lab_Log.md) · [ARC3_Summary.md](ARC3_Summary.md)
  - **Arc 4 (Zero-Bypass Biophysical Riverbed Upgrade):** [THEORY_ARC4.md](THEORY_ARC4.md) · [ARC4_Master_Lab_Log.md](ARC4_Master_Lab_Log.md) · [ARC4_Summary.md](ARC4_Summary.md)
  - **Arc 5 & 5.5 (Full-Pathway Vision, Looming & `T5` Shunting):** [THEORY_ARC5.md](THEORY_ARC5.md) · [ARC5_Master_Lab_Log.md](ARC5_Master_Lab_Log.md) · [THEORY_ARC5_5.md](THEORY_ARC5_5.md) · [ARC5_5_Master_Lab_Log.md](ARC5_5_Master_Lab_Log.md)
  - **Arc 6 & 6.5 (CX Ring Atlas, `NT_HYGIENE + Slowpoke SFA` & `PFL3` Goal-Swap):** [THEORY_ARC6.md](THEORY_ARC6.md) · [ARC6_Master_Lab_Log.md](ARC6_Master_Lab_Log.md) · [THEORY_ARC6_5.md](THEORY_ARC6_5.md) · [ARC6_5_Master_Lab_Log.md](ARC6_5_Master_Lab_Log.md)
  - **Arc 7 (`7A` Feeding/Loom-Abort, `7B` Grooming Cross-Inh, `7C` Pixel Optomotor):** [THEORY_ARC7.md](THEORY_ARC7.md) · [ARC7_Master_Lab_Log.md](ARC7_Master_Lab_Log.md)
  - **Arc 8 (`MaleCNS v1.0` Brain+VNC, Raw `DNa02` Rescue, `T1` Grooming, Courtship Wing-Song & `AN` Feedback):** [THEORY_ARC8.md](THEORY_ARC8.md) · [ARC8_Master_Lab_Log.md](ARC8_Master_Lab_Log.md)
  - **Arc 9 (`MaleCNS v1.0` Closed-Loop Goal Navigation, Dark-Ring Negative, `LB3bc/Fdg/MN9` & `vPR6` Probes):** [THEORY_ARC9.md](THEORY_ARC9.md) · [ARC9_Master_Lab_Log.md](ARC9_Master_Lab_Log.md)

## Program-Wide Arc Ledger (Passes, Proxy Bridges & Honest Fails)

| Arc | Scope | Connectome(s) | Headline Result | Status |
|---|---|---|---|---|
| **Arc 1 (`PGHH v0.0–v4.0`)** | Erosion control, homeostasis, `SplitPEGate`, MB reversal, cross-modal binding, `B=32` stress test | `FlyWire v630`, `v783` | `v4.0` `valence_pe` halved wash drift (`0.0700 vs 0.1380, p=4.88e-5`) & preserved `MN9_L` (`96–99.5%` supp); **`6/40 Hz` pulsing clock (`H1`) falsified** (`p=0.14–0.88`) | **SEALED** *(Connectome-Routed PASS)* |
| **Arc 2 (`EGHH v1.0`)** | Wet riverbed (`eghh01`), local per-MBON mismatch gate (`eghh02`), closed-loop 2D arena (`eghh03`), `MaleCNS` Suites 1/1B/3 | `v783`, `MaleCNS v1.0` | `eghh02` **`5/5 PASS`** (`2.5×` lower wash drift than `V_live`, `p=1.50e-7`); `Suite 1B MaleCNS` **`3/4 PASS`**; `Suite 3 LH_Odor1/2` **`3/5 PASS` (`G_C1` PASS)**; `eghh01`, `eghh03`, `Suite 1` **`FAIL`** | **COMPLETE** *(mixed honest verdicts)* |
| **Arc 3A (Compass & Goal Memory)** | `EPG/FC2 → PFL3/DNa03 → DNa02` steering (`exp_a3_04–07`) & endogenous `FB1H` 2D homing (`exp_a3_08–12`) | `v783`, `MaleCNS v1.0` | 3-route steering bias **`PASS`** (`+5.12 Hz, p=0.0041`); `MaleCNS` bypass closure **`PASS`** (`p=0.254`); `exp_a3_12` Stage-1 zero-bridge homing **`PASS`** (`8/8 FC2 cos=+0.959, PI_dwell=+0.750, p=3.39e-3`); Stage-2 1s reversal & `MaleCNS FB1H` silence **`FAIL`** | **COMPLETE** *(Connectome-Routed)* |
| **Arc 3B (Sleep Replay & `γ → α/β`)** | Unlabeled `DAN_αβ` replay (`G_B1`), `DPM+MBON11` consolidation (`G_B2–B4`), unlocked Wake-2 test (`exp_b3_05`) | `v783`, `MaleCNS v1.0` | `G_B1` **`FAIL`** (uniform `w_syn`); `exp_b3_04a` `MaleCNS` clone-centered `PPL106` hit (`p=3.78e-4`, raw null); **`Proxy Bridge`** `exp_b3_03b` **`G_B3 PASS`** (`η_αβ=0` coexistence, `p≤2.26e-5`); `G_B2` (`exp_b3_02/02b`), `G_B4` (`exp_b3_04b`, neg `drate_ab`), & `exp_b3_05` (`dpm110_protected=False`, Wake-2 `DPM=111–113 Hz`) **`FAIL`** — proxy retired | **CLOSED** *(see [ARC3_Summary.md](ARC3_Summary.md))* |
| **Arc 4 (Zero-Bypass Riverbed)** | Clean `20+20` ACh GRNs (`RT-H2`), `FullConnectomeGradedAPL` (`RT-H3`), zero-bypass `DAN_αβ` sleep consolidation (`G_4_2c/d`), `MaleCNS W5_mod` (`G_4_3/3b`), 2D continuous reversal (`G_4_4`) | `v783`, `MaleCNS v1.0 W5_mod` | **`G_4_4 PASS`** (`strict_all3_cs_loo`, `HCos2=+0.478, p=5.29e-5`); **`G_4_3b MaleCNS DPM=−1 PASS`** (`7/8 DAN_ab` pools + `FB1H p=1.12e-19`); `G_4_2c` unanimous `M_ab`/`dVal`/cc-`drate PASS` after exact `E_γ` wipe (`SoftEINorm` Wake-2 bug caught); `G_4_2d v783 DPM=−1` **`FAIL`**; **Mac Job 27 audit `PASS`** (`0` bypasses, `31/31` stats) | **COMPLETE** *(see [ARC4_Summary.md](ARC4_Summary.md))* |
| **Arc 4.5 (Clean-Up Closures)** | `DPM` sign-divergence CPU audit, `exp_a4_02e` Wake-2 `SoftEINormBank` surgical fix, `exp_a4_05` `1.0·d_slow` cross-pipeline local adaptation | `v783`, `MaleCNS v1.0` | `DPM` feedback loop ratio (`v783 APL 11.1%` vs `MC KC 3.3×`) mapped; `02e` `CD 95.6% / ABRev 50.7%` (active Wake-2 plasticity, not `SoftEINorm` alone); `05` `full_adapt` **halved `MaleCNS G_B2` (`0.224→0.114`)**, **cleared orig `eghh04 G_M2` (`0.1058 < 0.1095`)**, strict `< 0.08 FAIL`, **`v783 4/4 ALL_PASS`** | **COMPLETE** *(Release `v4.1`)* |
| **Arc 5 & 5.5 (Vision, Looming & `T5` Shunting)** | Full-pathway `LPLC2/LC4 → DNp01/DNp04/DNp09` looming, Sugar-vs-Shadow conflict, lamina adapting-L2 + `T5` GABA/GluClα conductance shunting | `v783`, `MaleCNS v1.0` | Looming escape & Sugar-vs-Shadow safety verified; `T5` conductance shunting + adapting-L2 cleanly improved directional motion selectivity over additive point-LIF (Mac Job 32 red-team archived) | **CLOSED** |
| **Arc 6 (CX Ring Atlas & Hub Traps)** | Unsupervised 5-law CX ring topology (`G_6_0`), `ExR6/ExR5` hub-trap discovery, `Delta7 + GLNO` (`G_6_1b`), `PFL3` steering (`G_6_2b`), closed-loop (`G_6_3`) | `v783`, `MaleCNS v1.0` | **`G_6_0 PASS`** across both sexes (`EPG R=0.861/0.887`, `Delta7 -178.9°/-179.9°`, `PFL3→DNa02` 100% contralateral); causal `Delta7` contrast **`p=8.72e-42`**; raw `v783` collapsed via `ExR6/5` + mislabeled `LPsP`; `G_6_3` mixed | **CLOSED** *(`88fedb4`)* |
| **Arc 6.5 (`NT_HYGIENE + Slowpoke SFA`)** | Whole-brain `top_nt` sign hygiene (`112,609` flips, `831,752` mod muted), `Slowpoke` SFA, `NoClamp` paired `0° vs 180°` goal-swap & raw `DNa02` honesty check | `v783`, `MaleCNS v1.0` | **`NoClamp` `PFL3` passed all 4 goals** (`r²=0.810–0.899`) & **paired `0° vs 180°` swap reversed (`p=1.94e-10 / 5.18e-6`)** vs `90.0°` controls (`p=1.03e-13`); **`goal=270°` failed (`82.7°`)** (`v783` TEM `+14.41%` `FC2→PFL3_R` bias, flipped `-3.38%` in `MaleCNS`); **raw `DNa02` spun `+420.5°`** (`+55 Hz` L>R DC offset); dark ring **`FAIL`** (`R=0.272`) | **CLOSED** *(`6e05fee`, Mac Job 37)* |
| **Arc 7 (`7A` Feeding, `7B` Grooming, `7C` Optomotor)** | High-gain real connectome behaviors: clean `LB3bc` Sugar / `LB1ad` Bitter / 3-hop looming→`MN9` abort (`7A`); `BM_InOm`/`JO` grooming & 18-neuron cross-inh (`7B`); bilateral pixel `T4/T5→HS→DNp15` (`7C`) | `v783`, `MaleCNS v1.0` | **`7A`**: `NT_HYGIENE` rescued `Sugar→MN9` (`r=0.949` vs `RAW 0.217`), **`Bitter -94.7% (p=3.67e-9)`**, **3-hop Loom→`MN9` `-88.6% (p=1.27e-13)`** (`ISN/Hugin/OdorPrime` null); **`7B`**: `Eye→aDN1=98.1 Hz`, `Ant→DNg11=9.4 Hz`, **18n cross-inh ablation `p=1.20e-17`**, **Loom→`aDN1` `p=3.32e-7`**; **`7C`**: **`HS(R−L)` `CW +2.58 vs CCW -17.62 Hz (p=5.23e-13)`**, `DNp15_L=0.0 Hz` TEM asym | **CLOSED** *(`e036c82`, Mac Jobs 38–40)* |
| **Arc 8 (`MaleCNS v1.0` Brain+VNC: `8A–8D`)** | Full CNS (`164,587` traced, `815` MNs): CX `PFL3→DNa02` & Optomotor symmetry (`8A`), Escape `TTMn` / `T1` Grooming / Loco (`8B`), `P1→pIP10→wing MNs` courtship song (`8D`), unified conflicts & `AN` feedback (`8C`) | `MaleCNS v1.0` (FIB-SEM) | **`8A`**: **FIB-SEM rescued raw `DNa02`!** (`FC2=0` DC **`+0.04 Hz`** vs `v783` `+53.4 Hz`; 4/4 goals `r²=0.80–0.98`, swap `p=5.47e-5 / 3.32e-3`; Opto mod `+60.5/+47.2 Hz`, `T5a` `R>L` bias); **`8B`**: **`GF→TTMn=81.0 Hz`** (`ShakB` caveat), **`Ant JO T1 4.13× (p=5.89e-26)`**, **`DNa02 L/R → T1_leg (p=5.08e-15)`**, `mw5 Eye T1 -71.8%`; **`8D`**: **`5/5 PASS`** (`P1→wSteer=28.3 Hz`, silence `-64%`, **Loom zeros all 3 song hubs**); **`8C`**: literal `2/5`, Loom apex interrupt, `P1+Sugar MN9=45 Hz`, `AN` modulates `aDN1 -97 Hz` & `pIP10 -29 Hz` | **CLOSED** *(Mac Jobs 42–44)* |
| **Arc 9 & 9.5 (`MaleCNS v1.0` Closed-Loop, Premonitions & Volume 1 Closure)** | Dark `EPG`, `FC2_UNIFORM/SHUF/mw5`, `DNa01–03`/`LB3bc–Fdg–MN9`/`vPR6` (`Job 45`), closed-loop `0°→180°` (`K=6/15/mw5`), Goal-vs-Loom & `MN9` `2×2` factorial (`Jobs 46–47`) | `MaleCNS v1.0` (FIB-SEM) | **`9.0` (`4/5`)**: **Dark `EPG` fails in BOTH sexes** (`R=0.042`); `FC2` controls collapse `DNa02`; `vPR6` `60.95%` inh. **`9.1` `K=6` (`FAIL 0/5`)**: `46.2°/73.1°`. **`9.1b` `K=15` (`2/5`)**: **S1 `0°` = `27.8°` (`p≤6.29e-4`)**, S2 `180°` = `62.8°` (`MIXED_CAUSE`). **`9.1c` `mw5` (`FAIL 0/5`)**: `S1→64.5° / S2→50.8°` (`S1/S2` trade-off). **`9.2` (`PASS 4/4`)**: Loom `GF=429.6/TTMn=111.8` → **recovers `37.4°`**, `Fdg` `16.0→0.8→16.2`. **`9.2b` (`MN9` factorial)**: CX arousal **falsified** (`CX` suppresses `MN9`); **`Sugar` abolishes `DNa02` (`+17.0→−0.5 Hz`)**; **Job 47** proved missing `g=0` reset in `step_cx()` = **`4.96–6.50×`** gain across Arcs `6.5/8A-P1/9/9.5` (Vol 2 Req #1). **Web held at `v6.0`**. | **VOLUME 1 FROZEN** *(Jobs 45–47, `v6.0`)* |
| **Volume 2 (`V2.0–V2.3`: `COBA`, `ShakB`, Graded Eyes & `AN+SA` Brake)** | Unified CUDA `CUBA-exact`/`COBA`/`W_gap`/`graded_mask`/`silence_idx`, graded `L1_truebio+L2+L3`, KCL-exact symmetric `ShakB` split sweep, stochastic `n_eff=16`, isolated `.venv_v2` MuJoCo `4.2.0` closed-loop `AN+SA` feedback | `MaleCNS v1.0` (`164,587` N) | **`V2.0`**: `0/1,000` parity mismatches, `B=64` `COBA` `1,453.6 MB`. **`V2.1`**: `COBA S1=17.8° (16/16 < 45°)`; dark `EPG=0/32`, `vPR6=0`. **`V2.2b/V2.3`**: **`STOCH_OPTO 6/6 PASS`** (`HS +53.09/−4.14 p=1.19e-28`, `DNp15 +8.24/−17.35 p=3.01e-21`, **`T4=0.00 Hz`**); **`LC4 5.22/0/0`**; **KCL symmetric `ShakB` shunts `GF` (`2.05→0.00 Hz`)**; **Headline `AN+SA` tonic brake (`8/8` 3-hop EI signs)**: **`MDN 14.5→120.2→126.6 Hz`** (`sham=12.7`, `open=70.8`), **`DNa02 8.8→28.3→29.8`**, **`aDN 103.5→191.4 / T1_fl 5.7→0.8`**. Honest MuJoCo nulls (`p=0.41–0.99`, Lane-10 `896.82 mm`, `prox=0.010`). **Web `v7.0` (`coba.html`)**. | **COMPLETE** *(Jobs 48–54, `v7.0`)* |
| **Volume 3 (`V3.0–V3.3`: 2-Comp `GF`, Zero-Shortcut MuJoCo `4.2.0`, Directional `SNpp` Walking & Embodied `v8.0`)** | 2-comp active-AP `GF` + KCL-exact sym `ShakB`, `Slowpoke K_Ca` SFA, splayed bio-`T1` Hill-saturated zero-shortcut 3-DoF/leg MuJoCo, Turrigiano `R_in` + Henneman `top2`, counterbalanced `CX` swap, directional `SNpp` `CO/HP` subtypes, CPU Audits `60–61`, Smart Matrix (`58` modules × `471` DNs), `vPR6` wake probe | `MaleCNS v1.0` (`164,587` N) | **`GO` Walking (`exp_v3_16`, directional `SNpp`)**: **`+2.37±1.19 mm` (`1.30 mm/s`, `up=0.973`, `cyc=9.0`)**, beats `open_loop` (`+1.35 mm, p=0.0071`), `no_dn` (`−0.15 mm, p=2.60e-7`), `an_sil` (`+0.44 mm, p=8.06e-6`). **`GO` Upright `T1L` Grooming (`exp_v3_08b`)**: **`up=1.000`, `rmax=15.5°`, `pmax=0.516` (`p=1.11e-23`)**. **`exp_v3_12` Counterbalanced `CX` Swap (`PARTIAL 2/4`)**: **`S1=24.2°`, `S2=22.3°`, `bias=+1.81 Hz`** (`31.7×` lower; `p≤0.010`). **`exp_v3_13` Pre-Adapted Escape**: killed `Shrink` flash (`air=0/0/0`, `GF p=8.53e-10`). **Smart Matrix**: `V_inf_hi`/`E/I` predicts `GO vs FAIL` (**`AUROC=0.767, p=0.0130`**). **`exp_v3_17`**: all 5 arms `vPR6=0.00 Hz` (`NO_GO`). **Audit 58 (`local_redteam_pc`)**: `AST 19/19`, `16/16` JSONs, `217/217` stats (`max_rel_p_err=0.0`), `frozen_diff=[]`. **Web `v8.0` (`embodied.html`)**. | **COMPLETE** *(Jobs 55–56, 59; Audits 58, 60–61; `v8.0`)* |
| **Volume 4 (`V4.0–V4.12`: 3-Connectome Lab, Slow NMDA Dark Compass, Larval STDP, Rosetta Stone & Dual-Fly Gym `v10.3`)** | A100 `533`-node + `30×30` atlas, graded `ON` `T4` + `Mi4/Mi9/C3` flicker gate, `vPR6` song + loom abort, `MaleCNS` MB reversal & `Fdg/GNG→PAM` gate, Isola functional experts, cross-sex Rosetta Stone, Winding 2023 L1 larva MB STDP, `(EPG+PEG+PEN_a)→EPG` slow NMDA dark compass + E+I homeostasis + `PEN_a` turn test, symmetric walk-DN CRN yaw, 5-gate Red-Team audit | `FlyWire v783` (♀ `138K`), `MaleCNS v1.0` (♂ `145K`), `Winding 2023` (L1 `2,956n`) | **`vPR6` Song + Loom Abort `4/4 PASS`** (`10–20 ms`). **`ON` `T4a` Flicker Gate Cracked** (`Mi4+Mi9`: `T4a DSI=+0.975, T4b=+1.000, p=1.20e-24`). **Larval MB STDP `5/5 PASS`** (`w_syn=0.48 mV, 2,583` real edges, `Acq +22.86 Hz, Ret +20.23 Hz` zero wash drift, `Rev -45.01 Hz`). **Cross-Sex Rosetta Stone `PASS`** (shared survival `cos=0.814` vs dimorphic `0.446`, Procrustes `0.754`). **Isola Atlas `PASS`** (`k_eff=4.41/12`, `348/533` active). **Dark NMDA Compass (`V4.11b`) `PASS`** (`1,200 ms: R=0.807, err=22.14°, pers=22/32, p=3.35e-18`; `2,000 ms: R=0.784, err=31.70°, pers=17/32, p=7.38e-15`; zero `D7` silencing; 4-basin quantized; spike-reset `0/32`, fast `5 ms` `5/32`). **`PEN_a` Turn Tracking (`V4.11c`) `NO_GO`** (`+14.8°, p=0.204`; `±6°` offset vs basin walls). **3D Yaw (`V4.12`) `PARTIAL`** (`ALPHA_RIN=1.0 low_trio` `up=1.000`, `DNa02=+13.25 Hz p=5.52e-5`, yaw `-12.76° p=0.345`). **Red-Team Audit `OVERALL_PASS=True`** (`0` parity mismatches, frozen `changed=[]`). | **COMPLETE** *(see [THEORY_VOL4.md](THEORY_VOL4.md), `v10.2`)* |
| **Volume 5 Kickoff (`V5.1–V5.4`: Turning Sign, 303K Dual-Brain Dyad, Natural Taste GNG & 3-Stage Scaling)** | `DNa02` steering-MN autopsy + CRN turning pos-ctrl, simultaneous `MaleCNS`+`FlyWire v783` dyad (`64` full live brains), zero-direct-DAN `LB3bc+GNG` MB learning, 3-stage EM topology + escape latency scaling | `Winding 2023` (L1), `FlyWire v783` (♀), `MaleCNS v1.0` (♂) | **`V5.1 PASS`**: `93.2%` of `DNa02` drive mapped; `DNa02_R vs L` turned `up=1.000` body **`-11.25° (p=0.0175, d_z=-0.667)`** (CW = neg yaw!). **`V5.2 PARTIAL (3/4)`**: **`303,226n` dyad in `1,406 MB` VRAM**, Virgin vs Mated `vpoDN 77.0 vs 0.0 Hz (p=7.43e-22)`, `130 ms` loom song abort; tonic `SAG=120` saturated muted ctrl (`75.9 Hz`). **`V5.3 NO_GO (0/3)`**: GNG unlocked `PAM_sub +5.43 Hz` (vs `+0.01`), but spilled `+20.48 Hz` into `PPL1_sub`. **`V5.4 PASS`**: `15 → 5 → 3 ms` escape onset across `3K → 138K → 164K` neurons (`MBON` fan-in `8.6–9.2×`). | **KICKOFF COMPLETE** *(see [THEORY_VOL5.md](THEORY_VOL5.md))* |

## Non-Negotiable Anti-Cheating Lab Charter

1. **Zero Hidden Backprop:** No `loss.backward()` or PyTorch autograd anywhere on connectome weights. All simulation loops execute under `@torch.no_grad()`.
2. **Zero Proxy Teaching Bridges (Enforced in Arc 4):** No Python direct-readout bypasses between compartments, and no per-odor baseline oracles. All teaching signals flow through real connectome synapses.
3. **No Fake FlyWire Data:** Real published connectomes fetched from `https://github.com/philshiu/Drosophila_brain_model` and `MaleCNS v1.0`.
4. **Log Real Numbers Only:** Every metric in `*_Master_Lab_Log.md` and `results/*.json` comes directly from executed runs. Failed gates are logged honestly as `FAIL` with matching-sign checks on both `dVal` and raw `drate`.
5. **Windows-Safe Python:** All file I/O uses `pathlib.Path` and explicit `encoding="utf-8"`.

---

## Plain-English Summary — What Held Up Across Arcs 1–4

1. **Whole-brain speed on a laptop GPU:** Running `32` parallel adult `FlyWire v783` brains (`138,639` neurons, `~15.05M` active edges) takes just **`634–736 MB` of VRAM** on an RTX 5070 Ti with `@torch.no_grad()` and zero backpropagation.
2. **The surviving 4-layer local rule (`keyed_local_mbon_pe`):** Freezing the innate sensorimotor scaffold (`Layer 0`), adding soft separate E/I normalization (`Layer 1`), keyed `PAM`/`PPL1` bidirectional plasticity (`Layer 2a`), and a **strictly local per-MBON outcome-mismatch gate** (`Layer 2b`, zero global pooling) cleared `5/5` Phase 4 gates:
   - **`2.5×` lower wash drift** than Arc 1's global `V_live` supervisor (`0.0278 vs 0.0700, p = 1.50e-7, d = -6.06`) and **`5.0×` below ungated plasticity** (`p = 2.52e-6`).
   - **`96.6%` retention at `41%` live KC overlap** (`Suite 2A`, `Blended 2D+2E`, `p = 1.92e-13, d = -14.88` vs global `V_live`) — the only intact arm.
   - **Structural robustness across `192` perturbed whole brains (`Suite 2B`):** learning and the innate `MN9_L` Sugar/Bitter feeding reflex stayed intact through **`±20%` global weight jitter** across all `15.05M` edges (`96.1%` Bitter suppression).
3. **3-fly audit & cross-sex replication:** Comparing `FlyWire v783` (F, TEM), `Hemibrain v1.2` (F, FIB-SEM), and `MaleCNS v1.0` (M, FIB-SEM) proved the `~1.7–1.9×` synapse density gap is a **microscope-pipeline effect, not sex**. Named `MBON` receptor locks agree **`97.1%` (`r = 0.998`)**, `369` shared bilateral descending neurons correlate at **`r = 0.923–0.994`**, and Central Complex opponent steering valves (`FB4O/FB4X → PFL3 → contra DNa02`) are **`100%` conserved**. On male `MaleCNS v1.0 W5_mod` (`G_4_3 / G_4_3b PASS`), clean `34+32` ACh GRNs revived `FB1H` Sugar-pause/Bitter-burst gating from `0.00 Hz` to **`+109.25 Hz` (`p = 1.12e-19`)**, and apples-to-apples inhibitory `DPM = −1` cleared **`7/8` `DAN_ab` replay pools**.
4. **Zero-bridge continuous 180° spatial goal reversal (`G_4_4 PASS`, `strict_all3_cs_loo`):** Clean `20+20` 100%-ACh GRNs (`RT-H2`, boosting `BITTER → FB1H` 3-hop drive **`2.71×`**) paired with `FullConnectomeGradedAPL(0.0008)` (`RT-H3`) cleared Stage-1 homing (`HCos1 = +0.524, PI_ds1 = +0.280, FC_c1 = +0.927`) and continuous 180° Stage-2 reversal (`HCos2 = +0.478, PI_ds2 = +0.226, FC_c2 = +0.834`, `p < 6e-04` vs all 3 controls, `max_loo_p < 1.3e-03`). *Caveat: driven primarily by the Bitter-burst anti-goal gate (`dgP = 0.993–0.999`) because `APL = 0.0008` suppressed Col 1 `FB1H` baseline to `1.25/0.94 Hz`.*
5. **Zero-bypass `γ → α/β` sleep consolidation (`G_4_2c`, `v783`, `DPM = +1`):** Turning off food/taste inputs, loosening `APL`, and replaying learned odors drives real `DAN_αβ` neurons through actual connectome wires to stamp a lasting copy into `α/β` that survives **exact `E_γ` wipe (`max|ΔE_γ| == 0.0`)** — clearing all 4 controls (`p < 0.01`, `12/12` `clone_same_sign = True`) on `M_ab`, `dVal`, and clone-centered `drate`.
6. **Independent cross-machine audit (`Mac Job 27 #557 PASS`):** Across all `12` scripts in `experiments/arc4/*.py`: `12/12` compile cleanly, **`0` hidden backprop / proxy bypasses / direct `FB1H` or `FC2AB` Poisson writes**, **`0` numerical discrepancies `> 1e-4`**, and **`31/31` lab-log spot-checks matched**.
7. **Coarse-riverbed sufficiency & `0.8 → 1.0` tonic-leak fix (Arc 4.5):** Treating `MaleCNS v1.0` (`N=1` FIB-SEM) as an **out-of-distribution cross-pipeline stress test** against `FlyWire v783` (`N=1` TEM) exposed a real 20% tonic leak in `keyed_local_mbon_pe` (`d - 0.8·d_slow`). Upgrading to `full_adapt` (`1.0·d_slow`) halved `MaleCNS` wash gate-open fraction (`0.224 → 0.114`), cut wash drift **`−51.7%` vs `nogate`** (`0.1058 < 0.1095`, clearing the original `eghh04` `G_M2` bar; strict `< 0.08` logged honestly as `FAIL`), and passed **`4/4 ALL_PASS`** on `v783` (`99.5%` `MN9_L` suppression). Pruning 76% of 1–4 synapse edges (`min_w = 5.0`) demonstrates **coarse-riverbed sufficiency for point-LIF / neuromorphic builds** (combining reduced FIB-SEM weak-edge static with point-LIF's lack of dendritic cable decay) rather than claiming real flies ignore fine contacts.

## What Got Falsified (Honest Cuts Across Arcs 1–4)

1. **`6/40 Hz` rhythmic pulsing clock (`H1`) & `40 Hz` gamma phase binding (`Arc 1`):** Zero significant gain over unpulsed `keyed_valence_pe` across all 8 metrics (`p = 0.14–0.88`), and anti-phase trough bursts beat in-phase bursts (`τe = 80 ms` sets binding, not gamma phase).
2. **Global homeostasis alone (`Arc 1`) & uncorrelated Gaussian "wet-brain" noise (`Arc 2`):** Homeostasis alone eroded Bitter suppression to `8–15%`; adding random membrane noise wiped out FDR-significant downstream steering from **`22 → 0` neurons**.
3. **`KC→KC` recurrence as cross-sex culprit & unverified `Odor D/E` steering (`Arc 2`):** Zeroing `KC→KC` still gave `maxJ = 0.637` (the real culprits were `ALLN` neurotransmitter sign inversions and FIB-SEM density). `Odor D/E` bypassed `LHPV10b1` (`0.00 Hz` on `DNa02`), fixed by `LH_Odor1/2` (`G_C1 PASS: p_dist = 1.42e-4`).
4. **`MaleCNS` `G_M2` hard female-calibrated `0.08` cutoff & `±30%` jitter cliff (`Arc 2`):** `keyed_local_mbon_pe` cut male wash drift dramatically (`0.1240` vs `0.2191 nogate`, `p = 1.99e-10, d = -8.17`) without retuning, yet missed the female `0.08` cutoff under `54.84 Hz` male `PPL1` wash. In `Suite 2B`, `MN9_L` Bitter suppression hit a cliff at `±30%` global jitter (`96.1% → 63.4%`).
5. **Arc 3B Python proxy sleep bridge (`SleepDPMMBON11Plasticity`) & Wake-2 `DPM` gating:** Demonstrated disjoint `γ`/`α/β` readout coexistence when `η_αβ = 0` (`exp_b3_03b`), **then failed unlocked Wake-2 (`exp_b3_05`)**: `DPM = 111.4–113.3 Hz` breached both `dpm_lo = 60` and `110` (`dpm110_protected = False`). *Formally retired.*
6. **`G_4_2c` raw-`drate` miss, `SoftEINormBank` Wake-2 bug, & `G_4_2d` (`v783 DPM = −1`):** Strict un-centered raw `drate` missed in `G_4_2c` due to an innate `±16.5 Hz` `B > A` offset, and `SoftEINormBank` (`alpha_norm = 0.5` every `10 ms`, `416.7×` larger than `eta_ab_wake = 0.0012`, `τ = 14.43 ms`) erased post-sleep Wake-2 weights (fixed in Web `v4.0` via per-lane `S_excAbAnchor` at `alpha = 0.02`). Flipping `DPM = −1` in `v783` (`exp_a4_02d`) pushed `DPM` to `108–146 Hz`, over-suppressed `MBON11`/`MBON_g_PAM`, and abolished replay/consolidation (`dVal r = 0.70–0.97`).

## Live Browser Observatory (`v10.3` — Living Dual-Fly Gym + Scholarship Lab + 4-Tab Archive)

Run zero-backend real-time connectome experiences directly in any desktop or mobile browser:

- **Living Dual-Fly Gym (`gym.html`, `v10.3`):** Sunlit naturalistic 3D terrarium running BOTH real EM connectomes live (`female_v783_gym_v10.bin` `1,647n` + `male_mcns_gym_v10.bin` `1,767n`) + **Egg → L1/L2/L3 Larva → Pupa → Golden `wᵃ` Firstborn Adult** lifecycle with clickable real **Winding 2023** larval brain window (`larva_winding2023_v10.bin`), **Zoomable Two-Photon MB Synapse Microscope**, **click-to-drop extra Peach & Bitter Mold patches with per-fly spatial MB memory auras (`+PAM` emerald return / `-PPL1` crimson steer-around)**, **`🌧️ Rain` shower hydrophobic `aDN` grooming**, **Day / Pitch-Dark toggle + Live `EPG` 4-Basin NMDA Compass Ring (`V4.11b`)**, **non-mating female territorial fencing (`pC1d/e → aIPg`)**, and short 3D flight hops.
- **Scholarship Lab (`scholarship.html`):** Best-first **"Evolution of Reality — Walk Back Anytime"** timeline (`tuning_history.json`: **`V4.11b Latest ★` → `V4.10b` → `V4.5` → `V3.16` → `V2/V3 Raw` → `V1 Shiu LIF`**) with full scientific controls and honest failures.
- **4-Tab Legacy Observatory (`v8.0`):** `v783.html` (emerald **`v783 Brain` `v5.0`**), `malecns.html` (amber/violet **`MaleCNS +VNC` `v6.0`**), `coba.html` (deep-teal **`COBA v7.0`**), **`embodied.html`** (**`Embodied v8.0`**)
- **`Embodied v8.0` Tab (`v3_embodied_traces_v8.json`, `351 KB` + `neuromechfly_rigged.glb`):** Micro-CT `NeuroMechFly v2` male PBR rig with analytical 2-bone IK playing exact `10 ms` zero-shortcut MuJoCo `4.2.0` + `164,587`-neuron `MaleCNS v1.0 COBA` traces — directional `SNpp` forward walking (**`exp_v3_16`: `+2.37 mm, up=0.973`, beats open-loop `p=0.0071`**), upright `T1L` eye grooming (**`exp_v3_08b`: `up=1.000, pmax=0.516`**), 2-comp `GF` looming escape (`exp_v3_09`), and counterbalanced 4-goal `CX` swap chart (**`exp_v3_12`: `S1=24.2°, S2=22.3°`**). Includes `1:1` physics capsule toggle. Live `3D` brain tabs (`malecns.html`, `coba.html`) feature interactive `OrbitControls`, additive spike-flare particles, and real-rate signal-flow arcs.
- **`COBA v7.0` Tab (`coba_subconnectome_v7.bin`, `3.372 MB`, `27,368 N / 667,131 E / 3,551 Graded L2/L3`):** Built strictly around **Mac Job 53's `GO` / `CONDITIONAL_GO` Gate Table** — live exponential-Euler **`COBA` ↔ `CUBA-exact`** toggle (`GO #1`), graded `L2/L3 → T5a/T5b → HS/DNp15` OFF-pathway optomotor grating (`GO #2`), `AN+SA` tonic gain-control brake with `Silence AN` / `Silence AN+SA` / `Sham Shuffled` (`GO #6`), plus clearly labeled `CONDITIONAL_GO` `LC4/LPLC2/GF` chem-only looming & `Sugar→MN9` / open-loop `CX` probes. Explicitly excludes `T4=0 Hz`, symmetric `ShakB` jump takeoff, MuJoCo body autopilot, Dark `EPG`, `S2 180°`, and `vPR6`.
- **`v783 Brain` Tab (`v783_subconnectome_v5.bin`, `2.935 MB`, `8/8 PASS`):** `10,167` `NT_HYGIENE`-cleaned `FlyWire v783` neurons, `430,843` static edges, `62,261` plastic `KC → MBON` + `839` `hDelta_ab → FC2AB` synapses, Arc 4 zero-bypass sleep `γ → α/β`, clean `LB3bc`/`LB1ad` feeding & bitter cutoff, `LPLC2+LC4 → DNp01/04` predator shadow & 3-hop `MN9` abort, and `BM_InOm → aDN1` vs `JO → DNg11` grooming.
- **`MaleCNS +VNC` Tab (`malecns_subconnectome_v6.bin`, `1.043 MB`, `6/6 PASS`):** `3,357` real `MaleCNS v1.0` `min_w=1` `NT_HYGIENE` Brain+VNC neurons (`240,255` edges) exposing **strictly verified `GO` / `CONDITIONAL_GO` pathways**: `LPLC2+LC4 → GF/TTMn` (`ShakB` chemical-only caveat labeled!), `BM_InOm/JO → aDN1/DNg11 → T1 > T2/T3` front-leg grooming, **`P1_strict (47n) / LC10a → pIP10/dPR1/vMS → Wing Steering MNs (18)`** courtship song + **predator loom zeroing all 3 song hubs**, and an **open-loop `CX PFL3 → DNa02` goal probe (`0/90/180/270°`, zero DC subtraction)**.
- **No-BS Exclusion Policy:** `CX DNa02` silent autopilot, `ISN/Hugin` satiety, `OdorPrime`, `Optomotor DNp15/CL` autopilot, `Locomotion CPG` autopilot, and `AN` autopilot are **explicitly excluded** from live autopilot.

## Current Open Frontiers (Post-Arc-4)

1. **Unsupervised per-specimen baseline adaptation:** Replace fixed female-calibrated `Hz` constants so cross-specimen wash gates (`G_M2` on `MaleCNS v1.0`) adapt automatically to each connectome's tonic baseline.
2. **Balanced bidirectional `FB1H` teaching in `G_4_4`:** Lift Col 1 `FB1H` baseline above `1 Hz` without losing `KC` sparsity so Stage-2 goal reversal uses both Sugar-pause *and* Bitter-burst signals equally.
3. **Cross-connectome `DPM` sign & raw-`drate` asymmetry:** Resolve why inhibitory `DPM = −1` rescues `MaleCNS W5_mod` yet collapses `v783`, and characterize the innate `B > A` `MBON_αβ_PAM` baseline offset.
4. **Full articulated 3D `NeuroMechFly v2` closed-loop control:** Expand the browser observatory's embodied kinematics toward full multi-leg micro-CT articulation driven by live descending neurons.

## Repository Layout (Arcs 1–4)

```text
pulsed-gated-host/
├── README.md
├── THEORY.md · PGHH_Master_Lab_Log.md            # Arc 1 (SEALED)
├── THEORY_EGHH.md · EGHH_Master_Lab_Log.md       # Arc 2
├── THEORY_ARC3.md · ARC3_Master_Lab_Log.md       # Arc 3A
├── THEORY_ARC3B.md · ARC3B_Master_Lab_Log.md     # Arc 3B
├── ARC3_Summary.md                               # Arc 3A & 3B honest summary
├── THEORY_ARC4.md · ARC4_Master_Lab_Log.md       # Arc 4 (zero-bypass riverbed)
├── ARC4_Summary.md                               # Arc 4 headline gate summary
├── requirements.txt
├── configs/
├── scripts/                                      # Connectome download & annotation tools
├── src/                                          # Shared CUDA LIF / SpMM / plasticity modules
├── experiments/
│   ├── exp00..exp04*.py                          # Arc 1 (PGHH Phases 0–4)
│   ├── eghh01..eghh04*.py                        # Arc 2 (EGHH v1.0)
│   ├── arc3/                                     # Arc 3A (CX compass & FB1H homing)
│   ├── arc3b/                                    # Arc 3B (sleep replay & proxy retirement)
│   ├── arc4/                                     # Arc 4 (12 audited zero-bypass scripts)
│   └── sandbox/                                  # Scratch audits (unlogged)
├── results/                                      # Verified JSON metrics & Arc 4 figures
├── paper/
│   ├── River_in_the_Riverbed_Zenodo_Preprint.md  # Preprint v2.1 (Arcs 1–4.5 Complete)
│   ├── River_in_the_Riverbed_Zenodo_Preprint.pdf # Rebuilt PDF (Release v4.1)
│   ├── build_pdf.py                              # Markdown -> HTML -> Edge headless PDF
│   ├── generate_figures.py
│   └── figures/fig1..fig11*.png
└── demo/
    ├── assets/                                   # Exported FLYSUB subconnectomes
    ├── scripts/
    │   ├── export_v783_subconnectome_v4.py       # Builds FLYSUB03 (v4.0)
    │   └── test_browser_engine_v4.mjs            # 9/9 automated engine tests
    └── web/                                      # Vite + Three.js + WebWorker app
```

## Quick Start (Windows PowerShell / RTX 5070 Ti 12 GB)

```powershell
# 1. Create virtual environment with CUDA 12.8 PyTorch (Blackwell sm_120)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Fetch real FlyWire connectome tables
.\.venv\Scripts\python.exe scripts\download_flywire.py

# 3. Run Arc 4 headline zero-bypass experiments
.\.venv\Scripts\python.exe experiments\arc4\exp_a4_02c_phasic_dan_consolidation.py
.\.venv\Scripts\python.exe experiments\arc4\exp_a4_03b_malecns_dpm_minus1_replay.py
.\.venv\Scripts\python.exe experiments\arc4\exp_a4_04a_stage2_reversal_arena.py

# 4. Browser Observatory v4.0 — run engine tests & local dev server
node demo\scripts\test_browser_engine_v4.mjs
cd demo\web; npm run dev

# 5. Rebuild Preprint v2.0 PDF (requires Edge headless on Windows)
.\.venv\Scripts\python.exe paper\build_pdf.py
```

---

<details>
<summary><strong>Arc 1 Archive — PGHH Phases 0–4 (Sealed Record)</strong></summary>

### FlyWire Connectome Lineages

- **`v630` (127,400 neurons, 14,687,178 CSR edges):** Sugar/Bitter proboscis extension reflex lineage (**Phases 0–2.1**), matching Shiu et al. (2024).
- **Repaired `v783` (138,639 neurons, 62,261 `KC → MBON` plastic edges):** Mushroom Body learning, cross-modal binding, and Phase 4 stress-test lineage (**Phases 3.0–4.0**), with hemispheric graded non-spiking `APL_L`/`APL_R` (`apl_gain = 0.002`, `tau_apl = 5.0 ms`) and Antennal Lobe NT-sign repair (`112,609` mislabeled GABA/Glutamate edges flipped to `-1`; `32,756` non-ionotropic ALLN `5-HT/DA/OA` edges muted to `0`).

### 5-Phase Falsification Roadmap & Verdicts

| Phase | Lineage | Purpose | Executed Verdict & Headline Result |
|---|---|---|---|
| **Phase 0 (`v0.0`)** | `v630` | **The Dry Riverbed:** Reproduce Shiu et al. (2024) sugar-evoked MN9 extension & bitter suppression on CUDA (`SpMM`). | **`PASS`** — `MN9_L = 77.0 → 2.0 Hz` (`97.4%` Bitter supp); `B=16` VRAM `0.281 GB`. |
| **Phase 1 (`v1.0`)** | `v630` | **Controlled Erosion:** Unfreeze 200k recurrent edges under ungated 3-factor STDP (`M(t) = 1.0`, no homeostasis). | **`PASS` (destabilization confirmed)** — `eta=1e-2` avalanche at `~1.65 s` (`91.05 Hz`, `max \|w\| = 5,533 mV`). |
| **Phase 2 (`v2.0`)** | `v630` | **Homeostatic Banks:** Rate scaling & soft E/I normalization vs ungated `M(t) = 1.0` wash. | **`FAIL`** — Blowup tamed (`340.6 mV`), but Bitter supp eroded to `8–15%`. |
| **Phase 2.1 (`v2.1`)** | `v630` | **Surprise-Gate Rescue:** Local `SplitPEGate` (`PE+/PE-`) + soft bounds. | **`PASS` (`6/6` gates)** — `Supp = 86.4%` (`1e-2`) / `100%` (`1e-3`), `+87.3 pp` vs `continuous`. |
| **Phase 3.0 (`v3.0–v3.0d`)** | `v783` | **Keyed-Channel MB Cue Reversal:** `8 arms × 2 twins` (`B=16`) on `62,261` `KC→MBON` edges. | **`v3.0/b/c FAIL → v3.0d PASS`** — AL NT-sign repair dropped `max J` to `0.108`; `Acq +0.183`, `Ret +0.187 [102%]`, `Rev +0.219`. |
| **Phase 3.1 (`v3.1`)** | `v783` | **Cross-Modal Binding (`H0` vs `H0b` vs `H1`):** Compound training, zero-shot transfer, gamma phase test. | **`5/6 PASS` (`FAIL` gamma phase)** — Anti-phase beat in-phase (`+0.265/+0.291` vs `+0.225/+0.227`). |
| **Phase 4 (`v4.0`)** | `v783` | **`B=32` Held-Out Stress & Final Falsification:** Zero retuning, `Odor D/E/F`, 4 flips, 5 s noisy wash, `MN9_L` check. | **`ALL GATES PASS` (`H1` retired)** — `633.6 MB` VRAM; `valence_pe` halved wash drift (`p = 4.88e-5`); `H1` vs `H0b` `p = 0.14–0.88`; `MN9_L 68–72 Hz (96–99.5% supp)`. |

### Sealed Arc 1 Commands

```powershell
# Phases 0–2.1 (v630 Sugar/Bitter reflex lineage)
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py
.\.venv\Scripts\python.exe experiments\exp01_erosion.py
.\.venv\Scripts\python.exe experiments\exp02_homeostasis.py --device cuda
.\.venv\Scripts\python.exe experiments\exp02b_surprise_rescue.py --device cuda --tau-fast 150 --tau-pred 600 --pe-thresh 0.55 --k-pe 10 --tag calibrated

# Phases 3.0–4.0 (repaired v783 Mushroom Body lineage)
.\.venv\Scripts\python.exe experiments\exp03_mb_cue_reversal.py --version v783 --repair-al-nt-signs --apl-gain 0.002 --eta 0.045 --tau-e 80 --iti-ms 500 --n-cycles 3 --device cuda --tag v783
.\.venv\Scripts\python.exe experiments\exp03_1_cross_modal_binding.py --device cuda
.\.venv\Scripts\python.exe experiments\exp04_stress_falsification.py --device cuda

# Synthetic shape-only smoke test (never logged as FlyWire)
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py --synthetic-smoke-test
```

</details>
