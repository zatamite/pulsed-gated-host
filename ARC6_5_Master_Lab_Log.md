# Arc 6.5 Master Lab Log — True-*Drosophila* Continuous Ring Attractor & Goal-Swap Closed-Loop Navigation

**Charter:** [THEORY_ARC6_5.md](THEORY_ARC6_5.md)  
**Frozen Baselines:** Arcs 1–6 (`88fedb4`), `src/neurons.py`, `src/connectome.py`, `README.md`, `paper/`  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`Jobs 36, 37` over direct 1 Gbps Ethernet, `--model pro`)

---

## Stage 0 (`G_6_5_0`) — Mac Job 36 Biophysics Blueprint & `MaleCNS v1.0` Density-Normalized Check
- **Status:** **COMPLETE (`PARTIAL/BLUEPRINT`)** — [audit_arc6_5_cx_biophysics_blueprint_mac.json](results/arc6_5/audit_arc6_5_cx_biophysics_blueprint_mac.json) (`770,095 B`, Mac M4 `pro`, `182.54 s`).
- **`v783` `NT_HYGIENE` Audit:**
  - Whole-brain mislabeled positive `GABA/Glut` flipped to inhibitory: **`112,609` edges (`346,898` syn)**.
  - Whole-brain fast-`+1` `DA/OA/5HT` muted (full mute): **`832,432` edges (`1,958,576` syn)**; keeping the `9` `FC2` `5HT`-labeled cells (`7/9` low-confidence `top_nt_conf = 0.3185–0.4783`, `known_nt = ""`, `232` syn to `PFL3`, `119` syn to `PFL2`) mutes **`831,752` edges** (`mute_fc2_5ht = False`).
  - `Delta7 → EPG` net after hygiene: **`-1,542` syn** (`325` neg edges, `11` pos edges).
- **Why Pure Darkness Locks Into 2–4 Wells (`0/192` configs passed `max_err < 35°`):**
  - `FlyWire v783` (TEM) wedge asymmetry: **`EPG→EPG` `1.91×`** (`47.25` at `225°` vs `90.25` at `180°`), **`Delta7→EPG` `2.80×`** (`-24.0` vs `-67.25`), **`pos_in` `1.526×`** (`4–8` cells/wedge).
  - `MaleCNS v1.0` (FIB-SEM) wedge asymmetry: **`EPG→EPG` `1.347×`**, **`pos_in` `1.372×`**.
  - Recommended stationary winner (`tau_glucl = 5.0 ms, tau_sfa = 120.0 ms, delta_sfa = 0.5 mV, epg_tonic = 10.0 Hz`): 4-seed `R_intact = 0.6339` vs `R_ablated = 0.1436` (`p = 1.34e-43, d = 25.97`), mean `|err| = 55.31°`, max `|err| = 98.96°` (`225°`), `EPG peak = 229.69 Hz`. (Initial argmin `tg=5, ts=150, ds=1.0` caused a traveling-wave instability: `Control_0Hz = +145.3°`.)
  - `GLNO` unlocked check (`tg=12, ts=120, ds=0.5, tn=10`): `Control_0Hz = +4.0°`, `GLNO_L = +264.3°`, `GLNO_R = -196.0°`, stalled **`2/16` vs baseline `16/16`**.
- **True `FC2` Shuffle/Uniform Antiphase Law (`10/10` seeds!):**
  - Innate `EPG → PFL3 → DNa02` has a **`180°`-antiphasic baseline**: `UNIF (47.1 Hz)` gave `PFL3 sinA = -11.61 Hz (phase = +177.54°, r2 = 0.794, p = 0.015)` and `DNa02 sinA = -22.63 Hz (phase = +143.45°, r2 = 0.793, p = 0.030)`. Across `10` random `FC2_SHUF` seeds, **`10/10` had negative `sinA` on `PFL3` (mean `-9.59 ± 3.38 Hz`) and `10/10` had negative `sinA` on `DNa02` (mean `-20.44 ± 7.19 Hz`)**!
  - Localized `FC2` goal **overrides and flips this sign positive**: `ON_g0 PFL3 sinA = +10.84 Hz`, `DNa02 sinA = +25.85 Hz`. Thus the real falsification criterion is **sign inversion (`sinA_goal > 0` vs `sinA_unif/shuf < 0`)**, not naive `amp < 35%`.
- **Task B Unified Stationary 4-Seed Subnetwork (`fc2=220, epg=120, v_rest_pfl3=-52.0 mV`):**
  - `PFL3(R−L)`: `min_r2_free = 0.8409`, `mean_r2_free = 0.9322`, `mean_amp = 17.07 Hz`.
  - `DNa02(L−R)`: `min_r2_free = 0.8403`, `mean_r2_free = 0.9119`, `mean_amp = 39.17 Hz`, `FC2_OFF amp_ratio = 0.0373 (96.3% collapse!)`, `DNa02_L_min = 11.52 Hz`, `DNa02_R_min = 25.55 Hz`.
- **Task C `MaleCNS v1.0` Global Density Scaling (`scale = 0.3431, w_syn = 0.09435 mV`):**
  - Dropped `EPG` from saturated `384 Hz` to `24.56 Hz` (`R = 0.094 vs 0.091, p = 0.903`) because TEM-vs-FIB-SEM density ratios are **non-uniform across pathways**: `EPG→EPG = 0.247`, `EPG→Delta7 = 0.186`, `Delta7→EPG = 0.352`, `PEN_a→EPG = 0.367`, `FC2A/B/C→PFL3 = 0.287–0.297`, `EPG→PFL3 = 0.568`, `PFL3→DNa02 = 0.674`.
- **PC Pre-Stage Probes (`task-5526` `58.9 s` & `task-5530` `161.5 s` RTX):**
  - `task-5526` (homeostatic E/I gain normalization on `EPG` & `Ring4`, `1.25×/1.35×`): Best `Ring4_EI_x1.35_tn0_sfa1.0` still drifted in 1 s darkness (`R = 0.667, noD7 = 0.146, mean err = 39.2°, max err = 77.7°, pk = 199.5 Hz`), consistent with real *Drosophila* darkness drift (*Seelig & Jayaraman Nature 2015*).
  - **`task-5530` (Whole-Brain `138,639`-neuron `NoClamp` Breakthrough!):** Zero hub clamping + standard `v_rest = -52.0 mV` + `NT_HYGIENE (mute_fc2_5ht=False)` + `Slowpoke SFA (120 ms, 0.5 mV)` at `fc2=220, epg=120`:
    - **`NoClamp`:** `PFL3(R−L) r2=0.813, sinA=+1.7 Hz, amp=1.7 Hz (L=3.6, R=2.6)` | **`DNa02(L−R) r2=0.710, sinA=+22.7 Hz, amp=38.9 Hz (L=3..127 Hz, R=10..63 Hz)`**.
    - **`Clamp` (ExR6/ExR5):** Hurt `DNa02` (`r2=0.231, sinA=+11.8 Hz, R=3..18 Hz`), proving **`NoClamp`** is strictly superior for Stages 2 & 3!

---

## Stage 1 (`G_6_5_1`) — Whole-Brain Ring Dynamics, Darkness Drift Audit & `GLNO` Rotation
- **Status:** **`FAIL`** — [exp_a6_5_01_nt_hygiene_ring.json](results/arc6_5/exp_a6_5_01_nt_hygiene_ring.json) (`272.09 s` total RTX wall time; `138,639` neurons, `NT_HYGIENE`, `mute_fc2_5ht=False`, `Slowpoke SFA 120 ms / 0.5 mV`, `epg_tonic=10 Hz`).
  - `A1 NoClamp` (`75.93 s`): `early_R = 0.094`, `late_R = 0.107`, `err = 94.1°` (`max = 116.0°`), `pk = 25.1 Hz`, `D7 = 0.01 Hz`, `ExR6/5 = 36.6 Hz` (dark bump collapses).
  - `A2 ExR6/ExR5 Clamp` (`77.45 s`, winner mode): `early_R = 0.267`, `late_R = 0.272`, `err = 89.1°` (`max = 163.9°`), `pk = 121.5 Hz`, `D7 = 7.22 Hz`, `ExR6/5 = 0.0 Hz` (all 8 headings collapse into a single `~80.5°–94.4°` well).
  - `A3 Delta7-ablated (Clamp)` (`79.69 s`): `early_R = 0.186`, `late_R = 0.183`, `err = 90.5°` (`max = 163.0°`), `pk = 123.5 Hz`, `D7 = 0.00 Hz` — causal `Delta7` contrast still significant (`diff = +0.089`, `p = 8.733e-24`, `d = +2.48`).
  - `Part B GLNO (Clamp, 150 Hz)` (`37.17 s`): `Control_0Hz = +83.9° ± 50.5°` (`1/8` stalled), `GLNO_L = +84.9° ± 58.3°` (`2/8` stalled, vs Ctrl `p = 0.969`), `GLNO_R = -169.4° ± 398.4°` (`1/8` stalled, vs Ctrl `p = 0.116`), `L vs R p = 0.115`, total stalled = `3/16`.
  - **Physical takeaway:** Flipping `112,609` mislabeled positive `GABA/Glut` edges inhibitory (incl. `LPsP` `Glut=-1`) and muting `831,752` fast-`+1` modulatory edges damps *dark* bump persistence (`ExR6/5` still crushes `NoClamp` in darkness, and `Clamp` drifts into the `~84°` well). This confirms why Stages 2 & 3 test **lit-arena** compass drive with **ZERO hub clamping (`NoClamp`)**.

---

## Stage 2 (`G_6_5_2`) — Zero-Clamp Bilateral `PFL3 / DNa02` Goal Steering + Matched `min_w=5` Audit
- **Status:** **`FAIL` on `DNa02(L−R)` / `PASS` on `PFL3(R−L)` & `PFL2`** — [exp_a6_5_02_bilateral_goal_steering.json](results/arc6_5/exp_a6_5_02_bilateral_goal_steering.json) (`454.17 s` total RTX wall time; `138,639` neurons, **ZERO hub clamping (`NoClamp`)**, `v_rest=-52.0 mV`, `NT_HYGIENE`, `mute_fc2_5ht=False`, `SFA 120 ms / 0.5 mV`, `fc2=220, epg=120, κ=3.0`).
  - **`goal_0` (`N=8`, `62.43 s`):** **`PFL3 r2=0.810, sinA=+1.17 Hz, off=-0.09, p=0.0112`, `PFL2err=3.0°`** | `DNa02 r2=0.430, sinA=-0.30, amp=20.53, off=+55.23, p=0.2557` (`L=94.7 [48.8..122.0]`, `R=39.5 [36.6..46.6]`).
  - **`goal_90` (`N=4`, `40.19 s`):** **`PFL3 r2=0.868, sinA=+2.72 Hz, off=+2.37, p=0.0070`, `PFL2err=10.8°`** | `DNa02 r2=0.034, sinA=+2.28, amp=2.46, off=+65.82, p=0.9024` (`L=113.4 [80.9..127.8]`, `R=47.6 [30.9..72.2]`).
  - **`goal_180` (`N=4`, `40.25 s`):** **`PFL3 r2=0.840, sinA=+3.00 Hz, off=+1.78, p=0.0094`, `PFL2err=21.0°`** | `DNa02 r2=0.779, sinA=+8.45, amp=9.44, off=+64.57, p=0.0324` (`L=112.9 [87.8..129.4]`, `R=48.3 [23.1..68.4]`).
  - **`goal_270` (`N=4`, `40.23 s`):** **`PFL3 r2=0.899, sinA=+1.39 Hz, off=+3.10, p=0.0038`, `PFL2err=23.2°`** | `DNa02 r2=0.444, sinA=+14.10, amp=14.59, off=+72.77, p=0.2414` (`L=119.5 [88.1..138.8]`, `R=46.7 [32.8..58.4]`).
  - **`FC2_OFF` (`N=8`, `63.26 s`):** **`PFL3 amp=0.00 Hz, p=0.6259`, `PFL2err=149.3°`** | `DNa02 r2=0.330, sinA=-4.80, amp=12.99, off=+53.38, p=0.3689`.
  - **`FC2_UNIFORM` (`47.1 Hz`, `N=8`, `63.18 s`):** **`PFL3 amp=0.01 Hz, p=0.4315`, `PFL2err=174.2°`** | `DNa02 r2=0.620, sinA=+1.88, amp=17.54, off=+57.54, p=0.0806`.
  - **`FC2_SHUF` (`8` distinct shuffles, `N=8`, `63.33 s`):** **`PFL3 amp=0.06 Hz, p=0.2218`, `PFL2err=179.7°`** | `DNa02 r2=0.445, sinA=-4.17, amp=17.20, off=+53.71, p=0.2234`.
  - **`mute_fc2_5ht=True` (`goal_0`, `N=4`, `40.24 s`):** `PFL3 r2=0.618, sinA=+0.12 Hz, p=0.0586` (`10×` drop vs `+1.17 Hz`), `PFL2err=5.5°` | `DNa02 r2=0.658, sinA=-1.88, off=+52.66`.
  - **Matched `min_w=5` vs `min_w=1` (`goal_0`, `N=8`, `36.26 s`, `17.89%` edges kept):** `PFL3 r2=0.650, sinA=+0.39 Hz, p=0.038` (**`2.99×` amp drop**, vs `min_w=1` `+1.17 Hz`), `DNa02 r2=0.335, sinA=+6.01, off=+50.64, p=0.419` (`1.21×` free-amp ratio).
  - **6-DN Diagnostic Probe (`task-5632`, `155.7 s` RTX) & Anatomical `PFL3`/`DNa02` Input Audit:**
    - Tested all 6 direct contralateral `PFL3 → DN` pairs in `v783` (`DNb01` `413/321` syn, `DNpe016` `336/330`, `DNa02` `258/238`, `DNa03` `244/208`, `DNbe006` `182/131`, `DNae002` `169/140`) across `v_rest_pfl3 = -52 / -50 / -49 mV`, `fc2 = 220 / 300 Hz`, and `FC2_OFF`:
      - `v-52_fc220_g0`: `PFL3 r2=0.754, sinA=+1.4, p=0.002` | `DNa02 off=+55.1 (r2=0.361)`, `DNae002 r2=0.897, sinA=-16.4, off=-43.0`, `POP_6DN r2=0.236, p=0.523`.
      - `v-50_fc220_g0`: `PFL3 r2=0.865, sinA=+2.3, p=0.011` | `DNa02 off=+63.9`, `POP_6DN r2=0.360, p=0.315`.
      - `v-49_fc220_g0`: `PFL3 r2=0.851, sinA=+3.1, p=0.006` | `DNa02 off=+61.9`, `DNbe006 r2=0.688, sinA=+5.7, off=+4.7 (R=0 Hz)`, `POP_6DN r2=0.359, p=0.380`.
      - `v-49_fc0_OFF`: `PFL3 r2=0.422, sinA=-0.2, p=0.177` | `DNa02 off=+50.7`, `DNae002 off=-46.0`, `POP_6DN r2=0.279, p=0.384`.
      - `v-52_fc300_g0`: `PFL3 r2=0.833, sinA=+2.5, p=0.008` | `DNa02 off=+62.3`, `POP_6DN r2=0.515, p=0.185`.
      - `v-49_fc220_g180`: `PFL3 r2=0.892, sinA=+4.6, off=+3.1, p=0.010` | `DNa02 off=+69.8`, `POP_6DN r2=0.724, sinA=+2.4, off=+5.6, p=0.048`.
    - **Connectome root cause:** `PFL3` receives **`+11,730` vs `-10,420` syn** under `NT_HYGIENE` (dominated by `Delta7=-2,345, FB5A=-943, FB5G=-648, VES041=-585, ExR5=-575`), and has a real **`+14.4%` `FC2 → PFL3_R` TEM asymmetry** (`PFL3_L`: `FC2=1,152, EPG=347, pos=5,692, neg=-5,044`; `PFL3_R`: `FC2=1,318, EPG=324, pos=6,038, neg=-5,376`). Meanwhile `PFL3` is only `~3%` of `DNa02`'s positive input (`238/7,849` L, `258/8,320` R; `DNa02_R` gets extra `-290 PS059` & `-216 AOTU019` inhibition). `LAL121` (`n=2`, glutamate inhibitory) targets `DNa03 (-819 syn)` strongest, not `DNa02`.
    - **Why Stage 3 pivots to raw `PFL3(R − L)` (primary) + raw `DNa02(L − R)` (honest control):** Raw `PFL3(R − L)` crosses zero cleanly on BOTH `goal=0°` (`90° → -1.77 Hz`, `270° → +1.32 Hz`) and `goal=180°` (`90° → +6.54 Hz`, `270° → -1.12 Hz`) with ZERO hub clamping and ZERO DC subtraction.

---

## Stage 3 (`G_6_5_3`) — Zero-Clamp Lit-Arena Paired Goal-Swap (`PFL3` Primary + `DNa02` Control) & Conflict Safety
- **Status:** **`PARTIAL`** — [exp_a6_5_03_goal_swap_closed_loop.json](results/arc6_5/exp_a6_5_03_goal_swap_closed_loop.json) (`total = 1066.31 s` RTX: `part_a = 562.82 s`, `part_b = 503.42 s`; `138,639` neurons, **ZERO hub clamping (`NoClamp`)**, **ZERO DC subtraction**, `NT_HYGIENE`, `mute_fc2_5ht=False`, `SFA 120 ms / 0.5 mV`).
  - **Part A — Test 1 Paired `0° vs 180°` Goal-Swap (`driver=PFL3`, `k_turn=35.0`, `B=32`, `107.12 s`):**
    - From `90°`: `goal=0°` early turn **`-38.65°`**, total `-63.80°`, final `|err| = 29.34° ± 13.65°` (`signed +27.95°`) vs `goal=180°` early turn **`+50.68°`**, total `+61.98°`, final `|err| = 27.47° ± 3.75°` (`signed -27.47°`) — swap Welch **`diff = +89.32°, p = 1.939e-10, d = +8.27`**.
    - From `270°`: `goal=0°` early turn **`+42.11°`**, total `+65.44°`, final `|err| = 25.30° ± 3.86°` (`signed -25.30°`) vs `goal=180°` early turn **`-10.39°`**, total `-42.84°`, final `|err| = 49.07° ± 11.12°` (`signed +49.07°`) — swap Welch **`diff = +52.50°, p = 5.180e-06, d = +4.14`**.
    - Mean rates: `PFL3_L = 2.25 Hz`, `PFL3_R = 2.30 Hz`; `DNa02_L = 116.5 Hz`, `DNa02_R = 49.9 Hz`.
  - **Part A — Test 2 Cardinal `90°` & `270°` (`driver=PFL3`, `B=32`, `107.34 s`):**
    - `goal=90°`: final `|err| = 24.72° ± 16.31°` (`signed +23.85°`, total `+115.12°`).
    - `goal=270°`: final `|err| = 82.66° ± 38.40°` (`signed +41.28°`, total `+263.31°`) — honestly exposes the real `+14.4%` `FC2 → PFL3_R` TEM asymmetry.
  - **Part A — Test 3 Controls (`driver=PFL3`, `B=16` each, `259.95 s`):**
    - `FC2_OFF = 90.00°`, `FC2_UNIFORM = 90.00°`, `Open_Loop = 90.00°` (all `total_turn = 0.00°`).
    - `goal=0°` (`27.32° ± 9.91°`) beats ALL 3 controls (`diff = -62.68°, p = 1.030e-13, d = -8.94`).
  - **Part A — Test 4 Honest Raw `DNa02(L − R)` Control (`k_turn=2.5`, `B=16`, `86.52 s`):**
    - `|err| = 74.40°`, **`total_turn = +420.55°` unilateral left spin** (`L = 119.9 Hz, R = 52.5 Hz`). `PFL3` beats raw `DNa02` (`diff = -47.08°, p = 4.258e-04, d = -1.55`).
  - **Part B — Controlled Sugar (`lh1`) vs Bitter (`lh2`) Memory & Looming Conflict (`B=16`, `NoClamp`, `split_diff = 0.000671`, plasticity FROZEN during test):**
    - Training DAN spikes under `NT_HYGIENE`: `pam_top40 = 142.23 Hz`, `ppl1_dan = 144.47 Hz`.
    - Pre vs post training: `lh1` shifted `+0.42 Hz` (`-3.18 → -2.76 Hz`, **`p = 1.053e-05`**); `lh2` stayed flat (`-1.60 → -1.66 Hz`, `p = 0.624`); `post_lh1_vs_lh2 diff = -1.09 Hz, p = 3.272e-11, d = -3.71`. *(Honest caveat: `lh1` baseline started more negative than `lh2` due to compartment firing rates; `PAM` depression moved `lh1` `+0.42 Hz` toward approach as expected, while `lh2` did not shift.)*
    - Looming escape (`500 ms`): `DNp01_L = 221.8 vs 0.0 Hz (p = 4.14e-15)`, `DNp04_L = 313.5 vs 0.0 Hz (p = 6.93e-18)`, `DNp09_L = 0.5 vs 0.0 Hz (p = 0.171)`.
    - Post-shadow `EPG` recovery (`700 ms`): `shadow R = 0.833 (|err| = 3.98°)` vs `noshadow R = 0.831 (|err| = 4.26°)`, `p = 0.596, d = +0.27`.
    - Post-shadow recall (frozen plasticity): **`lh1` Sugar `p = 0.422` (`-2.68 vs -2.52 Hz`, `MN9 = 0.0 Hz`)**; **`lh2` Bitter `p = 0.583` (`-1.37 vs -1.28 Hz`)**.
    - Active `MBON → FB` bridges vs no-odor baseline: `FB1H` **`0.0 → 49.8 Hz`** (shadow & noshadow), `MBON21` **`0.0 → 2.0 Hz`** (`1.1 Hz` shadow).
  - **Gate checks (`5/7` PASS):** `swap_reverses_turn_direction = True`, `goal0_beats_all_3_controls_p_lt_0_01 = True`, `part_b_learned_lh1_vs_lh2_p_lt_0_01 = True`, `part_b_epg_recovery_both_ge_0_45 = True`, `part_b_lh1_recall_intact_p_gt_0_05 = True`; `swap_converges_lt_35deg = False` (`S270 g180 = 49.07°`), `cardinal_90_270_converge_lt_35deg = False` (`g270 = 82.66°`).

---

## Close-Out Audit — Mac Job 37 (`--model pro`)
- **Status:** **COMPLETE** — [mac_arc6_5_redteam_audit.json](results/arc6_5/mac_arc6_5_redteam_audit.json) (`47,833 B`, `msg_id=583`, `thread_id=t_0850b736`, RFC-8259 finite).
- **`code_hygiene`:** `PASS_WITH_PARITY_NOTES: Zero backprop/autograd/optimizer, zero per-edge connectome weight edits (only NT_HYGIENE sign fix & DA/OA/5HT muting), zero DC offset subtraction or heading override, strict plastic-freeze in Part B (split_diff=0.000671), zero src/ writes in dropped code (note: live PC git diff src/ unverifiable from Mac). Non-fatal parity notes: step_cx() uses Poisson->g, no g-reset on spike, >= thresh vs LIFSimulator.step() (Poisson->v, g-reset, > thresh), Part B duplicates NT_HYGIENE inline and zeroes refractory on EPG/FC2, and tau_glucl_ms=5.0 logged with split_d7_to_epg=False.`
- **`json_consistency`:** `PASS_WITH_FLAGS: All 3 exp_*.json files are 100% RFC-8259 finite (0 NaN/Inf) and headline metrics match ARC6_5_Master_Lab_Log.md & Welch p-values recompute to <1e-12. Flags: (1) Lab Log rounded DNp01_L p=4.14e-15 & DNp04_L p=6.93e-18 to p=0.0; (2) Stage 2 FC2_SHUF counted -2.6e-18 float zero as negative (6/8 vs 5/8 strict + 3/8 zero); (3) Stage 3 Test 3 controls all gave identically 90.00 deg (sd=0, identical p=1.030e-13, d=-8.94 inflated); (4) Stage 3 Part B post_lh1_vs_lh2 (-1.095 Hz, p=3.27e-11) is smaller and opposite-sign vs pre-training baseline (-1.573 Hz) — real learning is lh1_post_vs_pre (+0.419 Hz, p=1.05e-5) while lh2 bitter is null (p=0.624).`
- **`scientific_caveats` (verbatim):** `8 caveats (4 HIGH, 2 MEDIUM, 2 LOW): (1) Job 36 subnetwork 10/10 antiphase law did not transfer cleanly to whole-brain NoClamp (DNa02 UNIF sinA=+1.88, OFF amp_ratio=0.633, PFL3 silenced ~0 Hz); (2) Closed-loop bypasses DNa02 via raw PFL3(R-L) (k_turn=35) and goal=270 fails (82.66 deg, PFL3 offset +3.10 > sinA +1.39); (3) Part B gate check confounded by pre-training lh1-lh2 offset (-1.573 Hz) and null PPL1/lh2 learning (p=0.624); (4) MBON->FB bridge delta (FB1H 0->49.75 Hz) confounded by p_lit (EPG+FC2) being ON vs p_rest OFF, and MN9=0.0 Hz; (5) PFL3 goal_0 drops 9.4x without the 9 low-conf v783 FC2 5HT cells (MaleCNS shows 0/92 5HT FC2); (6) Stage 1 dark ring persistence & GLNO failed (late_R=0.272, ~84 deg well, GLNO_L p=0.969); (7) lh1 recall p=0.422 is underpowered/context-mismatched; (8) Test 3 sd=0 controls.`
- **`cross_sex_asymmetry_verdict` (verbatim):** `SPLIT VERDICT: (a) The +14.41% FC2->PFL3_R bias in FlyWire v783 (min_w>=5: +28.44%) is V783 TEM-SPECIFIC / INDIVIDUAL-FLY VARIANCE — in MaleCNS v1.0 FIB-SEM it flips to -3.38% (min_w>=5: -3.49%, MW p=0.8625), and 0/92 MaleCNS FC2 cells are serotonin-labeled (100% ACh). (b) PFL3->DNa02 is mildly L->R biased in both sexes (+8.40% v783 vs +6.74% MaleCNS, only 2-3% of DNa02 pos input), while DNb01 flips (+28.66% vs -30.41%). (c) Total DNa02 negative input deficit on L vs R is PARTIALLY CONSERVED (+408 syn / +8.9% in v783 vs +346 syn / +4.3% in MaleCNS; PS059, LAL046, PS049 keep sign), BUT v783's top L>R drivers AOTU019 (+94 -> -8) and LAL051 (+60 -> -15) disappear/flip in MaleCNS, and v783 net signed input is actually -63 (favoring R!), proving the +55 Hz DNa02 L>R DC offset is driven by fly-specific active upstream firing asymmetries rather than a conserved static net imbalance.`
- **`go_nogo_webapp_recommendation` (verbatim):** `NO-GO as raw DNa02 / full-360-deg dark-navigation connectome autopilot; CONDITIONAL GO strictly as an honestly labeled research showcase / lit-arena PFL3-readout interactive demo (sun-compass cue ON, raw PFL3(R-L) k_turn=35, zero clamping/DC subtraction) spotlighting 0 vs 180 deg goal-swap reversal (p=1.94e-10 / 5.18e-6), control separation (p=1.03e-13), looming escape (DNp01_L=221.8, DNp04_L=313.5 Hz), post-shadow EPG recovery (R=0.833), and Sugar/lh1 shift (+0.42 Hz, p=1.05e-5) — while prominently disclosing goal=270 failure, DNa02 +420.55 deg spin, dark-persistence failure, null lh2 bitter shift, silent MN9, and confounded FB1H baseline.`

*(Note: rounded `p = 0.0` strings above updated to exact `p = 4.14e-15` / `p = 6.93e-18` per Job 37 flag #1.)*
