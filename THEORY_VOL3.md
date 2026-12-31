# Volume 3 Theory & Pre-Registered Charter — Active-AP 2-Compartment `GF`, Bipolar Graded `L1` ON-Pathway, Emergent VNC Stepping (`SFA + I_h`), and Zero-Shortcut Embodied Fly

**Status:** **PHASE 1 IN PROGRESS (`V3.0` + `V3.1`, started 2026-12-30)**  
**Branch:** `volume-3` (cleanly branched from frozen Volume 2 / Volume 1 merge commit `00c48e6`)  
**Frozen Earlier Volumes (DO NOT MODIFY):**
- **Volume 1 (`v6.0` / `72984df`):** `src/`, `experiments/arc1..9/`, `results/arc1..9/`
- **Volume 2 (`v7.0` / `00c48e6`):** `v2/`, `demo/`, `paper/`
**Primary Connectome:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, FIB-SEM)

---

## Why Volume 3 Exists
Volume 2 (`COBA v7.0`) proved conductance-based shunting, graded OFF-pathway optomotor (`L2/L3 → T5 → HS/DNp15`), `COBA` pixel-looming sensory selectivity, and `AN+SA` tonic gain braking matching `8/8` anatomical 3-hop EI signs. It also pinpointed **four exact biophysical ceilings** that prevented a realistic, autonomous moving fly:

1. **Single-Compartment `GF` Shunting Under KCL-Exact Symmetric `ShakB` (`exp_v2_06`):** Point-LIF `GF` caps pre-spike `dv` at `7 mV` (vs `~+70 mV` in vivo action potential), so symmetric rectifying `ShakB` drains `GF` into sub-threshold `TTMn`/`AMMC-A1` (`2.05 → 0.00 Hz`) instead of driving `<5 ms` takeoff.
2. **Dark-Silent `T4a/T4b` ON-Pathway & Dark `EPG` Ring (`exp_v2_01/04c/06`):** Zero spontaneous baseline conductance in `Mi1/Tm3` and `EPG/PEN_a`, plus `LaminaL1TrueBioFilter` clipped `≥ 0.0` (cannot hold resting tonic Glu release in darkness and hyperpolarize in light to disinhibit `Mi1/Tm3`), froze `T4a/T4b = 0.00 Hz` and Dark `EPG = 0/32`.
3. **No Intrinsic VNC Rhythmogenesis (`exp_v2_07`):** Without intracellular burst/rebound channels (`I_h` HCN rebound + `Slowpoke` `K_Ca` spike-frequency adaptation), constant descending drive (`oDN1`/`BDN2`) cannot generate emergent stepping alternation from the connectome's reciprocal `vnc_intrinsic` microcircuits.
4. **Confounded V2.3 MuJoCo Body (`exp_v2_07/08`):** The prototype body carried a `0.18 N·m/rad` passive righting spring, a forward-thrust shortcut, and a `j_flex` sign bug on `T1L` grooming. Volume 3 **will not build `V3.2` MuJoCo** until `V3.1` first earns honest biological dynamics inside the pure connectome simulator.

---

## Anti-Cheat Charter (Strictly Unchanged)
1. **`@torch.no_grad()` & Zero Backprop:** Zero autograd, optimizers, loss gradients, or per-edge weight edits.
2. **Global Biophysical Scalars & Cell-Class Channels Only:** New mechanisms are explicit, toggleable (default `OFF`), literature-motivated biophysical equations with matched `OFF` controls (`g_tonic_e=0`, `(delta_g_sfa, g_ih_max)=(0,0)`, `chem_only`, `1-comp sym ShakB`).
3. **Zero Fake Oscillators or Arbiters:** Emergent VNC stepping (`exp_v3_03`) uses **pure constant DC descending drive** (`oDN1`/`BDN2`) — zero oscillating inputs, zero Python sine-wave CPGs, zero `if/else` phase switches.
4. **Zero Shortcuts in Later Embodied Body (`V3.2`):** Gated on `V3.1` + Mac Job 56 `--model pro` audit.

---

## Staged Volume 3 Roadmap

| Milestone | Scope | Key Controls & Falsification Gate |
|---|---|---|
| **V3.0 — Engine Extensions & Anatomical Audit** | `v3/engine/v3_sim.py` (2-comp Active-AP `GF`, generalized `Slowpoke` `K_Ca` SFA + `I_h` HCN rebound, toggleable cell-class `g_tonic_e`), `v3/engine/optic_v3.py` (`LaminaL1BipolarFilter`, `rest=0.65`), 6 mandatory unit tests, **Mac Job 55** (`audit_v3_job55_vnc_cpg_and_rosters_mac.json`) | Exact `CUBA-exact` & `V2.3 COBA` parity (`0` mismatches), 2-comp `GF` drives `TTMn < 3 ms` with KCL-exact symmetry, synthetic 2-neuron `I_h+SFA` half-center oscillates anti-phase `4–12 Hz`, `tonic_idx` & `silence_idx` isolation. |
| **V3.1 — Pure-Connectome Breakthrough Suite (RTX)** | `exp_v3_01` (2-comp Active-AP `GF` + KCL-exact symmetric `ShakB` escape), `exp_v3_02` (`T4a/T4b` ON-pathway + Dark `EPG` ring via `LaminaL1BipolarFilter` & tonic resting conductance), `exp_v3_03` (emergent VNC stepping rhythm from pure DC `oDN1`/`BDN2` + intrinsic `SFA`/`I_h`) | Honest head-to-head tables vs matched `OFF` controls (`g_tonic_e=0`, `NoCue`, `chem_only`, `1-comp sym`, `(0,0)`). Failures stay logged as `FAIL`. |
| **Phase 1 Gate (`Job 56`)** | Mac M4 (`--model pro`) independent red-team audit + local `v3/experiments/audit_v3_phase1_verify.py` | Strict `GO / CONDITIONAL_GO / NO_GO` before building **V3.2** (zero-shortcut 3-DoF/leg MuJoCo body). |
| **V3.2 — Zero-Shortcut 3-DoF/Leg Embodied Fly** *(gated on Job 56)* | Remove `0.18 N·m/rad` righting spring & thrust shortcuts; fix `j_flex` sign; close `VNC MNs → 3-DoF/leg MuJoCo → CO/CS/HP → AN/SA → Brain` | Must beat open-loop & `AN`-silenced controls without passive stabilizing cheats. |
| **V3.3 — Live Embodied Web Observatory (`v8.0`)** *(gated on V3.2)* | Interactive live physics + brain tab only for circuits clearing strict `GO` | Zero regressions to frozen `v5.0` / `v6.0` / `v7.0` tabs. |

---

## Volume 3 Phase 1 Results (V3.0 + V3.1 — MaleCNS v1.0, `NT_HYGIENE min_w=1`)

### V3.0 Engine & Unit Tests (`v3/engine/v3_sim.py`, `optic_v3.py`, `test_v3_sim.py`)
- **6/6 CUDA Unit Tests PASS:**
  - `test_1_cuba_exact_parity`: `0` mismatches, `max_dv = 0.0`, `694` spikes vs frozen `src/neurons.py::LIFSimulator.step()`.
  - `test_2_v2_coba_parity`: `0` mismatches, `max_dv = 0.0`, `742` spikes vs `v2/engine/coba_sim.py::V2BiophysicalSimulator`.
  - `test_3_2comp_active_ap_gf_shakb`: `GF → TTMn = 0.5 ms`, `max_v_axon = 20.0 mV`, `vdend_diff = 0.46 mV` (`2-comp`) vs `2.75 mV` (`1-comp`, **`6×` dendritic isolation**), `ctrl_1comp_ttmn_spk = 0`.
  - `test_4_synthetic_half_center_oscillation`: `peak_hz = 6.67 Hz`, `antiphase_r = -0.432` (Gaussian `sigma = 30 ms`), `12 / 11` spikes vs `(0,0)` control `98 / 98`.
  - `test_5_tonic_isolation`: `non_tonic_max_dv = 0.0`, `sub_tonic_v = -47.656 mV`.
  - `test_6_silence_and_bipolar_l1`: silenced soma `4` spikes / downstream `0` (intact `2`); `LaminaL1BipolarFilter`: `grey = 0.65`, `dark_onset = 1.0`, `bright_onset = 0.0`.
- **Mac Job 55 (`audit_v3_job55_vnc_cpg_and_rosters_mac.json`, `43.2 s`, `PASS all 6 checks`):** `zero_overlap_check = True` (`71` disjoint 3-DoF MN pools), `job48_crosscheck.exact_agreement_all = True`, `13,150` active `vnc_intrinsic` bodies, `L1 → Mi1 = -142,185` (`Glu`), `L1 → Tm3 = -151,537` (`Glu`), `Mi1 → T4a = +115,153` (`ACh`). Key anatomical discovery: `flex_pre`/`ext_pre` are pure ACh; reciprocal inhibition is mediated by disynaptic `antagonist_inh_premotor` and `all_segment_vnc_intrinsic_somaSide` commissural L↔R (`ei_index = -0.26`).

### V3.1 Pure-Connectome Breakthrough Suite (RTX 5070 Ti)

| Experiment | Runtime | Verdict | Headline Honest Metrics |
|---|---|---|---|
| **`exp_v3_01`** (2-comp Active-AP `GF` + KCL-exact sym `ShakB`) | `950.9 s` | **`PARTIAL`** (`sub5ms=True`, `loom_rescue=False`) | **Part A Latency (`16/16`):** `chem_only` `TTMn 84.4 Hz (7.07 ms)`, `PSI 66.4 Hz (7.18 ms)` → `2comp_sym_rect5.0` **`TTMn 203.8 Hz (0.50 ms)`, `PSI 198.8 Hz (0.50 ms)`** → `2comp_sym_rect8.0` **`TTMn 225.5 Hz (0.30 ms)`, `PSI 222.2 Hz (0.30 ms)`** (`23.6×` faster than chemical). **Part B Pixel Loom:** `1comp_sym_rect5.0` collapsed `GF` (`1.83 → 0.27 Hz`, `PSI = 0.00`) vs `2comp_sym_rect8.0` rescued `GF` (`1.38 Hz`, `p = 1.515e-6` vs 1-comp; Loom vs Cloud `p = 1.762e-7`) and **unlocked `PSI` (`0.00 → 1.34 Hz`, `p = 4.208e-7`; `ohm0.5_rect5.0 = 1.47 Hz`, `1:1` with `GF`)**. `TTMn` rose `4.51 → 6.52 Hz` (`rect5.0`, `p = 0.0146` vs `chem_only`, missed strict `p < 0.001`). `DLMn_ab` stayed inverted (`136–143` vs `194–202 Hz`). |
| **`exp_v3_02`** (Bipolar `L1` ON-pathway + Dark `EPG` ring) | `1,888.9 s` | **`FAIL`** (`ON_T4=False`, `Dark_EPG=False`) | **Part A (`ON`):** `Mi1` rose `2.2 → 7.5 Hz`, `Tm3` `0.0 → 1.0 Hz` (`g = 0.00 → 0.23`), yet **`T4a = T4b = 0.00 Hz`**. `Bright_CW` (75% dark) drove `pop = 11.25–11.38 Hz` (`Dark_CW = 7.45–7.59`, `Flicker = 7.08`, `Static_Bright = 0.02`); `Dark_CW` OFF stayed intact (`T5a DSI = +0.702–0.707`, `HS = +52.8 / -4.1`). **Part B (`Dark EPG`):** `tau_slow = 100 ms` `PEN_a → EPG` **kept the ring alive in pure darkness** (`late = 8.0 Hz` at `g = 0.00`, `25.6–37.9 Hz` at `g = 0.14–0.23`, `fast_pena = 61.5 Hz`) and sharpened `R_late` **`3.3×`** vs `fast_pena` (`0.096` vs `0.029`), **but smeared uniformly** (`R_late ≤ 0.096`, `err = 83–100°`, `0/32` persistent; `NoCue R = 0.170` at `g = 0.17`). |
| **`exp_v3_03`** (Emergent VNC stepping from DC `oDN1` / `oDN1+BDN2`) | `828.4 s` | **`FAIL`** (`passed=[]`) | **Pre-registered `(sfa>0, ih>0)` failed:** uniform strong `delta_g_sfa = 0.8–3.5` across all `13,858` VNC bodies suppressed rates `5–8×` (`40.6 → 5.3 Hz`) and **destroyed baseline `ThC` anti-phase correlation** (`-0.549 → +0.051`, `p = 4.18e-11`), while raising canonical `flex/ext` `FFT 3–15 Hz` power (`0.348 → 0.472`, `p = 1.84e-6`). **Major baseline discovery (`sfa=0, ih=0`, pure constant DC `oDN1+BDN2`):** naked `MaleCNS COBA` VNC showed **spontaneous tripod polarity on `ThC` (`T1L/T2R/T3L` pro `62.9/66.2/52.2` vs ret `22.1/29.0/32.2`; `T1R/T2L/T3R` ret `59.5/39.6/59.7` vs pro `34.0/15.7/14.1`)** with `ThC_r = -0.549`, `ThC_LR = -0.232`, `ThC_Adj = -0.073`, `ThC_T13 = +0.012`, `ThC_FFT = 0.483`, `pk = 7.8 Hz`, `pop = 1.43 Hz`. *(Caveat: mean-rate + `r0` summary cannot yet distinguish sustained cyclic tripod switching from static/flickering tripod bias — must inspect time-series & sweep gentle `SFA = 0.05–0.4` in V3.2.)* |

### Mac Job 56 Independent Red-Team Audit (`audit_v3_job56_phase1_mac.json`, `msg_id=631`, `t_2370cecc`)
- **`overall_audit_integrity_pass = true`:** `AST clean 6/6`, `RFC-8259 3/3 (nonfinite=0)`, KCL-exact 2-comp `GF` symmetry verified on `v_axon` (zero double-counting; `v_dend` axially decoupled during `+20 mV / 0.8 ms` AP clamp; V1/V2 branches untouched), **`195/195` stats recomputed (`max_rel_p_err = 1.247e-15`, `max_abs_diff_err = 0.0`)**.
- **`v32_gate_decision = CONDITIONAL_GO`** — ready for Phase 2 with mandatory caveats:
  1. Do **not** claim proven cyclic tripod CPG until raw `[n_bins, B]` traces show periodic Tripod A↔B switching, autocorrelation peaks, and dwell-time stats beyond connectome-biased flickering.
  2. Do **not** treat Dark `EPG` (`R_late ≤ 0.096`, `0/32`, `NoCue` pseudoreplication `sd = 0.0`) or `ON` `T4a/T4b` (`0.00 Hz`, `Bright_CW pop = 11.25–11.38 Hz`) as working V3.2 dependencies.
  3. Keep `delta_g_sfa = 0.0` (or validated gentle `0.02–0.15`) in V3.2; do **not** carry forward `delta_g_sfa ≥ 0.8` or `g_ih_max ≥ 1.5`.
  4. Use `2comp_sym` with `g_gap_rect = 3.0` (`0.70 ms`, closest to in vivo `~0.8 ms`) or disclose that `rect = 5.0–8.0` (`0.30–0.50 ms`) is faster than in vivo; keep `DLMn_ab` inversion (`LS = 0.68–0.75`) and `TTMn_vs_chem` (`p = 0.015–0.022`, `0.087` w/ `ohm=0.5`) disclosed.
  5. **Root-cause catch in `exp_v3_02` Part B:** `Delta7` ran at silent default `graded_gain_hz = 150 Hz` (instead of `500–1000 Hz`), leaving slow `PEN_a → EPG` ~`6.31×` over-excited relative to `Delta7`.
- **Top 3 Recommended Pre-V3.2 Mini-Probes (ALL 3 EXECUTED 2026-12-31):**
  1. **`exp_v3_03b_gentle_sfa_ih_and_tripod_traces` (`1,044.8 s`, strict conjunction `FAIL`, major cyclic breakthrough):** Confirmed Job 56's skepticism on `sfa_0.00_ih_0.0` (`tri_mean = +63.6 Hz`, `8/8 A > B`, only **`0.8` cycles / `1.75 s`**, `dwell CV = 1.38` — mostly a connectome-biased Tripod A lock). Adding **gentle `Slowpoke K_Ca` `SFA = 0.02–0.15`** unlocked **sub-Poisson cyclic Tripod A↔B switching** purely from constant DC `oDN1 + BDN2` drive:
     - `sfa_0.02_ih_0.0`: `ThC = 36.4 Hz`, **`3.4` cycles**, `FFT = 0.578` vs null `0.406` (`p = 8.97e-6`), `pro↔ret = -0.543`, **`L↔R = -0.255`**, `T1↔T3 = +0.012`, `CV = 1.12`.
     - `sfa_0.05_ih_0.0`: `ThC = 31.6 Hz`, **`6.2` cycles (`~3.5 Hz`)**, **`FFT = 0.665` vs null `0.403` (`p = 1.34e-6`)**, `pro↔ret = -0.491`, `L↔R = -0.181`, `T1↔T3 = +0.040`, `CV = 0.97`.
     - `sfa_0.15_ih_0.0`: `ThC = 22.2 Hz`, **`9.0` cycles (`~5.1 Hz`)**, **`FFT = 0.630` vs null `0.406` (`p = 1.31e-5`)**, `pro↔ret = -0.384`, `T1↔T3 = +0.106`, **`CV = 0.69`**.
     - *(Exact conjunction missed only `T1↔T3 > +0.25` and simultaneous `L↔R < -0.25`; lossless `[175, 16]` `raw_thc_counts_10ms` saved for all 8 arms.)*
  2. **`exp_v3_02b_dark_epg_delta7_ei_balance` (`1,750.5 s`, `FAIL` — root cause nailed):** Raising `Delta7` `graded_gain_hz` to `500–1,000 Hz` and dropping `g_tonic_e` to `0.110` lifted `R_late` **`2.7×`** (`0.096 → 0.255`, `pers = 2–3/32`), **but `NoCue` (`n_eff = 32`, `sd = 0.044–0.148`, pseudoreplication eliminated) still beat `Cue`** (`R = 0.331–0.380`, `err = 85.5–112.2°`). **Exact cause:** `Delta7` sits hyperpolarized below `-52.0 mV` (`D7v = -53.4` to `-55.7 mV`), where graded release clips to `0.0`, leaving `EPG/PEN_a` dominated by its structural preferred wedge. Silencing `PEN_b` degraded error further (`100.8° → 112.2°`).
  3. **`exp_v3_02c_and_v3_01b_graded_on_and_escape_power` (`1,678.8 s`, `PARTIAL` — `TTMn_n64 = PASS`, `ON = FAIL`):**
     - **Part B (`exp_v3_01b`, `n_reps = 64`, `g_gap_rect = 3.0` [`~0.70 ms`]):** **`PASS`!** `2comp_rect3_ax0.10` preserved `94%` of `GF` (`1.73` vs `1.84 Hz`), raised **`TTMn` `4.51 → 5.94 Hz` (`+1.43 Hz`, `p = 6.34e-5`)**, and unlocked **`PSI` `0.00 → 0.18 Hz` (`p = 1.88e-4`)**! Monotonic `g_axial_gf` effect (`0.50 → 0.25 → 0.10`: `GF 1.46 → 1.54 → 1.73`, `PSI 0.08 → 0.09 → 0.18`).
     - **Part A (`exp_v3_02c`, 50/50 duty-cycle `ON` grating):** Fixed `Bright_CW` seizure on spiking baseline (`max_pop = 9.43 Hz`, `T5a DSI = +0.778`). Making **`Mi1/Tm3` graded non-spiking** woke up **`T4a/T4b` (`0.00 → 16.37/19.44 Hz`, `g=0.10 → 35.95/40.53 Hz`)**, but shared `1,000 Hz` graded gain drove **`max_pop = 19.64–22.63 Hz` seizure** with un-selective `T4a` (`DSI = -0.086`) / weak `T4b` (`+0.179`).
     - **Part C (`DLMn_ab` inversion map, 0 GPU):** `LC4 → DNp03 → DLMn_ab = +151,100` (`ei = +1.000`, `direct_exc = 13,493` vs `direct_inh = 7,099`), proving the `Loom < Shrink` inversion arises from `3+` hop `IN03B089`/`IN06B066` inhibition or global background optic-lobe drive — not a 1–2 hop `LC4/LPLC2 → IN` shortcut.

### Local Independent Probe Verifier & Mac Job 57 Status
- **`v3/results/v3_probes_local_verify.json` (`all_passed = true`):** `AST` clean (`0` violations, `0` oscillators in `exp_v3_03b`), `3/3` strict RFC-8259 finite JSONs, **`52/52` Welch/exact stats recomputed (`max_rel_p_err = 0.0`)**, exact raw `[175, 16]` trace cycle match (`0.8125`, `6.1875`, `9.0`), **`frozen_diff = ""`** vs `00c48e6`.
- **Mac Job 57 (`audit_v3_job57_probes_mac.json`) deferred:** Mac `:8770` wake daemon timed out during upload (Mac Ethernet IP shifted from `169.254.112.216` to `169.254.50.110`; Hub `:8765` is online at `3.6 ms`). Dispatch Job 57 once Mac `:8770` restarts.

---

## Volume 3 Phase 2 Results (`V3.2` — Zero-Shortcut 3-DoF/Leg Articulated MuJoCo `4.2.0`)

### Hardware & Physics Validation (`v3/engine/mujoco_fly_v3_worker.py`, `job55_rosters.py`, `test_v32_mujoco_body.py`)
- **Zero-shortcut charter enforced:** removed V2.3's `0.18 N·m/rad` passive righting spring, `fwd_thrust`, `yaw_torque`, magic thorax jump impulse, and `groom_hz` flag hack. `d.xfrc_applied[thorax_id]` is **strictly zero** except explicit external slip perturbations. Exact Earth-gravity time-invariant scaling (`S_LEN = 100.0`, `S_TIME = 10.0`, `G_SIM = 9.81 m/s²`, `<compiler angle="radian"/>`).
- **7/7 Mandatory Zero-Shortcut Unit Tests PASS:**
  - `T1` standing: `upright = 1.0`, `roll = 0.000°`, `pitch = 0.004°`, `tot_bw = 1.000`, `6/6` contacts, `z = 1.346 mm`.
  - `T2` `ThC` signs: `T1L +0.725 / -0.999 mm`, `T1R +0.869 / -0.740 mm`.
  - `T3` `CTr` signs: `T1L df_lev = -0.165 / df_dep = +0.096`, `T1R df_lev = -0.165 / df_dep = +0.291`.
  - `T4` `FTi` signs: `T1L +1.643 / -0.984 rad`, `T1R +1.609 / -0.983 rad`.
  - `T5` pure-friction walking (`7.0 Hz` ramped tripod, test only): `dx = +4.474 mm`, `fwd_speed = 9.97 mm/s`, `upright_frac = 1.000`.
  - `T6` `T1L` grooming reach: `t1l_prox_max = 0.704`, `end = 0.638`, `upright = 1.000` (vs V2.3's `0.010`).
  - `T7` `TTMn` `T2`-leg jump takeoff (zero thorax force): `z_peak = 5.123 mm`, `air_ms = 54.0 ms`, `finite = True`.

### Embodied Closed-Loop Experiments (RTX 5070 Ti)

| Experiment | Runtime | Key Honest Results (Zero Shortcuts) |
|---|---|---|
| **`exp_v3_04`** (3-DoF walking + `SFA` + `AN+SA` feedback, `B = 16`, `1,500 ms`) | `534.9 s` | **`ALL_BOUNDED = True`.** Gentle `SFA` **unlocked cycling & doubled upright stability** inside the live body (`intact_sfa_0.00 → 0.05 → 0.15`: `cyc = 1.1 → 2.3 → 5.6` [`p = 8.98e-10`], `up = 0.197 → 0.329 → 0.417` [`4×` vs `open_loop` `0.105`], `roll_pk = 176.5° → 148.6° → 131.5°`). Live `AN+SA` tonic brake confirmed (**`MDN 6.7 → 134.1 Hz, p = 3.20e-10`**, **`DNa02 12.7 → 46.4 Hz, p = 1.17e-11`**; `up = 0.329` vs `an_silenced 0.140` vs `open_loop 0.105`). **Honest kinematic gap:** zero net forward walking (`dx = -0.22` to `-1.12 mm`, `spd = -0.48` to `+0.13 mm/s`), and all flies eventually tipped (`post_roll = 141–169°`) under unbalanced raw MN torques. |
| **`exp_v3_05`** (2-comp `GF` escape + `T1L` dust grooming, `B = 48/16`) | `533.7 s` | **`ESC_BOUNDED = True` (zero outliers: `max = 4.99 mm` vs V2.3's `896.82 mm`!).** **Escape:** `2comp_rect3_ax0.10` drove `TTMn = 3.21`, `PSI = 6.70` (vs `chem_only 2.86 / 5.80`, `p = 0.57 / 0.48`); `an_silenced` disinhibited **`GF 1.29 → 22.54 Hz (p = 2.63e-9)`**, `TTMn 3.21 → 24.64`, `PSI 6.70 → 69.82`. **Honest gap:** `z_peak` stayed flat/inverted (`3.55 / 3.68 / 7.61 mm`, `air = 16/16` across all conds) due to background leg/DLMn drive. **Grooming (`BM_InOm_L`, zero flag hack):** `dust_intact` drove **`aDN = 176.0 Hz` (`p = 1.82e-19` vs `NoDust 0.0`, `p = 1.19e-23` vs `open_loop 59.0`)**, **`prox_mean = 0.132` (`22×` `NoDust 0.006`)**, **`T1L pro/lev = 110.4 / 20.1 Hz`**, **`up = 0.489` (`2.5×` `NoDust 0.196` & `open_loop 0.195`)**. **Honest gap:** `FTi_flex = 0.6 Hz` (low inward flexion), capping `prox_max = 0.205 (sd = 0.018)` below head touch (`0.704` in `T6`). |

### Local Independent V3.2 Verifier (`v3/results/v32_local_verify.json`)
- Verified `AST` hygiene, zero-shortcut `mujoco_fly_v3_worker.py` (`xfrc_applied` strictly zero except external `perturb`), strict RFC-8259 finite JSONs, **`33/33` Welch/exact stats (`max_rel_p_err = 0.0`)**, and **`frozen_diff = []`** vs `00c48e6`.
- Mac `:8770` wake daemon remains offline (Hub `:8765` live at `169.254.50.110`, `4.3 ms`); Job 57/58 independent Mac audits can run once `:8770` restarts.

---

## Volume 3 Phase 2b Results (`V3.2b` — Splayed Bio-T1 Hill-Saturated Body, `CTr_dep_full`, Turrigiano `R_in` & Henneman Readout)

### Root Causes Fixed From `V3.2` (Zero Thorax Shortcuts, Zero Per-Edge Edits)
1. **Missing `CTr_aux` depressors (`job55_rosters.py::load_v32b_embodied_rosters`):** `V3.2` omitted `CTr_sternotrochanter_aux + CTr_tergotrochanter_aux` (`89%` of anti-gravity depressor drive). `CTr_dep_full` restores `252` unique zero-overlap MNs across 36 pools.
2. **Splayed + Bio-Proportioned `T1` + Hill Saturation (`mujoco_fly_v32b_worker.py`, `embodied_fly_v32b.py`):** `SPLAY = 45°`, `T1` bio-proportioned lengths (`fem=(0.105, -0.035)`, `tib=(0.0, -0.079)` vs old `0.073:0.129`), Hill saturation (`K_half = 50 Hz`), and global quiet `sens_gain = 0.05` (eliminating `4.91 Hz` standing sensory flood). **`test_v32b_mujoco_body.py`: 8/8 PASS** (`T1` `roll=0.0°, pitch=0.251°, bw=1.0`; `T4` splayed pull/push exact; `T5` pure-friction walk **`dx = +10.755 mm, 16.96 mm/s, up = 1.000`**; `T6` `T1L` eye touch **`prox_max = 0.983, up = 1.000`** vs `T7` ext `0.328`; `T8` jump `z_peak = 3.808 mm, air = 42.0 ms`).
3. **Connectome Degree Gap (`exc_in`: `FTi_ext = 4,336` [2 MNs] vs `T1L_Ti_flx = 816` [5 MNs], `Acc_ti_flx = 543` [10 MNs], `CTr_lev = 370` [11 MNs] at identical `net_frac = +0.200/+0.202`):** Addressed strictly by **global, label-free biophysical laws**:
   - Unsupervised Turrigiano surface-area `R_in` scaling on `vnc_motor`: `s_i = clip((deg_med / max(deg_i, 50))^alpha, 0.3, 10.0)` (`alpha = 0.85`, `deg_med = 2,573`, vs `alpha = 0.00` raw reference arms).
   - Uniform Henneman recruitment-ordered pool readout (`top2` / `rms` / `mean`) applied identically to all 36 MN pools.
4. **Canonical Command DNs Discovered by Linear 2-Hop Audit (`audit_v32b_dn_and_grooming_map.json` + CPU sensitivity):** Walking `oDN1 (350) + BDN2 (250) + DNg16 (300)`; grooming `BM_InOm_L (50) + DNg12_all (200) + DNg16 (300)` (`DNg12_all` `ThC_pro h2 = +42.9k, CTr_lev +2.9k vs dep -26.7k, Ti_flx_5 +3.3k`; `DNg16` `Ti_flx_5 +3.4k vs FTi_ext -23.3k`).

### Fast Screening Progression (`B = 4`/arm, RTX 5070 Ti)
- **`exp_v3_06` (`423.2 s`, `sg = 0.25–0.35`, `gi = 0.0080`, `alpha = 0.0`):** Tipping completely cured — **17/17 arms `up = 1.000`** (`roll_max = 10.5°–20.1°`); `nodust_ctrl` flooded at `pop = 4.91 Hz` (`dx = -0.65 to +0.32 mm`, `pmax = 0.201–0.224`).
- **`exp_v3_06b` (`303.6 s`):** `sg = 0.05` dropped rest `pop` `4.91 → 1.38 Hz`. `oDN1_BDN2_500_sg0.05` raised `T1L Ti_flex_5` `0.1 → 14.4 Hz` (`dx = +0.66, up = 1.00`). Relaxed `gi = 0.0055` hit `dx = +1.61 mm` (`up = 0.47`) vs `BM_InOm_L -5.00 mm`. `alpha = 0.50` kept **6/6 `up = 1.000`** (`oDN1_BDN2 dx +0.09 → +0.60 mm`, `BM_InOm_L pmax = 0.247`).
- **`exp_v3_06c` (`310.2 s`, `sg = 0.05, gi = 0.0062–0.0065`):** `alpha = 0.50` beat `alpha = 0.00` on every paired walking arm (`up = 1.00`): `oDN1_BDN2_DNg16` **`+0.43 → +1.07 mm`** (`+2.56 mm` vs `nodrive = -1.49`). `BM_50_DNg16_a05` reached `pmax = 0.327` (`up = 0.67`, `pop = 3.52`).
- **`exp_v3_06d` (`317.6 s`):** Henneman `rms`/`top2` + `alpha = 0.85` + `DNg12_all` broke both ceilings: raw `a0_rms` **`dx = +1.90 mm, up = 0.97`** (`3.2×` `mean +0.60`), `a85_top2` **`dx = +1.55 mm, up = 1.00, cyc = 5.6`** (`+4.05 mm` vs `nodrive -2.50`), `BM_50_DNg12_all_DNg16_top2` **`pmax = 0.532`** (`up = 0.39`, `pop = 3.64`).

### Full `B = 16` Confirmation (`exp_v3_07_v32b_confirmed_walk_and_groom.json`, `790.8 s`, `ALL_BOUNDED = True`)

| Part / Arm | `dx (mm)` | `up` | `rmax` | `cyc` | `pmax` | `aDN (Hz)` | `pop (Hz)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **WK `walk_intact_best`** (`α=0.85, top2, sfa=0.10`) | **`+1.20 ± 1.37`** | **`0.980`** | `37.9°` | **`7.8`** | `0.395` | `0.0` | `3.96` |
| WK `walk_proprio_open_loop` | `+0.97 ± 1.54` | `0.996` | `36.3°` | `7.9` | `0.410` | `0.0` | `3.99` |
| WK `walk_no_dn_standing_ctrl` | `-3.41 ± 1.33` | `0.505` | `132.5°` | `2.6` | `0.160` | `0.0` | `10.32` |
| WK `walk_sfa_0.00_ctrl` | `+2.52 ± 0.72` | `0.260` | `180.0°` | `0.2` | `0.413` | `0.0` | `4.46` |
| WK `walk_an_plus_sa_silenced` | `-0.60 ± 3.37` | `0.691` | `112.4°` | `4.9` | `0.556` | `0.0` | `11.97` |
| WK `walk_raw_a0_rms_ctrl` (`α=0.00, rms, gi=0.0065`) | `+1.23 ± 0.97` | `0.882` | `62.2°` | `4.2` | `0.135` | `0.0` | `3.18` |
| WK `walk_raw_a0_mean_ctrl` (`α=0.00, mean, gi=0.0065`) | `+0.90 ± 0.51` | `1.000` | `16.5°` | `2.4` | `0.079` | `0.0` | `3.18` |
| **GR `groom_intact_best`** (`α=0.85, top2, sfa=0.00`) | `+1.70 ± 1.75` | `0.519` | `179.6°` | `0.8` | **`0.519 ± 0.032`** | `192.1` | `4.76` |
| GR `groom_nodust_ctrl` | `-2.52 ± 2.43` | `0.426` | `151.5°` | `0.0` | `0.123 ± 0.057` | `0.0` | `9.74` |
| GR `groom_proprio_open_loop` | `+1.09 ± 2.22` | `0.356` | `179.8°` | `0.2` | `0.511 ± 0.044` | `189.4` | `4.79` |
| GR `groom_an_plus_sa_silenced` | `+1.62 ± 1.74` | `0.363` | `153.5°` | `1.1` | **`0.619 ± 0.093`** | `144.9` | `4.47` |
| GR `groom_raw_a0_top2_ctrl` (`α=0.00, top2, gi=0.0065`) | `+1.32 ± 1.42` | `0.345` | `170.5°` | `2.6` | `0.388 ± 0.021` | `187.1` | `3.51` |

- **Key Exact Causal Stats (`n = 16`, Welch's `t`):**
  - Walking vs no-DN: **`dx +4.61 mm (p = 9.49e-11, d = +3.43)`**, **`path_fwd +4.02 mm (p = 5.30e-8)`**, **`cyc +5.25 (p = 1.57e-11, d = +3.83)`**.
  - `Slowpoke K_Ca SFA = 0.10` essential for cycling & stability: **`cyc 7.84 vs 0.19 (p = 3.04e-15, d = +8.78)`**, `up 0.980 vs 0.260` (note: `sfa=0.00` slid `+2.52 mm` inverted on its back, `p = 2.40e-3`).
  - `AN+SA` feedback essential for stability & damping: `up 0.980 vs 0.691 (p = 0.0126)`, `dx +1.20 vs -0.60 (p = 0.0608)`, `pop 3.96 vs 11.97 Hz`.
  - `α = 0.85 + top2` vs raw `a0_rms`: **`cyc 7.84 vs 4.16 (p = 9.35e-8, d = +2.55)`**; even raw `α = 0.00` genuinely walked forward (`+0.90 to +1.23 mm`, `up = 0.88–1.00`).
  - Grooming vs `nodust_ctrl`: **`pmax 0.519 vs 0.123 (p = 3.67e-18, d = +8.57)`**, **`pmean 0.400 vs 0.005 (p = 1.20e-22)`**, **`aDN 192.1 vs 0.0 (p = 2.01e-24)`**; `α = 0.85` vs raw `α = 0.00`: **`pmax 0.519 vs 0.388 (p = 2.04e-13, d = +4.84)`**.
  - Surprising real finding: silencing `AN+SA` during grooming disinhibited `T1L FTi_flex (26 → 95 Hz)` and suppressed `FTi_ext (92 → 42 Hz)`, raising **`pmax 0.519 → 0.619 (p = 7.26e-4)`** while lowering uprightness (`0.519 → 0.363`).
- **Honest Ceilings (Before V3.3 `v8.0` Web Tab):**
  - Forward walking speed is modest (`+1.20 mm / 1.5 s ≈ 0.8 mm/s` vs kinematic ceiling `16.96 mm/s`).
  - Peripheral `proprio_open_loop` matched intact at quiet `sens_gain = 0.05` (`walk p = 0.653`, `groom p = 0.571`) — `AN+SA` dominates feedback over leg proprioceptors.
  - Bilateral `DNg12_all` lifts both forelegs simultaneously, capping grooming `up = 0.519` (vs `1.000` in single-leg `T6`).
  - Compact `10 ms` full 18-DoF articulated traces (`com`, `rpy`, `jpos[18]`, `tars_bw[6]`, `t1l_prox`, `mn36[36]`) saved in `exp_v3_07_v32b_confirmed_walk_and_groom.json` for honest V3.3 (`v8.0`) live playback.

---

## Volume 3 Phase 2b Follow-Up — Upright `T1L` Eye Grooming (`exp_v3_08` & `exp_v3_08b`, Target `up >= 0.85`)
- **Diagnosis of `exp_v3_07` tipping (`up = 0.519`):** `alpha = 0.85` + `gi = 0.0062` + `sfa = 0.00` over-excited `T3L/T3R CTr_lev` (`149/101` vs `dep 45/75`), lifting both hind legs by `t = 100 ms`, while bilateral `DNg12_all (21 L + 21 R)` + bilateral `DNg16 (1 L + 1 R)` lifted both forelegs together (`T1L lev = 333`, `T1R lev = 256`).
- **Fast screen (`exp_v3_08_upright_grooming_screen.json`, `264.0 s`, `B = 4`/arm, 3 packed batches):** Almost every unilateral/gentler-`gi` arm cleared `up >= 0.85`. Winner: **`DNg12_all_L (200) + BM_InOm_L (50) + DNg16_L (300)`** at `alpha = 0.60 [0.4, 5.0]`, `gi = 0.0075`, `sfa = 0.00`, `sens_gain = 0.05`, `top2` readout (`up = 1.000`, `rmax = 17.0°`, `pmax = 0.541`, `pmean = 0.398`, `pop = 1.93 Hz`; `nodust up = 1.000, pmax = 0.105, pmean = 0.006`).
- **Confirmed `B = 16` (`exp_v3_08b_confirmed_upright_grooming.json`, `264.9 s`, `ALL_BOUNDED = True`):**

| Arm (`n = 16`, `1,000 ms`, zero shortcuts) | `up` | `rmax` | `pmax` | `pmean` | `aDN (Hz)` | `T1L (pro/ret/lev/dep/flx/ext)` | `pop (Hz)` |
|---|---:|---:|---:|---:|---:|---|---:|
| **`groom_upright_intact_best`** (`α=0.60, top2`) | **`1.000 ± 0.000`** | **`15.5°`** | **`0.516 ± 0.043`** | **`0.378`** | `138.7` | `284/6/243/0/34/55` | `1.91` |
| `groom_upright_nodust_ctrl` | `0.974 ± 0.106` | `38.3°` | `0.083 ± 0.036` | `0.004` | `0.0` | `65/46/17/49/10/31` | `1.88` |
| `groom_upright_proprio_open_loop` | `1.000 ± 0.000` | `14.7°` | `0.533 ± 0.052` | `0.401` | `156.9` | `305/1/259/0/34/60` | `1.92` |
| `groom_upright_an_plus_sa_silenced` | `0.919 ± 0.159` | `64.8°` | `0.419 ± 0.023` | `0.294` | `184.8` | `249/19/163/0/10/42` | `2.37` |
| `groom_upright_raw_a0_ctrl` (`α=0.00, top2`) | `0.994 ± 0.023` | `26.2°` | `0.380 ± 0.018` | `0.282` | `152.6` | `366/6/168/1/26/91` | `1.95` |

- **Exact causal stats (`n = 16`, Welch's `t`):**
  - vs `nodust`: **`pmax +0.433 (p = 1.11e-23, d = +10.87)`**, **`pmean +0.374 (p = 1.41e-13, d = +8.73)`**, **`aDN +138.7 Hz (p = 4.20e-8)`**.
  - vs `AN+SA` silenced: **`pmax +0.097 (p = 5.81e-8, d = +2.80)`** (`T1L lev 243 → 163`, `flx 34 → 10`, `rmax 15.5° → 64.8°`, `up 1.000 → 0.919, p = 0.0591`).
  - vs raw `α = 0.00`: **`pmax +0.136 (p = 2.76e-10, d = +4.09)`** (even raw unscaled `α = 0.00` stayed `up = 0.994 ± 0.023`!).
  - vs `proprio_open_loop`: `pmax -0.017 (p = 0.321)`, `up = 1.000 vs 1.000` (honestly null at quiet `sg = 0.05`).
- **Verification (`v32b_groom_local_verify.json`):** `all_passed = true` (`AST` clean, zero shortcuts, `2/2` RFC-8259 finite JSONs, `11/11` stats `max_rel_p_err = 0.0`, `frozen_diff = []` vs `00c48e6`). Compact `10 ms` 18-DoF traces saved in `exp_v3_08b_confirmed_upright_grooming.json` for V3.3 (`v8.0`).

---

## Volume 3 Retroactive Ceiling Tests (`exp_v3_09` & `exp_v3_10`)

### `exp_v3_09` — Embodied V3.2b 2-Comp `GF` Escape at Quiet `sens_gain = 0.05` (`434.4 s`, `ALL_BOUNDED = True`)
- **Neural selectivity & `2-comp + ShakB` (`up_L = 0.97–1.00`, zero thorax jump impulse):**
  - `2comp_rect3_ax0.10_sg0.05_a60` (`α = 0.60 [0.4, 5.0]`): **`GF = 3.97` (`Loom`) vs `0.00 Hz` (`Cloud`, `p = 2.00e-7`)**, **`LC4` `p = 7.11e-19`**, **`TTMn = 13.75` vs `3.79 Hz` (`p = 8.09e-8`)**, **`PSI = 1.34` vs `0.09` (`p = 4.91e-5`)**, **`z_peak = 2.17` vs `2.00 mm` (`p = 0.0261`)**, `up_L = 0.97`.
  - `2comp_rect3_ax0.10_sg0.05_a0` (`α = 0.00`): `GF = 3.53 vs 0.00`, `TTMn = 12.01 vs 3.39`, `PSI = 1.21` (vs `0.00` in `chem_only`, `p = 1.24e-3`), `air_ms = 19.5` vs `10.1 ms` (`z_peak = 2.16` vs `2.06 mm`), `up_L = 1.00`.
  - `an_silenced`: exploded **`GF = 57.63 Hz` (`p = 4.64e-24`)**, **`TTMn = 75.98 Hz` (`p = 1.21e-25`)**, **`PSI = 41.79 Hz`**, `air_ms = 298.4 ms`, tipping `up_L = 0.45`.
- **Honest physical caveat:** `Cloud_Dim` still lifted off briefly (`14–16/16` flies) and `Shrink_Contract` peaked higher (`z_peak = 2.81` vs `2.16–2.17 mm`, `p = 2.24e-10`) because the shrinking disc opens with a large dark disc (`r = 0.95`) that fires an immediate `t = 0` OFF flash.

### `exp_v3_10` — Whole-CNS Global Turrigiano `R_in` Scaling (`s_i = clip((737.0 / max(deg_i, 50.0))^α, 0.25, 3.0)`, `2,614.9 s`)

| Ceiling | `α = 0.00` Baseline | **`α = 0.35` Whole-CNS** | `α = 0.50` Whole-CNS | Verdict |
|---|---|---|---|---|
| **Part A: Dark `EPG` (`d7_ton = 0.14`)** | `R = 0.324`, `err = 76.7°`, `pers = 3/32`, `NoCue = 0.341`, `D7v = -55.2 mV` | `R = 0.396`, `err = 89.0°`, `pers = 4/32`, `NoCue = 0.384` (`p = 0.734`), `D7v = -54.8 mV`, `pop = 0.00` | `R = 0.280`, `err = 85.8°`, `pers = 0/32`, `NoCue = 0.320`, `D7v = -54.6 mV` | **`FAIL`** (`Delta7` stays `< -52 mV`) |
| **Part B: Closed-Loop `CX PFL3→DNa02` (zero DC sub!)** | `S1 = 92.1°`, `S2 = 87.0° (73.5°)`, `bias = -16.85 Hz`, `0/4` | **`S1 = 59.1° (med 45.0°, 7/16)`, `S2 = 35.1° (med 27.0°, 10/16)`, `bias = +0.92 Hz`**, `s2 vs unif/open p = 2.04e-3`, `vs shuf p = 1.79e-2`, `pop = 0.08`, **`1/4`** | `S1 = 90.0°`, `S2 = 90.0°`, `bias = 0.00` (`DNa02` quenched), `0/4` | **BREAKTHROUGH (`PARTIAL`, `18×` lower bias!)** |
| **Part C: Courtship `vPR6`** | `pIP10 = 76.4`, `dPR1 = 106.6`, **`vPR6 = 0.00`**, `wSteer = 76.1` | `pIP10 = 52.1`, `dPR1 = 74.1`, **`vPR6 = 0.00`**, `wSteer = 34.6` | `pIP10 = 41.9`, `dPR1 = 67.7`, **`vPR6 = 0.00`**, `wSteer = 28.1` | **`FAIL`** (rules out degree starvation; `E/I = 0.63`) |
| **Part D: ON `T4a/T4b` 50/50** | `Mi1 = 2.6`, `T4a/b = 0.0/0.0`, `max_pop = 10.96` | Spiking: `T4a/b = 0.0/0.0`; `graded250`: `T4a/b = 0.2/0.1 (DSI = -0.007/-0.003)`, `HS = 0.0`, `max_pop = 2.97` | Spiking: `T4a/b = 0.0/0.0`, `max_pop = 12.16` | **`FAIL`** (no seizure at `250`, too weak to drive `T4/HS`) |

- **Biggest scientific surprise:** Whole-CNS `R_in` scaling at `α = 0.35` cut `DNa02 (R - L)` zero-DC bias **`18×`** (`-16.85 → +0.92 Hz`) and dropped post-swap `180°` error from `87.0° → 35.1° (med = 27.0°, 10/16 < 45°)` — the first genuine zero-DC-subtraction `MaleCNS COBA` `0° → 180°` goal tracking — while honestly falsifying degree starvation as the cause of `vPR6 = 0.00 Hz`, Dark `EPG`, and spiking `T4a/T4b`.
- **Verification (`v3_09_10_local_verify.json`):** `all_passed = true` (`92/92` stats recomputed, `max_rel_p_err = 0.0`, `frozen_diff = []` vs `00c48e6`).

---

## Volume 3 Targeted `CX PFL3 → DNa02` Sweep & V3.3 (`v8.0`) Live 3D Embodied Tab

### `exp_v3_11` — Whole-CNS `R_in` × `gi` Bracket on Zero-DC `CX PFL3 → DNa02` (`2,661.8 s`, `B = 64 × 30,000` steps)
- Law: `s_i = clip((737.0 / max(deg_i, 50.0))^α, 0.25, 3.0)` across all `164,587` neurons (`k_turn = 15.0 deg/s/Hz`, zero DC subtraction, zero clamping).

| Label (`α, g_i`) | Runtime | `Raw S1` (`0°`) | `Raw S2` (`180°`) | `L / R (Hz)` | `bias (Hz)` | `\|D2\|` | `UNIF S1/S2` | `SHUF S1/S2` | `OPEN S1/S2` | Verdict |
|---|---:|---|---|---|---|---:|---|---|---|---:|
| **`a25_gi74`** (`0.25, 0.0074`) | `433.5 s` | **`21.94° ± 15.44°`** (`13/16`) | **`29.44° ± 20.21°`** (`11/16`) | `2.19 / 3.71` | `+1.52` | `5.60` | `128.1 / 48.2` | `86.4 / 23.2` | `90.0 / 90.0` | **`PARTIAL (3/4)`** |
| **`a25_gi68`** (`0.25, 0.0068`) | `409.9 s` | **`19.88° ± 17.86°`** (`14/16`) | **`26.81° ± 29.48°`** (`13/16`) | **`3.98 / 4.33`** | **`+0.35`** | **`7.06`** | `133.3 / 59.2` | `77.2 / 28.3` | `90.0 / 90.0` | **`PARTIAL (3/4)`** |
| `a35_gi74` (`0.35, 0.0074`) | `421.3 s` | `58.12° ± 55.78°` (`8/16`) | `27.38° ± 26.65°` (`10/16`) | `1.27 / 1.73` | `+0.46` | `2.96` | `90.0 / 90.0` | `90.0 / 58.1` | `90.0 / 90.0` | `FAIL (1/4)` |
| `a35_gi68` (`0.35, 0.0068`) | `505.9 s` | `48.19° ± 42.06°` (`8/16`) | `27.56° ± 18.98°` (`11/16`) | `1.23 / 2.65` | `+1.42` | `3.79` | `90.0 / 90.0` | `90.8 / 37.9` | `90.0 / 90.0` | `FAIL (1/4)` |
| `a15_gi74` (`0.15, 0.0074`) | `437.7 s` | `80.62° ± 24.07°` (`1/16`) | `79.12° ± 23.72°` (`1/16`) | `31.48 / 8.15` | `-23.33` | `27.75` | `120.4 / 63.4` | `108.8 / 47.4` | `90.0 / 90.0` | `FAIL (0/4)` |
| `a15_gi68` (`0.15, 0.0068`) | `439.0 s` | `81.00° ± 19.84°` (`1/16`) | `88.12° ± 24.66°` (`1/16`) | `46.94 / 15.77` | `-31.17` | `35.50` | `87.0 / 91.9` | `105.6 / 92.8` | `90.0 / 90.0` | `FAIL (0/4)` |

- **Exact `a25_gi68` stats (`n = 16`, Welch's `t`):**
  - `S1`: vs `UNIF p = 1.964e-8`, vs `SHUF p = 8.319e-7`, vs `OPEN p = 1.796e-4` (**beats all 3 controls**).
  - `S2`: vs `OPEN p = 6.697e-4`, vs `UNIF p = 5.477e-2`, vs `SHUF p = 8.776e-1` (**missed only `s2_beats_all3`**).
  - **Honest interpretation:** Sharp inverted-U in `α` — `α = 0.15` floods left-biased (`-23` to `-31 Hz`), `α = 0.35` over-damps `DNa02` (`1–2 Hz`), and **`α = 0.25, g_i = 0.0068` cuts zero-DC bias `48×` (`-16.85 → +0.35 Hz`)**, locks `0°` (`19.9°`), bursts `+11.25 Hz` immediately on the `180°` swap, and re-locks `22.5°` by `3,000 ms`. `s2_beats_all3` missed because `FC2_UNIFORM` (`133.3°` error from `0°`) and `FC2_SHUF` (`77.2°`) drifted opposite `0°` during `S1` and therefore inherited a free head-start toward `180°` when the goal flipped.
- **Verification (`v3_11_local_verify.json`):** `all_passed = true` (`AST` clean, `2/2` strict RFC-8259 JSONs, **`36/36` stats `max_rel_p_err = 0.0`**, **`frozen_science_diff = []`** vs `00c48e6`).

### V3.3 (`v8.0`) — Live 3D Embodied Web Observatory (`demo/web/embodied.html`)
- Additive 4th tab wired to `demo/web/public/assets/v3_embodied_traces_v8.json` (`357,136 B`, `cx_available = True`, zero regressions to frozen `v5.0`/`v6.0`/`v7.0` tabs).
- Realistic `NeuroMechFly v2` micro-CT PBR rig adapted with male melanized `A5–A6` abdomen, clearcoat red eyes, iridescent wings, and closed-form 2-bone analytical IK tracking exact MuJoCo V3.2b tarsus world targets (`1:1` capsule toggle preserved; async GLB loading flash eliminated).
- **Disclosed caveats on-page:** modest walk speed (`~0.8 mm/s` vs `16.96 mm/s` kinematic ceiling), `pmax = 0.516` vs `0.983` `T6` reach, `proprio_open_loop` null at `sg = 0.05`, `Shrink_Contract` `t = 0` OFF flash in escape, `a25_gi68` `PARTIAL (3/4)` (`s2_beats_all3` missed due to `S1` drift head-start in `UNIF`/`SHUF`), and slightly lower PBR `lf` elbow pose during grooming.

---

## Volume 3 Physics Deepening Suite (`V3.2c` — `exp_v3_12`, `exp_v3_13`, `exp_v3_14` + Live 3D Spike Flares)

### `exp_v3_12` — Zero-Loophole Counterbalanced 4-Goal `CX PFL3 → DNa02` Swap (`875.1 s`, `B = 64`)
- Design: 4 cardinal swaps (`0↔180`, `90↔270`) × 4 cardinal starts (`0°, 90°, 180°, 270°`) = `16` trials/arm (every static bias has exact mathematical expected error `90.0°` on **both** `S1` and `S2`).

| Arm (`α, g_i`) | Runtime | `Raw S1` | `Raw S2` | `UNIF S1/S2` | `SHUF S1/S2` | `OPEN S1/S2` | `bias (Hz)` | Verdict |
|---|---:|---|---|---|---|---|---:|---|
| **`a25_gi68_cb`** (`0.25, 0.0068`) | `437.8 s` | **`24.19° ± 19.94°`** (`12/16`) | **`22.31° ± 15.84°`** (`14/16`) | `83.6 / 82.5` | `58.5 / 50.4` | `90.0 / 90.0` | **`+1.81`** | **`PARTIAL (2/4)`** |
| `a00_gi68_cb` (`0.00, 0.0068`) | `418.3 s` | `96.94° ± 21.15°` (`0/16`) | `108.56° ± 24.45°` (`1/16`) | `91.5 / 91.1` | `94.7 / 100.1` | `90.0 / 90.0` | `-57.29` | `FAIL (0/4)` |

- **Per-goal mean error (`a25_gi68_cb`):** **`S1`** `0°: 29.25°, 90°: 11.25°, 180°: 42.0°, 270°: 14.25°`; **`S2`** `0°: 21.0°, 90°: 27.0°, 180°: 26.25°, 270°: 15.0°` — **all 4 cardinal goals locked `< 45°` before AND `< 27°` after the flip!**
- **Exact Welch stats (`a25_gi68_cb`, `n = 16`):** `S1` vs `UNIF p = 1.300e-4 (d = -1.66)`, vs `SHUF p = 4.418e-3 (d = -1.12)`, vs `OPEN p = 1.247e-3 (d = -1.36)`; `S2` vs `UNIF p = 6.562e-4 (d = -1.46)`, vs `SHUF p = 1.007e-2 (d = -1.00)`, vs `OPEN p = 9.434e-4 (d = -1.42)`. Bias collapsed **`31.7×`** vs unscaled `a00_gi68_cb`. Missed strict `4/4` solely on `p < 0.001` simultaneously across all 3 controls.

### `exp_v3_13` — Pre-Adapted `2-Comp GF` Escape (`250 ms` adapt + Cooperative `Hill n=2` `TTMn`, `638.6 s`, `ALL_BOUNDED = True`)
- Engine: `mujoco_fly_v32c_worker.py` (`tau_j = 14 ms`, `j_drive = act_tt^2`, `cd > 0.65`, zero single-spike step; `test_v32c_escape_muscle.py` `3/3 PASS`: rest `1.410 mm / 0 ms`, single `2 ms/500 Hz` spike `1.418 mm / 0 ms`, `150 Hz/30 ms` burst `2.480 mm / 24 ms`).

| Arm | `z_peak L/C/S (mm)` | `air L/C/S` | `GF L/C/S (Hz)` | `TTMn L/C/S (Hz)` | `PSI (L)` | `up_L` |
|---|---|---|---|---|---:|---:|
| `chem_only_a0` | `1.751 / 1.747 / 1.796` | `0/0/0` | `2.15 / 0.04 / 0.70` | `7.42 / 3.79 / 7.19` | `0.00` | `1.00` |
| **`2comp_rect3_ax0.10_a0`** | **`1.826 / 1.729 / 1.817`** | `0/0/0` | **`3.87 / 0.00 / 0.70`** | **`13.32 / 3.12 / 9.10`** | **`1.72`** | **`1.00`** |
| `2comp_rect3_ax0.10_a60` | `1.654 / 1.633 / 1.654` | `0/0/0` | `3.32 / 0.04 / 0.98` | `11.05 / 4.30 / 7.77` | `1.37` | `1.00` |
| `2comp_rect3_ax0.10_an_sil_a0` | `1.787 / 1.760 / 1.048` | `16/5/16` (`268.2 ms`) | `50.66 / 2.38 / 39.73` | `66.88 / 5.04 / 63.36` | `37.03` | `0.48` |

- Eliminated `Shrink`'s `2.81 mm` OFF-flash jump and all 48 false micro-hops (`Cloud_Dim 16/16 → 0/16`). `2comp_rect3_ax0.10_a0` selectivity: `GF` `Loom > Cloud p = 8.532e-10 (d = +4.77)`, `Loom > Shrink p = 1.113e-9 (d = +3.31)`; `TTMn` `Loom > Cloud p = 1.793e-7`, `> chem_only p = 8.845e-4` (`10 ms` peak `56.25 Hz`); `PSI` `1.72 vs 0.00 chem_only p = 7.695e-6`; `z_peak` `Loom > Cloud p = 1.277e-3`. Honest trade-off: `13.3 Hz` `TTMn` under smooth `14 ms` `Hill n=2` integration yields a crouch-push (`1.83 mm`, `air = 0/16`) rather than airborne liftoff.

### `exp_v3_14` — Canonical Forward-Walking DNs incl. `DNb08` on Unmodified V3.2b Body (`753.7 s`, `BEATS_V307 = False`)
- **Part A (`B = 4` screen, `1,000 ms`):** `DNg100` fastest raw (`+1.79 mm, +1.67 mm/s, up = 0.871`); `DNg52_gi68` cleanest (`+1.45 mm, +1.31 mm/s, up = 1.000, rmax = 18.4°`); `DNg52` (`+1.22 mm, +1.37 mm/s, up = 1.000`); `DNbe003` (`+1.05 mm, up = 1.000`); `DNb08` (`+1.01 mm, up = 0.816`); `DNg97` (`+1.29 mm, up = 0.778`); `DNp09` (`+0.43 mm, up = 1.000`); `DNg100+DNb08` (`+0.07 mm, up = 1.000`).
- **Part B (`B = 16` confirm, `oDN1+BDN2+DNg52`, `gi = 0.0062`, `1,500 ms`):** `walk_canon_intact` **`dx = +0.72 mm, spd = +0.43 mm/s, up = 0.948, cyc = 7.8`** (beats `no_dn -2.24 mm p = 3.424e-3`, `path_fwd p = 3.027e-5`, `sfa0 cyc 0.3 p = 4.666e-16`, `an_sil up 0.334 p = 2.086e-10`; raw `a0_rms`: `+1.14 mm, up = 0.948, rmax = 33.8°`, `p = 0.450` vs intact). Did **not** beat `exp_v3_07` (`+1.20 mm, up = 0.980`), confirming that swapping DNs alone does not break the `~1 mm/s` zero-CPG ceiling (intraleg phase coupling / `gi = 0.0068` under audit in **Mac Job 59**).
- **Web Visualization Upgrade (`malecns.html`, `coba.html`, `embodied.html`):** Pure-visual upgrade (zero engine/data changes) adding `OrbitControls`, radial glow sprite textures, 1,200-spike additive flare layer driven by real `m.spikes`, 4 real-rate-driven 3D signal-flow arcs + traveling pulse beads (`0 Hz` = hidden), corner region labels, `spikes/tick` HUD, idle hints, and inline 4-series CX chart legend (`Raw`, `UNIF`, `SHUF`, `OPEN`). `v3_embodied_traces_v8.json` updated with `exp_v3_12` (`a25_gi68_cb`).
- **Verification (`v32c_local_verify.json`):** `all_passed = true` (`AST` clean, `zero` shortcuts, `4/4` strict RFC-8259 JSONs, all Welch stats `max_rel_p_err = 0.0`, `frozen_science_diff = []` vs `00c48e6`).


---

## Volume 3 Mechanistic Audits & Adapting Reflex Walking (`Job 59`, `exp_v3_15`, `Audit 60`, `Audit 61`, `Audit 58 Local`)

### Mac Job 59 — Intraleg Phase Audit & `vPR6` Blueprint (`audit_v3_job59_walk_phase_and_vpr6_mac.json`, `11.77 s`, `6/6` checks PASS)
- **DN Alias Catch:** `oDN1` IS `DNg97` (`13805 L, 230783 R`) and `BDN2` IS `DNg100` (`10045 L, 10056 R`).
- **Walking Phase-Coupling Ceiling:** Shared 1-hop excitatory premotor cosine overlap is high for stance (`0.191`) and swing (`0.190`), **but cross-phase overlap (`0.164`) is nearly as high**, causing co-activation under constant DC drive. Leg campaniform sensilla (`CS_leg`) are sparse in `MaleCNS v1.0` (`12` `SNpp53` neurons total vs `135` wing CS and `403` leg `CO`).
- **Sensory Gain Unlock:** Old `sens_gain = 0.35` flooded standing posture via `1,665` continuously driven tactile bristles (`6.34×` 2-hop gain), whereas `sens_gain = 0.05` muted `HP_leg` (`78n`, `2.69×` 1-hop MN drive) and `CO` (`403n`, `2.04×` 1-hop MN drive) to `0.004–0.03%` of MN input.
- **`vPR6 = 0.00 Hz` Analytical Proof:** Pooled `vPR6` (`8n`) receives `E = 5,253, I = 8,199` (`E/I = 0.6407`, excl. `915` self-syn `0.5291`), giving asymptotic `V_inf = -49.14 mV < -45 mV` under `V3 COBA` (`g_e = 0.0053, g_i = 0.0080`).

### `exp_v3_15` — Adapting Phasic-Tactile + `HP`/`CO` Reflex Walking (`611.5 s`, `BEATS_V307 = False`, `BEATS_OL = False`, `ALL_BOUNDED = True`)
- Rapidly-adapting phasic tactile bristles (`|dF/dt|`, `0 Hz` static) eliminated the standing flood even at `14×` higher gain (`DNg52_gi68_rg0.70_nodn`: `up = 1.000, rmax = 13.5°, pop = 0.61 Hz`).
- **`Part A` (`B = 4` screen):** `DNg52_gi68_rg0.35` (`+1.09 mm, +1.08 mm/s, up = 0.981`) beat `rg0.70` (`+1.99 mm, up = 0.685`); **`DNg16_gi62_rg0.35/0.70/1.00` surged to `+2.80 / +4.37 / +4.10 mm` while tipping (`up = 0.08–0.20` at `gi = 0.0062` — warrants `gi = 0.0070–0.0075` follow-up)**.
- **`Part B` (`B = 16` confirm, `DNg52_gi68_rg0.35`, `1,500 ms`):**
  - `walk_reflex_intact`: **`dx = +1.17 ± 1.41 mm, spd = +0.90 ± 0.74 mm/s, up = 0.933, rmax = 45.4°, cyc = 7.6, pop = 2.75`**
  - `walk_reflex_open_loop`: `dx = +1.00 ± 0.73 mm, spd = +0.69 mm/s, up = 1.000, rmax = 21.0°, cyc = 6.6, pop = 2.45`
  - `walk_reflex_no_dn_ctrl`: `dx = +0.20 ± 0.80 mm, spd = +0.03 mm/s, up = 0.976, rmax = 11.2°, cyc = 0.2, pop = 0.29` (cleanest resting standing control across Volumes 1–3)
  - `walk_reflex_sfa0_ctrl`: `dx = +2.42 mm, up = 0.564, cyc = 1.6`
  - `walk_reflex_an_sil`: **`dx = -0.32 ± 2.35 mm, spd = -1.03 ± 1.15 mm/s, up = 0.947, pop = 5.88`**
  - `walk_reflex_raw_a0_ctrl`: `dx = +1.45 ± 2.42 mm, up = 0.563, cyc = 7.9`
- **Key stats (`n = 16`, Welch's `t`):** `intact vs open_loop`: `cyc p = 0.0381 (d = +0.77)`, `dx p = 0.6750`, `path_fwd p = 0.3430`; `vs no_dn dx p = 0.0243`; `vs sfa0 cyc p < 1e-16`; **supplementary `Audit 58` `intact vs an_sil`: `dx p = 0.0387 (d = +0.77)`, `speed p = 6.346e-6 (d = +2.00)`** — silencing `AN+SA` reverses forward walking into backward walking! Did not overwrite `v3_embodied_traces_v8.json` because `BEATS_V307 = False` (`+1.17` vs `+1.20 mm`).

### Audit 60 (Local CPU, `19.12 s`) — Three-Ceilings `COBA V_inf` & `Glu` Sign Autopsy (`audit_v3_60_three_ceilings_vinf.json`)
1. **Wall 1 (`Dark EPG Ring`):** `EPG` (`E/I = 0.357, V_inf_hi = -56.61 mV`, needs `r_E/r_I ≥ 2.35×`) and `R_ring_ER` (`E/I = 0.265, V_inf_hi = -59.55 mV`, needs `r_E/r_I ≥ 3.17×`) are heavily crushed by GABAergic `ER4m` (`21,202`, 10.9%) + `ER2_c` (`14,590`, 7.5%) + `ER4d` (`12,335`, 6.4%). `Delta7` (`E/I = 0.840, V_inf_hi = -44.97 mV`) gets **53.4% (`26,539` syn) self-inhibition (`Glu = -1.0`)** vs `40.0%` (`19,896`) `EPG` excitation. `PEN_a` (`1.504, -35.07 mV`) and `PEN_b` (`1.335, -37.14 mV`) are excitatory-dominated.
2. **Wall 2 (`ON T4a/T4b` vs `OFF T5a/T5b`):** `T4a/T4b` themselves are NOT chronically inhibited (`E/I = 1.148 / 1.125, V_inf_hi = -39.75 / -40.10 mV`, vs `T5a/T5b` `1.701 / 1.844, -32.91 / -31.51 mV`). The true upstream choke point is **`Mi1`** (`27.8%` of `T4a` input, `115,153` syn): **`E/I = 0.432, V_inf_hi = -54.42 mV`**, dominated by `L1` (`Glu, 142,185, 20.8%`) + `Pm2b` (`GABA, 64,508, 9.4%`) + `Mi13` (`Glu, 38,775, 5.7%`), vs `T5a`'s pure-ACh `Tm2+Tm9+Tm1+Tm4` (`50.8%`).
3. **Wall 3 (`Courtship vPR6`, `8n`):** Baseline `incl_self` reproduces `E/I = 0.6407, V_inf_hi = -49.14 mV, P1 2-hop = -83,373` (`excl_self = 0.5291, -51.83 mV`). Just **2 glutamatergic neurons (`DNp36`) inject `-94,052` 2-hop negative weight from `P1 → vPR6`**, drowning `pIP10` (`+11,205`) + `pMP2` (`+615`) by `8×`! Flipping `DNp36 Glu → +1` swings `P1 2-hop` from **`-83,373 → +104,731`**; flipping `vMS11 + DNp36 Glu → +1` lifts `V_inf_hi` to **`-44.93 mV`** (excl. self `-47.45 mV`); silencing top 4 GABA INs (`IN05B037, IN06B059, IN05B057, IN00A032`) gives `-44.52 mV` (`-39.19 mV` combined with `vMS11 + DNp36`).

### Audit 61 (Local CPU, `7.06 s`) — Directional `CO`/`HP_leg` Subtypes & Volume 1+3 MB Unification Map (`audit_v3_61_directional_proprio_and_unification.json`)
- **Part A (Directional Proprioceptor Subtypes — why `exp_v3_15` `abs()` `CO` cancelled out!):** `CO` (`403n`) and `HP_leg` (`78n`) `SNpp*` subtypes have **exact `+1.0 / -1.0` anatomical stance/swing & flex/ext polarity**:
  - Pure stance/flex (`SI = +1.0 / +1.0`): `SNpp39` (`39n`), `SNpp51` (`30n`), `SNpp42` (`20n`).
  - Pure swing/ext (`SI = -1.0 / -0.86 to -1.0`): `SNpp50` (`61n`), `SNpp47` (`40n`), `SNpp41` (`21n`).
  - Pure pro/flex-swing (`stance = -1.0`): `SNpp60` (`41n`), `SNpp40` (`30n`).
  - `HP_leg`: `SNpp52` (`26n`) is pure `ret = -1.0, stance = +1.0`; `SNpp45` (`52n`) is `flex_vs_ext = -1.0`.
  - **Asymmetry catch:** `T1R` carries only `18` `CO` neurons (`d2 = 32,787`) vs `T1L = 45` (`d2 = 311,702`, `9.5×` L/R gap), whereas `T2` (`76/79`) and `T3` (`89/96`) are symmetric and balanced stance/swing (`T2: 28/47, 24/53`; `T3: 45/36, 44/47`).
- **Part B (Volume 1+3 MB Unification Map, `zero_overlap_core_mb = True`):**
  - Exact MaleCNS v1.0 rosters: `KC_gamma = 1,557`, `KC_ab = 1,810`, `KC_apbp = 695`, `MBON_approach = 49`, `MBON_avoid = 46`, `MBON_other = 2`, `DAN_PAM = 316`, `DAN_PPL1 = 16`, `APL = 2`, `DPM = 2`, `LB3bc = 34`, `LB1ad = 16`, `LH = 2,028`.
  - Fast `NT_HYGIENE` links: `APL ↔ KC` (`g: -90,460 / +90,164; ab: -60,737 / +78,603; apbp: -44,981 / +41,569`), `KC → MBON` (`g: 220,795; ab: 129,011; apbp: 113,831`). Raw unsigned modulatory counts (muted by `NT_HYGIENE`): `DPM→KC = 32,795`, `PAM→KC = 173,789`, `PPL1→KC = 49,256` (`LB3bc→PAM = 0, LB1ad→PPL1 = 0` at 1-hop; projects via SEZ INs).
  - **Signed multi-hop polarity onto Volume 3 DNs/MNs:** `MBON_approach` vs `MBON_avoid` already pull oppositely on forward walking `DNg52` (`+10,852 / +3.96M` vs `-4,667 / -14.38M`), backward retreat `MDN` (`-237.1M` vs `+196.6M` 3-hop), and feeding `MN9` (`+785,904` vs `-582,968` 3-hop)!

### Audit 58 (Local PC Red-Team — `audit_v3_58_full_v3_local_redteam.json`)
- **Provenance disclosure:** `auditor_mode = "local_redteam_pc"`, `independent_cross_machine = false` (executed locally on PC after Mac `:8770` LAN bridge timed out; identical deterministic checks).
- **`all_passed = true`:** `AST` clean `16/16` (both `v32b` & `v32c` workers strictly zero `xfrc_applied` except external `perturb`), `13/13` strict RFC-8259 finite JSONs, **`180/180` Welch/exact stats recomputed across `exp_v3_07, 08b, 09, 11, 12, 13, 14, 15` (`global_max_rel_p_err = 0.0`)**, `frozen_science_diff = []` vs `00c48e6`, `web_js_hygiene = []`.
- **Honest `v8.0` Web Gate Table:** `GO` = `groom_upright_v308b_T1L`; `CONDITIONAL_GO` = `walk_v307_oDN1_BDN2_DNg16`, `walk_v315_adapting_reflex_DNg52`, `escape_v313_preadapted_2comp_GF`, `cx_swap_v312_counterbalanced_a25_gi68`; `NO_GO` = `courtship_vpr6`, `dark_epg`, `on_t4`.


---

## Volume 3 Close-Out — Smart Matrix, Directional `SNpp` Walking (`exp_v3_16`), `vPR6` Wake Test (`exp_v3_17`) & `v8.0` Release

### Smart Pattern-Discovery Matrix (`v3_smart_capability_matrix.json`, local CPU, `7.89 s`, `M = 58` modules, `471` bilateral DNs)
- **Empirical `GO/COND` vs `FAIL` separator:** **`V_inf_hi_gi0080_mv` / `E/I`** separates working from failing circuits at **`AUROC = 0.767, Mann-Whitney p = 0.0130`** (`median GO = -35.52 mV, E/I = 1.466` vs `median FAIL = -43.99 mV, E/I = 0.894`). Degree ratio trends higher (`5.28×` vs `1.57×`, `AUROC = 0.660, p = 0.138`). Global `glu_frac_of_inh` (`0.487`) and `lr_in_syn_asym` (`0.573`) alone do **not** separate `GO` from `FAIL`.
- **Unbiased DN sweet-spot hunter:** Scanned all `471` bilateral `descending_neuron` types (`n ≥ 2, n_L ≥ 1, n_R ≥ 1`); `324` untested candidates clear `V_inf > -42 mV, asym < 0.20` (top leg-motor targets: `DNp23`, `DNp35`, `pIP1`, `DNge139`, `DNpe045`, `DNpe050`).
- **Top 5 cross-domain conflict hubs (`4` domains each):** `AN_all`, `LC10a`, `LC4`, `MBON_approach`, `pIP10`.

### `exp_v3_16` — Directional `SNpp` `CO/HP_leg` Reflex Walking (`693.2 s`, **`BEATS_V307 = True`, `BEATS_OL_DX = True`, `ALL_BOUNDED = True`**)
- Drives Audit 61's zero-overlap `CO` (`403n`) & `HP_leg` (`78n`) directional `SNpp*` subtypes strictly by signed joint angle/velocity (`+j_thc` pro, `+j_ctr` lev, `+j_fti` flex; phasic tactile `|dF/dt|`, zero CPGs, unmodified `EmbodiedFlyV32bBody`).
- **`Part A` winner:** `G16_gi72_resist_rg0.50` (`oDN1+BDN2+DNg16`, `gi = 0.0072`, `rg = 0.50`, `resist` negative feedback: `dx = +1.77 mm, spd = +1.74 mm/s, up = 1.000, rmax = 21.4°, cyc = 5.1`; `G16_gi72_nodn = +0.00 mm, up = 1.000, rmax = 0.0°`).
- **`Part B` (`B = 16`, `1,500 ms`):**
  - `walk_dir_intact`: **`dx = +2.37 ± 1.19 mm, spd = +1.30 mm/s, up = 0.973, rmax = 43.3°, cyc = 9.0, pop = 2.70`**
  - `walk_dir_open_loop`: `dx = +1.35 ± 0.68 mm, spd = +0.85 mm/s, up = 1.000, cyc = 8.4` (`dx p = 0.00706, d = +1.04`; `path_fwd p = 0.0275, d = +0.82`)
  - `walk_dir_no_dn_ctrl`: `dx = -0.15 ± 0.34 mm, up = 1.000, rmax = 3.9°, cyc = 0.9` (`dx p = 2.60e-7, d = +2.86`)
  - `walk_dir_sfa0_ctrl`: `dx = +1.87 mm, up = 0.759, cyc = 7.3` (`cyc p = 0.00241, d = +1.19`)
  - `walk_dir_an_sil`: `dx = +0.44 ± 0.52 mm, spd = +0.13 mm/s, up = 1.000` (`dx p = 8.06e-6, d = +2.09` — **`5.3×` slower without `AN+SA` feedback**)
  - `walk_dir_raw_a0_ctrl`: `dx = +2.46 ± 1.00 mm, spd = +0.81 mm/s, up = 0.439, rmax = 142.3°` (`p = 0.804` vs intact `dx`, proving directional `SNpp` works even unscaled while `α = 0.85` preserves uprightness).
- **Promoted to `v8.0` live observatory (`v3_embodied_traces_v8.json`, `351,613 B`).**

### `exp_v3_17` — Courtship `vPR6` Causal Wake Counterfactual (`822.4 s`, **`NO_GO` — honest falsification**)
- Explicit `experiment_type = "causal_counterfactual_receptor_and_disinhibition_probe"` (does not alter default `NT_HYGIENE`).
- **ALL 5 arms kept `vPR6 = 0.00 Hz`:** `baseline_nt_hygiene` (`dPR1 = 107.2, wSteer = 77.2, pMP2 = 0.0, DNp36 = 76.25, pop = 2.54`), `dnp36_glu_exc` (`dPR1 = 81.8, wSteer = 65.6, pop = 1.55`), `vms11_plus_dnp36_glu_exc` (`dPR1 = 78.5, wSteer = 67.2, pop = 2.02`), `top4_gaba_silenced` (`dPR1 = 105.0, wSteer = 76.1, pop = 2.05`), `top4_gaba_sil_plus_glu_exc` (`dPR1 = 63.3, wSteer = 62.6, pop = 1.05`).
- Flipping `DNp36` / `vMS11` Glu paradoxically dropped global `pop` (`2.54 → 1.05 Hz`) and `dPR1` (`107.2 → 63.3 Hz`), leaving `vPR6` silent — live `V_m` & the upcoming Volume 4 `471`-DN nonlinear perturbation atlas are needed to diagnose its active driver. Meanwhile **Loom (`LPLC2+LC4`) slammed `dPR1` from `107.2 → 3.69 Hz (-96.6%)`** while firing `GF = 408.8 Hz, TTMn = 144.2 Hz`.

### Final Audit 58 (`audit_v3_58_full_v3_local_redteam.json`, `local_redteam_pc`, `independent_cross_machine = false`)
- **`all_passed = true`:** `AST` clean `19/19` (zero thorax shortcuts in both `v32b` & `v32c` workers), `16/16` strict RFC-8259 finite JSONs, **`217/217` Welch/exact stats across all 10 experiments (`global_max_rel_p_err = 0.0`)**, `frozen_science_diff = []` vs `00c48e6`, `web_js_hygiene = []`.
- **Gate Verdict:** `GO` = `walk_v316_directional_snpp_DNg16`, `groom_upright_v308b_T1L`; `CONDITIONAL_GO` = `walk_v307`, `walk_v315`, `escape_v313`, `cx_swap_v312`; `NO_GO` = `courtship_vpr6`, `dark_epg`, `on_t4`.
- **Volume 3 Status:** **CLOSED & SHIPPED (`v8.0` 4-Tab Observatory on `main` & `gh-pages`).**
