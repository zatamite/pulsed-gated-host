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
