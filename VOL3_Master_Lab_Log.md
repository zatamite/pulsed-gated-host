# Volume 3 Master Lab Log (`volume-3` branch)

All runs on `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, `NT_HYGIENE min_w=1`), `@torch.no_grad()`, zero backprop, zero per-edge weight edits.  
Volume 1 (`v6.0` / `72984df`) and Volume 2 (`v7.0` / `00c48e6`) remain **100% frozen**.

---

## 2026-12-30 — Volume 3 Phase 1 Kickoff (`V3.0`)
- Branched `volume-3` from `main` (`00c48e6`).
- Verified direct 1 Gbps Ethernet LAN link to Mac M4 (`169.254.112.216:8770`, `19.4 ms`, `ls_ready: true`).
- Created `THEORY_VOL3.md` and `VOL3_Master_Lab_Log.md`.
- Dispatched **Mac Job 55 (`--model pro`, 0 RTX)** for exact 3-DoF/leg MN rosters, `vnc_intrinsic` premotor half-center & commissural/intersegmental audit, and `L1/Mi1/Tm3/T4a/T4b` + Dark `EPG` rosters → target `v3/results/audit_v3_job55_vnc_cpg_and_rosters_mac.json`.
- Built `v3/engine/v3_sim.py`, `v3/engine/optic_v3.py`, and `v3/engine/test_v3_sim.py`. **6/6 CUDA unit tests PASS** (`cuba_exact` `0` mm, `v2_coba` `0` mm, 2-comp `GF → TTMn = 0.5 ms` with `6×` dend isolation, synthetic `SFA+I_h` `6.67 Hz` `r = -0.432`, `tonic` isolation `0.0 mV`, `silence` + bipolar `L1` `0.65/1.0/0.0`).
- Archived **Mac Job 55** (`1,109,124 B`, `43.2 s`, `PASS all 6 checks`, `zero_overlap_check = True`, `job48_crosscheck = True`).

## 2026-12-31 — V3.1 RTX Experiments Complete
- **`exp_v3_01` (`950.9 s`, `PARTIAL`):** Part A direct latency `PASS` (`2comp_sym_rect8.0`: `TTMn 225.5 Hz / 0.30 ms`, `PSI 222.2 Hz / 0.30 ms`, `16/16` vs `chem_only 7.07 ms`). Part B pixel loom rescued `GF` vs 1-comp (`0.27 → 1.38 Hz`, `p = 1.515e-6`) and unlocked `PSI` (`0.00 → 1.34–1.47 Hz`, `p = 4.208e-7`); `TTMn` rose `4.51 → 6.52 Hz` (`rect5.0`, `p = 0.0146`); `DLMn_ab` stayed inverted (`136–143` vs `194–202 Hz`).
- **`exp_v3_02` (`1,888.9 s`, `FAIL`):** Part A `ON` pathway kept `T4a/T4b = 0.00 Hz` even at `Mi1 = 7.5 Hz, Tm3 = 1.0 Hz`; `Bright_CW` (75% dark) raised `pop` to `11.25–11.38 Hz` (`Static_Bright = 0.02`); `Dark_CW` OFF intact (`T5a DSI = +0.702–0.707`, `HS = +52.8/-4.1`). Part B `slow_pena` (`tau_slow = 100 ms`) kept Dark `EPG` alive (`8.0–37.9 Hz`, `3.3×` sharper `R_late` than `fast_pena`) but uniform (`R_late ≤ 0.096`, `0/32` persistent).
- **`exp_v3_03` (`828.4 s`, `FAIL`):** Strong uniform `SFA` (`0.8–3.5`) collapsed rates `5–8×`, raised `flex/ext` `FFT 3–15 Hz` (`0.348 → 0.472`, `p = 1.84e-6`), and destroyed baseline `ThC` anti-phase correlation (`-0.549 → +0.051`, `p = 4.18e-11`). Striking baseline (`sfa=0, ih=0`, `oDN1+BDN2` constant DC): spontaneous `ThC` tripod polarity (`T1L/T2R/T3L` pro high vs `T1R/T2L/T3R` ret high; `ThC_r = -0.549`, `ThC_LR = -0.232`, `ThC_FFT = 0.483`, `pk = 7.8 Hz`).
- Dropped all 9 V3 files to Mac and dispatched **Mac Job 56 (`--model pro`, `msg_id=630`, `thread_id=t_2370cecc`)** for independent red-team audit & `V3.2` gate.
- Archived **Mac Job 56** (`v3/results/audit_v3_job56_phase1_mac.json`, `32,326 B`, `msg_id=631`): **`overall_audit_integrity_pass = true`** (`AST 6/6`, `RFC-8259 3/3`, KCL 2-comp `GF` exact on `v_axon`, **`195/195` stats `max_rel_p_err = 1.247e-15`**), **`v32_gate_decision = CONDITIONAL_GO`**. Key catch: `Delta7` ran at silent default `graded_gain_hz = 150 Hz` in `exp_v3_02` Part B (`~6.31×` slow `PEN_a` over-excitation) and `NoCue` had `sd = 0.0` pseudoreplication. Logged top 3 pre-V3.2 mini-probes (`exp_v3_03b`, `exp_v3_02b`, `exp_v3_02c/01b`).
- Ran local verifier `v3/experiments/audit_v3_phase1_verify.py`: **`all_passed = true`** (`5/5` RFC-8259 JSONs, `9/9` AST clean, **`frozen_diff = []`** vs `00c48e6`).
- Committed & pushed Volume 3 Phase 1 to `origin/volume-3` (`ae079bd`).

## 2026-12-31 — Pre-V3.2 Mini-Probes Complete (Job 56 Recommendations)
- **`exp_v3_03b` (`1,044.8 s`, exact conjunction `FAIL`, cyclic breakthrough):** `sfa_0.00` confirmed Tripod A lock (`tri_mean = +63.6 Hz`, `8/8 A>B`, `0.8` cyc, `CV = 1.38`). Gentle `SFA = 0.02–0.15` unlocked sub-Poisson Tripod A↔B cycling: `sfa_0.05` **`6.2` cyc (`~3.5 Hz`), `FFT = 0.665` vs `0.403` (`p = 1.34e-6`), `pr = -0.491`, `LR = -0.181`, `CV = 0.97`**; `sfa_0.15` **`9.0` cyc (`~5.1 Hz`), `FFT = 0.630` (`p = 1.31e-5`), `T13 = +0.106`, `CV = 0.69`**.
- **`exp_v3_02b` (`1,750.5 s`, `FAIL`):** `Delta7` hyperpolarized below `-52 mV` (`D7v = -53.4` to `-55.7 mV`), clipping graded release to `0.0`. `R_late` rose `0.096 → 0.255`, but noisy `NoCue` (`n_eff = 32`, `sd = 0.044–0.148`) still beat `Cue` (`0.331–0.380`, `err = 85.5–112.2°`).
- **`exp_v3_02c/01b` (`1,678.8 s`, `PARTIAL`):** **`exp_v3_01b` `PASS`** (`2comp_rect3_ax0.10`, `n_reps = 64`: **`TTMn 4.51 → 5.94 Hz, p = 6.34e-5`; `PSI 0.00 → 0.18 Hz, p = 1.88e-4`**). `exp_v3_02c` woke `T4a/T4b` (`0 → 16.4/19.4 Hz`) via graded `Mi1/Tm3`, but shared `1,000 Hz` gain caused `pop = 19.6–22.6 Hz` seizure (`T4a DSI = -0.086`, `T4b = +0.179`). `DLMn_ab` map: `LC4 → DNp03 → DLMn_ab = +151,100` (`ei = +1.000`).
- Attempted dropping 6 probe files + dispatching **Mac Job 57 (`--model pro`)**; Mac `:8770` wake daemon timed out (Ethernet IP shifted to `169.254.50.110`; Hub `:8765` online at `3.6 ms`).
- Ran local independent verifier → `v3/results/v3_probes_local_verify.json`: **`all_passed = true`** (`AST` clean, `3/3` strict RFC-8259 JSONs, `52/52` stats `max_rel_p_err = 0.0`, raw trace cycles `0.8125 / 6.1875 / 9.0` exact, `frozen_diff = ""`).
