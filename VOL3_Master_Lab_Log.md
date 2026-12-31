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
- Committed & pushed all 3 pre-V3.2 mini-probes to `origin/volume-3` (`70110ad`).

## 2026-12-31 — Volume 3 Phase 2 Complete (`V3.2` Zero-Shortcut 3-DoF/Leg MuJoCo `4.2.0`)
- Built `v3/engine/job55_rosters.py`, `v3/engine/mujoco_fly_v3_worker.py` (removed `0.18 N·m/rad` righting spring, `fwd_thrust`, `yaw_torque`, magic jump impulse, `groom_hz` hack; exact `S_LEN=100, S_TIME=10, G_SIM=9.81, angle="radian"`), `v3/engine/embodied_fly_v3.py`, and `v3/engine/test_v32_mujoco_body.py`. **7/7 zero-shortcut unit tests PASS** (`T1 roll=0.0°, pitch=0.004°, bw=1.0`; `T5 dx=+4.47 mm, 9.97 mm/s, up=1.0`; `T6 prox_max=0.704`; `T7 z_peak=5.12 mm, air=54 ms`).
- Fixed `n_aDN = 0` in `job55_rosters.py` (mapped `aDN1_DNg62 + aDN2_DNge078` from Job 52) before `exp_v3_05`.
- **`exp_v3_04` (`534.9 s`, `ALL_BOUNDED = True`):** `SFA` unlocked live-body cycling & postural stability (`0.00 → 0.05 → 0.15`: `cyc = 1.1 → 2.3 → 5.6 [p=8.98e-10]`, `up = 0.197 → 0.329 → 0.417` vs `an_silenced 0.140` vs `open_loop 0.105`); `AN+SA` tonic brake huge (`MDN 6.7 → 134.1 [p=3.20e-10]`, `DNa02 12.7 → 46.4 [p=1.17e-11]`). Honest gap: zero net forward walk (`dx = -0.22` to `-1.12 mm`), flies tipped (`post_roll = 141–169°`).
- **`exp_v3_05` (`533.7 s`, `ESC_BOUNDED = True`):** Zero jump outliers (`max = 4.99 mm` vs V2.3's `896.82 mm`); `an_silenced` disinhibited `GF 1.29 → 22.54 Hz (p=2.63e-9)`, `TTMn 3.21 → 24.64`, `PSI 6.70 → 69.82`; honest gap: `z_peak` flat/inverted (`3.55 / 3.68 / 7.61 mm`). Grooming (`BM_InOm_L`, zero flag hack): `aDN = 176.0 Hz (p=1.82e-19 vs NoDust 0.0)`, `prox_mean = 0.132 (22× NoDust 0.006)`, `T1L pro/lev = 110.4 / 20.1 Hz`, `up = 0.489 (2.5× NoDust & open_loop)`; honest gap: `FTi_flex = 0.6 Hz` capped `prox_max = 0.205`.
- Local verifier `v3/experiments/audit_v32_verify.py`: **`all_passed = true`** (`33/33` stats `max_rel_p_err = 0.0`, zero thorax shortcuts, `frozen_diff = []`). Mac `:8770` still offline (Hub `:8765` live at `4.3 ms`).

## 2026-12-31 — Volume 3 Phase 2b Complete (`V3.2b` — Upright Forward Walking & `T1L` Eye Grooming)
- Built `v3/experiments/audit_v32b_dn_and_grooming_map.py` (local Stage 1 DN/grooming roster audit, `15.4 s`), extended `v3/engine/job55_rosters.py` (`load_v32b_embodied_rosters`: `CTr_dep_full`, `252` unique zero-overlap MNs, `Ti_flx (5)` vs `Acc_ti_flx (10)`, `JO_L`, extra DNs), created `v3/engine/mujoco_fly_v32b_worker.py` (`SPLAY=45°`, bio-proportioned `T1` `fem=(0.105,-0.035), tib=(0.0,-0.079)`, Hill saturation `K_half=50 Hz`, zero thorax shortcuts), `v3/engine/embodied_fly_v32b.py`, and `v3/engine/test_v32b_mujoco_body.py`. **8/8 unit tests PASS** (`T5` pure-friction walk `+10.755 mm, 16.96 mm/s, up=1.0`; `T6` `T1L` eye touch `0.983` vs `T7` ext `0.328`; `T8` jump `z=3.808 mm, 42 ms`).
- **`exp_v3_06` (`423.2 s`):** Tipping cured across **17/17 arms (`up=1.000`, `rmax=10.5–20.1°`)**. Diagnosed `4.91 Hz` rest sensory flood (`sg=0.35`) + connectome degree gap (`FTi_ext=4,336` vs `T1L_Ti_flx=816`, identical `net_frac=+0.200/+0.202`).
- **`exp_v3_06b` (`303.6 s`):** `sg=0.05` dropped rest `pop 4.91→1.38 Hz`. `oDN1_BDN2_500_sg0.05` lifted `T1L Ti_flex_5 0.1→14.4 Hz`, `dx=+0.66`. `gi=0.0055` hit `dx=+1.61` (`up=0.47`) vs `BM_InOm_L -5.00 mm`. `alpha=0.50` kept 6/6 `up=1.00` (`dx +0.09→+0.60`, `BM pmax=0.247`).
- **`exp_v3_06c` (`310.2 s`):** `alpha=0.50, gi=0.0062` beat `alpha=0.00` on every paired walking arm (`oDN1_BDN2_DNg16 dx=+1.07, up=1.00`); `BM_50_DNg16_a05` hit `pmax=0.327`. CPU 2-hop audit surfaced canonical grooming command DNs `DNg12_all/e`, `aDN`, and flexor-selective `DNg16`.
- **`exp_v3_06d` (`317.6 s`):** Global Henneman `rms`/`top2` + Turrigiano `R_in alpha=0.85` + `DNg12_all+DNg16` hit raw `a0_rms dx=+1.90 (up=0.97)`, `a85_top2 dx=+1.55 (up=1.00, cyc=5.6)`, `BM_50_DNg12_all_DNg16_top2 pmax=0.532 (pop=3.64)`.
- **`exp_v3_07` (`790.8 s`, `B=16/arm`, `ALL_BOUNDED=True`, compact `10 ms` 18-DoF traces saved):**
  - Walking: `walk_intact_best` **`dx = +1.20 ± 1.37 mm, up = 0.980, cyc = 7.8`** (`p = 9.49e-11` vs `nodn -3.41 mm`, `p = 3.04e-15` cyc vs `sfa=0.00` `0.19 cyc / up=0.260`, `p = 9.35e-8` cyc vs raw `a0_rms` `4.2 cyc`). Raw `alpha=0.00` also walked forward (`+0.90 mm, up=1.00` `mean`; `+1.23 mm, up=0.882` `rms`).
  - Grooming: `groom_intact_best` **`pmax = 0.519 ± 0.032, up = 0.519, aDN = 192.1 Hz`** (`p = 3.67e-18` vs `nodust 0.123`, `p = 2.04e-13` vs raw `a0_top2 0.388`); `an_plus_sa_silenced` disinhibited `T1L FTi_flex (26→95 Hz)` to `pmax = 0.619 ± 0.093` (`p = 7.26e-4`, `up = 0.363`).
  - Honest ceilings: modest speed (`~0.8 mm/s` vs `16.96 mm/s` kinematic ceiling), `proprio_open_loop` null at quiet `sg=0.05` (`p=0.653 / 0.571`), bilateral `DNg12_all` grooming `up=0.519`.
- Mac Ethernet check: Hub `:8765` OPEN (`169.254.50.110`), `:8770` wake daemon still timed out — ran local verifier `v3/experiments/audit_v32b_verify.py` (`v3/results/v32b_local_verify.json`).

## 2026-12-31 — Volume 3 V3.2b Upright Grooming Rescue Complete (`exp_v3_08` & `exp_v3_08b`)
- Diagnosed `exp_v3_07` grooming tipping (`up=0.519`): bilateral `DNg12_all`/`DNg16` lifted both forelegs (`T1L/R lev=333/256`) while `alpha=0.85/gi=0.0062/sfa=0.00` lifted both hind legs (`T3L/R lev=149/101`).
- **`exp_v3_08` (`264.0 s`, `B=4`/arm):** Unilateral left `DNg12_all_L (200) + BM_InOm_L (50) + DNg16_L (300)` at `alpha=0.60 [0.4, 5.0], gi=0.0075, sfa=0.00, top2` hit **`up=1.000, rmax=17.0°, pmax=0.541, pmean=0.398, pop=1.93`** (`nodust up=1.000, pmax=0.105`).
- **`exp_v3_08b` (`264.9 s`, `B=16`/arm, `ALL_BOUNDED=True`, compact `10 ms` 18-DoF traces saved):**
  - `groom_upright_intact_best`: **`up = 1.000 ± 0.000 (16/16!), rmax = 15.5°, pmax = 0.516 ± 0.043, pmean = 0.378, aDN = 138.7, pop = 1.91`** (`p=1.11e-23` vs `nodust 0.083`, `p=5.81e-8` vs `AN+SA` silenced `0.419` [silencing now cleanly impairs grooming!], `p=2.76e-10` vs raw `α=0.00` `0.380 [up=0.994]`; `open_loop` null `p=0.321`).
- Local verifier `v3/experiments/audit_v32b_groom_verify.py` → `v3/results/v32b_groom_local_verify.json`: **`all_passed = true`**.

## 2026-12-31 — Retroactive Ceiling Tests Complete (`exp_v3_09` & `exp_v3_10`)
- **`exp_v3_09` (`434.4 s`, `ALL_BOUNDED=True`, V3.2b escape at `sg=0.05, gi=0.0075`):** `2comp_rect3_ax0.10_sg0.05_a60` gave **`GF=3.97 vs 0.00 (p=2.00e-7), TTMn=13.75 vs 3.79 (p=8.09e-8), PSI=1.34 vs 0.09 (p=4.91e-5), z_peak=2.17 vs 2.00 mm (p=0.0261), up_L=0.97`**; `a0` gave `air_ms=19.5 vs 10.1 ms, up_L=1.00`; `an_silenced` exploded `GF=57.63, TTMn=75.98, air_ms=298.4 ms, up_L=0.45`. Honest caveat: `Shrink_Contract` still peaked higher (`z_peak=2.81` vs `2.16–2.17 mm`) from its `t=0` large dark disc OFF flash, and `Cloud_Dim` still lifted off briefly.
- **`exp_v3_10` (`2,614.9 s`, whole-CNS global `R_in` `ref=737.0, clamp=[0.25, 3.0]`):**
  - **BREAKTHROUGH (`PARTIAL`, `1/4`) on Closed-Loop `CX PFL3→DNa02` (`α=0.35`, zero DC sub!):** bias collapsed **`-16.85 → +0.92 Hz` (`18×`)**, **`S1=59.1° (med 45.0°, 7/16)`**, **`S2=35.1° (med 27.0°, 10/16)`** (`s2 vs unif/open p=2.04e-3, vs shuf p=1.79e-2`); `α=0.50` quenched `DNa02` (`0.00 Hz`).
  - Honest `FAIL`s: **Dark `EPG`** (`R=0.396` vs `NoCue 0.384, p=0.734, D7v=-54.8 mV`), **Courtship `vPR6`** (`0.00 Hz` across all `α`, ruling out degree starvation), **ON `T4a/T4b`** (`0.0/0.0` spiking; `graded250` cured seizure `max_pop=2.97` but `T4a/b=0.2/0.1, HS=0.0`).
- Local verifier `v3/experiments/audit_v3_09_10_verify.py` → `v3/results/v3_09_10_local_verify.json`: **`all_passed = true`** (`92/92` stats `max_rel_p_err=0.0`, `frozen_diff=[]`).

## 2026-12-31 — Targeted `CX PFL3→DNa02` Sweep (`exp_v3_11`) & V3.3 (`v8.0`) Live 3D Tab
- **`exp_v3_11` (`2,661.8 s`, `B=64 × 30,000`, `alpha ∈ {0.25, 0.35, 0.15} × gi ∈ {0.0074, 0.0068}`):**
  - **`a25_gi68` (best, `PARTIAL 3/4`):** `S1=19.88°±17.86° (med 22.5°, 14/16)` (`p=1.964e-8` vs `UNIF 133.3°`, `8.319e-7` vs `SHUF 77.2°`, `1.796e-4` vs `OPEN 90.0°`), `S2=26.81°±29.48° (med 16.5°, 13/16)` (`p=6.697e-4` vs `OPEN`, `0.0548` vs `UNIF 59.2°`, `0.8776` vs `SHUF 28.3°`), `L/R=3.98/4.33`, **`bias=+0.35 Hz` (`48×` lower than `-16.85 Hz`)**, `|D2|=7.06 Hz`, `pop=0.10`.
  - `a25_gi74` (`PARTIAL 3/4`): `S1=21.94° (13/16)`, `S2=29.44° (11/16)`, `bias=+1.52 Hz`.
  - `a35_gi74/68` (`FAIL 1/4`): over-damped (`L/R≈1.2–1.3 / 1.7–2.6 Hz`, `S1=48–58°`, `S2=27.4–27.6°`).
  - `a15_gi74/68` (`FAIL 0/4`): left-bias blowup (`bias=-23.33 / -31.17 Hz`, `S1/S2=79–88°`).
  - Missed check (`s2_beats_all3`) explained honestly: `FC2_UNIFORM` and `FC2_SHUF` drifted opposite `0°` during `S1` (`133.3° / 77.2°`), giving them a free head-start toward `180°` after the swap, while `Raw_DNa02` spiked `+11.25 Hz` on the swap and swung cleanly from `19.9°` to `22.5°`.
- **Verification (`v3_11_local_verify.json`):** `all_passed = true` (`AST` clean, `2/2` strict RFC-8259 JSONs, `36/36` stats `max_rel_p_err=0.0`, `frozen_science_diff=[]`).
- **V3.3 (`v8.0`) Live 3D Embodied Web Tab (`demo/web/embodied.html`):** Re-exported `v3_embodied_traces_v8.json` (`357,136 B`, `cx_available=True`), rebuilt `demo/web` (`vite build`, `770 ms`, all 6 dist assets intact), fixed async capsule-fly loading flash (`flyRoot.visible = (rigMode === 'mujoco')`), added `.gitignore` entries for `demo/web/public/assets/*.bin`, `*.glb`, and `exports/notebooklm/`. Committed & pushed to `origin/volume-3` (leaving `main` and `gh-pages` untouched).
- **Backlog notes logged:** (1) Package V2/V3 engine + verified rosters cleanly for outside labs; (2) Male courtship arc (`LC10a`/`ppk23` → `P1` → `pIP10`/`pMP2` → `vPR6` root-cause audit + 2-DoF wing extension + loom interrupt).

## 2026-12-31 — Volume 3 `V3.2c` Physics Deepening Suite (`exp_v3_12..14`) & Live 3D Spike Flares
- **`exp_v3_12` (`875.1 s`, counterbalanced 4-goal CX swap `0↔180`, `90↔270` × 4 starts, `B=64`):**
  - `a25_gi68_cb` (`PARTIAL 2/4`): **`S1=24.19°±19.94° (12/16)`**, **`S2=22.31°±15.84° (14/16)`**, **`bias=+1.81 Hz`** (`31.7×` lower than raw `a00_gi68_cb -57.29 Hz`), **all 4 goals `<45°` (`S1: 29.3/11.3/42.0/14.3°`) and `<27°` (`S2: 21.0/27.0/26.3/15.0°`)**! Beat all 3 controls on both `S1` and `S2` at `p≤0.010` (`d=-1.00` to `-1.66`); missed strict `4/4` on `p<0.001` threshold vs `SHUF`/`OPEN`.
  - `a00_gi68_cb` (`FAIL 0/4`): `S1=96.94° (0/16)`, `S2=108.56° (1/16)`, `bias=-57.29 Hz`.
- **`exp_v3_13` (`638.6 s`, `250 ms` pre-adapt + `mujoco_fly_v32c_worker.py` `tau_j=14 ms, Hill n=2`, `ALL_BOUNDED=True`):**
  - `test_v32c_escape_muscle.py`: `3/3 PASS` (rest `1.410/0 ms`, single `2 ms/500 Hz` spike `1.418/0 ms`, `150 Hz/30 ms` burst `2.480/24 ms`).
  - `2comp_rect3_ax0.10_a0`: killed `Shrink` `2.81 mm` OFF-flash & all 48 false micro-hops (`z_L/C/S=1.826/1.729/1.817 mm`, `air=0/0/0`); `GF=3.87/0.00/0.70 Hz` (`p=8.532e-10` vs Cloud, `1.113e-9` vs Shrink), `TTMn=13.32/3.12/9.10 Hz` (`10 ms pk=56.25 Hz`, `p=8.845e-4` vs `chem_only`), `PSI=1.72 vs 0.00` (`p=7.695e-6`). `an_sil_a0` launched `16/16` (`268.2 ms`).
- **`exp_v3_14` (`753.7 s`, canonical walking DNs incl. UW/Janelia `DNb08`, `BEATS_V307=False`, `ALL_BOUNDED=True`):**
  - `B=4` screen winners: `DNg100` (`+1.79 mm, +1.67 mm/s, up=0.871`), `DNg52_gi68` (`+1.45 mm, +1.31 mm/s, up=1.000, rmax=18.4°`), `DNg52` (`+1.22 mm, up=1.000`).
  - `B=16` confirm (`oDN1+BDN2+DNg52`, `gi=0.0062`): `dx=+0.72 mm, spd=+0.43 mm/s, up=0.948, cyc=7.8` (beats `no_dn`, `sfa0 cyc`, `an_sil up`); raw `a0_rms` `+1.14 mm, up=0.948`.
- **Mac LAN Job 59 dispatched (`--model pro`, `169.254.50.110:8770`, `30.6 ms`, `msg_id=632`, `thread_id=t_e30d4061`):** intraleg swing–stance phase coupling audit + Stage 0 `vPR6` male courtship blueprint.
- **Web 3D visualization upgrade (`maleCnsMain.js`, `cobaMain.js`, `embodiedMain.js`):** added `OrbitControls`, radial glow sprite textures, 1,200-spike additive flare layer, 4 real-rate 3D signal-flow arcs + pulse beads, region labels, `spikes/tick` HUD, idle hints, and inline 4-series CX legend. Re-exported `v3_embodied_traces_v8.json` with `exp_v3_12` (`a25_gi68_cb`), rebuilt `demo/web`, verified `v32c_local_verify.json` (`all_passed=true`), committed & pushed to `origin/volume-3`.


## 2026-12-31 — Job 59 Archive, `exp_v3_15`, Local CPU Audits 60 & 61, and Full Local Red-Team Audit 58
- **Archived Mac Job 59 (`v3/results/audit_v3_job59_walk_phase_and_vpr6_mac.json`, `11.77 s`, `6/6` checks PASS):** caught `oDN1=DNg97` & `BDN2=DNg100` alias, high cross-phase premotor overlap (`0.164` vs `0.191/0.190`), sparse `CS_leg` (`12` `SNpp53`), `HP_leg 2.69×` / `CO 2.04×` 1-hop MN drive, and `vPR6` `E/I=0.6407, V_inf=-49.14 mV`.
- **`exp_v3_15` (`611.5 s`, phasic tactile bristles + adapting `HP/CO/CS`, `BEATS_V307=False`, `BEATS_OL=False`, `ALL_BOUNDED=True`):**
  - `DNg52_gi68_rg0.35` (`B=16, 1,500 ms`): `dx=+1.17 mm, spd=+0.90 mm/s, up=0.933, cyc=7.6, pop=2.75` vs `open_loop` (`+1.00 mm, up=1.000, cyc=6.6; cyc p=0.0381, dx p=0.6750`), `no_dn` (`+0.20 mm, spd=+0.03, up=0.976, cyc=0.2; p=0.0243`), `an_sil` (`-0.32 mm, spd=-1.03 mm/s, up=0.947; dx p=0.0387, speed p=6.346e-6` — silencing `AN+SA` reverses walking!). `DNg16_gi62_rg0.35/0.70/1.00` surged `+2.80/+4.37/+4.10 mm` (`up=0.08–0.20`; follow-up at `gi=0.0070–0.0075` flagged). Did not overwrite `v3_embodied_traces_v8.json`.
- **Audit 60 (`v3/results/audit_v3_60_three_ceilings_vinf.json`, local CPU, `19.12 s`):** nailed exact `COBA V_inf` & `Glu` bottlenecks across all 3 ceilings (`EPG E/I=0.357, V_hi=-56.61 mV`, `Delta7` 53.4% self-Glu; `Mi1 E/I=0.432, V_hi=-54.42 mV` choking `T4a`; `DNp36` 2n injecting `-94,052` 2-hop Glu onto `vPR6`, flipping `P1 2-hop` `-83,373 -> +104,731` if excitatory).
- **Audit 61 (`v3/results/audit_v3_61_directional_proprio_and_unification.json`, local CPU, `7.06 s`):**
  - Found pure `±1.0` stance/swing & flex/ext `SNpp*` subtypes in `CO (403n)` & `HP_leg (78n)` (`SNpp39/51/42` stance vs `SNpp50/47/41` swing; `SNpp52` ret/stance vs `SNpp45` ext) + `T1R` `CO` sparsity (`18` vs `45` `T1L`).
  - Built zero-overlap MaleCNS v1.0 MB unification map (`KC_g=1,557, KC_ab=1,810, KC_apbp=695, MBON=97, PAM=316, PPL1=16, APL=2, DPM=2, LH=2,028`) confirming opposite multi-hop `MBON_approach` vs `MBON_avoid` polarity onto `DNg52` (`+3.96M` vs `-14.38M`), `MDN` (`-237.1M` vs `+196.6M`), and `MN9` (`+785,904` vs `-582,968`). Raw unsigned `DPM->KC=32,795, PAM->KC=173,789, PPL1->KC=49,256`.
- **Audit 58 (`v3/results/audit_v3_58_full_v3_local_redteam.json`, `auditor_mode="local_redteam_pc"`, `independent_cross_machine=false`):** **`all_passed=true`** (`AST 16/16`, `13/13` strict RFC-8259 JSONs, **`180/180` Welch/exact stats `global_max_rel_p_err=0.0`**, `frozen_science_diff=[]` vs `00c48e6`, `web_js_hygiene=[]`).
- **Mac LAN bridge skipped for this batch** after `:8770` timed out post-Job 59; all pure CPU audits and red-team math completed cleanly on PC.


## 2026-12-31 — Smart Matrix, `exp_v3_16`, `exp_v3_17`, Final Audit 58 & Volume 3 `v8.0` Release
- **Smart Pattern-Discovery Matrix (`v3/results/v3_smart_capability_matrix.json`, local CPU, `7.89 s`, `M=58`):**
  - `V_inf_hi_gi0080_mv` / `E/I` separates `GO/COND` vs `FAIL` at **`AUROC=0.767, p=0.0130`** (`med_GO=-35.52 mV, E/I=1.466` vs `med_FAIL=-43.99 mV, E/I=0.894`).
  - Scanned all `471` bilateral DNs; `324` untested sweet-spot candidates (top leg-motor: `DNp23, DNp35, pIP1, DNge139, DNpe045, DNpe050`). Top 5 cross-domain conflict hubs: `AN_all, LC10a, LC4, MBON_approach, pIP10`.
- **`exp_v3_16` (`693.2 s`, directional `SNpp` `CO/HP` reflex walking, `BEATS_V307=True, BEATS_OL_DX=True, ALL_BOUNDED=True`):**
  - `G16_gi72_resist_rg0.50` (`B=16, 1,500 ms`): **`dx=+2.37±1.19 mm, spd=+1.30 mm/s, up=0.973, rmax=43.3°, cyc=9.0, pop=2.70`** vs `open_loop` (`+1.35 mm, p=0.00706, d=+1.04`; `path_fwd p=0.0275`), `no_dn` (`-0.15 mm, up=1.000, rmax=3.9°, p=2.60e-7, d=+2.86`), `sfa0` (`cyc 7.3, p=0.00241`), `an_sil` (`+0.44 mm, spd=+0.13 mm/s, p=8.06e-6, d=+2.09`), `raw_a0` (`+2.46 mm, up=0.439, p=0.804`).
  - Re-exported `demo/web/public/assets/v3_embodied_traces_v8.json` (`351,613 B`) with `exp_v3_16` `walk_dir_intact` + `walk_dir_no_dn_ctrl`.
- **`exp_v3_17` (`822.4 s`, causal counterfactual `vPR6` wake probe, `NO_GO`):**
  - All 5 arms kept `vPR6 = 0.00 Hz` (`baseline`, `dnp36_glu_exc`, `vms11_plus_dnp36_glu_exc`, `top4_gaba_silenced`, `top4_gaba_sil_plus_glu_exc`); Glu flip lowered global `pop` (`2.54 -> 1.05 Hz`) and `dPR1` (`107.2 -> 63.3 Hz`). Baseline loom (`LPLC2+LC4`) slammed `dPR1` `107.2 -> 3.69 Hz (-96.6%)`.
- **Final Audit 58 (`audit_v3_58_full_v3_local_redteam.json`, `local_redteam_pc`):** **`all_passed=true`** (`AST 19/19`, `16/16` strict RFC-8259 JSONs, **`217/217` Welch/exact stats `global_max_rel_p_err=0.0`**, `frozen_science_diff=[]` vs `00c48e6`, `web_js_hygiene=[]`).
- **Release `v8.0`:** Updated `README.md`, rebuilt `demo/web` (`945 ms`, HTTP 200 on all 4 tabs + assets), committed & pushed `origin/volume-3`, merged to `origin/main`, deployed `demo/web/dist/` to `origin/gh-pages`.
