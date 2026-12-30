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
