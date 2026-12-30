# Arc 9 Theory & Pre-Registered Charter — `MaleCNS v1.0` Closed-Loop Compass Navigation, Dark Ring Persistence & Premonition Probes

**Status:** CLOSED — VOLUME 1 FROZEN (2026-12-30) — Audited by Mac Jobs 46 (`PASS`) & 47 (`PASS_WITH_CRITICAL_SIMULATOR_PARITY_FINDING`)  
**Primary Connectome:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, FIB-SEM)  
**Zero-Cheat Rules:** Zero backpropagation, `@torch.no_grad()`, zero per-edge weight edits, zero DC-offset subtraction, zero hand-coded CPGs or `if/else` arbiters.  
**Frozen Archives (DO NOT MODIFY):** `src/neurons.py`, `src/connectome.py`, Arcs 1–8 (`094c532`), *Window Into the Mind `v5.0` `v783` tab*.

---

## Why Arc 9 Exists
Arc 8A (`exp_a8_01`, `094c532`) proved that switching from TEM `FlyWire v783` to FIB-SEM `MaleCNS v1.0` **rescued raw, unsubtracted `CX PFL3 → DNa02` steering** across all 4 goals (`FC2=0` DC = **`+0.04 Hz`** vs `v783` `+53.4 Hz`; `r² = 0.804–0.987`; `0° vs 180°` swap `p ≤ 3.32e-3`). Arc 8B proved unilateral `DNa02_L vs DNa02_R` lateralizes real `T1_leg (L−R)` (`p = 5.08e-15`).

Mac Jobs 43 & 44 honestly held `CX_PFL3_DNa02` at **`CONDITIONAL_GO`** because it was tested **open-loop stationary** without `FC2_UNIFORM`/`FC2_SHUF`/`min_w=5` negative controls or closed-loop walking. Arc 9 resolved all 4 data-driven premonitions first, then closed the full `EPG+FC2 → PFL3 → DNa(01/02/03) → VNC → T1_leg` loop.

---

## Pre-Registered Pass/Fail Ladder & Final Verdicts

| Gate | Stage | Result | Key Verified Metric |
|---|---|---|---|
| **`G_9_0_MAC`** | **Mac Job 45 Premonition Audit** (`--model pro`, `159.1 s`) | **`ARCHIVED`** | `PFL3` share: `DNa02=2.324%`, `DNa01=0.0%`, `DNa03=2.327%`. `LB3bc=34n`, `MN9_R=555` vs `MN9_L=6,012` syn, `LB3bc→Fdg=+48,096`. `vPR6` is `60.95%` inhibitory (net `−2,946` syn; `pIP10@100 Hz` delivers `1.117 mV` mean vs `7.0 mV` thresh). |
| **`G_9_0_RTX`** | **Phase 0 GPU Probes** (`exp_a9_00`, `729.2 s`) | **`PARTIAL (4/5)`** | Dark `EPG` **FAIL** (`R=0.042, err=63.6°, 2/32` lanes — negative across BOTH sexes!). `FC2_UNIFORM/SHUF/ZERO` all collapse `DNa02` (`r²=0.166–0.453`). `min_w=5` sharpens `goal_180` (`DNa02 r²=0.966`, `Ens=0.949`). |
| **`G_9_1`** | **Phase 1 Closed-Loop `0° → 180°` (`K_TURN=6.0`, `463.0 s`)** | **`FAIL (0/5)`** | Steered monotonically (`S1: 90.0→43.1°, final 46.2°`, `S2: 137.6→70.9°, final 73.1°`) vs flat controls (`81.2–96.5°`), matching `K=6.0` ODE prediction (`31.2° / 73.2°`) — kinematically capped at `~65°/s`. |
| **`G_9_1b`** | **Phase 1b 1-Param Kinematic Follow-Up (`K_TURN=15.0`, `465.4 s`)** | **`PARTIAL_LOW (2/5)`** | **S1 (`0°`) SLAM-DUNK PASS:** `27.8°` (`signed=−3.8°, cos=+0.815`), beats ALL 3 controls at `p ≤ 6.29e-4`. **S2 (`180°`)** `62.8°` mean (`cos=+0.384`, `p=0.135–0.590`; `2/16` flies caught near `0°` antipodal saddle at `159°, 135°`). `DNa_Ens` diluted steering (`+24.6° p=0.0475`, `+34.8° p=0.0425`). |
| **`G_9_2`** | **Phase 2 Goal-vs-Threat & Recovery (`exp_a9_02`, `393.8 s`)** | **`PASS (4/4)`** | `GF=429.6 Hz (p=1.66e-44)`, `TTMn=111.8 Hz (p=1.64e-20)`, clears to `0.28 Hz`, **goal recovers to `37.4°`** vs `Goal_Only 43.5° (p=0.606)`. `Fdg (GNG588)`: **`16.0 → 0.8 → 16.2 Hz (p=4.12e-5)`**. `MN9`: **`107.11 → 8.25 → 23.12 Hz`** (requires ablation vs `G_8C 6.25 Hz`). |
| **`G_9_AUDIT`** | **Close-Out Red-Team Audit & `v6.1` Gate** | **`PASS`** | Local `audit_arc9_closeout_verify.py` (`hygiene=PASS`, `json=PASS`) + Mac Job 46 (`msg_id=608`, `PASS`, `25/25` Welch tests `max_rel_p_err=5.534e-16`, `2 GO / 5 CONDITIONAL_GO / 6 NO_GO`: `S1=CONDITIONAL_GO`, `S2=NO_GO`) → Web Observatory **held at `v6.0`**. |
| **`G_9_1c`** | **Arc 9.5 Test 1 — `min_w=5` Closed-Loop (`exp_a9_01c`, `293.0 s`)** | **`FAIL (0/5)`** | Drops `75.2%` edges; **trades `S1` for `S2`:** `S1` degraded `27.75→64.50°` (`med 58.5°`, `7/16<45°`, `p=0.0118` vs `mw1`, `p=0.0080–0.182` vs controls); `S2` improved `62.81→50.81°` (`med 43.5°`, `8/16<45°`, `signed −20.1°`, `p=0.3965` vs `mw1`, `p=0.029–0.089` vs controls). Vindicates holding `v6.0` at `min_w=1`. |
| **`G_9_2b`** | **Arc 9.5 Test 2 — `MN9` `2×2` Factorial (`exp_a9_02b`, `239.4 s`)** | **`DONE (factorial)`** | **Falsifies CX arousal boost:** `Sugar_Only` gives `MN9=97.46–100.00 Hz` (`w8c`) / `121.25–130.70 Hz` (`w92`); `CX` suppresses `MN9` (`−19.7` to `−37.9 Hz`, `p=0.024–0.199`) & `Fdg` (`17.5→12.0 Hz`); **`Sugar` abolishes `DNa02` (`+17.03→−0.47 Hz` at `sfa0.5 w92`) downstream of intact `PFL3` (`−6.29→−9.09 Hz`)**. `MN9_L/R 5.1:1` reflects `2,956 vs 257` exc syn. |
| **`G_9_5_AUDIT`** | **Mac Job 47 Closure Red-Team (`msg_id=610`, `--model pro`)** | **`PASS*`** | `PASS_WITH_CRITICAL_SIMULATOR_PARITY_FINDING`: `0` backprop/edits/DC-sub/CPGs; RFC-8259 OK (`451+953` floats); `16/16` Welch `max_rel_p_err=4.753e-16` (`01c`) / `2.455e-16` (`02b`). **Primary amplifier = missing post-spike `g=0` reset in `CXBiophysicalSimulator.step_cx()`** (`1,114n` MaleCNS 2-hop core: `poi→v` `58.24→288.97 Hz = 4.96×`, `poi→g` `35.37→230.00 Hz = 6.50×`; actual `poisson_weight=0.275×250=68.75 mV`, NOT `250 mV`; `poi→g` w/ `g=0` reset lowers `MN9 −38.6%`). Spans Arcs `6.5/8A-P1/9/9.5`; Volume 2 Requirement #1. |
