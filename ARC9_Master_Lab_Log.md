# Arc 9 Master Lab Log — `MaleCNS v1.0` Closed-Loop Goal Navigation & Premonition Probes

**Charter:** [THEORY_ARC9.md](THEORY_ARC9.md)  
**Frozen Baselines:** Arcs 1–8 (`094c532`), *Window Into the Mind `v6.0`* (`2ac1fa7` / `gh-pages 3c4ea0c`)  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`--model pro` over direct Ethernet `:8770`)

---

## Phase 0 (`G_9_0_MAC`) — Mac Job 45 Premonition Audit (`DNa01–03`, `LB3bc/MN9`, `vPR6`)
- **Status:** **DONE** (`159.1 s`, 0 RTX, archived at [results/arc9/audit_arc9_job45_premonitions_mac.json](results/arc9/audit_arc9_job45_premonitions_mac.json))
- **Task 1 — `DNa01/02/03` `PFL3` Shares (`min_w=1`, `%` of positive ACh input):**
  - `MaleCNS v1.0`: `DNa02 = 2.3237%`, **`DNa01 = 0.0%`**, `DNa03 = 2.3274%`
  - `FlyWire v783` comparison: `DNa02 = 3.0676%`, `DNa01 = 0.0%`, `DNa03 = 3.1102%`
- **Task 2 — `LB3bc → MN9 / Fdg` Weak Drive Root Cause:**
  - `MaleCNS` has only **`34` `LB3b/c` neurons** (`11 LB3b + 23 LB3c`, all ACh) vs `57` in `v783`.
  - **`MN9` asymmetry in MaleCNS:** `MN9_L` (`bodyId=10331`) has `6,012` incoming synapses (`2,958+ / 2,920−`), while **`MN9_R` (`bodyId=16949`) has only `555`** (`266+ / 265−`).
  - `LB3bc → MN9` 2-hop net signed: MaleCNS **`−33.0`** (`+1,218 / −1,251`) vs `v783` **`−189.0`** (`0.1746×`).
  - **`LB3bc → Fdg (GNG588 / CB0038)`** (`12617 L`: `3,198` syn, `14321 R`: `3,477` syn): MaleCNS 2-hop **`+48,096.0`** (`+60,643 / −12,547`, `162` intermediates) — nearly **2× `v783`'s `+26,654.0`**.
- **Task 3 — `vPR6 = 0.0 Hz` Root Cause (`G_8D`):**
  - `vPR6` (`8` ACh neurons, `2,184` raw edges, `13,539` raw syn) receives **`60.95%` inhibitory** (`6,755` GABA + `1,438` Glu + `6` His = `8,199`) vs `39.05%` excitatory (`5,253` ACh) non-muted input (**net `−2,946` syn**).
  - At `w_syn = 0.275`, reaching `7.0 mV` mean threshold requires **`5,090.9 syn·Hz`**; `pIP10 @ 100 Hz` delivers max `2.475 mV` / mean **`1.1172 mV`** (`pIP10 @ 200 Hz`: max `4.95 mV` / mean `2.2344 mV`); `pMP2 @ 100 Hz`: max `1.2375 mV` / mean `0.1891 mV`.

---

## Phase 0 (`G_9_0_RTX`) — Dark `EPG` Persistence + `FC2_UNIFORM / FC2_SHUF / min_w=5` Controls
- **Status:** **`PARTIAL (4/5)`** (`729.2 s` on RTX 5070 Ti, [results/arc9/exp_a9_00_premonition_probes.json](results/arc9/exp_a9_00_premonition_probes.json))
- **Part A — Dark `EPG` Ring Persistence (`FAIL` — honest negative across BOTH sexes):**
  - `SFA=0.5`: `cue = 27.13 Hz (R=0.934)` → `early = 7.35 Hz (R=0.449)` → **`late = 3.29 Hz (R=0.042, err=63.6°, Delta7=4.16 Hz, 2/32 lanes)`**
  - `SFA=0.0`: `cue = 28.78 Hz (R=0.936)` → `early = 5.48 Hz (R=0.517)` → **`late = 3.34 Hz (R=0.061, err=72.3°, Delta7=3.87 Hz, 3/32 lanes)`**
  - `noDelta7`: `cue = 34.92 Hz (R=0.923)` → `early = 19.33 Hz (R=0.290)` → **`late = 15.99 Hz (R=0.106, err=86.3°, Delta7=0.00 Hz, 0/32 lanes)`**
- **Part B — `CX PFL3 → DNa02 / DNa01 / DNa03` Negative Controls (`4/4 PASS`):**
  - `min_w=1` (`fc2_unif = 53.53 Hz`): `goal_0` (`DNa02 r²=0.883 [−10.94, +16.88] p=0.008`, `Ens r²=0.772`), `goal_180` (`DNa02 r²=0.824 [−11.88, +8.75] p=0.033`, `Ens r²=0.822`), **`FC2_UNIFORM`** (`DNa02 r²=0.166 p=0.696`), **`FC2_SHUF`** (`DNa02 r²=0.410 p=0.232`), **`FC2_ZERO`** (`DNa02 r²=0.453 p=0.203`).
  - `min_w=5`: `goal_0` (`DNa02 r²=0.735 p=0.021`, `Ens r²=0.861`), **`goal_180`** (`DNa02 r²=0.966 [−11.25, +5.31] p=0.002`, **`Ens r²=0.949`**), `FC2_UNIFORM` (`DNa02 r²=0.418 p=0.273`, `Ens r²=0.192`).

---

## Phase 1 (`G_9_1`) — Closed-Loop `0° → 180°` Goal-Swap Walking (`K_TURN=6.0 deg/s/Hz`)
- **Status:** **`FAIL (0/5)`** (`463.0 s` on RTX 5070 Ti, [results/arc9/exp_a9_01_closed_loop_goal_swap.json](results/arc9/exp_a9_01_closed_loop_goal_swap.json))
- **Unedited kinematic baseline** (`~65°/s` peak turn rate over `1.5 s`/stage; ODE check on Phase 0 curve predicted `S1=31.2°, S2=73.2°`):
  - `Raw_DNa02`: `S1 = 46.2±33.6° (cos=+0.612, 90.0→43.1°)` | `S2 = 73.1±52.7° (cos=+0.246, 137.6→70.9°)` | `|DNa2|=10.79 Hz` | `|T1|=1.10 Hz`
  - `Raw_DNa_Ens`: `S1 = 68.0±48.9°` | `S2 = 92.9±46.2°` (diluted)
  - `FC2_UNIFORM`: `S1 = 96.5±55.3°` (`p=0.0046`) | `S2 = 81.2±56.7°` (`p=0.681`)
  - `FC2_SHUF`: `S1 = 91.2±50.4°` (`p=0.0063`) | `S2 = 87.4±53.2°` (`p=0.452`)
  - `Open_Loop`: `S1 = 90.0±56.9°` (`p=0.0139`) | `S2 = 90.0±56.9°` (`p=0.391`)

---

## Phase 1b (`G_9_1b`) — 1-Param Kinematic Follow-Up (`K_TURN=15.0 deg/s/Hz`)
- **Status:** **`PARTIAL_LOW (2/5)`** (`465.4 s` on RTX 5070 Ti, [results/arc9/exp_a9_01b_closed_loop_k15.json](results/arc9/exp_a9_01b_closed_loop_k15.json))
- **Stage 1 (`goal = 0°`) = PASS (beats ALL 3 controls `p < 0.001`):**
  - `Raw_DNa02`: **`27.8°` (end blk `22.5°`, `signed=−3.8°, cos=+0.815`, steady `DNa02=+1.38 Hz`)**
  - vs `FC2_UNIFORM 93.8°`: **`−66.00°, p = 2.62e-4`**
  - vs `FC2_SHUF 106.9°`: **`−79.12°, p = 5.43e-6`**
  - vs `Open_Loop 90.0°`: **`−62.25°, p = 6.29e-4`**
- **Stage 2 (`goal = 180°`) = Honest miss (`62.8°` mean, `p = 0.135–0.590`):**
  - `Raw_DNa02`: `157.5° → 59.1°` (final 500 ms `62.8°, signed=−43.7°, cos=+0.384, steady DNa02=+2.62 Hz`); `14/16` flies rotated strongly toward `180°`, while **`2/16` (`159°, 135°`) lingered near the `0°` antipodal saddle**.
- **`Raw_DNa_Ens` (`01+02+03`) diluted steering significantly:** `S1: 52.4° (+24.63°, p=0.0475)`, `S2: 97.6° (+34.75°, p=0.0425)`.

---

## Phase 2 (`G_9_2`) — Goal-vs-Loom Conflict & Post-Loom Recovery
- **Status:** **`PASS (4/4)`** (`393.8 s` on RTX 5070 Ti, [results/arc9/exp_a9_02_goal_vs_loom_recovery.json](results/arc9/exp_a9_02_goal_vs_loom_recovery.json))
- `Goal_Only`: `err pre/loom/post = 59.3° / 51.0° / 43.5°` | `GF=1.5, TTMn=0.1` | `Fdg=0.0, MN9=0.31/0.62/0.47`
- `Goal_Plus_Loom_150`: `err = 61.4° / 51.3° / 37.4°` (`p = 0.606` vs `Goal_Only`) | **`GF=429.6 Hz (p=1.66e-44)`**, **`TTMn=111.8 Hz (p=1.64e-20)`**, `post TTMn=0.28 Hz`
- `Goal_Sugar_Plus_Loom`: `err = 78.9° / 77.2° / 71.2°` | `GF=427.0, TTMn=92.8` | **`Fdg (GNG588/CB0038): 16.0 → 0.8 → 16.2 Hz (p=4.12e-5)`** | **`MN9: 107.11 → 8.25 → 23.12 Hz`** *(note: same `LB3bc 34n @ 150 Hz` selector gave `6.25 Hz` in `G_8C`; confounded by active `EPG+FC2` + `CXBioParams` + `split_d7_to_epg` + window — flagged for Job 46)*
- `Loom_Only_Control`: `err=90.0°` | `GF=429.9, TTMn=103.4` | `Fdg=0.0`

---

## Phase 3 (`G_9_AUDIT`) — Close-Out Red-Team Audit, Preprint `v2.4` & Conditional `v6.1` Tab
- **Status:** **DONE (`PASS`)** — Mac Job 46 (`msg_id=608`, `t_fe55adaa`, `--model pro`) archived at [results/arc9/audit_arc9_job46_closeout_mac.json](results/arc9/audit_arc9_job46_closeout_mac.json) + local verifier [results/arc9/arc9_closeout_audit.json](results/arc9/arc9_closeout_audit.json)
- **Integrity & Stats Verification:** `overall_audit_integrity_verdict: PASS`; `4/4` Arc 9 scripts clean (`py_compile OK`, `0` backprop/autograd/optim, `0` per-edge weight edits, `0` DC subtraction, `0` manual CPGs/arbiters; notes `exp_a9_01b` also incremented seed `9101→9102` and added `PARTIAL_LOW` tiering); `4/4` JSONs strictly RFC-8259 finite; **`25/25` Welch t-tests recomputed (`max_rel_p_err = 5.534e-16`)**.
- **`4a` — `exp_a9_01b` `S1` vs `S2` (`MIXED_CAUSE`):**
  - `S1 (0°)`: `mean=27.75°`, `median=27.00°`, `IQR=30.75°`, **`12/16 < 45°`**, `p ≤ 6.29e-4` (`Holm ≤ 6.29e-4`).
  - `S2 (180°)`: `mean=62.81°`, `median=51.00°`, `IQR=50.25°`, `7/16 < 45°`, `p = 0.135–0.590`.
  - Cause is **both** the `0°` antipodal unstable saddle (`159°` trial originated from `S1=0°`; `S1 ≤ 25° vs > 25°`: `70.1° vs 55.5°`, `p=0.503`, `r=−0.150, p=0.578`) **and** `MaleCNS mw1` goal-dependent `DNa02` asymmetry (`S1 L vs R: 13.0° vs 39.5°, p=0.0144`; `a9_00 goal_0 dc=+2.50`, `h90=+16.88 vs h270=−8.12`; `goal_180 h=180° offset = −9.38 Hz`, shrinking to **`−1.25 Hz` at `min_w=5`** where `r²=0.966`).
  - `Raw_DNa_Ens` diluted steering (`S1=52.38° p=0.0475`, `S2=97.56° p=0.0425`) because `DNa01` stays flat (`0.17–0.63 Hz`) and `DNa03` collapses at `goal_180` (`10.32 → 1.09 Hz`).
- **`4b` — `exp_a9_02` `MN9` & `Fdg` vs `G_8C`:**
  - `MN9`: `107.11 → 8.25 → 23.12 Hz` (`17.14×` vs `G_8C 6.25 Hz`, `21.6%` post-loom recovery).
  - `Fdg (GNG588/CB0038)`: `16.02 → 0.75 → 16.16 Hz` (`100.9%` recovery, Welch `p=4.12e-5`, paired `p=2.18e-5`).
  - **Arousal gating is UNPROVEN** without a factorial ablation separating active `EPG+FC2`, `SFA=0.5`, readout window (`t=0.6–1.0 s` vs `0.15–1.0 s`), seed/batch (`tau_glucl=tau_syn=5.0 ms`, `v_rest_pfl3=−52 == v_rest`, `0` 1-hop `EPG/FC2/PFL3 → MN9/Fdg` edges).
- **`v6.1` Gate Decision:** `2 GO / 5 CONDITIONAL_GO / 6 NO_GO` (`Goal_vs_Loom = GO`, `S1 = CONDITIONAL_GO` with zero DC sub, `S2 = NO_GO`, `DNa_Ens = NO_GO`, `Dark EPG = NO_GO`, `Sugar_vs_Loom = CONDITIONAL_GO` without arousal claim) → **Web Observatory cleanly held at `v6.0` (no `v6.1` closed-loop autopilot shipped; `demo/` & frozen `v783 v5.0` untouched).**

---

## Arc 9.5 Closure (`G_9_1c`, `G_9_2b`, & Mac Job 47) — Volume 1 Freeze
- **Test 1 (`G_9_1c`) — `min_w=5` Closed-Loop `0° → 180°` Swap (`exp_a9_01c`, `293.0 s`, [results/arc9/exp_a9_01c_closed_loop_mw5.json](results/arc9/exp_a9_01c_closed_loop_mw5.json)):** **`FAIL (0/5)`**
  - Exact clone of `exp_a9_01b` changing **only** `min_w=1 → min_w=5` (drops `75.2%` of edges).
  - **`S1 (0°)` degraded sharply:** `27.75° → 64.50°` (`med 58.5°`, `7/16 < 45°`, `signed +30.0°`, `p = 0.0118` vs `mw1`, `p = 0.0080–0.182` vs controls).
  - **`S2 (180°)` improved modestly:** `62.81° → 50.81°` (`med 43.5°`, `8/16 < 45°`, `signed −20.1°`, `p = 0.3965` vs `mw1`, `p = 0.029–0.089` vs controls). Clean `S1/S2` trade-off; vindicates holding `v6.0` at `min_w=1`.
- **Test 2 (`G_9_2b`) — `MN9` `2×2` (+ `CX_Only`) Factorial Ablation (`exp_a9_02b`, `239.4 s`, [results/arc9/exp_a9_02b_mn9_factorial_ablation.json](results/arc9/exp_a9_02b_mn9_factorial_ablation.json)):**
  - `SFA=0.0`: `Sugar_Only w8c MN9=100.00 (L=167.2, R=32.8) Fdg=17.46 | w92=121.25`; `CX_Plus_Sugar w8c=62.13 | w92=87.50`; `CX_Only w8c=5.81 | w92=7.81 (DNa02=+17.97)`.
  - `SFA=0.5`: `Sugar_Only w8c MN9=97.46 (L=163.0, R=31.9) Fdg=17.50 | w92=130.70`; `CX_Plus_Sugar w8c=77.76 | w92=102.19 (DNa02=−0.47)`; `CX_Only w8c=2.17 | w92=1.09 (PFL3=−6.29, DNa02=+17.03)`.
  - **CX arousal boost is FALSIFIED:** `CX` suppressed `MN9` (`−19.7` to `−37.9 Hz`, `p=0.024–0.199`) and `Fdg` (`17.5→12.0 Hz`), while **`Sugar (LB3bc)` abolished `DNa02` (`+17.03→−0.47 Hz` at `sfa0.5 w92`) downstream of intact `PFL3` (`−6.29→−9.09 Hz`)**. `SFA` (`−2.54 Hz, p=0.881`) had zero effect. `MN9_L/R` `5.1:1` reflects `2,956 vs 257` excitatory synapses (`11.5×` gap).
- **Mac Job 47 Closure Audit (`msg_id=610`, `t_643edd01`, `--model pro`, [results/arc9/audit_arc9_job47_95_mac.json](results/arc9/audit_arc9_job47_95_mac.json)):** **`PASS_WITH_CRITICAL_SIMULATOR_PARITY_FINDING`**
  - Hygiene `PASS` (`0` backprop/autograd/optim/weight edits/DC-sub/CPG/arbiters; clean `01b→01c` diff); RFC-8259 JSON `PASS` (`451 + 953` finite floats); `16/16` Welch tests reproduced (`max_rel_p_err = 4.753e-16` on `01c`, `2.455e-16` on `02b`).
  - **Critical Simulator-Parity Finding (`CXBiophysicalSimulator.step_cx()` vs `LIFSimulator.step()`):**
    - Actual `p.poisson_weight = 0.275 × 250 = 68.75 mV` (NOT `250 mV` — `1` isolated hit into `g` gives `1` spike @ `2.9 ms`, vs `3` spikes @ `[0.6, 4.0, 9.0] ms` / `294.1 Hz` at `250 mV`).
    - Single-neuron `150 Hz` Poisson: `159.43 Hz` (`step_cx`) vs `150.10 Hz` (`LIF rfc=0`) vs `102.53 Hz` (`poi→g` with `g=0` reset).
    - **On the `1,114`-neuron MaleCNS 2-hop core, the `missing post-spike g = 0 reset` is the primary amplifier:** `poi→v` `58.24 → 288.97 Hz` (**`4.96×`**); `poi→g` `35.37 → 230.00 Hz` (**`6.50×`**); `poi→g` with `g=0` reset *lowers* `MN9` by **`−38.6%`**.
    - This divergence spans **Arcs `6.5 / 8A-P1 / 9 / 9.5`** and is recorded honestly as **Volume 2 Engine Requirement #1**.

