# Arc 6.5 Theory & Pre-Registered Charter — True-*Drosophila* Continuous Ring Attractor & Goal-Swap Closed-Loop Navigation

**Status:** CLOSED (2026-12-29 — Audited by Mac Job 37)  
**Primary Connectome:** `FlyWire v783` (`138,639` neurons, Schlegel et al. 2024 `top_nt` sign hygiene, zero synapse-count edits, `min_w = 1` default)  
**Cross-Connectome Reference:** `MaleCNS v1.0` (global EM-density-scaled `w_syn`, zero per-edge edits)  
**Frozen Baselines (DO NOT MODIFY):** Arcs 1–6 (`88fedb4`), `src/neurons.py`, `src/connectome.py`, `README.md`, `paper/`.

---

## Why Arc 6.5 Exists (Direct Response to Arc 6 & Mac Job 35)
Arc 6 proved all 5 true-*Drosophila* CX wiring laws unsupervised in both sexes (`G_6_0 = PASS`) and proved a massive causal `Delta7` contrast (`p = 8.72e-42`), **but fell short of deployable goal-vector navigation** because:
1. Untouched `Connectivity_783.parquet` has `112,609` mislabeled positive `GABA/Glut` edges (incl. `LPsP` `Glut = +1` and `188` `Delta7 → EPG` `Glut = +1` syn) and `832,432` fast-`+1` `DA/OA/5HT` edges, plus `ExR6/ExR5` giant hub traps silencing `EPG`/`PFL3`.
2. Standard `Shiu LIF` (`tau_syn = 5 ms`, zero adaptation) saturated `EPG` to `263 Hz` and collapsed into **4 discrete attractor wells** with a **`154°` dead zone** (`202.7°–356.7°`) and bimodal `GLNO_R` (`3/8` stalled).
3. `DNa02_R` was silenced (`0 Hz`) by real finite-EM `PS059 + LAL051 + LAL046` asymmetry; `FC2_OFF` gave false positives on `DNa02(L − R)` (`r2 = 0.788`) and failed amplitude collapse on `PFL3(R − L)`.
4. Closed-loop `goal = 90°` did not beat `FC2_OFF` (`p = 0.702`), `goal = 0°` diverged to `166.8°`, and Part B lacked pre-training/bitter/no-odor baselines and plastic-freeze discipline.

---

## True-*Drosophila* Biophysical Mechanisms (Zero Mammalian Labels, Zero Weight Edits)
Implemented strictly inside `experiments/arc6_5/cx_biophysics.py` (`CXBiophysicalSimulator(LIFSimulator)` subclass, leaving `src/neurons.py` untouched!):
1. **Whole-Brain `NT_HYGIENE` (separate CSR copy):** Flips mislabeled positive `GABA/Glut` edges to inhibitory (`-1`), mutes non-ionotropic `DA/OA/5HT` fast EPSPs to `0`, and documents `9/85` `FC2` serotonin cells explicitly.
2. **`Slowpoke` (`dSlo`/`dSK`) Spike-Frequency Adaptation (`SFA`) on `EPG`:** Outward `K⁺` adaptation current (`tau_sfa`, `delta_sfa` calibrated by Mac Job 36) to pull `EPG` into physiological `25–100 Hz` rates and flatten the 4-well dead zone into a continuous 360° ring.
3. **Slow *Drosophila* `GluClα` Inhibitory Decay on `Delta7 → EPG`:** Split inhibitory synaptic channel (`tau_glucl > 5 ms`, exact zero-edit conservation `< 1e-4`) matching metabotropic/slow `GluClα` kinetics.
4. **Physiological Near-Threshold `PFL3` Resting Baseline (`v_rest_pfl3`):** Informed by Mac Job 36 & *Mussells Pires / Westeinde Nature 2024* (if required to keep bilateral `PFL3` active under `NT_HYGIENE`).

---

## Pre-Registered 4-Stage Pass/Fail Ladder (Updated Post-`G_6_5_0` / `task-5530`)

| Gate | Stage | Pass Criterion |
|---|---|---|
| **`G_6_5_0`** | **Biophysics Blueprint & `MaleCNS` Replication** (Mac Job 36, `pro` + `task-5526`/`5530`) | **COMPLETE (`PARTIAL/BLUEPRINT`):** Diagnosed `v783` TEM `1.91×` `EPG→EPG` wedge asymmetry vs `MaleCNS` `1.347×` (`0/192` dark persistence configs hit `max_err < 35°`); discovered **10/10-seed `180°`-antiphasic baseline** under `FC2_UNIF/SHUF`; proved `v783` CX subnetwork `DNa02 min_r2=0.840 / mean=0.912` (`FC2_OFF` collapsed `96.3%`); and discovered **whole-brain zero-clamp (`NoClamp`)** `NT_HYGIENE + Slowpoke SFA` wakes both `DNa02_L/R` (`task-5530`). |
| **`G_6_5_1`** | **Whole-Brain Ring Dynamics, Darkness Drift Audit & `GLNO` Rotation** (`exp_a6_5_01_nt_hygiene_ring.py`) | Compares `NoClamp` vs `ExR6/ExR5` Clamp under `NT_HYGIENE + Slowpoke SFA (120 ms, 0.5 mV)` across all 8 headings (`0°..315°`, `B=64`): `late_R ≥ 0.45`, causal `Delta7` ablation collapse (`p < 0.001`), honest reporting of **TEM-asymmetry darkness drift** (mean/max `|err|`, peak Hz, per-heading wells), AND `GLNO_L` vs `GLNO_R` vs `Control_0Hz` (`B=24`, `800 ms`) reporting exact stalled-lane count (`|Δθ| < 30°`) and `both-vs-ctrl` Welch `p`. |
| **`G_6_5_2`** | **Zero-Clamp Bilateral `DNa02/PFL3` Goal Steering + Matched `min_w = 5` Audit** (`exp_a6_5_02_bilateral_goal_steering.py`) | **Zero hub clamping (`NoClamp`)**, `v_rest = -52.0 mV`, `NT_HYGIENE (mute_fc2_5ht=False) + SFA (120, 0.5)`: across ALL 4 goals (`0°, 90°, 180°, 270°`), `DNa02(L − R)` & `PFL3(R − L)` achieve `r2_free ≥ 0.65` with **positive `sinA`** (`p < 0.05`), BOTH `DNa02_L` & `DNa02_R` active (`mean > 5 Hz`), `PFL2` peak error logged, AND **`FC2_OFF` collapses / `FC2_UNIFORM` & `FC2_SHUF` invert negative (`sinA < 0` vs `sinA_goal > 0`)** — testing the real Mac Job 36 antiphase-override law rather than naive `amp < 35%`. Includes `mute_fc2_5ht=True` sensitivity check and **matched apples-to-apples `min_w = 5` vs `min_w = 1`** comparison. |
| **`G_6_5_3`** | **Zero-Clamp Lit-Arena Paired Goal-Swap Closed-Loop & Controlled Conflict Safety** (`exp_a6_5_03_goal_swap_closed_loop.py`) | **Zero hub clamping (`NoClamp`)**, **lit-arena** (`EPG` sun-compass landmark locked to live body heading `θ_fly(t)`, `120 Hz`, `κ = 3.0`), **ZERO DC subtraction**. Because Stage 2 & `task-5632` showed all 6 direct `PFL3 → DN` pairs are drowned by non-CX background (`DNa02` `+51 to +73 Hz` unilateral offset even at `FC2 = 0 Hz`), Part A drives heading primarily from raw **`PFL3(R − L)`** (`k_turn = 35.0 deg/s/Hz`) alongside an **honest raw `DNa02(L − R)` comparison run** (`k_turn = 2.5 deg/s/Hz`) documenting the unilateral spin: (1) **Paired `0° vs 180°` goal-swap** from IDENTICAL `90°` & `270°` starts reverses turn direction and converges significantly better than `FC2_OFF`, `FC2_UNIFORM`, & `Open_Loop` (`p < 0.01`, `|err| < 35°`); (2) Cardinal/dead-zone `90°` & `270°` goals tested honestly against `+14.4%` `FC2→PFL3_R` TEM asymmetry; (3) Part B verifies `PAM/PPL1` spiking under `NT_HYGIENE`, pre-training `lh1/lh2` & no-odor bridge baseline, **Sugar (`lh1`) vs Bitter (`lh2`) learning (`p < 0.01`)**, **frozen plasticity during test**, post-shadow `EPG` recovery `R ≥ 0.45` in BOTH `noshadow` & `shadow`, intact recall (`p > 0.05`), and `MBON → FB` bridge delta vs no-odor baseline. |

---

## Final Verdicts (Closed 2026-12-29 — Audited by Mac Job 37)

| Gate / Scope | Final Verdict | Key Evidence |
|---|---|---|
| **`G_6_5_0`** | **`PARTIAL / BLUEPRINT`** | Mac Job 36 (`182.54 s`): `v783` `1.91×` vs `MaleCNS` `1.347×` wedge asymmetry; `task-5530` whole-brain `NoClamp` breakthrough. |
| **`G_6_5_1`** | **`FAIL`** | `272.09 s` RTX: Dark `NoClamp` collapsed (`R=0.107, D7=0.01 Hz`); `Clamp` hit `~84°` well (`R=0.272`, `GLNO_L p=0.969`, `3/16` stalled); causal `Delta7` contrast held (`p=8.73e-24`). |
| **`G_6_5_2`** | **`FAIL` (`DNa02`) / `PASS` (`PFL3+PFL2`)** | `454.17 s` RTX + `155.7 s` 6-DN probe: `PFL3` `r²=0.810–0.899` (`p≤0.011`), `PFL2err=3.0°–23.2°`, all 3 `FC2` controls collapsed (`0.00–0.06 Hz`). `DNa02` drowned by `+55 to +73 Hz` unilateral `L>R` DC offset. |
| **`G_6_5_3`** | **`PARTIAL` (`5/7` checks)** | `1066.31 s` RTX (`part_a=562.82 s, part_b=503.42 s`): Paired `0° vs 180°` swap reversed cleanly (`p=1.94e-10 / 5.18e-6`); `g0=27.3°` beat all 3 controls (`90.0°, p=1.03e-13`) & raw `DNa02` (`74.4°, +420.5°` spin); `g90=24.7°`, `g270=82.7°` (`v783` TEM-specific `+14.4%` `FC2→PFL3_R` bias, flipped `-3.38%` in `MaleCNS`). Part B: `lh1 +0.42 Hz (p=1.05e-5)`, `DNp01_L=221.8 Hz (p=4.14e-15)`, `DNp04_L=313.5 Hz (p=6.93e-18)`, `EPG R=0.833 vs 0.831 (p=0.596)`, `lh1` recall `p=0.422`. |
| **Mac Job 37** | **`PASS_WITH_PARITY_NOTES` / `PASS_WITH_FLAGS`** | [mac_arc6_5_redteam_audit.json](results/arc6_5/mac_arc6_5_redteam_audit.json) (`47,833 B`): `0` backprop/edits/DC-sub; `cross_sex_asymmetry_verdict = SPLIT`; 8 caveats logged verbatim in [ARC6_5_Master_Lab_Log.md](ARC6_5_Master_Lab_Log.md). |
| **Web App** | **`NO-GO` (raw `DNa02`/dark-nav) / `CONDITIONAL GO` (lit `PFL3` showcase)** | Do **not** deploy raw `DNa02` or dark-navigation autopilot. Deployable only as an honestly labeled lit-arena `PFL3`-readout showcase disclosing `goal=270°`, `DNa02` spin, dark failure, null `lh2`, silent `MN9`, and `FB1H` confound. |
