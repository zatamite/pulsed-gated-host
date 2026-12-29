# Arc 6 Theory & Pre-Registered Charter — Central Complex (`CX`) Compass & Goal-Vector Steering

**Status:** CLOSED (2026-12-29 — Mac Job 35 Red-Team Audit Archived)  
**Primary Connectome:** `FlyWire v783` (`138,639` neurons, untouched `W_csr`, `min_w = 1` default)  
**Cross-Connectome Reference:** `MaleCNS v1.0` (Mac M4 CPU)  
**Frozen Baselines (DO NOT MODIFY):** Arcs 1–4.5 (`Preprint v2.1`, `Release v4.1 @ 10810df`), Arc 5 (`c5dc195`), Arc 5.5 (`e6e9f5c`), `src/neurons.py`, `src/connectome.py`, `README.md`, `paper/`.

---

## Core Scientific Question
Can the **untouched** `FlyWire v783` Central Complex (`CX`) sustain a localized heading bump, integrate angular velocity inputs, compute a sinusoidal steering signal comparing heading (`EPG`) to goal (`FC2`), and steer a closed-loop virtual fly onto its goal heading purely through real spiking connectome pathways — **with zero hand-wired ring weights, zero backprop, and zero behavioral shortcuts**?

## True-*Drosophila* Ground Rules (Non-Negotiable)
1. **Zero backprop / zero autograd:** All GPU simulations run strictly under `@torch.no_grad()`.
2. **Zero connectome weight edits:** `W_csr` is unmodified (`min_w = 1` baseline; `min_w = 5` tested only as an explicit separate comparison audit in Stage 2).
3. **Zero behavioral or geometric shortcuts:** No hand-coded `"if angle > 0 turn left"` or synthetic ring-weight matrices. `EPG` heading angles, `PEN_a` CW/CCW groups, and `FC2` goal phases are extracted **unsupervised** from real anatomy (Mac Job 33) and used solely to encode external sensory/goal Poisson stimuli and decode population activity.
4. **No mammalian nomenclature or substitutes:** All biophysics, receptors, and cell types stay strictly *Drosophila* (`EPG`, `Delta7` Glut/GluClα, `PEN_a(PEN1)`, `PEN_b(PEN2)`, `PEG`, `GLNO`, `FC2A/B/C`, `PFL3`, `PFL2`, `hDeltaB`, `DNa02`).
5. **Exact `v783` cell-type names:** `PEN_a(PEN1)` (`20`), `PEN_b(PEN2)` (`22`), `EPG` (`47`), `Delta7` (`42`: `41 Glut, 1 ACh`), `PEG` (`20`), `GLNO` (`4`), `PFL3` (`24`: `12L/12R`), `PFL2` (`12`: `6L/6R`), `FC2A` (`17`), `FC2B` (`28`), `FC2C` (`40`), `hDeltaB` (`18`), `DNa02` (`2`: `1L/1R`), `ER*` (`278`).
6. **Mandatory RTX runtime reporting:** Every GPU run states estimated RTX 5070 Ti wall time before launch and logs actual elapsed wall time after completion.

---

## Pre-Registered 4-Stage Pass/Fail Ladder

| Gate | Stage | Hardware | Pass Criterion |
|---|---|---|---|
| **`G_6_0`** | **CX Ring-Phase Atlas & 5 Wiring Laws** (`audit_arc6_cx_ring_topology_mac.json`) | Mac M4 CPU (`Job 33`) | Unsupervised `EPG` ring embedding recovers: (a) local `EPG↔EPG` excitation (`cos(Δθ) > 0`), (b) `Delta7` input–output phase opposition near `180°`, (c) opposite-shift `PEN_a` hemispheres (`CW` vs `CCW`), (d) opposite-sign `PFL3_L` vs `PFL3_R` `EPG–FC2` phase offsets (`~±90°`), (e) antiphasic `PFL2` (`~180°`); replicated in `MaleCNS v1.0`. |
| **`G_6_1`** | **Self-Sustaining `EPG` Ring Attractor & `PEN_a` Rotation** (`exp_a6_01_epg_ring_attractor.py`) | RTX 5070 Ti (`138,639` neurons) | After `200 ms` cue + `1,000 ms` cue-off darkness (spatially uniform tonic drive only): final-`500 ms` mean Rayleigh `R ≥ 0.40` & circular error `< 30°` across all 8 headings (`p < 0.01` vs `Delta7`-ablated control), **AND** `PEN_a` CW vs CCW drive rotates bump in opposite angular directions (`|Δθ_CW − Δθ_CCW| ≥ 45°`, opposite signs, `p < 0.01`). |
| **`G_6_2`** | **Sinusoidal Goal-Vector Steering (`FC2 + EPG → PFL3 → DNa02`)** (`exp_a6_02_pfl3_goal_steering.py`) | RTX 5070 Ti (`138,639` neurons) | `DNa02(L − R)` fits `A · sin(θ_goal − θ_heading)` with `R² ≥ 0.70` (correct left/right sign matching `100%` contralateral `PFL3→DNa02` anatomy, `p < 0.01`), `PFL2` peaks antiphasically near `180°`, goal shift (`90°`, `180°`) shifts turning curve accordingly, and both `FC2`-off and `FC2`-shuffled controls collapse (`R² < 0.25`). Also reports `min_w = 5` vs `min_w = 1` CX tiny-hairs comparison. |
| **`G_6_3`** | **Closed-Loop Virtual-Fly Navigation & Conflict/Memory Safety** (`exp_a6_03_cx_closed_loop_navigation.py`) | RTX 5070 Ti (`138,639` neurons) | Closed-loop `DNa02 → ω(t) → PEN_a → EPG → PFL3 → DNa02` autonomously aligns from `±90°` & `±135°` starts to mean `|error| < 25°` (`p < 0.01` vs `FC2`-off & open-loop controls); mid-flight looming shadow triggers escape DN while post-shadow `EPG` compass recovers (`R ≥ 0.40`) and trained `KC → MBON` Sugar memory stays intact (`p > 0.05` vs no-shadow). |

---

## Compute Split (PC RTX + Mac M4 Ethernet)
- **Mac Job 30 (DONE):** Baseline `v783` vs `MaleCNS v1.0` CX inventory, signed connectivity, `MBON→CX` bridges, giant inhibitory hub trap screen (`6` in `v783`, `14` in `MaleCNS`; `PFL3→DNa02` `100.00%` contralateral with `0` ipsilateral edges in both brains).
- **Mac Job 33 (DISPATCHED):** Unsupervised `EPG`/`FC2`/`PFL3`/`PEN_a`/`Delta7`/`PFL2` ring-phase atlas, 5 wiring laws, CX `min_w = 5` tiny-hairs audit, and CPU CX-subnetwork LIF pre-calibration (`v783` + `MaleCNS`).
- **Mac Job 34 (Parallel w/ Stage 1 RTX):** Deep `MBON→FB→FC2/hDeltaB` + `LPLC2/LC4→CX/LAL` bridge atlas & `MaleCNS v1.0` CPU CX simulation replication.
- **Mac Job 35 (Close-Out):** Independent red-team code/data/science audit across all `experiments/arc6/*.py` and `results/arc6/*.json`.

---

## Known Biological Limits to Disclose Honestly
- Point-LIF lacks dendritic cable decay and compartmental coincidence detection (though `PFL3` receives `FC2` and `EPG` at distinct dendritic arbors — FB vs PB — which we monitor closely in Stage 2).
- `Delta7` is `41 Glut / 1 ACh` in `v783`; `Glut` is modeled as inhibitory (GluClα) matching Shiu et al. (2024).
- `FC2` contains `9/85` serotonin-labeled neurons (`FC2A: 4`, `FC2B: 2`, `FC2C: 3`); their exact sign treatment in `Connectivity_783.parquet` is explicitly audited in Mac Job 33.
- Electrical gap junctions (e.g., inside `EB`/`PB` or descending steering pathways) are absent from EM chemical synapse tables.

---

## Final Gate Scoreboard & Honest Summary (2026-12-29)

| Gate | Stage | Verdict | Key Quantitative Result |
|---|---|---|---|
| **`G_6_0`** | CX Ring-Phase Atlas & 5 Wiring Laws (`v783` + `MaleCNS v1.0`) | **PASS** | All 5 true-*Drosophila* CX laws conserved unsupervised across female TEM & male FIB-SEM (`EPG↔EPG R=0.861/0.887`, `Delta7=-178.9°/-179.9°`, `PEN_a PB→EB +64.8°/-64.3°`, `PFL3_L/R +72.6°/-77.8°`, `PFL2 -176.0°/+178.9°`). |
| **`G_6_1` (raw)** | Untouched Whole-Brain `EPG` Attractor | **FAIL** | `2,420`-neuron reverberation drove `ExR6/ExR5` (`-906k` drive), silencing `42/47` `EPG` cells while mislabeled `LPsP` (`Glut=+1`) locked all 8 headings to `142.3°` (`err=89.8°, D7=0.5 Hz`). |
| **`G_6_1b` (`ExR6/5` clamp)** | Whole-Brain `Delta7` Attractor & `GLNO` Rotation | **PARTIAL** | **Causal `Delta7` proof:** intact `R=0.521, err=30.4°` (`0.4°` over `30°`) vs ablated `R=0.079, err=90.0°` (`p=8.72e-42, d=+5.90`). **`GLNO_L/R` push–pull rotation:** `+169.9° vs -123.9°` (`293.8°`, `p=4.01e-5`) vs ctrl `-0.8°`. |
| **`G_6_2` (raw)** | Raw Whole-Brain `DNa02` Steering + `min_w=5` | **FAIL** | `ExR6/ExR5` crushed `PFL3` (`0–1.3 Hz`) and hijacked `DNa02_L` (`+124 Hz` offset; `FC2_OFF r2=0.655`). `DNa02_R=0 Hz` due to real finite-EM `PS059+LAL051+LAL046` asymmetry (`-36,744` net). Shaving `min_w=5` (raw vs raw) collapsed amplitude **`9.77×` free / `5.03×` sin** (`26.9→2.7 Hz`; `13.5×` was vs clamped arm, flagged by Mac Job 35). |
| **`G_6_2b` (`ExR6/5` clamp)** | 4-Goal Bilateral `PFL3(R − L)` Steering | **PARTIAL** | `goal=0°/90°/180°` all significant (`r2_free=0.933/0.798/0.894`, `p≤0.031`; `goal=180° sin=0.891, ph=-2.9°`). `FC2_OFF` & `FC2_SHUF` inverted `180°` (`sinA=-5.6/-5.5 Hz`). Bonus `NT_HYGIENE` woke `DNa02_R→10.6 Hz` and hit `PFL2_err=3.1°`. |
| **`G_6_3`** | Closed-Loop Navigation & Conflict Safety | **PARTIAL / MIXED** | `goal=90°` reduced error `+72.3°` (`40.2°` vs `Open_Loop=89.3°, p=6.6e-9`; starts `<90°` hit **`+5.9°/+6.1°`** error in `<400 ms`; `FC2_OFF=44.3°, p=0.702`). `goal=0°` diverged to `166.8°` well (`|err|=145.3°`). **Conflict safety:** `DNp01=159.3 Hz, DNp04=312.3 Hz`, post-shadow `EPG` **unperturbed** (`R=0.339 vs 0.342, p=0.173`), Sugar valence **intact** (`p=0.488`), live `FB1H/FB4X/MBON09/hDeltaB` bridge activity confirmed. |
