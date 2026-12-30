# Volume 2 Theory & Pre-Registered Charter — Biophysical Conductance Engine (`COBA`), Electrical Gap Junctions (`ShakB`), Graded Neurons & Embodied VNC Feedback

**Status:** PHASE 1 COMPLETE (`V2.0 + V2.1`, 2026-12-30) — Audited by Mac Job 49 (**`ALL 10 CORE CHECKS PASS`**, `V2.2 / V2.3 = CONDITIONAL_GO`)  
**Branch:** `volume-2` (cleanly branched from frozen Volume 1 tag `v6.0` / `72984df`)  
**Frozen Volume 1 (DO NOT MODIFY):** `src/`, `experiments/arc1..9/`, `results/arc1..9/`, `demo/` (*Window Into the Mind `v6.0`*).  
**Primary Connectomes:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, FIB-SEM) & `FlyWire v783` (`138,639` neurons, TEM).

---

## Why Volume 2 Exists
Volume 1 (`Arcs 1–9.5`, Release `v6.0`) mapped the **physical ceiling of the static point-LIF simulator (`Shiu et al. 2024`)** and ended with a critical parity finding from Mac Job 47: `CXBiophysicalSimulator.step_cx()` omitted the post-spike `g = 0` reset (`4.96–6.50×` downstream gain inflation across Arcs `6.5 / 8A-P1 / 9 / 9.5`). Volume 2 fixes that parity baseline first, then upgrades the biophysics **strictly where Volume 1 broke** — zero per-edge tuning, zero backprop, zero DC subtraction, zero manual CPGs or `if/else` arbiters.

---

## Anti-Cheat Charter (Unchanged From Volume 1)
1. **`@torch.no_grad()` & Zero Backprop:** No autograd, optimizers, or loss gradients anywhere on connectome weights.
2. **Global Biophysical Scalars Only:** Only `g_unit_e`, `g_unit_i`, `g_unit_slow`, `E_e`, `E_i`, `tau_slow`, `g_gap`, and `graded_gain_hz` may vary globally — zero per-edge edits.
3. **Zero DC Subtraction & Zero Arbiters:** Raw population differences only; no hand-coded CPG phase oscillators or `if/else` action switches.
4. **Explicit Toggleable `W_gap`:** Every `ShakB` electrical synapse lives in a separate `W_gap` matrix restricted strictly to literature-documented anatomical pairs (`GF↔TTMn/PSI/GCI`, never silently blended into chemical weights), always paired with a `g_gap = 0` control.

---

## Staged Milestone Ladder

| Milestone | Scope | Pass / Falsification Gate |
|---|---|---|
| **V2.0 — Parity Reset & `COBA` Kernel** | `v2/engine/coba_sim.py` (`CUBA-exact`, `CUBA-legacy`, `COBA`, `graded_mask`, `W_gap`) + `exp_v2_00` + Mac Job 48 rosters | **`GATE_PASS=True` (`700.2 s`):** `0/1000` parity mismatches (`max_abs_diff = 0.0 Hz`), `exc_conservation_diff_syn = 0.0`, `COBA B=64 = 1,453.6 MB (< 2,500 MB)`, `cuba_legacy pop=40.75 Hz` → `cuba_exact 2.49 Hz` → locked **`coba_0.0040` (`1.66 Hz`)**. |
| **V2.1 — Breaking 3 Volume 1 Ceilings** | `exp_v2_01` (dark `EPG`), `exp_v2_02` (closed-loop `0°→180°` & `Sugar→DNa02`), `exp_v2_03` (`ShakB` latency + `DLMn_ab` / `vPR6`) | **`exp_v2_01` `FAIL (0/4)`** (`0.0 Hz` dark without tonic drive). **`exp_v2_02` `PARTIAL (2/4)`** (**`COBA S1 = 17.8°, 16/16 < 45°, p ≤ 1.32e-4`**; `S2 = 67.3° med 31.5°, 9/16 < 45°` bimodal saddle; `Sugar→DNa02` `−95.9% CUBA-exact / −39.5% COBA`). **`exp_v2_03` `SHAKB_PASS=False`** (`TTMn 8.07 ms, p = 8.77e-8` vs `g_gap=0`; **`PSI 134.4 → 8.26 ms [16.3×]`**; **`DLMn_ab P1 161.0 → 29.8 Hz [−81.5%]`**; `vPR6 = 0.0 Hz`). |
| **Phase 1 Gate (`Job 49`)** | Mac M4 (`--model pro`, `msg_id=614`) + local `audit_v2_phase1_verify.py` | **`ALL 10 CORE CHECKS PASS`** (`0` AST/hygiene violations, `20/20` Welch `max_rel_p_err = 5.584e-16`, `10/10 ShakB` pairs match Job 48). **`V2.2 = CONDITIONAL_GO`, `V2.3 = CONDITIONAL_GO`** (`4 GO / 4 CONDITIONAL_GO / 4 NO_GO`). |
| **V2.2 — Graded Optic-Lobe Front-End** *(gated on V2.1)* | Graded `L1/L2/L3` under `COBA` driving `T4/T5 → HS → DNp15` & `LPLC2/LC4` | Clean CW/CCW inversion without losing `Loom` vs `Cloud` vs `Shrink` specificity. |
| **V2.3 — Embodied Physics & `AN` Feedback** *(gated on V2.1/V2.2)* | Isolated `.venv_v2` `MuJoCo` / `NeuroMechFly v2` closing `VNC MNs → body → CS/CO → AN → Brain` | Embodied metrics beat `AN`-silenced & open-loop controls (`p < 0.001`). Conditional `v7.0` Web tab only for Mac `pro` `GO` circuits. |
