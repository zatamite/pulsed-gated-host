# Arc 7 Theory & Pre-Registered Charter — High-Gain Real Connectome Behaviors (`7A`, `7B`, `7C`)

**Status:** CLOSED (2026-12-29)  
**Primary Connectome:** `FlyWire v783` (`138,639` neurons, zero per-edge weight edits, `@torch.no_grad()`, zero backprop)  
**Cross-Sex Reference:** `MaleCNS v1.0` (`164,587` neurons, FIB-SEM)  
**Frozen Archives (DO NOT MODIFY):** `src/neurons.py`, `src/connectome.py`, Arcs 1–6.5 (`6e05fee`).

---

## Why Arc 7 Exists
Arcs 6 & 6.5 (`6e05fee`) proved honestly that `PFL3 → DNa02` (`~2–3%` synaptic share) gets drowned by whole-brain non-CX background noise in a bare single-compartment LIF, while `FC2 → PFL3_R` has a `v783`-specific `+14.41%` TEM asymmetry. Rather than faking DC-offset subtraction or rewriting past arcs, **Arc 7 tests three *high-gain, heavily wired* real *Drosophila* sensorimotor circuits** — and wires into *Window Into The Mind* **strictly** what passes honest zero-shortcut testing:

1. **7A — Hunger, Satiety & Odor-Primed Feeding (`GRN + MBON → SEZ → MN9`)**
2. **7B — Winner-Take-All Grooming Hierarchy & Looming Interrupt (`JO / BM_InOm / Bristles → aBN/aDN/DNg11-12` vs `LPLC2/LC4`)**
3. **7C — Pixel-to-Optomotor Course Stabilization (`Pixels → T4/T5 Shunting → HS/VS → DNp15 / Neck Motor`)**

---

## Pre-Registered Pass/Fail Ladder

| Gate | Subsystem | Pass Criterion |
|---|---|---|
| **`G_7_0`** | **Mac Job 38 Blueprint** (`--model pro`, zero RTX) | Verified `v783` & `MaleCNS v1.0` rosters (`root_id`-checked against `Completeness_783.csv`), NT-hygiene audit, exact synaptic shares onto target DNs/MNs, and CPU subnetwork pre-calibration for 7A, 7B, and 7C. |
| **`G_7A`** | **Hunger, Satiety & Odor-Primed Feeding** (`exp_a7_01_feeding_satiety_odor_mn9.py`) | Monotonic `Sugar_GRN → MN9` dose-response (`r ≥ 0.90`); significant `Bitter_GRN` AND real `ISN`/`Hugin` satiety suppression of `MN9` (`p < 0.001`); looming shadow (`LPLC2+LC4`) triggers escape (`DNp01/DNp04`) during active feeding; honest frozen-plasticity test of learned `lh1` vs `lh2` `MBON → SEZ` priming of sub-threshold `Sugar_GRN → MN9`. |
| **`G_7B`** | **Grooming Hierarchy & Looming Interrupt** (`exp_a7_02_grooming_hierarchy_interrupt.py`) | Distinct mechanosensory recruitment (`JO` antennal vs `BM_InOm` eye vs head bristles → `aBN/aDN/DNg11/DNg12`); simultaneous `Antenna + Eye` winner-take-all hierarchy with causal inhibitory-interneuron ablation (`p < 0.01`); `LPLC2+LC4` looming shadow interrupts active grooming (`DNp01/DNp04` fires + significant grooming DN suppression). |
| **`G_7C`** | **Pixel-to-Optomotor Course Stabilization** (`exp_a7_03_pixel_optomotor_hs_dn.py`) | Pixel-driven `CW` vs `CCW` vs `Flicker` stimuli through Arc 5.5 `T4/T5` shunting drive bilateral `HS (HSN/HSE/HSS)` directional inversion (`p < 0.001`, flicker flat); honest bilateral readout of top Job 38 downstream DN (`DNp15`/etc.) & neck motor (zero DC subtraction); closed-loop optomotor drift stabilization (`p < 0.01` vs Open-Loop & `T4/T5`-ablated control). |
| **`G_7_AUDIT`** | **Close-Out Red-Team Audit** (Mac `pro` Jobs 38–40 + local `audit_arc7_closeout_verify.py`) | AST zero-backprop, zero weight-edit, zero DC-subtraction hygiene audit + JSON/stats verification + cross-sex `MaleCNS` summary + strict no-BS **Web App Feature Gate List** before any `demo/` C++/JS edits. |

---

## Final Verdicts (Closed 2026-12-29)

| Gate | Verdict | Key Evidence |
|---|---|---|
| **`G_7_0`** | **`PASS`** | Mac Jobs 38 (`3.91 MB`), 39 (`1.46 MB`), 40 (`1.26 MB`): verified `v783` + `MaleCNS v1.0` rosters, bilateral eye symmetry `cos(u)=0.99871, cos(v)=0.99879`, 3-hop loom→`MN9` circuit (`97.9%` rescue). |
| **`G_7A`** | **`PARTIAL` (`3/5`)** | `706.76 s` RTX: `LB3bc→MN9` `r=0.9486, ρ=1.0000` (vs `RAW r=0.2170`); `Bitter LB1ad 200 Hz` **`-94.7%` (`p=3.67e-9`)**; **Looming→`MN9` `-88.6%` (`69.4→7.9 Hz, p=1.27e-13`)**; nulls: `ISN` (`p=0.104`), `Hugin` (`p=0.860`), `OdorPrime` (`p=0.700`). |
| **`G_7B`** | **`3/4` bio PASS** *(literal `FAIL`)* | `161.76 s` RTX: `Eye BM_InOm→aDN1=98.1 Hz`, `Ant JO→DNg11=9.4 Hz`; **18-neuron cross-inh ablation disinhibits `aDN1 p=1.20e-17, aDN2 p=2.80e-6, DNg12 p=1.82e-17`**; **Looming interrupts `aDN1` (`2.2→0.0 Hz, p=3.32e-7`)**. Literal `FAIL` reflects inverted script assumption (`JO > Eye` on `aDN1`). |
| **`G_7C`** | **`PARTIAL` (`3/4`)** | `455.63 s` RTX: Bilateral pixel **`HS(R−L)` inversion `CW +2.58 vs CCW -17.62 Hz (p=5.23e-13, d=16.19)`**; `HS` CL `58.04 °/s` (`+3.3%, p=7.90e-5` vs Open & `T5`-ablated); `DNp15` CW-only (`DNp15_L=0.0 Hz` TEM `-52.94%` asym). |
| **`G_7_AUDIT`** | **`PASS`** | [arc7_closeout_audit.json](results/arc7/arc7_closeout_audit.json): **`7 GO`, `1 CONDITIONAL_GO`, `6 NO_GO`** for `Window Into The Mind v5.0`. |
