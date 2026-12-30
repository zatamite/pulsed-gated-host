# Arc 8 Theory & Pre-Registered Charter — Full `MaleCNS v1.0` Brain + VNC, Cross-Sex Symmetry Closure & Courtship Song (`8A`, `8B`, `8C`, `8D`)

**Status:** CLOSED (2026-12-30)  
**Primary Connectome:** `MaleCNS v1.0` (`164,587` traced neurons across **Brain + Ventral Nerve Cord**, `211,577` annotation rows, `815` motor neurons: `708 vnc_motor` + `107 cb_motor`; FIB-SEM)  
**Cross-Sex Reference:** `FlyWire v783` (`138,639` brain-only neurons, TEM — Arcs 1–7 frozen baseline)  
**Zero-Cheat Rules:** Zero backpropagation, `@torch.no_grad()`, zero per-edge weight edits, zero DC-offset subtraction, zero hand-coded CPGs or `if/else` action arbiters.  
**Frozen Archives (DO NOT MODIFY):** `src/neurons.py`, `src/connectome.py`, Arcs 1–7 (`e036c82`), *Window Into the Mind `v5.0`* (`29b6f64` / `gh-pages 78bb43b`).

---

## Why Arc 8 Exists (And Why `MaleCNS v1.0`)

Up through Arc 7 (`e036c82`), every whole-brain simulation ended at the **neck** (`DNp01`, `DNp04`, `DNa02`, `DNg11`, `aDN1`, `MN9`) because `FlyWire v783` lacks a Ventral Nerve Cord. Furthermore, two headline Arc 6.5 / 7C failures pointed specifically at `v783` TEM asymmetry:
- `FC2 → PFL3_R`: `+14.41%` bias in `v783` vs `-3.38%` (`p = 0.8625`) in `MaleCNS v1.0`.
- `DNp15` (HS target): `-52.94%` input asymmetry in `v783` (`DNp15_L = 0.0 Hz`) vs `-12.97%` in `MaleCNS v1.0`.

Local `data/malecns_v1/body-annotations-male-cns-v1.0-minconf-0.5.feather` provides the **full adult male CNS** (Brain + VNC + native `assignedOlHex1/2` optic coordinates + `fruDsx` / `dimorphism` labels), including:
- `13,161` `vnc_intrinsic`, `6,370` `vnc_sensory`, `1,846` `ascending_neuron`, `1,314` `descending_neuron`, `708` `vnc_motor`, `107` `cb_motor`.
- Verified key types: `DNa02 (2)`, `DNp01 (2)`, `DNp15 (2)`, `DNp09 (2)`, `MDN (4)`, `MN9 (2)`, `TTMn (2)`, `DNg11 (6)`, `DNg12* (42)`, `DNg62/aDN1 (2)`, `PFL3 (24)`, `FC2 (92)`, `EPG (46+4)`, `Delta7 (42)`, `LPLC2 (185)`, `LC4 (126)`, `HSN/HSE/HSS (6)`, `DLMn (10)`, `DVMn (14)`, `Tr flexor/extensor MN (46)`, `b1/b2/i1/i2 MN (8)`.
- Verified male courtship song pathway (`fruDsx`: `2,611 fru_high`, `193 coexpress_high`, `138 dsx_high`; `dimorphism`: `1,258 male-specific`): `pC1 (156)`, `pIP10 (2)`, `pMP2 (2)`, `vPR6 (8)`, `dPR1 (2)`, `vMS (38)`.

---

## Mandatory Physical Limits Logged Upfront

1. **Missing `ShakB` electrical gap junctions:** `GF (DNp01) → TTMn` takeoff is strongly electrical in real *Drosophila*. Chemical-only point-LIF may under-drive or miss `TTMn`; Job 42 quantifies the exact chemical share upfront, and we never fudge chemical weights to hide gap junctions.
2. **No muscle/load biomechanics or CPG oscillators:** Motor-neuron spike rates measure *command recruitment and selectivity* (`T1` vs `T2/T3`, `DLMn/DVMn/TTMn`, `b1/b2/i1/i2`), not realistic wingbeat frequency or walking step phasing.
3. **`min_w = 5` vs `min_w = 1` ("tiny hairs") bottleneck check:** Before GPU sweeps, audit whether pruning 1–4 synapse edges clips thin `DN → VNC → MN`, `pIP10/pMP2 → wing MN`, or optic-lobe bridges (coarse-riverbed sufficiency audit, matching Arc 4.5 / Arc 5).
4. **Honest negative results stand:** If `DNa02` still spins or `TTMn` fails in `MaleCNS v1.0`, that settles the question as a **point-LIF / missing-biophysics limit**, not a microscope defect.

---

## Pre-Registered Pass/Fail Ladder

| Gate | Subsystem | Hardware | Pass Criterion |
|---|---|---|---|
| **`G_8_0`** | **Mac Job 42 Blueprint & `min_w` VNC Audit** (`--model pro`) | Mac M4 (0 RTX) | Verified `MaleCNS v1.0` `bodyId`-checked rosters for `8A/8B/8C/8D`, `NT_HYGIENE` audit, `min_w=1` vs `min_w=5` audit on `DN → VNC → MN` & `fruDsx → wing MN` bottlenecks, `GF → TTMn` chemical vs missing-`ShakB` inventory, `assignedOlHex1/2` bilateral eye mirror symmetry check, and exact `P1` (`pC1*` `fru+ dsx+` coexpress) subset IDs. |
| **`G_8A`** | **Cross-Sex Symmetry Verdict** (`exp_a8_01_malecns_cx_and_optomotor.py`) | PC RTX 5070 Ti | Zero-edit `NT_HYGIENE + Slowpoke SFA` on `MaleCNS v1.0`: **(i)** `CX PFL3 → DNa02` (`0/90/180/270°` + `0° vs 180°` swap) — test whether `goal=270°` & raw `DNa02` DC offset vanish relative to `v783`; **(ii)** Bilateral pixel `T4/T5` shunting `→ HS → DNp15` (`CW`, `CCW`, `Flicker`) — `PASS` if **`DNp15(R−L)` truly inverts sign (`CW > 0`, `CCW < 0`, `p < 0.001`)** with small flicker bias. |
| **`G_8B`** | **Brain → VNC → Real Motor Neurons** (`exp_a8_02_vnc_escape_groom_loco.py`) | PC RTX 5070 Ti | **(i)** Escape (`LPLC2+LC4 → DNp01/04 → TTMn/DLMn/DVMn` + leg inhibition); **(ii)** Grooming (`BM_InOm → aDN1`, `JO → DNg11/12 → T1` vs `T2/T3` leg MNs — `PASS` requires `T1` selectivity, `p < 0.001`); **(iii)** Locomotion state separation (`P9/DNa02` vs `MDN` vs `DNp09` freeze at `T1/T2/T3` MN pools, zero manual CPGs). |
| **`G_8C`** | **Unified Action Selection & Ascending Feedback** (`exp_a8_03_unified_action_selection_an.py`) | PC RTX 5070 Ti | Single unified Brain+VNC network (zero `if/else` arbiters): **(i)** Pairwise conflicts (`Sugar` vs `Bitter`, `Sugar` vs `Loom`, `Eye` vs `Ant` dust, `Eye` vs `Loom`, `Walk` vs `Freeze/MDN`, `Courtship` vs `Loom`, `Sugar` vs `Learned Odor`) read out at **real motor neurons**; **(ii)** `vnc_sensory → ascending_neuron (AN)` feedback modulates brain state (`p < 0.01` vs AN-silenced control). |
| **`G_8D`** | **Sex-Specific Male Courtship / Wing-Song Circuit** (`exp_a8_04_malecns_courtship_song.py`) | PC RTX 5070 Ti | Drive verified `fru+/dsx+` `P1/pC1` (& visual `LC10a` if mapped by Job 42) → `pIP10 / pMP2` → `vPR6 / dPR1 / vMS` → wing motor neurons (`b1/b2/i1/i2`, `DLMn/DVMn`): **(i)** unilateral/bilateral wing MN recruitment vs baseline (`p < 0.001`), **(ii)** causal `pIP10`/`pMP2` silencing suppresses song MNs (`p < 0.001`), **(iii)** `LPLC2+LC4` predator loom interrupts active courtship (`DNp01/04` up, `pIP10/vPR6/song MNs` down, `p < 0.001`), **(iv)** verify `min_w=1` vs `5` stability. |
| **`G_8_AUDIT`** | **Close-Out Red-Team Audit & `v6.0` Web Gate List** | Mac M4 `pro` + local | AST zero-backprop/zero-edit/zero-DC audit, JSON/stats verification, honest failure disclosure, and strict **`GO / CONDITIONAL_GO / NO_GO` gate list** for adding a **separate `MaleCNS Brain+VNC` tab** in *Window Into the Mind `v6.0`* (keeping `v5.0` `v783` tab frozen & intact). |

---

## `Window Into the Mind v6.0` Target Plan (Conditional on `8A/8B/8D` Gates)

- **Keep existing `FlyWire v783` `v5.0` tab frozen and intact** (zero regressions).
- **Add a separate `MaleCNS Brain+VNC` tab** shipping **strictly** the `GO` circuits from `results/arc8/arc8_closeout_audit.json` (candidate features: bidirectional `Optomotor DNp15`, `Brain → VNC → Motor Neuron` escape/grooming/loco readouts, and `P1/pC1 → pIP10 → wing MN` courtship song with looming interrupt).
- **No-BS Exclusion Rule:** Any `NO_GO` circuit (e.g., `DNa02` spin, under-driven chemical-only `TTMn`, noisy `AN` feedback) stays **excluded** from live autopilot and is documented honestly.

---

## Final Verdicts (Closed 2026-12-30)

| Gate | Verdict | Key Evidence |
|---|---|---|
| **`G_8_0`** | **`PASS`** | Mac Job 42 (`904 KB`, `43.0 s`): `164,587` traced, `24.62M` `NT_HYGIENE` `min_w=1` vs `6.24M` `min_w=5` (`48` bottlenecks `>25%` loss), `L3_L 880/880` recoverable, `47` canonical `P1_strict`, `GF→TTMn=90` chem syn (`ShakB` documented). |
| **`G_8A`** | **`PARTIAL` (`4/6`)** | `633.0 s` RTX: **FIB-SEM completely rescues raw `CX PFL3→DNa02`!** `FC2=0` DC **`+0.04 Hz`** (vs `v783` `+55 to +73 Hz`), all 4 goals pass `PFL3 r²=0.961–0.987` & raw `DNa02 r²=0.804–0.975`, `0° vs 180°` swap `p=5.47e-5 / 3.32e-3` (contralateral sign exact). Optomotor modulates strongly (`HS +60.5 Hz, DNp15 +47.2 Hz`, `DNp15_L` alive at `41.1 Hz`) but keeps `R>L` bias from intrinsic `T5a` asym (Mac Job 43). |
| **`G_8B`** | **`PARTIAL` (`4/5`)** | `281.9 s` RTX: Escape `GF=408.0 → TTMn=81.0 Hz (p=4.40e-19)` (chemical-only; `ShakB` caveat); `Ant JO → T1=25.24 vs 6.12 Hz (4.13×, p=5.89e-26)`; `Eye BM_InOm → T1=10.50 vs 3.56 Hz (2.95×, p=0.0112)`; `DNa02_L vs R` lateralizes `T1_leg (L−R)` `+3.40 vs -0.16 Hz (p=5.08e-15)`; `min_w=5` collapses `Eye T1 -71.8%` & `TTMn -16.3%`. |
| **`G_8D`** | **`PASS` (`5/5`)** | `281.0 s` RTX: `P1_100Hz` drives `pIP10=37.9, dPR1=48.8, vMS=23.3, wing_steering_MNs=28.29 Hz (p=2.98e-22)`; causal `pIP10+pMP2` silencing cuts `dPR1 -64.5%` & `wSteer -63.9% (p=1.52e-19)`; predator loom **zeros all 3 courtship hubs** while firing `GF=408.0, TTMn=80.6 Hz`. |
| **`G_8C`** | **Literal `FAIL` (`2/5`)** | `329.4 s` RTX: Looming is apex interrupt (`MN9 6.25→0.00 p=5.81e-5`, `aDN1 21.5→0.0 p=0.0717`, `pIP10 37.9→0.0 p=3.59e-9`); `P1+Sugar` boosts `MN9 6.25→45.0 Hz (p=7.94e-3)`; `AN` strongly modulates `aDN1 (-97.1 Hz, p=2.91e-15)` & `pIP10 (-29.4 Hz, p=5.73e-21)`. Literal miss reflects `MaleCNS LB3bc (34n)` `MN9=6.25 Hz` vs hardcoded `diff<-10 Hz`. |
| **`G_8_AUDIT`** | **`PASS`** | Local verifier + Mac `pro` Jobs 42–44: `arc8_closeout_audit.json` (`4 GO`, `3 CONDITIONAL_GO`, `3 NO_GO` for `Window Into the Mind v6.0` `MaleCNS Brain+VNC` tab). |
