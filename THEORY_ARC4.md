# Arc 4 Theory & Pre-Registration — Biophysical Riverbed Upgrade & Zero-Bypass Multi-Timescale Agency

**Status:** Pre-registered (December 28, 2026)  
**Arc Separation:** Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) remains **SEALED FOREVER**. Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`), Arc 3A (`THEORY_ARC3.md`, `ARC3_Master_Lab_Log.md`), and Arc 3B (`THEORY_ARC3B.md`, `ARC3B_Master_Lab_Log.md`) remain intact.

**Core Theme:** *Putting the River in the Riverbed* — removing the last proxy teaching bridge and modeling the real biophysical asymmetries that Arc 3A and Arc 3B exposed across `FlyWire v783` and `MaleCNS v1.0`.

---

## 1. Non-Negotiable Zero-Bypass Charter

1. **Zero Hidden Backprop:** `@torch.no_grad()` everywhere; no `loss.backward()`, no autograd, no surrogate gradients.
2. **Zero Proxy Teaching Bridges:** Python is **strictly forbidden** from reading intermediate neuron firing rates (such as `MBON11` or `DPM`) and injecting them directly as plasticity teaching signals onto another compartment (`E_αβ`). Every teaching signal must propagate **exclusively through real connectome synapses** into real neuromodulatory neurons (`DAN_αβ`, `FB-DAN`) whose emitted spikes drive strictly local plasticity.
3. **Zero Odor-ID Oracles & Zero Fake Consolidations:** No per-odor baseline lookup tables in online/sleep plasticity loops; every naive baseline check is run solely as an external evaluation/control arm.
4. **Honest Sign-Checked Verdicts:** Every `PASS` and `FAIL` requires matching effect direction on **both** normalized valence (`dVal`) and raw firing-rate contrast (`drate`) unless explicitly justified prior to execution. All misses are logged verbatim in `ARC4_Master_Lab_Log.md` without moving goalposts.
5. **Real Published Connectomes Only:** `FlyWire v783` and `MaleCNS v1.0` (`data/flywire/`, `data/malecns_v1/`).

---

## 2. Four Structural Bottlenecks Inherited from Arc 3A & Arc 3B

1. **Uniform-`w_syn` Point-LIF Merges Axonal & Dendritic `DAN_αβ` Inputs:** In both `FlyWire v783` and `MaleCNS v1.0`, `PPL106` receives `7–117×` more `KC_αβ` synapses per neuron than `PAM04/09/10/11` (`2,520.5` vs `202–309` in `v783_ge3`; `2,404` vs `41.4–342.7` in `MaleCNS r2_floor5`, Mac `19A`). Under uniform `w_syn` and Wake/Sleep `APL` inhibition, `PAM_αβ` stays at `0.00 Hz` while axonal `KC_αβ → DAN_αβ` drive swamps dendritic input (`dend_to_kc_ratio = 0.27–0.75` `v783_ge3`). **Crucially, Mac `19A` revealed a massive, cross-sex sign-conserved non-KC 2-hop dendritic cascade:** opponent push-pull `MBON11 → MBON06/MBON02/MBON07 → PAM10/11` (`+7,632 / +22,365` onto `PAM10`; `+1,622 / +10,246` onto `PAM11`) vs `MBON11 → MBON14/MBON29 → PPL106` (`−5,157` `v783_ge3` / `−7` `MC r2_f5`, `raw 22,957`), plus `MBON11 → CRE050 → PPL105` (`+7,622 / +34,772`).
2. **`MaleCNS v1.0 W5` Neuromodulatory Muting + Real `FB1H` Net Inhibition (Mac `19B-1`):** `W5` sets `100%` of outgoing dopamine/modulatory edges (`DAN → KC`, `DPM` outgoing `3,651` raw edges / `44,611` syn, `DPM → DAN_αβ`, `FB4M → FB1H` `188` syn, `FB1H → hDelta*` `1,699` raw syn) to `0.0`. Mac `19B-1` showed `MaleCNS FB1H = 0.0 Hz` in `exp_a3_11` is **primarily real stronger net inhibition** (`−3,485` vs `−2,445` direct; inverted `MBON_γ_only → FB1H` 2-hop `−26,293 W5 / −21,622 W5_mod` vs `v783 +14,569`) **plus secondary `W5` muting** (`698` muted raw syn [`7.6%`]; `W5_mod` lifts net `+1,472 → +2,151`, `+46%`). Meanwhile Mac `19B-2` showed `MBON_αβ_PAM` (`MBON06`-dominated) starts `1.42–1.98×` higher/cell than `MBON_αβ_PPL1` and `Odor_B` drives `1.62–2.09×` more 2-hop `KC_αβ → MBON_αβ` excitation than `Odor_A` in both brains.
3. **Incomplete Stage-2 Continuous Goal-Memory Reversal (`exp_a3_12`):** In `FlyWire v783`, endogenous `FB1H` sugar-pause / bitter-burst homing closed Stage 1 cleanly (`8/8` `FC2 cos = +0.959`, `PI_dwell = +0.750`, `HCos1 = +0.718, p = 3.39e-3`), but continuous `1 s` Stage-2 overwrite only partially flipped saturated Stage-1 weights (`HCos2 = +0.148, p = 0.260` vs `Frozen`).
4. **Disconnected Embodied Modules:** Arc 3A (compass homing via `EPG/FC2/FB1H → PFL3 → DNa02`) and Arc 3B (dual-timescale `γ`/`α/β` continual learning) have not yet operated together inside one zero-bridge closed-loop 2D arena.

---

## 3. Pre-Registered Falsifiable Gates (`G_4_1`–`G_4_4`)

| Gate | Hypothesis & Mechanism | Pass Criterion | Mandatory Negative Controls |
|---|---|---|---|
| **`G_4_1`** | **Compartmental Dendritic / Axonal `DAN_αβ` Biophysics (True `G_B1`):** Separate dendritic (`MBON / SMP / SIP / CRE → DAN_αβ`, targeting the verified `MBON11 → MBON06 → PAM10/11 [+]` vs `MBON11 → MBON14 → PPL106 [−]` cascade) vs axonal (`KC_αβ → DAN_αβ`) coupling gain + calibrated `PAM_αβ` resting excitability on `FlyWire v783` (zero taste GRNs, zero external `DAN`/`DPM` Poisson during replay). | Unlabeled offline replay produces significant `CS+ − CS−` contrast in **real spiking `PAM_αβ` and/or `PPL1_αβ`** vs `Frozen_Naive_γ` (`p < 0.01`, `|d| ≥ 0.8`, matching sign raw & clone-centered) that significantly reduces/collapses under `NoMBON11` or `NoMBONgOut` lesion. | `Frozen_Naive_γ`, `NoMBON11`, `NoMBONgOut` |
| **`G_4_2`** | **Zero-Bypass Connectome-Routed Sleep Consolidation & Unlocked Wake-2 Protection:** `E_αβ` plasticity driven **strictly by local `MBKeyedPlasticity` listening ONLY to real endogenous `DAN_αβ` spikes** (NO Python `MBON11`/`DPM` bridge) during `APL`-disinhibited sleep replay. | (a) Survives exact `E_γ` wipe (`max|ΔE_γ| == 0.0`), beating `WakeOnly`, `Frozen_Naive_γ`, `NoMBONgOut`, and `Shuffled_Locks` (`p < 0.01`, `|d| ≥ 0.8`). (b) Preserves `α/β(A/B)` during **unlocked** Wake-2 `A/B` reversal and `C/D` interference (`η_αβ > 0`). | `WakeOnly_NoSleep`, `Frozen_Naive_γ`, `NoMBONgOut`, `Shuffled_Locks`, `NoSleep_Wake2` |
| **`G_4_3`** | **`MaleCNS v1.0 W5_mod` Neuromodulatory-Preserving Cross-Sex Replication:** Preserve raw/neuromodulatory weights on `DPM`, `FB4M → FB1H` (`188` syn), `FB1H → hDelta*` (`1,699` syn), and `DAN` edges in `MaleCNS v1.0` (accounting for the real `−3,485` direct `FB1H` inhibition and `MBON_αβ_PAM` `1.71–1.98×` baseline dominance found in Mac `19B`). Re-test Arc 3A `FB1H` sugar-pause/bitter-burst AND `G_4_1`/`G_4_2`. | Cross-sex replication clearing `p < 0.01`, `|d| ≥ 0.8` with **matching sign on BOTH `dVal` and raw `drate`**, separating true biological sex differences from `W5` preprocessing artifacts. | `W5` baseline, `Frozen_Naive_γ`, `NoMBONgOut`, `Shuffled_Locks` |
| **`G_4_4`** | **Unified Closed-Loop 2D Ecology:** Fix `exp_a3_12` Stage-2 reversal (`2 s` overwrite / soft weight decay) and unite allocentric `FB1H/FC2` homing with `G_4_2` dual-timescale `γ`/`α/β` memory inside **one** zero-bridge 2D arena. | Both Stage-1 acquisition AND Stage-2 reversal clear `p < 0.01` vs `Frozen` and `Shuffled_FC2_Cols`, with `α/β` retention and `γ` flexibility active simultaneously in closed loop. | `Frozen`, `Odor_Only_NoTaste`, `Shuffled_FC2_Cols`, `NoSleep` |

---

## 4. Planned Browser Observatory Upgrade (Only After `G_4_2` Passes)
- Replace the read-only `stepOfflineReplay` audit inside Web App `v3.0` with the validated **zero-bypass, `DAN_αβ`-routed** `γ → α/β` sleep consolidation only **after** `G_4_2` passes on the real whole-brain connectome.
