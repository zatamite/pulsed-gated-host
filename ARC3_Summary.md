# Arc 3A & 3B Honest Summary — *Putting the River in the Riverbed*

**Date:** December 28, 2026  
**Arc Separation:** Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) remains **SEALED FOREVER**. Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`) remains intact. All numbers below are copied verbatim from `ARC3_Master_Lab_Log.md` and `ARC3B_Master_Lab_Log.md` — **zero backpropagation (`@torch.no_grad()`), real published connectomes only (`FlyWire v783` and `MaleCNS v1.0 r2_floor5`), and every `FAIL` kept honestly alongside every `PASS`.**

---

## 1. Plain-English Bottom Line

- **Arc 3A (Action-Selection & Goal Memory):** Connecting Mushroom Body learning directly into the fly's Central Complex compass (`EPG/FC2 → PFL3 → DNa02`) **works** as a real valence bias riding atop compass steering (`+5.12 Hz, p = 0.0041` across 3 constructive routes), and endogenous `FB1H` dopamine pauses/bursts closed **zero-bridge 2D homing** in Stage 1 (`8/8` flies wrote their `FC2` vector to `cos = +0.959`, `PI_dwell = +0.750`, `p = 3.39e-3` vs `Frozen`). Continuous 1-second Stage-2 reversal only partially flipped (`5/8` steered toward the new goal, formal `FAIL`).
- **Arc 3B (Offline Sleep Replay & Continual Learning):** On female `FlyWire v783`, an internal `DPM + MBON11` sleep replay pass (zero sugar/bitter labels, zero external DAN/DPM injection) copied short-term **γ** memory into long-term **α/β** storage that survived wiping `E_γ` to zero (`exp_b3_02`/`02b`) and stayed intact even when Wake 2 learned orthogonal odors (`C/D`) or **reversed** `A/B` upside down in `γ` (**`G_B3 = PASS`**, `p ≤ 2.26e-5` on `dVal_ab`, `p ≤ 4.03e-3` on raw `drate`).
- **Cross-Sex Reality Check (`MaleCNS v1.0 r2_floor5`):** Some core pieces transferred **zero-retuning** from female to male (`DPM ≈ 123 Hz`, clone-centered `PPL106` replay contrast **`p = 3.78e-4`**, tight `M_ab = +0.608` weight consolidation at `p ≤ 1.95e-6`, and Wake-2 `dVal_ab` stability `p ≤ 2.65e-4`), **but formal `G_B4 = FAIL`** because `Sleep_NoMBON11_Memory` out-scored `Sleep_Intact`, Clone-1 stayed near zero, and `MaleCNS` raw `drate_ab` inverted **negative** (`−6.79 Hz`).

---

## 2. Gate-by-Gate Ledger (Passes AND Fails Verbatim)

### Arc 3A — Closing the Compass & Goal-Memory Sluice Gate
| Gate / Exp | Connectome | Key Quantitative Result | Verdict |
|---|---|---|---|
| `G_A3_1–3` (`exp_a3_04`) | `FlyWire v783` | 3-route consensus (`A: +3.75, B: +2.50, C: +2.25 Hz`) → `Intact +5.12 Hz (d=+1.72, p=0.0041)`; ablated `−0.25 Hz (p=0.929)` | **PASS** *(bias atop `+33 Hz` compass, not full flip)* |
| `exp_a3_05` (bypass lesion) | `MaleCNS v1.0` | Closing `ABC + DNa02 + LAL171/172 + CXBypass` collapsed `Rew − Shk` to `−3.12 Hz (p=0.254)` | **PASS** *(no hidden leak)* |
| `G_A3_4` (`exp_a3_06`) | `FlyWire v783` | MBON learning/reversal passed (`p = 6.2e-7..2.2e-10`), but `1–2 Hz` bias couldn't beat `+14.5/+19.4 Hz` innate `DNa02` asymmetry in 2D plumes | **FAIL** |
| `exp_a3_07` (unrotated CX) | `MaleCNS v1.0` | `A1 peak = +15.25 Hz @ −90°, R² = 0.975, p = 1.81e-6`; `10C ΔDNa02 = −14.88 Hz (p=3.86e-3)` | **FAIL** *(missed strict `|peak| ≥ 20 Hz` & `p < 1e-3` thresholds)* |
| `exp_a3_11` (`FB1H` write) | `v783` / `MaleCNS` | `v783`: `Bitter_Col1 − Sugar_Col1 = +28.12 Hz (d=+3.73, p=1.04e-5)`; `MaleCNS`: `FB1H/FB4M/FB5H = 0.0 Hz` | `v783` **strong** / `MC` **silent** |
| `exp_a3_12` (2D homing) | `FlyWire v783` | Stage 1: `8/8` `FC2 cos = +0.959`, `PI_dwell = +0.750`, `HCos1 = +0.718 (p=3.39e-3 vs Frozen, 7.30e-7 vs Shuffled)`; Stage 2 1s reversal: `HCos2 = +0.148 (p=0.260 vs Frozen)` | Stage 1 **PASS** / Stage 2 **FAIL** |

### Arc 3B — Offline Sleep Replay & `γ → α/β` Consolidation (`10A`)
| Gate / Exp | Connectome | Key Quantitative Result | Verdict |
|---|---|---|---|
| `G_B1` (`exp_b3_01` / `01b`) | `FlyWire v783` | `PAM_ab = 0.00 Hz` at Wake/Sleep APL; `DeepSleep` woke `PAM_ab` (`2.1 Hz`), `PAM10` `−0.52 Hz (p=0.0238)`; uniform-`w_syn` `KCab → DAN_ab` swamped `MBON11 → DAN_ab` (`MBON11 +15.31 Hz, p=9.32e-8`; `DPM +8.00 Hz, p=0.0237`) | **FAIL** |
| `G_B2` (`exp_b3_02`, `N=8`) | `FlyWire v783` | `M_ab = +1.0012` beat all 5 controls (`p ≤ 6.14e-3`); post-wipe `dr05 = +23.94 ± 4.57 Hz`; `dVal05 p = 0.0128–0.0410` | **FAIL** *(missed strict `dVal05 p < 0.01`)* |
| `G_B2` (`exp_b3_02b`, `N=16`) | `FlyWire v783` | `m11_deadzone=6 Hz` killed `Naive_g` (`5.98e-5`) & `Shuffled` (`1.50e-3`) drift; beat 4/5 controls (`p ≤ 1.50e-3`); `NoMBON11_Memory` bimodal (`SD=0.840`, `M_ab p=0.0216`, `dVal05 p=0.0401`) | **FAIL** *(4/5 controls cleared)* |
| `G_B3` (`exp_b3_03`, `N=8`) | `FlyWire v783` | `γ(A/B)` flipped `−7.65 Hz`, `γ(C/D)` learned `+5.19 Hz`, `α/β(A/B)` held `+6.11..+6.39 Hz` (`dVal p=0.026–0.032`); raw `drate p=0.265/0.332` | **FAIL** *(underpowered at `N=8`)* |
| **`G_B3` (`exp_b3_03b`, `N=16`)** | **`FlyWire v783`** | `CD` retains `α/β(A/B)` `dVal Δ=+0.842 (d=+1.90, p=2.14e-5; drate p=3.16e-3)`; learns `γ(C/D) +5.12 Hz (p=4.24e-10)`; `ABRev` retains `α/β(A/B)` `dVal Δ=+0.853 (d=+1.90, p=2.26e-5; drate p=4.03e-3)`; flips `γ(A/B) −17.89 Hz (p=1.25e-17)` | **PASS** *(all 4 + `cc` + raw `drate`)* |
| `exp_b3_04a` (probe) | `MaleCNS v1.0` | `DPM = 123.4 Hz`; `MBON11 ccΔ = +57.31 Hz (p=3.18e-7)`; **`PPL106 ccΔ = −8.06 Hz (p=5.82e-3)`** at `APL=0.0005` / **`−13.94 Hz (p=3.78e-4)`** at `APL=0.0000` (raw `p=0.657 / 0.185`) | Clone-centered **hit** / raw **null** |
| `G_B4` (`exp_b3_04b`, `N=16`) | `MaleCNS v1.0` | `M_ab = +0.608 ± 0.165` beat 4/5 controls (`p ≤ 1.95e-6`), `G_B3` `dVal_ab` passed (`+0.354 / +0.315, p ≤ 2.65e-4`), **but** `NoMBON11_Memory` out-scored `Sleep_Intact` (`M_ab +0.709`, `dVal05 +0.521 vs +0.100`), Clone-1 sat near `0`, and raw `drate_ab` inverted **negative** (`−6.79 Hz`) | **FAIL** |

---

## 3. Most Important Honest Caveats (Read Before Claiming Anything)

1. **`α/β` protection during Wake 2 is architecturally gated (`eta_ab = 0`):** `exp_b3_03b` and `exp_b3_04b` prove dual-compartment coexistence, zero readout crosstalk, and simultaneous opposite-sign `γ` vs `α/β` memory — they do **not** yet prove endogenous suppression of overwriting if `E_ab` plasticity stays unlocked during waking.
2. **Uniform-`w_syn` point-LIF limitation:** In both connectomes, `PPL106` receives `7–117×` more `KC_αβ` synapses per neuron than `PAM04/09/10/11`, keeping `PAM_ab` silent at physiological `APL` inhibition and allowing axonal `KC_ab → DAN_ab` drive to swamp dendritic `MBON11 → DAN_ab` input.
3. **`MaleCNS W5` dopamine muting:** `MaleCNS r2_floor5` zeros 100% of outgoing `DAN → KC`, `DPM` outgoing (`0` signed of `3,651` raw edges), and `FB1H → hDelta*` edges (`DPM` inputs stay live: `3,924` signed edges). Exporting `MaleCNS` to the web app must preserve raw/neuromodulatory weights on those edges.
4. **Seed & clone asymmetry:** `v783` `exp_b3_03b` showed strong seed-level consolidation spread (`R1 M_ab=+0.701` vs `R2 M_ab=+1.177`); `MaleCNS` showed strong Clone-0 vs Clone-1 asymmetry.
5. **Live Web App `v3.0` Status (`https://zatamite.github.io/pulsed-gated-host/`):** Live (`FLYSUB02`, `9,379` neurons, `62,261` plastic edges, polar `EPG/FC2` compass, `.fly` zero-backend save/wake, mobile responsive UI, dead-fly autosave & revive fix at `gh-pages 97a0fb9`). Note: web-app **Sleep** currently performs real **pause + save + restore** of all 62,261 weights; the foreground **sleep-time replay burst** (user-approved Option 1) is ready to wire next.
