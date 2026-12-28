# Arc 3A & 3B Honest Summary — *Putting the River in the Riverbed*

**Date:** December 28, 2026 (Post-Audit Closure)  
**Arc Separation:** Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) remains **SEALED FOREVER**. Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`) remains intact. All numbers below are copied verbatim from `ARC3_Master_Lab_Log.md`, `ARC3B_Master_Lab_Log.md`, and `ARC4_Master_Lab_Log.md` — **zero backpropagation (`@torch.no_grad()`), real published connectomes only (`FlyWire v783` and `MaleCNS v1.0 r2_floor5`).**

---

## 1. True Connectome-Routed Results (Zero Proxy Bypass)

| Gate / Exp | Connectome | Key Quantitative Result | Verdict |
|---|---|---|---|
| `G_A3_1–3` (`exp_a3_04`) | `FlyWire v783` | 3-route consensus (`A: +3.75, B: +2.50, C: +2.25 Hz`) → `Intact +5.12 Hz (d=+1.72, p=0.0041)`; ablated `−0.25 Hz (p=0.929)` | **PASS** *(bias atop `+33 Hz` compass, not full flip)* |
| `exp_a3_05` (bypass lesion) | `MaleCNS v1.0` | Closing `ABC + DNa02 + LAL171/172 + CXBypass` collapsed `Rew − Shk` to `−3.12 Hz (p=0.254)` | **PASS** *(no hidden leak)* |
| `exp_a3_11` (`FB1H` write) | `v783` / `MaleCNS` | `v783`: `Bitter_Col1 − Sugar_Col1 = +28.12 Hz (d=+3.73, p=1.04e-5)`; `MaleCNS`: `FB1H/FB4M/FB5H = 0.0 Hz` | `v783` **strong** / `MC` **silent** |
| `exp_a3_12` (2D homing) | `FlyWire v783` | Stage 1: `8/8` `FC2 cos = +0.959`, `PI_dwell = +0.750`, `HCos1 = +0.718 (p=3.39e-3 vs Frozen, 7.30e-7 vs Shuffled)`; Stage 2 1s reversal: `HCos2 = +0.148 (p=0.260 vs Frozen)` | Stage 1 **PASS** / Stage 2 **FAIL** |
| `exp_b3_04a` (replay probe) | `MaleCNS v1.0` | `DPM = 123.4 Hz`; `MBON11 ccΔ = +57.31 Hz (p=3.18e-7)`; **`PPL106 ccΔ = −8.06 Hz (p=5.82e-3)`** at `APL=0.0005` / **`−13.94 Hz (p=3.78e-4)`** at `APL=0.0000` (raw `p=0.657 / 0.185`) | Clone-centered **hit** / raw **null** |

---

## 2. Proxy Teaching Bridge Results (`SleepDPMMBON11Plasticity` — Explicitly Caveated & Retired)

> **Reclassification Notice:** `exp_b3_02..05` used `SleepDPMMBON11Plasticity`, which reads `MBON11` and `DPM` firing rates directly in Python and injects them onto `E_αβ`, **bypassing `DAN_αβ`**. These runs establish **disjoint `E_γ`/`E_αβ` readout coexistence**, NOT connectome-routed `MBON → DAN_αβ` consolidation. Retired in favor of **Arc 4 (`THEORY_ARC4.md`)**.

| Gate / Exp | Connectome | Key Quantitative Result | Verdict |
|---|---|---|---|
| `G_B2` (`exp_b3_02`, `N=8`) | `FlyWire v783` | `M_ab = +1.0012` beat all 5 controls (`p ≤ 6.14e-3`); post-wipe `dr05 = +23.94 ± 4.57 Hz`; `dVal05 p = 0.0128–0.0410` | **FAIL** *(missed strict `dVal05 p < 0.01`)* |
| `G_B2` (`exp_b3_02b`, `N=16`) | `FlyWire v783` | `m11_deadzone=6 Hz` killed `Naive_g` (`5.98e-5`) & `Shuffled` (`1.50e-3`) drift; beat 4/5 controls (`p ≤ 1.50e-3`); `NoMBON11_Memory` bimodal (`SD=0.840`, `M_ab p=0.0216`, `dVal05 p=0.0401`) | **FAIL** *(4/5 controls cleared)* |
| `G_B3` (`exp_b3_03`, `N=8`) | `FlyWire v783` | `γ(A/B)` flipped `−7.65 Hz`, `γ(C/D)` learned `+5.19 Hz`, `α/β(A/B)` held `+6.11..+6.39 Hz` (`dVal p=0.026–0.032`); raw `drate p=0.265/0.332` | **FAIL** *(underpowered at `N=8`)* |
| `G_B3` (`exp_b3_03b`, `N=16`) | `FlyWire v783` | `CD` retains `α/β(A/B)` `dVal Δ=+0.842 (d=+1.90, p=2.14e-5; drate p=3.16e-3)`; learns `γ(C/D) +5.12 Hz (p=4.24e-10)`; `ABRev` retains `α/β(A/B)` `dVal Δ=+0.853 (d=+1.90, p=2.26e-5; drate p=4.03e-3)`; flips `γ(A/B) −17.89 Hz (p=1.25e-17)` | **PASS** *(coexistence only; `η_αβ=0` frozen in Wake 2)* |
| `G_B4` (`exp_b3_04b`, `N=16`) | `MaleCNS v1.0` | `M_ab = +0.608 ± 0.165` beat 4/5 controls (`p ≤ 1.95e-6`); `G_B3` `dVal_ab` passed (`+0.354 / +0.315, p ≤ 2.65e-4`), **but** `NoMBON11_Memory` out-scored `Sleep_Intact` (`M_ab +0.709`, `dVal05 +0.521 vs +0.100`), Clone-1 sat near `0`, raw `drate_ab` inverted **negative** (`−6.79 Hz`; `−4.59 / −5.71 Hz` vs `NoSleep`), and `DPM` had `0` outgoing signed edges in `W5` | **FAIL** |
| `exp_b3_05` (`N=8`, closure) | `FlyWire v783` | Reinforced Wake-2 `DPM = 111.4–113.3 Hz` breached **both** `dpm_lo=60` (`upd=8/8, |Δw_ab|=0.3757`, Clone-0 crushed to `0.06..0.14`, Clone-1 `1.22..1.46`) and `dpm_lo=110` (`upd=8/8, |Δw_ab|=0.1753`, `dVal=+1.260 vs HardFrozen +0.583, p=0.0180`); `γ(A/B)` flipped `−8.70..−9.77 Hz` | **`dpm110_protected=False`** *(neither gate blocks reinforced Wake 2; proxy retired)* |

---

## 3. Honest Falsifications & Structural Bottlenecks Handed to Arc 4 (`THEORY_ARC4.md`)

1. **`G_B1` Uniform-`w_syn` Point-LIF Failure (`exp_b3_01` / `01b`):** `PAM_ab = 0.00 Hz` at Wake/Sleep `APL`; axonal `KC_αβ → DAN_αβ` (`2,520.5` syn/n on `PPL106` vs `202–309` on `PAM04/11/10/09` in `v783_ge3`) swamped dendritic `MBON11 → DAN_αβ` input. **Arc 4 opportunity (Mac `19A`):** non-KC 2-hop dendritic cascades are large & sign-conserved across sexes (`MBON11 → MBON06 → PAM10/11 [+7,632..+22,365]` vs `MBON11 → MBON14 → PPL106 [−5,157]`).
2. **`exp_a3_06` 2D Plume Asymmetry (`FAIL`):** Physiological `MBON` learning/reversal passed (`p = 6.2e-7..2.2e-10`), but `1–2 Hz` bias could not overcome `+14.5/+19.4 Hz` innate `DNa02` asymmetry.
3. **`exp_a3_12` Stage-2 1s Reversal (`FAIL`):** `7/8` flies flipped `FC2` toward the new goal, `5/8` steered toward it (`HCos2 = +0.148, p = 0.260` vs `Frozen`). Targeted for `G_4_4`.
4. **`exp_a3_07` Unrotated `MaleCNS` CX (`FAIL` strict thresholds):** `A1 peak = +15.25 Hz @ −90°, R² = 0.975, p = 1.81e-6` (`4.75 Hz` under `20 Hz` bar); `10C ΔDNa02 = −14.88 Hz (p = 3.86e-3)`.
5. **`MaleCNS` `FB1H` Silence Root Cause (Mac `19B-1`):** Primarily **real stronger net inhibition & inverted `MBON_γ` 2-hop anatomy** (`−3,485` vs `−2,445` direct; `MBON_γ → FB1H` 2-hop `−26,293 W5 / −21,622 W5_mod` vs `v783 +14,569`), plus **secondary `W5` muting** (`698` muted syn [`7.6%`], incl. `FB4M` `188` syn DA; `W5_mod` raises net `+1,472 → +2,151`, `+46%`).
6. **`MBON_αβ_PAM` Baseline Dominance (Mac `19B-2`):** `MBON_αβ_PAM` (`MBON06`-dominated) starts `1.71–1.98×` higher/cell than `MBON_αβ_PPL1` in `MaleCNS` (vs `1.38–1.57×` in `v783`), and `Odor_B` drives `1.62–2.09×` more 2-hop `KC_αβ → MBON_αβ` drive than `Odor_A` in both brains — explaining `exp_b3_04b`'s negative raw `drate_ab`.
7. **Live Web App `v3.0` Status (`https://zatamite.github.io/pulsed-gated-host/`, `gh-pages b76ea1d`):** Buggy proxy sleep consolidation (`softNormalizeAbOnly` denominator bug, hardcoded `rSleepDpm = 70.0`, per-odor `naiveBase[seg.odor]` oracle) **removed**. `Sleep` now runs a strictly **read-only offline spiking replay audit** (`APL = 0.0005`, `600 ms LH1 + 600 ms LH2`, `DPM = 75.8 Hz`, `MBON11 = 66.3 Hz`, `maxDw = 0.000000`, zero NaNs) before saving the `.fly` snapshot (`FLYSUB02`, `9,379` neurons, `62,261` plastic edges, polar `EPG/FC2` compass, mobile UI, dead-fly autosave & revive fix). Connectome-routed `γ → α/β` sleep transfer will be added only after **`G_4_2`** passes.
