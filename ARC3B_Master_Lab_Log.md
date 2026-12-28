# Arc 3B Master Lab Log — Offline Sleep Replay & `γ → α/β` Memory Consolidation (`10A`)

> **Arc Separation Notice:** Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) is **SEALED FOREVER**. Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`) and Arc 3A (`THEORY_ARC3.md`, `ARC3_Master_Lab_Log.md`) remain intact. All Arc 3B experiments, audits, PASSes, and FAILs are recorded verbatim below.

---

## 2026-12-27 — Pre-Registration & `FlyWire v783` Anatomy Audit (`task-2898`, `task-2910`)

- **Pre-registration committed to:** `THEORY_ARC3B.md` (Hypotheses `H_3B1` / `H_3B0`; Gates `G_B1`–`G_B4`).
- **Mac `17B` Index Pack (`#535`):** `FB6A_dFB=6 (Glut)`, `ER5=21 (GABA)`, `ExR1=4 (2 GABA + 2 ACh)`, `MBON11=2 (GABA: [59405, 32109])`, `DPM=2 (dopamine: [46609, 73972])`, `APL=2 (GABA: [66912, 17837])`.

### Verified `v783` Compartment Partition (`task-2898`, `task-2910`)
- `KC_γ = 2,489` (`Odor_A=885, Odor_B=618, overlap=195, J=0.1491`)
- `KC_αβ = 1,771` (`Odor_A=416, Odor_B=717, overlap=129, J=0.1285`)
- `KC_α'β' = 916`
- `MBON_γ_only = 37` (`PAM=18, PPL1=17, OTH=2`)
- `MBON_αβ_only = 20` (`PAM=8, PPL1=12`)
- `MBON_both = 6`: `(27377, 'MBON22', 'PAM', 3059, 3500)`, `(32109, 'MBON11', 'PPL1', 6383, 3507)`, `(59405, 'MBON11', 'PPL1', 5941, 2431)`, `(60420, 'MBON07', 'PAM', 52, 5606)`, `(102657, 'MBON24', 'PAM', 111, 2288)`, `(116755, 'MBON22', 'PAM', 3044, 3317)`
- `DAN_γ_strict = 208`: `PAM08(45), PAM01(41), PAM12(23), PAM05(20), PAM07(18), PAM06(15), PAM14(13), PAM13(12), PAM02(9), PAM15(3), PPL107(2), PPL101(2)`
- `DAN_αβ_strict = 85`: `PAM=81` (`PAM04(31), PAM11(16), PAM10(15), PAM03(10), PAM09(9)`), `PPL1=4` (`PPL106(2), PPL105(2)`)

### Verified `v783` Subtype Projections
| Type | `n` | `MBON11 →` | `MBON_γ_PAM →` | `MBON_γ_PPL1 →` | `→ KC_αβ` | `→ MBON_αβ_only` |
|---|---:|---:|---:|---:|---:|---:|
| `PAM11` | 16 | −55 | −1 | +3 | +2,552 | +1,150 |
| `PAM10` | 15 | −21 | +1 | 0 | +4,448 | +1,131 |
| `PAM04` | 32 | −22 | −3 | +4 | +3,718 | +477 |
| `PAM08` (γ) | 45 | −7 | −16 | −155 | 0 | +1 |
| `PAM12` (γ) | 23 | −1 | −22 | +59 | 0 | 0 |
| `PPL106` | 2 | −25 | +7 | 0 | +2,315 | +484 |
| `PPL105` | 2 | −8 | 0 | +3 | +1,631 | +220 |
| `PPL103` | 2 | −1 | −9 | +50 | +19 | 0 |
| `PPL101` (γ) | 2 | −358 | +61 | −116 | +947 | +3 |

### Verified `v783` Inter-Compartment & Recurrent Edges
- `MBON11 → MBON_αβ_PAM`: `(16e, −306)` | `MBON11 → MBON_αβ_PPL1`: `(17e, −223)`
- `MBON_αβ_PAM → PAM_αβ`: `(203e, −783)` | `MBON_αβ_PAM → PPL1_αβ`: `(9e, −96)`
- `MBON_αβ_PPL1 → PAM_αβ`: `(36e, +170)` | `MBON_αβ_PPL1 → PPL1_αβ`: `(23e, +199)`
- 2-hop `v783 ge3`: `MBON_γ_PAM → X → PAM_αβ = +22,804`, `→ PPL1_αβ = −2,493`; `MBON_γ_PPL1 → X → PAM_αβ = +258,537`, `→ PPL1_αβ = +125,971`.

---

## 2026-12-27 — `exp_b3_01_sleep_replay_dan_probe` (`FlyWire v783`, `650.3 s`) — **`G_B1 = FAIL` (Honest Negative + Key Mechanistic Finding)**

- **Script:** `experiments/arc3b/exp_b3_01_sleep_replay_dan_probe.py`
- **Output:** `results/arc3b/exp_b3_01_sleep_replay_dan_probe.json`
- **Strict Isolation Verified:** `E_gamma = 26,386` (plastic in Wake ONLY), `E_ab = 14,617` (FROZEN in `W_csr`, `dW_ab = 0.000000`), `DAN_g_strict = 208 (PAM_top40=40, PPL1=9)` strictly disjoint from `DAN_ab_strict = 85 (PAM=81, PPL1=4)`.
- **Zero-Cheating Verified:** Zero Sugar/Bitter GRNs and zero external DAN Poisson during Phases B & C (`assert == 0.0`).

### Phase A — Live Wake Conditioning (`B=16`, `215.7 s`, `3.2 s` sim)
- `dW_gamma Frozen = 0.000000 (max=0.000000)` | `Trained = 0.336295 (max=39.5906)` | `dW_ab = 0.000000`
- Signed `dW` (Trained): `MBON_g_PAM = −0.00044`, `MBON_g_PPL1_only = +0.00030`, `MBON11 = +0.00055`
- Wake firing (Trained): `OdorA`: `MBON_g_PAM = 41.77 Hz`, `MBON11 = 97.00 Hz`; `OdorB`: `MBON_g_PAM = 48.10 Hz`, `MBON11 = 174.13 Hz`

### Phase B — Clean Offline Replay & Causal Lesions (`Odor_A / Odor_B (Δ A−B) Hz`, `N=8/arm`)
| Arm | `MBON_g_PAM` | `MBON11` | `PAM_ab` (81n) | `PPL1_ab` (4n) | `PPL106 Δ` |
|---|---|---|---|---|---|
| `Frozen_Naive_gamma` | `29.9/27.5 (+2.4)` | `68.7/67.8 (+0.9)` | `0.00/0.00 (+0.00)` | `7.59/14.62 (−7.03)` | `−1.56` |
| `Trained_gamma_Intact` | `32.4/34.8 (−2.4)` | `67.0/60.4 (+6.6)` | `0.00/0.00 (+0.00)` | `5.91/13.94 (−8.03)` | `−2.44` |
| `Trained_gamma_NoMBON11` | `36.4/38.4 (−2.1)` | `112.1/99.7 (+12.4)` | `0.00/0.00 (+0.00)` | `12.66/21.59 (−8.94)` | `−7.75` |
| `Trained_gamma_NoMBONgOut` | `54.7/51.6 (+3.1)` | `118.5/101.4 (+17.1)` | `0.00/0.00 (+0.00)` | `26.41/26.19 (+0.22)` | `−5.50` |

### Phase B Welch t-tests (`Trained_gamma_Intact` vs Controls on `Δ(Odor_A − Odor_B)`)
- `MBON_g_PAM`: vs Frozen `Δ=−4.81, d=−3.80, p=3.64e-06` | vs NoMB11 `Δ=−0.33, p=6.10e-01` | vs NoMBg `Δ=−5.51, p=1.61e-07`
- `MBON_g_PPL1_only`: vs Frozen `Δ=+0.82, d=+0.82, p=1.32e-01` | vs NoMB11 `Δ=−0.85, p=8.71e-02` | vs NoMBg `Δ=−6.15, p=6.94e-10`
- `MBON11`: vs Frozen `Δ=+5.69, d=+1.90, p=2.07e-03` | vs NoMB11 `Δ=−5.75, p=1.51e-02` | vs NoMBg `Δ=−10.44, p=3.92e-05`
- `MBON_ab_PAM`: vs Frozen `Δ=+0.39, d=+0.55, p=2.94e-01` | vs NoMB11 `Δ=+0.33, p=4.95e-01` | vs NoMBg `Δ=−2.53, p=1.85e-06`
- `MBON_ab_PPL1`: vs Frozen `Δ=−0.07, d=−0.24, p=6.32e-01` | vs NoMB11 `Δ=+1.61, p=3.17e-04` | vs NoMBg `Δ=−0.50, p=3.59e-03`
- `PAM_ab` & ALL subtypes (`PAM04/11/10/03/09`): **`0.00 Hz` across every arm & sleep state (`p=1.00`)**
- `PPL1_ab`: vs Frozen `Δ=−1.00, d=−0.39, p=4.55e-01` | vs NoMB11 `Δ=+0.91, p=4.84e-01` | vs NoMBg `Δ=−8.25, p=4.96e-06`
- `PPL106`: vs Frozen `Δ=−0.88, d=−0.58, p=2.63e-01` | vs NoMB11 `Δ=+5.31, p=7.86e-05` | vs NoMBg `Δ=+3.06, p=1.93e-03`
- `PPL105`: vs Frozen `Δ=−1.12, d=−0.26, p=6.18e-01` | vs NoMB11 `Δ=−3.50, p=1.39e-01` | vs NoMBg `Δ=−19.56, p=3.57e-07`
- `DPM`: vs Frozen `Δ=+5.00, d=+0.90, p=9.45e-02` | vs NoMB11 `Δ=−2.19, p=4.06e-01` | vs NoMBg `Δ=−6.75, p=4.63e-03`

### Phase C — Sleep-Gate Modulation Sweep (`B=32`, `Trained_gamma_Intact`, `ZERO taste / DAN`)
| SleepState | `PAM_ab A/B (Δ)` | `PPL1_ab A/B (Δ)` | `PPL106 Δ` | `MB11 Δ` | `DPM A/B` | `MB_ab_P/L Δ` |
|---|---|---|---|---|---|---|
| `Quiet_0Hz` | `0.00/0.00 (+0.00)` | `5.66/14.22 (−8.56)` | `−2.00` | `+5.50` | `76.2/71.4` | `−3.0/−0.9` |
| `FB6A_dFB_80Hz` | `0.00/0.00 (+0.00)` | `6.78/13.72 (−6.94)` | `−2.25` | `+6.88` | `78.6/69.9` | `−2.8/−1.0` |
| `ER5_80Hz` | `0.00/0.00 (+0.00)` | `6.16/14.19 (−8.03)` | `−1.94` | `+5.75` | `78.3/71.2` | `−3.0/−0.9` |
| `ExR1_80Hz` | `0.00/0.00 (+0.00)` | `6.84/14.19 (−7.34)` | `−2.31` | `+6.12` | `79.9/71.1` | `−2.8/−1.1` |

### Gate Verdict & Root-Cause Anatomy Diagnosis
- **`G_B1` Verdict:** **`FAIL`** (`sig_vs_frozen = []`, `sig_causal = []`) — `Trained_gamma_Intact` did NOT separate `DAN_ab` significantly vs `Frozen_Naive_gamma`.
- **Two clear, actionable biological/model discoveries from `exp_b3_01`:**
  1. **Wake `γ` training succeeded cleanly on `MBON_g_PAM` (`Δ=−4.81 Hz, d=−3.80, p=3.64e-6`) and `MBON11` (`Δ=+5.69 Hz, d=+1.90, p=2.07e-3`)**, AND **both `MBON11` and `MBON_gamma` causally gate `PPL1_ab` / `PPL106` live during replay!** (Ablating `MBON11` doubled `PPL1_ab` from `5.91/13.94` to `12.66/21.59 Hz` and flipped `PPL106` contrast by `5.31 Hz, p=7.86e-5`; ablating all `MBON_g_Out` jumped `PPL1_ab` to `26.41/26.19 Hz` and **completely erased** the `−8.03 Hz` `Odor_A − Odor_B` contrast to `+0.22 Hz, p=4.96e-6`!)
  2. **Why `PAM_ab = 0.00 Hz` while `PPL1_ab = 5.9–26.4 Hz` (Per-Neuron `KCab` Synapse Density):**
     - `PAM11 (16n)`: `+7,640` exc / `−1,099` inh (`5,495 KCab` → **`~343 KCab syn/neuron`**)
     - `PAM10 (15n)`: `+13,578` exc / `−1,639` inh (`9,634 KCab` → **`~642 KCab syn/neuron`**)
     - `PAM04 (32n)`: `+15,124` exc / `−1,332` inh (`12,813 KCab` → **`~400 KCab syn/neuron`**)
     - `PPL106 (2n)`: `+8,625` exc / `−605` inh (`7,089 KCab` → **`~3,545 KCab syn/neuron`** — **5.5–10.3× denser!**)
     - `PPL105 (2n)`: `+6,883` exc / `−1,375` inh (`2,874 KCab + 2,210 KCapbp` → **`~2,542 KC syn/neuron`**)
     - Under Wake-level `APL` inhibition (`apl_gain = 0.002`), `PAM_ab` is deeply sub-threshold while `PPL1_ab` fires briskly — and `DPM` fires at `70–80 Hz`!

---

## 2026-12-27 — `exp_b3_01b_sleep_replay_apl_dpm_probe` (`FlyWire v783`, `792.3 s`) — **`G_B1 = FAIL` (Uniform-`w_syn` Point-LIF `KCab → DAN_ab` Overwhelms `MBON11 → DAN_ab`)**

- **Script:** `experiments/arc3b/exp_b3_01b_sleep_replay_apl_dpm_probe.py`
- **Output:** `results/arc3b/exp_b3_01b_sleep_replay_apl_dpm_probe.json`
- **Design:** Counterbalanced `Clone-0 (A=Sugar, B=Bitter)` / `Clone-1 (B=Sugar, A=Bitter)` (`N=8/regime`), 2 interleaved Wake bouts (`4.6 s` sim, `eta=0.08`, `E_gamma` ONLY, `dW_ab = 0.000000`), 4 sleep-replay regimes (`ZERO` taste GRNs, `ZERO` external PAM/PPL1 DAN Poisson).

### Phase A — Counterbalanced Interleaved Wake Conditioning (`361.3 s`, `4.6 s` sim)
- `dW_gamma Frozen_max = 0.000000` | `Trained_mean = 0.340542 (max=39.6000)` | `dW_ab = 0.000000`
- Signed `dW` (Trained): `MBON_g_PAM = +0.00006`, `MBON_g_PPL1_only = −0.00009`, `MBON11 = −0.00029`

### Phase B — 4-Regime Sleep-Replay Sweep (`CS+ / CS− (Δ)` Hz, Raw `Trained vs Frozen`)
| Regime | `KC_g / KC_ab / DPM` | `MBON_g_PAM` (`Tr Δ`, `p`) | `MBON11` (`Tr Δ`, `p`) | `PAM_ab` (`Tr Δ`, `p`) | `PPL1_ab` (`Tr Δ`, `p`) | `PAM11 / PAM10 / PAM04` (`Tr CS+`) | `PPL106 / PPL105` (`Tr Δ`) |
|---|---|---|---|---|---|---|---|
| `Wake_APL_0.0020` | `1.2 / 0.5 / 79.7` | `−3.33` (`p=2.19e-2`) | `+6.12` (`p=1.35e-4`) | `0.00` (`p=1.00`) | `+0.44` (`p=9.47e-1`) | `0.00 / 0.00 / 0.00` | `−0.31 / +1.19` |
| `Sleep_APL_0.0005` | `2.6 / 1.1 / 139.8` | `−5.36` (`p=8.96e-3`) | `+14.88` (`p=5.39e-6`) | `0.00` (`p=1.00`) | `−0.38` (`p=9.68e-1`) | `0.00 / 0.00 / 0.00` | `−1.50 / +0.75` |
| `DeepSleep_APL_0.0000` | `6.8 / 5.1 / 237.6` | `−7.34` (`p=4.64e-2`) | `+17.44` (`p=6.19e-7`) | `−0.36` (`p=9.45e-1`) | `−1.25` (`p=9.45e-1`) | `2.24 / 3.33 / 2.78` | `−1.06 / −1.44` |
| `Sleep_APL_0.0002_DPM150` | `4.2 / 2.2 / 320.7` | `−6.19` (`p=4.39e-3`) | `+15.62` (`p=1.20e-3`) | `−0.04` (`p=7.34e-1`) | `−0.25` (`p=8.50e-1`) | `1.79 / 0.00 / 0.09` | `−0.88 / +0.38` |

### Clone-Centered Diagnostics (Removing Innate `Odor_B > Odor_A` `KC_ab` Baseline Offset!)
- **Note:** Raw Welch tests on `PPL1_ab` were dominated by huge opposing clone baselines (e.g. `Sleep_APL_0.0005`: `c0_Fr = −21.38`, `c1_Fr = +21.56 Hz`). Subtracting each clone's `Frozen` mean exposes the true learned shift cleanly:
  - **`MBON11`:** `Wake_APL` `+6.94 Hz (d=+2.40, p=2.95e-4)` → `Sleep_APL_0.0005` **`+15.31 Hz (d=+5.64, p=9.32e-8)`** → `DeepSleep` `+19.44 Hz (d=+4.31, p=9.16e-7)`
  - **`MBON_g_PAM`:** `Wake_APL` `−3.11 Hz (d=−2.99, p=6.64e-5)` → `Sleep_APL_0.0005` `−5.40 Hz (d=−3.21, p=3.04e-5)` → `DeepSleep` **`−6.62 Hz (d=−4.69, p=8.47e-7)`**
  - **`MBON_g_PPL1_only`:** `Sleep_APL_0.0005` **`+4.72 Hz (d=+2.99, p=7.53e-5)`**
  - **`DPM` (real endogenous sleep neuron!):** `Wake_APL` `+4.38 Hz (d=+1.32, p=0.0201)` → `Sleep_APL_0.0005` **`+8.00 Hz (d=+1.27, p=0.0237)`**
  - **`PAM10` (`DeepSleep_APL_0.0000`):** **`−0.52 Hz (d=−1.30, p=0.0238)`** *(same negative sign in both clones: `c0=−0.53`, `c1=−0.50`!)*
  - **`MBON_ab_PPL1` (`Sleep_APL_0.0005`):** **`−0.70 Hz (d=−1.39, p=0.0151)`** | **`Sleep_APL_0.0002_DPM150`:** `MBON_ab_PAM = −2.20 Hz (p=0.0305)`, `MBON_ab_PPL1 = −1.04 Hz (p=0.0403)`
  - **`PAM_ab` / `PPL1_ab` / `PAM11` / `PAM04` / `PPL106` / `PPL105`:** All non-significant (`p = 0.14–0.98`) even after clone centering.

### Phase C — Causal Lesions on Winning Regime (`Sleep_APL_0.0002_DPM150`)
| Metric | `Tr_Intact Δ` | `Frozen Δ` | `NoMB11 Δ` | `NoMBg Δ` | `vs Fr p` | `vs M11 p` | `vs MBg p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MBON_g_PAM` | `−6.19` | `+1.18` | `−7.46` | `−9.28` | `4.39e-03` | `6.05e-01` | `6.31e-01` |
| `MBON11` | `+15.62` | `+2.50` | `+11.06` | `+23.44` | `1.20e-03` | `1.47e-01` | `1.04e-01` |
| `PAM_ab` | `−0.04` | `+0.00` | `−0.08` | `−0.01` | `7.34e-01` | `8.42e-01` | `7.87e-01` |
| `PPL1_ab` | `−0.25` | `+2.09` | `−2.03` | `+0.91` | `8.50e-01` | `8.87e-01` | `9.03e-01` |
| `PAM11` | `−0.12` | `+0.06` | `−0.36` | `+0.04` | `6.60e-01` | `6.73e-01` | `6.19e-01` |
| `PAM10` | `−0.01` | `+0.00` | `+0.02` | `+0.00` | `3.51e-01` | `2.95e-01` | `3.51e-01` |
| `PAM04` | `−0.04` | `−0.02` | `−0.02` | `−0.04` | `8.86e-01` | `8.71e-01` | `9.85e-01` |
| `PPL106` | `−0.88` | `+1.25` | `−2.56` | `+1.00` | `8.91e-01` | `9.12e-01` | `8.92e-01` |
| `PPL105` | `+0.38` | `+2.94` | `−1.50` | `+0.81` | `7.84e-01` | `8.49e-01` | `9.46e-01` |

### Verified `v783` Top 2-Hop Relays (`MBON_g → X → DAN_ab`, `ge3`)
- **`MBON_g → X → PAM_ab`:** `MBON06 (+66,553)`, `DPM (−20,178)`, `CB4159 (−12,381)`, `MBON07 (+9,247)`, `CRE048 (−8,001)`, `MBON02 (+7,946)`, `SMP108 (−3,607)`, `MBON11 (+1,672)`, `SLP234 (−1,390)`, `CRE042 (−1,260)`.
- **`MBON_g → X → PPL1_ab`:** `DPM (−17,598)`, `MBON06 (+12,070)`, `CRE050 (+8,028)`, `MBON14 (−5,072)`, `SMP116 (−3,180)`, `LHMB1 (−2,855)`, `MBON29 (−1,926)`, `CRE069 (+1,729)`.

### Root-Cause Synthesis & Gate Verdict
- **`G_B1` Verdict:** **`FAIL`** (`sig_vs_frozen = []`, `sig_causal = []`) — honest clean negative result for uniform-`w_syn` point-LIF `KCab → DAN_ab` replay!
- **Why:** In `FlyWire v783`, the uniform point-neuron LIF treats axonal `KCab → DAN_ab` lobe synapses (`+2,874` to `+12,813` per subtype) identically to dendritic `MBON11 → DAN_ab` inputs (`−21` to `−55`). Relaxing `APL` woke up `PAM_ab` (`2.1–3.5 Hz` at `APL=0.0000`), but also drove massive innate `KCab → PPL1_ab` swings (`±21–38 Hz` opposing clone baselines) that swamped the real `−0.52 Hz` `PAM10` (`p=0.0238`) and `+8.00 Hz` `DPM` (`p=0.0237`) learned shifts.
- **What DID work remarkably strongly:** Wake `γ` training propagated **all the way into `MBON11` (`+15.31 Hz, d=+5.64, p=9.32e-8`), `MBON_g_PAM` (`−6.62 Hz, d=−4.69, p=8.47e-7`), `MBON_g_PPL1_only` (`+4.72 Hz, d=+2.99, p=7.53e-5`), `DPM` (`+8.00 Hz, d=+1.27, p=0.0237`), and `MBON_ab_PPL1`/`MBON_ab_PAM` (`d=−1.13..−1.39, p=0.015–0.040`)** with **zero** taste GRNs and **zero** external DAN Poisson!

---

## 2026-12-27 — Mac M4 **Job 18A** (`#537`, thread `t_64ffe74d`) — Complete Read-Only Cross-Sex Audit

Full archive mirrored on Mac at `AgentBridgeDrops/pulsed_gated_host/job18a_arc3b_sleep_consolidation_audit.json` (`680,845 B`).

### `18A-1` — Strict `γ` vs `α/β` Partition & `MaleCNS W5` DA-Muting Audit
- **`MaleCNS v1.0 r2_floor5`:** `KC_γ = 1,556`, `KC_αβ = 1,810`, `MBON_γ_only = 33 (18 PAM / 13 PPL1 / 2 oth)`, `MBON_αβ_only = 21 (10 PAM / 11 PPL1)`, `MBON_both = 4` (`MBON11, MBON22`: `[655, 1306, 1861, 2730]`), `DAN_γ_strict = 71 (67 PAM / 4 PPL1)`, `DAN_αβ_strict = 37 (33 PAM / 4 PPL1)`.
- **`FlyWire v783 ge3`:** `KC_γ = 2,489`, `KC_αβ = 1,771`, `MBON_γ_only = 30 (17 PAM / 12 PPL1 / 1 oth)`, `MBON_αβ_only = 21 (10 PAM / 11 PPL1)`, `MBON_both = 4` (`MBON11, MBON22`: `[27377, 32109, 59405, 116755]`), `DAN_γ_strict = 16 (12 PAM / 4 PPL1)`, `DAN_αβ_strict = 24 (20 PAM / 4 PPL1)`.
- **DA-Muting Flag (`MaleCNS W5` / `W1`):** `MaleCNS r2_floor5` (`W5`) mutes **100%** of outgoing `DAN → KC` edges to **`0.0`** (`DAN_γ → KC_γ`: raw `16,356` vs signed `0.0`; `DAN_αβ → KC_αβ`: raw `7,479` [PAM `5,559`, PPL1 `1,920`] vs signed `0.0`). In `v783 ge3`, `muted=False` (`DAN_αβ → KC_αβ` raw = signed = `2,558`).
- **100% Cross-Sex Signed Polarity Conservation (`MaleCNS r2_floor5` vs `v783 ge3`):**
  - `MBON11 → DAN_αβ_PAM` (`h1/h2`): `−25 / +97,268` vs `−16 / +60,511`
  - `MBON11 → DAN_αβ_PPL1` (`h1/h2`): `−89 / +153,477` vs `−28 / +86,721`
  - `MBON_αβ_only_PAM → PAM / PPL1` (`h1/h2`): `−375 / +20,506 | −193 / +39,467` vs `−293 / +7,371 | −96 / +11,145`
  - `MBON_αβ_only_PPL1 → PAM / PPL1` (`h1/h2`): `+145 / −76,088 | +31 / −106,768` vs `+102 / −36,479 | +185 / −28,843`

### `18A-2` — Orthogonal Interference Pair `Odor_C` / `Odor_D` (Gate `G_B3`)
- **`Odor_C = ['DL5', 'VA7l', 'VP2+']`** (`6n`, 3L/3R, 100% ACh): `v783 L=[15462,30002,73183], R=[34449,95101,126309]` | `MaleCNS L=[710,57056,132255], R=[179,128568,130825]`
- **`Odor_D = ['DA3', 'VM6', 'VP5+Z']`** (`8n`, 4L/4R, 100% ACh): `v783 L=[43496,64139,73922,138178], R=[61749,97194,109611,136507]` | `MaleCNS L=[394,2539,7237,12209], R=[126016,126538,129158,129678]`
- **Jaccard Overlaps:** All 5 new pairs `(A,C),(A,D),(B,C),(B,D),(C,D)` pass `J < 0.15` in all 8 matrices (`max_new_primary = 0.1279`, `max_new_all8 = 0.1380`). Note: pre-existing `(A,B)` is `0.1293/0.1077` in `v783 ge3`, `0.0952` in `MaleCNS KC_αβ`, and `0.1694` (`0.1784` `ge1`) in `MaleCNS KC_γ`.

### `18A-3` — `FB6A_dFB` / `ER5` / `ExR1` → `MBON11` / `DAN_αβ_strict` Signed 2-Hop Relays
- `FB6A_dFB → MBON11`: `v783 ge3` `h2 = −14,142` (`PPL101 −13,780`, `OA-VPM3 −362`) | `MaleCNS r2_floor5` `h2 = 0` (**raw `146,640`**, DA-muted in `W5`!).
- `FB6A_dFB → DAN_αβ_PAM`: `v783 h1=−51, h2=+4,733` (`FB6A +2,151`, `SIP046 +1,268`, `FB6A_c +850`) | `MaleCNS h1=−155, h2=+54,672` (`FB6A_a +23,827`, `FB6A_c +10,916`, `FB6C_b +9,992`).
- `FB6A_dFB → DAN_αβ_PPL1`: `v783 h2=−1,513` (`SMP186 −1,430`, `FB6Q +154`) | `MaleCNS h2=−2,335` (`SMP186 −4,346`, `FB6Q +1,530`).
- `ER5` and `ExR1`: **0** direct 1-hop or 2-hop edges to `MBON11`, `DAN_αβ_PAM`, or `DAN_αβ_PPL1` in either brain (only 3-hop paths!).

---

## 2026-12-27 — Mac M4 **Job 18B** (`#539`, thread `t_64ffe74d`) — Web App `v3.0` Manifest & Cross-Sex `DAN_ab` / `DPM` / `APL` Audit

Full archive mirrored on Mac at `AgentBridgeDrops/pulsed_gated_host/job18b_v3_manifest_and_dan_ab_audit.json` (`168,578 B`).

### `18B-1` — Unified Web App `v3.0` (`FLYSUB02`) Sizing & Chain Integrity
| Regime | `N` unique | `E_static` (signed/raw) | Plastic `E_γ / E_αβ / E_other` | `FLYSUB02` `.bin` (9B+flag) | Broken 1-hop (`signed`) |
|---|---:|---:|---:|---:|---|
| `v783_ge3` | **6,941** | 114,727 / 114,727 | 14,227 / 13,725 / 7,991 | **1.117 MB** | `MBON→FC2` only |
| `v783_ge1` | **6,941** | 573,654 / 573,654 | 28,849 / 19,475 / 13,937 | **5.056 MB** | `MBON→FC2` only |
| `malecns_r2_floor5` | **5,716** | 127,265 / 139,413 | 14,318 / 11,768 / 7,410 | **1.201 MB** | `MBON→FC2`, `FB1H→hDelta*`, `DPM→APL/KC` (DA-muted in `W5`!) |
| `malecns_ge1` | **5,716** | 945,513 / 1,089,011 | 25,782 / 21,121 / 14,307 | **8.224 MB** | `FB1H→hDelta*`, `DPM→APL/KC` (DA-muted in `W5`!) |

- **Exporter Catch:** In `MaleCNS v1.0`, preserve raw/neuromodulatory weights on `FB1H → hDeltaB/J/HCG` (`1,699` raw syn) and `DPM → APL/KC` (`3,521 / 30,655` raw syn) so the browser `v3.0` engine stays live.

### `18B-2` — Cross-Sex Per-Neuron `DAN_ab` Axonal/Dendritic Drive & `DPM`/`APL` Lobe Coverage
- **`PPL106` per-neuron `KC_αβ` input:** `2,520.5` (`v783_ge3`) / `2,404.0` (`MaleCNS r2_floor5`) vs `PAM04/09/10/11` `67.9–309.0` (`v783_ge3`) / `20.6–342.7` (`MaleCNS r2_floor5`) — **`~8–37×` (`v783`) and `~7–117×` (`MaleCNS`) stronger**!
- **`DPM` & `APL` symmetric lobe bridging (`v783_ge3`):** `DPM IN`: `KC_γ 29,951`, `KC_αβ 24,841`; `DPM OUT`: `KC_γ 1,413`, `KC_αβ 1,803`, `MBON_γ_only 1,956`, `MBON_αβ_only 593`. `APL IN`: `KC_γ 50,712`, `KC_αβ 41,453`; `APL OUT`: `KC_γ −41,935`, `KC_αβ −35,434`. In `MaleCNS r2_floor5`, `W5` zeros all `DPM` outgoing & `DAN → DPM/APL` edges while keeping `APL` GABAergic edges live.

---

## 2026-12-27 — `exp_b3_02_dpm_mbon11_consolidation` (`FlyWire v783`, `958.3 s`) — **`G_B2 = FAIL` on strict `dVal05 p < 0.01`, `PASS` on ALL 5 `M_ab` Weight Controls (`d = +1.69..+5.08`) + Exact `E_gamma` Wipe**

- **Script:** `experiments/arc3b/exp_b3_02_dpm_mbon11_consolidation.py`
- **Outputs:** `results/arc3b/exp_b3_02_dpm_mbon11_consolidation.json`, `results/arc3b/exp_b3_02_dpm_mbon11_consolidation.png`
- **Isolation & Zero-Cheating Verified:**
  - Phase A Wake (`245.9 s`, `B=16`, `4.6 s`): `dW_g Frozen_max = 0.000000`, `Trained_mean = 0.340542`, `dW_ab_wake_max = 0.000000`.
  - Phase B Sleep (`414.3 s`, `B=48`, `5.0 s`, `APL=0.0005`, ZERO Sugar/Bitter GRNs, ZERO external PAM/PPL1 DAN or DPM Poisson): `dW_g_sleep_max = 0.000000`, `dW_ab_arm0 (WakeOnly) = 0.000000`, `dW_ab_arm3 (NoDPM) = 0.000000`.
  - **Killer Wipe Verified:** `max|E_gamma − w_init| = 0.000000` across all 48 lanes before Phase C recall!
  - Fix applied before final run: `SoftEINormBank` gated on `plast_ab.ever_updated` so un-updated lanes (`NoDPM`) avoid `~2.67e-5` float32 `1e-6` epsilon rounding drift.
- **Odor-Selective `KC_ab` Edges:** `A_only = 287`, `B_only = 588` (`A → PAM = 1,276`, `A → PPL1 = 1,087`).

### 6 Counterbalanced Arms (`N = 8/arm` = 4 Clone-0 + 4 Clone-1)
| Arm | Sleep `DPM / MB11` | `|dW_ab|` | `M_ab_w` (`c0 / c1`) | Post-Wipe `ΔVal05` (`dr05 Hz`) | Post-Wipe `ΔVal20` | Post-Wipe `γ_dVal` / `MB11_Δ` |
|---|---:|---:|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `137.7 / 107.7` | `0.00000` | `+0.0000 ± 0.0000` (`0.000 / 0.000`) | `+0.0134 ± 0.2960` (`−0.20`) | `−0.0326` | `+0.001 / −1.38` |
| **`Sleep_Intact_DPM_MBON11`** | `140.0 / 111.9` | `0.53562` | **`+1.0012 ± 0.2787`** (`+0.850 / +1.153`) | **`+0.7932 ± 0.6698`** (**`+23.94`**) | **`+0.8023`** | `−0.021 / +6.94` |
| `Sleep_Frozen_Naive_g` | `139.2 / 112.2` | `0.60757` | `+0.3297 ± 0.4893` (`+0.235 / +0.424`) | `+0.1473 ± 0.2291` (`+10.65`) | `+0.2872` | `−0.007 / +1.38` |
| `Sleep_NoDPM_Lesion` | `0.0 / 80.2` | `0.00000` | `+0.0000 ± 0.0000` (`0.000 / 0.000`) | `+0.0042 ± 0.2905` (`−0.15`) | `+0.0291` | `−0.001 / −1.38` |
| `Sleep_NoMBON11_Memory` | `137.2 / 111.2` | `0.55894` | `+0.0419 ± 0.5095` (`+0.212 / −0.129`) | `+0.0862 ± 0.1453` (`+4.26`) | `+0.0615` | `−0.005 / −1.81` |
| `Sleep_Shuffled_Locks` | `137.0 / 108.0` | `0.58803` | `+0.3709 ± 0.0876` (`+0.407 / +0.335`) | `+0.1990 ± 0.1349` (`+4.18`) | `+0.1717` | `−0.014 / +3.06` |

### Welch t-tests: `Sleep_Intact_DPM_MBON11` vs ALL 5 Controls
| Control | `M_ab_w` (`Δ`, `d`, `p`) | `ΔVal05` raw (`Δ`, `d`, `p`) | `ΔVal05` cc `p` | `ΔVal20` (`Δ`, `p`) | Post-hoc `drate05` (`Δ Hz`, `d`, `p`) |
|---|---|---|---|---|---|
| `WakeOnly_NoSleep` | `+1.0012`, `d=+5.08`, **`p=1.93e-5`** | `+0.7798`, `d=+1.51`, `p=1.36e-2` | **`2.58e-3`** | `+0.8349`, **`2.21e-3`** | `+24.14`, `d=+5.62`, **`2.58e-8`** |
| `Sleep_Frozen_Naive_g` | `+0.6714`, `d=+1.69`, **`p=6.14e-3`** | `+0.6459`, `d=+1.29`, `p=3.07e-2` | `3.13e-2` | `+0.5150`, `5.45e-2` | `+13.29`, `d=+1.04`, `7.24e-2` |
| `Sleep_NoDPM_Lesion` | `+1.0012`, `d=+5.08`, **`p=1.93e-5`** | `+0.7889`, `d=+1.53`, `p=1.28e-2` | **`2.49e-3`** | `+0.7731`, **`3.67e-3`** | `+24.08`, `d=+5.25`, **`5.05e-8`** |
| `Sleep_NoMBON11_Memory` | `+0.9593`, `d=+2.34`, **`p=7.07e-4`** | `+0.7070`, `d=+1.46`, `p=2.03e-2` | `1.86e-2` | `+0.7408`, **`4.49e-3`** | `+19.68`, `d=+1.36`, `2.69e-2` |
| `Sleep_Shuffled_Locks` | `+0.6303`, `d=+3.05`, **`p=2.41e-4`** | `+0.5942`, `d=+1.23`, `p=4.10e-2` | `4.96e-2` | `+0.6306`, `1.12e-2` | `+19.76`, `d=+2.53`, **`5.26e-4`** |

### Gate Verdict & Diagnosis
- **`G_B2` Verdict:** **`FAIL`** (`wt_all5 = True`, `raw05_all5 = False`, `cc05_all5 = False`, `wipe_zero = True`).
- **Clear real consolidation effect + exact fix needed for `exp_b3_02b`:**
  1. **Real independent `γ → α/β` storage works!** `8/8` `Sleep_Intact` flies consolidated `M_ab_w = +1.0012` (`[+0.594 .. +1.286]`), beating ALL 5 controls at `p ≤ 6.14e-3 (d = +1.69..+5.08)`. Even after completely wiping `E_gamma` to naive `w_init` (`γ_dVal = −0.021`), `8/8` flies expressed **`+23.94 ± 4.57 Hz`** (`[+16.12 .. +30.17 Hz]`) on strict non-overlapping `MBON_αβ_only`!
  2. **Why `ΔVal05` missed `p < 0.01`:** `m11_deadzone = 3.0 Hz` was too tight, allowing random `±3 Hz` baseline noise inside `Sleep_Frozen_Naive_g` to self-amplify (`M_ab_w = +0.3297, range [−0.560 .. +0.747]`). Raising `m11_deadzone` (`3.0 → 6.0 Hz`, since `Trained` `MBON11` shifts `+15.31 Hz` vs `Naive` `±2–3 Hz`!) should zero out `Naive_g` spurious drift while preserving `Sleep_Intact`!

---

## 2026-12-27 — `exp_b3_02b_dpm_mbon11_clean_gate` (`FlyWire v783`, `N=16/arm`, `1,905.2 s`) — **`G_B2 = FAIL` (4/5 Controls `p ≤ 1.50e-3`, `NoMBON11_Memory` `p = 0.0216 / 0.0401`, Exact `E_gamma` Wipe)**

- **Script:** `experiments/arc3b/exp_b3_02b_dpm_mbon11_clean_gate.py`
- **Outputs:** `results/arc3b/exp_b3_02b_dpm_mbon11_clean_gate.json`, `results/arc3b/exp_b3_02b_dpm_mbon11_clean_gate.png`
- **Changes vs `exp_b3_02`:** `m11_deadzone = 6.0 Hz`, `m11_span = 12.0 Hz`, `eta_ab = 0.16`, ABBA replay order, `N = 16/arm` across 2 independent seeds (`42` & `1042`).
- **Killer Wipe Verified:** `max|E_gamma − w_init| = 0.000000` in both replicates (`Rep 1: 951.8 s`, `Rep 2: 949.9 s`).
- **Replicate Consistency (`Sleep_Intact` vs `Frozen_Naive_g` / `NoMBON11` / `Shuffled`):**
  - `Rep 1 (seed=42)`: `M_ab = +0.4811` vs `−0.0869 / +0.0846 / +0.1955` | `dVal05 = +0.4325` vs `−0.2669 / +0.3296 / +0.2788`
  - `Rep 2 (seed=1042)`: `M_ab = +0.8588` vs `−0.0895 / +0.0040 / −0.0607` | `dVal05 = +0.8762` vs `−0.2806 / −0.0760 / −0.0461`

### Pooled `N = 16/arm` Results (`E_gamma` Wiped to `w_init`)
| Arm | `M_ab_w` | Post-Wipe `ΔVal05` (`dr05 Hz`) | Post-Wipe `ΔVal20` | `γ_dVal` / `MB11_Δ` |
|---|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `+0.0000 ± 0.0000` | `−0.0078 ± 0.2998` (`−0.46`) | `−0.0269` | `+0.002 / −0.84` |
| **`Sleep_Intact_DPM_MBON11`** | **`+0.6699 ± 0.5884`** | **`+0.6543 ± 0.5075`** (`+7.38`) | **`+0.4384`** | `−0.005 / +0.06` |
| `Sleep_Frozen_Naive_g` | `−0.0882 ± 0.7320` | `−0.2737 ± 0.6077` (`+0.45`) | `−0.1561` | `−0.007 / +1.50` |
| `Sleep_NoDPM_Lesion` | `+0.0000 ± 0.0000` | `+0.0127 ± 0.2887` (`−0.08`) | `+0.0100` | `−0.002 / −0.97` |
| `Sleep_NoMBON11_Memory` | `+0.0443 ± 0.8402` | `+0.1268 ± 0.8313` (`+0.51`) | `+0.0838` | `−0.000 / −1.41` |
| `Sleep_Shuffled_Locks` | `+0.0674 ± 0.2297` | `+0.1164 ± 0.3310` (`−0.61`) | `+0.1828` | `−0.002 / −0.91` |

### Welch t-tests (`N=16/arm`): `Sleep_Intact_DPM_MBON11` vs ALL 5 Controls
| Control | `M_ab_w` (`d`, `p`) | `ΔVal05` raw (`d`, `p`) | `ΔVal05` cc `p` | `dr05` (`Δ Hz`, `p`) | `ΔVal20 p` |
|---|---|---|---|---|---|
| `WakeOnly_NoSleep` | `d=+1.61`, **`p=3.80e-4`** | `d=+1.59`, **`p=1.47e-4`** | **`2.40e-4`** | `+7.84`, `5.36e-2` | `1.24e-2` |
| `Sleep_Frozen_Naive_g` | `d=+1.14`, **`p=3.11e-3`** | `d=+1.66`, **`p=5.98e-5`** | **`3.72e-5`** | `+6.93`, `1.86e-1` | `2.02e-2` |
| `Sleep_NoDPM_Lesion` | `d=+1.61`, **`p=3.80e-4`** | `d=+1.55`, **`p=1.96e-4`** | **`3.02e-4`** | `+7.47`, `6.45e-2` | `2.03e-2` |
| `Sleep_NoMBON11_Memory` | `d=+0.86`, `p=2.16e-2` | `d=+0.77`, `p=4.01e-2` | `3.16e-2` | `+6.87`, `2.02e-1` | `2.10e-1` |
| `Sleep_Shuffled_Locks` | `d=+1.35`, **`p=1.13e-3`** | `d=+1.26`, **`p=1.50e-3`** | **`1.29e-3`** | `+7.99`, `8.70e-2` | `1.66e-1` |

### Honest Assessment
- Raising `m11_deadzone` (`3.0 → 6.0 Hz`) + ABBA ordering **completely killed** spurious drift in BOTH `Sleep_Frozen_Naive_g` (`+0.330 → −0.088`, `dVal05 p = 5.98e-5`) and `Sleep_Shuffled_Locks` (`+0.371 → +0.067`, `dVal05 p = 1.50e-3`), and crushed `WakeOnly` (`1.47e-4`) and `NoDPM` (`1.96e-4`).
- Formally **`G_B2 = FAIL`** strictly because `Sleep_NoMBON11_Memory` had high bimodal spread (`SD = 0.840`, centered at `+0.044`), giving `p = 0.0216` (`M_ab`) / `p = 0.0401` (`dVal05`) instead of `< 0.01` — consistent with `MBON_g_only` still retaining Wake memory in Arm 4 and sending secondary indirect drive to `MBON11`.

---

## 2026-12-27 — `exp_b3_03_catastrophic_forgetting` (`FlyWire v783`, `N=8/arm`, `983.0 s`) — **`G_B3 = FAIL` on `α/β` `drate` `p < 0.01` (Large Opposite-Sign Dual-Timescale Split Verified; Underpowered `N=8` Variance)**

- **Script:** `experiments/arc3b/exp_b3_03_catastrophic_forgetting.py`
- **Outputs:** `results/arc3b/exp_b3_03_catastrophic_forgetting.json`, `results/arc3b/exp_b3_03_catastrophic_forgetting.png`
- **Orthogonal Interference Pair (Mac `18A-2`):** `Odor_C = [15462, 30002, 73183, 34449, 95101, 126309]` (`DL5, VA7l, VP2+`), `Odor_D = [43496, 64139, 73922, 138178, 61749, 97194, 109611, 136507]` (`DA3, VM6, VP5+Z`).
- **Post-Sleep Consolidation:** `m_ab_post_sleep_mean = +0.7411` | **Wake 2 Isolation:** `dw_ab_wake2_max = 0.000000`.

### Final 4-Odor Dual-Compartment Recall (`APL = 0.0005`, `N = 8/arm`)
| Arm | Long-Term `α/β (A/B)` (`dVal`) | Short-Term `γ (A/B)` | New Orthogonal `γ (C/D)` | `α/β (C/D)` |
|---|---:|---:|---:|---:|
| `Consolidated_NoInterference` | `+6.41 Hz` (`+0.636`) | `+9.26 Hz` | `+0.02 Hz` | `+0.18 Hz` |
| `Consolidated_Wake2_CD` | `+6.39 Hz` (`+0.674`) | `+6.36 Hz` | **`+5.19 Hz`** | `+0.45 Hz` |
| `Consolidated_Wake2_AB_Reversal` | `+6.11 Hz` (`+0.650`) | **`−7.65 Hz`** | `−0.21 Hz` | `+0.21 Hz` |
| `Unconsolidated_Wake2_AB_Rev` | `+0.27 Hz` (`+0.054`) | `−8.42 Hz` | `+0.39 Hz` | `+0.07 Hz` |

### Welch t-tests
- **Pre-registered `drate` (`Hz`):**
  - `CD retains α/β(A/B) vs NoSleep`: `Δ = +6.11 Hz, d = +0.60, p = 2.65e-1` (`FAIL`)
  - `CD learns γ(C/D) vs NoIntf`: **`Δ = +5.17 Hz, d = +3.73, p = 4.52e-6`** (`PASS`)
  - `ABRev retains α/β(A/B) vs NoSleep`: `Δ = +5.84 Hz, d = +0.52, p = 3.32e-1` (`FAIL`)
  - `ABRev flips γ(A/B) vs NoIntf`: **`Δ = −16.91 Hz, d = −5.40, p = 4.89e-8`** (`PASS`)
- **Post-hoc normalized `dVal` (`α/β(A/B)` vs `NoSleep = +0.054`):**
  - `Consolidated_NoInterference`: `+0.636` (`d = +1.25, p = 3.20e-2`)
  - `Consolidated_Wake2_CD`: `+0.674` (`d = +1.31, p = 2.62e-2`)
  - `Consolidated_Wake2_AB_Reversal`: `+0.650` (`d = +1.26, p = 3.12e-2`)

### Honest Assessment
- **`G_B3` Verdict:** **`FAIL`** (`cd_ret = False`, `cd_new = True`, `rev_ret = False`, `rev_g = True`).
- Visually and directionally, the dual-timescale split is unmistakable: **even after Wake 2 reverses `γ(A/B)` from `+9.26 → −7.65 Hz` (`p = 4.89e-8`), `α/β(A/B)` remains completely intact at `+6.11 Hz` (`dVal = +0.650` vs `NoSleep +0.054`)**, and Wake 2 teaches orthogonal `γ(C/D)` (`+5.19 Hz, p = 4.52e-6`) without perturbing `α/β(A/B)` (`+6.39 Hz`). At `N = 8/arm`, opposing innate `KC_αβ` clone counts (`416 vs 717`) inflate raw `drate` SD (`±14 Hz`), driving the formal `FAIL` (`p = 0.265 / 0.332` on `drate`, `p = 0.026–0.032` on `dVal`).

---

## 2026-12-27 — Web App `v3.0` (`FLYSUB02`) Exported, Verified & Deployed Live (`main 0a8d119`, `gh-pages 19dbb93`)

- **Exporter:** `demo/scripts/export_v783_subconnectome_v3.py` → `demo/assets/v783_subconnectome_v3.bin` (`3.909 MB`, `N = 9,379`, `E_static = 811,795`, `E_plastic = 62,261` [`e_gamma=26,003`, `e_ab=14,617`, `e_other=21,641`]).
- **Node.js `v3.0` Parity Gate (`demo/scripts/test_browser_engine_v3.mjs`):** `G1 MN9=127.0 Hz`, `G2 Bitter=8.0 Hz`, `G3 LH1=+44.0 Hz`, **`G5 CX Compass peak=70.0 Hz, R²=0.948`**, **`G6 FB1H Odor=43.8 / Sugar=0.0 / Bitter=71.9 Hz`**, `G7 DPM=35.6 / MBON11=31.9 Hz` (all **PASS**).
- **Live URL:** `https://zatamite.github.io/pulsed-gated-host/` (with `FLYSUB01` fallback preserved).

---

## 2026-12-27 — `exp_b3_03b_catastrophic_forgetting_powered` (`FlyWire v783`, `N=16/arm`, `1,952.6 s`) — **`G_B3 = PASS` (ALL 4 Pre-Registered Endpoints + `cc dVal` + Raw `drate`!)**

- **Script:** `experiments/arc3b/exp_b3_03b_catastrophic_forgetting_powered.py`
- **Outputs:** `results/arc3b/exp_b3_03b_catastrophic_forgetting_powered.json`, `results/arc3b/exp_b3_03b_catastrophic_forgetting_powered.png`
- **Pre-Registered Design:** Two independent `B = 32` replicates (`seeds = [42, 1042]`, pooled `N = 16/arm`). Primary `α/β(A/B)` retention endpoint = normalized `dVal_ab`; `cc dVal` and raw `drate` reported transparently. Orthogonality pair `Odor_C`/`Odor_D` unchanged from Mac `18A-2`. Strict Wake 2 isolation verified in both replicates: **`dw_ab_wake2_max = 0.000000`**.

### Per-Replicate Consistency
- **`Rep 1 (seed=42, 973.6 s, M_ab post-sleep = +0.7010)`:**
  - `Consolidated_NoInterference`: `α/β(A/B) dVal = +0.6132 ± 0.5973` (`+5.64 Hz`) | `γ(A/B) = +9.54 Hz` | `γ(C/D) = +0.36 Hz` | `α/β(C/D) = +0.01 Hz`
  - `Consolidated_Wake2_CD`: `α/β(A/B) dVal = +0.6365 ± 0.6135` (`+5.47 Hz`) | `γ(A/B) = +6.65 Hz` | `γ(C/D) = +5.20 Hz` | `α/β(C/D) = +0.44 Hz`
  - `Consolidated_Wake2_AB_Reversal`: `α/β(A/B) dVal = +0.6420 ± 0.6129` (`+5.58 Hz`) | `γ(A/B) = −7.83 Hz` | `γ(C/D) = +0.04 Hz` | `α/β(C/D) = +0.26 Hz`
  - `Unconsolidated_Wake2_AB_Rev`: `α/β(A/B) dVal = +0.0694 ± 0.2732` (`+0.50 Hz`) | `γ(A/B) = −8.35 Hz` | `γ(C/D) = +0.15 Hz` | `α/β(C/D) = +0.02 Hz`
- **`Rep 2 (seed=1042, 975.6 s, M_ab post-sleep = +1.1773)`:**
  - `Consolidated_NoInterference`: `α/β(A/B) dVal = +1.2018 ± 0.3671` (`+20.08 Hz`) | `γ(A/B) = +8.84 Hz` | `γ(C/D) = −0.07 Hz` | `α/β(C/D) = +0.46 Hz`
  - `Consolidated_Wake2_CD`: `α/β(A/B) dVal = +1.1889 ± 0.3524` (`+19.17 Hz`) | `γ(A/B) = +5.31 Hz` | `γ(C/D) = +5.32 Hz` | `α/β(C/D) = +0.49 Hz`
  - `Consolidated_Wake2_AB_Reversal`: `α/β(A/B) dVal = +1.2052 ± 0.3780` (`+19.57 Hz`) | `γ(A/B) = −9.57 Hz` | `γ(C/D) = +0.69 Hz` | `α/β(C/D) = +0.76 Hz`
  - `Unconsolidated_Wake2_AB_Rev`: `α/β(A/B) dVal = +0.0725 ± 0.2986` (`+0.24 Hz`) | `γ(A/B) = −8.82 Hz` | `γ(C/D) = −0.51 Hz` | `α/β(C/D) = −0.28 Hz`

### Pooled `N = 16/arm` Summary
| Arm | Long-Term `α/β(A/B) dVal` | `α/β(A/B) drate` | Short-Term `γ(A/B)` | New `γ(C/D)` | `α/β(C/D)` |
|---|---:|---:|---:|---:|---:|
| `Consolidated_NoInterference` | `+0.9075 ± 0.5673` | `+12.86 ± 13.85 Hz` | `+9.19 ± 2.41 Hz` | `+0.15 ± 1.34 Hz` | `+0.23 ± 0.64 Hz` |
| `Consolidated_Wake2_CD` | `+0.9127 ± 0.5612` | `+12.32 ± 13.34 Hz` | `+5.98 ± 1.83 Hz` | **`+5.26 ± 1.74 Hz`** | `+0.47 ± 0.70 Hz` |
| `Consolidated_Wake2_AB_Reversal` | `+0.9236 ± 0.5715` | `+12.58 ± 14.12 Hz` | **`−8.70 ± 2.98 Hz`** | `+0.36 ± 1.22 Hz` | `+0.51 ± 0.62 Hz` |
| `Unconsolidated_Wake2_AB_Rev` | `+0.0709 ± 0.2765` | `+0.37 ± 4.49 Hz` | `−8.58 ± 2.88 Hz` | `−0.18 ± 1.36 Hz` | `−0.13 ± 0.34 Hz` |

### Pre-Registered Gate `G_B3` Welch t-tests (`N = 16/arm`)
| Comparison | Metric | `Δ` | Cohen's `d` | `p` | Secondary (`cc p` / `drate p`) | Verdict |
|---|---|---:|---:|---:|---|---|
| `CD` retains `α/β(A/B)` vs `NoSleep` | `dVal_ab` | **`+0.8418`** | **`+1.90`** | **`2.14e-05`** | `cc p=3.27e-04 (d=+1.63)` / `drate p=3.16e-03 (d=+1.20)` | **PASS** |
| `CD` learns `γ(C/D)` vs `NoIntf` | `drate_g` | **`+5.12 Hz`** | **`+3.30`** | **`4.24e-10`** | — | **PASS** |
| `ABRev` retains `α/β(A/B)` vs `NoSleep` | `dVal_ab` | **`+0.8527`** | **`+1.90`** | **`2.26e-05`** | `cc p=2.90e-04 (d=+1.65)` / `drate p=4.03e-03 (d=+1.16)` | **PASS** |
| `ABRev` flips `γ(A/B)` vs `NoIntf` | `drate_g` | **`−17.89 Hz`** | **`−6.61`** | **`1.25e-17`** | — | **PASS** |

### Verdict & Honest Caveats
- **`G_B3` Verdict:** **`PASS`** (`cd_ret = True`, `cd_new = True`, `rev_ret = True`, `rev_g = True`). Even raw `drate_ab` (which failed at `N=8` in `exp_b3_03`) passes at `p = 3.16e-03` / `4.03e-03` (`d = +1.16..+1.20`).
- **Seed variance caveat:** Consolidation magnitude differed cleanly between seeds (`R1 M_ab = +0.7010`, `dVal ≈ +0.63`, ~3/8 lanes near 0; `R2 M_ab = +1.1773`, `dVal ≈ +1.20`), matching the spread seen in `exp_b3_02b`. Dual-timescale preservation itself held identically in both replicates (`R1: +0.613 → +0.637 / +0.642`; `R2: +1.202 → +1.189 / +1.205`).
- **Architectural gating caveat:** Wake 2 `α/β` protection relies on `eta_ab = 0` during waking (`dw_ab_wake2_max = 0.000000`). This proves real-connectome dual-compartment coexistence, zero readout crosstalk, and simultaneous opposite-sign `γ` vs `α/β` memory — it does **not** prove endogenous suppression of `α/β` overwriting if `E_ab` plasticity remained unlocked during wake.

---

## 2026-12-28 — `exp_b3_04a_malecns_sleep_probe` (`MaleCNS v1.0 r2_floor5`, `400.4 s`) — **Cross-Sex `G_B1` Clone-Centered `PPL106` Hit (`p = 3.78e-04`)**

- **Script:** `experiments/arc3b/exp_b3_04a_malecns_sleep_probe.py`
- **Output:** `results/arc3b/exp_b3_04a_malecns_sleep_probe.json`
- **Verified Partition & `W5` `DPM` Audit:** `N = 164,587 | E = 6,085,860 | APL = (904, 502) | DPM = [1618, 2403] | MBON11 = [655, 1306] | KC_g = 1,557 | KC_ab = 1,810 | MBON_g_only = 33 (18 PAM / 13 PPL1) | MBON_ab_only = 21 (10 PAM / 11 PPL1) | DAN_g_strict = 235 (PAM_top40=40 / PPL1=10) | DAN_ab_strict = 74 (70 PAM / 4 PPL1: PAM04=31, PAM11=15, PAM10=15, PAM09=9, PPL106=2, PPL105=2) | E_gamma = 13,381 | E_ab = 9,771`.
  - **`W5` `DPM` IN:** `4,181` raw edges (`100,143` syn) / **`3,924` signed edges LIVE** in `mc.pre_arr`.
  - **`W5` `DPM` OUT:** `3,651` raw edges (`44,611` syn) / **`0` signed edges** (DA-muted in `W5`).
- **Orthogonal `Odor_C`/`Odor_D` (Mac `18A-2`, verified `100% ACh`):** `Odor_C = [710, 57056, 132255, 179, 128568, 130825]`, `Odor_D = [394, 2539, 7237, 12209, 126016, 126538, 129158, 129678]`.
- **Zero-Cheating Verified:** `ZERO` Sugar/Bitter GRNs and `ZERO` external `DAN`/`DPM` Poisson during Phase B replay.

### 3-Regime Clean Offline Replay (`CS+ / CS− Hz`, Clone-Centered `ccΔ` & Raw `p`)
| Regime | `DPM` (2n) | `MBON11` (`ccΔ`, `p`) | `MBON_g_PAM` (`ccΔ`, `p`) | `MBON_ab_PAM` (`ccΔ`, `p`) | `PPL1_ab` (`ccΔ`, `p` / `raw p`) | `PPL106` (`ccΔ`, `p` / `raw p`) | `PAM_ab` (`Tr`) |
|---|---|---|---|---|---|---|---|
| `Wake_APL_0.0020` | `60.1 / 55.9` | `+20.50` (`8.11e-8`) | `−7.29` (`1.19e-7`) | `−0.95` (`6.28e-4`) | `+0.35` (`0.499` / `0.938`) | `+0.36` (`0.488` / `0.935`) | `0.00` |
| `Sleep_APL_0.0005` | **`123.4 / 119.4`** | **`+57.31` (`3.18e-7`)** | **`−14.97` (`2.27e-9`)** | **`−4.45` (`4.96e-6`)** | **`−4.03` (`5.82e-3` / `0.657`)** | **`−8.06` (`5.82e-3` / `0.657`)** | `0.00` |
| `DeepSleep_APL_0.0000` | `308.8 / 306.6` | **`+82.50` (`4.55e-9`)** | **`−20.26` (`6.29e-9`)** | **`−5.64` (`8.31e-4`)** | **`−6.97` (`3.49e-3` / `0.185`)** | **`−13.94` (`3.78e-4` / `0.185`)** | `13.3` |

- **Key Finding:** With zero taste GRNs and zero external DAN injection, `MaleCNS v1.0 r2_floor5` naturally reproduced `DPM ≈ 123 Hz` (matching `v783`'s `140 Hz`), `MBON11` **`3.7×` stronger** (`+57.31` vs `+15.31 Hz`), and significant clone-centered **`PPL106` / `PPL1_ab`** modulation (`p = 5.82e-3` at `APL=0.0005`, **`p = 3.78e-4`** at `APL=0.0000`). Raw `p` stayed `0.657 / 0.185` due to opposing innate clone baselines. (`PAM04/11 = 0.00 Hz` even in `DeepSleep`; `PAM10 = 11.1`, `PAM09 = 85.2 Hz`.)

---

## 2026-12-28 — `exp_b3_04b_malecns_consolidation` (`MaleCNS v1.0 r2_floor5`, `N=16/arm`, `2,725.4 s`) — **`G_B4 = FAIL` (Partial Cross-Sex Replication + Critical Sign/Clone Finding)**

- **Script:** `experiments/arc3b/exp_b3_04b_malecns_consolidation.py`
- **Outputs:** `results/arc3b/exp_b3_04b_malecns_consolidation.json`, `results/arc3b/exp_b3_04b_malecns_consolidation.png`
- **Design:** Zero-retuning transfer of exact `FlyWire v783` hyperparameters (`m11_deadzone = 6.0 Hz`, `m11_span = 12.0 Hz`, `eta_ab = 0.16`, `dpm_lo = 60.0 Hz`, `dpm_span = 40.0 Hz`, ABBA order, seeds `[42, 1042]`). Verified exact `wipe_max = 0.000000` (Part A) and `dw_ab_wake2_max = 0.000000` (Part B) in both replicates.

### Part A — Cross-Sex `G_B2` Post-Wipe Consolidation (`N = 16/arm`, `E_γ` Wiped to `w_init`)
| Arm | `M_ab_w` | Post-Wipe `dVal05` | Post-Wipe `drate05` | `dVal20` | `γ_dVal05` |
|---|---:|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `+0.0000 ± 0.0000` | `+0.0454 ± 0.2617` | `+1.00 Hz` | `−0.0282` | `+0.007` |
| **`Sleep_Intact_DPM_MBON11`** | **`+0.6077 ± 0.1651`** | `+0.0995 ± 0.2164` | **`−6.79 Hz`** | `−0.0862` | `+0.010` |
| `Sleep_Frozen_Naive_g` | `−0.0469 ± 0.3665` | `−0.0539 ± 0.5033` | `+0.61 Hz` | `−0.0040` | `−0.137` |
| `Sleep_NoDPM_Lesion` | `+0.0000 ± 0.0000` | `−0.0059 ± 0.2362` | `+0.30 Hz` | `+0.0188` | `+0.056` |
| `Sleep_NoMBON11_Memory` | **`+0.7087 ± 0.5075`** | **`+0.5212 ± 0.7238`** | **`+5.03 Hz`** | `+0.3591` | `−0.048` |
| `Sleep_Shuffled_Locks` | `+0.0217 ± 0.1913` | `−0.0103 ± 0.1630` | `+0.85 Hz` | `+0.0412` | `−0.012` |

- **Welch t-tests (`Sleep_Intact` vs 5 controls):**
  - `vs WakeOnly_NoSleep`: `M_ab d=+5.20, p=2.53e-10` | `dVal05 d=+0.23, p=0.529 (cc p=0.381)` | `dr05 Δ=−7.78, p=1.35e-3` *(negative!)*
  - `vs Sleep_Frozen_Naive_g`: `M_ab d=+2.30, p=1.95e-6` | `dVal05 d=+0.40, p=0.276 (cc p=0.294)` | `dr05 Δ=−7.39, p=2.92e-2` *(negative!)*
  - `vs Sleep_NoDPM_Lesion`: `M_ab d=+5.20, p=2.53e-10` | `dVal05 d=+0.47, p=0.198 (cc p=0.081)` | `dr05 Δ=−7.08, p=2.19e-3` *(negative!)*
  - `vs Sleep_NoMBON11_Memory`: `M_ab d=−0.27, p=0.459` | `dVal05 d=−0.79, p=0.0388 (cc p=0.0170)` | `dr05 Δ=−11.81, p=9.76e-3` *(NoMBON11 higher!)*
  - `vs Sleep_Shuffled_Locks`: `M_ab d=+3.28, p=3.14e-10` | `dVal05 d=+0.57, p=0.116 (cc p=0.0672)` | `dr05 Δ=−7.63, p=4.16e-3` *(negative!)*

### Part B — Cross-Sex `G_B3` Continual Learning & Reversal (`N = 16/arm`, `dw_ab_wake2_max = 0.000000`)
| Arm | `α/β(A/B) dVal` | `α/β(A/B) drate` | `γ(A/B)` | `γ(C/D)` | `α/β(C/D)` |
|---|---:|---:|---:|---:|---:|
| `Consolidated_NoInterference` | `+0.119 ± 0.207` | `−7.15 Hz` | `+19.44 Hz` | `−2.98 Hz` | `+3.24 Hz` |
| `Consolidated_Wake2_CD` | `+0.114 ± 0.180` | `−6.34 Hz` | `+15.08 Hz` | **`+5.97 Hz`** | `+4.05 Hz` |
| `Consolidated_Wake2_AB_Reversal` | `+0.075 ± 0.162` | `−7.46 Hz` | **`−11.90 Hz`** | `−0.90 Hz` | `+4.34 Hz` |
| `Unconsolidated_Wake2_AB_Rev` | `−0.240 ± 0.250` | `−1.75 Hz` | `−14.16 Hz` | `+0.38 Hz` | `+0.30 Hz` |

- **Welch t-tests (exact signs noted!):**
  - `CD retains α/β(A/B) dVal`: **`Δ = +0.3535, d = +1.62, p = 9.18e-5`** (`cc p = 4.81e-6`, **but raw `drate Δ = −4.59 Hz, d = −0.98, p = 9.83e-3` — NEGATIVE!**)
  - `CD learns γ(C/D) vs NoIntf`: **`Δ = +8.95 Hz, d = +1.55, p = 1.38e-4`**
  - `ABRev retains α/β(A/B) dVal`: **`Δ = +0.3149, d = +1.49, p = 2.65e-4`** (`cc p = 2.61e-5`, **but raw `drate Δ = −5.71 Hz, d = −1.01, p = 7.84e-3` — NEGATIVE!**)
  - `ABRev flips γ(A/B) vs NoIntf`: **`Δ = −31.34 Hz, d = −4.21, p = 1.52e-12`**

### Gate Verdict & Honest Diagnosis (`G_B4 = FAIL`)
- **`G_B4` Verdict:** **`FAIL`** (`g2_m_all5 = False`, `g2_dval05_all5 = False`, `g2_core2 = False`, `g3_all4 = True` on `dVal_ab`, though raw `drate_ab` flipped **negative**!).
- **What replicated across sex:** Tight `DPM`-gated `M_ab` weight consolidation (`+0.6077 ± 0.1651`, beating `WakeOnly`, `NoDPM`, `Shuffled_Locks`, and `Frozen_Naive_γ` at `p ≤ 1.95e-6`), **zero `α/β` interference during Wake 2**, and simultaneous `γ` learning (`+8.95 Hz`) & reversal (`−31.34 Hz`) alongside preserved `dVal_ab` (`+0.354 / +0.315`, `p ≤ 2.65e-4`).
- **Why `G_B4` failed (3 real biological/structural differences in `MaleCNS v1.0 r2_floor5`):**
  1. **`Sleep_NoMBON11_Memory` out-scored `Sleep_Intact`** (`M_ab = +0.709 vs +0.608`, `dVal05 = +0.521 vs +0.100`) — resetting `KC_γ → MBON11` left `MBON11` active at `24.2–30.0 Hz` (vs `31.5–33.2 Hz` intact), driving `5/16` Clone-0 lanes up to `dVal05 = +1.41..+1.82`!
  2. **Strong Clone-0 vs Clone-1 asymmetry:** In `Sleep_Intact`, `8/8` Clone-0 lanes were positive (`dVal05 = +0.048..+0.854`), while `7/8` Clone-1 lanes sat near zero (`−0.033..+0.013`).
  3. **`dVal05` vs `drate05` sign inversion:** Raw `drate05` was **negative** (`−6.79 Hz` in `Sleep_Intact`, `−6.34 / −7.46 Hz` in `G_B3`) even when normalized `dVal05` was positive (`+0.100..+0.119`), reflecting baseline firing-rate dominance of `MaleCNS` `MBON_ab_PAM` over `MBON_ab_PPL1` (`69.6 vs 7.7 Hz` in `DeepSleep`).
- **Note on `g3_all4` flag:** The script's boolean checked `dVal_ab` (all 4 passed positively on `dVal_ab`), while transparently printing raw `drate_ab` — we explicitly flag here that `drate_ab` was **`−4.59 / −5.71 Hz` (opposite sign)** in `MaleCNS`!

---

## 2026-12-28 — `exp_b3_05_wake2_unlocked_gate_test` (`FlyWire v783`, `N=8/arm`, `874.4 s`, **Proxy Teaching Bridge Closure Test**)

- **Script:** `experiments/arc3b/exp_b3_05_wake2_unlocked_gate_test.py`
- **Outputs:** `results/arc3b/exp_b3_05_wake2_unlocked_gate_test.json`, `results/arc3b/exp_b3_05_wake2_unlocked_gate_test.png`
- **Stage 1 Wake 1 (`APL=0.002`):** `dW_g_mean = 0.333355`, `dW_ab_max = 0.000000`.
- **Stage 2 Sleep (`APL=0.0005`, `5.0 s`, ABBA, `dpm_lo=60.0`):** `DPM = 139.66 ± 3.64 Hz`, `MB11 = 112.70 Hz`, `M_ab = +0.7208 ± 0.5733`, `dW_g = 0.000000`.

### Stage 3 & 4 — Unlocked Wake-2 `A/B` Reversal (`APL=0.002`, `N=8/arm`, `seed=42`)
| Arm | Wake-2 `DPM Hz` | `MB11 Hz` | `upd` | `|Δw_ab|` (`max`) | Post-W2 `M_ab` | `α/β dVal` (`drate`) | `γ(A/B)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Wake2_HardFrozen` (`η_ab=0`) | `113.33 ± 2.12` | `135.58` | `0/8` | `0.0000` (`0.0000`) | `+0.7208 ± 0.5733` | `+0.5829 ± 0.5799` (`+5.12 ± 14.99 Hz`) | `−8.70 ± 2.46 Hz` |
| `Wake2_Unlocked_dpm60` | `111.39 ± 2.30` | `134.14` | `8/8` | `0.3757` (`14.4129`) | `+0.8647 ± 0.3681` | `+0.7244 ± 0.6669` (`+20.19 ± 2.45 Hz`) | `−9.77 ± 3.11 Hz` |
| `Wake2_Unlocked_dpm110` | `113.34 ± 2.96` | `134.62` | `8/8` | `0.1753` (`11.6875`) | `+0.9733 ± 0.4179` | `+1.2601 ± 0.3971` (`+19.18 ± 7.39 Hz`) | `−9.26 ± 2.60 Hz` |

### Welch t-tests
- `dpm60 vs HardFrozen`: `M_ab Δ = +0.1439, d = +0.30, p = 5.61e-01` | `dVal Δ = +0.1415, d = +0.23, p = 6.58e-01`
- `dpm110 vs HardFrozen`: `M_ab Δ = +0.2525, d = +0.50, p = 3.33e-01` | `dVal Δ = +0.6772, d = +1.36, p = 1.80e-02`
- `dpm110 vs dpm60`: `M_ab Δ = +0.1086, d = +0.28, p = 5.90e-01` | `dVal Δ = +0.5357, d = +0.98, p = 7.59e-02`

### Honest Interpretation & Verdict
- **`dpm60_eroded = True` | `dpm110_protected = False`** — **Do NOT rerun with `dpm_lo = 125`; `SleepDPMMBON11Plasticity` is retired cleanly here.**
- Reinforced Wake 2 (Sugar/Bitter GRNs + `PAM_g/PPL1_g` DANs) elevated real `DPM` from `~80 Hz` (odor-only Wake) to **`111.4–113.3 Hz`**, breaching **both** `dpm_lo = 60` and `dpm_lo = 110` (`8/8` lanes mutated `E_αβ` heavily: `|Δw_ab| = 0.3757` and `0.1753`).
- Note explicitly: the script's boolean `dpm60_eroded = True` fired on `|Δw_ab| > 0.01`, **not** on mean `M_ab`/`dVal` dropping — both unlocked arms actually finished higher on average than `HardFrozen`. However, `dpm60` severely distorted per-clone stability, crushing **Clone-0** `dVal` from `+1.312 / +1.298 / +0.033 / +0.564` down to **`+0.062 / +0.119 / +0.101 / +0.139`** while amplifying **Clone-1** to **`+1.218..+1.456`**. Neither `dpm_lo = 60` nor `dpm_lo = 110` provides clean endogenous Wake-2 write-protection.

---

## 2026-12-28 — Arc 3B End-of-Arc Scientific Audit & Reclassification Note

1. **Proxy Teaching Bridge Reclassification (`exp_b3_02..05`):** `SleepDPMMBON11Plasticity` reads `MBON11` and `DPM` firing rates directly in Python and injects them onto `E_αβ`, **bypassing `DAN_αβ`**. Consequently, `exp_b3_02..05` are explicitly reclassified as **Proxy Teaching Bridge** results: `exp_b3_03b` (`G_B3 = PASS`) validly demonstrates **disjoint `E_γ`/`E_αβ` readout coexistence and opposite-sign simultaneous memory**, but does **not** prove connectome-routed `MBON_γ / MBON11 → DAN_αβ → KC_αβ → MBON_αβ` consolidation. That true zero-bypass test moves to **Arc 4 (`THEORY_ARC4.md`, Gates `G_4_1`–`G_4_2`)**.
2. **`exp_b3_04b` (`MaleCNS G_B4 = FAIL`) Sign Clarification:** The script's `g3_all4` boolean evaluated `dVal_ab` only; raw `drate_ab` inverted **negative** (`−4.59 / −5.71 Hz`), and `DPM` had **`0` outgoing signed edges** in `MaleCNS W5`.
3. **Cross-Lane `_w_max` Clamping Bug Found & Fixed (`task-3502`):** In `exp_b3_02.SleepDPMMBON11Plasticity.update()`, after `SoftEINormBank` nudged a synapse above `_w_max`, the unconditional `torch.minimum(..., self._w_max)` clamped all lanes — including `HardFrozen` (`Δ = 0.1229`). Fixed via active-lane `torch.where(...)` masking in `exp_b3_05.PerLaneDPMSleepPlasticity` (prior `exp_b3_02..04b` control arms starting at `w_init` were unaffected).
4. **Web App `v3.0` Cleanup Deployed (`main 7060b4f`, `gh-pages b76ea1d`):** Removed the buggy browser proxy sleep consolidation (`softNormalizeAbOnly` denominator mismatch dividing all-lobe `sExc0`/`sInh0` by `plLobe === 2` subset, hardcoded `rSleepDpm = 70.0`, and per-odor `naiveBase[seg.odor]` oracle) introduced in `b84924a` / `74c0011`. Replaced with a strictly **read-only offline spiking replay audit** (`APL = 0.0005`, `600 ms LH1 + 600 ms LH2`, `DPM = 75.8 Hz`, `MBON11 = 66.3 Hz`, `maxDw = 0.000000`, zero NaNs).
