# EGHH Master Lab Log — Arc 2: Embodied Gated-Host Hypothesis (`EGHH v1.0`)

> **Sealed Arc 1 Reference:** The completed `PGHH` falsification program (`v0.0–v4.0`) lives untouched in [THEORY.md](THEORY.md) and [PGHH_Master_Lab_Log.md](PGHH_Master_Lab_Log.md).
> **Thesis 2 Pre-Registration:** [THEORY_EGHH.md](THEORY_EGHH.md)

## Arc 2 Anti-Cheating Charter
1. Zero hidden backprop (`@torch.no_grad()` strictly enforced).
2. Real FlyWire `v783` data only (repaired AL NT signs + hemispheric graded non-spiking `APL`).
3. Log real GPU numbers only; mark failed gates `FAIL` honestly.
4. Windows-safe Python (`pathlib.Path`, explicit `encoding="utf-8"`).

## Milestone Scorecard (`EGHH v1.0`)

| Milestone | Script | Goal | Status | Headline Result |
|---|---|---|---|---|
| **Milestone A (`eghh01`)** | [eghh01_wet_riverbed_steering.py](experiments/eghh01_wet_riverbed_steering.py) | Wet the riverbed ($\sigma_{\text{bg}}$ tonic arousal) + test realistic `MBON → DN / MN9` steering (`N=8`, real vs shuffled locks) | **`FAIL` (major findings)** | All 5 wet regimes (`0.35–0.70`) wiped out FDR DN steering (`0/0/0/0/0`); **dry `0.00` passed `G_A2` (`22` FDR DNs, 3 bilateral pairs, CV `p=8.29e-5, d=+2.77`)**, while exposing a **total-MBON-drive confound** (`Shuf` moved `45` DNs in the same direction). |
| **Milestone B (`eghh02`)** | [eghh02_local_mismatch_gate.py](experiments/eghh02_local_mismatch_gate.py) | Replace global Python `V_live` with strictly local per-MBON mismatch gating on Phase 4 stress suite (`B=32`) | **`PASS` (`5/5` gates)** | `RevMean P3..P5 = +0.191±0.021` vs `local_pe +0.138±0.017` (`p=6.83e-5, d=+2.84`), tied w/ global `V_live +0.202` (`p=0.36`); **`2.5×` lower wash drift than `V_live`** (`0.0278 vs 0.0700, p=1.50e-7, d=-6.06`), **`5.0×` lower than `nogate`** (`0.1392, p=2.52e-6, d=-6.33`); `MN9_L = 71.5±7.6 Hz, 98.4%` supp. |
| **Milestone C (`eghh03`)** | [eghh03_closed_loop_arena.py](experiments/eghh03_closed_loop_arena.py) | Closed-loop 2D virtual arena driven by real L/R Descending Neurons (`frozen` & `shuffled` controls) | **`FAIL` (`2/5` gates)** | Closed-loop self-foraged MBON learning & reversal PASSED (`local_mbon_direct_dn`: Acq `+0.228±0.104`, Rev `+0.129±0.055`; `pfl3_proxy`: Acq `+0.150±0.071`, Rev `+0.160±0.060` vs `ortho_shuf` `-0.046/+0.034` & `frozen` `+0.065/+0.045`); behavioral steering `G_C1` & `G_C3` FAILED because `Odor D` (`+72`) & `Odor E` (`-7`) bypass `LHPV10b1` (`7,579×` weaker than `Odor A = +53,056`). |
| **Suite 1 (`MaleCNS v1.0`)** | [EGHH_H100_Grand_Finale.ipynb](notebooks/EGHH_H100_Grand_Finale.ipynb) (Colab G4) | True cross-sex / cross-fly replication of Milestone B (`B=32`, zero plasticity retuning) on male `MaleCNS v1.0` | **`FAIL` (`0/4` gates)** | Honest cross-specimen boundary: `MaleCNS` has `2.8×` denser `KC→KC` edges/KC (`642,933/4,064` vs `v783` `293,762/5,177`), locking `maxJ = 0.621–0.669` even after `1.84×` FIB-SEM/TEM `w_syn` scaling (`0.275→0.135 mV`) and `4×` `apl_gain`, collapsing all 4 arms to `+0.007`. |

---

*(Experiment logs will be appended below strictly from executed GPU runs.)*


---

## Milestone A (`eghh01`) — Wet Riverbed & FDR-Controlled `MBON → DN` Steering (`FAIL` — Clean Diagnostic Discoveries)

- **Script:** `experiments/eghh01_wet_riverbed_steering.py`
- **Artifacts:** `results/eghh01_metrics_v783.json`, `results/eghh01_wet_riverbed_steering_v783.png`
- **Timestamp:** `2026-12-26` | **Wall:** `680.4 s` (`11.3 min`) | **Peak VRAM:** **`684.3 MB` (`0.668 GB`)**
- **Setup:** Repaired FlyWire `v783` (`repair_al_nt_signs=True`, hemispheric graded non-spiking `APL` `apl_gain=0.002`, `tau_apl=5.0 ms`, `62,261` `KC→MBON` edges), `@torch.no_grad()` strictly enforced. Realistic `v4.0`-scale carving (`×0.5` depressed / `×1.5` potentiated), `Odor A @ 150 Hz`, `N = 8` flies/arm (`B = 32`: `Real_Shock`, `Real_Reward`, `Shuf_Shock`, `Shuf_Reward`), Benjamini-Hochberg FDR (`q < 0.05 & |ΔR| >= 2.0 Hz`), split-half CV DN population decoding, and Stage 3 Sugar/Bitter `MN9_L` reflex check.

### 6-Regime Results Table

| Regime | `WB_Hz` | `H2/H1` | `MBON_Hz` | `DN_Hz` | `DN_act` | `FDR05` (Real/Shf) | `vsShf` (`p<0.01`) | CV `p(R/S)` | CV `p(R/Shf)` | `MN9_S` / `Supp%` | Gates (`A1/A2/A3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`dry_0.00`** | `0.000` | `0.00` | `0.00` | `0.00` | `90` | **`22` / `45`** | `0` | **`8.29e-05`** | `3.82e-02` | `71.0 / 98.6%` | `F / P / F` |
| `wb_0.35` | `0.000` | `0.00` | `0.00` | `0.00` | `135` | `0` / `0` | `0` | `1.21e-01` | `9.70e-01` | `71.0 / 91.5%` | `F / F / F` |
| `wb_0.50` | `0.044` | `3.29` | `0.91` | `0.34` | `183` | `0` / `1` | `0` | `2.29e-01` | `7.60e-01` | `67.0 / 97.0%` | `F / F / F` |
| `wb_0.65` | `0.445` | `2.41` | `6.20` | `1.46` | `321` | `0` / `0` | `0` | `2.21e-01` | `5.51e-01` | **`71.0 / 32.4%`** | `F / F / F` |
| `ds_0.50` | `0.004` | `0.74` | `0.00` | `0.02` | `175` | `0` / `0` | `0` | `2.79e-01` | `7.53e-01` | `76.0 / 97.4%` | `F / F / F` |
| `ds_0.70` | `0.752` | `1.18` | `5.17` | `1.90` | `446` | `0` / `0` | `0` | `7.56e-01` | `6.74e-01` | `58.0 / 94.8%` | `P / F / F` |

### Key `dry_0.00` Downstream DNs (`FDR q < 0.05`, 3 Bilateral Pairs: `DNa10`, `DNae002`, `DNge037`)
- **Top 12 DNs (`Real_Shock` vs `Real_Reward` vs `Shuf_Reward`, Hz):**
  - `DNg84 R`: `31.8±1.5` vs `26.0±2.2` vs `24.4` (`Δ=-5.8`, `q=4.24e-3`, `d=-3.06`)
  - `DNg39 R`: `18.0±0.9` vs `15.5±1.1` vs `13.8` (`Δ=-2.5`, `q=8.97e-3`, `d=-2.50`)
  - `DNbe007 L`: `69.4±3.7` vs `61.4±3.0` vs `56.8` (`Δ=-8.0`, `q=8.97e-3`, `d=-2.38`)
  - `DNge053 L`: `78.0±3.4` vs `70.9±2.6` vs `65.2` (`Δ=-7.1`, `q=8.97e-3`, `d=-2.35`)
  - `DNd02 R`: `6.4±1.3` vs `3.2±1.6` vs `1.9` (`Δ=-3.1`, `q=1.39e-2`, `d=-2.16`)
  - `DNge037 R`: `74.4±2.0` vs `69.4±2.7` vs `63.9` (`Δ=-5.0`, `q=1.45e-2`, `d=-2.12`)
  - `DNp54 R`: `24.9±2.2` vs `20.1±2.4` vs `17.0` (`Δ=-4.8`, `q=1.45e-2`, `d=-2.04`)
  - `DNge037 L`: `63.9±2.9` vs `57.8±3.2` vs `51.6` (`Δ=-6.1`, `q=1.46e-2`, `d=-1.99`)
  - `DNa10 R`: `25.1±2.8` vs `19.5±2.9` vs `16.1` (`Δ=-5.6`, `q=1.46e-2`, `d=-1.96`)
  - `DNa10 L`: `26.1±2.2` vs `20.2±3.5` vs `16.9` (`Δ=-5.9`, `q=1.46e-2`, `d=-2.02`)
  - `DNae002 L`: `21.4±1.5` vs `16.6±2.9` vs `14.2` (`Δ=-4.8`, `q=1.46e-2`, `d=-2.07`)
  - `DNb09 L`: `10.4±1.5` vs `13.0±1.6` vs `13.6` (`Δ=+2.6`, `q=3.24e-2`, `d=+1.69`)
- **Split-Half CV Projection (`dry_0.00`):** `Real_Shock = -10.82±7.18` | `Real_Reward = +11.38±8.75` (`p=8.29e-5, d=+2.77`) | `Shuf_Shock = -7.88±4.74` | `Shuf_Reward = +26.07±15.36` (`Real vs Shf p=3.82e-2`).
- **MBON Mean Rates (`dry_0.00`):**
  - `Real_Shock`: `R_pam = 10.94, R_ppl1 = 5.54` (`sum = 16.48 Hz, V = -0.309`)
  - `Real_Reward`: `R_pam = 8.10, R_ppl1 = 4.38` (`sum = 12.48 Hz, V = -0.276`)
  - `Shuf_Shock`: `R_pam = 10.27, R_ppl1 = 5.91` (`sum = 16.18 Hz, V = -0.253`)
  - `Shuf_Reward`: `R_pam = 8.03, R_ppl1 = 4.18` (`sum = 12.21 Hz, V = -0.291`)
- **`MN9_L` (`dry_0.00`, Odor alone):** `0.0 Hz` across all 4 arms; **MNs FDR05:** `0 / 1` (`Real / Shuf`).

### Honest Scientific Takeaways (Two Falsifications + One Major Positive)
1. **Positive — Realistic `KC → MBON` carving DOES reliably steer real Descending Neurons (`dry_0.00`):** `22` DNs (including **3 exact bilateral pairs**: `DNa10`, `DNae002`, `DNge037`) cleared BH-FDR `q < 0.05` and split-half CV hit **`p = 8.29e-5, d = +2.77`**. We do **not** need random noise to make DNs respond to MB learning!
2. **Falsification 1 — Uncorrelated Gaussian membrane noise is the WRONG way to "wet" the riverbed:** Every single nonzero `sigma` (`wb_0.35–0.65`, even downstream-only `ds_0.50–0.70`) collapsed FDR-significant DNs from **`22 → 0`**, and `wb_0.65` broke Bitter suppression (`32.4%`).
3. **Falsification 2 — Total-MBON-drive confound (and seed-42 shuffle overlap):** In `dry_0.00`, `Shuf_Reward` moved `45` DNs in the *exact same direction* (`proj = +26.1` vs `+11.4`) because our `×0.5 / ×1.5` carving dropped **total MBON output** by `~25%` (`16.5 → 12.5 Hz`) in both arms, and seed-42's `shuffled_locks` happened to lower `R_pam_real` and `R_ppl1_real` almost identically to `Real_Reward`. **Follow-up check needed:** test `real` vs **rate-matched / anti-correlated** `shuffled_locks` (and bilateral **L-only vs R-only** odor drive!) in `dry_0.00` — because **that** is literally what drives turning in a 2D closed-loop arena without random Gaussian static!


---

## Milestone B (`eghh02`) — Strictly Local Per-MBON Mismatch Gate vs. Global `V_live` (`B = 32`) — **`PASS` (`5 / 5` Gates)**

- **Modules & Script:** `src/mb_plasticity.py` (`"keyed_local_mbon_pe"` policy), `experiments/eghh02_local_mismatch_gate.py`
- **Artifacts:** `results/eghh02_metrics_v783.json`, `results/eghh02_local_mismatch_gate_v783.png`
- **Timestamp:** `2026-12-26` | **Wall:** `3,232.1 s` (`53.9 min`, `12.6 sim_ms/s`) | **Peak VRAM:** **`736.3 MB` (`0.719 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced
- **Zero Retuning of `v3.0d` Core Params:** Exact repaired `v783` (`repair_al_nt_signs=True`, hemispheric graded non-spiking `APL` `apl_gain=0.002`, `tau_apl=5.0 ms`, `62,261` `KC→MBON` edges, `split_max_abs_diff = 6.104e-04 mV`, `eta=4.5e-2`, `tau_e=80 ms`, `ITI=500 ms`, `n_cycles=3`, `alpha_norm=0.5`, `beta_rec=0.6`, `bound_mult=2.5`).
- **Strictly Local Gate Constants (ZERO pooling/averaging across the 91 MBONs):** `tau_dan_slow = 600.0 ms`, `dan_burst_thresh = 0.10`, `local_mbon_r_half = 6.0 Hz` — each MBON gates its own incoming synapses solely from its own fast firing rate vs. its local receptor-adapted phasic DAN burst.
- **Stage 0 (`Odor D/E/F` + Pre-Plasticity `v783` Reflex):** `KC = 135 / 131 / 171`, `J = 0.118 / 0.089 / 0.102` (`max J = 0.118 <= 0.25`), `MN9_L = 67.00 Hz → 0.00 Hz` (`100.00%` Bitter supp).
- **Block 2 Un-Baselined Wash (`5,000 ms`, `d_base = 0/0`):** Raw DAN mean `PAM = 0.01 Hz | PPL1 = 8.54 Hz`.

### 4-Arm Results (`N = 8` Independent Flies/Arm, Mean ± SD)

| Arm (`N=8`) | P1 Acq | P2 Ret (5s Wash) | P3 Rev 1 | P4 Rev 2 | P5 Rev 3 | `RevMean` | `Ret%` | `B2dL2` | `G_B2` | `\|dF\|P2` | `Drift_P5` | `Max\|w\|` | `TwD1/P2/P5` | `MN9_S` (Hz) | `Supp%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `keyed_bidir_nogate` | +0.208±0.044 | +0.186±0.032 | +0.224±0.055 | +0.202±0.052 | +0.228±0.030 | +0.218±0.020 | 89.6% | **0.1392** | 1.000 | **0.073** | 0.239 | 28.2 | 0.0689/0.0567/0.0626 | 72.0±5.6 | 97.7±1.7 |
| `keyed_local_pe` | +0.183±0.033 | +0.173±0.026 | +0.131±0.034 | +0.139±0.035 | +0.145±0.036 | **+0.138±0.017** | 94.7% | 0.0286 | 0.037 | 0.019 | 0.176 | 26.7 | 0.0364/0.0350/0.0269 | 68.2±6.8 | 95.9±2.1 |
| `keyed_valence_pe` | +0.230±0.070 | +0.194±0.048 | +0.190±0.021 | +0.193±0.037 | +0.221±0.051 | **+0.202±0.023** | 84.2% | **0.0700** | 0.210 | 0.039 | 0.222 | 27.6 | 0.0688/0.0626/0.0634 | 70.4±4.5 | 99.5±0.7 |
| **`keyed_local_mbon_pe`** | +0.170±0.064 | **+0.210±0.064** | +0.165±0.054 | +0.173±0.053 | **+0.236±0.057** | **+0.191±0.021** | **123.3%** | **0.0278** | **0.040** | 0.039 | **0.215** | 27.7 | 0.0547/0.0529/0.0440 | **71.5±7.6** | **98.4±1.5** |

- **Counterbalanced C0 / C1 Means:**
  - `keyed_bidir_nogate`: `P1=+0.209/+0.207`, `P3=+0.244/+0.203`, `P5=+0.238/+0.219`
  - `keyed_local_pe`: `P1=+0.181/+0.184`, `P3=+0.112/+0.150`, `P5=+0.140/+0.150`
  - `keyed_valence_pe`: `P1=+0.191/+0.270`, `P3=+0.199/+0.182`, `P5=+0.254/+0.188`
  - `keyed_local_mbon_pe`: `P1=+0.155/+0.186`, `P3=+0.162/+0.167`, `P5=+0.215/+0.257`
- **Stage C `MN9_L` Sugar+Bitter Mean ± SD:** `nogate = 1.6±1.2 Hz`, `local_pe = 2.9±1.8 Hz`, `valence_pe = 0.4±0.5 Hz`, `local_mbon_pe = 1.1±1.0 Hz`.

### Welch Two-Sample `t`-Tests & Cohen's `d` (`N = 8` vs `N = 8`)

#### 1. `keyed_local_mbon_pe` vs. Global `keyed_valence_pe` (Did Dropping the Python God-Eye Hurt?)
| Metric | `local_mbon_pe` | `global_valence_pe` | `Δ` | `t` | `p`-value | Cohen's `d` |
|---|---:|---:|---:|---:|---:|---:|
| `p1` (Acq) | +0.1702±0.0639 | +0.2303±0.0700 | -0.0602 | -1.80 | `0.0943` | -0.90 |
| `p2` (Ret) | +0.2098±0.0637 | +0.1938±0.0482 | +0.0160 | +0.57 | `0.5806` | +0.28 |
| `p3` (Rev 1) | +0.1647±0.0537 | +0.1903±0.0211 | -0.0256 | -1.26 | `0.2403` | -0.63 |
| `p4` (Rev 2) | +0.1729±0.0526 | +0.1935±0.0366 | -0.0206 | -0.91 | `0.3807` | -0.45 |
| `p5` (Rev 3) | +0.2362±0.0571 | +0.2211±0.0512 | +0.0151 | +0.56 | `0.5871` | +0.28 |
| `rev_mean_p3_p5` | +0.1912±0.0207 | +0.2016±0.0227 | -0.0104 | -0.96 | `0.3555` | -0.48 |
| **`b2_drift_delta`** | **+0.0278±0.0046** | **+0.0700±0.0087** | **-0.0422** | **-12.11** | **`1.501e-07`** | **-6.06** |
| `abs_dval_f_p2` | +0.0387±0.0369 | +0.0392±0.0149 | -0.0005 | -0.04 | `0.9721` | -0.02 |
| **`drift_p5`** | **+0.2155±0.0024** | **+0.2215±0.0030** | **-0.0060** | **-4.38** | **`0.000704`** | **-2.19** |

#### 2. `keyed_local_mbon_pe` vs. `keyed_local_pe` (Escape from Reversal Rigidity Trap)
- **`rev_mean_p3_p5`:** **`+0.1912±0.0207`** vs `+0.1381±0.0165` (`Δ = +0.0532`, `t = +5.68`, **`p = 6.827e-05`**, **`d = +2.84`**)
- **`p5` (Rev 3):** **`+0.2362±0.0571`** vs `+0.1450±0.0356` (`Δ = +0.0912`, `t = +3.83`, **`p = 0.00249`**, **`d = +1.92`**)

#### 3. `keyed_local_mbon_pe` vs. `keyed_bidir_nogate` (Un-Baselined 5 s Wash Protection)
- **`b2_drift_delta`:** **`+0.0278±0.0046`** vs `+0.1392±0.0245` (`Δ = -0.1114`, `t = -12.65`, **`p = 2.52e-06`**, **`d = -6.33`** — **`5.0×` lower wash drift!**)
- **`abs_dval_f_p2`:** **`+0.0387±0.0369`** vs `+0.0728±0.0115` (`Δ = -0.0341`, `t = -2.50`, **`p = 0.036`**, **`d = -1.25`**)

### Pre-Registered Gate Verdicts & Producer Note
- `G_B0_stage0`: **`PASS`** | `G_B1_acq_and_multi_rev`: **`PASS`** | `G_B2_wash_protection`: **`PASS`** | `G_B3_escapes_rigidity_matches_global`: **`PASS`** | `G_B4_final_reflex`: **`PASS`** → **`ALL_PASS`**
- **Honest Producer Note:** Dropping Python's global 91-MBON `V_live` **didn't just match global gating — it beat it significantly on noise stability** (`2.5×` lower wash drift `0.0278 vs 0.0700`, `p = 1.50e-7, d = -6.06`, and slightly lower final `drift_p5 = 0.2155 vs 0.2215`, `p = 7.04e-4`) because `d_slow` receptor adaptation shut the wash gate down to **`G_B2 = 0.040`** (vs `0.210` for `valence_pe` and `1.000` for `nogate`) while still opening wide during real phasic reinforcement bursts! Caveats: initial `P1 Acq` trended slightly lower (`+0.170` vs `+0.230`, `p = 0.094` n.s.) and `|dF|_P2` had higher variance (`0.039±0.037`), before finishing **`#1` of all 4 arms on `P2 Ret (+0.210)` and `P5 Rev3 (+0.236)`**.

---

## Milestone C (`eghh03`) — Closed-Loop 2D Odor-Plume Arena Driven by Real `v783` `DNa02` (`FAIL` — `2 / 5` Gates)

- **Modules & Script:** `src/arena.py`, `experiments/eghh03_closed_loop_arena.py`
- **Artifacts:** `results/eghh03_metrics_v783.json`, `results/eghh03_closed_loop_arena_v783.png`
- **Timestamp:** `2026-12-26` | **Wall:** `1,971.7 s` (`32.9 min`) | **Peak VRAM:** **`472.6 MB` (`0.462 GB`)**
- **Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU | PyTorch `2.11.0+cu128` | `@torch.no_grad()` strictly enforced
- **Substrate & Arena Setup:** Repaired FlyWire `v783` (`repair_al_nt_signs=True`, hemispheric graded non-spiking `APL` `apl_gain=0.002`, `tau_apl=5.0 ms`, `62,261` `KC→MBON` edges, `split_max_abs_diff = 4.883e-04 mV`). Balanced `5L/5R` ALPNs for `Odor D` (`VA5, DM3, VC2`) and `Odor E` (`VC4, DM5, VA4`), `B = 16` (`N = 4` flies/arm, counterbalanced `C0/C1`), steering DNs `DNa02 L=92992, R=904`, forward speed DN pool `[124296, 97095, 60956, 85349, 5648, 84651]`, baseline `V_pre(D) = -0.204 | V_pre(E) = -0.220`, `keyed_local_mbon_pe` (`eta=0.045, tau_e=80 ms, alpha_norm=0.5, beta_rec=0.6, bound_mult=2.5`).

### Stage 1 — Innate Closed-Loop `DNa02` Chemotaxis (`6,000 ms`, Single `Odor E` Plume, Frozen Weights)

| Condition (`N=8`) | Core Dwell (%) | Mean Dist to Plume (mm) | Welch `p` (dwell) | Welch `p` (dist) | Gate |
|---|---:|---:|---:|---:|---|
| `DNa02_live` | `11.1%±18.2%` | `51.9±15.3` | `0.8931` | `0.7528` | **`G_C1`: `FAIL`** |
| `DNa02_blind` | `12.5%±21.3%` | `49.4±16.7` | — | — | — |

### Stage 2 — Closed-Loop Associative Foraging & Plume-Swap Reversal (`N = 4` Flies/Arm, Mean ± SD)

| Arm (`N=4`) | `PI_1` (Behav Acq) | `PI_2` (Behav Rev) | `MBON Acq` | `MBON Rev` | `Drift_P2` | `Max\|w\|` (mV) | `US_D%` | `US_E%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_ctrl` | `-0.250±0.957` | `+0.250±0.500` | `+0.065±0.139` | `+0.045±0.097` | `0.000` | `26.4` | `41.7%` | `39.5%` |
| `ortho_shuf_direct_dn` | `-0.000±0.816` | `+0.000±0.816` | `-0.046±0.075` | `+0.034±0.051` | `0.221` | `26.1` | `49.0%` | `41.0%` |
| `local_mbon_direct_dn` | `-0.500±0.577` | `+0.250±0.500` | **`+0.228±0.104`** | **`+0.129±0.055`** | `0.216` | `28.9` | `27.9%` | `51.4%` |
| `local_mbon_pfl3_proxy` | `-0.750±0.500` | `+0.500±1.000` | **`+0.150±0.071`** | **`+0.160±0.060`** | `0.208` | `29.3` | `50.0%` | `48.2%` |

- **Per-Fly Binary `PI` Vals (`N=4`):**
  - `frozen_ctrl`: `PI_1 = [0.0, -1.0, +1.0, -1.0]`, `PI_2 = [+1.0, 0.0, 0.0, 0.0]`
  - `ortho_shuf_direct_dn`: `PI_1 = [0.0, -1.0, 0.0, +1.0]`, `PI_2 = [+1.0, 0.0, 0.0, -1.0]`
  - `local_mbon_direct_dn`: `PI_1 = [0.0, -1.0, 0.0, -1.0]`, `PI_2 = [+1.0, 0.0, 0.0, 0.0]`
  - `local_mbon_pfl3_proxy`: `PI_1 = [0.0, -1.0, -1.0, -1.0]`, `PI_2 = [+1.0, +1.0, -1.0, +1.0]`

### Pre-Registered Gate Verdicts
- `G_C1_innate_chemotaxis`: **`FAIL`**
- `G_C2_closed_loop_learning_direct`: **`PASS`**
- `G_C2_closed_loop_learning_pfl3`: **`PASS`**
- `G_C3_behavioral_direct_dn`: **`FAIL`**
- `G_C3_behavioral_pfl3_proxy`: **`FAIL`**

### Honest Root Cause & Static Prep Notes (Verified on Mac M4 CPU, Exact `v783` Sign Repair)
1. **Why Behavioral Steering (`G_C1`, `G_C3`) Failed:** Static 3-hop `v783` bilateral audit (`agent-bridge` Job 3B, `|syn| >= 3`/hop) proved that `ALPN`s barely cross contralaterally (`0.002–0.004`), but **`Odor E` (`VC4, DM5, VA4`) and `Odor D` (`VA5, DM3, VC2`) completely bypass the `LHPV10b1` lateral-horn steering relay**:
   - `ALPN → LH/LAL → DNa02` (`L − R` 3-hop): **`Odor A = +53,056`** (via `LHPV10b1 +362,664`) vs `Odor D = +72` (`LHAV1a1 -9,954`) vs **`Odor E = -7`** (`LHCENT3 -48,824`, `LHPV2g1 -23,256` — **`7,579×` weaker** than `Odor A`!).
   - Consequently, `DNa02` received virtually zero innate gradient drive, leaving flies wandering largely along initial random headings (producing binary `-1 / 0 / +1` PIs and `±0.50–1.00` SDs at `N=4`). Top innate lateralized glomeruli in `v783` are **`DP1m`, `DM4`, `DP1l`, `VA2`, `DL2v`**.
2. **What Genuinely Worked (`G_C2` Closed-Loop Learning & Reversal):** Even under noisy, self-foraged asynchronous odor/US visits (instead of scripted laboratory trials), `keyed_local_mbon_pe` stayed strictly bounded (`Max|w| <= 29.3 mV`, `Drift ~ 0.21`) and carved + reversed associative memory cleanly across both arms (`local_mbon_direct_dn`: `+0.228 / +0.129`, `pfl3_proxy`: `+0.150 / +0.160`), while orthogonal-shuffled `ortho_shuf_direct_dn` stayed at chance (`-0.046 / +0.034`) and `frozen_ctrl` stayed flat (`+0.065 / +0.045`).
3. **Pre-Flight Assets Ready for Milestone C2 & Colab H100 (`agent-bridge` Jobs 1–3A):**
   - **Real `v783` CX / `PFL3` Bridge (`cx_pfl3_bridge_v783.json`):** `PFL3_L (12) → DNa02_R (+258, 0 to L)`, `PFL3_R (12) → DNa02_L (+238, 0 to R)`; 2-hop `MBON → CX → PFL3` is opponent-signed (`pam_dom = -262/-274`, `ppl1_dom = +136/+162`, mediated by `FB4O` PAM valve `[75308, 13472, 38849]` and `FB4X` PPL1 valve `[55202, 34587]`), with `EPG_L/R` + `FC2` top-16 compass-ON anchors. *(Live spiking sign-check required because 2-hop `DNa03/LAL → DNa02` carries the opposite sign: `pam +, ppl1 -`.)*
   - **Distractor Ladder (`hard_distractors_v783.json`):** `Odor F` (`J = 0.106/0.099`) → strict disjoint 6-glom `['DC1','DC3','DM1','DM2','VA7m','VL2p']` (`J = 0.183/0.207`) → blended 4-glom `['VA5','VC2','VC4','DM5']` (`J = 0.459/0.463`).
   - **Second Independent Fly — `MaleCNS v1.0` (`mb_circuit_malecns_v1.json`, `load_malecns_v1.py`, login-free GCS CC BY 4.0):** `164,587` neurons, `25,561,209` signed edges (`9.85M` GABA/Glut/Hist flipped from unsigned counts, `1,988` ALLN aminergic muted, `642,933` `KC→KC` 100% exc), `4,064` KCs, `97` MBONs (`41` PAM-dom / `54` PPL1-dom / `2` balanced / `0` unmod), `61,210` `KC→MBON` edges, `APL L/R = 904/502`, `DNa02 (2)`, `PFL3 (24)`, `FB4O (6)`, `FB4X (2)`, `MN9 (2)`.

---

## Suite 1 (Colab G4) — `MaleCNS v1.0` Cross-Sex Replication (`FAIL` — `0 / 4` Gates)

- **Notebook:** `notebooks/EGHH_H100_Grand_Finale.ipynb` (Drive ID `1Ex04fLdnm3sriioEOjkRYUSz0qzVLe4z`, recovered verbatim from executed Cell 3 output)
- **Hardware & Runtime:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`95.0 GB`, PyTorch `2.14.1+cu130`) | **Wall:** `899.4 s` (`15.0 min`) | **Peak VRAM:** **`818.0 MB`**
- **Note on Disconnect:** Drive mount failed in Cell 1 (saving to ephemeral `/content/eghh_h100_outputs`), and the Colab kernel reset between Cells 3 and 4 (`NameError: B_LADDER_PER_ARM is not defined` on Cell 4). Suite 1 outputs were fully recovered from the `.ipynb` cell outputs; Suites 2A, 2B, and 3 were split into `notebooks/EGHH_G4_Remaining_Suites.ipynb`.
- **Substrate & Parity:** `N = 164,587` neurons | `CSR = 25,555,363` | `inh_flip = 9,850,960` | `alln_mute = 1,988` | `KC = 4,064` | `MBON = 97` (`PAM = 41 / PPL1 = 54 / Bal = 2`) | `PAM_DAN = 316`, `PPL1_DAN = 16` | `ALPN→KC = 303` (`D = 10, E = 15, F = 14, bg = 264`) | `KC→KC neg = 0` | Plastic `KC→MBON = 61,210` (`7.575 syn/edge` vs `v783` `4.123`, ratio **`1.84×`**) | `split_max_abs_diff = 7.629e-05 mV`.

### Stage 0 Unsupervised `w_syn × apl_gain` Sweep (All `ok = False`)

| `w_syn` (mV) | `apl_gain` | `KC` (`D / E / F`) | `maxJ` | `minMBON` (Hz) | `ok` |
|---:|---:|---:|---:|---:|---|
| `0.2750` | `0.002` | `[144, 138, 134]` | `0.669` | `75.19` | `False` |
| `0.1497` | `0.002` | `[134, 138, 133]` | `0.633` | `32.20` | `False` |
| **`0.1497`** | **`0.004`** | `[81, 84, 78]` | **`0.622`** | **`27.08`** | `False` *(selected fallback)* |
| `0.1497` | `0.008` | `[51, 49, 48]` | `0.623` | `22.89` | `False` |
| `0.1350` | `0.002` | `[131, 135, 127]` | `0.637` | `22.55` | `False` |
| `0.1350` | `0.004` | `[80, 80, 75]` | `0.632` | `16.85` | `False` |
| `0.1350` | `0.008` | `[51, 50, 43]` | `0.621` | `12.71` | `False` |
| `0.1750` | `0.002` | `[141, 141, 134]` | `0.647` | `41.37` | `False` |
| `0.1750` | `0.004` | `[84, 83, 76]` | `0.649` | `37.43` | `False` |
| `0.1750` | `0.008` | `[49, 56, 50]` | `0.650` | `32.11` | `False` |

### 4-Arm Results (`B = 32`, `N = 8` Flies/Arm, `w_syn = 0.1497`, `apl_gain = 0.004`, `d_base = (0.0500, 0.5214)`)

| Arm (`N=8 MaleCNS`) | `P1` | `P2` | `P3` | `P4` | `P5` | `RevMean` | `B2dL2` | `G_B2` | `\|dF\|P2` | `Max\|w\|` (mV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `keyed_bidir_nogate` | `+0.007` | `+0.007` | `+0.009` | `+0.004` | `+0.010` | `+0.007` | `0.1590` | `1.000` | `0.065` | `38.0` |
| `keyed_local_pe` | `+0.003` | `-0.001` | `+0.006` | `+0.009` | `+0.007` | `+0.007` | `0.1046` | `0.067` | `0.056` | `37.3` |
| `keyed_valence_pe` | `+0.011` | `+0.008` | `+0.013` | `+0.007` | `+0.009` | `+0.010` | `0.1586` | `0.915` | `0.063` | `39.8` |
| `keyed_local_mbon_pe` | `+0.007` | `+0.007` | `+0.009` | `+0.008` | `+0.005` | `+0.007` | `0.1530` | `0.380` | `0.061` | `19.5` |

- **Welch `t`-tests:**
  - `local_mbon_pe` vs global `V_live`: `b2_dl2 p = 8.728e-01 (d = -0.08)` | `RevMean p = 4.869e-01`
  - `local_mbon_pe` vs `local_pe`: `RevMean p = 9.887e-01 (d = -0.01)`
  - `local_mbon_pe` vs `nogate`: `b2_dl2 p = 8.646e-01 (d = -0.09)`
- **Pre-Registered Cross-Sex Gates:** `G_M0_stage0_separability: FAIL` | `G_M1_acq_and_rev_ge_015: FAIL` | `G_M2_wash_beats_nogate: FAIL` | `G_M3_escapes_rigidity_matches_global: FAIL`.
- **Honest Root Cause Diagnosis:** `MaleCNS v1.0` has **`2.79×` more `KC→KC` edges per KC** than female `FlyWire v783` (`642,933 / 4,064 = 158.2` vs `293,762 / 5,177 = 56.7`). That dense recurrent mesh pulls the **same overlapping hub core of KCs** into every odor regardless of `w_syn` (`0.135–0.275 mV`) or `apl_gain` (`0.002–0.008`), pinning `maxJ = 0.621–0.669`, firing `PPL1` tonically (`d_ppl1_base = 0.5214`), and collapsing all 4 plasticity arms (including `nogate` and global `V_live`) to `+0.007–0.010`. Testing `MaleCNS` cleanly requires the same `KC→KC` axon-attenuation / `w_syn_kckc` calibration (just like our earlier `v3.0c` `FlyWire v783` diagnostic!). *(Update below: subsequent ablation falsified the `KC→KC` hypothesis and traced the smudge to `ALLN` NT sign inversion + FIB-SEM density!)*

---

## Suite 1B (Local RTX 5070 Ti) — `MaleCNS v1.0` Cross-Sex Parity (`r2_f5_parity`, `3 / 4` Gates `PASS`)

- **Script / Metrics:** `experiments/eghh04_malecns_replication.py` | `results/eghh04_malecns_metrics_r2_f5_parity.json`
- **Hardware & Runtime:** Local NVIDIA RTX 5070 Ti Laptop GPU | **Wall:** `2,935.2 s` (`48.9 min`) | **Peak VRAM:** **`659.7 MB`** (`0.644 GB`) | `B = 32` (`N = 8` flies/arm)
- **Root-Cause Correction (Why Earlier `KC→KC` Guess Was Falsified):** Setting `kckc = 0.0` still gave `maxJ = 0.637` (falsifying `KC→KC` recurrence as the driver). Mac M4 Job 4 + Job 5A traced the true `MaleCNS v1.0` smudge to **`ALLN` sign inversion** (`DA/5HT/OA/unclear` mapped to `+1` + `lLN1_bc` relabeled `ACh` in `MaleCNS`), plus `1.92×` global FIB-SEM synapse density vs TEM (`min_w = 5.0` brings `MaleCNS` to `v783` sparseness).
- **Substrate & Parity (`r2_f5_parity`):** `N = 164,587` neurons | `CSR = 6,085,860` (`min_w = 5.0`, `non_iono_or_alln_muted = 938,454`, `alln_ach_muted = 77,657`, `self_loops_dropped = 101`, `KC→KC = 33,247`, `KC→KC neg = 0`) | `KC = 4,064` | `MBON = 97` (`PAM = 41 / PPL1 = 54 / Bal = 2`, computed from raw unsigned weights before muting fast-LIF `DA` EPSPs) | `PAM_DAN = 316`, `PPL1_DAN = 16` | `ALPN→KC = 268` (`D = 10, E = 15, F = 14, bg = 229`) | Plastic `KC→MBON = 33,496` | `split_max_abs_diff = 8.545e-04 mV`.
- **Stage 0 Frozen Separability (`G_M0 = PASS`):** `apl_gain = 0.0005` (`odor_hz = 200.0`, `w_syn = 0.32`) | `KC = [156, 160, 146]` | **`maxJ = 0.067`** | `minMBON = 2.37 Hz` | `v_pre = {'odor_d': 0.141, 'odor_e': 0.281, 'odor_f': 0.287}` | `d_base = (0.0500, 0.4138)`.
- **Block 2 Raw DAN Means:** `PAM = 0.00 Hz` | **`PPL1 = 54.84 Hz`** (over `2×` stronger tonic `PPL1` wash drive than female `v783`).

### 4-Arm Results (`B = 32`, `N = 8` Male Flies/Arm, Zero Gate Retuning)

| Arm (`N=8 MaleCNS`) | `P1` | `P2` | `P3` | `P4` | `P5` | `RevMean` | `Ret%` | `B2dL2` | `G_B2` | `\|dF\|P2` | `Max\|w\|` (mV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `keyed_bidir_nogate` | `+1.103` | `+1.021` | `+1.014` | `+0.963` | `+1.050` | `+1.009` | `92.5%` | `0.2191` | `1.000` | `0.500` | `46.0` |
| `keyed_local_pe` | `+0.820` | `+0.854` | `+0.586` | `+0.744` | `+0.548` | `+0.626` | `104.1%` | `0.0724` | `0.038` | `0.251` | `48.4` |
| `keyed_valence_pe` (Arc 1 global) | `+0.933` | `+0.873` | `+0.847` | `+0.837` | `+0.801` | `+0.829` | `93.6%` | `0.2025` | `0.879` | `0.494` | `45.4` |
| **`keyed_local_mbon_pe` (EGHH local)** | **`+0.986`** | **`+0.953`** | **`+0.902`** | **`+0.971`** | **`+0.914`** | **`+0.929`** | **`96.6%`** | **`0.1240`** | **`0.212`** | **`0.379`** | **`48.2`** |

- **Welch `t`-tests:**
  - `local_mbon_pe` vs global `V_live`: `b2_dl2 p = 2.088e-09 (d = -8.89)` | `RevMean p = 3.326e-01 (d = +0.50)`
  - `local_mbon_pe` vs `nogate`: `b2_dl2 p = 1.994e-10 (d = -8.17)`
  - `local_mbon_pe` vs `local_pe`: `RevMean p = 1.205e-02 (d = +1.44)`
- **Pre-Registered Cross-Sex Gates (`3 / 4` `PASS`):**
  - `G_M0_stage0_separability`: **`PASS`**
  - `G_M1_acq_and_rev_ge_015`: **`PASS`**
  - `G_M2_wash_beats_nogate`: **`FAIL`** *(honest accounting: pre-registered `B2dL2 < 0.08` threshold was calibrated to female `v783`; under `MaleCNS`'s `54.84 Hz` tonic `PPL1` wash and frozen `local_mbon_r_half = 6.0 Hz`, `B2dL2` landed at `0.1240`, while cutting drift nearly in half vs `nogate` [`d = -8.17`] and beating global `V_live` [`G_B2 = 0.212` vs `0.879`, `d = -8.89`])*
  - `G_M3_escapes_rigidity`: **`PASS`**

---

## Suite 2A (Colab G4) — `FlyWire v783` 3-Rung Distractor Interference Ladder (`B = 96`)

- **Notebook / Metrics:** `notebooks/EGHH_G4_Remaining_Suites.ipynb` (Drive ID `1O7DkEuFY_m9pB--0LTKRr57qu6RAEHxH`) | `results/suite2a_distractor_ladder_v783_g4.json`
- **Hardware & Runtime:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GB`) | **Wall:** `1,854.0 s` (`30.9 min`) | **Peak VRAM:** **`1,496.0 MB`** | `B = 96` (`N = 8` flies/arm/rung)

### Rung 1 — `Odor F` (Low Overlap: live `J_D = 0.0913`, `J_E = 0.1053`)

| Arm (`N=8`) | `P1` | `P2` | `Ret%` | `RevM` | `B2dL2` | `G_B2` | `\|dDist\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `keyed_bidir_nogate` | `+0.2100` | `+0.1738` | `82.7%` | `+0.2001` | `0.13757` | `1.0000` | `0.0819` |
| `keyed_local_pe` | `+0.1649` | `+0.1744` | `105.8%` | `+0.1418` | `0.02792` | `0.0364` | `0.0206` |
| `keyed_valence_pe` | `+0.2205` | `+0.2092` | `94.9%` | `+0.1984` | `0.07104` | `0.2221` | `0.0348` |
| **`keyed_local_mbon_pe`** | **`+0.1716`** | **`+0.1860`** | **`108.4%`** | **`+0.1960`** | **`0.02828`** | **`0.0387`** | **`0.0451`** |

- Welch: `LM` vs `VL` `b2_dl2 p = 9.345e-07 (d = -4.60)` | `LM` vs `NG` `p = 1.678e-06` | `LM` vs `VL` `|dDist| p = 0.3381`.

### Rung 2 — `Hard_Disjoint` (6-Glom: live `J_D = 0.0935`, `J_E = 0.0871`)

| Arm (`N=8`) | `P1` | `P2` | `Ret%` | `RevM` | `B2dL2` | `G_B2` | `\|dDist\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `keyed_bidir_nogate` | `+0.2083` | `+0.1799` | `86.4%` | `+0.2048` | `0.19093` | `1.0000` | `0.0941` |
| `keyed_local_pe` | `+0.1717` | `+0.1715` | `99.9%` | `+0.1516` | `0.05779` | `0.0497` | `0.0241` |
| `keyed_valence_pe` | `+0.2154` | `+0.1756` | `81.5%` | `+0.1996` | `0.11424` | `0.2052` | `0.0689` |
| **`keyed_local_mbon_pe`** | **`+0.2017`** | **`+0.1875`** | **`92.9%`** | **`+0.1726`** | **`0.06044`** | **`0.0499`** | **`0.0483`** |

- Welch: `LM` vs `VL` `b2_dl2 p = 2.887e-05 (d = -3.73)` | `LM` vs `NG` `p = 2.583e-09` | `LM` vs `VL` `|dDist| p = 0.0172`.

### Rung 3 — `Blended 2D+2E` (Stress Ceiling: live `J_D = 0.4121`, `J_E = 0.3218`)

| Arm (`N=8`) | `P1` | `P2` | `Ret%` | `RevM` | `B2dL2` | `G_B2` | `\|dDist\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `keyed_bidir_nogate` | `+0.2109` | `+0.0745` | `35.3%` | `+0.2155` | `0.17387` | `1.0000` | `0.1604` |
| `keyed_local_pe` | `+0.1586` | `+0.1330` | `83.9%` | `+0.1365` | `0.04127` | `0.0361` | `0.0857` |
| `keyed_valence_pe` | `+0.2166` | `+0.1166` | `53.8%` | `+0.2115` | `0.11486` | `0.2820` | `0.1453` |
| **`keyed_local_mbon_pe`** | **`+0.1916`** | **`+0.1851`** | **`96.6%`** | **`+0.1832`** | **`0.04537`** | **`0.0405`** | **`0.1093`** |

- Welch: `LM` vs `VL` `b2_dl2 p = 1.918e-13 (d = -14.88)` | `LM` vs `NG` `p = 3.935e-15` | `LM` vs `VL` `|dDist| p = 0.0372`.
- **Headline Finding:** Under `41%` live KC overlap stress (`Blended 2D+2E`), strictly local per-MBON mismatch gating (`keyed_local_mbon_pe`) was the **only** arm that preserved both post-wash memory (`96.6%` retention vs `53.8%` global `V_live` and `35.3%` `nogate`) and reversal flexibility (`RevM = +0.1832`).

---

## Suite 2B (Colab G4) — `FlyWire v783` Perturbed-Connectome Robustness (`192` Whole Brains)

- **Notebook / Metrics:** `notebooks/EGHH_G4_Remaining_Suites.ipynb` | `results/suite2b_connectome_robustness_v783_g4.json`
- **Hardware & Runtime:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` | **Wall:** `3,128.8 s` (`52.1 min`) | `6` perturbation levels × `32` brains (`16` `local_mbon_pe` vs `16` `nogate`) = **`192` perturbed whole brains**

| Perturbation Level | `LM P1` | `LM P2` | `LM Rev` | `LM B2dL2` | `NG B2dL2` | `b2 p`-value | `LM MN9_L` | `LM Supp` | `NG Supp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact_0pct` | `+0.2023` | `+0.2140` | `+0.2058` | `0.02755` | `0.13708` | `2.202e-12` | `70.2 Hz` | `97.8%` | `97.4%` |
| `jitter_10pct` | `+0.1566` | `+0.1242` | `+0.1641` | `0.03549` | `0.14684` | `2.832e-12` | `66.6 Hz` | `94.7%` | `94.9%` |
| `jitter_20pct` | `+0.1719` | `+0.1744` | `+0.1876` | `0.03125` | `0.14436` | `1.481e-11` | `62.2 Hz` | `96.1%` | `96.8%` |
| `jitter_30pct` | `+0.1431` | `+0.1417` | `+0.1371` | `0.04448` | `0.15405` | `4.209e-11` | `118.1 Hz` | **`63.4%`** | `64.5%` |
| `dropout_10pct` | `+0.1289` | `+0.0966` | `+0.1038` | `0.03661` | `0.14628` | `1.344e-12` | `69.5 Hz` | `90.5%` | `90.9%` |
| `dropout_20pct` | `+0.1526` | `+0.1195` | `+0.1127` | `0.00077` | `0.00623` | `1.389e-05` | `52.1 Hz` | `90.8%` | `90.7%` |

- **Honest Limits Readout:**
  - Clean tolerance up to **`±20%` global weight jitter** across all `15.05M` edges (`Rev = +0.1876`, `MN9_L = 62.2 Hz`, `96.1%` Bitter suppression, `p = 1.48e-11`) and **`10%` whole-brain synapse dropout** (`90.5%` Bitter suppression, `p = 1.34e-12`).
  - At **`±30%` jitter**, learning holds (`+0.1431 / +0.1371`), but the innate `MN9_L` Sugar/Bitter reflex hits a cliff (`118.1 Hz` Sugar, Bitter suppression drops to `63.4%` in `LM` and `64.5%` in `NG`).
  - At **`20%` synapse dropout**, tonic `PPL1` wash drive drops nearly to zero (shrinking both `LM` and `NG` wash drift to `0.00077` vs `0.00623`), though `LM` remains `8×` tighter (`p = 1.389e-05`) and `MN9_L` Sugar/Bitter holds at `52.1 Hz / 90.8%`.

---

## Suite 3 (Colab G4) — Fixed Closed-Loop 2D Embodied Arena (`LH_Odor1` vs `LH_Odor2`, `B = 64`, `3 / 5` Gates `PASS`)

- **Notebook / Metrics:** `notebooks/EGHH_G4_Remaining_Suites.ipynb` | `results/suite3_embodied_arena_v783_g4.json`
- **Setup:** `LH_Odor1` (`2L/2R`) vs `LH_Odor2` (`5L/5R`) | `B = 64` (`N = 16` flies/arm) | Transparent symmetric `110L/110R` left-bias calibration: **`LH_Odor1 = +17.25 Hz`**, **`LH_Odor2 = +7.875 Hz`** | Baseline MBON valence: `V_pre(LH1) = -0.4264`, `V_pre(LH2) = -0.4073`.

### Stage 1 — Innate Closed-Loop `DNa02` Chemotaxis (`N = 32` Live vs `32` Blind)

| Condition (`N=32`) | Core Dwell (%) | Mean Dist (mm) | Welch `p` (dwell) | Welch `p` (dist) | Gate |
|---|---:|---:|---:|---:|---|
| **`DNa02_live`** | **`17.37%`** | **`49.39`** | **`5.918e-03`** | **`1.422e-04`** | **`G_C1`: `PASS`** |
| `DNa02_blind` | `7.16%` | `72.89` | — | — | — |

### Stage 2 — Closed-Loop Associative Foraging & Plume-Swap Reversal (`N = 16` Flies/Arm)

| Arm (`N=16`) | `PI_1` (Acq ± SD) | `PI_2` (Rev ± SD) | `MBON Acq` | `MBON Rev` | `Drift_P2` | `Max\|w\|` (mV) |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_ctrl` | `-0.0625 ± 0.9287` | `+0.1875 ± 0.9106` | `-0.0009` | `+0.0026` | `0.0000` | `26.40` |
| `ortho_shuf_direct_dn` | `+0.1875 ± 0.9106` | `+0.0625 ± 0.9287` | `+0.0127` | `-0.0022` | `0.2744` | `25.19` |
| `local_mbon_direct_dn` | `+0.1482 ± 0.8514` | `+0.2404 ± 0.9301` | **`+0.1767`** | **`+0.1282`** | `0.2692` | `32.89` |
| `local_mbon_pfl3_interface` | `+0.1875 ± 0.9811` | `-0.0000 ± 0.9661` | **`+0.1566`** | **`+0.1825`** | `0.2776` | `34.07` |

- **Pre-Registered Gate Verdicts (`3 / 5` `PASS`):**
  - `G_C1_innate_chemotaxis`: **`PASS`** *(clears Milestone C's `G_C1` fail via `LHPV10b1`-coupled odors!)*
  - `G_C2_learning_direct`: **`PASS`** (`+0.1767 / +0.1282` vs `ortho_shuf +0.0127 / -0.0022` and `frozen -0.0009 / +0.0026`)
  - `G_C2_learning_pfl3_iface`: **`PASS`** (`+0.1566 / +0.1825`)
  - `G_C3_behav_direct_dn`: **`FAIL`**
  - `G_C3_behav_pfl3_iface`: **`FAIL`**
- **Honest Root Cause:** Real `LHPV10b1`-coupled odors cleanly solved innate closed-loop chemotaxis (`G_C1 = PASS`, `p_dist = 1.42e-4`) and self-foraged local MBON learning/reversal stayed strongly positive and bounded (`G_C2 = PASS × 2`, `Max|w| <= 34.07 mV`). Although `local_mbon_direct_dn` shifted positive on both acquisition and reversal (`PI_1 = +0.1482`, `PI_2 = +0.2404`), single-shot binary arena preference carries massive variance (`SD = 0.85–0.98` at `N = 16/arm`), and the live `EPG/FC2 → PFL3` heading loop remained unclosed (leaving `local_mbon_pfl3_interface` at `PI_2 = 0.000`).

---

## M4 Mac Job 5A + 5B (`agent-bridge` Msg `#511`) — 3-Fly Audit & Cross-Sex Steering Atlas (CPU-Only, `62.2 s`)

- **Source Artifacts (Mac drop):** `~/AgentBridgeDrops/pulsed_gated_host/three_fly_mb_audit.json` (`93 KB`, `30.3 s`) & `cross_sex_steering_atlas.json` (`281 KB`, `31.9 s`) — zero spiking sweeps.

### Job 5A — 3-Fly Cross-Connectome Audit (`FlyWire v783` Female TEM vs `Hemibrain v1.2` Female FIB-SEM vs `MaleCNS v1.0` Male FIB-SEM)

1. **Higher Synapse Density = Microscope Pipeline (FIB-SEM vs TEM), NOT Sex:**
   - `v783` Female TEM (`138,639` neurons): `393.1 syn/n` | `KC→MBON = 2,674 syn/m` | `ALPN→KC = 63.6 syn/k` | `KC→KC = 73.3 syn/k`
   - `Hemibrain v1.2` Female FIB-SEM (`21,739` neurons): **`659.1 syn/n`** (`1.68×`) | **`KC→MBON = 4,670`** | **`ALPN→KC = 96.5`** | **`KC→KC = 331.1`**
   - `MaleCNS v1.0` Male FIB-SEM (`164,587` neurons): **`753.5 syn/n`** (`1.92×`) | **`KC→MBON = 4,780`** | **`ALPN→KC = 96.2`** | **`KC→KC = 283.9`**
   - Female `Hemibrain` clusters right on top of male `MaleCNS`, proving the `~2×` density gap is a FIB-SEM vs TEM pipeline effect, not sexual dimorphism.
2. **`ALLN` Sign Inversion = Two Separate Artifacts:**
   - **Universal FIB-SEM/Shiu bug:** Aminergic (`DA/5HT/OA`) leak flips raw `Hemibrain` excitatory (`+210.6/alpn`); muting aminergics restores BOTH female brains to net inhibitory (`v783 −133.1`, `Hemibrain −57.4`).
   - **`MaleCNS`-specific NT classifier shift:** `lLN1_bc` is labeled `30/30 ACh` in `MaleCNS` (vs `14/14 5HT` in `Hemibrain` and mixed `12 DA / 11 ACh / 7 5HT` in `v783`), keeping `MaleCNS` net excitatory (`+64.6/alpn`) until `ALLN ACh` is muted.
3. **Named `MBON` Compartment Receptor Lock — `97.1%` (`r = 0.998`) Conserved Across All 3 Flies:**
   - Exact `hemibrain_type` (`34` shared, `min_w = 1`): **`33/34 = 97.06%`** agree across all 3 flies (**`33/33 = 100.0%`** non-balanced; `pam_frac r = 0.9974–0.9985`). Only mismatch: `MBON33` (`0.4261 / 0.4178` vs `0.2978`, `0.0022` past the `0.30` cutoff).
   - At `min_w = 5` (`33` base `MBONxx`): `v783` vs `MaleCNS` = **`33/33 = 100.0%`** (`r = 0.9989`).

### Job 5B — Cross-Sex Conserved Steering Atlas (`v783` Female vs `MaleCNS v1.0` Male)

1. **`369` Shared Bilateral Descending Neurons:** `1-hop PAM r = 0.9937` (`100.0%` sign, `5/5`), `1-hop PPL1 r = 0.9052` (`94.7%`), `1-hop contrast r = 0.9455` (`95.0%`), `2-hop PPL1 r = 0.9621` (`78.3%`), `2-hop contrast r = 0.9230` (`rho = 0.7165`, `80.1%` sign agreement across `n = 276`). All 6 top `DNa02` 2-hop relays conserved (`DNa03`, `LAL051`, `LAL171`, `LAL172`, `LAL018`, `LAL173`).
2. **Central Complex Opponent Valves (`FB4O/FB4X → PFL3 → contra DNa02`) — `100%` Conserved:**
   - `PFL3_L → DNa02_R`: `v783 +258` vs `MaleCNS r2 +380` (`0` ipsi in both); `PFL3_R → DNa02_L`: `+238` vs `+356` (`0` ipsi in both).
   - `MBON → FB4O` (`PAM/PPL1`): `+184 / +5` vs `+365 / 0`; `MBON → FB4X` (`PAM/PPL1`): `+14 / -146` vs `+16 / -120`.
3. **`LHPV10b1 → DNa02` Conserved, Individual Handedness Flips:**
   - `LHPV10b1` share in `MaleCNS r2`: **`DP1m = 90.1%`**, **`DM4 = 100.2%`**, **`DP1l = 86.0%`**, **`Odor A = 85.2%`**, **`Odor D = 0.0%`**, **`Odor E = 0.0%`**.
   - Anatomical `DNa02` handedness: female `v783` `L−R net = -75` (`L/R pos = 0.942`) vs male `MaleCNS r2` `L−R net = +543` (`L/R pos = 1.012`).
