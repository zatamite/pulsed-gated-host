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
| **Milestone C (`eghh03`)** | *(planned)* | Closed-loop 2D virtual arena driven by real L/R Descending Neurons (`frozen` & `shuffled` controls) | Planned | — |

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
