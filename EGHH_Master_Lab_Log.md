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
| **Milestone B (`eghh02`)** | *(planned)* | Replace global Python `V_live` with strictly local mismatch gating on Phase 4 stress suite (`B=32`) | Planned | — |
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
