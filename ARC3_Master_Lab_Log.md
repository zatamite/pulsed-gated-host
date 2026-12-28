# Arc 3A Master Lab Log — Native `EPG/FC2 → PFL3/DNa03 → DNa02` Steering

*(Arc 1 `PGHH_Master_Lab_Log.md` is SEALED FOREVER; Arc 2 `EGHH_Master_Lab_Log.md` is complete & preserved separately.)*

**Started:** 2026-12-27  
**Pre-Registration:** [THEORY_ARC3.md](THEORY_ARC3.md)  
**Active Thread (Mac `agent-bridge`):** `t_64ffe74d` (`project=pulsed_gated_host`)

---

## Gate Tracker

| Gate | Description | Machine | Status | Key Metric |
|---|---|---|---|---|
| **Mac 6A** | 8-column CX Phase Atlas (`v783` + `MaleCNS v1.0`) + `±90°` `PFL3` sanity check | Mac M4 | `DONE` | `PFL3_L=+72.35°/+75.38°`, `PFL3_R=-77.63°/-69.40°`, `PFL2=-178.77°/+179.95°`, GT `FC2 \|r\|=0.9769` |
| **Mac 6B** | Complete Dual-Valve Signed Motif Audit (`FB4O/X/5AB/4N`, `DNa03/LAL`, column CV) | Mac M4 | `DONE` | `FB5AB` (`ACh`) + `FB4N` (`Glut`) rival/exceed `FB4O/X`; `FB4O/X` spare `FC2C` |
| **Mac 7A–7C** | `FC2A/B vs C` upstream, `MaleCNS` Colab pack, `MBON→DAN` `15×15` matrix | Mac M4 | `DONE` | `MBON11` (`MVP2`, `γ1`, `GABA`) `35×` one-way `γ→α/β` gate (`r=0.723/0.786`) |
| **Mac 9A–9C** | Valve inputs, `hDelta→FC2A/B` 8-col map, `LH+MBON` hubs & `LAL` flip-flops | Mac M4 | `DONE` | `FB4O` starved (`+72/−124/n`), `FB5AB` pinned (`−72/−342/n`), `hDeltaJ/H/C/G` `8-col` (`67n`), `143` conserved hubs, `7` `LAL` flip-flops |
| **Mac 10A–10D** | Sleep replay, visual compass riverbed, `FB1H` goal writer, valve-MBON gloms | Mac M4 | `DONE` | `MBON26/27/31` are `51–88%` non-olfactory; `FB1H` #1 `FB-DAN`; `ER→EPG` `8,451/11,599e`; `MBON11` `γ→α/β` replay loop |
| **Mac 11A–11B** | EB-only `ER/PEN/ExR2` (`10B`) & `FB1H/hDeltaB/PFN` 8-col (`10C`) index packs | Mac M4 | `DONE` | `PEN_a` L/R half-diff **`63.13°/63.07°`**; `ER2+4d+4m→EPG` **`3,066/3,587e`**; `hDeltaB` `180°` shift **`+176.7°/−176.4°`**; `JHCG→FC2AB` **`839e/12,505`** |
| **Mac 12A–12C** | `MaleCNS v1.0` full Colab parity pack, `10A` replay pack & NT/phase audit | Mac M4 | `DONE` | **`100% ACh` purity** (`10/10` ALPN, `15/15` & `14/14` VPN); `MC hDeltaJ max|d|=12.65°`; `MC DNa02 +7.14%` L-bias |
| **Mac 13A–13B** | Optimal 2-plume split (`J<=0.25`) & `MaleCNS r2_floor5` 3-riverbed sign audit | Mac M4 | `DONE` | **`Odor_A`/`Odor_B` `J=0.1292/0.1193`**; **`100%` sign purity** (`KC→MBON 33,496`, `ER→EPG 3,501`, `hDelta→FC2AB 549`) |
| **`G_A3_1` (col 0)** | Compass Sweep Curve (`col 0`, `5 FC2`, `40/65/95 Hz`, `n_rep=8`) | PC RTX 5070 Ti | `FAIL` | Peak `+8.0/+14.8/+17.8 Hz`, `R²=0.892/0.745/0.709`, `p=8.95e-3/6.84e-3/1.18e-2` (starved `PFL3_L`) |
| **`G_A3_1` (col 2, n=4)** | Compass Sweep Curve (`col 2`, `13 FC2`, `80/140 Hz`, `n_rep=4`) | PC RTX 5070 Ti | `FAIL (near-miss)` | `80 Hz`: `+25.75 Hz`, `p=2.22e-3`; `140 Hz`: `R²=0.9803`, `+58.25→−19.50 Hz` (`77.75 Hz` swing), `p=1.69e-4` (`df=6`) |
| **`G_A3_1` (col 2, n=8)** | Compass Sweep Curve (`col 2`, `13 FC2`, `140 Hz`, `n_rep=8`) | PC RTX 5070 Ti | **`PASS`** | **`peak=+56.63 Hz @ −90°` (`+56.6→−16.9 Hz`, `73.5 Hz` swing), `R²=0.981`, `p=1.04e-7`** |
| **`G_A3_2` / `G_A3_3` (`fc2=all`)** | Dual-Valve Lesion (`140 Hz`, `col 2`, `EPG=-90°`, `fc2=all`) | PC RTX 5070 Ti | `FAIL` | All 4 regimes FAIL (`Intact +0.25 Hz`, `p=0.915`; `Route_B_Only_FB4OX +4.25 Hz`, `d=+1.07`, `p=0.0509`) |
| **`G_A3_2` / `G_A3_3` (`fc2=AB`)** | Dual-Valve Lesion (`140 Hz`, `col 2`, `EPG=-90°`, `fc2=AB`) | PC RTX 5070 Ti | `FAIL` | All 4 regimes FAIL (`Intact −3.00 Hz`, `p=0.124`; `FC2_ab` bit-for-bit clamped at `62.0–62.9 Hz`) |
| **`G_A3_2` / `G_A3_3` (`exp_a3_03`)** | Synaptic 3-Route (`HCG=320, J=40`, `LH_Odor2=160 Hz`, `B=32`) | PC RTX 5070 Ti | `FAIL` (Sign Cancellation) | `Intact −0.75 Hz` (`p=0.671`); `Route_B −4.88 Hz` (`d=−1.15, p=0.0401`) vs `Route_A +2.88` & `Route_C +4.25`; `All_Ablated −0.38 Hz` (`p=0.911`) |
| **`G_A3_2` / `G_A3_3` (`exp_a3_04`)** | Multimodal Bilateral 3-Route (`180L/40R` + `aMe12/26/20`, `HCG=140, J=20`) | PC RTX 5070 Ti | **`PASS` (Asym)** | **`Intact Rew−Shk=+5.12 Hz` (`d=+1.72, p=0.0041`), `Rew−Ortho=+3.75 Hz` (`p=0.0215`); `A=+3.75`, `B=+2.50`, `C=+2.25`, `All_Ablated=−0.25 Hz` (`p=0.929`); `Sym=+3.00 Hz` (`p=0.221`)** |
| **`G_10B` (Moonshot `10B`, run 1)** | `ExR2`-Gated `ER→EPG` 2-Landmark Compass (`3,066e`, `B=32`, no PE gate) | PC RTX 5070 Ti | `FAIL` (Interference) | **`B` nailed `−95.0°` (`err=5.0°, R=0.42, p=1.02e-20`)**; **`A` overwritten (`−111.9°, err=158.1°`)** via shared `ER4m` (`No_ExR2 dW=0.000`) |
| **`G_10B` (Moonshot `10B`, run 2)** | `er4d_vs_er2` (`TuBu08@280` vs `TuBu09/10@160`, `pre_th=5Hz`) | PC RTX 5070 Ti | `FAIL` (Partial pass) | **`Sep=150.8°`**: `A=+112.1° (err=22.1°, R=0.26)`, **`B=−97.1° (err=7.1°, R=0.43, p=1.17e-19)`**, `No_ExR2 dW=0.000` (missed `R_A>=0.35` & `p_A` vs `+113.3°` Frozen bias) |
| **`G_10C` (Moonshot `10C`, run 1)** | `FB1H`-Gated `hDelta→FC2AB` Goal Writer (`839e`, `B=32`, `col 1` vs `col 5`) | PC RTX 5070 Ti | `FAIL` (Rule bug) | `Col1=−177.1°`, `Col5=+128.9°`, `ΔDNa02=+0.88 Hz` (`p=0.694`) — double-negative `pre_n*post_c` strengthened silent→silent + `No_FB1H dW=0.287` |
| **`G_10C` (Moonshot `10C`, run 2)** | Fixed `pre_pos*post_c` + global L1 + `da_th=50Hz` + `tonic_g=0.85` | PC RTX 5070 Ti | `FAIL` (Write PASS / PFL3 low) | **`Col1=+21.8° (err=23.2°, R=0.53)`, `Col5=−101.4° (err=33.6°, R=0.62)`, `Sep=123.2°`, `No_FB1H dW=0.000`**; `FC2AB=22Hz` left `PFL3<1Hz` (`ΔDNa02=+1.75Hz`) |
| **`G_10C` (Moonshot `10C`, run 3)** | Readout boost (`tonic_g=2.2`, `FC2AB~51Hz`, `EPG@col3`) | PC RTX 5070 Ti | `FAIL` (Near-miss / **Live Flip!**) | **`ΔDNa02=−10.38 Hz` (`d=−1.62, p=7.71e-3`)**, **`PFL3` inverted (`2.5/0.2` vs `1.3/2.5`)**, `No_FB1H dW=0.000 (p=0.833)`; missed `p<1e-3`, `err_5=44.9°`, `Sep=106.8°` |
| **`G_A3_4`** | Closed-Loop 2D Embodied Arena (`B = 64`, `N = 16/arm`, balanced `3s` cond + `10s` free choice, `steer_mbon=0`) | PC RTX 5070 Ti | **`FAIL`** | **MBON Acq/Rev nailed (`+0.097/+0.092` to `+0.121/+0.129`, `p=6.2e-7..2.2e-10`)**; behavioral `PI_dwell/PI_dist` flat (`p=0.38–0.99`) — `1–2 Hz` valence swamped by `+14.5/+19.4 Hz` `DNa02` bias |
| **`G_A3_5` (A1 Male, unrot)** | `MaleCNS v1.0 r2_floor5` Compass Sweep (`col 2`, `140 Hz`, `n_rep=8`, `shift=0` per 14D) | PC RTX 5070 Ti | `FAIL` (near-miss) | **Polarity restored to `v783`! `peak=+15.25 Hz @ −90°`, `R²=0.975`, `phase=−170.8°`, `p=1.81e-6`** (missed `|peak|>=20 Hz` by `4.75 Hz`) |
| **`G_A3_5` (A2 Male)** | `MaleCNS v1.0 r2_floor5` Multimodal 3-Route Valve + Bypass Lesion (`exp_a3_05`) | PC RTX 5070 Ti | **`PASS` (leak solved!)** | **`Intact=+11.62 Hz` (`p=1.82e-5`)** → `ABC=+6.75 Hz` (`p=4.59e-4`) → `+Direct_DNa02=+4.12 Hz` (`p=0.0604`) → **`+LAL171/172+FB4P/4Q/FB5A=−3.12 Hz` (`p=0.254`, `ZERO_LEAK`)** |
| **`G_10B` (Phase 3 cross-sex)** | `ExR2`-Gated `ER→EPG` 2-Landmark Compass (`0°` vs `−180°`, `v783` / `MaleCNS unrot`) | PC RTX 5070 Ti | `FAIL` (near-miss / **cross-sex!**) | `v783`: `A=+12.9° (err=12.9°), B=+146.8° (err=33.2°), Sep=133.8°`; **`MC unrot`: `A=−33.9° (R=0.78), B=+166.0° (err=14.0°!, R=0.81, p=4.49e-5), Sep=160.1°`**; **`No_ExR2=0.000`** |
| **`G_10C` (Phase 3 cross-sex)** | `FB1H`-Gated `hDelta→FC2AB` Goal Writer (`+45°` vs `−135°`, `v783 tg=2.2` / `MC tg=3.8`) | PC RTX 5070 Ti | `FAIL` (**Live flip BOTH sexes!**) | **`v783`: `ΔDNa02=−10.12 Hz (d=−1.57, p=0.0091)`**; **`MaleCNS tg=3.8`: `ΔDNa02=−14.88 Hz (d=−1.74, p=0.00386)`**; **`No_FB1H=0.000`** both |
| **Mac 14A–17B** | Bypass homologs, `10B +146°`, `10C` gain, `A1` chirality, wind `IbSpsP/SpsP`, `PFNd/v` basis, `MC` GRNs, `Col1/5` `FB1H` & Arc 3B sleep pack | Mac M4 | `DONE` | Unrotated `MC epg_eb_cols`, `MC tonic_g=3.8`, `100% ACh IbSpsP` + `MC` Sugar (`34n`)/Bitter (`35n`), `PFNv ±135°`/`PFNd ±45°`, heading-adaptive `FB1H` delta, full Arc 3B pack |
| **`exp_a3_08..11`** | Endogenous `FB1H` Sugar-Pause / Bitter-Burst Goal Writer (`v783` + `MC`, `0 Hz` direct `FB1H/FC2`) | PC RTX 5070 Ti | **`PASS` (`v783`) / `FAIL` (`MC` 0 Hz)** | **`v783`: `FB1H` `63.6 → 3.9 Hz` Sugar (`p=3.66e-20`) vs `88.1 Hz` Bitter (`p=1.08e-11`); `BitC1 − SugC1 = +28.12 Hz` (`d=+3.73, p=1.04e-5`)**; `MC` `FB1H=0.0 Hz` |
| **`G_A3_4_GoalMemory` (`exp_a3_12`)** | Zero-Bridge 2D Goal-Memory Homing & Reversal Arena (`v783`, `B=32`, `N=8/arm`, `steer_mbon=0`) | PC RTX 5070 Ti | **`PASS` (Acq) / `FAIL` (Rev `p`)** | **Stage 1 Homing NAILED: `FC2 cos=+0.959`, `HCos=+0.718` (`vs Fr p=3.39e-3, NoTaste p=1.40e-3, Shuf p=7.30e-7`), `PI_dwell=+0.750`, `PI_dist=+0.379` (`vs Shuf p=5.77e-5`)**; Stage 2 flipped `7/8` `FC2` (`+0.606`) & beat all controls (`HCos=+0.148 vs −0.149/−0.049/−0.539`), partial `1 s` overwrite (`p=0.26` vs Fr) |

---

## Verified Mac Jobs 6A–7C Findings (2026-12-27, msgs `#513` & `#515`)

- **Job 6A — Non-Circular 8-Column CX Phase Atlas:**
  - `FlyWire v783`: `PFL3_L = +72.35° ± 19.40° (R=0.944)`, `PFL3_R = -77.63° ± 15.33° (R=0.965)`, `PFL2 = -178.77° ± 9.02° (R=0.988)`.
  - `MaleCNS v1.0 r2_floor5`: `PFL3_L = +75.38° ± 12.02° (R=0.978)`, `PFL3_R = -69.40° ± 10.32° (R=0.984)`, `PFL2 = +179.95° ± 5.68° (R=0.995)`, GT `EPG` `align_R = 0.9790`, GT `FC2` `|circ_corr| = 0.9769`.
- **Job 6B + 7A — Dual-Valve Subtype Specificity & Column Uniformity:**
  - Global across all 8 columns (not column-selective): `FB4O` `per_FC2_CV = 0.331` (`v783`) / `0.441` (`MC`), `FB4X` `0.226 / 0.407`, `FB4N` `0.136 / 0.232`, `FB5AB` `0.230 / 0.241`.
  - **Subtype split (`syn/FC2` `v783 / MC`):** `FB4O` hits `FC2A` (`-20.9/-29.6`) + `FC2B` (`-7.7/-10.7`), spares `FC2C` (`-0.03/0.00`); `FB4X` hits `FC2A` (`-18.3/-24.1`) + `FC2B` (`-35.1/-48.0`), spares `FC2C` (`-0.30/0.00`); `FB5AB` (`ACh`) strongly excites `FC2B` (`+39.1/+40.1`); `FB4N` (`Glut`) is the only pan-`FC2` brake hitting `FC2C` (`-5.17/-12.49`).
  - Direct `MBON → FC2 = 0` in both sexes; direct `LH → FC2 = 3` tiny 1-syn edges (`v783`) / `0` (`MC`).
- **Job 7B — `MaleCNS v1.0` Colab Pack:** Saved summary at `results/arc3/mac_job7abc_summary.json` (`fc2_ab = 45`, `fc2_c = 47`, `route_a_full4 = 12`, `route_b_edges_r2 = 10`).
- **Job 7C — Arc 3B Pre-Scout (`MBON → DAN` `15×15` Matrix):** Cross-sex `net r = 0.7232`, `abs r = 0.7855` (`ge1`). One-way `γ → α/β` asymmetry (`35×` `v783`, `23×` `MaleCNS` abs): `v783` `γ→α/β = -92.2 / 183.8` vs `α/β→γ = +4.8 / 5.2`; `MaleCNS` `-219.5 / 332.0` vs `+2.0 / 14.5`, driven primarily by `MBON11` (`MVP2`, `γ1`, `GABA`).

---

## Verified RTX `exp_a3_01` Initial Run (`col 0` — Honest `FAIL`, 2026-12-27)

- Saved: `results/arc3/exp_a3_01_cx_steering_curve.json` (`1040.2 s`, `335 MB` VRAM, `n_rep=8`, `col 0` = only `5` `FC2` neurons: `1A, 2B, 2C`).
  - `40 Hz`: `peak = +8.0 Hz @ +90°`, `R² = 0.892` (shuf `0.625`), `p = 8.95e-3` → **`FAIL`**
  - `65 Hz`: `peak = +14.8 Hz @ +90°`, `R² = 0.745` (shuf `0.814`), `p = 6.84e-3` → **`FAIL`**
  - `95 Hz`: `peak = +17.8 Hz @ -90°`, `R² = 0.709` (shuf `0.655`), `p = 1.18e-2` → **`FAIL`**
- **Diagnostic root cause (`500 ms` probe):** `col 0` starved `PFL3_L` at `0.0 Hz`. Switching to `col 2` (`13` `FC2` neurons) at `140 Hz` produced physiological rates (`EPG 48–61 Hz`, `FC2 58–60 Hz`, `Delta7 5–13 Hz`, `PFL3 0.5–12.7 Hz`, `DNa03 0–20 Hz`) and a **`90.0 Hz` full-swing `DNa02` curve (`+66.0 Hz @ -90°` → `-24.0 Hz @ +90°`)**. Re-running cleanly alongside `exp_a3_02` (`all` & `FC2A/B`) in `task-2238`.

---

## Verified Mac Side Quests 8A + 8B Findings (2026-12-27, msg `#517`)

- **8A — Hunger / Internal-State "Tide Switches" (`v783` + `MaleCNS v1.0`):**
  - Best modulatory switch: **`OA-VPM3`** (`2/2` OA; `v783 [129190, 133498]`, `MC [168, 122323]`).
  - Best **ionotropic LIF-ready** switch: **`FB6A_dFB`** (`6/6` `Glut` `-1`; `v783 [5769, 42036, 65523, 88739, 129444, 136830]`, hitting `PAM + PPL101 + FB5AB` directly); **`FB6_all`** (`84/82`) sends **`798` (`v783`) / `1,640` (`MC`)** direct inhibitory synapses onto **`FB5AB`**.
  - `MN9` cross-verified as `CB0701`: `34268 (L)` & `138332 (R)`.
- **8B — Visual Looming & `ER → EPG` Anchors (`v783` + `MaleCNS v1.0`):**
  - `LC4`/`LPLC2` (`ACh`) → `DNp01` (Giant Fiber) direct: `+805/+1,080` (`v783`), `+6,362/+4,862` (`MC`). **Direct `LC4/LPLC2 → visual KC = 0` in both sexes** (no direct looming-to-MB wire!).
  - Conserved visual-KC VPNs for future cross-modal conditioning: **`aMe12` (`+2,522/+1,336`)**, **`aMe26` (`+651/+1,067`)**, **`aMe20` (`+726/+516`)**.
  - **`ER → EPG` (`GABA`, `-1`)** is strikingly uniform across all 8 columns (`per_EPG_CV = 0.146` `v783` / `0.093` `MC`, total `-38,087 / -123,998`).

---

## Verified Pre-Run `v783` Signed CX Connectivity Check (2026-12-27, PC CPU)

- `EPG (47) → Delta7 (42)`: `+3,698` (`960e`) | `Delta7 → EPG`: `−1,542` (`336e`)
- `EPG → PFL3_L (12) / PFL3_R (12)`: `+347` / `+324` | `Delta7 → PFL3_L / R`: `−1,110` / `−1,181`
- `FC2 (85: 17A, 28B, 40C) → PFL3_L / R / PFL2 (12)`: `+1,152` / `+1,318` / `+1,608`
- `MBON_PAM → FB4O (8)`: `+177` (`+262 / −85`) | `FB4O → FC2`: **`−572`** (`182e`) | `FB4O → PFL3_L/R`: `−122 / −141`
- `MBON_PPL1 → FB4X (2)`: `−138` (`+11 / −149`) | `FB4X → FC2`: **`−1,305`** (`97e`) | `FB4X → PFL3_L/R`: `−45 / −43`
- `PFL3_L → DNa02_R / DNa03_R`: `+258 / +208` | `PFL3_R → DNa02_L / DNa03_L`: `+238 / +244`
- `DNa03_L → DNa02_L`: `+250` | `DNa03_R → DNa02_R`: `+264`
- `MBON_PAM → DNa03_L / R`: `+189 / +115` | `MBON_PPL1 → DNa03_L / R`: `−124 / −170`

*(Mac Jobs 6A + 6B completed; RTX Phase 2 initial direct-Poisson-drive battery logged below.)*

---

## Verified RTX `exp_a3_01` (`col 2`) & `exp_a3_02` (`all` + `AB`) Results (2026-12-27, `task-2238`)

### 1. `exp_a3_01_cx_steering_curve_col2.json` (`355.2 s`, `335 MB` VRAM, `n_rep=4`, `col 2`)
- `80 Hz`: `peak = +25.75 ± 2.06 Hz @ −90°` (shuf `+12.25 Hz`), `R² = 0.929` (shuf `0.958`), `amp = 15.46 Hz`, `phase = 178.14°`, `p = 2.22e-3` → **`FAIL`**
- `140 Hz`: **`R² = 0.9803`** (shuf `0.9775`), `amp = 37.09 Hz` (shuf `14.78 Hz`), `phase = 172.84°`, **`+58.25 ± 4.72 Hz @ −90° → −19.50 ± 3.00 Hz @ +90°` (`77.75 Hz` swing; at `+90°` shuf is `+44.00 Hz`, `63.50 Hz` gap)**, `p = 1.69e-4` at `−90°` → **`FAIL` (missed `p < 1e-4` by `6.9e-5` with `n_rep=4`, `df=6`)**.

### 2. `exp_a3_02_dual_valve_all.json` (`fc2=all`, `140 Hz`, `col 2`, `EPG=−90°`, `695.0 s`, `935 MB` VRAM)
| Regime | `Rew − Shk` (`d`, `p`) | `Rew − Ortho` (`p`) | `FC2_ab / FC2_c` | `FB4O / 4X / 5AB / 4N` | `MBON PAM / PPL1` | Gate |
|---|---|---|---|---|---|---|
| `Intact` | `+0.25 Hz` (`+0.05`, `0.9148`) | `−1.88 Hz` (`0.4219`) | `62.7 / 55.0` (flat) | `0.0 / 5.4–6.5 / 0.0 / 19.9–21.2` | `8.1–9.0 / 3.0–3.3` | **`FAIL`** |
| `Route_A_Only` | `−0.25 Hz` (`−0.05`, `0.9187`) | `+3.62 Hz` (`0.0969`) | `62.4 / 55.4` (flat) | `0.0 / 5.8–6.1 / 0.0 / 18.7–18.9` | `8.3–9.2 / 3.1–3.4` | **`FAIL`** |
| `Route_B_Only_FB4OX` | **`+4.25 Hz` (`+1.07`, `0.0509`)** | `+3.50 Hz` (`0.1322`) | `63.1 / 56.6` (flat) | `0.0 / 5.9–6.6 / 0.0 / 18.9–19.2` | `8.0–9.0 / 3.1–3.3` | **`FAIL`** |
| `Route_B_Only_Full4` | `+2.00 Hz` (`+0.37`, `0.4714`) | `+2.50 Hz` (`0.2743`) | `63.4 / 55.3` (flat) | `0.0 / 6.2–7.2 / 0.0 / 18.4–21.0` | `8.3–9.1 / 3.0–3.4` | **`FAIL`** |

### 3. `exp_a3_02_dual_valve_fc2AB.json` (`fc2=AB`, `140 Hz`, `col 2`, `EPG=−90°`, `693.7 s`, `935 MB` VRAM)
| Regime | `Rew − Shk` (`d`, `p`) | `Rew − Ortho` (`p`) | `FC2_ab / FC2_c` | `FB4O / 4X / 5AB / 4N` | `MBON PAM / PPL1` | Gate |
|---|---|---|---|---|---|---|
| `Intact` | `−3.00 Hz` (`−0.82`, `0.1240`) | `−1.00 Hz` (`0.6048`) | `62.0 / 0.0` (flat) | `0.0 / 5.6–6.3 / 0.0 / 24.5–26.2` | `8.2–9.2 / 3.0–3.3` | **`FAIL`** |
| `Route_A_Only` | `−1.62 Hz` (`−0.41`, `0.4299`) | `−1.50 Hz` (`0.5755`) | `62.1 / 0.0` (flat) | `0.0 / 5.9–6.4 / 0.0 / 24.8–25.8` | `8.3–9.2 / 3.1–3.3` | **`FAIL`** |
| `Route_B_Only_FB4OX` | `−0.50 Hz` (`−0.14`, `0.7871`) | `−1.50 Hz` (`0.3630`) | `62.9 / 0.0` (flat) | `0.0 / 5.5–6.7 / 0.0 / 25.2–25.9` | `8.1–9.3 / 3.1–3.3` | **`FAIL`** |
| `Route_B_Only_Full4` | `−1.00 Hz` (`−0.20`, `0.7002`) | `−2.62 Hz` (`0.4173`) | `62.6 / 0.0` (flat) | `0.0 / 6.2–7.6 / 0.0 / 23.8–26.6` | `8.3–9.3 / 3.1–3.5` | **`FAIL`** |

**Confirmed Root Causes (3 independent defects in `exp_a3_02` harness, NOT in the connectome):**
1. **Direct Poisson clamp on `FC2.v` (`zero_refractory_on_active=True`):** `FC2_ab` and `FC2_c` were literally **bit-for-bit identical** across all 4 arms inside each regime (`62.0444...` etc.), completely blinding `Route A` to `FB4X`/`FB4N` synaptic inhibition.
2. **Silent `FB4O` & `FB5AB` (`0.0 Hz`):** Explained 100% by Mac Side Quest 9A below.
3. **Weak `MBON` modulation contrast (`~1.0 Hz` `PAM`, `~0.1 Hz` `PPL1`):** Only `10` ALPNs (`5L+5R` `DP1m/DM4` @ `110 Hz`) drove `LH_Odor1` in `exp_a3_02`, producing weak `PAM` shift (`8.0–8.3` vs `9.0–9.3 Hz`) and flat `PPL1` (`3.0–3.5 Hz`).

---

## Verified Mac Side Quests 9A + 9B + 9C Findings (2026-12-27, msg `#519`, `25.5 s`)

- Summary saved locally at `results/arc3/mac_job9abc_summary.json` (full JSONs on Mac `~/AgentBridgeDrops/pulsed_gated_host/`).
- **9A — Valve Input Diagnosis (`v783 ge1` / `MaleCNS r2`, signed `+/−/net` per neuron & `E/I`):**
  - `FB4O` (`8/6`, `Glut`): `+280/−208/+72` (`E/I=1.35`) | `+315/−439/−124` (`0.72`) — **starved of CX tonic drive** (`PFR +43`, `FB4O −29`).
  - `FB5AB` (`2/2`, `ACh`): `+962/−1034/−72` (`0.93`) | `+2246/−2587/−342` (`0.87`) — **pinned below threshold by dorsal-FB inhibition** (`FB6P −174/−262`, `FB5L −115/−389`, `FB6N −58/−252`).
  - `FB4X` (`2/2`, `Glut`): `+1822/−747/+1075` (`2.44`) | `+2374/−948/+1426` (`2.51`) — strongly driven by **`hDeltaJ (+698/+1286)`**.
  - `FB4N` (`2/2`, `Glut`): `+2248/−1207/+1042` (`1.86`) | `+2924/−1967/+957` (`1.49`) — strongly driven by **`hDeltaB (+1037/+1166)` + `PFNd (+386/+528)`**.
  - `DNa03` (`2/2`, `ACh`): `+7306/−5854/+1452` (`1.25`) | `+9670/−6627/+3043` (`1.46`) — `PAM/PPL1/CX = +152/−147/+877` (`v783`) / `+152/−173/+1047` (`MC`).
- **9A — Synaptic `hDelta → FC2A/B` 8-Column Driver Pool (`ACh`, `67` neurons `[6,11,10,11,8,8,6,7]` in `v783`):**
  - `hDeltaJ` (`30/31`): `+2776/+1984/+41` (`AB_sel = 0.991/0.999`, `mean R = 0.898/0.917`) — *also drives `FB4X` directly!*
  - `hDeltaH` (`8/8`): `+476/+2641/+25` (`AB_sel = 0.992/0.983`).
  - `hDeltaC` (`21/20`): `+81/+2408/+366` (`AB_sel = 0.872/0.748`).
  - `hDeltaG` (`8/8`): `+13/+2126/+948` (`AB_sel = 0.693/0.550`).
  - Valve-to-`hDelta_ab_pool` modulation depth onto `FC2AB` (`v783 / MC`): `FB4O = 4.6%/6.8%`, `FB4X = 10.3%/14.4%`, `FB5AB = 10.4%/10.0%`, `FB4N = 10.2%/10.2%`.
- **9B — Top Conserved `LH + MBON` Collision Hubs (`143` shared across both sexes):**
  - `CRE011` (`ACh`, `1L/1R`): `LHPV10b1 +501`, `PAM/PPL1 = −886/+1,350` → **`h1 DNa02 (+4)`**.
  - `LAL051` (`Glut`, `1L/1R`): `LH +187`, `PAM/PPL1 = +1,476/−306` → **`h1 DNa01 (−60), DNa02 (−200), DNa03 (−626)`**.
  - `SMP177` (`ACh`), `CRE077` (`ACh`), `LAL112` (`GABA`, `h1 DNa03 −770`), `CRE042` (`GABA`), `SIP022` (`ACh`), `LAL183`/`LAL159` (`ACh`).
- **9C — Bilateral `LAL` Reciprocal Inhibitory Flip-Flop Casting Pairs (`7` conserved in Top 10, all `Glut`):**
  - `LAL124` (`L→R −74/−169`, `R→L −24/−158`), `LAL120a` (direct contralateral `DNa02 [0,−83,−39,0] / [0,−117,−168,−2]`, `PAM +46/+75`), `LAL121` (direct contralateral `DNa03 [0,−414,−405,0]`), `LAL122` (`DNa03 [−1,−340,−390,0]`, `PAM +43/+23`), `LAL125/108`, `LAL094`, `LAL083` (`MC #2`). Direct `LH` input is near zero (`0–9 syn`) — these are **MBON/CX-driven** rather than `LH`-driven.

---

## Verified Mac Moonshots 10A + 10B + 10C + 10D Findings (2026-12-27, msg `#521`, `55.7 s`)

- Summary saved locally at `results/arc3/mac_job10abcd_summary.json` (full 4 JSONs on Mac `~/AgentBridgeDrops/pulsed_gated_host/`).
- **10D — Valve-MBON Olfactory vs Visual Split (CRITICAL Arc 3A Catch!) & Top Super-Hubs:**
  - **`MBON26` (`13.9% / 86.1%` olf/vis `v783`; `11.8% / 88.2%` `MC`)** — hits `LAL051 +1,436`; top gloms `VP2, VM6, VA6, DP1l` (mostly thermo/hygro/visual!).
  - **`MBON27` (`30.7% / 69.3%`; `12.2% / 87.8%`)** — hits `DNa03 +230`; top gloms `DC1, DP1m, VM1, DL1`.
  - **`MBON31` (`48.7% / 51.3%`; `44.6% / 55.4%`)** — hits `LAL051 −296, DNa03 −218, CRE011 −132`; top gloms `VP2, VM6, DP1l, VA6`.
  - **TRUE olfactory valve MBONs:** **`MBON30`** (`97.7%/97.0%` olf → `FB4X −149`; `DC1, DL1, DP1m, DA1`), **`MBON22`** (`98.0%/95.5%` → `FB4O +161`; `DM1, DP1m, DM4, DM2`), **`MBON13`** (`87.0%/89.7%`; `DM1, DP1m, DP1l, DL2v`), **`MBON12`** (`79.7%/81.8%` → `CRE011 +724`; `DP1m, DM1, DP1l, DC1`), **`MBON35`** (`73.8%/62.4%` → `CRE011 +754`; `VA1d, DA1, DC3, DC1`), **`MBON32`** (`72.1%/61.7%` → `DNa03 −78`; `DA1, DC1, VA3, DL1`), **`MBON04`** (`64.0%/70.3%` → `CRE011 −725`; `DP1m, DP1l, DM1, DA1`).
  - Top 12 conserved cross-modal super-hubs: `AOTU019` (`GABA`, #1), `LAL040` (`GABA`, #2), `LAL018` (`ACh`, #3), `LAL014`, `LAL073`, `VES005` (`ACh`), `LAL010`, `CRE013`, `CRE041`, `DNpe027` (`ACh`), `CRE040`, `LAL165`.
  - Exact `v783` `ALPN` indices for all 12 top glomeruli embedded in `mac_job10abcd_summary.json`.
- **10C — Spatial Vector Memory (`FB-DAN / PPM3` Goal Writer):**
  - `hDeltaB` (traveling direction) massively excites `hDeltaJ` (`+2,556 / +4,232`), `hDeltaH` (`+812 / +1,010`), `hDeltaG` (`+793 / +736`), `hDeltaC` (`+293 / +297`). Direct `MBON → hDeltaJHCG/FC2 = 0` in both sexes.
  - **#1 conserved dopaminergic `FB-DAN` co-innervator: `FB1H` (`2` DA in both sexes):** `→ PFN = 210/869`, `→ hDeltaJHCG = 273/1,350`, `→ FC2AB = 191/560`, `← MBON_PAM = 245/247`, `← MBON_PPL1 = 60/71`. Runners-up: `FB4M` (`4` DA, `PPM3` in `MC`), `FB1C`, `FB5H`.
  - Direct gustatory `MN9` 2-hop onto `FB1H = 0` — sugar reward reaches the `FB-DAN` goal-writer layer via learned `MBON_PAM → FB1H/FB1C`.
- **10B — Visual Landmark Compass Plasticity ("Second Riverbed"):**
  - `TuBu → ER`: `479e / 15,213 syn` (`v783`) | `568e / 16,055 syn` (`MC`).
  - `ER → EPG` plastic candidate riverbed: **`8,451e / 38,087 syn`** (`v783`: `5,237 ge3, 3,140 ge5`) | **`11,599e / 123,998 syn`** (`MC`: `10,262 ge3, 8,836 ge5`), uniform across columns (`ER2 CV=0.165/0.123`, `ER4d=0.204/0.163`, `ER4m=0.181/0.127`).
  - `ExR2` (`4` DA in both sexes) innervates `ER` (`408 / 2,226` raw, concentrated in `ER4d/ER2/ER4m`), `EPG` (`168 / 959`), and `PEN_a/b` (`75+81 / 275+247`).
  - **Honest `PEN_a/b` shift caveat:** In the single PB+EB mixed ring frame, `mean(EPG_out − EPG_in)` is `+4.9°/−2.2°` (`v783`) and `+4.7°/−4.7°` (`MC`) (`PEN_b`: `+7.3°/−4.6°` / `+6.1°/−4.3°`, `R=0.995–0.999`) — opposite-signed L/R offset present, but full `±45°` (`±1`-tile) requires separating EB-only `EPG` wedge phase from PB glomerulus phase.
- **10A — Offline Sleep Replay & `γ → α/β` Memory Consolidator:**
  - `dFB` (`FB6A` `6` / `FB6_all` `84/82`, `Glut`) hits `PAM_DAN` (`254/536`), `PPL1_DAN` (`170/316`), `PPL101` (`86/177`), `FB5AB` (`798/1,640`) (`0–1` onto `APL/DPM/MBON11`); `ER5`/`ExR1` hit `EPG` massively (`ER5: 841/3,222`, `ExR1: 1,582/6,272`, `0` onto MB).
  - Closed replay cascade in both sexes: `KC_γ → MBON_γ` (`+89.6k/+208.7k`) → `MBON11 → DAN_α/β` (`−146/−286`) → `DAN_α/β → KC_α/β` (`17.3k/58.7k` raw) → `KC_α/β → MBON_α/β` (`+81.2k/+108.6k`). Direct `MBON11 → KC_α/β = −386/−886`. `DPM → KC_γ/αβ = 3.3k/3.2k` (`v783`) / `15.1k/11.3k` (`MC`) raw; tight `DPM ↔ APL` loop (`+1,738/−1,937` `v783`, `+3,521/−1,595` `MC`).

---

## Verified RTX `task-2369` Results — `G_A3_1` **`PASS`** & `exp_a3_03` Synaptic 3-Route (`FAIL` — Sign Cancellation, 2026-12-27)

### 1. `exp_a3_01_cx_steering_curve_col2_n8.json` (`363.6 s`, `335 MB` VRAM, `n_rep=8`, `col 2`, `140 Hz`)
- **`G_A3_1 = PASS`:** `peak = +56.625 ± 4.37 Hz @ −90°` (shuf `+30.63 ± 5.60 Hz`), trough `−16.875 ± 4.88 Hz @ +90°` (shuf `+40.25 Hz`, **`73.5 Hz` real swing**), **`R² = 0.9810`** (shuf `0.9614`), `amp = 35.10 Hz`, `phase = 173.30°`, **`p = 1.04e-7`** (well below `1e-4`!).

### 2. `exp_a3_03_synaptic_dual_valve.json` (`311.8 s`, `1,108 MB` VRAM, `B=32`, `N=8/arm`, `HCG=320 Hz`, `J=40 Hz`, `LH_Odor2=160 Hz`, `w_low=0.05/w_high=1.95`, `0.0 Hz` direct Poisson on `FC2`)
| Regime | `Rew − Shk` (`d`, `p`) | `Rew − Ortho` (`d`, `p`) | `FC2_ab` (`Shk/Rew`) | `FB4X` (`Shk/Rew`) | `LAL051 / CRE011` (`Shk/Rew`) | `MBON30` (`Shk/Rew`) | `DNa03` | Gate |
|---|---|---|---|---|---|---|---|---|
| `Intact` | `−0.75 Hz` (`−0.22`, `0.6712`) | `+1.62 Hz` (`+0.55`, `0.2948`) | `41.3 / 41.1` | `40.2 / 44.8` | `80.9/77.6` \| `168.6/159.0` | `45.1 / 27.8` | `+0.2` | **`FAIL`** |
| `Route_A_CX_Only` | `+2.88 Hz` (`+0.60`, `0.2536`) | `+0.12 Hz` (`+0.03`, `0.9598`) | `41.6 / 41.1` | `49.0 / 45.7` | `18.3/16.8` \| `108.7/128.6` | `38.2 / 38.1` | `+6.0–9.2` | **`FAIL`** |
| `Route_B_Direct_DNa03_Only` | **`−4.88 Hz` (`−1.15`, `0.0401`)** | `−1.75 Hz` (`−0.63`, `0.2306`) | `43.3 / 43.3` | `54.1 / 52.7` | `19.3/17.4` \| `108.4/122.6` | `38.0 / 38.8` | `+4.5–6.1` | **`FAIL`** |
| `Route_C_Hubs_Only` | **`+4.25 Hz` (`+0.79`, `0.1371`)** | `+2.50 Hz` (`+0.48`, `0.3572`) | `42.9 / 43.2` | `45.0 / 52.4` | `80.6/78.2` \| `165.2/158.8` | `44.0 / 27.5` | `+0.0–0.4` | **`FAIL`** |
| `All_Valves_Ablated` | **`−0.38 Hz` (`−0.06`, `0.9110`)** | `+0.38 Hz` (`+0.07`, `0.8969`) | `43.0 / 43.0` | `54.0 / 53.4` | `17.2/18.1` \| `111.1/122.1` | `39.6 / 37.8` | `+5.5–7.6` | **`FAIL`** |

**Honest Interpretation (Matches Pre-Registered `H_CX0` Null):**
- **Clean zero-leak control:** `All_Valves_Ablated` collapsed to `−0.38 Hz` (`p = 0.9110`).
- **Opposite-sign route cancellation:** `Route_B_Direct_DNa03_Only` pushed **`−4.88 Hz`** (`d = −1.15, p = 0.0401`), while `Route_A_CX_Only` (`+2.88 Hz`) and `Route_C_Hubs_Only` (`+4.25 Hz`, `d = +0.79`) pushed in the **opposite** direction — canceling out to `−0.75 Hz` in `Intact`!
- **`LAL051 + CRE011` act as a massive premotor feedback clamp:** Ablating them freed `DNa03` (`+0.1–0.2 Hz → +6.0–9.2 Hz`) and exploded `MBON12` (`0.1–2.7 Hz → 16.9–28.8 Hz`) and `MBON35` (`0.0 Hz → 5.3–7.8 Hz`), while collapsing `LAL051` (`~80 → ~18 Hz`) and `DNa02_R` (`~12 → <1 Hz`).
- **`FB4O` & `FB5AB` remained `0.0 Hz`** across all 5 regimes (`MBON22 = 0.0–0.9 Hz`, `MBON27 = 0.0 Hz`, `MBON04 = 0.0–0.1 Hz`), confirming Mac 10D's finding that pure `LH_Odor2` under-drives key multimodal/matched-glomerulus valve MBONs.

---

## Verified RTX `exp_a3_04` — **`G_A3_2` & `G_A3_3` `PASS`** (`Asymmetric_Multimodal`, 2026-12-27)

- Saved: `results/arc3/exp_a3_04_multimodal_bilateral_valve.json` (`484.6 s`, `2,110 MB` VRAM, `B=32`, `N=8/arm`, `sens_KCs=3,214`, `HCG=140 Hz`, `J=20 Hz`, `EPG=140 Hz @ −90°`, `w_low=0.05/w_high=1.95`, **`0.0 Hz` direct Poisson on `FC2`**).
- Stimulus: balanced excitatory ALPNs (`DP1m_adPN, DM1_lPN, DC1_adPN, DM4_adPN, DP1l_adPN`, `5L/5R`) + visual-KC VPNs (`aMe12, aMe26, aMe20`, `7L/7R`).

### `Asymmetric_Multimodal` (`180L/40R` odor + `100L/100R` vis)
| Regime | `Frozen` | `Shk` | `Rew` | `Ortho` | `Rew − Shk` (`d`, `p`) | `Rew − Ortho` (`d`, `p`) | `FC2_ab` (`S/R`) | `FB4X / 5AB` (`S/R`) | Gate |
|---|---:|---:|---:|---:|---|---|---|---|---|
| **`Intact`** | `+32.5` | `+33.0` | **`+38.1`** | `+34.4` | **`+5.12 Hz` (`+1.72`, `0.0041`)** | **`+3.75 Hz` (`+1.30`, `0.0215`)** | `19.0 / 19.2` | `15.0/16.2` \| `0.1/0.7` | **`PASS`** |
| `Route_A_CX_Only` | `+42.5` | `+40.2` | `+44.0` | `+42.0` | `+3.75 Hz` (`+0.96`, `0.0744`) | `+2.00 Hz` (`+0.44`, `0.3945`) | `20.1 / 19.8` | `13.8/12.9` \| `1.2/2.1` | `FAIL` |
| `Route_B_Direct_DNa03_Only` | `+42.2` | `+43.9` | `+46.4` | `+40.2` | `+2.50 Hz` (`+0.55`, `0.2914`) | `+6.12 Hz` (`+1.32`, `0.0198`) | `20.4 / 20.3` | `13.9/14.9` \| `0.6/0.6` | `FAIL` |
| `Route_C_Hubs_Only` | `+37.6` | `+34.5` | `+36.8` | `+39.0` | `+2.25 Hz` (`+0.50`, `0.3377`) | `−2.25 Hz` (`−0.65`, `0.2118`) | `20.5 / 20.5` | `16.1/17.4` \| `0.1/0.4` | `FAIL` |
| `All_Valves_Ablated` | `+42.2` | `+43.1` | `+42.9` | `+44.5` | **`−0.25 Hz` (`−0.05`, `0.9294`)** | `−1.62 Hz` (`−0.31`, `0.5499`) | `20.3 / 20.4` | `14.4/13.2` \| `0.3/1.7` | `FAIL` |

### `Symmetric_Multimodal` (`140L/140R` odor + `160L/160R` vis)
| Regime | `Rew − Shk` (`d`, `p`) | `Rew − Ortho` (`d`, `p`) | `FB5AB` (`S/R`) | Gate |
|---|---|---|---|---|
| `Intact` | `+3.00 Hz` (`+0.64`, `0.2209`) | `−0.50 Hz` (`−0.10`, `0.8445`) | `2.0 / 2.8` | `FAIL` |
| `Route_C_Hubs_Only` | `+1.88 Hz` (`+0.53`, `0.3052`) | `+1.12 Hz` (`+0.27`, `0.5939`) | `1.3 / 2.0` | `FAIL` |
| `All_Valves_Ablated` | **`+0.00 Hz` (`+0.00`, `1.0000`)** | `−1.25 Hz` (`−0.23`, `0.6470`) | `1.9 / 2.2` | `FAIL` |

**Producer-Critical Interpretation:**
- **RTX Phase 2 cleared (`G_A3_1` + `G_A3_2` + `G_A3_3` = `PASS`):** All 3 routes (`A`: `+3.75`, `B`: `+2.50`, `C`: `+2.25 Hz`) are **constructive and same-sign** under realistic bilateral multimodal sensory drive, combining sub-additively to **`+5.12 Hz` (`d=+1.72, p=0.0041`)** in `Intact`, and collapsing cleanly to **`−0.25 Hz` (`p=0.929`) / `0.00 Hz` (`p=1.000`)** when all 3 routes are ablated.
- **Honest scope caveat:** No single route clears `p < 0.01` alone (redundant 3-route consensus is required), and the learned shift (`+5.12 Hz`) is a **valence bias riding atop the `+33 Hz` compass turning command** — not a full `±33 Hz` sign reversal. Under purely symmetric sensory input, `Intact` drops to `+3.00 Hz` (`p=0.221`).

---

## Verified Mac Prep Packs 11A + 11B Findings (2026-12-27, msg `#523`)

- Summary saved locally at `results/arc3/mac_job11ab_summary.json` (full JSONs on Mac `~/AgentBridgeDrops/pulsed_gated_host/`).
- **11A — EB-Only Visual Compass Pack (`10B`):**
  - Strictly separated EB-only `EPG` wedge phase (`align_R = 0.9190` `v783`, `0.9665` `MC`) from PB `Delta7` phase (`EPG_pb − D7→EPG = +4.80° / +6.47°`).
  - **Canonical `PEN_a/b` angular-velocity shift RECOVERED** (clean `PEN→EPG(eb) − D7→PEN`):
    - `PEN_a`: `L = +66.08° / R = −60.19°` (`half-diff = 63.13°`, `v783`); `L = +71.09° / R = −55.05°` (`half-diff = 63.07°`, `MC`).
    - `PEN_b`: `L = +66.97° / R = −49.86°` (`half-diff = 58.41°`, `v783`); `L = +69.33° / R = −53.82°` (`half-diff = 61.58°`, `MC`).
  - `ER2+ER4d+ER4m → EPG` plastic candidate riverbed: **`3,066e / 19,316 syn`** (`v783`, PB `CV=0.246`, EB `CV=0.480`) | **`3,587e / 62,121 syn`** (`MC`, PB `CV=0.075`, EB `CV=0.169`). `ExR2` (`4` DA): `v783 L=[44059, 65741], R=[40677, 72473]`.
- **11B — `FB1H` Spatial Vector Writer Pack (`10C`):**
  - Writer DA indices (`v783`): `FB1H L=[85963] R=[15061]`, `FB4M L=[62687, 128459] R=[5561, 60289]`, `FB1C` (`3 DA, 1 5-HT`), `FB5H L=[73203] R=[662]`.
  - `hDeltaB` (`FC2_out`-anchored, `18/18` `v783`, `R=0.9579`; `19/19` `MC`, `R=0.9255`): textbook `180°` half-FB shift vs `PFNv_fb_phys` (`+176.74° / −176.39°`, `R=0.955 / 0.957`).
  - Key pathway totals (`v783 / MC`): `PFNd→hDeltaB = 15,487/20,165`, `hDeltaB→JHCG = 4,454/6,275`, **`JHCG→FC2AB = 839e (12,505 syn) / 755e (12,493 syn)`**. `FB1H` hits ALL targets (`PFNd:94/435, PFNv:116/434, hDeltaB:181/459, JHCG:273/1,350, FC2AB:191/560`); `FB4M` floods `hDeltaB` (`1,242/3,391`) + `PFNd` (`289/977`).

---

## Verified RTX `task-2464` — Moonshots `10B` & `10C` Run 1 (Honest `FAIL`s + Diagnoses, 2026-12-27)

### 1. `exp_m10b_visual_compass_learning.json` (`191.0 s`, `451 MB` VRAM, `3,066` `ER2/4d/4m→EPG` edges, `B=32`, `N=8/arm`)
| Arm | `dW` | Recall `A` (tgt `+90°`) | Recall `B` (tgt `−90°`) | `DN2 (A / B)` |
|---|---:|---|---|---|
| `Frozen` | `0.000` | `+117.5°` (`err=27.5°, R=0.32`) | `+123.2°` (`err=146.8°, R=0.19`) | `+3.1 / +13.0` |
| `Trained_2Landmark` | `0.454` | `−111.9°` (`err=158.1°, R=0.21`) | **`−95.0°` (`err=5.0°, R=0.42`)** | `+11.1 / +15.8` |
| `No_ExR2_Gate` | `0.000` | `+117.1°` (`err=27.1°, R=0.32`) | `+123.8°` (`err=146.2°, R=0.18`) | `+4.9 / +13.5` |
| `Shuffled_EPG_Target` | `0.503` | `+101.5°` (`err=11.5°, R=0.27`) | `+33.3°` (`err=123.3°, R=0.25`) | `+5.9 / +15.4` |
- `Sep |A−B| = 16.9°`, `p_vs_Frozen: A=3.30e-13, B=1.02e-20`, `G_10B = FAIL`.
- **Key Discovery:** `ExR2` gating worked cleanly (`No_ExR2_Gate dW=0.000`), and **one-shot learning on `ER→EPG` nailed `Landmark B` to `5.0°` (`R=0.42, p=1.02e-20`)** — *while overwriting `Landmark A` straight to `−111.9°`!* Root cause: `LmA` and `LmB` share `ER4m` (`35%` of `ER→EPG` synapses), reproducing classic **catastrophic forgetting** when no local gating/non-overlapping `ER` segregation (`ER4d` vs `ER2`, or PE gating) is applied.

### 2. `exp_m10c_fb1h_goal_writer.json` (`114.1 s`, `484 MB` VRAM, `839` `hDelta→FC2AB` edges, `B=32`, `N=8/arm`)
| Arm | `dW` | `FC2` Decoded (Target) | `R` (`Hz`) | `PFL3 L/R` | `DNa02 (L−R)` |
|---|---:|---|---|---|---|
| `Frozen` | `0.000` | `+107.3°` (`+45°`, `err=62.3°`) | `0.05` (`13.5`) | `1.0 / 0.1` | `+14.50 ± 7.21` |
| `Write_Col1` | `0.879` | `−177.1°` (`+45°`, `err=137.9°`) | `0.18` (`14.9`) | `0.6 / 0.1` | `+16.25 ± 3.73` |
| `Write_Col5` | `0.822` | `+128.9°` (`−135°`, `err=96.1°`) | `0.21` (`13.8`) | `0.8 / 0.1` | `+15.38 ± 4.90` |
| `No_FB1H_Ctrl` | `0.287` | `+116.4°` (`+45°`, `err=71.4°`) | `0.08` (`14.1`) | `1.2 / 0.1` | `+15.88 ± 7.88` |
- `Sep |Col1−Col5| = 54.1°`, `ΔDNa02 = +0.88 Hz (d=+0.20, p=0.694)`, `NoFB1H_vs_Frozen p=0.721`, `G_10C = FAIL`.
- **Two confirmed bugs in Run 1 update rule:**
  1. `pre_n * post_c` is **positive when both are silent** (`− × − = +`), driving `Write_Col1` (`+45°`) and `Write_Col5` (`−135°`) toward opposite-hemisphere angles (`−177°` / `+129°`). Fix: pure positive-presynaptic Hebbian `pre_pos * post_c`.
  2. `No_FB1H_Ctrl` leaked `dW = 0.287` via spontaneous CX→`FB1H` spikes (`r_da` unthresholded), and recall `tonic_g = 0.55` kept `FC2AB` at `14 Hz` (starving `PFL3 = 0.6–1.2 / 0.1 Hz`; needs stronger `tonic_g` so `FC2AB ~ 30–40 Hz`).

---

## Verified Mac Pre-Flight Batch 12A + 12B + 12C Findings (2026-12-27, msg `#525`)

- Summary saved locally at `results/arc3/mac_job12abc_summary.json` (full JSONs on Mac `~/AgentBridgeDrops/pulsed_gated_host/`).
- **12A — `MaleCNS v1.0` Full Colab Parity Pack:** Balanced excitatory ALPNs `5L/5R` (`L=[112,189,434,486,622], R=[71,159,390,530,571]`), visual VPNs (`aMe12/26/20`, balanced `6L/6R`), 8-col `hDeltaJ/H/C/G` + merged `hDelta_HCG`, `LAL051/CRE011/FB4O/FB4X/FB5AB/FB4N`, valve MBONs, plus cross-sex `10B` (`TuBu/ER2/4d/4m/ExR2/epg_eb_cols`) and `10C` (`FB1H/hDeltaB/PFNd/FC2A/FC2B`).
- **12B — Offline Sleep Replay `10A` Counts (`v783 / MaleCNS`):** `KC_γ = 2,489/1,556`, `KC_αβ = 1,771/1,810`, `MBON_γ = 38/40`, `MBON_αβ = 22/22`, `MBON11 = 2/2`, `DAN_αβ = 86/87` (`82/83 PAM, 4/4 PPL1`), `FB6A_dFB = 6/6`, `DPM = 2/2`.
- **12C — Pre-Flight NT & Phase Audit (`CLEAR FOR COLAB`):**
  - **NT purity `PASS`:** `100% ACh` on all selected excitatory ALPNs (`10/10` both) & visual VPNs (`15/15` `v783`, `14/14` `MC`); zero GABA/Glut contamination.
  - **`MaleCNS` `hDelta` 8-col alignment:** `hDeltaJ` `8/8` non-empty, `max|d| = 12.65°` (`PASS <15°`); `hDelta_HCG` `8/8` non-empty, `7/8 <15°` (`col 0 = +16.60°`, `col 2 = +8.81°`, `mean|d| = 7.70°`).
  - **`MaleCNS` `DNa02` baseline asymmetry:** `L = +15,289/−7,411/+7,878` vs `R = +15,105/−7,770/+7,335` (`L−R = +543`, **`+7.14%` mild L-bias**; `MBON31` GABA is #4 asymmetric driver `−28 L` vs `−105 R`). `Rew−Shk`/`Rew−Ortho` contrasts absorb this cleanly.

---

## Verified RTX `task-2510` — Moonshots `10B` & `10C` Run 2 (Representation Breakthroughs, 2026-12-27)

### 1. `exp_m10b_visual_compass_run2.json` (`182.9 s`, `451 MB` VRAM, `er4d_vs_er2`, `lmA=280 Hz`, `lmB=160 Hz`, `pre_th=5.0 Hz`)
| Arm | `dW` | Recall `A` (tgt `+90°`) | Recall `B` (tgt `−90°`) | `DN2 (A / B)` |
|---|---:|---|---|---|
| `Frozen` | `0.000` | `+113.3°` (`err=23.3°, R=0.12`) | `+123.2°` (`err=146.8°, R=0.19`) | `+15.6 / +13.0` |
| **`Trained_2Landmark`** | `0.423` | **`+112.1°` (`err=22.1°, R=0.26`)** | **`−97.1°` (`err=7.1°, R=0.43`)** | `+12.1 / +15.0` |
| `No_ExR2_Gate` | `0.000` | `+112.1°` (`err=22.1°, R=0.12`) | `+123.8°` (`err=146.2°, R=0.18`) | `+14.8 / +13.5` |
| `Shuffled_EPG_Target` | `0.467` | `+135.5°` (`err=45.5°, R=0.15`) | `+38.2°` (`err=128.2°, R=0.26`) | `+12.5 / +14.6` |
- `Sep |A−B| = 150.8°`, `p_vs_Frozen: A=0.445, B=1.17e-19`, `p_vs_NoExR2: A=0.946, B=1.77e-15`, `G_10B = FAIL` (formally missed `R_A >= 0.35` and `p_A < 1e-3` because `Frozen` already had a weak `+113.3°` bias at `R=0.12`). **Continual retention fixed:** removing shared `ER4m` eliminated Run 1's catastrophic forgetting completely (`err_A` dropped `158.1° → 22.1°`, `Sep` jumped `16.9° → 150.8°`, `R_A` doubled `0.12 → 0.26`).

### 2. `exp_m10c_fb1h_goal_writer_run2.json` (`96.2 s`, `484 MB` VRAM, `pre_pos*post_c`, global L1, `da_th=50 Hz`, `tonic_g=0.85`)
| Arm | `dW` | `FC2` Decoded (Target) | `R` (`Hz`) | `PFL3 L/R` | `DNa02 (L−R)` |
|---|---:|---|---|---|---|
| `Frozen` | `0.000` | `−132.6°` (`+45°`, `err=177.6°`) | `0.01` (`23.6`) | `1.3 / 0.2` | `+14.25 ± 4.30` |
| **`Write_Col1`** | `0.847` | **`+21.8°` (`+45°`, `err=23.2°`)** | **`0.53`** (`22.4`) | `0.6 / 0.0` | `+17.38 ± 3.74` |
| **`Write_Col5`** | `0.830` | **`−101.4°` (`−135°`, `err=33.6°`)** | **`0.62`** (`21.7`) | `0.4 / 0.4` | `+15.62 ± 6.61` |
| **`No_FB1H_Ctrl`** | **`0.000`** | `−144.3°` (`+45°`, `err=170.7°`) | `0.01` (`23.6`) | `1.4 / 0.1` | `+18.75 ± 3.33` |
- **`Sep |Col1−Col5| = 123.2°`**, **`err_1 = 23.2°`**, **`err_5 = 33.6°`**, **`No_FB1H dW = 0.000`** (all 4 write/memory/gate criteria **PASS**!).
- `ΔDNa02 = +1.75 Hz (d=+0.33, p=0.528)`, `G_10C = FAIL` solely because recall `FC2AB = 21.7–22.4 Hz` left `PFL3` starved at `0.4–0.6 / 0.0–0.4 Hz` (needs higher recall `tonic_g` so `FC2AB ~ 45–55 Hz` to drive `PFL3 → DNa02`).

### 3. `exp_m10c_fb1h_goal_writer_run3.json` (`93.4 s`, `484 MB` VRAM, `tonic_g=2.2`, `EPG=140 Hz @ col 3 (+135°)`)
| Arm | `dW` | `FC2` Decoded (Target) | `R` (`Hz`) | `PFL3 L/R` | `DNa02 (L−R)` |
|---|---:|---|---|---|---|
| `Frozen` | `0.000` | `−107.9°` (`+45°`, `err=152.9°`) | `0.07` (`60.6`) | `2.2 / 2.0` | `+19.12 ± 7.08` |
| **`Write_Col1`** | `0.847` | **`+16.7°` (`+45°`, `err=28.3°`)** | **`0.35`** (`52.9`) | **`2.5 / 0.2`** | **`+12.88 ± 4.58`** |
| **`Write_Col5`** | `0.830` | **`−90.1°` (`−135°`, `err=44.9°`)** | **`0.45`** (`50.5`) | **`1.3 / 2.5`** | **`+23.25 ± 7.83`** |
| **`No_FB1H_Ctrl`** | **`0.000`** | `−109.3°` (`+45°`, `err=154.3°`) | `0.07` (`60.7`) | `2.3 / 1.9` | `+18.50 ± 4.11` |
- **Live downstream `PFL3 → DNa02` readout shift achieved!** **`ΔDNa02 (Col1 − Col5) = −10.38 Hz (d = −1.62, p = 7.71e-3)`**, `No_FB1H_Ctrl dW = 0.000 (p = 0.833 vs Frozen)`, and `PFL3_L/R` cleanly inverted (`2.5/0.2` vs `1.3/2.5`).
- Formally `G_10C = FAIL` strictly against the pre-registered thresholds (`p < 1e-3` vs `7.71e-3`, `err_5 <= 35°` vs `44.9°`, `Sep >= 120°` vs `106.8°`). Note `Write_Col1` and `Write_Col5` straddle `Frozen` (`+12.88` vs `+19.12` vs `+23.25 Hz`) in exact opposite directions!

---

## Verified Mac Colab Final Prep 13A + 13B Findings (2026-12-27, msg `#527`)

- Summary saved locally at `results/arc3/mac_job13ab_summary.json` (full JSONs on Mac `~/AgentBridgeDrops/pulsed_gated_host/`).
- **13A — Optimal Conserved 2-Plume Split (`100% ACh`, zero `_vPN`):**
  - **`Odor_A` (`['D','VM4','VA6','VL2a','DL4']`):** `14` PNs (`7L/7R`) both sexes; `n_KC = 1,443` (`v783`) / `1,122` (`MaleCNS r2_floor5`).
  - **`Odor_B` (`['VM3','DC4','DA4m','DM4','VM1']`):** `14` PNs (`7L/7R` `v783`), `12` PNs (`6L/6R` `MC`); `n_KC = 1,582` / `1,149`.
  - **Jaccard `J`:** `v783 ge1 = 0.1292` (`ge3 = 0.1110`), `MaleCNS ge1 = 0.1292`, **`MaleCNS r2_floor5 = 0.1193`** (crushes `<= 0.25` by ~2×!).
  - Both odors strongly drive `MBON22/30/12/35/04`, `LH_all`, `LAL`, and `CRE011` bilaterally. (`Odor_B` hits `LHPV10b1` directly `80L/123R`, `Odor_A` hits `1L/0R`.)
- **13B — `MaleCNS r2_floor5` 3-Riverbed Sign & Parity Audit (`100% PURE`):**
  - **`KC → MBON`:** `33,496 / 33,496` pos (`100%`, `+402,850` syn; `PAM 18,725`, `PPL1 14,099`; `APL L=[904], R=[502]`).
  - **`ER2+ER4d+ER4m → EPG`:** `3,501 / 3,501` neg (`100%`, `−61,834` syn).
  - **`hDelta_ab → FC2AB`:** `549 / 549` pos (`100%`, `+12,017` syn; 8-col sizes `[6,12,7,5,10,5,8,14]`).
  - `FB1H` (`2 DA`) spontaneous balance: `MaleCNS r2_floor5` `exc=+4,957 / inh=−3,485 / net=+1,472 (E/I=1.422)`; `v783 ge3` `exc=+4,131 / inh=−2,445 / net=+1,686 (E/I=1.690)`.

---

## Verified Local RTX Phase 3 Suite (`task-2638` + `task-2653`, 2026-12-27)

Executed locally on **RTX 5070 Ti (11.9 GB VRAM)** via `experiments/arc3/run_phase3_rtx.py` (`53.1 min` total, `<535 MB` peak VRAM, zero downloads, zero Colab credits, `@torch.no_grad()` everywhere, `steer_mbon=0.0` in Suite B, `0.0 Hz` direct `FC2` Poisson in A2 & B).

**Pre-launch bug catches & 1-line runtime fix:**
1. `MaleCNS` `EPG` column mapping: `_derive_epg_pfl3_cols_malecns` dumped `8` unassigned EPGs into col 0 and left `PFL3_R` empty in cols 2 & 7; replaced with verified Mac 12A `epg_eb_cols` rotated `+4 mod 8` (`46/46` real EPGs, `[6,6,5,7,4,7,5,6]`, aligned to `fc2ab_mc_cols`). Verified `hDeltaJ`, `hDeltaH/C/G`, and `PFL3_L→DNa02_R=380 / PFL3_R→DNa02_L=356`.
2. Suite B fixed-North-wall bug: drove `hDelta_HCG/hDeltaJ` co-aligned with `EPG(θ)` (`0°` offset) instead of a fixed `90°` wall angle; added Clone-0/Clone-1 counterbalancing and clean `us_on=False` Choice Tests + `MBON` Probes.
3. PyTorch `clamp(min=0.0, max=self._w_max)` mixed float/Tensor `TypeError` in `MBKeyedPlasticity.update()` fixed to `torch.minimum((...).clamp(min=0.0), self._w_max)` in both `run_phase3_rtx.py` and `scripts/build_arc3_colab_notebook.py`.

### 1. Suite A — `MaleCNS v1.0 r2_floor5` (`results/arc3/phase3_rtx/suite_a_malecns_arc3a_replication.json`, `542.5 s`, `429.8 MB` VRAM)
- **A1 Compass (`G_A3_1` Male, `col 2`, `140 Hz`, `n_rep=8`):**
  - `peak = −16.38 ± 3.11 Hz @ −90°` (shuf `+6.25 Hz`), `+14.12 Hz @ +45°` (`30.5 Hz` swing), **`R² = 0.943`** (shuf `0.605`), `amp = 15.89 Hz`, `phase = +12.4°`, **`p = 3.26e-9` (`d = −6.66`)**.
  - **Formal verdict: `FAIL`** (missed `|peak| >= 20.0 Hz` by `3.6 Hz` due to `min_weight=5.0` keeping `6.09M` edges vs `15.05M` in `v783`; polarity is inverted relative to `v783`'s `+56.63 Hz @ −90°`).
- **A2 Multimodal Bilateral 3-Route Valve (`G_A3_5` Male, `B=32`, `N=8/arm`, `0.0 Hz` direct `FC2`):**

| Regime | `Rew − Shk` (`d`, `p`) | `Rew − Ortho` (`d`, `p`) | `FC2_ab` (`S/R`) | Gate |
|---|---|---|---|---|
| **`Intact`** | **`+11.62 Hz` (`+3.46`, `1.82e-5`)** | **`+6.25 Hz` (`+1.69`, `0.0047`)** | `13.1 / 12.9` | **`PASS`** |
| `Route_A_CX_Only` | **`+10.88 Hz` (`+2.11`, `0.0019`)** | `+9.00 Hz` (`+1.82`, `0.0060`) | `12.8 / 12.9` | **`PASS`** |
| `Route_B_Direct_DNa03_Only` | **`+10.25 Hz` (`+2.23`, `0.00099`)** | `+9.25 Hz` (`+1.89`, `0.0025`) | `13.0 / 12.9` | **`PASS`** |
| `Route_C_Hubs_Only` | **`+13.62 Hz` (`+4.79`, `2.20e-7`)** | `+4.00 Hz` (`+1.39`, `0.0150`) | `13.3 / 12.9` | **`PASS`** |
| **`All_Valves_Ablated`** | **`+6.75 Hz` (`+2.27`, `4.59e-4`)** | `+4.75 Hz` (`+1.63`, `0.0058`) | `13.1 / 12.8` | **`PASS` (leak!)** |

- **Critical finding:** `MaleCNS` produces a **2.3× stronger** intact valve contrast than `v783` (`+11.62` vs `+5.12 Hz`), and ablating Routes A+B+C cuts it by **42%** (`+11.62 → +6.75 Hz`), **but unlike `v783` (`−0.25 Hz, p=0.929`), an unablated 4th bypass pathway carries `+6.75 Hz` in `MaleCNS`.**

### 2. Suite B — `FlyWire v783` Pure Zero-Bridge 2D Arena (`results/arc3/phase3_rtx/suite_b_v783_zero_bridge_arena.json`, `2,128.7 s`, `534.9 MB` VRAM, `B=32`, `N=8/arm`)
- `bias_oA = +14.30 Hz`, `bias_oB = +18.59 Hz` (measured with co-aligned `EPG(0)+hDelta(0)` at `110L/110R + vis100`).

| Arm (`N=8`, `steer_mbon=0.0`) | `PI_Test1` (US OFF) | `PI_Test2` (US OFF) | `PI_F1` | `PI_F2` | `MBON_Acq` (`CS− − CS+`*) | `MBON_Rev` (`CS− − CS+`*) |
|---|---:|---:|---:|---:|---:|---:|
| `frozen` | `+0.000` | `+0.047` | `+0.226` | `+0.453` | `−0.005` | `−0.004` |
| `keyed_bidir_nogate` | `+0.140` | `+0.375` | `+0.375` | `−0.054` | `−0.036` | `−0.038` |
| `keyed_valence_pe` | `+0.260` | `+0.248` | `+0.258` | `−0.040` | `−0.076` | `−0.078` |
| `keyed_local_mbon_pe` | `−0.471` | `−0.238` | `+0.120` | `+0.096` | `−0.062` | `−0.051` |

- **Welch (`keyed_local_mbon_pe` vs `frozen`):** `T1 ΔPI = −0.471 (d=−0.55, p=0.291)`, `T2 ΔPI = −0.284 (d=−0.36, p=0.487)`, `MBON_Acq Δ = −0.057 (d=−1.17, p=0.035)`, `MBON_Rev Δ = −0.047 (d=−0.98, p=0.078)`. **`G_A3_4 = FAIL`.**
- **\*Sign note:** `MBKeyedPlasticity` matches `exp_a3_04`'s `Real_Reward` direction (`PAM_dom` down, `PPL1_dom` up), so `score(CS+) > score(CS−)` (`(r_ppl1 − r_pam)/(r_ppl1 + r_pam + 1)`). Thus `MBON_Acq = −0.062/−0.076` and `MBON_Rev = −0.051/−0.078` confirm **real, sign-reversing acquisition and reversal plasticity** in all 3 plastic arms — just with weak magnitude (`6 s` sparse foraging) and **extreme binary `±1.0` single-plume capture variance (`sd=0.72–0.93`)** at `N=8/arm`.

### 3. Suite C — Cross-Sex Moonshots `10B` & `10C` (`results/arc3/phase3_rtx/suite_c_cross_sex_moonshots_10b_10c.json`, `506.1 s`, `491.7 MB` VRAM)

| Experiment | Species | Edges | `dW` (`No-Gate`) | Target 1 Result | Target 2 Result | `Sep` | Gate / Key Stat |
|---|---|---:|---|---|---|---|---|
| **`10B`** (`0°` vs `−180°`) | `FlyWire v783` | `3,066` | `0.441` (`0.000`) | `+12.9°` (`err=12.9°, R=0.21, p=1.01e-19`) | **`+146.8°`** (`err=33.2°, R=0.51, p=3.70e-10`) | `133.8°` | **`FAIL`** (`err_B +3.2°`) |
| **`10B`** (`0°` vs `−180°`) | **`MaleCNS v1.0`** | `3,501` | `0.572` (`0.000`) | `−21.0°` (`err=21.0°, R=0.77, p=1.05e-3`) | **`+146.3°`** (`err=33.7°, R=0.85, p=9.65e-24`) | **`167.3°`** | **`FAIL`** (`err_B +3.7°`, `p_A=1.05e-3`) |
| **`10C`** (`+45°` vs `−135°`) | `FlyWire v783` | `839` | `0.85/0.83` (`0.000`) | `+16.7°` (`err=28.3°, R=0.35`) | `−90.1°` (`err=44.9°, R=0.45`) | `106.8°` | **`FAIL`** (`ΔDNa02=−10.12 Hz, d=−1.57, p=0.0091`) |
| **`10C`** (`+45°` vs `−135°`) | **`MaleCNS v1.0`** | `549` | `0.43/0.52` (`0.000`) | `+91.3°` (`err=46.3°, R=0.24`) | **`−134.5°` (`err=0.5°!`, `R=0.35`)** | **`134.2°`** | **`FAIL`** (`ΔDNa02=+0.88 Hz, p=0.797`) |

- **Headline cross-sex finding (`10B`):** Two independent connectomes from different sexes and labs converged on Landmark B to within **`0.5°` (`+146.8°` `v783` vs `+146.3°` `MaleCNS`)** with **`No_ExR2_Gate dW = 0.000`** in both, and `MaleCNS` showed **`3.7×` sharper `R` (`0.77/0.85` vs `0.21/0.51`)**.
- **Headline cross-sex finding (`10C`):** `FB1H` gating was leak-free (`No_FB1H dW = 0.000`) in both sexes. `v783` cleanly replicated Run 3's downstream `DNa02` flip (`−10.12 Hz, p=0.0091`); `MaleCNS` separated both written vectors (`Sep = 134.2°`, `Col5 err = 0.5°`), but `FC2` ran at only `~26 Hz` (vs `52 Hz` in `v783`), too low to flip `PFL3 → DNa02` (`+0.88 Hz`).

---

## Verified Follow-Up Battery — `exp_a3_05`, Mac Jobs `14A–14D`, `exp_a3_06` & `exp_a3_07` (2026-12-27)

### 1. `exp_a3_05_malecns_bypass_lesion.json` (`216.3 s`, `MaleCNS r2_floor5`, `B=32`, Surgical Bypass Closure)
| Lesion Regime | `Rew − Shk` | `d` | `p` | `Rew − Ortho` | Verdict |
|---|---:|---:|---:|---:|---|
| `Intact` (Suite A2) | `+11.62 Hz` | `+3.46` | `1.82e-5` | `+6.25 Hz` | Full valve |
| `LAL171_172_Only_Lesion` (`4n` alone) | `+14.38 Hz` | `+3.17` | `1.85e-5` | `+7.38 Hz` | Not the driver (mild damper) |
| `All_Valves_Ablated` (`A + B + C`, Suite A2) | `+6.75 Hz` | `+2.27` | `4.59e-4` | `+4.75 Hz` | 42% drop (still leaks) |
| `ABC + Direct MBON→DNa02` (`6` edges) | `+4.12 Hz` | `+1.02` | `0.0604` | `+5.38 Hz` | **65% drop — `ZERO_LEAK`** |
| `ABC + DNa02 + LAL171/172` | `+3.50 Hz` | `+0.98` | `0.0750` | `+4.00 Hz` | **70% drop — `ZERO_LEAK`** |
| **`ABC + DNa02 + LAL171/172 + CXBypass` (`FB4P/4Q`, `FB4P_b`, `CB.FB5F1`, `9n`)** | **`−3.12 Hz`** | `−0.60` | **`0.254`** | `−1.88 Hz` | **100% collapsed — `ZERO_LEAK`** |

### 2. Mac Jobs `14A–14D` (`#529`, CPU-only cross-sex audits — 100% confirmed!)
- **14A (Bypass Homologs):** Not a `min_weight=5` edge-floor artifact (`ge1` vs `r2_floor5`: direct `MBON→DNa02 L−R = +78 vs +77`). Mixed naming mismatch + real `MaleCNS` EM-density/individual asymmetry: `CB.FB5F1 = FB5A` (`GABA`, `4n` both; 2-hop onto `FC2` `4.3×`), `FB4P/FB4Q/FB4P_b` (`Glut`, `15n/16n`; 2-hop onto `PFL3` `8.1×`), direct `MBON31 (GABA)→DNa02` **`12.8×`** stronger `L−R` asymmetry (`+24.64` vs `+1.93 ws`).
- **14B (`10B +146°` Convergence):** `MaleCNS` `+4` rotation analytically predicted `+151.6°/+150.0°` (unrotated `shift=0` → `−168.5°`, `err=11.5°`). In `v783`, `EPG` self-excitation/cell-count asymmetry around `col 3 (+135°)` vs `col 5 (−135°)` pulls `col 4` toward `+155.5°–163.8°`.
- **14C (`10C` `MaleCNS` Gain & `Col1` Offset):** `hDelta_ab→FC2AB` (`85.45 vs 74.60 ws`), `FC2AB→PFL3` (`3.6×`), and `PFL3→DNa02` (`1.7×`) are all *stronger* in `MaleCNS`. **`FC2AB` whole-brain net inhibition is `7.5×` deeper (`−88.77` vs `−11.78 ws/cell`)**, and `Col 1` is the deepest sink (`−332.5/cell`) while `Col 5` is the shallowest (`−234.0/cell`). Recommended `MaleCNS tonic_g = 3.8`.
- **14D (`A1` Polarity Flip):** **`v783` and `MaleCNS` have identical chirality (`DNa02 L/R` NOT swapped).** Unrotated `epg_eb_cols (shift=0)` aligns `0°` (`PFL3_L FC2−EPG = −85.65°`, `PFL3_R = +70.58°`, `PFL2 = +174.88°`, peak `−90°`). Fixed (`shift=0`) in `run_phase3_rtx.py`, `build_arc3_colab_notebook.py`, and regenerated `notebooks/Arc3_Phase3_Colab_Suite.ipynb`.

### 3. `exp_a3_06_zero_bridge_arena_powered.json` (`3,360.8 s`, `888.2 MB` VRAM, `FlyWire v783`, `B=64`, `N=16/arm`, `steer_mbon=0.0`)
- Balanced Tully-Quinn conditioning (`3 s Odor_A + 3 s Odor_B`, counterbalanced Clone-0/Clone-1) → `500 ms` `MBON` probes → `10 s` clean `us_on=False` free-choice tests (`bias_oA=+14.53 Hz, bias_oB=+19.38 Hz`).

| Arm (`N=16`) | `PI_dwell 1 / 2` | `PI_dist 1 / 2` | `FE 1 / 2` | `MBON Acq / Rev` (`CS+ − CS−`, `p` vs frozen) |
|---|---|---|---|---|
| `frozen` | `−0.028 / +0.045` | `−0.031 / +0.037` | `−0.25 / +0.25` | `+0.003 / −0.004` |
| `keyed_bidir_nogate` | `−0.234 / +0.100` | `−0.102 / −0.009` | `−0.19 / +0.38` | **`+0.121 / +0.120`** (`2.49e-9 / 8.23e-10`) |
| `keyed_valence_pe` | `−0.127 / +0.135` | `−0.040 / +0.036` | `−0.31 / +0.38` | **`+0.119 / +0.129`** (`6.48e-9 / 2.23e-10`) |
| `keyed_local_mbon_pe` | `+0.028 / −0.034` | `+0.060 / −0.034` | `−0.06 / +0.31` | **`+0.097 / +0.092`** (`6.16e-7 / 1.31e-7`) |

- **`G_A3_4_dwell = FAIL` / `G_A3_4_dist = FAIL`:** `keyed_local_mbon_pe` vs `frozen`: `dw1=+0.056 (p=0.851)`, `dw2=−0.079 (p=0.795)`, `ds1=+0.091 (p=0.377)`, `ds2=−0.072 (p=0.507)`. Clean negative result: **physiological `MBON` learning & reversal succeeded unambiguously (`p = 6.2e-7..2.2e-10`)**, yet the resulting ~`1–2 Hz` valence bias across a `±10 mm` antenna gap in overlapping plumes remained swamped by intrinsic `+14.5/+19.4 Hz` `DNa02` asymmetry and looping.

### 4. `exp_a3_07_malecns_unrot_verify.json` (`491.8 s`, `470.2 MB` VRAM, `MaleCNS r2_floor5`, `shift=0` unrotated)
- **`A1 MC unrot` (`14D` confirmed!):** **`peak = +15.25 Hz @ −90°`**, **`R² = 0.975`** (shuf `0.948`), **`phase = −170.8°`** (matching `v783`'s `173.3°` polarity!), **`p = 1.81e-6`** (`d = +5.34`). Formal `FAIL` strictly on `|peak| >= 20 Hz` (`4.75 Hz` short).
- **`10B MC unrot` (`14B` confirmed!):** `A = −33.9° (err=33.9°, R=0.78, p=1.18e-2)`, **`B = +166.0° (err=14.0°!, R=0.81, p=4.49e-5)`**, **`Sep = 160.1°`**, **`No_ExR2 dW = 0.000`**. Formal `FAIL` (`err_A +3.9°`, `p_A`).
- **`10C MC_tg38` (`14C` confirmed — live male steering flip!):** **`ΔDNa02 = −14.88 Hz (d = −1.74, p = 3.86e-3)`** (even stronger than `v783`'s `−10.12 Hz, p = 0.0091`, exact same sign!), `Col1 = +113.3° (R=0.24)`, `Col5 = −166.2° (R=0.29)`, `Sep = 80.5°`, **`No_FB1H dW = 0.000`**. Formal `FAIL` on `err`/`Sep`/`p < 1e-3`, confirming **live `FB1H`-gated goal-vector → `DNa02` steering flip in both sexes.**

---

## Verified Endogenous `FB1H` Goal-Memory Series — `exp_a3_08..12` & Mac Jobs `15A–17B` (2026-12-27)

### 1. Mac Jobs `15A–17B` (`#531`, `#533`, `#535` — Pure CPU Connectomics Audits)
- **15A (Conserved Wind → `PFNd/PFNv` Drivers):** `IbSpsP_L/R` (`100% ACh`, `100%` ipsi, `30n` `v783` / `31n` `MaleCNS`, covers all 8 PB columns of `PFNd`/`PFNv`) + `SpsP_L/R` (`100% Glut`, `100%` ipsi, strongest `JO-C/E` airflow link) + `LNO2/LNO1` (contra).
- **15B (Signed `MBON / Sugar → FB-DAN`):** Static wiring showed `MBON_PAM` (`MBON04 Glut`) inhibits `FB1H` (`−130` 1h, `−103k` 2h) and `MBON_PPL1` excites `FB1H` (`+36` 1h, `+122k` 2h), ranking `FB1H` #1 across both sexes.
- **16A (`PFNd/v → hDeltaB` 4-Quadrant Basis):** `PFNv_L/R → hDeltaB` is pure `±135°` (`−134.8°/+139.4°` `v783`, `−133.1°/+131.1°` `MC`, `R=0.95–0.96`); `PFNd_L/R → hDelta_ab` is `±45°` (`R=0.92–0.98`), while `PFNd → hDeltaB` is bimodal (`<90°` axonal vs `≥90°` dendritic). Scalar `(IbSpsP_L, IbSpsP_R)` alone rotates `PFNv → hDeltaB` from `~−148°` to `~+147°` (`R=0.85–0.97`).
- **16B (`MaleCNS` Sugar/Bitter GRNs, `0` overlap, `100% ACh`, split via `rootSide`):** `sugar_pure_LB3c_ach` (`23n`), `sugar_LB3bc_ach` (`34n`: `MN9 +59.4M, PAM +3.42M, FB1H +323k`), `bitter_LB1ad_ach` (`35n`: `MN9 −133.5M, PAM −18.3M, PPL1 +87.7M, FB1H −2.26M`).
- **17A (`Col 1` vs `Col 5` `FB1H/FB4M` Asymmetry):** `FB4M` has a conserved `Col 5 > Col 1` bias (`+114k` `v783` / `+42k` `MC`); `FB1H` is lowest-CV in `MaleCNS` (`2h CV=0.183`) and picks up a `+44.5k` 2-hop `Col 5 > Col 1` bump in `v783` — solved cleanly by heading-referenced baseline delta (`r_da_fast − r_da_base`).
- **17B (Arc 3B `10A` Sleep Replay Index Pack):** Verified `v783` & `MaleCNS r2_floor5` lists for `FB6A_dFB (6)`, `ER5 (21)`, `ExR1 (4: 2GABA+2ACh v783 / 4ACh MC)`, `MBON11 (2 GABA)`, `DPM (2, annotated dopamine → muted in MC W5)`, `KC_γ (2,489/1,556)`, `KC_αβ (1,771/1,810)`, `MBON_γ (38/40)`, `MBON_αβ (22/22)`, `DAN_αβ (86/87)`.

### 2. Endogenous `FB1H` Discovery & Push-Pull Calibration (`exp_a3_08..11`, ZERO Direct Poisson on `FB1H`/`FC2AB`)
- **`exp_a3_08_mbon_fb1h_probe.json` (`123.4 s`, `v783` + `MC`):** Discovered live `v783` `FB1H` polarity: `OdorA_Only = 43.5 ± 2.0 Hz`, **`OdorA_Sugar_Frozen = 0.1 ± 0.2 Hz` / `RewW = 1.6 ± 0.8 Hz` (`p = 1.21e-12` pause!)**, **`OdorA_Bitter_ShkW = 65.1 ± 1.3 Hz` (`RewW − ShkW = −63.50 Hz, p = 8.12e-19`!)**. `MaleCNS` `FB-DAN`s stayed `0.0 Hz`.
- **`exp_a3_09_natural_fb1h_write_and_steer.json` (`188.7 s`, `v783`, `IbSpsP 120 Hz`):** Refuted Mac `15B`'s linear pure-recall prediction in live LIF: without taste GRNs, `Frozen = 62.6 ± 1.6`, `RewW_NoUS = 62.4 ± 2.4` (`p=0.857`), `ShkW_NoUS = 68.1 ± 1.8 Hz` (`p=1.17e-4`). Confirmed `IbSpsP + PFNd + hDeltaB` writes a tight `+14°..+23°` (`R=0.36–0.44`) vector via endogenous `FB1H`.
- **`exp_a3_10_sugar_pause_fb1h_write.json` (`306.2 s`, `v783`):** Confirmed Sugar-pause / Bitter-burst survives live `IbSpsP 120 Hz`: `OdorA_Only = 63.4`, **`Sugar_Col1 = 3.9` (`p=2.16e-20`)**, `Sugar_Col5 = 29.9` (`p=1.13e-11`), **`Bitter_Col1 = 88.0 Hz` (`p=1.16e-11`, `SugC1 − BitC1 = −84.1 Hz, p=4.20e-18`)**. Endogenous pause/burst write produced **`Bitter_Col1 − Sugar_Col1 = +25.00 Hz (p = 1.62e-4)`** (`FC2 +0.3°` vs `−138.2°`), exposing a startup `r_da=0` leak (`OdorA_Only dW=0.364`) and `30 Hz` pause-cap bottleneck at `Col 5`.
- **`exp_a3_11_fb1h_pause_burst_clean_cross_sex.json` (`340.0 s`, `510.8 MB`, `v783` + `MC`):** Fixed `r_da.fill_(fb_base)` + `200 ms` warmup + un-capped `pause_th = 51.6 Hz`. On `v783`: `OdorA_Only` pause leak fell to `dgR = 0.00017` (`dW = 0.156` from minor `dgP = 0.011` `100 ms` jitter), `Sep(SugC1−SugC5)` rose `71.2° → 93.0°`, **`Bitter_Col1 − Sugar_Col1 = +28.12 Hz (d = +3.73, p = 1.04e-5)`** (`+15.00` vs `+43.12 Hz`, `PFL3 2.6/0.5` vs `1.7/7.8`). On `MaleCNS` (even with `15A` `IbSpsP` + `16B` `34+35` Sugar/Bitter GRNs), `FB1H/FB4M/FB5H` remained `0.0 Hz` (`FC2AB = 0.2–1.5 Hz`) — honest cross-sex limitation logged verbatim.

### 3. `exp_a3_12_goal_memory_2d_arena.json` (`2,253.5 s` [incl. ~8.5 min host sleep], `477.0 MB` VRAM, `FlyWire v783`, `B=32`, `N=8/arm`, `steer_mbon=0.0`, `direct_fc2=0.0`, `direct_fb1h=0.0`)
- Heading-adaptive endogenous `FB1H` contact bouts (`300 ms` pre-landing baseline `r_da_base` + `1,000 ms` landing, `±15 Hz` deadzone, `NE +45° / Col 1` vs `SW −135° / Col 5`, counterbalanced Clone-0/Clone-1) → **`10 s` clean zero-odor/zero-taste/zero-bridge homing tests** (`bias_cx = +20.36 Hz`, `tonic_g = 2.2`, continuous overwrite from Stage 1 into Stage 2).

| Arm (`N=8`, ZERO BRIDGE) | `dW S1 / S2` | **`HCos 1 / 2`** | **`PI_dist 1 / 2`** | **`PI_dwell 1 / 2`** | **`FC2 cos 1 / 2`** (`R1/R2`) |
|---|---:|---:|---:|---:|---:|
| `Frozen` | `0.000 / 0.000` | `+0.125 / −0.149` | `+0.096 / −0.138` | `−0.125 / −0.250` | `+0.005 / −0.001` (`0.07/0.07`) |
| `Odor_Only_NoTaste` | `0.061 / 0.150` | `−0.007 / −0.049` | `+0.051 / −0.079` | `+0.250 / −0.125` | `−0.211 / +0.018` (`0.11/0.17`) |
| **`FB1H_GoalWriter_Intact`** | `0.889 / 1.182` | **`+0.718 / +0.148`** | **`+0.379 / +0.046`** | **`+0.750 / +0.000`** | **`+0.959 / +0.606`** (`0.44/0.24`) |
| `Shuffled_FC2_Cols` | `0.902 / 0.888` | `−0.532 / −0.539` | `−0.253 / −0.321` | `−0.375 / −0.625` | `−0.583 / −0.431` |

- **Stage 1 Acquisition (`Test 1`) — ZERO-BRIDGE HOMING CLOSED:**
  - Every single `Intact` fly (`8/8`) wrote `FC2` to **`+0.806..+0.999` (`mean = +0.959`, `R=0.44`)**; `7/8` steered at `HCos = +0.73..+0.97` (`6/8` entered only the rewarded core, `0/8` entered the punished core: **`PI_dwell = +0.750`**).
  - Welch (`Intact`): `vs Frozen` `HCos1 = +0.593 (p = 3.39e-3)`, `PI_dist1 = +0.283 (p = 0.0245)`; `vs Odor_Only_NoTaste` `HCos1 = +0.724 (p = 1.40e-3)`, `PI_dist1 = +0.327 (p = 0.0229)`; **`vs Shuffled_FC2_Cols` `HCos1 = +1.250 (p = 7.30e-7)`, `PI_dist1 = +0.632 (p = 5.77e-5)`**.
- **Stage 2 Reversal (`Test 2`, continuous `1 s` overwrite) — Partial Reversal (`G_A3_4_GoalMemory` formal `FAIL` on Stage 2 `p`):**
  - `7/8` `Intact` flies flipped their `FC2` vector `180°` to the new reward side (`fc2_cos2 = +0.606`, `R2` dropped `0.44 → 0.24` against saturated Stage-1 weights `lo=0.05x/hi=3.0x`), and `5/8` steered toward the new reward (`HCos2 = +0.148` vs `−0.149 / −0.049 / −0.539`, `vs Shuffled p = 0.0364`, `vs Frozen p = 0.260`). Needs a longer Stage-2 overwrite (`2 s` or higher decay) to clear `p < 0.01` on reversal as well.
- **`Odor_Only_NoTaste`:** `dW_S1 = 0.061`, `dW_S2 = 0.150` (`dgR = 0.000..0.003`), zero behavioral steering (`HCos1 = −0.007, HCos2 = −0.049`).
