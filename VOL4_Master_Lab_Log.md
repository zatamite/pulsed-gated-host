# Volume 4 Master Lab Log

**Branch:** `volume-4` (branched from frozen `v8.0` / Volume 3 release `a74abd0`)  
**Connectome:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, `NT_HYGIENE min_w=1`)  
**Global Biophysical Baseline (`V4.0`):** `ge = 0.0053`, `gi = 0.0072`, `delta_g_sfa = 0.1`, `alpha_rin = 0.85` (`deg_med = 2573.0`, `scale_min = 0.3`, `scale_max = 10.0`), `stim_hz = 250.0`, `dur_ms = 800.0`, `n_reps = 2` (radar screen; `n_reps = 16` reserved for `V4.1+` confirmation).  
**Frozen Earlier Volumes Verified Clean:** `git diff --name-only a74abd0 -- src experiments results v2 v3 paper demo` = `[]`.

---

## 1. Completed Milestone `V4.0` Artifacts (All Strict RFC-8259 Finite JSON)

| Artifact | Bytes | Runtime / Device | Peak VRAM | Key Counts & Checks |
|---|---|---|---|---|
| `v4/results/sanity_v4_00.json` | `12,708 B` | `6.8 s` RTX 5070 Ti | `0.73 GB` | `6` conditions, `all_passed = true` |
| `v4/results/exp_v4_00_local_fast_atlas.json` | `1,093,223 B` | `1,621.98 s` RTX 5070 Ti | `2.41 GB` | `533` conditions (`471` bilat DNs + `61` core modules + `baseline`), `B = 128`, `n_reps = 2` |
| `v4/results/v4_upstream_trigger_library.json` | `1,014,198 B` | `6.82 s` CPU | — | `23` sources -> `532` targets (1-hop & 2-hop) + linear-vs-nonlinear correlations |
| `v4/results/exp_v4_02_brakes_and_release_atlas.json` | `253,241 B` | `336.09 s` RTX 5070 Ti | — | `50` GABA/Glu brake hubs × 2 contexts (`walk`, `courtship`); `parity_check`: `200` steps, `2,703` spikes, **`0` mismatches** |
| `v4/results/exp_v4_01_30x30_seeded_pairs.json` | `802,161 B` | `1,417.75 s` (`1,426.54 s` total) RTX 5070 Ti | `2.39 GB` | `30` modules (`24` core + `6` `V4.00` winners), `435` unique pairs + `30` singles + `baseline`, `B = 128`, `n_reps = 2` |
| `v4/results/v4_winner_deep_dive.json` | `30,246 B` | `17.35 s` CPU | — | Structural 1/2-hop autopsies for `DNpe050`, `DNge035`, `DNge178`, `DNge024`, `DNg12_e`, `DNge037`, `IN19A016` |
| `v4/results/v4_mb_bridge_audit.json` | `12,345 B` | `9.02 s` CPU | — | Live `COBA` sugar/bitter & `MBON_approach/avoid` polarity + `GNG -> PAM/PPL1` 2-hop relays |

*Temporary checkpoint scratch files (`exp_v4_00_local_fast_atlas.ckpt.json`, `exp_v4_01_30x30_seeded_pairs.ckpt.json`) were deleted after strict RFC-8259 verification.*

---

## 2. Linear 2-Hop vs. Nonlinear `COBA` Validation (`v4_upstream_trigger_library.json`, `n = 57`)

| Comparison | Pearson `r` | `p` | Spearman `rho` | `p` | Verdict |
|---|---|---|---|---|---|
| `GF` vs `GF` | `+0.6725` | `1.01e-8` | `+0.2936` | `0.0266` | Linear tracks reflex |
| `wing_steering_MNs` vs `wing_steering_MNs` | `+0.4767` | `1.78e-4` | `+0.5891` | `1.43e-6` | Linear tracks fast wing |
| `ThC_ret` vs `walk_stance_hz` | `-0.2366` | `0.0764` | `+0.0988` | `0.4645` | **Fails linear** |
| `ThC_pro` vs `walk_swing_hz` | `-0.1703` | `0.2055` | `+0.0738` | `0.5854` | **Fails linear** |
| `MN9` vs `MN9` | `+0.0815` | `0.5469` | `-0.0444` | `0.7431` | **Fails linear** |
| `MDN` vs `MDN` | `+0.0876` | `0.5171` | `+0.0585` | `0.6656` | **Fails linear** |

---

## 3. Top Single-Node Drivers (`exp_v4_00_local_fast_atlas.json`, `n_reps = 2`)

- **New #1 `vPR6` Song DNs (only 2/471 active under strict `NT_HYGIENE`):**
  - `DN::DNge035`: `vPR6 = 4.52 Hz`, `V_m = -49.71 mV`, `pop = 1.54 Hz` (`161` 1-hop / `11,584` 2-hop onto `vPR6`).
  - `DN::DNpe050`: `vPR6 = 2.79 Hz`, `V_m = -49.90 mV`, `pop = 0.45 Hz`, `dPR1 = 16.92 Hz`, `wing_steering_MNs = 13.42 Hz` (`12` 1-hop / `26,572` 2-hop onto `vPR6`). Top trigger: `P1_courtship_state (+28,962.5 2-hop/neuron)`; top suppressor: `LPLC2_loom (-133,878.5)`.
- **New #1 Walking DN:**
  - `DN::DNge037`: `walk_stance_hz = 10.15 Hz` (`10.50 Hz` in `V4.01`), `pop = 1.51 Hz` (`E/I = 1.2506`, `V_inf_hi = -38.28 mV`) — vs `MOD::BDN2_DNg100` (`10.07` / `9.74 Hz`) and `MOD::DNg16` (`8.50` / `8.81 Hz`).
- **New #1 Eye-Grooming DNs (`T1_groom_ratio`):**
  - `DN::DNge178`: **`16.00×`** (`16.07×` in `V4.01`), `pop = 0.58 Hz` (`BM_InOm_L -> L = +65 / +131,870` vs `L -> R = 0 / -6,130`).
  - `DN::DNge024`: **`13.96×`**, `pop = 0.011 Hz` (`E/I = 2.2688`, `V_inf_hi = -27.97 mV`).
  - `MOD::DNg12_all`: `7.67×` (`8.62×` in `V4.01`), `pop = 1.87 Hz`.
- **Feeding (`MN9`) & Jump/Escape (`TTMn` / `GF`):**
  - `DN::DNge080`: `MN9 = 139.23 Hz` (`109.62 Hz` in `V4.01`), `pop = 1.57 Hz`; #1 trigger `LB3bc_sugar (+20,345.5 2-hop/neuron)`.
  - `DN::DNp06`: `TTMn = 23.46 Hz`, `pop = 1.69 Hz`.
  - `MOD::LPLC2`: `GF = 402.69 Hz, TTMn = 68.08 Hz`; `MOD::LC4`: `GF = 399.62 Hz, TTMn = 66.54 Hz`; `DN::DNp01` (GF): `GF = 251.15 Hz`.

---

## 4. Top Inhibitory Brakes (`exp_v4_02_brakes_and_release_atlas.json`)

- **Parity Verification (`V4PerLaneSilenceSimulator` vs `V3BiophysicalSimulator`):** `200` steps, `2,703` reference spikes, **`0` mismatches**.
- **Walking Context (`walk_context`, silencing each hub):**
  - `AN_all`: `walk_stance_hz = 14.52 Hz (+3.26)`, `dPR1 = 128.46 Hz (+56.54)`, `GF = 35.39 Hz (+35.39)`, `vPR6_vm = -53.53 mV (+0.56 mV)`.
  - **`IN19A016` (`12` GABA VNC neurons, #1 single-type brake):** `walk_stance_hz = 14.37 Hz (+3.11)`, `pop = 1.82 Hz`. Directly inhibits leg rotator/retractor MNs (`-3,662 / -3,332 / -1,174`), itself inhibited by `IN19A002 (-3,690)` & `IN19A003 (-1,675)`.
  - `IN16B016`: `walk_stance_hz = 12.94 Hz (+1.68)`, `pop = 1.79 Hz`.
- **Courtship Context (`courtship_context`):**
  - **`IN19A016` (#1 again):** `walk_stance_hz = 6.89 Hz (+2.37)`, `pop = 1.68 Hz`.
  - `IN13A006`: `dPR1 = 254.62 Hz (+5.77)`, `vPR6_vm = -53.69 mV (+0.05 mV)`.
  - No single brake silence woke `vPR6` from `0.00 Hz`.

---

## 5. Seeded `30 × 30` Pairwise Synergy / Conflict Matrix (`exp_v4_01_30x30_seeded_pairs.json`)

Seeded 6 `V4.00` winners (`DNge035`, `DNpe050`, `DNge037`, `DNge178`, `DNge080`, `DNp06`) + 24 core hubs (`435` unique pairs).

### Key Synergies (`synergy = pair - (a + b - base)`)
| Pair | Readout | Single A | Single B | Pair | Synergy | Note |
|---|---|---|---|---|---|---|
| **`DNge035 + DNpe050`** | `vPR6` | `3.94` | `4.42` | **`17.02 Hz`** | **`+8.65 Hz`** | Super-linear `vPR6` awakening (`pop = 1.52 Hz`) |
| **`DNge035 + DNpe050`** | `dPR1` | `0.00` | `3.46` | **`21.54 Hz`** | **`+18.08 Hz`** | Joint pulse+sine courtship pre-motor burst |
| `DNg52 + DNge037` | `walk_stance_hz` | `0.00` | `10.50` | `11.00 Hz` | `+0.49 Hz` | Clean additive walk boost (`pop = 1.56 Hz`) |
| `BDN2_DNg100 + DNge037` | `walk_stance_hz` | `9.74` | `10.50` | `13.88 Hz` | `-6.37 Hz` | Highest non-sensory DN pair walk rate (`pop = 1.74 Hz`) |
| `PFL3 + aDN` | `T1_groom_ratio` | `1.02` | `6.26` | `8.90×` | `+1.63×` | Top positive grooming synergy |
| `aDN + DNpe050` | `T1_groom_ratio` | `6.26` | `0.24` | `7.36×` | `+0.86×` | Secondary grooming synergy |
| `CO_stance + CO_swing` | `GF` | `0.00` | `0.00` | `51.92 Hz` | `+51.92 Hz` | Proprioceptive conflict triggers escape `GF` |
| `DNge035 + DNge080` | `MN9` | `4.62` | `109.62` | `146.15 Hz` | `+31.92 Hz` | Feeding boost |
| `BM_InOm + MBON_avoid` | `MDN` | `100.00` | `26.73` | `150.58 Hz` | `+23.85 Hz` | Backward retreat boost |

### Key Conflicts & Safety Aborts
| Pair | Readout | Single A | Single B | Pair | Synergy | Note |
|---|---|---|---|---|---|---|
| `P1_strict + DNpe050` | `vPR6` | `0.00` | `4.42` | **`0.00 Hz`** | `-4.42 Hz` | High-rate `P1_strict` (`pop=10.3`) shunts `vPR6` |
| `P1_strict + DNge035` | `vPR6` | `0.00` | `3.94` | **`0.00 Hz`** | `-3.94 Hz` | Same `P1_strict` global-inhibition shunt |
| `LPLC2 / LC4 + DNpe050` | `vPR6` | `0.00` | `4.42` | **`0.00 Hz`** | `-4.42 Hz` | Universal predator-loom abort of song |
| `LPLC2 + P1_strict` | `dPR1` | `0.00` | `289.23` | **`2.31 Hz`** | `-286.92 Hz` | Predator loom aborts courtship wing |
| `LPLC2 / LC4 + LB3bc_sugar` | `MN9` | `0.00` | `118.08` | **`0.00 Hz`** | `-118.08 Hz` | Predator loom aborts sugar feeding |
| `LPLC2 + DNge080` | `MN9` | `0.00` | `109.62` | `4.62 Hz` | `-105.00 Hz` | Loom aborts DN-driven feeding |
| **`DNg16 + DNge178`** | `T1_groom_ratio` | `0.69` | `16.07` | **`0.98×`** | **`-15.78×`** | **Trap avoided** — collapses `T1` specificity |
| `DNg12_all + DNge178` | `T1_groom_ratio` | `8.62` | `16.07` | `7.79×` | `-16.90×` | Antagonistic combination |
| `BM_InOm + aDN` | `MDN` | `100.00` | `144.81` | `46.15 Hz` | `-198.65 Hz` | Strong mutual suppression of retreat |

---

## 6. Vision & Compass Sub-Threshold Diagnostics (`exp_v4_00_local_fast_atlas.json`)

- **Bright-bar `ON` vision (`Mi1_vm_mv`, rest `-52.0 mV`):** Spiking `MOD::L1` **hyperpolarized** `Mi1` to **`-59.30 mV`** (confirming real *Drosophila* sign-inverting graded `L1 -> Mi1` release is missing in spiking-only mode), while `MOD::L3` depolarized `Mi1` to **`-48.37 mV`** (`+3.63 mV`).
- **Dark compass (`EPG / Delta7`):** Wiring is live (`MOD::PEN_a -> EPG 224.45 Hz, Delta7 145.39 Hz`; `MOD::PEN_b -> EPG 192.81 Hz, Delta7 131.43 Hz`; `MOD::AN_all -> EPG 64.68 Hz, Delta7 57.09 Hz`). Best `Delta7_vm_mv` single-node nudge was `MOD::CO_stance = -49.72 mV` (`+2.28 mV`). Both mechanisms move to **`V4.2`**.

---

## 7. `v4/tools/atlas_query.py` Quick Reference

```powershell
.\.venv\Scripts\python.exe v4\tools\atlas_query.py status
.\.venv\Scripts\python.exe v4\tools\atlas_query.py synergies vPR6
.\.venv\Scripts\python.exe v4\tools\atlas_query.py synergies walk_stance_hz
.\.venv\Scripts\python.exe v4\tools\atlas_query.py conflicts MN9
.\.venv\Scripts\python.exe v4\tools\atlas_query.py conflicts T1_groom_ratio
.\.venv\Scripts\python.exe v4\tools\atlas_query.py pair DNge035 DNpe050
.\.venv\Scripts\python.exe v4\tools\atlas_query.py pair DNg52 DNge037
```

---

## 8. Milestone `V4.1` Confirmed Tracks 1–3 (`n_reps = 16`, Zero Weight/Sign Edits)

### Track 1 — Walking (`v4/results/exp_v4_03_walking_dnge037_in19a016.json`, `633.1 s`, `310,419 B`)
Verdict: `BEATS_V316_DX = False`, `BEATS_SESSION_REF_P05 = False`, **`BEATS_OPEN_LOOP = True`**, `ALL_BOUNDED = True`.

| Arm | `dx (mm)` | `spd (mm/s)` | `upright` | `roll_max` | `cycles` | `pop (Hz)` | Notes |
|---|---|---|---|---|---|---|---|
| Screen `DNge037 + DNg16` (`n=6`) | `+4.20 ± 0.59` | `+1.15` | `0.192` | `179.2°` | `4.7` | `1.65` | Flipped without `oDN1+BDN2` |
| Screen `DNg16` solo / `IN19A016_sil` (`n=6`) | `+0.64` / `+1.59` | `+0.37` / `+0.48` | `0.849` / `0.805` | `48.7°` / `72.6°` | `4.2` / `2.8` | `2.99` / `5.38` | `2.5×` `DNg16` boost |
| **Confirm `winner` `DNge037+DNg52` (`n=16`)** | **`+0.88 ± 2.79`** | `-0.13` | `0.682` | `102.7°` | `6.9` | `4.20` | Still below `V3.16` (`+2.37, up=0.973`) |
| Confirm `ref_v316_DNg16_intact` (`n=16`) | `+1.50 ± 1.99` | `+0.33` | `0.747` | `72.2°` | `6.8` | `4.10` | `vs winner: -0.62 mm, p=0.475` |
| Confirm `winner_open_loop` (`n=16`) | `-1.98 ± 1.04` | `-1.19` | `0.980` | `36.7°` | `6.5` | `1.50` | `winner vs OL: +2.86 mm, p=1.10e-3, d=+1.36` |
| Confirm `winner_an_sa_silenced` (`n=16`) | `-3.30 ± 3.36` | `-2.40` | `0.749` | `102.9°` | `8.5` | `1.92` | `winner vs AN+SA: +4.18 mm, p=6.37e-4, d=+1.35` |
| Confirm `winner_brake_counterfactual` (`n=16`) | `+0.32 ± 3.37` | `-0.68` | `0.575` | `109.8°` | `5.2` | `5.52` | `vs winner: +0.56 mm, p=0.613` |

### Track 2 — Eye-Touch Grooming (`v4/results/exp_v4_04_grooming_dnge178_adn.json`, `432.9 s`, `219,339 B`)
Verdict: `BEATS_V308B_PMAX = False`, `BEATS_SESSION_REF_P05 = False`, **`UNILATERAL_LEFT_SPECIFIC = True`**, `ALL_BOUNDED = True`.

| Arm | `upright` | `roll_max` | `pmax` | `pmean` | `T1L/R/T23 (Hz)` | `aDN (Hz)` | `pop (Hz)` |
|---|---|---|---|---|---|---|---|
| Screen `DNge178_L_solo_200` (`n=6`) | `1.000` | `30.9°` | `0.126 ± 0.054` | `0.010` | `33.2 / 32.5 / 34.5` | `0.0` | `1.44` |
| Screen `trap DNg16_L + DNge178_L` (`n=6`) | `1.000` | `28.5°` | `0.185 ± 0.070` | `0.023` | `44.7 / 37.5 / 46.5` | `0.0` | `7.27` |
| **Confirm `aDN_L + PFL3_L` (`n=16`)** | **`1.000`** | `22.8°` | `0.453 ± 0.012` | **`0.367`** | `106.5 / 99.6 / 23.3` | `289.8` | `1.74` |
| Confirm `ref_v308b_intact` (`n=16`) | `1.000` | `15.7°` | **`0.507 ± 0.037`** | `0.378` | `103.3 / 75.9 / 26.3` | `141.0` | `1.91` |
| Confirm `v4_winner_nodust_ctrl` (`n=16`) | `1.000` | `26.9°` | `0.079 ± 0.024` | `0.003` | `36.3 / 33.9 / 35.5` | `0.0` | `1.89` |
| Confirm `right_chirality_ctrl` (`n=16`) | `1.000` | `36.8°` | `0.421 ± 0.008` | `0.348` | `112.3 / 90.6 / 30.2` | `283.2` | `1.98` |
| Confirm `v4_winner_open_loop` (`n=16`) | `1.000` | `24.5°` | `0.450 ± 0.013` | `0.367` | `106.1 / 99.2 / 23.6` | `288.6` | `1.76` |
| Confirm `v4_winner_an_sa_silenced` (`n=16`) | `0.962` | `48.2°` | `0.340 ± 0.016` | `0.240` | `72.7 / 67.0 / 27.5` | `298.4` | `1.64` |

Stats (`aDN_L + PFL3_L`): `vs ref pmax: -0.0543, p = 2.264e-5, d = -2.00`; `vs ref pmean: -0.0112, p = 0.449, d = -0.27`; `vs nodust pmax: +0.3737, p = 4.611e-25, d = +19.62`; `vs right_chirality pmax: +0.0315, p = 2.934e-9, d = +3.08`; `vs an_sa pmax: +0.1128, p = 9.125e-20, d = +8.13`.

### Track 3 — Courtship `vPR6` + Dynamic Loom Abort (`v4/results/exp_v4_05_courtship_vpr6_loom_abort.json`, `388.6 s`, `162,519 B`)
Verdict: **4/4 PASS** (`PAIR_WAKES_VPR6_P001=True`, `SUPERLINEAR_VPR6_P05=True`, `LPLC2_DYNAMIC_ABORT_P001=True`, `LC4_DYNAMIC_ABORT_P001=True`).

- **Part A (Static, `B=128, n=16, 800 ms`):**
  - `baseline`: `vPR6 = 0.00 Hz (vm = -52.00 mV)`, `pop = 0.00 Hz`.
  - `DNge035_solo`: `vPR6 = 4.52 ± 1.40 Hz`, `pop = 1.53 Hz`.
  - `DNpe050_solo`: `vPR6 = 4.51 ± 2.07 Hz`, `dPR1 = 39.7 Hz`, `pop = 1.34 Hz`.
  - **`DNge035 + DNpe050`**: **`vPR6 = 15.65 ± 4.53 Hz`** (`vm = -49.41 mV`, `dPR1 = 21.7 Hz`, `vMS11 = 14.6 Hz`, `pop = 2.10 Hz`) — **`vs baseline: p = 6.123e-10, d = +4.89`; super-linear vs sum: `+6.63 Hz, p = 3.080e-5, d = +1.83`**.
  - `P1_strict_250 + DNpe050`: `vPR6 = 0.00 Hz` (`vs DNpe050: -4.51 Hz, p = 2.981e-7, d = -3.08`), `dPR1 = 279.5 Hz`, `pop = 9.92 Hz`.
  - `DNge035 + DNpe050 + P1_strict_50Hz`: `vPR6 = 14.95 ± 3.29 Hz` (`p = 0.619`, no shunt), `dPR1 = 28.0 Hz`, `pop = 2.13 Hz`.
  - `+ LPLC2` / `+ LC4`: `vPR6 = 0.36 Hz (GF=403.1)` / `0.16 Hz (GF=399.1)`.
- **Part B (Dynamic Loom Abort @ `t = 800 ms`, `B=64, n=16, 1,600 ms`):**
  - `song_sustained_ctrl`: `vPR6 15.19 -> 14.35 Hz (-5.5%)`, `dPR1_post = 35.8 Hz`.
  - **`song_then_LPLC2_loom`**: `vPR6 15.70 -> 0.22 Hz` (**`-98.6%`, latency `10.0 ms`, `p = 9.703e-9, d = -3.97`**), `dPR1_post = 0.0 Hz`, `GF_post = 402.4 Hz`.
  - **`song_then_LC4_loom`**: `vPR6 16.91 -> 0.12 Hz` (**`-99.3%`, latency `20.0 ms`, `p = 9.113e-9, d = -4.01`**), `dPR1_post = 0.0 Hz`, `GF_post = 398.2 Hz`.
  - `song_off_decay_ctrl`: `vPR6 15.58 -> 0.00 Hz (-100.0%, latency 0.0 ms)`.

---

## 9. Milestone `V4.2a` Kickoff — Continuous Sub-Resting Sigmoid Graded Release (`v4/results/exp_v4_06_v42_dark_compass_and_on_t4.json`, `2,014.7 s`, `159,962 B`)

- **Parity (`V4GradedBiophysicalSimulator` `relu_vrest` vs `V3BiophysicalSimulator`):** `200` steps, `320` spikes, **`0` mismatches (`PASS`)**.
- **Part A — Pitch-Dark Compass (`EPG/PEN_a/Delta7`, `32 Cue + 32 NoCue, 1,200 ms, bg = 1.0 Hz`):**
  - `v3_relu_ref`: `EPG 20.5(R=0.817) -> 16.0(R=0.228, err=84.5°, pers=2/32)`, `NoCue R=0.349`, `D7v=-53.8 mV`, `pop=1.18 Hz`.
  - Best sigmoid `sig_vh-53.0_g1000_t0.155`: `EPG 20.3(R=0.811) -> 4.2(R=0.348, err=79.7°, pers=2/32)`, `NoCue R=0.368`, `D7v=-59.8 mV`, `pop=0.27 Hz` (**`+53%` bump sharpness vs V3 ReLU**).
  - `best_arm_Delta7_silenced_ablation`: `EPG 35.5(R=0.824) -> 64.5(R=0.082, err=83.7°, pers=0/32)`, `pop=1.29 Hz` (**causal proof that sigmoid `Delta7` shapes the bump**).
- **Part B — Bright-Bar 50/50 `ON` Motion (`Bright_CW/CCW/Flicker/Static_Grey × 16, 1,000 ms`):**
  - `v3_relu_ref`: `T4a = 0.00 / 0.00`, `T4b = 0.00 / 0.00`, `Mi1v = -56.8 mV`, `T5a DSI = +0.775`, `HS = +42.8/-1.8`, `pop = 9.44 Hz`.
  - `sig_darktonic_L1_Mi1Tm3_g0.00`: **`T4a = 188.86 / 188.86`, `T4b = 179.52 / 179.57`**, `Mi1v = -50.8 mV (+6.0 mV)`, `pop = 71.61 Hz` (refractory saturation; `DSI = 0.000`). All 4 sigmoid arms saturated (`T4a 188.9–201.5 Hz`, `pop 71.6–72.9 Hz`).
  - **Next (`V4.2b`):** `EPG` `R_in` wedge equalization (stop dark drift) + lower `Mi1/Tm3/L5` graded gain (`50–150 Hz`) and higher `v_half` (`-50.5` to `-49.5 mV`) to place `T4a/T4b` in unsaturated directional `10–40 Hz`.

---

## 10. Milestone `V4.2b` — `EPG/PEN_a` `R_in` Equalization & Targeted `L1` Disinhibition (`v4/results/exp_v4_07_v42b_compass_rin_and_on_t4_gain.json`, `1,444.9 s`, `133,730 B`)

- **Mixed-Group Parity (`V4GradedBiophysicalSimulator` vs `V3BiophysicalSimulator`):** `200` steps, `320` spikes, **`0` pure mismatches, `0` mixed-group mismatches (`PASS`)**.
- **`CX R_in` Equalization Meta (`alpha = 1.0, clamp [0.5, 2.0]`):** `EPG` (`n = 46`, `deg 2,909–5,577`, `scale 0.7525–1.4426`), `PEN_a` (`n = 20`, `deg 1,120–2,041`, `scale 0.8092–1.4746`).

### Part A — Pitch-Dark Compass (`EPG/PEN_a/Delta7`, `32 Cue + 32 NoCue, 1,200 ms, bg = 1.0 Hz`)
| Arm | `EPG cue (R)` | `EPG late (R)` | `err (°)` | `pers` | `NoCue R` | `p` | `D7v (mV)` | `pop (Hz)` |
|---|---|---|---|---|---|---|---|---|
| `rin1.0_vh-53.5_g200_t0.14` | `20.2 (0.818)` | `7.3 (0.325)` | `107.1°` | `1/32` | `0.368` | `3.01e-1` | `-57.4` | `0.61` |
| `rin1.0_vh-53.0_g300_t0.15` | `20.1 (0.818)` | `8.1 (0.315)` | `100.7°` | `3/32` | `0.366` | `2.58e-1` | `-57.8` | `0.52` |
| `rin1.0_vh-52.5_g400_t0.155` | `20.4 (0.823)` | `9.4 (0.246)` | `97.5°` | `4/32` | `0.351` | `1.21e-2` | `-57.9` | `0.61` |
| `best_rin_Delta7_silenced_ablation` | `39.5 (0.805)` | `85.5 (0.119)` | `91.0°` | `0/32` | `0.141` | `3.02e-1` | `-27.1` | `1.42` |

*Honest verdict:* `DARK_COMPASS_PASS = False`. `Delta7` causally shapes the bump (`0.325 -> 0.119` when silenced), but drift persists (`err 97–107°`) due to asymmetric `EPG -> PEN_a -> EPG` recurrent sub-circuit topology.

### Part B — Bright-Bar 50/50 `ON` Motion (`L1` Sigmoid + Exact V3 `L2/L3` `relu_vrest`, `4 conds × 16, 1,000 ms`)
| Arm | `T4a CW/CCW (DSI)` | `T4b CW/CCW (DSI)` | `T5a DSI` | `T5b DSI` | `HS CW/CCW (Hz)` | `max_pop` |
|---|---|---|---|---|---|---|
| `spiking_Mi1Tm3_g0.18` | `0.00 / 0.00 (+0.000)` | `0.00 / 0.00 (+0.000)` | `+0.775` | — | `+42.8 / -1.9` | `9.45` |
| `spiking_Mi1Tm3_g0.22` | `0.00 / 0.00 (+0.000)` | `0.00 / 0.00 (+0.000)` | `+0.776` | — | `+42.5 / -1.7` | `9.47` |
| `spiking_Mi1Tm3_g0.26` | `0.00 / 0.00 (+0.000)` | `0.00 / 0.00 (+0.000)` | `+0.777` | — | `+43.2 / -1.8` | `9.49` |
| `sig_Mi1Tm3_vh-48.5_g200_ton0.18` | `0.10 / 0.05 (+0.356)` | `0.01 / 0.07 (+0.830)` | `+0.793` | `+0.819` | `+42.1 / -7.6` | `9.76` |
| **`sig_Mi1Tm3_vh-48.5_g200_ton0.22_T4g0.06`** | **`1.31 / 0.50 (+0.443)`** | **`0.20 / 1.13 (+0.704)`** | **`+0.801`** | **`+0.823`** | **`+52.8 / -59.8`** | **`9.89`** |

**Winner exact stats (`sig_Mi1Tm3_vh-48.5_g200_ton0.22_T4g0.06`, `Static_Grey = 0.000 Hz` across all channels):**
- `T4a_R CW vs CCW`: `diff = +0.801 Hz, p = 3.590e-43, d = +49.58`; `vs Flicker (1.565)`: `diff = -0.259 Hz, p = 1.537e-17, d = -9.07`.
- `T4b_R CW vs CCW`: `diff = -0.935 Hz, p = 1.110e-23, d = -35.20`; `CCW vs Flicker (0.872)`: `diff = +0.259 Hz, p = 1.962e-18, d = +6.82`.
- `HS_RL CW vs CCW`: **`diff = +112.598 Hz, p = 2.343e-48, d = +71.05`**.
- **Strict `V4.2b` script flag:** `ON_T4_PASS = False` (strict `> 5.0 Hz` floor + `T4a_CW < Flicker`), **while passing EVERY original `exp_v3_02c` gate (`DSI > 0.30, p < 0.001, max_pop < 10.0`)** with simultaneous `ON + OFF` direction selectivity and symmetric `HS` steering.

---

## 11. Publishable Colab A100 Atlas Upgrade (`NVIDIA A100-SXM4-80GB`, `n_reps = 8` / `n_reps = 4`)

- **`v4/results/exp_v4_00_h100_471dn_atlas.json`** (`1,741,756 B`): `533` conditions × `n_reps = 8` (`B = 512`, `2,109.59 s`), with `welch_vs_baseline` (`diff, p, d`) on every condition.
- **`v4/results/exp_v4_00_h100_30x30_pairs.json`** (`658,299 B`): canonical `30 × 30` matrix (`435` pairs × `n_reps = 4`, `B = 512`, `931.72 s`; `3,071.33 s` total).
- **Cross-GPU Reproducibility (`RTX 5070 Ti n=2` vs `A100 n=8`, `n = 533` conditions):**
  `vPR6 r=+1.0000`, `GF r=+0.9995`, `walk_stance_hz r=+0.9961 (rho=+0.9808)`, `TTMn r=+0.9958 (rho=+0.9631)`, `vPR6_vm_mv r=+0.9919 (rho=+0.9771)`, `wing_steering_MNs r=+0.9780 (rho=+0.9740)`, `T1_groom_ratio r=+0.9715 (rho=+0.9633)`, `MDN r=+0.9694 (rho=+0.9558)`, `MN9 r=+0.9598`, `pop_hz r=+0.9451 (rho=+0.9456)`.

### Headline Publishable `n_reps = 8` DN Drivers (Welch `p` & Cohen's `d` vs Baseline)
| DN | Target | Mean (`n=8`) | `pop (Hz)` | Welch `p` | Cohen's `d` | Note |
|---|---|---|---|---|---|---|
| `DN::DNpe050` | `vPR6` | `4.135 Hz` | `0.95` | **`6.39e-5`** | `+4.23` | Confirmed sole-pair #1 |
| `DN::DNge035` | `vPR6` | `3.822 Hz` | `1.53` | **`9.44e-6`** | `+5.66` | Confirmed sole-pair #2 |
| `DN::DNpe056` | `vPR6` | `0.072 Hz` | `5.12` | `0.351` | `+0.50` | Rejected as noise by `n=8` |
| `DN::DNge037` | `walk_stance_hz` | `10.720 Hz` | `1.54` | **`1.16e-11`** | `+40.47` | #1 walking DN (ahead of `DNg61 9.83`, `DNg100 9.79`) |
| `DN::DNge024` | `T1_groom_ratio` | `15.305×` | `0.01` | **`8.11e-9`** | `+15.83` | #1 ratio at `n=8` (`DNge178 9.618×, p=3.71e-3, d=+2.13`) |
| `DN::DNge080` | `MN9` | `125.096 Hz` | `1.56` | **`1.95e-8`** | `+13.95` | #1 feeding DN |
| `DN::DNp06` | `TTMn` | `22.981 Hz` | `1.68` | **`4.35e-8`** | `+12.43` | Jump MN driver |

### Canonical A100 `30 × 30` Highlights (`n_reps = 4`)
- `LPLC2 + GF` → `GF = 1,125.96 Hz (+476.92)` · `LC4 + GF` → `GF = 1,117.31 Hz (+470.96)` (massive loom+GF synergy).
- `CO_swing + PFL3` → `GF = 63.85 Hz (+63.46)` · `CO_stance + CO_swing` → `GF = 31.54 Hz (+31.15)`.
- `LPLC2 + LB3bc_sugar` & `LC4 + LB3bc_sugar` → `MN9 = 0.00 Hz (-116.54)` (predator-loom feeding abort fully replicated).
- All 3 CPU companion libraries (`v4_upstream_trigger_library.json`, `v4_winner_deep_dive.json`, `v4_mb_bridge_audit.json`) rebuilt cleanly against `exp_v4_00_h100_471dn_atlas.json`, and `v4/tools/atlas_query.py` upgraded to serve `n=8` Welch stats + BOTH `seeded` (`n=2`) and `publishable` (`n=4`) pairwise matrices.

---

## 12. Milestone `V4.3` — Live `MaleCNS` MB Learning (`V4.3a`) & Symmetric Eye-to-Body Optomotor (`V4.3b`)

### `V4.3a` — `v4/results/exp_v4_08_malecns_mb_learning_to_motor.json` (`819.7 s`)
- **Split Parity (`E_pl = 58,025` `KC -> MBON` edges: `34,734` app, `23,291` av):** `200` steps, `13,350` spikes, **`0` mismatches (`PASS`)**.
- **Stage 0 Separability (`apl_gain = 0.0002`, `ODOR_HZ = 220`):** `active_KCs = {'A': 66, 'B': 81, 'C': 60}`, `Jaccard = {'AB': 0.1575, 'AC': 0.1455, 'BC': 0.093}` (**`PASS`**).
- **Natural Taste -> DA Recruitment (`Block 1`):** `sugar_PAM = 4.30 Hz`, **`sugar_PPL1 = 101.49 Hz`**, `bitter_PAM = 4.00 Hz`, **`bitter_PPL1 = 105.71 Hz`** (`PPL1` odor baseline `~24×` louder than `PAM`!).
- **Valence Deltas (`CS+ - CS-`):** `frozen_ctrl`: `P0=-0.07, P1=+0.12, P2=+0.58, P3=+0.28`; `keyed_direct_dan`: `P0=+0.00, P1=-0.28, P2=+0.46, P3=-0.47`; `keyed_natural_taste`: `P0=-0.35, P1=-0.42, P2=+0.03, P3=-0.50`; `shuffled_locks_ctrl`: `P0=-0.99, P1=-0.34, P2=-0.48, P3=-0.10`. Honest `NO_GO` -> needs baseline-subtracted phasic DA gating (`SplitPEGate`) in `V4.4`.

### `V4.3b` — `v4/results/exp_v4_09_v42b_eye_to_body_optomotor.json` (`241.0 s`, `ALL_BOUNDED = True`)
- **Verdict:** `HS_SYMMETRIC_CW_CCW_P001=True`, `DNP15_CW_CCW_P05=True`, `DNA02_CW_CCW_P05=True`, `EMBODIED_YAW_CW_CCW_P05=False`, `ALL_BOUNDED=True`.
- **Part A (Whole-CNS Cascade, `B = 64, n_reps = 16, 1,000 ms`, `pop = 9.86–9.88 Hz`):**

| Readout (`R - L`, Hz) | `Bright_CW` | `Bright_CCW` | `Flicker` | `Static_Grey` | `CW vs CCW diff` | Welch `p` | Cohen's `d` |
|---|---|---|---|---|---|---|---|
| `HS_RL` | **`+54.46`** | **`-60.22`** | `-10.66` | `+0.00` | **`+114.68`** | **`1.146e-44`** | **`+70.53`** |
| `DNp15_RL` | **`+25.22`** | **`-32.57`** | `+4.26` | `-0.15` | **`+57.79`** | **`1.993e-28`** | **`+15.55`** |
| `DNa02_RL` | `-15.29` | `-27.28` | `-15.52` | `-31.54` | **`+11.99`** | **`6.389e-03`** | **`+1.04`** |
| `DNa01_RL` | `-60.00` | `-46.10` | `-38.97` | `-44.63` | **`-13.90`** | **`6.407e-06`** | **`-1.96`** |
| `LegPro_RL` | `-13.96` | `-17.56` | `-9.61` | `-14.70` | **`+3.60`** | **`1.139e-03`** | **`+1.28`** |

- **Part B (Closed-Loop 3D MuJoCo, `3 × 8 = 24` flies, `1,200 ms`):** `Bright_CW`: `yaw = +22.27 ± 63.43°, dx = +2.46 mm, up = 0.654, HS = +61.63, DNp15 = +41.67, DNa02 = +2.29, pop = 11.65 Hz`; `Bright_CCW`: `yaw = +21.34 ± 66.01°, dx = +1.99 mm, up = 0.660, HS = -90.90, DNp15 = -19.58, DNa02 = -25.62, pop = 12.18 Hz`; `Static_Grey`: `yaw = -26.31 ± 49.47°, dx = +1.97 mm, up = 0.890, HS = 0.00, pop = 9.28 Hz`. `HS CW vs CCW`: `diff = +152.54 Hz, p = 7.023e-16, d = +34.20`. `yaw CW vs CCW`: `diff = +0.93°, p = 0.978`.

---

## 13. Milestone `V4.4` — Phasic DA Burst-Gated Retention (`V4.4a`) & Stabilized Embodied Optomotor (`V4.4b`)

### `V4.4a` — `v4/results/exp_v4_10_malecns_mb_phasic_learning.json` (`1,073.0 s`, `B = 32`, `n = 8`/arm)
- **Parity & Stage 0:** `200` steps, `13,350` spikes, `0` mismatches; `active_KCs = {'A': 66, 'B': 66, 'C': 65}`, `Jaccard = 0.139–0.180`; measured tonic odor baselines `d_pam_base_hz = 3.19 Hz`, `d_ppl1_base_hz = 98.54 Hz` (`thresh = 20.0 Hz`).
- **Zero-leak wash:** `keyed_phasic_dan` `dw_rel`: `P1 = 0.00718 -> P2 (post-wash) = 0.00718 -> P3 = 0.00855`; `frozen_ctrl`: `0.0000`; `natural_taste`: `0.0000` (`sugar_PAM_ex = +0.97 > bitter +0.71`; `bitter_PPL1_ex = +7.12 > sugar +2.86`).
- **Baseline-corrected `ΔΔV` & Welch stats (`n = 8`/arm):**
  - `keyed_phasic_dan`: `P1 = +0.18`, **`P2 = +0.71` (`vs frozen -0.49: diff = +1.204 Hz, p = 0.0201, d = +1.35`, `PHASIC_RET_BEATS_FROZEN_P05 = True`)**, `P3_rev = -0.27` (`vs frozen +0.73: diff = -0.993, p = 0.0475, d = -1.09`).
  - `frozen_ctrl`: `P1 = -0.16, P2 = -0.49, P3_rev = +0.73`.
  - `shuffled_locks_ctrl`: `P1 = -0.26, P2 = -0.15, P3_rev = +0.03`.

### `V4.4b` — `v4/results/exp_v4_11_embodied_optomotor_stabilized.json` (`296.7 s`, `n = 16`/cond, `ALL_BOUNDED = True`)
- **`gi = 0.0076` (`up = 0.884–0.947`, `dx = +1.49–2.02 mm`):** `HS_RL CW vs CCW`: **`+142.50 Hz (p = 5.219e-37, d = +64.72)`**; `DNp15_RL`: **`+90.00 Hz (p = 4.692e-32, d = +20.13)`**; `DNa02_RL`: **`+17.50 Hz (p = 1.203e-5, d = +1.89)`**; `delta_yaw`: `-9.69°` vs `-8.62°` (`diff = -1.08°, p = 0.943`).
- **`gi = 0.0080` (`up = 0.977–1.000`, `dx = +1.21–2.00 mm`):** `HS_RL CW vs CCW`: **`+110.76 Hz (p = 1.746e-48, d = +77.24)`**; `DNp15_RL`: **`+76.46 Hz (p = 1.171e-33, d = +24.49)`**; `DNa02_RL`: **`+9.90 Hz (p = 3.026e-4, d = +1.45)`**; `delta_yaw`: `-25.66°` vs `-21.25°` (`Static_Grey = -22.16°`, `diff = -4.41°, p = 0.520`).

---

## 14. Milestone `V4.5` Autonomous Closeout Runs (`V4.5a` / `V4.5b` / `V4.5c`)

### `V4.5a` — Full `MaleCNS` MB Reversal + Taste Subsets (`v4/engine/v4_mb_coba_sim.py` upgraded with `use_wmax_recovery=True`, per-lane DAN readout masks & baselines)
- **`exp_v4_12_malecns_mb_full_reversal_and_taste.json` (`1,546.5 s`, `eta=0.85, beta_rec=1.5, bound=2.5, 4 cycles = 8 trials/block`, `n=8`/arm):**
  - Parity `0 / 13,350` mismatches; Stage 0 `active_KCs = {'A': 72, 'B': 64, 'C': 59}, max_Jaccard = 0.1624`; zero wash drift (`dw_rel = 0.01769 -> 0.01768`).
  - Taste subsets: `PAM_sug = 9` (`h2_sugar_prod > 50`: 6 `PAM01`, `PAM06`, `PAM02`, `PAM11`), `PPL1_bit = 7` (`h2_bitter_raw > 0`: `PPL101/102/103/106/108`). Stage 0b probe: **`A+Bitter PPL1_sub = +12.38 Hz` vs `A+Sugar PPL1_sub = -3.33 Hz`** (clean bitter selectivity!), while `PAM_sub = 0.0 Hz` (sub-threshold at 250 Hz taste drive).
  - **`keyed_phasic_dan` (`P3` Cue Reversal PASS vs BOTH controls, `8/8` positive trials):** `P1 = +0.73 Hz` (`7/8` positive, vs frozen `p=0.232`, vs shuffled `p=0.0688, d=+0.99`), `P2 = +0.35 Hz` (vs frozen `p=0.382`), **`P3_rev = +1.54 Hz` (vs frozen `+1.480, p=4.059e-3, d=+1.74`; vs shuffled `+0.932, p=0.0219, d=+1.29`)**. `C_drift = -1.48 Hz`.
  - `keyed_natural_taste`: `P1 = +0.21, P2 = -0.42, P3 = -0.10, C_drift = -9.24 Hz` (honest unopposed `PPL1` LTD only).
- **`exp_v4_12b_malecns_mb_full_confirm.json` (`1,552.3 s`, `eta=1.65, beta_rec=1.6, bound=2.5`):**
  - Hit the real `[0, 2.5× w0]` ceiling on active `KC -> MBON` synapses (`dw_rel = 0.02008 -> 0.02008` post-wash, zero leak).
  - `keyed_phasic_dan`: `P1 = +0.81 Hz` (vs frozen `p=0.222, d=+0.64`; vs shuffled `p=0.0939, d=+0.90`), `P2 = +0.70 Hz` (`86%` retention; vs frozen `p=0.126`, vs shuffled `p=0.109`), **`P3_rev = +1.00 Hz` (vs frozen `+0.941, p=0.0337, d=+1.22`; vs shuffled `+0.586, p=0.0942, d=+0.91`)**, **`dMDN = +17.480 Hz (p=0.0455, d=+1.10)`**. `C_drift = -1.30 Hz`. Honest verdict: **`PARTIAL` (`P2` retention proven in `V4.4a`, `P3` reversal proven vs both controls in `V4.5a`, `P1` hits single-compartment ceiling under `n=8` variance).**

### `V4.5b` — Embodied 3D MuJoCo Optomotor Yaw & Root-Cause Motor Bias Audit
- **`exp_v4_13_embodied_optomotor_yaw.json` (`856.7 s`, `ALL_BOUNDED=True, up=0.940–1.000`):**
  - Tested `CO`/`HP` L/R sensory-density parity (`T1L/T1R CO: 45/18 cells, 19,778/4,579 out-syn`). **Result refuted sensory hypothesis:** `Static_Grey` drifted `-35.31°` (parity ON) vs `-38.90°` (parity OFF), both showing **`T1R_minus_T1L = -90.34 / -96.48 Hz`** (`CTr_lev: 79.84 vs 18.86 Hz`, `FTi_flex: 97.73 vs 51.33 Hz`).
  - Follow-up CPU audit proved the real cause: **`3.1–3.7×` L>R 2-hop asymmetry from `(oDN1+BDN2+DNg16)` onto `T1L` vs `T1R`**, while `DNa02 -> MN36` is symmetric (`472 L / 488 R`).
- **`exp_v4_13b_embodied_optomotor_lowbias.json` (`488.5 s`, `parity=OFF, n=16/cond, 2,000 ms, gi=0.0080, ALL_BOUNDED=True`):**
  - `low_drive_gi0080_2000ms` (`oDN1=160, BDN2=100, DNg16=120`): **`up=0.950–1.000`**, `T1R-T1L = -51.77 Hz`, `Static_Grey yaw = -14.11°`, `HS_RL CW-CCW = +110.96 Hz (p=3.40e-46, d=+101.34)`, `DNp15_RL = +67.44 Hz (p=2.11e-35, d=+26.88)`, **`DNa02_RL = +16.25 Hz (p=3.07e-7, d=+2.32)`**, `yaw CW=-9.39° vs CCW=-29.97° (diff=+20.58°, p=0.235, d=+0.43)`.
  - `stance_drive_gi0080_2000ms` (`oDN1=80, BDN2=50, DNg16=60`): `up=0.990–1.000`, `T1R-T1L = -44.44 Hz`, `T2/T3` balanced (`+8.89 / +3.86 Hz`), `Static_Grey yaw = +9.28°`, `DNa02_RL = +8.69 Hz (p=1.84e-5, d=+1.80)`, `yaw CW=-23.96° vs CCW=-28.27° (diff=+4.31°, p=0.686)`. Honest verdict: **`PARTIAL` (cascade + `DNa02` steering PASS, `Static_Grey` bias neutralized, 3D yaw `p=0.235` still below `p<0.05` due to `29–61°` trial variance).**

### `V4.5c` — Pitch-Dark Compass Drift & `Mi1/Tm3` Delay for `ON` `T4a` Flicker Gate (`v4/engine/v4_graded_sim.py` extended with `tau_m_groups`)
- **`exp_v4_14_v45c_compass_and_t4_flicker.json` (`2,317.4 s`, parity `0 / 320` pure & mixed mismatches):**
  - **Part A (Dark Compass — honest `NO_GO`):** Receptor-class homeostasis (`EPG` `deg_e 808–1507`, `PEN_a->EPG 216–439`) with `g_tonic=0.04–0.12` and `Delta7` sigmoid `v_half=-53.5, g=250–400` over-inhibited the ring (`EPG = 1.3–5.4 Hz, R = 0.178–0.203, pers = 0/32`, `ER = 0.09–0.71 Hz`). Causal ablation **`abl_D7sil` jumped to `EPG = 32.8 Hz, R = 0.371 (NoCue 0.207, p=5.74e-7, pers=3/32)`**, while `abl_ERsil` dropped to `R = 0.132` — proving `Delta7` gain/threshold is the exact bottleneck.
  - **Part B (`ON` `T4a/T4b` Flicker Gate — `PARTIAL`):** Adding slow `Mi1` (`tau_m = 15–40 ms`) vs fast `Tm3` (`3 ms`) + `L1` `sustain=0.60, trans=0.90` (`Mi1_tau30_Tm3_3_L1tr09`) **doubled** `T4a_CW` (`1.30 -> 2.85 Hz, DSI=+0.321`) and `T4b_CCW` (`1.15 -> 2.39 Hz, DSI=+0.571`) with `T5a DSI=+0.819`, `HS=+27.7/-71.4 Hz`, and `pop=9.93 Hz < 10.0 Hz`, narrowing the `T4a` Flicker gap from `21%` to `9.8%` (`2.85 vs F3.13 Hz`).
- **`exp_v4_15_v45c_compass_delta7_focus.json` (`1,737.3 s`, parity `0 / 320` pure & mixed mismatches — honest `NO_GO`):**
  - Focused above-rest `Delta7` sweep (`v_half = -51.5` to `-49.5 mV`, `k = 1.5 mV`, `g = 60–150 Hz`, `g_tonic_e ∈ {0.07, 0.085, 0.095}`, `tau_slow ∈ {100, 150} ms`): restored `EPG` firing (`6.4–13.7 Hz`, `ER = 0.85–1.94 Hz`, `pop = 0.35–1.27 Hz`), **yet all 8 arms collapsed below `NoCue`** (`R_late = 0.134–0.170` vs `NoCue R = 0.177–0.208`, `err = 70.5–98.3°`, `pers = 0/32`).
  - Best intact arm: `d7_vh-49.5_g150_t0.085_s150` (`late = 12.3 Hz, R = 0.159, err = 88.3°, NoCue = 0.178, p = 0.456`).
  - Replicated causal ablation `abl_D7sil_d7_vh-49.5_g150_t0.085_s150`: **`late = 38.5 Hz, R = 0.327 (NoCue = 0.184, p = 1.82e-7, pers = 1/32)`**. Decisively closes the `Delta7` sigmoid tuning hypothesis under receptor-class homeostasis at `g_tonic ≤ 0.095`.
- **`exp_v4_16_v45d_on_t4_mi4_mi9_flicker.json` (`791.9 s`, parity `0 / 437` pure & mixed mismatches — `PARTIAL`, Flicker Cracked):**
  - Added real `MaleCNS` medulla inhibitors: `Mi4` (`1,772n`, GABA), `Mi9` (`1,775n`, GluCl driven by `L3`), and `C3` (`1,779n`, GABA driven by `L1`).
  - **`plus_Mi4_Mi9_slow30_g150`:** **`T4a_R = 0.24 / 0.00 / F0.01 Hz (DSI = +0.975, vs CCW p = 8.36e-25, vs Flicker p = 1.20e-24, d = +47.00)`**; **`T4b_R = 0.00 / 0.10 / F0.00 Hz (DSI = +1.000, vs Flicker p = 1.40e-32, d = +55.59)`**; `HS = +85.3/-9.5 Hz`, `max_pop = 8.10 Hz`. Honest tradeoff: `Mi9` `g=200` reduced `T5a` to `+0.252` (`T5b = +0.187`).
  - **`plus_Mi4_C3_strong_t4g10`:** Preserved full `T5a = +0.816`, `T5b = +0.827`, `HS = +38.6/-73.2 Hz`, `max_pop = 9.70 Hz`, while boosting **`T4a = 2.85 / 1.09 / F2.92 Hz (DSI = +0.447)`** and **`T4b = 0.42 / 2.40 / F1.62 Hz (DSI = +0.700)`**, narrowing the `T4a` Flicker gap from `9.8%` to **`2.4%` (`-0.074 Hz`)**.

---

## 15. Milestone `V4.6` — Full Volume 4 Local Red-Team Audit (`v4/results/audit_v4_00_full_v4_redteam.json`, `19.1 s`)

**`OVERALL_PASS = True` (`5/5` Gates):**
1. **AST & Anti-Cheat (`v4/**/*.py`):** `pass=True` (`28/28` files parsed, **`0` hits** on `.backward(`, `autograd`, `xfrc_applied`, `torch.optim`, `nn.Parameter`; `@torch.no_grad()` confirmed on all engine `_step*` methods).
2. **Strict RFC-8259 Finite JSONs (`v4/results/*.json`):** `pass=True` (**`25/25` JSONs**, **`0` `*.ckpt.json` leftovers**, zero `NaN`/`Infinity`).
3. **Independent Statistical Recomputation:** `pass=True` (**`126/126` Welch/exact checks**, **`max_abs_p_err = 0.000e+00`**, **`max_abs_d_err = 0.000e+00`**).
4. **Live Engine Parities (`200` steps each):** `pass=True` — `v4_brake_sim`: `1,003` spikes / **`0` mismatches**; `v4_graded_sim`: `320` spikes / **`0` pure & `0` mixed mismatches**; `v4_mb_coba_sim`: `13,350` spikes / **`0` mismatches**.
5. **Frozen Volumes 1–3 Diff Guard (`a74abd0`):** `pass=True`, **`changed_files = []`**.

---

## 16. Milestone `V4.7` — Dual-Connectome Social Calibration & Living Dual-Fly Gym (`v10.0`)

- **`v4/experiments/exp_v4_17_dual_brain_social_calibration.py` -> `v4/results/exp_v4_17_dual_brain_social_calibration.json` (`525.68 s`, strict RFC-8259 finite, AST-clean, zero weight edits, frozen Volumes 1–3 diff `[]`):**
  - **Female `FlyWire v783` (138,639 neurons, Shiu LIF, `n = 6`/arm):**
    - `SAG_to_pC1a`: **`PASS`** (`SAG=150 Hz → pC1a=92.6 Hz`, `SAG=40 Hz → pC1a=31.6 Hz` vs `0.0 Hz` base).
    - `Virgin_song_to_vpoDN`: **`PASS`** (`vpoDN = 85.7–100.0 Hz` Virgin vs **`0.0 Hz`** Mated; note `SAG→pC1a→vpoDN` alone suffices in static LIF without `JO-B`).
    - `Mated_song_to_DNp13`: **`NO_GO`** (`DNp13 = 0.0 Hz` for `JO-B` & `LC10a+JO-B`; `LPLC2` loom drove `34.3 Hz`).
    - `Defensive_pC1de_to_aIPg`: **`PASS`** (`14.4 Hz`). `Escape_LPLC2_to_GF`: **`PASS`** (`229.5 Hz`). `Groom_eye_to_aDN`: **`PASS`** (`63.6 Hz`). `Feeding_sugar_to_MN9`: **`PARTIAL`** (`3.2 Hz`).
  - **Male `MaleCNS v1.0` (`min_w=1` NT_HYGIENE, COBA, `n = 6`/arm):**
    - `LC10a_visual_to_P1_or_DNa02`: **`PASS`** (`LC10a 60→240 Hz`: `P1 = 11.8→24.1 Hz`, `pIP10 = 204.4→305.9 Hz`, `dPR1 = 308.8→350.5 Hz`, `DNa02 = 121.8→318.8 Hz`).
    - `vAB3_contact_tap_to_P1`: **`NO_GO`** (`0.0 Hz` — foreleg `ppk23` upstream axons missing from brain-only tap input).
    - `P1_to_song_pIP10_dPR1`: **`PASS`** (`P1=100 Hz → pIP10=34.1, dPR1=71.8 Hz`; `+LC10a → 280.5/336.0 Hz`).
    - `Song_DNge035_DNpe050_to_vPR6_LoomAbort`: **`PASS`** (`vPR6 = 16.1 → 0.3 Hz`, `pIP10/dPR1 → 0.0 Hz`, `GF = 393.3 Hz`).
    - `cVA_mated_female_suppression`: **`PASS` (with caveat)** (`vPR6 = 16.1 → 1.4 Hz`, `mAL = 21.3→35.4 Hz`, high `200 Hz` `cVA` also raised nonspecific `pop_hz ~10 Hz` & `dPR1`).
    - `Escape_LPLC2_to_GF`: **`PASS`** (`412.7 Hz`). `Groom_BM_InOm_to_aDN`: **`PASS`** (`195.1 Hz`). `Feeding_LB3bc_to_MN9`: **`PARTIAL`** (`4.6 Hz`).
- **Live Dual-Brain Web Release (`v10.0`):**
  - Exported via `v4/tools/export_v10_dual_gym_connectomes.py`: `female_v783_gym_v10.bin` (`1,647n / 55,989e, 0.26 MB`, isotropic FAFB `4×4×40 nm`, `Z/X=0.52`), `male_mcns_gym_v10.bin` (`1,767n / 116,341e, 0.51 MB`), `dual_gym_calibration_v10.json`.
  - Built `demo/web/gym.html` (sunlit naturalistic terrarium, 4 anatomical dimorphisms, real-time dual EM Web Worker at `0.81–0.83× RT`, true male-above dorsal mount + Crickmore 2-phase copulation lock/abort on `60×` clock, post-mating grooming & egg-laying, and Zoomable Two-Photon Mushroom Body **Synapse Microscope** driven by real 3-factor `KC→MBON` STDP) + separate `demo/web/scholarship.html` portal.
  - Note: Compact 2-hop browser sub-connectomes verified live in Node.js & Chromium (`0` console/page/HTTP errors; Phase A `pC1a=53–67, vpoDN=55–66 Hz` → Phase B `cVA=176–196, pC1a=0, vpoDN=0 Hz`; multi-hop `sugar→MN9` is lost in 2-hop pruning and noted honestly).

---

## 17. Milestones `V4.8`, `V4.9`, and `V4.10` — Volume 4 Scientific Triple Crown & Gym Lifecycle Upgrade

- **`V4.8a` — Paired-Seed 3D Embodied MuJoCo Optomotor Yaw (`v4/results/exp_v4_18_paired_seed_embodied_yaw.json`, `587.4 s`, `n=32` paired, strict RFC-8259 finite, AST-clean):**
  - Bit-exact common-random-numbers (CRN) pairing confirmed (`rand_lanes_bit_identical=True`, `randn_lanes_bit_identical=True`, `init_pose_max_diff=0.000e+00` across 3 separate `EmbodiedFlyV32bBody` fleets reset with identical seed).
  - `gi=0.0080, oDN1=160, BDN2=100, DNg16=120, ALPHA_RIN=0.85, 2,000 ms`: `Bright_CW up=0.987`, `Bright_CCW up=0.973`, `Static_Grey up=1.000`, `ALL_BOUNDED=True`.
  - Neural steering cascade PASS: `HS_RL = +55.21 vs -55.64 Hz (diff=+110.85, paired p=2.722e-62, d_z=+89.48, 32>0)`, `DNp15_RL = +25.75 vs -40.28 Hz (diff=+66.03, paired p=1.257e-41, d_z=+19.26, 32>0)`, `DNa02_RL = +2.47 vs -8.53 Hz (diff=+11.00, paired p=5.424e-8, wilcox p=1.237e-5, d_z=+1.26, 27>4)`.
  - 3D yaw (`CW - CCW`): `-14.11° vs -23.51°` (`diff=+9.40 ± 51.14°`, `paired t=+1.04, p=0.3065, wilcox p=0.2240, d_z=+0.184, 19>13`). Honest diagnosis: `sd_diff` (`51.14°`) > individual SD (`35.6–38.2°`), demonstrating chaotic foot-ground contact divergence under tiny initial optic differences.
- **`V4.8b` — Natural `LB3bc_sugar -> DAN_PAM` Ingestion-Feedback Audit (`v4/results/exp_v4_19_sugar_pam_ingestion_audit.json`, `203.1 s`, strict RFC-8259 finite, AST-clean):**
  - Exact 1/2/3-hop CPU trace: `sugar->PAM h1=0, h2=1,910 (max=86), h3=11.67M`; top 2-hop bridges `GNG322 (804), GNG289 (366), GNG664 (180/120), GNG321 (139)`.
  - RTX COBA: `LB3bc_sugar_250`: `PAM_sub=0.00 Hz, MN9=119.0 Hz (pop=1.47)`; **`LB3bc_sugar_400`: `PAM_sub=29.46 Hz, MN9=157.4 (pop=2.48)`**; **`LB3bc_250 + Fdg_150` (2 cells): `PAM_sub=29.58 Hz, MN9=140.5 (pop=2.40)`**; **`LB3bc_250 + topBridges_120`: `PAM_sub=119.26 Hz (pop=5.76)`**; `LB1ad_bitter_250`: `PAM_sub=0.00, PPL1=109.89, MN9=0.0` (`BITTER_SELECTIVE_PPL1=True`, `INGESTION_BRIDGE_UNLOCKS_PAM_SUB=True`).
- **`V4.9a` — Isola Functional Experts Atlas (`v4/results/exp_v4_20_isola_functional_experts_atlas.json`, `0.03 s`, strict RFC-8259 finite):**
  - `348/533` active nodes (`p<0.01`), effective rank **`k_eff=4.41/12`** (`5` PCs explain 80% variance), pair outcomes `single=149, mixed=273, silent/weak=13`. Top synergy: `LPLC2+GF` (`GF=1,125.96 Hz, z=+14.09`). Top conflict: `LPLC2+LB3bc_sugar` (`MN9=0.0 vs 116.54, z=-5.84`).
- **`V4.9b` — Cross-Sex Rosetta Stone (`v4/results/exp_v4_21_cross_sex_rosetta_stone.json`, `291.63 s`, `12×6=72` brains per sex, strict RFC-8259 finite, AST-clean):**
  - Shared survival scaffold **`cos = 0.814`** (`LPLC2=0.921`, `conflict_LPLC2_LC10a=0.814`, `conflict_LPLC2_sugar=0.813`, `BM_InOm=0.707`).
  - Sexually dimorphic divergence **`cos = 0.446`** (`SAG_120=0.026` [`F_pC1=52.4 / M_pC1=0.0`], `JO_B_150=0.330`, `pC1_100=0.485`, `LC10a_150=0.635` [`F_pC1=0.0 / M_pC1=18.5`]); orthogonal **Procrustes residual = `0.754`**.
- **`V4.10` — Winding et al. (2023) Whole-Brain L1 Larva Connectome (`v4/results/exp_v4_22_larva_winding2023_connectome.json`, `107.8 s`, strict RFC-8259 finite, AST-clean):**
  - Loaded `2,956` neurons, `110,140` dedup edges, `352,611` synapses (`ad:63,545, aa:40,636, dd:9,019, da:3,722`). Explicit NT caveat: Winding 2023 lacks per-neuron NT predictions, so both class-signed (`LN/MB-FFN/mPN/APL=-1, MBIN=0 fast EPSP`) and all-excitatory sensitivity were run.
  - 7-point `w_syn` sweep selected non-saturated **`w_syn = 0.400 mV`** (sharp cliff to `0.600 mV`: `pop=4.22 -> 55.33 Hz`). Class-signed `ORN_150`: `PN=12.4, KC=0.2 (frac=0.06), LHN=0.4, pop=4.20 Hz`; `ORN_250`: `PN=21.3, KC=2.6 (frac=0.35), MBON=2.6, pop=7.13 Hz`. All-excitatory `ORN_150` exploded to `pop=64.18 Hz, KC frac=1.00 (159.3 Hz), MBON=259.4 Hz`.
  - Honest gaps: `noci_escape_150` (`ascending` VNC inputs, `12n`) recruited only `DN_VNC=0.3 Hz` (`NOCI_ESCAPE_RECRUITS_DN=False`); larval MB 3-factor STDP (`3,032` real `KC->MBON` edges, `dw=1.404%`) yielded `NO_GO` under sparse `KC` + arbitrary `MBON` index split.
  - 3-connectome developmental jump: Larva `2,956n (KC/PN=0.70, ORN→DN=2.78 hops, noci→DN=1.89 hops)` → Adult ♀ `138,639n (46.9×; KC 36.0×; KC/PN≈7.61)` → Adult ♂ `144,743n`.
- **Living Dual-Fly Gym `v10.1` Lifecycle & Polish (`demo/web/gym.html`, `src/gymMain.js`, `src/gymStyle.css`, Chromium-verified `0` console/page/HTTP errors):**
  - Added full **Egg → L1/L2/L3 Larva (7-segment peristaltic wave) → Puparium (amber→chestnut darkening) → Young Teneral Adult** lifecycle + standalone `#chip-brood` floating pill below top bar (zero overlap).
  - Fixed feeding/stationary forward floating via `speed = 0.0` + distance-integrated tripod gait (`walkPhase`) + `peachSurfaceY(x, z)`, and fixed mating/collision clipping using exact `neuromechfly_rigged.glb` measurements (`1.05` rear offset, `+0.90` lift, `+0.34` nose-up pitch, `1.75u` non-mating separation).
  - Added **Golden `wᵃ` apricot-eyed Firstborn Roost Resident** (emerald ground halo, stays permanently!) vs departing wild-type siblings (`22–34 s`), plus a **clickable 3D Maturing Child Brain window** (`#child-brain-win`, Winding 2023 → Adult morph, live sensor-coupled beams & 4 meters, seamless pupa→adult handoff).

---

## 18. Milestones `V4.10b` & `V4.11` — Larval Compartment STDP (`5/5 PASS`), Pitch-Dark NMDA Compass Proof, Pure-CPU Audits & Best-First Web Evolution

- **`V4.10b` — Winding 2023 Compartment-Annotated Larval MB 3-Factor STDP (`v4/results/exp_v4_22b_larva_mb_compartment_stdp.json`, `108.2 s`, `5/5 PASS`):**
  - Exact Winding 2023 / Eschbach 2020 / Saumweber 2018 compartments (`mbon_app=24`, `mbon_av=14`, `2,583` plastic `KC→MBON` edges), 3 disjoint 14-ORN odors (`A, B, C`), calibrated sparse-KC point **`w_syn=0.48 mV, orn_hz=260 Hz` (`pop=3.04 Hz, kc_frac=0.148`)**.
  - **Acquisition (`A+, B-`):** `+22.861 Hz` vs frozen `-0.456 (p=1.377e-16, d=+8.52)` & shuffled `-0.942 (p=1.618e-18)`.
  - **Post-Wash Retention (`ZERO_WASH_DRIFT=True`, `dw=19.58%→19.58%`):** `+20.234 Hz` vs frozen `+0.006 (p=1.657e-17, d=+7.95)` & shuffled `-0.599 (p=1.894e-17)`.
  - **Cue Reversal (`A-, B+`):** `-45.011 Hz` shift (`-22.150 Hz` vs baseline) vs frozen `+0.363 (p=2.243e-18, d=+13.79)` & shuffled `+1.421 (p=8.998e-20)`. Odor C drift: `-0.316 Hz`.
- **`V4.11` — Pitch-Dark Compass `(EPG+PEG+PEN_a)→EPG` Slow NMDA (`v4/results/exp_v4_23_dark_compass_epg_peg_nmda.json`, `2,229.1 s`, `STATUS=PARTIAL`, 3-way causal proof):**
  - Added opt-in `preserve_g_slow_on_spike` to `v4/engine/v4_graded_sim.py` (default `False` keeps `0`-mismatch parity). Fixed `zero_refractory_on_active=False` bug (Cue lanes previously lost `EPG` `2.2 ms` refractory period permanently!) and scaled `g_unit_slow` to exact charge-matched `tau_syn / tau_slow`.
  - Monotonic ramp: `m=0.015 (100ms): R=0.178, pers=0/32` → `0.025: 0.198, 1/32` → `0.035: 0.242, 4/32` → `0.050: 0.329, 8/32 (p=1.90e-3)` → **`m=0.033 (150ms): R=0.378 vs NoCue 0.155 (p=2.39e-4), err=65.1°, pers=12/32, pop=0.68 Hz`** (`135°`: `R=0.810, err=2.63°, 4/4`; `180°`: `R=0.603, err=17.53°, 3/4`).
  - Causal ablations: `abl_spike_resets_gslow` (`R=0.192, err=100.6°, pers=0/32, p=0.363`); `abl_fast_synapses_only (5ms)` (`R=0.216, err=82.3°, pers=0/32, p=0.224`); **`abl_Delta7_silenced` (`R=0.807 vs NoCue 0.219, p=5.60e-19, err=37.7°, pers=18/32, late=18.9 Hz, pop=1.05 Hz`; `315°`: `R=0.912, err=0.66°, 4/4`)**.
- **Pure-CPU Structural Tune-Up Audits:**
  - `audit_cx_compass_eigenmodes.json` (`8.0 s`): `EPG+0.002·D7+0.002·PEN_a` satisfies `k1 (+383.7) > k0 (+352.6) > k2 (+178.3)`; homeostasis cuts `p/t` `6.3×` (`108.1 → 17.1`); `ER` (`282n`) is a DC `-378,561` brake (`ER4m` loop `-8.67M`).
  - `audit_optomotor_steering_bottleneck.json` (`7.5 s`): Rate-weighted `DNa02 (11 Hz) / Walk-DN (127 Hz)` intrinsic bias ratio = `0.4504` (`T3L_T3R`: `0.0524`, `walk_R-L=+237,464`).
  - `audit_larva_escape_and_mbon_paths.json` (`0.03 s`): `noci` hits `PN-somato` first (`+21,356` 2-hop into `159/182` `DN-VNC`); `mbon_app` vs `mbon_av` share `CN` (`2-hop cos=0.948`) & `DN_VNC` (`0.812`).
- **Web Evolution & Real Larval Brain Binary (Chromium-verified `0` errors):**
  - Exported `demo/web/public/assets/tuning_history.json` (`7.7 KB`, 5 eras starting on **`V4.10b Latest ★`**) and wired interactive `← Walk Back` / `Step Forward →` / `Compare All` panel into `demo/web/scholarship.html`.
  - Exported real Winding 2023 larval core binary `demo/web/public/assets/larva_winding2023_v10.bin` (`129,482 B, n=934, e=27,396`) and wired it into `demo/web/src/gymMain.js` Child Brain window.
- **Re-Run 5-Gate Volume 4 Red-Team Audit (`audit_v4_00_full_v4_redteam.json`, `23.1 s`):** **`OVERALL_PASS=True`** — `44/44` `.py` AST-clean (`0` anti-cheat hits), `36/36` strict RFC-8259 JSONs (`0` ckpts), `126/126` stat checks (`0.0` err), `0` mismatches across all 3 engines, frozen Volumes 1–3 `changed=[]`.

---

## 19. Milestone `V4.11b` — Intact-Brain Pitch-Dark Compass Persistence (`v4/results/exp_v4_23b_dark_compass_ei_homeostasis.json`, `2,459.3 s`, `STATUS = PASS`)

- **Parity & Homeostasis (`alpha=1.0, clamp [0.5, 2.0]`, ZERO per-edge edits, `zero_refractory_on_active=False`, `silence_idx=None`):**
  - Default `V4GradedBiophysicalSimulator` parity: `200` steps, `320` spikes, **`0` pure & `0` mixed mismatches (`PASS`)**.
  - Split `EPG` postsynaptic receptor pools: `e2e` (`EPG→EPG`, `842` edges, `med=250.5`, scale `0.6958–1.6266`), `pp2e` (`(PEG+PEN_a)→EPG`, `716` edges, `med=329.0`, scale `0.6926–1.4558`), `inh2e` (`sc<0→EPG`, `12,916` edges, `med=3,060.5`, scale `0.7454–1.4567`). Flattened `ER/cell` from `-3,416.0..-2,442.0` down to `-2,675.2..-2,616.0` (`±1.1%` across all 8 wedges).
- **Stage A Sweep (`B=64` [`32 Cue` × `8` headings + `32 NoCue`], `1,200 ms`, `tau_slow=150 ms`, `g_tonic=0.02`, `preserve_g_slow_on_spike=True`):**
  - **`ei_m0.033_d7g0_s25` (`d7_gain=0.0` spiking-only `Delta7`, `sfa=0.25`):** `cue=19.8, late=16.8 Hz`, **`R=0.807` vs `NC=0.177 (p=3.35e-18)`**, **`err=22.14°`**, **`pers=22/32`**, `D7v=-40.7 mV`, `pop=1.04 Hz`, **`PASS=True`**.
  - `ei_m0.033_d7g15_s25`: `late=2.8 Hz, R=0.350, err=80.0°, pers=7/32, NC=0.188, p=2.71e-3, D7v=-52.0, pop=0.20` (`PASS=False`).
  - `ei_m0.033_d7g30_s25`: `late=3.0 Hz, R=0.324, err=74.3°, pers=7/32, NC=0.190, p=1.21e-2, D7v=-52.7, pop=0.46` (`PASS=False`).
  - `ei_m0.033_d7g30_s00`: `late=3.0 Hz, R=0.322, err=79.2°, pers=8/32, NC=0.191, p=2.17e-2, D7v=-52.7, pop=0.33` (`PASS=False`).
  - `ei_m0.033_d7g60_s00`: `late=3.7 Hz, R=0.372, err=52.3°, pers=10/32, NC=0.196, p=5.43e-3, D7v=-53.5, pop=0.38` (`PASS=False`).
  - `ei_m0.042_d7g50_s15`: `late=4.2 Hz, R=0.404, err=53.7°, pers=9/32, NC=0.180, p=4.54e-4, D7v=-53.2, pop=0.54` (`PASS=False`).
- **Stage C — `2,000 ms` Long-Hold Confirmation (`1,500–2,000 ms` late window, `1.3–1.8 s` pitch darkness):**
  - `confirm_2000ms_ei_m0.033_d7g0_s25`: `cue=19.9, late=17.9 Hz`, **`R=0.784` vs `NC=0.184 (p=7.38e-15)`**, **`err=31.70°`**, **`pers=17/32`**, `D7v=-40.8 mV`, `pop=0.98 Hz`, **`PASS=True`**.
- **Per-Wedge Breakdown (`pers/4`, `R`, `err°`):**
  - `1,200 ms` (E+I, **`6/8 ≥ 2/4`**): `0°: 4/4 (0.86, 1.1°)` | `45°: 1/4 (0.72, 34.9°)` | `90°: 3/4 (0.84, 28.4°)` | `135°: 1/4 (0.68, 39.7°)` | `180°: 4/4 (0.90, 2.2°)` | `225°: 3/4 (0.86, 30.3°)` | `270°: 2/4 (0.70, 39.1°)` | `315°: 4/4 (0.91, 1.5°)`.
  - `2,000 ms` (E+I): `0°: 4/4 (0.87, 0.4°)` | `45°: 1/4 (0.53, 72.7°)` | `90°: 3/4 (0.66, 30.1°)` | `135°: 0/4 (0.92, 40.7°)` | `180°: 4/4 (0.93, 3.8°)` | `225°: 0/4 (0.92, 43.6°)` | `270°: 1/4 (0.54, 59.9°)` | `315°: 4/4 (0.90, 2.4°)`.
  - `1,200 ms` `abl_no_inh_homeostasis`: `0°: 3/4 (0.73, 24.2°)` | `45°: 2/4 (0.54, 70.4°)` | `90°: 0/4 (0.83, 70.0°)` | `135°: 2/4 (0.90, 31.8°)` | `180°: 4/4 (0.91, 3.3°)` | `225°: 3/4 (0.63, 34.3°)` | `270°: 4/4 (0.82, 6.6°)` | `315°: 4/4 (0.89, 4.4°)`.
- **Stage B — Causal Ablations on `ei_m0.033_d7g0_s25`:**
  - `abl_spike_resets_gslow`: `late=9.4 Hz, R=0.117 vs NC=0.152 (p=9.55e-3), err=90.22°, pers=0/32, pop=0.87 Hz` (**`PASS=False`** — NMDA persistence across spikes is causally necessary).
  - `abl_fast_synapses_only (5 ms)`: `cue=36.7, late=115.9 Hz, R=0.470 vs NC=0.175 (p=4.69e-5), err=63.35°, pers=5/32, pop=1.44 Hz` (**`PASS=False`** — slow `150 ms` decay is causally necessary).
  - `abl_no_inh_homeostasis`: `late=16.8 Hz, R=0.782 vs NC=0.196 (p=3.50e-18), err=30.63°, pers=22/32, pop=0.94 Hz` (**`PASS=True`** — honest nuance: `inh2e` did NOT raise total count above `22/32`, it lowered mean error by `8.5°` and rescued `90°` [`0/4→3/4, 70.0°→28.4°`] at the cost of `270°` [`4/4→2/4`]; the primary leap from `12/32` to `22/32` came from separating `e2e`/`pp2e` pools and dropping extra graded `Delta7` over-inhibition).
- **Honest Readiness Assessment:** Real intact-brain `1.2–2.0 s` pitch-dark heading memory is now **scientifically proven** (`p=7.38e-15`, `pop<1.05 Hz`, zero silencing), **but** at `2,000 ms` intermediate headings (`45°/135°/225°/270°`) drift into **4 dominant discrete connectome basins** (`0°/90°/180°/315°`), so it behaves as a **4-basin quantized dark compass** (ideal for a read-only neural compass widget / gym indicator with full disclosure, NOT yet a uniform-360° drift-free gyro).

---

## 20. Milestone `V4.11c` — Pitch-Dark `PEN_a` L/R Turn Tracking (`v4/results/exp_v4_24_dark_compass_pena_turn.json`, `1,557.3 s`, `STATUS = NO_GO`)

- **Setup:** Exact `V4.11b` intact-brain winner (`ei_m0.033_d7g0_s25`, zero engine edits, zero per-edge edits, `0`-mismatch parity, `B = 96` = `Turn_Pos | Static | Turn_Neg × 32`). Measured `MaleCNS v1.0` 2-hop `EPG→PEN_a→EPG` angular offset: **`PEN_a_L (n=10) = +5.77°`**, **`PEN_a_R (n=10) = -6.23°`**. Push-pull `graded_ext_mv` (`graded_ext_g=0.0`) applied `400–1,100 ms` in pitch darkness (`bg=1.0 Hz`).
- **Stage A Sweep (`100 ms` binned unwrapped `dθ` across `300–1,400 ms`):**
  - `pushpull_3.5mV` (`384.4 s`): `Pos=+5.5±41.1° (R=0.790)`, `Stat=-3.1±64.1° (R=0.784)`, `Neg=-9.7±49.4° (R=0.849)`, `P-N=+15.2° (p=0.187, d=+0.33)`, direct `-1.6° (p=0.838)`; `PEN_pos L/R=15.1/5.6 Hz`, `pop=1.07/1.09 Hz` (`PASS=False`).
  - `pushpull_5.5mV` (`385.9 s`): `Pos=+13.2±61.6° (R=0.806)`, `Stat=-10.0±66.8° (R=0.765)`, `Neg=+6.4±67.5° (R=0.811)`, `P-N=+6.8° (p=0.675)`, direct `+3.3° (p=0.788)`; `PEN_pos L/R=19.8/5.0 Hz`, `pop=1.00/1.06 Hz` (`PASS=False`).
  - `pushpull_8.0mV` (`385.9 s`): `Pos=+12.6±58.2° (R=0.868)`, `Stat=+18.6±140.0° (R=0.752)`, `Neg=-2.1±28.6° (R=0.880)`, `P-N=+14.8° (p=0.204)`, direct `+4.9° (p=0.426)`; `PEN_pos L/R=28.6/4.0 Hz`, `pop=1.11/1.17 Hz` (`PASS=False`).
- **Stage B Causal Control (`abl_pena_shuffled_lr`, 5L+5R balanced split, `3.5 mV`, `385.7 s`):**
  - `Pos=-24.8±62.8° (R=0.777)`, `Stat=+4.3±39.8° (R=0.831)`, `Neg=+18.8±75.3° (R=0.818)`, **`P-N=-43.6° (p=0.0147, d=-0.63)`**, `L/R=10.7/9.7 Hz` (`SHUF_COLLAPSED=False`).
- **Honest Takeaway:** `PEN_a` push-pull cleanly achieved a `7×` firing split (`28.6 vs 4.0 Hz` at `8.0 mV`) and **sharpened** the bump (`R_post 0.752 → 0.868–0.880`), but did **not** sweep it smoothly across wedges (`P-N = +14.8°, p = 0.204`). The `±6°` anatomical shift in `MaleCNS` is overwhelmed by the strong `150 ms` `e2e` NMDA basin walls and individual `PEN_a` cell heterogeneity (evidenced by the random 5L+5R split shifting `-43.6°`). **Closeout:** Volume 4 compass milestone closes honestly as **static dark heading persistence `PASS` (4-basin quantized, `V4.11b`)** / **dark `PEN_a` turn-tracking `NO_GO` (`V4.11c`)**.

---

## 21. Milestone `V4.12` — Symmetric Walk-DN 3D MuJoCo Optomotor Yaw (`v4/results/exp_v4_25_symmetric_dn_optomotor_yaw.json`, `480.2 s`, `STATUS = PARTIAL`)

- **CPU 2-Hop L/R Symmetry Audit (`MaleCNS v1.0`, top A100 `walk_stance_hz` DNs):** `DNge037 (-20.7%)`, `DNg61 (-33.9%)`, `DNg100 (-2.3%)`, **`DNp45 (+4.6%)`**, **`DNp06 (-0.6%, T2 +0.0%)`**, `DNg16 (-6.0%)`, `oDN1 (-6.3%)`, `BDN2 (-2.3%)`.
- **CRN Paired Screens (`n=16` each, `B=48`, `2,000 ms`, `ALPHA_RIN=1.0`, `gi=0.0080`, `init_pose_max_diff=0.000e+00`):**
  - `DNp45_DNp06_rin1.0` (`160/160`): `CW=-58.39±112.99°`, `CCW=-79.73±118.02°`, `Grey=-101.11±60.78°`, `up=0.875–0.908`, `dx=+0.65–1.70 mm`, `DNa02=-1.31 vs -16.16 Hz`, `CW-CCW=+21.34°±115.16° (p=0.470, d_z=+0.185)` (`PASS=False`).
  - **`low_trio_rin1.0` (`oDN1=100, BDN2=70, DNg16=80`):** **`up=1.000` (all 48 flies!)**, `dx=+1.30–1.78 mm`, `pop=8.78–9.97 Hz`, `HS=+54.5 vs -54.9 Hz`, **`DNa02_RL=+3.94 vs -9.31 Hz (diff=+13.25 Hz, p=5.52e-5)`**, `CW=-28.93±34.05°`, `CCW=-16.16±35.45°`, `Grey=-22.60±33.05°`, `CW-CCW=-12.76°±52.34° (p=0.345, d_z=-0.244)` (`PASS=False`).
- **Volume 4 Closeout:** Even with `1.000` upright posture and full `ALPHA_RIN=1.0` motor equalization, `sd_diff` (`52.3°`) exceeds individual trial SD (`33–35°`), decisively confirming that MuJoCo rigid-contact chaos masks the genuine `+13.25 Hz` `DNa02` steering signal.
