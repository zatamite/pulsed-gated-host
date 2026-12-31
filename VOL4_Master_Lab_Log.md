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
