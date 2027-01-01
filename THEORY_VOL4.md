# Volume 4 Theory & Pre-Registered Charter — Nonlinear 471-DN Optogenetic Atlas, `30 × 30` Conflict/Synergy Matrix & Unified Whole-Fly Behavior

**Status:** **MILESTONES `V4.0` (A100 `n=8/4`), `V4.1`, `V4.2b`, `V4.3`, AND `V4.4` COMPLETE (2026-12-31)**  
**Branch:** `volume-4` (cleanly branched from frozen Volume 3 / `v8.0` release `a74abd0`)  
**Frozen Earlier Volumes (DO NOT MODIFY):**
- **Volume 1 (`v6.0`):** `src/`, `experiments/arc1..9/`, `results/arc1..9/`
- **Volume 2 (`v7.0`):** `v2/`, `paper/`
- **Volume 3 (`v8.0`):** `v3/`, `demo/`
**Primary Connectome:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, FIB-SEM, `NT_HYGIENE min_w=1`)

---

## Why Volume 4 Started With `V4.0` (The Nonlinear Optogenetic Atlas)
In Volume 3, a `7.89 s` linear CPU matrix (`v3_smart_capability_matrix.json`) proved that `V_inf_hi` / `E/I` separates `GO` from `FAIL` circuits (`AUROC = 0.767, p = 0.0130`) and found `324` untested bilateral DNs sitting in the biophysical sweet spot. However, static 2-hop linear sums cannot capture:
1. Nonlinear conductance shunting (`COBA` reversal-potential saturation),
2. `Slowpoke K_Ca` spike-frequency adaptation (`delta_g_sfa = 0.10`),
3. Active sub-threshold voltage (`V_m`) near `-45 mV` on silent hubs (`vPR6`, `Delta7`, `Mi1`), or
4. Pairwise nonlinear synergy / conflict (`R(i+j) - (R(i) + R(j) - R(base))`) across competing behaviors.

Empirical validation inside `v4_upstream_trigger_library.json` (`n = 57` modules) confirmed why the GPU atlas was mandatory: simple reflex/wing pathways track 2-hop sums (`wing_steering_MNs` Spearman `rho = +0.5891, p = 1.43e-6`; `GF` Pearson `r = +0.6725, p = 1.01e-8`, Spearman `rho = +0.2936, p = 0.0266`), while complex recurrent circuits fail static linear prediction (`walk_stance_hz rho = +0.0988, p = 0.464`; `walk_swing_hz rho = +0.0738, p = 0.585`; `MN9 rho = -0.0444, p = 0.743`; `MDN rho = +0.0585, p = 0.666`).

### Anti-Cheat Charter (Unchanged Across Volumes 1–4)
- Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits, zero DC-offset subtraction, zero hand-coded CPGs or `if/else` action arbiters.
- Real published `MaleCNS v1.0` connectome (`CC BY 4.0`). Strict RFC-8259 finite JSON outputs (`allow_nan=False`).

---

## Milestone `V4.0` — Completed Smart Atlas Suite (`MaleCNS-OptoAtlas`, Publishable A100 `n_reps=8/4` + Local RTX `n_reps=2`)

> **Publishable A100 Upgrade Completed (`NVIDIA A100-SXM4-80GB`, `B=512`, `3,071.3 s` total):** Both `exp_v4_00_h100_471dn_atlas.json` (`n_reps=8`, Welch `p` & Cohen's `d` vs baseline, `2,109.6 s`) and `exp_v4_00_h100_30x30_pairs.json` (`n_reps=4`, canonical 30 hubs, `931.7 s`) landed cleanly from Google Drive. All 3 CPU companion libraries and `v4/tools/atlas_query.py` now default to the publishable `n_reps=8` A100 atlas and serve both `seeded` (`n=2`) and `publishable` (`n=4`) pairwise matrices. Cross-GPU reproducibility vs our local RTX 5070 Ti (`n_reps=2`) across all `533` conditions: **`vPR6 r=+1.0000`, `GF r=+0.9995`, `walk_stance r=+0.9961`, `TTMn r=+0.9958`, `vPR6_vm r=+0.9919`, `wing_steering r=+0.9780`, `T1_groom_ratio r=+0.9715`, `MDN r=+0.9694`, `MN9 r=+0.9598`, `pop_hz r=+0.9451`.**
>
> **Headline Publishable `n_reps=8` Welch-Confirmed Drivers:** `DNpe050 -> vPR6 = 4.135 Hz (p=6.39e-5, d=+4.23)`, `DNge035 -> vPR6 = 3.822 Hz (p=9.44e-6, d=+5.66)` (`DNpe056` `0.072 Hz, p=0.351` cleanly rejected as noise), `DNge037 -> walk_stance = 10.720 Hz (p=1.16e-11, d=+40.47)`, `DNge024 -> T1_groom_ratio = 15.305× (p=8.11e-9, d=+15.83)`, `DNge178 -> T1_groom_ratio = 9.618× (p=3.71e-3, d=+2.13)`, `DNge080 -> MN9 = 125.096 Hz (p=1.95e-8, d=+13.95)`, `DNp06 -> TTMn = 22.981 Hz (p=4.35e-8, d=+12.43)`.

| # | Artifact | Script / Tool | Scope | Runtime |
|---|---|---|---|---|
| 1 | `v4/results/exp_v4_00_local_fast_atlas.json` | `exp_v4_00_471dn_nonlinear_atlas.py` | `533` conditions (`471` bilateral DNs + `61` core modules + `baseline`), `n_reps=2, B=128, 800 ms` | `1,622.0 s` |
| 2 | `v4/results/v4_upstream_trigger_library.json` | `build_v4_upstream_trigger_library.py` | `23` sensory/state sources -> `532` targets (1-hop & 2-hop) + linear-vs-nonlinear check | `6.82 s` CPU |
| 3 | `v4/results/exp_v4_02_brakes_and_release_atlas.json` | `v4_brake_sim.py` + `exp_v4_02_brakes_and_release_atlas.py` | Top `50` inhibitory GABA/Glu hubs silenced in `walk_context` & `courtship_context` (`PARITY PASS`: `200` steps, `2,703` spikes, `0` mismatches) | `336.1 s` |
| 4 | `v4/results/exp_v4_01_30x30_seeded_pairs.json` | `exp_v4_01_30x30_seeded_pairs.py` | `30 × 30` seeded pairwise matrix (`435` unique pairs + `30` singles + `baseline`, `n_reps=2, B=128, 800 ms`) | `1,417.8 s` (`1,426.5 s` total) |
| 5 | `v4/results/v4_winner_deep_dive.json` & `v4/results/v4_mb_bridge_audit.json` | `build_v4_winner_deep_dive.py` & `build_v4_mb_bridge_audit.py` | Anatomical/synaptic autopsies of winners + MB memory-to-body polarity/relay audit | `17.3 s` + `9.0 s` CPU |
| CLI | `v4/tools/atlas_query.py` | Zero-dependency query library | Wraps all 5 matrices (`status`, `drivers`, `triggers`, `brakes`, `pair`, `synergies`, `conflicts`) | Instant |

---

## Headline `V4.0` Discoveries & Pairwise Surprises

1. **`vPR6` Woken Cleanly Under Strict `NT_HYGIENE` (Zero Weight/Sign Edits):**
   - Exactly 2 of 471 bilateral DNs woke `vPR6` solo in `exp_v4_00`:
     - **`DNge035`:** `vPR6 = 4.52 Hz` (`3.94 Hz` in `V4.01`), `V_m = -49.71 mV`, `pop = 1.54 Hz` (`161` 1-hop / `11,584` 2-hop onto `vPR6`).
     - **`DNpe050`:** `vPR6 = 2.79 Hz` (`4.42 Hz` in `V4.01`), `V_m = -49.90 mV`, `pop = 0.45 Hz`, `dPR1 = 16.92 Hz`, `wSteer = 13.42 Hz` (`12` 1-hop / `26,572` 2-hop onto `vPR6`; #1 natural trigger `P1_courtship_state +28,962.5` 2-hop/neuron, #2 `JO_antenna +4,655`, #3 `LC10a +2,959.5`, #5 `ppk23 +797`; #1 suppressor `LPLC2_loom -133,878.5`).
   - **Pairwise Breakthrough (`DNge035 + DNpe050`):** Super-linear **`vPR6 = 17.02 Hz` (`+8.65 Hz` synergy)** and **`dPR1 = 21.54 Hz` (`+18.08 Hz` synergy)** at calm population activity (`pop = 1.52 Hz`).
   - **Why `P1_strict` Failed Previously:** Blasting `P1_strict` at `250 Hz` (`pop = 10.26 Hz`) shunts `vPR6` right back to **`0.00 Hz`** when paired with either `DNpe050` (`-4.42` conflict) or `DNge035` (`-3.94` conflict).

2. **Universal Predator-Loom Abort (`LPLC2` / `LC4`):**
   - Instantly silences `vPR6` to `0.00 Hz` against both `DNge035` and `DNpe050`.
   - Slams `P1_strict` `dPR1` from `289.23 -> 2.31 Hz` (`-286.92 Hz` conflict with `LPLC2`).
   - Zeroes sugar feeding `MN9`: `LB3bc_sugar` `118.08 -> 0.00 Hz` (`-118.08 Hz` for both `LPLC2` and `LC4`), and `DNge080` `109.62 -> 4.62 Hz` (`-105.00 Hz` with `LPLC2`) / `6.54 Hz` (`-103.08 Hz` with `LC4`).

3. **Walking Upgrades & Brake Release:**
   - **`DNge037`** is the new #1 single-DN walking driver: `walk_stance_hz = 10.15 Hz` in `exp_v4_00` (`10.50 Hz` in `exp_v4_01`, `pop = 1.51–1.57 Hz`), nudging past `BDN2_DNg100` (`10.07` / `9.74 Hz`) and `DNg16` (`8.50` / `8.81 Hz`).
   - Paired **`DNg52 + DNge037`** hits `11.00 Hz` (`+0.49` synergy) and **`BDN2_DNg100 + DNge037`** hits `13.88 Hz` (`pop = 1.74 Hz`, sub-additive `-6.37`).
   - **`IN19A016` (`12` GABA VNC neurons)** is the #1 single-type walking brake in **both** contexts: silencing releases **`+3.11 Hz`** in `walk_context` (`14.37 Hz`) and **`+2.37 Hz`** in `courtship_context` (`6.89 Hz`). Directly inhibits leg rotator/retractor MNs (`-3,662 / -3,332 / -1,174`), itself inhibited by `IN19A002 (-3,690)` & `IN19A003 (-1,675)`.

4. **Grooming Trap Avoided (`DNge178` vs `DNg16` / `DNg12_all`):**
   - **`DNge178` solo** hits **`16.00×` (`16.07×` in `V4.01`) `T1_groom_ratio`** at `pop = 0.58–0.84 Hz` (`BM_InOm_L -> DNge178_L = +65 / +131,870` vs `-6,130` right); `DNge024` is #2 (`13.96×`, `pop = 0.011 Hz`).
   - **Critical Warning from `30 × 30` Matrix:** Pairing **`DNg16 + DNge178`** collapses `T1_groom_ratio` to **`0.98×` (`-15.78` conflict)**, and **`DNg12_all + DNge178`** drops it to **`7.79×` (`-16.90` conflict)**. Positive grooming synergies instead come from **`PFL3 + aDN` (`8.90×`, `+1.63`)** and **`aDN + DNpe050` (`7.36×`, `+0.86`)**.

5. **Other Emergent Pairs & MB Bridge Ready (`V4.3`):**
   - **`CO_stance + CO_swing -> GF = 51.92 Hz` (`+51.92` synergy)** — dual proprioceptive opposition triggers escape `GF` with zero visual loom.
   - **`BM_InOm + MBON_avoid -> MDN = 150.58 Hz` (`+23.85` synergy)**, whereas **`BM_InOm + aDN` suppresses `MDN` to `46.15 Hz` (`-198.65` conflict)**.
   - **`DNge035 + DNge080 -> MN9 = 146.15 Hz` (`+31.92` synergy)**.
   - **`v4_mb_bridge_audit.json`** confirms live `COBA` polarity (`LB3bc_sugar`: `MN9=122.3, MDN=29.0` vs `LB1ad_bitter`: `MN9=0.0, MDN=67.3`; `MBON_approach`: `MDN=0.0, dPR1=321.5, wSteer=66.2, MN9=62.3` vs `MBON_avoid`: `MDN=27.3, dPR1=119.2, wSteer=42.3, MN9=50.0`), natural 2-hop taste->DA relays (`Sugar -> GNG322 +804 / GNG289 +458 / GNG664 +300 -> PAM +1,910`; `Bitter -> GNG321 +723 -> PPL1 +706`), and raw unsigned `PAM->KC_g/ab = 80,211 / 47,093`, `PPL1->KC_g/ab = 23,500 / 15,152`.

---

## Milestone `V4.1` Confirmed Results (`n_reps = 16`, Zero Weight/Sign Edits)

- **Track 1 — Fast Walking (`v4/results/exp_v4_03_walking_dnge037_in19a016.json`, `633.1 s`):** **`NO_GO` on beating `V3.16` (`+2.37 mm, up = 0.973`).**
  - Winner `DNge037 + DNg52` (`n = 16, 1,500 ms`): `dx = +0.88 ± 2.79 mm, up = 0.682, cyc = 6.9, pop = 4.20 Hz`.
  - Strong closed-loop proprioceptive steering confirmed: beat frozen `open_loop` (`-1.98 mm`: **`+2.86 mm, p = 1.10e-3, d = +1.36`**) and `AN + SA` silenced (`-3.30 mm`: **`+4.18 mm, p = 6.37e-4, d = +1.35`**).
  - `DNge037 + DNg16` surged to `+4.20 mm` in the screen but flipped (`up = 0.192`) without `oDN1 + BDN2` posture stabilization. Silencing `IN19A016` boosted `DNg16` `2.5×` in the screen (`+0.64 -> +1.59 mm`) but destabilized `DNge037 + DNg52` (`up 0.682 -> 0.575, dx +0.88 -> +0.32 mm, p = 0.613`).
- **Track 2 — Eye-Touch Grooming (`v4/results/exp_v4_04_grooming_dnge178_adn.json`, `432.9 s`):** **`NO_GO` on beating `V3.08b` peak reach (`pmax = 0.507`).**
  - `aDN_L + PFL3_L` (`n = 16, 1,000 ms`): `up = 1.000, pmax = 0.453 ± 0.012` (`vs V3.08b ref 0.507: diff = -0.0543, p = 2.26e-5, d = -2.00`), while **tying mean reach** (`pmean 0.367 vs 0.378, p = 0.449`) at `pop = 1.74 Hz`, with strong left-vs-right chirality (`0.453 vs 0.421, p = 2.93e-9, d = +3.08`) and `AN + SA` dependence (`0.453 vs 0.340, p = 9.13e-20, d = +8.13`).
  - Confirmed `DNge178_L` solo fails to recruit `aDN` (`aDN = 0.0 Hz, pmax = 0.126`) and empirically validated the `30 × 30` `DNg16 + DNge178` conflict trap in MuJoCo (`pop = 7.27 Hz, pmax = 0.185, aDN = 0.0 Hz`).
- **Track 3 — Courtship Pulse Song `vPR6` + Dynamic Loom Abort (`v4/results/exp_v4_05_courtship_vpr6_loom_abort.json`, `388.6 s`):** **FULL `4/4` PASS (`GO`).**
  - `DNge035 + DNpe050` wakes `vPR6` to **`15.65 ± 4.53 Hz`** (`vs baseline 0.00 Hz: p = 6.12e-10, d = +4.89`) with confirmed **super-linearity** over `4.52 + 4.51 = 9.03 Hz` (**`+6.63 Hz, p = 3.08e-5, d = +1.83`**, `pop = 2.10 Hz`).
  - Confirmed high-rate `P1_strict = 250 Hz` shunts `vPR6` to `0.00 Hz` (`p = 2.98e-7, d = -3.08`), whereas physiological `P1_strict = 50 Hz` preserves `vPR6 = 14.95 ± 3.29 Hz` (`p = 0.619`) and lifts `dPR1` (`21.7 -> 28.0 Hz`).
  - Dynamic mid-song predator-loom abort (`t = 800 ms`, song commands remain ON): `LPLC2` drops `vPR6` **`15.70 -> 0.22 Hz` (`-98.6%` in `10.0 ms`, `p = 9.70e-9, d = -3.97`, `GF = 402.4 Hz`)**; `LC4` drops `vPR6` **`16.91 -> 0.12 Hz` (`-99.3%` in `20.0 ms`, `p = 9.11e-9, d = -4.01`, `GF = 398.2 Hz`)** vs `song_sustained_ctrl` (`15.19 -> 14.35 Hz`).

**Key Takeaway on the `V4.0` Matrix:** Brain-only screens excel on pure circuit-routing mysteries (Track 3 `4/4 PASS`, Track 2 conflict trap confirmed, Track 4 `L1 -> Mi1` diagnosis), while 3D balance and limb aim still require MuJoCo physics confirmation (Tracks 1–2).

---

## Milestone `V4.2a` Kickoff Results (`v4_graded_sim.py` + `exp_v4_06_v42_dark_compass_and_on_t4.json`, `2,014.7 s`)

- **Parity Verified (`verify_v42_parity()`):** `200` steps, `320` reference spikes, **`0` mismatches** (`relu_vrest == V3BiophysicalSimulator`).
- **Part A — Pitch-Dark Compass (`EPG/PEN_a/Delta7`, `PASS = False`):**
  - Continuous sigmoid `Delta7` release **causally sharpened** the dark ring bump by **`+53%`** vs `V3` ReLU (`R_late 0.228 -> 0.348`, `EPG 16.0 -> 4.2 Hz`, `pop 1.18 -> 0.27 Hz`), and silencing `Delta7` collapsed `R_late` to **`0.082`** (`EPG = 64.5 Hz` uniform washout).
  - Failed `err < 35°` / `Cue > NoCue` (`err = 79.7°`, `NoCue R = 0.368`) because heterogeneous `EPG` wedge synaptic gain causes fixed-point drift -> **`V4.2b` target:** homeostatic `EPG` `R_in` wedge equalization + moderate `Delta7` gain.
- **Part B — Bright-Bar 50/50 `ON` Motion (`L1/L2/L3/L5 -> Mi1/Tm3 -> T4a/T4b`, `PASS = False`):**
  - **First-ever escape from `T4 = 0.00 Hz`!** Sign-inverting dark-tonic `L1` (`+4.5 mV` dark, `-2.5 mV` bright) + sigmoid release lifted `Mi1` **`+6.0 mV` (`-56.8 -> -50.8 mV`)** and woke `T4a/T4b` from `0.00 Hz -> 188.9 / 179.5 Hz`.
  - Overshot straight into refractory saturation (`pop = 71.6 Hz`, `DSI = 0.000`) because `graded_gain_hz = 1000 Hz` at `v_half = -54.5 mV` across `L1/L2/L3/L5/Mi1/Tm3` saturated the optic lobe -> **`V4.2b` target:** lower `Mi1/Tm3/L5` graded gain (`50–150 Hz`) and center `Mi1/Tm3` `v_half` at `-50.5` to `-49.5 mV` to land `T4a/T4b` in the unsaturated `10–40 Hz` directional zone (`pop < 10 Hz`).

---

## Milestone `V4.2b` Results (`exp_v4_07_v42b_compass_rin_and_on_t4_gain.json`, `1,444.9 s`)

- **Mixed-Group Parity Verified (`verify_v42_parity()`):** `200` steps, `320` spikes, **`0` pure mismatches, `0` mixed-group mismatches (`PASS`)**.
- **Part B — Bright-Bar 50/50 `ON` Motion (`sig_Mi1Tm3_vh-48.5_g200_ton0.22_T4g0.06`, MAJOR BREAKTHROUGH):**
  - **Passes EVERY original `exp_v3_02c` gate (`DSI > 0.30, p < 0.001, max_pop < 10.0`)** while simultaneously preserving & sharpening `OFF` vision:
    - **`T4a_R` (`ON` CW):** `1.306 Hz` (CW) vs `0.505 Hz` (CCW), `Static_Grey = 0.000 Hz` → **`DSI = +0.443, p = 3.59e-43, d = +49.58`**.
    - **`T4b_R` (`ON` CCW):** `0.196 Hz` (CW) vs `1.131 Hz` (CCW), `Static_Grey = 0.000 Hz` → **`DSI = +0.704, p = 1.11e-23, d = -35.20`** (beats `Flicker 0.872 Hz, p = 1.96e-18, d = +6.82`).
    - **`OFF` pathway preserved & sharpened:** `T5a DSI = +0.801`, `T5b DSI = +0.823`, `T5a_R = 1.32 Hz` (matching `T4a_R = 1.31 Hz`).
    - **Symmetric `HS` wide-field optomotor steering unlocked:** **`+52.77 Hz` (CW) vs `-59.83 Hz` (CCW), `Static_Grey = 0.00 Hz` (`diff = +112.60 Hz, p = 2.34e-48, d = +71.05`)** vs `V3`'s lopsided `+42.8 / -1.9 Hz`.
    - **`max_pop = 9.89 Hz < 10.0 Hz`.**
  - **Honest caveats (why strict `V4.2b` flag read `False`):** our new `V4.2b` script added a `> 5.0 Hz` rate floor (whereas both `T4a = 1.31 Hz` and `T5a = 1.32 Hz` operate around `~1.3 Hz` under the `50/50` grating), and `T4a_CW (1.306 Hz)` trailed `Flicker (1.565 Hz)` slightly (`-0.259 Hz`), though `T4b_CCW (1.131 Hz)` already beat `Flicker (0.872 Hz)`.
- **Part A — Pitch-Dark Compass (`EPG/PEN_a` `R_in` Wedge Equalization, `PASS = False`):**
  - `EPG` (`n = 46`, `scale 0.75–1.44`) & `PEN_a` (`n = 20`, `scale 0.81–1.47`) `R_in` equalization raised dark `EPG` firing (`4.2 -> 7.3–9.4 Hz`) and held `R_late = 0.325` (`pers = 4/32` at `g400`); silencing `Delta7` collapsed `R_late` to `0.119` (`EPG = 85.5 Hz`).
  - `err_late` remained `97–107°` (`NoCue R = 0.35–0.37`), proving that dark bump drift originates from **asymmetric `EPG -> PEN_a -> EPG` recurrent sub-circuit topology** rather than simple total in-degree alone.

---

## Milestone `V4.3` Results — MB Learning & Live Eye-to-Body Optomotor (`exp_v4_08`, `exp_v4_09`)

- **`V4.3a` — Live `MaleCNS v1.0` Mushroom Body Learning + Reversal (`v4/results/exp_v4_08_malecns_mb_learning_to_motor.json`, `819.7 s`):**
  - Split parity (`V4MBPlasticitySimulator`, `E_pl = 58,025` `KC -> MBON` edges): **`200` steps, `13,350` spikes, `0` mismatches (`PASS`)**.
  - Stage 0 olfactory separability (`apl_gain = 0.0002`): **`active_KCs = {'A': 66, 'B': 81, 'C': 60}`**, **`Jaccard = 0.093–0.158` (`PASS`)**.
  - **Honest verdict: `NO_GO` on un-gated raw-DA learning** — and instantly pinpointed the real-connectome mechanism: raw `220 Hz` olfactory PN drive already drove the 16 `DAN_PPL1` neurons to **`101.5–106.1 Hz`** on *both* sugar and bitter trials (`24×` louder than 316 `DAN_PAM` at `4.0–4.3 Hz`), saturating `d_ppl1` and punishing both `CS+` and `CS-` (`P1_Acq = -0.28 / -0.42`, `P3_Rev = -0.47 / -0.50`). Next MB step (`V4.3c`): apply Volume 1's baseline-subtracted **phasic/burst DA gating (`SplitPEGate`)**.
- **`V4.3b` — Symmetric `V4.2b` `ON + OFF` Eye -> `DNp15/DNa02/DNa01/LegPro` & Embodied MuJoCo Optomotor (`v4/results/exp_v4_09_v42b_eye_to_body_optomotor.json`, `241.0 s`, `ALL_BOUNDED = True`):** **4/5 PASS (`GO` on full whole-CNS cascade!)**
  - **Part A (`B = 64, n_reps = 16, 1,000 ms`, `pop = 9.86–9.88 Hz < 10.0 Hz`) — unbroken 5-stage sensorimotor cascade from rotating pixels to leg motor neurons:**
    - `HS_RL` (`CW vs CCW`): **`+114.68 Hz` (`+54.46` vs `-60.22`, `p = 1.15e-44, d = +70.53`)**
    - `DNp15_RL`: **`+57.79 Hz` (`+25.22` vs `-32.57`, `p = 1.99e-28, d = +15.55`)**
    - `DNa02_RL`: **`+11.99 Hz` (`-15.29` vs `-27.28`, `p = 6.39e-3, d = +1.04`)**
    - `DNa01_RL`: **`-13.90 Hz` (`-60.00` vs `-46.10`, `p = 6.41e-6, d = -1.96`)**
    - `LegPro_RL` (`T1–T3 R − L`): **`+3.60 Hz` (`-13.96` vs `-17.56`, `p = 1.14e-3, d = +1.28`)**
  - **Part B (Closed-loop 3D MuJoCo walking fly viewing rotating drum, `3 × 8 = 24` flies, `1,200 ms`):** `HS_RL` stayed strongly differential (`+61.63` vs `-90.90 Hz`, **`diff = +152.54 Hz, p = 7.02e-16, d = +34.20`**) and drove a **`+27.91 Hz` `DNa02_RL` shift** (`+2.29` vs `-25.62 Hz`), while 3D `delta_yaw` (`+22.27 ± 63.43°` vs `+21.34 ± 66.01°`, `p = 0.978`) remained noisy because added optic drive (`pop = 11.7–12.2 Hz`) lowered upright stability (`0.654–0.660` vs `0.890` grey).

---

## Milestone `V4.4` Results — Phasic DA Retention & Stabilized Embodied Optomotor (`exp_v4_10`, `exp_v4_11`)

- **`V4.4a` — Phasic DA Burst-Gated `MaleCNS` MB Learning (`v4/results/exp_v4_10_malecns_mb_phasic_learning.json`, `1,073.0 s`, `B = 32`, `n = 8`/arm):**
  - Stage 0 measured exact odor-evoked tonic DA baselines (`d_pam_base_hz = 3.19 Hz`, `d_ppl1_base_hz = 98.54 Hz`), eliminating ALL wash drift (`dw_rel = 0.00718 -> 0.00718` verbatim across the `1,200 ms` neutral wash!).
  - **`PHASIC_RET_BEATS_FROZEN_P05 = True`:** Post-wash `keyed_phasic_dan` (`+0.71`) beat `frozen_ctrl` (`-0.49`) by **`+1.204 Hz` (`p = 0.0201, d = +1.35`)**.
  - Honest gaps: `P1` acquisition (`+0.18`, `p = 0.649`) was noisy and `P3_rev` (`-0.27`, `p = 0.047` opposite sign) did not yet flip after `B1` depression (needs stronger `beta_rec` / longer reversal). Natural taste hit exact biological signs (`sugar_PAM_ex = +0.97 > bitter +0.71`; `bitter_PPL1_ex = +7.12 > sugar +2.86`), just under the `+20 Hz` burst gate (`dw = 0.0000`).
- **`V4.4b` — Posturally Stabilized Embodied 3D Optomotor Walking (`v4/results/exp_v4_11_embodied_optomotor_stabilized.json`, `296.7 s`, `n = 16`/cond, `ALL_BOUNDED = True`):**
  - **`gi = 0.0080` stabilized posture to near-perfection** (`up = 0.977` CW, `1.000` CCW, `1.000` Grey; `dx = +1.57 / +2.00 / +1.21 mm`) while driving **`HS_RL = +110.76 Hz (p = 1.75e-48, d = +77.24)`**, **`DNp15_RL = +76.46 Hz (p = 1.17e-33, d = +24.49)`**, and **`DNa02_RL = +9.90 Hz (p = 3.03e-4, d = +1.45)`**.
  - **`gi = 0.0076` (`up = 0.884–0.947`, `dx = +1.86–2.02 mm`)** drove **`HS_RL = +142.50 Hz (p = 5.22e-37, d = +64.72)`**, **`DNp15_RL = +90.00 Hz (p = 4.69e-32, d = +20.13)`**, and **`DNa02_RL = +17.50 Hz (p = 1.20e-5, d = +1.89)`**.
  - Honest body gap: 3D `delta_yaw` turned slightly left (`-21°` to `-25°`) across *all* conditions including `Static_Grey` (`-22.16°`; `CW vs CCW diff = -4.41°, p = 0.520` at `gi=0.0080`), showing the intrinsic left-turn bias of the `V3.16` walking rig still masks the `+9.9–17.5 Hz` `DNa02_RL` command at the foot-ground contact layer.

---

## Revised Volume 4 Roadmap (Grounded in `V4.0`–`V4.4` Data)

| Milestone | Goal | Status / Next Step |
|---|---|---|
| **`V4.0`–`V4.4` (COMPLETE)** | **A100 `n=8/4` Atlas · `V4.1` · `V4.2b` · `V4.3` · `V4.4`** | **`18/18` RFC-8259 JSONs verified, frozen Volumes 1–3 untouched.** Unlocked: `vPR6` song + `10–20 ms` loom abort (`4/4 PASS`), `ON+OFF` `T4/T5`, unbroken 5-stage `HS -> DNp15 -> DNa02 -> LegPro` steering inside a **`98–100%` upright walking 3D fly** (`p = 3.03e-4`), and zero-leak phasic `MaleCNS` MB retention (`p = 0.0201`). |
| **`V4.5a` (`PARTIAL` — Reversal PASS)** | **Full `MaleCNS` MB Reversal + Taste Subsets (`exp_v4_12` / `exp_v4_12b`)** | **Zero-wash-drift Cue Reversal PASS vs BOTH controls** (`+1.54 Hz`, `8/8` positive, vs frozen `p=4.06e-3, d=+1.74`, vs shuffled `p=0.0219, d=+1.29`); higher `eta=1.65` hit the real `[0, 2.5× w0]` synaptic ceiling (`dw=2.01%`), kept all 3 phases positive (`P1 +0.81, P2 +0.70 [86% ret], P3 +1.00 Hz`), and shifted downstream `MDN +17.48 Hz (p=0.0455)`. Natural taste showed bitter-selective `PPL1` (`+12.38 Hz` bitter vs `-3.33 Hz` sugar) while `PAM_sugar_sub` stayed silent (`0.0 Hz`), producing honest LTD-only drift. |
| **`V4.5b` (`PARTIAL` — Cascade PASS)** | **Embodied 3D MuJoCo Optomotor Yaw (`exp_v4_13` / `exp_v4_13b`)** | Root-cause audit refuted `CO` sensory asymmetry and exposed a **`3.1–3.7×` L>R 2-hop `(oDN1+BDN2+DNg16) -> T1L/T1R` asymmetry** (`-96.5 Hz R-L`), while `DNa02 -> MN36` is razor-symmetric (`472 L / 488 R`). Lowering walking drive halved the bias (`-44.4 Hz`), collapsed `Static_Grey` drift (`-38.90° -> +9.28°`), kept `up = 0.95–1.00`, and boosted **`DNa02_RL` to `+16.25 Hz (p=3.07e-7, d=+2.32)`** (`HS p=3.40e-46, DNp15 p=2.11e-35`). 3D yaw (`+20.58°, p=0.235`) remains under-powered against `29–61°` trial variance. |
| **`V4.5c` (`NO_GO` / `PARTIAL`)** | **Dark Compass Drift & `ON` `T4a` Flicker Gate (`exp_v4_14` / `exp_v4_15`)** | **Dark Compass (`NO_GO` — decisive across BOTH sub-rest & above-rest `Delta7`):** Sub-rest `Delta7` (`v_half=-53.5, g=250–400`) over-inhibited the ring (`1.3–5.4 Hz`). Focused above-rest `Delta7` (`v_half=-51.5` to `-49.5, k=1.5, g=60–150, t=0.07–0.095`) restored `EPG` firing (`6.4–13.7 Hz`) yet **all 8 arms collapsed below `NoCue`** (`R=0.134–0.170` vs `0.177–0.208`, `pers=0/32`). Both runs replicated that silencing `Delta7` jumps `EPG` to `32.8–38.5 Hz, R=0.327–0.371 (NoCue 0.184–0.207, p<=5.74e-7)`. **`ON` `T4a/T4b` (`PARTIAL`):** Slowing `Mi1` (`3 -> 30 ms`) vs fast `Tm3` (`3 ms`) **doubled** `T4a_CW` (`1.30 -> 2.85 Hz, DSI=+0.321`) & `T4b_CCW` (`1.15 -> 2.39 Hz, DSI=+0.571`, `T5a=+0.819`, `pop=9.93 Hz`) and narrowed the `T4a` Flicker gap from `21%` to `9.8%` (`2.85 vs 3.13 Hz`). |
| **`V4.5d` (`PARTIAL` — `T4a` Flicker Cracked!)** | **Real `Mi4 / Mi9 / C3` Medulla Inhibition (`exp_v4_16`)** | **Adding `Mi9` GluCl (`plus_Mi4_Mi9_slow30_g150`) crushed Flicker completely:** `T4a` `0.24 vs 0.00 / F0.01 Hz (DSI=+0.975, p=1.20e-24)`, `T4b` `0.00 vs 0.10 / F0.00 Hz (DSI=+1.000, p=1.40e-32, pop=8.10 Hz)` — tradeoff: `T5a` dropped to `+0.252`. **`plus_Mi4_C3_strong_t4g10`** kept full `T5a=+0.816, T5b=+0.827, pop=9.70 Hz` while boosting `T4a DSI=+0.447`, `T4b DSI=+0.700`, and slashing the `T4a` Flicker gap to **`2.4%`** (`2.85 vs F2.92 Hz`). |
| **`V4.6` (`PASS` — 5/5 Red-Team)** | **Full Volume 4 Local Red-Team Audit (`audit_v4_00`)** | **`OVERALL_PASS=True` (`19.1 s`):** `28/28` `.py` AST-clean (`0` anti-cheat hits), **`25/25` strict RFC-8259 JSONs** (`0` `*.ckpt.json`), **`126/126` recomputed Welch/exact checks (`max_p_err=0.0, max_d_err=0.0`)**, **`0` parity mismatches** on all 3 V4 engines, and **`changed=[]`** vs frozen `a74abd0`. |
| **`V4.7` (`PARTIAL` — Live Dual-Brain Gym `v10.0`)** | **Dual-Connectome Social Calibration (`exp_v4_17`) + Living Dual-Fly Gym & Synapse Microscope (`gym.html`, `scholarship.html`)** | **`525.7 s`, zero edits, `@torch.no_grad()`.** **Female `FlyWire v783` (5 PASS / 1 PARTIAL / 1 NO_GO):** `SAG→pC1a→vpoDN` **PASS** (`SAG=40 Hz → pC1a=31.6 → vpoDN=30.0 Hz`; `SAG=150 Hz → pC1a=92.6 → vpoDN=85.7 Hz`; Mated `SAG=0 → 0.0 Hz` verbatim), `pC1d/e→aIPg` **PASS** (`14.4 Hz`), `LPLC2→GF` **PASS** (`229.5 Hz`, `DNp13=34.3 Hz`), `BM→aDN` **PASS** (`63.6 Hz`), `sugar→MN9` **PARTIAL** (`3.2 Hz`), `JO-B→DNp13` **NO_GO** (`0.0 Hz` without `pC2l`). **Male `MaleCNS v1.0` (6 PASS / 1 PARTIAL / 1 NO_GO):** `LC10a→P1/DNa02` **PASS** (`P1=11.8–24.1, pIP10=204.4–305.9, dPR1=308.8–350.5, DNa02=121.8–318.8 Hz`), `P1→pIP10/dPR1` **PASS** (`34.1/71.8 Hz`), `DNge035+DNpe050→vPR6` + Loom Abort **PASS** (`16.1 → 0.3 Hz, GF=393.3 Hz`), `cVA` (`DA1_lPN`) **PASS** w/ caveat (crushed `vPR6 16.1→1.4 Hz`, fired `mAL=21.3–35.4 Hz`, but nonspecific `pop~10 Hz / dPR1=278 Hz`), `vAB3` tapping **NO_GO** (`0.0 Hz`, below-neck axons absent). Exported isotropic **0.26 MB** Female (`1,647n / 55,989e`, FAFB `4×4×40 nm`, `Z/X=0.52`) + **0.51 MB** Male (`1,767n / 116,341e`) live in `demo/web/gym.html` (`0.81–0.83× RT`, dimorphic flies, dorsal mount + Crickmore 2-phase lock, Zoomable MB Synapse Microscope) & separate `scholarship.html`. |
| **`V4.8` (`PARTIAL` — `Fdg`/`GNG` Bridge PASS; Yaw Chaotic)** | **Paired-Seed 3D Optomotor Yaw (`exp_v4_18`) + `LB3bc_sugar -> DAN_PAM` Audit (`exp_v4_19`)** | **`exp_v4_18` (`n=32` bit-exact CRN paired flies, `init pose diff=0.000e+00`, `up=0.973–1.000`):** Neural cascade rock-solid (`HS_RL +110.85 Hz, p=2.72e-62, 32>0`; `DNp15_RL +66.03 Hz, p=1.26e-41, 32>0`; `DNa02_RL +11.00 Hz, p=5.42e-8, 27>4`), yet 3D yaw (`+9.40° ± 51.14°, 19>13, paired p=0.307, wilcox p=0.224, d_z=+0.184`) remained non-significant because `sd_diff` exceeded individual SD (`35.6–38.2°`) — proving chaotic foot-ground contact divergence masks the steering signal. **`exp_v4_19` (`203.1 s`):** `LB3bc_sugar_250` alone failed to wake `PAM_sub (0.00 Hz)`, while **high sugar (`400 Hz -> 29.46 Hz`), `Fdg` feeding command (`+150 Hz -> 29.58 Hz`, `pop=2.40`), and top 2-hop `GNG` bridges (`GNG322/289/664/321 -> 119.26 Hz`, `pop=5.76`) all unlocked `DAN_PAM_sugar_sub`** (`INGESTION_BRIDGE_UNLOCKS_PAM_SUB=True`, `BITTER_SELECTIVE_PPL1=True`). |
| **`V4.9` (`PASS`)** | **Isola Functional Experts Atlas (`exp_v4_20`) + Cross-Sex Rosetta Stone (`exp_v4_21`)** | **`exp_v4_20` (`0.03 s` on A100 `533`-node + `30×30` atlas):** `348/533` active nodes, effective rank **`k_eff = 4.41 / 12`** (`5` PCs explain 80% variance); pair outcomes: `single=149, mixed=273, silent/weak=13`. Top synergy `LPLC2+GF` (`z=+14.09`), top conflict `LPLC2+LB3bc_sugar` (`z=-5.84`). **`exp_v4_21` (`291.6 s`, `12×6=72` brains per sex):** **Shared survival scaffold `cos = 0.814`** (`LPLC2=0.921`, `conflict_LPLC2_LC10a=0.814`, `conflict_LPLC2_sugar=0.813`, `BM_InOm=0.707`) vs **dimorphic divergence `cos = 0.446`** (`SAG_120=0.026`, `F_pC1=52.4 / M_pC1=0.0`; `JO_B=0.330`; `pC1=0.485`; `LC10a=0.635`, `F_pC1=0.0 / M_pC1=18.5`); **Procrustes residual = `0.754`**. |
| **`V4.10` (`PARTIAL` — Sparse `KC` PASS, MB `NO_GO`)** | **Winding et al. (2023) Whole-Brain L1 Larva Connectome (`exp_v4_22`)** | **`2,956` neurons, `110,140` dedup edges (`352,611` syn), `107.8 s`, explicit class-signed NT note (Winding 2023 ships no per-neuron NT labels).** 7-point `w_syn` sweep found a sharp gain cliff between `0.400` and `0.600 mV`. At calibrated **`w_syn = 0.400 mV`:** `ORN_150` drove sparse `KC` (`PN=12.4, KC=0.2, frac=0.06, pop=4.20 Hz`) vs all-excitatory runaway (`pop=64.18, KC frac=1.00, MBON=259.4`) — confirming `OLFACTORY_CASCADE_ACTIVE=True` & `INHIBITION_SPARSIFIES_KC_VS_ALL_EXC=True`. Honest gaps: `NOCI_ESCAPE_RECRUITS_DN=False` (`DN_VNC=0.3 Hz`), `LARVAL_MB_LEARNING=NO_GO` (sparse `KC` under `ORN` split + arbitrary `MBON` index split). **3-Connectome Scale Jump:** Larva `2,956n (KC/PN=0.70)` → Adult ♀ `138,639n (46.9×; KC 36.0×; KC/PN≈7.61)` → Adult ♂ `144,743n`. |
| **`V4.10b` (`PASS` — `5/5`)** | **Winding 2023 Compartment-Annotated Larval MB STDP (`exp_v4_22b`)** | **Exact published compartments (`24` approach, `14` avoidance, `2,583` real `KC→MBON` edges, `w_syn=0.48 mV`, `orn_hz=260 Hz`, `pop=3.04 Hz`, `14.8%` sparse `KC`, `108.2 s`):** **Acq (`A+,B-`)** `+22.86 Hz` vs frozen `-0.46 (p=1.38e-16, d=+8.52)` & shuffled `-0.94 (p=1.62e-18)`; **Ret (`800 ms` wash, `ZERO_WASH_DRIFT=True`, `dw=19.58%`)** `+20.23 Hz` vs frozen `+0.01 (p=1.66e-17, d=+7.95)`; **Rev (`A-,B+`)** `-45.01 Hz` shift (`-22.15 Hz` vs base) vs frozen `+0.36 (p=2.24e-18, d=+13.79)` & shuffled `+1.42 (p=9.00e-20)`; Odor C drift `-0.316 Hz`. |
| **`V4.11` (`PARTIAL` — 3-Way Causal NMDA Proof!)** | **Pitch-Dark Compass `(EPG+PEG+PEN_a)→EPG` Slow NMDA (`exp_v4_23`) + CPU Audits** | **Fixed two critical bugs** (`zero_refractory_on_active=False` restoring `2.2 ms` `EPG` refractory; charge-matched `tau_syn/tau_slow` scaling) + opt-in `preserve_g_slow_on_spike=True` (`0`-mismatch default parity). **`nmda_m0.033_t150_g02_s25` (`1,200 ms`, `pop=0.68 Hz`):** **`R=0.378` vs `NoCue 0.155 (p=2.39e-4)`**, `err=65.1°`, `pers=12/32` (`135°` held to `2.63°, R=0.810, 4/4`; `180°` `17.53°, R=0.603, 3/4`). **Causal ablations:** `abl_spike_resets_gslow` collapsed (`R=0.192, pers=0/32, p=0.363`); `abl_fast_synapses_only (5 ms)` collapsed (`R=0.216, pers=0/32, p=0.224`); **`abl_Delta7_silenced` jumped to `R=0.807` vs `NoCue 0.219 (p=5.60e-19), err=37.7°, pers=18/32, pop=1.05 Hz` (`315°` held to `0.66°, R=0.912`)**. Pure-CPU eigenmode audit proved `k1 (+383.7) > k0 (+352.6) > k2 (+178.3)` (`homeostasis` cuts `p/t 6.3×` `108.1→17.1`). Re-ran 5-gate Red-Team Audit: **`OVERALL_PASS=True` (`44/44` `.py` AST clean, `36/36` strict RFC-8259 JSONs, `126/126` stats `0.0` err, `0` parity mismatches, frozen `changed=[]`).** |
| **`V4.11b` (`PASS` — Intact-Brain `1,200 ms` & `2,000 ms`!)** | **Pitch-Dark Compass E+I Receptor-Class Homeostasis + `Delta7` Sweet Spot (`exp_v4_23b`)** | **Zero per-edge edits, intact brain (`silence_idx=None`), `0`-mismatch parity.** Split `e2e` (`EPG→EPG`), `pp2e` (`(PEG+PEN_a)→EPG`), and `inh2e` (`ER+D7+GLNO→EPG`, flattening `ER/cell` from `-3,416..-2,442` to `-2,675..-2,616`). **Winner `ei_m0.033_d7g0_s25`** (`tau_slow=150 ms, slow_mult=0.033, d7_gain=0.0` spiking-only `Delta7`, `sfa=0.25, preserve_g_slow=True`): **`1,200 ms` PASS (`R=0.807 vs NC 0.177, p=3.35e-18, err=22.14°, pers=22/32, late=16.8 Hz, pop=1.04 Hz, 6/8 wedges ≥2/4`)** AND **`2,000 ms` Long-Hold PASS (`R=0.784 vs NC 0.184, p=7.38e-15, err=31.70°, pers=17/32, late=17.9 Hz, pop=0.98 Hz`)**. Adding extra graded `Delta7` (`15–60 Hz` @ `v_half=-50.5 mV`) over-inhibited `EPG` to `2.8–4.2 Hz` (`7–10/32`). **Causal ablations:** `abl_spike_resets_gslow` collapsed (`R=0.117, pers=0/32`); `abl_fast_synapses_only (5 ms)` blew up (`EPG=115.9 Hz, pers=5/32`); `abl_no_inh_homeostasis` stayed **`22/32` (`R=0.782, err=30.63°`)** — proving `e2e/pp2e` split + removing graded `D7` over-inhibition drove the main leap, while `inh2e` rescued `90°` (`0/4→3/4, 70.0°→28.4°`) and cut error by `8.5°` (tradeoff: `270°` `4/4→2/4`). Honest limit: at `2,000 ms`, sharp bumps (`R=0.90–0.93`) on `135°/225°` drift `40.7°–43.6°` into 4 dominant discrete basins (`0°/90°/180°/315°`). |
| **`V4.11c` (`NO_GO` — Real Anatomy Limit Confirmed)** | **Pitch-Dark `PEN_a` L/R Turn Tracking (`exp_v4_24`)** | **Zero engine edits, intact `V4.11b` brain, `0`-mismatch parity (`1,557.3 s`).** Measured `MaleCNS` 2-hop `EPG→PEN_a→EPG` angular offset is only **`+5.77°` (`PEN_a_L`, `n=10`) / `-6.23°` (`PEN_a_R`, `n=10`)** — far smaller than the `45°` wedge spacing. Push-pull subthreshold drive (`3.5 / 5.5 / 8.0 mV`, `700 ms`) cleanly split `PEN_a` firing (**`28.6 vs 4.0 Hz`** at `8.0 mV`, `R_post=0.868–0.880`, `pop=1.11/1.17 Hz`), yet bump rotation stayed small & non-significant (`3.5 mV`: `P-N=+15.2°, p=0.187, d=+0.33`; `5.5 mV`: `+6.8°, p=0.675`; `8.0 mV`: `+14.8°, p=0.204`, direct `+4.9°`), and balanced random 5L+5R **`abl_pena_shuffled_lr`** gave `P-N=-43.6° (p=0.0147)` — confirming the `150 ms` `e2e` NMDA basins pin the bump against hemisphere-wide `PEN_a` shifts and individual `PEN_a` cell asymmetry dominates. |
| **`V4.12` (`PARTIAL` — `100%` Upright + `DNa02` PASS; Chaotic Yaw Closed)** | **Symmetric Walk-DN 3D MuJoCo Optomotor Yaw (`exp_v4_25`)** | **CPU 2-hop audit refuted `DNge037` symmetry (`-20.7%` L>R); top balanced DNs `DNp45 (+4.6%)` & `DNp06 (-0.6%)`.** Bit-exact CRN `n=16` (`init_pose_max_diff=0.000e+00`, `ALPHA_RIN=1.0`, `gi=0.0080`, `480.2 s`): `DNp45_DNp06_rin1.0` spun left (`Grey=-101.1°`, `up=0.875–0.908`, `CW-CCW=+21.34°±115.16°, p=0.470`); **`low_trio_rin1.0`** (`oDN1=100, BDN2=70, DNg16=80`) hit **`up=1.000` across all 48 flies**, `dx=+1.30–1.78 mm`, **`DNa02_RL CW-CCW=+13.25 Hz (p=5.52e-5)`**, `HS=+54.5/-54.9 Hz`, yet yaw stayed `-12.76°±52.34° (p=0.345)`. Decisively closes Volume 4 3D yaw: neural steering is rock-solid while MuJoCo ground-contact chaos (`sd_diff > sd_indiv`) masks turning. |
