# Volume 4 Theory & Pre-Registered Charter — Nonlinear 471-DN Optogenetic Atlas, `30 × 30` Conflict/Synergy Matrix & Unified Whole-Fly Behavior

**Status:** **MILESTONE `V4.0` COMPLETE (2026-12-31)**  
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

## Milestone `V4.0` — Completed 5-Matrix Smart Atlas Suite (Local RTX 5070 Ti)

> **Compute Note & `n_reps = 2` Radar Caveat:** Midday Colab H100/A100 quota repeatedly fell back to L4, so the H100 notebook (`notebooks/Vol4_H100_471DN_Nonlinear_Atlas.ipynb`, guarded at `>= 38 GB VRAM`) remains parked on Google Drive for a future `n_reps = 8` publishable run. All `V4.0` matrices below ran locally on the RTX 5070 Ti (`16 GB`, peak VRAM `<= 2.41 GB`) at `n_reps = 2` as **radar screens** to pick the highest-value hypotheses. Publishable statistical confirmation moves to **`n_reps = 16`** in `V4.1+`.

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

## Revised Volume 4 Roadmap (Grounded in `V4.0` Data)

| Milestone | Goal | Key Hypotheses / Biophysical Upgrades |
|---|---|---|
| **`V4.1` (Next)** | **Confirmed `n_reps = 16` Embodied MuJoCo Upgrades** | (a) Fast walking: `DNge037` (+ `DNg52` / `BDN2_DNg100`) & `IN19A016` brake-release counterfactuals; (b) Eye-touch grooming: `DNge178_L` **solo** & with `aDN` (avoiding the `DNg16 + DNge178` trap); (c) Courtship song + loom abort: `DNge035 + DNpe050 -> vPR6` pulse song + `LPLC2/LC4` abort. |
| **`V4.2`** | **Biophysical Mechanism Upgrades (Vision & Compass)** | Matrix diagnostics showed these are missing physics, not missing DN switches: (a) graded non-spiking sign-inverting early vision (`L1/L3/L5/Mi1 -> T4`) since spiking `L1` slammed `Mi1` to `-59.30 mV` while `L3` depolarized it to `-48.37 mV`; (b) slow NMDA-like `PEN_a` persistence + graded `Delta7` release threshold + quiet dark `ER4m/ER2_c/ER4d` ring brakes to sustain pitch-dark compass bumps (`EPG/Delta7`). |
| **`V4.3`** | **Embodied Closed-Loop MB Learning** | Connect verified `GNG -> PAM/PPL1 -> KC -> MBON` relays with live STDP/dopamine plasticity on the `MaleCNS v1.0` body loop. |
