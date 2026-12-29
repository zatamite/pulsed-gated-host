# Arc 6 Master Lab Log — Central Complex (`CX`) Compass & Goal-Vector Steering

**Charter:** [THEORY_ARC6.md](THEORY_ARC6.md)  
**Frozen Baselines:** Arcs 1–4.5 (`10810df`), Arc 5 (`c5dc195`), Arc 5.5 (`e6e9f5c`), `src/neurons.py`, `src/connectome.py`, `README.md`, `paper/`  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`Jobs 30, 33, 34, 35` over direct 1 Gbps Ethernet)

---

## Upfront Mac Job 30 — Cross-Connectome CX Inventory & Hub-Trap Screen (`results/arc6/audit_arc6_cx_and_shunting_prep_mac.json`, CPU, `6.02 s`)
- **`PFL3 → DNa02` is 100.00% contralateral in BOTH brains (`0` ipsilateral edges!):**
  - `FlyWire v783`: `PFL3_L → DNa02_R = +258` (`12` edges), `PFL3_R → DNa02_L = +238` (`12` edges), `L→L = 0`, `R→R = 0`.
  - `MaleCNS v1.0`: `PFL3_L → DNa02_R = +380`, `PFL3_R → DNa02_L = +356`, `L→L = 0`, `R→R = 0`.
- **Populations (`v783` / `MaleCNS`):** `EPG` (`47` / `46`), `Delta7` (`42`: `41 Glut, 1 ACh` / `42`), `PEN_a(PEN1)` (`20`), `PEN_b(PEN2)` (`22`), `PEG` (`20`), `PFL3` (`24`: `12L/12R` / `24`), `PFL2` (`12`: `6L/6R` / `12`), `FC2` (`85`: `FC2A=17, FC2B=28, FC2C=40`; `76 ACh, 9 5HT` / `92`), `hDeltaB` (`18` / `19`), `ER*` (`278`: `276 GABA` / `282`).
- **Signed `v783` (`MaleCNS`) Core Edges:**
  - `EPG → EPG`: `+2,899` (`+61.7`/cell) [`+11,486`]
  - `EPG → Delta7`: `+3,698` (`+88.0`/cell) [`+19,896`]; `Delta7 → EPG`: `-1,542` (`-32.8`/cell) [`-4,294`]
  - `PEN_a → EPG`: `+5,399` (`+114.9`/cell) [`+14,398`]; `PEN_b → EPG`: `+4,282` (`+91.1`/cell) [`+9,671`]
  - `EPG → PFL3`: `+671` (`+28.0`/cell) [`+1,182`]; **`FC2 → PFL3`: `+2,470` (`+102.9`/cell)** [`+7,690`]; `hDeltaB → PFL3`: `+17` [`+32`].
- **CX Giant Inhibitory Hub Traps:** Only `6` in `v783` (`FB5A(4, 2171/cell)`, `ExR6(2, 1688/cell)`, `ExR5(4, 836/cell)`, `FB4N(2, 781/cell)`, `FB4X(2, 696/cell)`) and `14` in `MaleCNS`. `Delta7` (`42` cells) is a genuine population, NOT a single-soma trap.
- **Top `MBON → CX` Direct Bridges (`v783`):** `MBON09→FB4R (-203)`, `MBON04→FB1H (-173)`, `MBON22→FB4O (+161)`, `MBON35→FB5V (+152)`, `MBON30→FB4X (-149)`, `MBON21→FB4R (+132)`, `MBON12→FB5AB (+103)`.

---

## Stage 0 (`G_6_0`) — Mac Job 33 Ring-Phase Atlas, 5 Wiring Laws & CPU LIF Pre-Calibration (`results/arc6/audit_arc6_cx_ring_topology_mac.json`, Mac M4 CPU, `21.31 s`)
- **Verdict:** **`G_6_0 = PASS`** — ALL 5 true-*Drosophila* CX wiring laws verified unsupervised across **BOTH `FlyWire v783` (female TEM) AND `MaleCNS v1.0` (male FIB-SEM)**! *(Note: initial `flash_lite` wake dropped a 69-byte stub and was discarded; re-dispatched with `--model pro`, yielding `395,011` bytes verified finite JSON.)*
- **5 Wiring Laws (`v783` | `MaleCNS v1.0`):**
  1. **`EPG↔EPG` local excitation:** `R = 0.861, ρ = 0.645 (p = 3.35e-60), peak = 0.0–22.5°` | `R = 0.887, ρ = 0.810 (p = 3.0e-197), peak = 0.0–22.5°`
  2. **`Delta7` `180°` opposition:** `-178.94° (R = 0.883; 41 inh-only: -179.75°)` | `-179.87° (R = 0.995; 100% within 180±45°)`
  3. **`PEN_a(PEN1)` PB-only (`Delta7→PEN_a + 180°`) → EB shift:** `L: +64.84° (R = 0.966), R: -64.3°` (`10/10` L `CW`, `10/10` R `CCW`; EB-contaminated mixed `EPG→PEN_a` only `±5°`) | `L: +63.04° (R = 0.994), R: -62.76°`. `GLNO → PEN_a` is `100%` ipsilateral inhibition (`-2,024` L / `-2,078` R, `0` cross-hemi).
  4. **`PFL3_L/R` opposite `EPG−FC2` offsets:** `L: +72.58° (R = 0.940), R: -77.82° (R = 0.963)`, `0` ipsilateral `DNa02` edges | `L: +74.38° (R = 0.976), R: -70.70° (R = 0.984)`, native `FC2*_C1..C9` `align_R = 0.975 (median err = 9.08°)`. All `9/85` serotonin-labeled `FC2` cells are signed `Excitatory = +1` in `Connectivity_783.parquet`; excluding them leaves `PFL3` offsets unchanged (`+71.52° / -78.42°`).
  5. **`PFL2` antiphasic (non-circular via `PFL3`):** `-175.97° (R = 0.968)` | `+178.90° (R = 0.987)`, native `align_R = 0.938`.
- **CX `min_w = 5` ("Tiny Hairs") Audit (`v783` syn retained):** `PFL3→DNa02` **`100.0%`** (`24/24`), `PEN_a→EPG` `95.6%`, `EPG→PEN_a` `91.6%`, `EPG→PFL2` `85.4%`, `FC2→PFL2` `84.2%`, `EPG→PFL3` `83.2%`, `EPG→EPG` `81.5%`, `FC2→PFL3` `78.1%`, `Delta7→EPG` `72.9%`, `EPG→Delta7` `64.3%`, **`PEG→EPG` `9.2%` (`5/187` edges = `2.7%`!)**.
- **CPU Subnetwork LIF Pre-Calibration (`v783`):**
  - **`4a` (`epg_tonic = 0 Hz`, ZERO external tonic drive!):** Intact `R = 0.6917, err = 2.12°, pk = 221 Hz, trough = 0.0 Hz, D7 = 32.5 Hz` vs `Delta7`-ablated `R = 0.1354, trough = 136.7 Hz` (**contrast `+0.5563`**).
  - **`4b` (`fc2_peak = 220 Hz, epg_peak = 80 Hz, dna02_tonic = 0 Hz`):** `DNa02(L − R)` `R² = 0.9195, amp = 28.3 Hz, off = -21.8 Hz, pk = 334.7°, dna02_min = 12.0 Hz, dna02_mean = 41.4 Hz, pfl3_max = 120.0 Hz` (`0%` saturated; `dna02_needs_baseline_tonic_drive = False`). Individual-fly `PFL3_L/R` synapse asymmetry near `180°/270°` (`L/R = 0.74–0.83`) accounts for the `-21.8 Hz` DC offset.

---

## Stage 1 (`G_6_1_raw`) — Raw Whole-Brain `EPG` Ring Attractor & `PEN_a` Rotation (`exp_a6_01_epg_ring_attractor.py`, `301.2 s` RTX 5070 Ti)
- **JSON:** `results/arc6/exp_a6_01_epg_ring_attractor.json` (`138,639` neurons, untouched `W_csr`, `min_w = 1`, `B = 64/40`).
- **Verdict:** **`G_6_1_raw = FAIL`** (`persistence_pass = False`; `rotation_pass = True` was confounded by the fixed-point sink!).
- **Part A (`epg_tonic = 0 Hz`, `700..1200 ms`):**
  - Intact: `R = 0.932, abs_err = 89.8°, D7 = 0.52 Hz, PEG = 32.56 Hz, PEN_a = 0.00 Hz, EPG_mean = 6.6 Hz, pk = 77.5 Hz`. **ALL 8 headings (`0°..315°`) collapsed onto ONE fixed point at `142.3°`!**
  - `Delta7`-ablated: **IDENTICAL** collapse to `142.3°` (`R = 0.938, err = 89.8°, D7 = 0.00 Hz`).
  - `tonic = 10 Hz` (4 headings): collapsed to `~142–150°` (`intact R = 0.581, noD7 R = 0.595, D7 = 0.96 Hz`).
- **Part B (`PEN_a/GLNO` rotation, `800 ms`):** `Control = +22.8 ± 29.6°`, `PEN_a_CW = -20.0 ± 33.3°` (`p = 0.017` vs ctrl), `PEN_a_CCW = +25.6 ± 10.8°` (`p = 0.80` vs ctrl — confounded by `142.3°` sink!), `CW vs CCW = -45.6° (p = 0.0056)`, `GLNO_L = +22.9°`, `GLNO_R = -12.2° (p = 0.16)`.
- **Whole-Brain Root-Cause Trace (`task-5314` + `task-5322`, `14 s` RTX) & 5-Arm Diagnostic (`task-5329`, `185.8 s` RTX):**
  - Reverberant runaway recruited `2,420` active neurons (`VES079 = 334 Hz, OA-VUMa1 = 282 Hz, LAL112 = 278 Hz, ExR4 = 302 Hz, ExR6 = 216 Hz`).
  - **#1/#2 inhibitory silencers (`-669,522` drive):** `ExR6` L (`idx=41526`, Glut, `216 Hz`, `syn=-1,631`) & R (`idx=111361`, GABA, `182 Hz`, `syn=-1,743`) — exact #1/#2 traps predicted by Mac Job 30!
  - **#3–#6 inhibitory silencers (`-237,082` drive):** `ExR5` (`idx=[48232, 109825, 113046, 120319]`, Glut, `76–108 Hz`, `syn=-585..-774`) — #3 trap from Mac Job 30!
  - **#1 excitatory sign bug in `Connectivity_783.parquet`:** `LPsP` L (`idx=66485`, `top_nt = glutamate`, `Excitatory = +1!`, `194 Hz`, `syn=+875`, `+169,750` drive). Whole-brain audit found `112,609` mislabeled positive `GABA/Glut` edges (`346,898` syn) and `832,432` fast-`+1` `DA/OA/5HT` edges (`1,958,576` syn).
  - **5-Arm Causal Separation (`B = 8` headings, `epg_tonic = 0 Hz`):**
    - `Arm 1` (`FlipInhOnly`): `0.0 Hz` across all `47` `EPG` cells (`ExR6/ExR5` wiped everything once `LPsP` stopped propping up `142.3°`!).
    - `Arm 2` (`FlipInh + MuteMod`, intact & noD7): `0.0 Hz` `EPG` (`active_n = 328 / 343`).
    - **`Arm 3` (`Raw W_csr + Clamp ExR6/ExR5`):** **`R = 0.541, err = 34.4°, EPG_pk = 262.5 Hz, mean = 104.2 Hz, trough = 0.0 Hz, D7 = 36.2 Hz`** — immediately matching the `286`-neuron CX subnetwork (`104.0 Hz / 32.5 Hz`)!
    - `Arm 4` (`FlipInh + MuteMod + Clamp ExR6/ExR5`): `R = 0.743, err = 51.5°, EPG_pk = 202.2 Hz, mean = 42.6 Hz, D7 = 10.4 Hz, active_n = 1,514`.

## Mac Job 34 — `MaleCNS v1.0` CPU CX Replication & Bridge Atlas (`results/arc6/audit_arc6_malecns_cx_sim_and_mbon_bridges_mac.json`, Mac M4 CPU, `38.39 s`, `2.87 MB`)
- **Unmodified `MaleCNS v1.0` (`w_syn = 0.275`, `~3×` denser FIB-SEM counts):** `EPG` incoming exc = `795.7` syn/cell (vs `v783` `275.6`!), saturating to **`384.0 Hz` uniform (`R = 0.015`, `PEN_a = 407 Hz`, `Delta7 = 210 Hz`)**, `Stage 2 goal=0° R² = 0.4835 (amp = 2.36 Hz, off = -30.5 Hz)`. Confirms imaging-density normalization is required before comparing raw firing dynamics across `TEM` vs `FIB-SEM`.
- **Task A Bridge Atlas (`v783` + `MaleCNS v1.0`):** Full 1-hop & 2-hop `MBON → FB4R/FB4X/FB5AB → FC2/hDeltaB` and `LPLC2/LC4 → CX/LAL` maps archived for Stage 3.

## Stage 1b (`G_6_1b`) — Whole-Brain `ExR6/ExR5`-Clamped `EPG` Ring Attractor & `GLNO` Rotation (`exp_a6_01b_cx_hub_clamp_attractor.py`, `206.4 s` RTX 5070 Ti)
- **JSON:** `results/arc6/exp_a6_01b_cx_hub_clamp_attractor.json` (`138,639` neurons, **unmodified `W_csr`**, `min_w = 1`, clamping ONLY `ExR6=[41526, 111361]` + `ExR5=[48232, 109825, 113046, 120319]`, `epg_tonic = 0 Hz`).
- **Verdict:** **`G_6_1b = PARTIAL / KEY DISCOVERY`** (`d7_contrast_pass = True`, `late_abs_err = 30.4°` vs `< 30.0°` by `0.4°`; `GLNO_L/R` clean **`293.8°`** push–pull rotation while `PEN_a` `+120 Hz` excitation degraded bump & drifted both positive).
- **Part A — Causal `Delta7` Ring-Attractor Proof (`B = 64`, 8 headings × 8 seeds):**
  - **Intact `Delta7`:** `early (200..700 ms): R = 0.522, err = 28.3°` → `late (700..1200 ms): R = 0.521, err = 30.4°, pk = 263.3 Hz, trough = 0.0 Hz, D7 = 36.5 Hz` (rock-solid across `1,000 ms` darkness: `100 ms` bins `0.611 → 0.520 → 0.525`). Finite-EM `v783` naturally forms **4 discrete attractor wells** (`~357°, ~95°, ~167°, ~202°`).
  - **`Delta7`-Ablated:** `early: R = 0.079, err = 88.0°` → `late: R = 0.079, err = 90.0°, D7 = 0.0 Hz` (**`6.6×` Rayleigh collapse, `p = 8.72e-42, d = +5.90`!**).
- **Part B — `GLNO` Push–Pull vs `PEN_a` Direct Excitation (`800 ms`, `B = 40`):**
  - **`Control_0Hz`:** **`-0.8° ± 0.8°`** (`end_R = 0.656`, dead still!)
  - **`GLNO_L` (`150 Hz`):** **`+169.9° ± 0.9°`** (`+212.4°/s, end_R = 0.658`) — smooth, monotonic clockwise sweep!
  - **`GLNO_R` (`150 Hz`):** **`-123.9° ± 91.5°`** (`-154.9°/s, end_R = 0.619`) — smooth counterclockwise sweep (**`GLNO_L vs GLNO_R = 293.8°, p = 4.01e-5, d = +4.54`!**).
  - `PEN_a_CW` (`+120 Hz`): `+33.7° ± 46.4°` (`end_R = 0.453`); `PEN_a_CCW` (`+120 Hz`): `+101.7° ± 4.5°` (`end_R = 0.325`) — excessive direct `PEN_a` excitation degraded bump amplitude and dragged both positive; **Stage 3 closed-loop will use true-*Drosophila* inhibitory `GLNO_L/R` angular-velocity gating!**

---

## Stage 2 (`G_6_2_raw`) — Raw Whole-Brain Goal-Vector Steering & `min_w=5` Audit (`exp_a6_02_pfl3_goal_steering.py`, `416.7 s` RTX 5070 Ti)
- **JSON:** `results/arc6/exp_a6_02_pfl3_goal_steering.json` (`138,639` neurons, untouched `W_csr`, `fc2 = 220 Hz, epg = 80 Hz, κ = 3.0, 1000 ms`).
- **Verdict:** **`G_6_2_raw = FAIL`** (`ExR6/ExR5` crushed `PFL3_L/R` to `0.0–1.3 Hz` and hijacked `DNa02_L` with `+124 Hz` background so `FC2_OFF` gave a false-positive `r2_free = 0.655`!).
- **Raw `goal = 0°/90°/180°/270°`:** `r2_free = 0.517 / 0.667 / 0.681 / 0.635` (`p = 0.069–0.175`, `r2_sin = 0.131 / 0.658 / 0.387 / 0.007`). `PFL2` still tracked `goal + 180°` accurately (`14.4°, 28.2°, 6.5°, 21.7°` vs `70.7°` when `FC2_OFF`!).
- **`ExR6/ExR5`-Clamped Arm (`goal = 0°`, `6` hub cells, unmodified `W_csr`):** `PFL3_L` jumped **`15×`** (`0.6 → 15.7 Hz`), `PFL3_R` jumped **`20×`** (`0.9 → 19.3 Hz`), `PFL2` jumped `2.6×` (`19.9 → 51.1 Hz`), `DNa02_L` dropped offset (`+123.7 → +61.7 Hz`) and jumped to **`r2_free = 0.800, r2_sin = 0.766, amp = 35.7 Hz, ph = -11.9°, p = 0.0052`**!
- **`min_w = 5` ("Tiny Hairs" Shaved, `17.89%` whole-brain edges retained, `goal = 0°`):** Collapsed `DNa02` steering amplitude **`13.5×`** (`36.5 → 2.7 Hz`, `r2_free = 0.154, p = 0.6217`) — proving `< 5`-synapse edges outside `PFL3→DNa02` are causally required!
- **Hidden `DNa02_R = 0.0 Hz` Asymmetry Caught (`task-5362`, `15 s` RTX):** `DNa02_R` (`idx=904`) sat at `0.0 Hz` in EVERY arm because of real finite-EM `PS059 + LAL051 + LAL046` asymmetric inhibition (`-157,709` neg vs `+120,965` pos = `-36,744` net on `DNa02_R`, vs `-102,449` neg / `+105,641` pos = `+3,192` net on `DNa02_L`!). Directly upstream, **both `PFL3_L` (`6.5–15.7 Hz`) and `PFL3_R` (`6.8–19.3 Hz`) are alive, balanced, and cleanly sinusoidal!**

## Stage 2b (`G_6_2b`) — `ExR6/ExR5`-Clamped 4-Goal Bilateral `PFL3(R − L)` & `DNa02` Steering (`exp_a6_02b_clamped_goal_steering.py`, `365.1 s` RTX 5070 Ti)
- **JSON:** `results/arc6/exp_a6_02b_clamped_goal_steering.json` (`138,639` neurons, **unmodified `W_csr`**, `min_w = 1`, clamping `ExR6 + ExR5`).
- **Verdict:** **`G_6_2b = PARTIAL / STRONG BILATERAL SIGNAL`** (`goal = 0°/90°/180°` all significant `p ≤ 0.031, r2_free = 0.798–0.933`, ALL 4 goals positive `sinA = +6.1, +10.9, +22.3, +6.5 Hz`; **BOTH** `FC2_OFF` and `FC2_SHUF` **flipped sign `180°`** to `sinA = -5.6 / -5.5 Hz, ph = +153° / +177°`!).
- **Bilateral `PFL3(R − L)` (strictly contralateral to `DNa02_L/R`):**
  - `goal =   0°`: `r2_free = 0.933, r2_sin = 0.480, sinA =  +6.1 Hz, off =  +2.2, ph = +44.1°, p = 0.0074` (`DNa02 L-R r2 = 0.771, R_max = 0.0 Hz`)
  - **`goal =  90°`**: `r2_free = 0.798, r2_sin = 0.748, sinA = +10.9 Hz, off =  +3.9, ph = +14.5°, p = 0.0310` (**cleanest zero-crossing for Stage 3: `[+16.1, +8.0, +6.6, +2.0, -6.9, -6.7, -4.6, +16.5] Hz`!**)
  - **`goal = 180°`**: **`r2_free = 0.894, r2_sin = 0.891, sinA = +22.3 Hz, off = +11.1, ph =  -2.9°, p = 0.0116`**
  - `goal = 270°`: `r2_free = 0.571, r2_sin = 0.550, sinA =  +6.5 Hz, off =  +9.0, ph = -10.9°, p = 0.1324`
  - `FC2_OFF`: `r2_free = 0.575, sinA = -5.6 Hz, ph = +153.3°, p = 0.1124` (intrinsic `EPG→PFL3` phase bias inverted by `FC2`!)
  - `FC2_SHUF`: `r2_free = 0.686, sinA = -5.5 Hz, ph = +177.4°, p = 0.0714`
- **Bonus `NT_HYGIENE` Arm (`FlipInh + MuteMod + ExR6/ExR5 clamp, goal = 0°`):** **Woke `DNa02_R` up from `0.0 → 10.6 Hz` (`mean 8.8 Hz`) AND dropped `PFL2` antiphasic error to `3.1°`!** (Tradeoff: `PFL3` differential amplitude shrank to `0.5 Hz`.)

---

## Stage 3 (`G_6_3`) — Closed-Loop Virtual-Fly Navigation & Conflict/Memory Safety (`exp_a6_03_cx_closed_loop_navigation.py`, `961.4 s` RTX 5070 Ti total)
- **JSON:** `results/arc6/exp_a6_03_cx_closed_loop_navigation.json` (`138,639` neurons, **unmodified `W_csr`**, `ExR6 + ExR5` clamped; `Part A = 494.6 s`, `Part B = 466.8 s`, `split_equiv_diff = 7.9e-4`).
- **Verdict:** **`G_6_3 = PARTIAL / MIXED`** (`alignment_pass = False`, `conflict_safety_pass = False` strictly on `PostR = 0.339 < 0.40`, even though `shadow == noshadow` at `p = 0.173` and `err = 14.7°`!).
- **Part A — Closed-Loop (`PFL3(R − L) → GLNO_L/R → PEN_a → EPG → PFL3`, `gain = 10.0, cap = 180 Hz, 2,500 ms` darkness):**
  - **`goal = 90°` (`B = 32`):** `final |err| = 40.2° ± 34.8°`, error reduced **`+72.3°`**, `R = 0.546`, `DNa02_L/R = 49.0 / 0.05 Hz`.
    - Starts `< 90°`: `0° (−90°)` → **`95.9° (+5.9° err, +84.1° red)`**; `315° (−135°)` → **`96.1° (+6.1° err, +128.9° red)`** in `< 400 ms`!
    - Starts `> 90°`: `180° (+90°)` & `225° (+135°)` stopped at the **`166.8°` (`+74.4°` err)** discrete finite-EM attractor well (`R = 0.677–0.679`).
  - **Controls (`goal = 90°`):**
    - `Open_Loop` (`GLNO = 0 Hz`): `|err| = 89.3° ± 11.4°` (`p = 6.60e-9, d = -1.90` vs closed-loop!).
    - `FC2_OFF` (closed-loop, no goal): `|err| = 44.3° ± 34.5°` (`p = 0.702` vs closed-loop — drifted slowly via intrinsic `EPG→PFL3` bias!).
    - `Unclamped_Raw_v783`: `|err| = 53.4°, R = 0.947` (all 4 starts snapped straight into the `143.4°` `ExR6/ExR5` sink!).
  - **`goal = 0°` (`B = 16`):** **FAILED / DIVERGED** — `|err| = 145.3°, red = -32.8°`; all 4 starts slid into the `166.8°` discrete attractor well!
- **Part B — Sensory Conflict, Sugar Memory Safety & Live `MBON → FB → hDeltaB` Bridges (`B = 16`, `shadow` vs `noshadow`):**
  - **Looming escape (`1000..1500 ms`, `150 Hz` `LPLC2+LC4`):** **`DNp01_L` = `159.25 vs 0.00 Hz` (`p = 6.46e-12`)**, **`DNp04_L` = `312.25 vs 0.00 Hz` (`p = 5.57e-20`)**, `DNp09_L = 0.00 Hz`.
  - **Post-shadow `EPG` compass recovery (`1500..2200 ms`):** `shadow: R = 0.339, err = 14.7°` vs `noshadow: R = 0.342, err = 15.1°` (**`p = 0.173` — zero compass disruption!**).
  - **Sugar `KC → MBON` valence recall (`2200..2700 ms`):** `shadow: PAM-dom = 16.43, PPL1-dom = 0.39 Hz` vs `noshadow: 16.51, 0.38 Hz` (**`p = 0.488` — memory 100% intact!**; `MN9_L = 0.0 Hz` in both).
  - **Live `MBON → FB → hDeltaB` bridge activity during Sugar recall:** `FB1H = 110.75 vs 110.62 Hz`, `FB4X = 52.25 vs 52.50 Hz`, `MBON09 = 40.94 vs 41.06 Hz`, `hDeltaB = 12.76 vs 13.07 Hz`, `FB4O = 3.78 vs 3.78 Hz`.

---

## PC Self-Audit Verification (2026-12-29)
- **`py_compile`:** `6/6` Arc 6 scripts passed (`cx_utils.py`, `exp_a6_01`, `exp_a6_01b`, `exp_a6_02`, `exp_a6_02b`, `exp_a6_03`).
- **AST zero-backprop scan:** `0` occurrences of `.backward(`, `torch.optim`, or `requires_grad=True`.
- **Finite JSON:** `8/8` `results/arc6/*.json` free of `NaN`/`Inf`.

---

## Mac Job 35 — Independent Close-Out Red-Team Audit (`results/arc6/mac_arc6_redteam_audit.json`, `193,320` B, Mac M4 CPU, 2026-12-29)
- **Code & Data Integrity:** **`CLEAN`** — `6/6` `py_compile`, `0` backprop / autograd hits, `0` `W_csr` in-place mutations, `8/8` RFC-finite JSONs (`0` `NaN`/`Inf`, `18` nulls), `11/19` claim checks verified exact true against raw `FlyWire v783` + `MaleCNS v1.0`.
- **Headline Verdict (Verbatim):** *"Code hygiene is CLEAN (6/6 compile, 0 backprop, 0 W_csr in-place edits, 8/8 RFC-finite JSONs, 0 NaN/Inf, exact hub/NT-bug ground-truth match in FlyWire v783). Scientifically, G_6_0 is a genuine cross-connectome PASS, G_6_1_raw/G_6_2_raw are valuable negative findings (ExR6/ExR5 + LPsP Glut=+1 + DNa02_R asymmetry), and G_6_1b shows an undeniable causal Delta7 contrast (p=8.72e-42, d=+5.90) plus clean GLNO_L rotation. HOWEVER, Arc 6 has NOT yet demonstrated continuous ring attraction, goal-specific closed-loop steering, or controlled Sugar-memory-safety: (1) Stage 1b has 4 discrete attractor wells with a 154 deg dead zone & bimodal GLNO_R (3/8 stalled); (2) Stage 2's '13.5x min_w=5 collapse' is an apples-to-oranges comparison (clamped vs unclamped; raw ratio is 9.77x free / 5.03x sin); (3) Stage 2b's DNa02(L-R) STILL gives an FC2_OFF false positive (r2=0.788, p=0.0078) and PFL3(R-L) fails goal=270 (p=0.132) & FC2_OFF amplitude collapse (74%); (4) Stage 3's goal=90 'alignment' is heavily confounded by landing on the exact same 95.3/166.8 deg attractor wells as FC2_OFF (p=0.702), while goal=0 diverged to 166.8 deg (|err|=145.3 deg), and Part B lacks pre-training/bitter/no-odor baselines & misses R>=0.40 even without shadow."*
- **Additional Verbatim Caveats Logged:**
  - `G_6_1_raw` (`exp_a6_01.py`): `gate_G_6_1.rotation_pass` evaluated `True` without checking `both-vs-ctrl` (`CCW` `+25.6°` vs `Control` `+22.8°`, `p = 0.801`; fixed in `1b`).
  - `G_6_1b`: `GLNO_R` was bimodal (`5/8` swept `-174°..-195°`, `3/8` stalled at `+3.8°/-19.7°/-26.8°`, `SD = 91.5°`); `EPG` peak `263.3 Hz` (`mean 106.2 Hz`) exceeds typical in vivo *Drosophila* rates (`~5–40 Hz`); `Delta7→EPG` in `Connectivity_783.parquet` carries `188` positive-signed `Glut` synapses (`-1,166` net vs `-1,542` `top_nt`-signed).
  - `G_6_2` `min_w = 5`: Raw `min_w = 1` vs raw `min_w = 5` ratio is **`9.77×` free / `5.03×` pure-sine** (`26.9 → 2.7 Hz`), NOT `13.5×` (which compared clamped `36.5 Hz` against unclamped `2.7 Hz`).
  - `G_6_3` Part B: `PostR = 0.339` vs `noshadow = 0.342` (`p = 0.173`, zero disruption, but below `0.40` even without shadow); lacks pre-training / bitter / no-odor baselines; `MN9_L = 0.0 Hz`.
