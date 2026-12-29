# Arc 5 Master Lab Log — Full-Pathway Vision & Looming-Shadow Reactions

**Charter:** [THEORY_ARC5.md](THEORY_ARC5.md)  
**Frozen Baseline:** Arcs 1–4.5 (`Preprint v2.1` / `GitHub Release v4.1`, `origin/main @ 10810df`)  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`, `64 GB RAM`, Windows 11 CUDA 12.8)  
**Anti-Cheating Enforcement:** Zero backprop (`@torch.no_grad()`), zero behavioral shortcuts, honest physical-limit logging, zero moved goalposts.

---
*(Stage 0–2a entries appended below as each experiment finishes.)*

---

## Stage 0 (`G_5_0`) — Optic-Lobe Foundation Audit (`audit_optic_lobe_foundation.py`, CPU, 2026-12-29)
- **JSON:** `results/arc5/audit_optic_lobe_foundation.json`
- **Verdict:** **`PASS`**
- **Key Findings:**
  - `FlyWire v783` (`min_w = 1` intact) contains the full bilateral optic lobe (`77,541` optic + `8,038` visual projection neurons, 100% with 3D EM coordinates): `LPLC2=210`, `LC4=104`, `LC6=125`, `LC16=151`, `DNp01=2`, `DNp09=2`, `T4a–d=6,241`, `T5a–d=6,005`.
  - **Raw `R1–6` NT defect:** `8,452` `R1–6` cells are labeled `5,343 ACh / 1,675 Glut` instead of `100% histamine (-1)`.
  - **Optic-lobe "tiny hairs" warning:** `T5 → LPLC2` has `91.3%` edges (`76.6%` syn, med `2.0`) `< 5` syn; `T4 → LPLC2` has `93.6%` edges (`81.7%` syn, med `2.0`) `< 5` syn — `min_w = 5.0` must NEVER be applied inside the optic lobe.
  - **Verified `DN` chemical input atlas:** `DNp01` (GF) #1 `LPLC2 (+1,080)` / #2 `LC4 (+805)`; `DNp09` (Freeze) #1 `LC9 (+1,251)` / #2 `LC31a (+763)` (whereas `LPLC2 → DNp09 = +64`, `LC4 → DNp09 = 0`).
  - **Synapse-propagated left-eye `L2/L3 → Tm → T5` `(u, v)` retinotopy (`3,007 / 3,009 = 99.93%` mapped):**
    - `T5a`: `741/741` (`both=738`), `corr_u=+0.978`, `fast−Tm9=(-0.00504, +0.01797)`
    - `T5b`: `753/753` (`both=751`), `corr_u=+0.974`, `fast−Tm9=(+0.00804, +0.01745)`
    - `T5c`: `773/775` (`both=769`), `corr_u=+0.975`, `fast−Tm9=(-0.01665, +0.02577)`
    - `T5d`: `740/740` (`both=738`), `corr_u=+0.979`, `fast−Tm9=(+0.02557, +0.01426)`
  - `MaleCNS v1.0` includes both complete optic lobes with built-in hexagonal ommatidium coordinates (`assignedOlHex1/2`).

---

## Stage 1 (`G_5_1a–d`) — Downstream Looming "Alarm Bells" & Odor Conflict (`exp_a5_01_alarm_bells_and_conflict.py`, `649.1 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_01_alarm_bells_and_conflict.json` & `.png`
- **Verdict:** **`4/4 ALL_PASS`** (`G_5_1a=True, G_5_1b=True, G_5_1c=True, G_5_1d=True`) — **pure chemical synapses, zero `ShakB` fudging, zero shortcuts!**
- **Part A (150 Hz Left-Eye VPNs, `B=48, N=8/arm`):**
  - `Baseline`: `DNp01_L=0.0, DNp09_L=0.0, DNp04_L=0.0, DNp06=0.0/0.0, DNa02(L−R)=+0.0, MDN_R=0.0 Hz`.
  - `LPLC2_L` (size): `DNp01_L=169.9, DNp04_L=213.4, DNp06_L/R=1.0/82.9, DNa02(L−R)=−36.4 Hz` (hard contralateral rightward escape turn).
  - `LC4_L` (speed): `DNp01_L=125.9, DNp04_L=273.4, DNp06_L/R=0.0/58.2, DNa02(L−R)=−12.8 Hz`.
  - `LPLC2_L+LC4_L` (summation): **`DNp01_L=229.9 Hz` (`p=3.59e-15, d=+128.40`)**, **`DNp04_L=314.2 Hz` (`p=1.76e-18, d=+381.49`)**, `DNp06_L/R=1.0/99.8, MDN_R=9.7 Hz`.
  - `LC9_L+LC31a_L` (Freeze): **`DNp09_L=196.6 Hz` (`p=1.78e-14, d=+102.15`)**, `DNp01_L=0.2, DNp04_L=0.0 Hz`, **ipsilateral** `DNp06_L/R=111.8/7.4, DNa02(L−R)=+40.4 Hz` *(unexpected real-wiring antagonism with `LPLC2/LC4`!)*.
  - `Full_Loom_L`: `DNp01_L=257.6, DNp09_L=195.5, DNp04_L=312.9, DNp06_L/R=113.1/131.5 (p=1.22e-8), DNa02(L−R)=−0.5, MDN_R=22.8 Hz`.
- **Part B (Left-Biased `LH_Odor1` Conflict + Memory & Reflex Safety, `keyed_local_mbon_pe_full_adapt`, `N=8/arm`):**
  - Pre-shadow `DNa02(L−R)`: `NoSh=+36.25 | Sh=+36.50 Hz`.
  - During shadow sweep: `NoSh=+29.75 | Sh=+0.25 Hz` (**`diff=−29.50 Hz, p=1.39e-5, d=−4.81`**).
  - Post-shadow recovery: `NoSh=+23.25 | Sh=+25.75 Hz`.
  - Trained `KC → MBON` recall `Pair(LH1−LH2)`: `NoSh=+0.3446 | Sh=+0.3510` (**`diff=+0.0064, p=0.764`** — zero corruption).
  - Final `MN9_L` Sugar / Bitter supp: `NoSh=111.4 Hz / 98.4% | Sh=113.1 Hz / 98.7%`.

---

## Stage 2a (`G_5_2a`) — Moving-Stripe Direction-Selectivity Gate (`exp_a5_02_moving_stripe_gate.py`, `654.6 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_02_moving_stripe_gate.json` & `.png`
- **Verdict:** **`FAIL`** (`Arm B ≥ 0.20: 0/4`, `Arm B > A: 0/4`; small `T5a/T5b` `DSI = -0.125, p = 0.351` only in Arm B).
- **Exact Root Cause Identified (24 s CPU/GPU Layer Diagnostic — The Optic-Lobe Twin of Arc 1's `APL` Bug!):**
  - At `600 Hz L2/L3`, `Tm1/Tm2/Tm4` fired strongly (`53.8–78.5 Hz`), `Tm9` was weaker (`6.66 Hz`, `L3 → Tm9` med `15 syn` vs `L2 → Tm1` med `105 syn`), and **`T5a` was actively hyperpolarized `−6.11 mV` below rest (`0.00 Hz`)**.
  - Active presynaptic input proxy (`syn·Hz / T5a`): **`CT1 = −7,972.7` (full) / `−6,608.0` (bar)** vs **ALL excitatory `Tm1+Tm2+Tm4+Tm9` combined = `+3,697.6` (full) / `+1,414.0` (bar)**!
  - **Physical explanation:** Just like `APL` in the Mushroom Body, **`CT1` is a single giant electrically compartmentalized amacrine neuron** whose 1,000+ local boutons inhibit individual eye columns *locally* in vivo. In a point-LIF soma, `CT1` pools spikes across the entire visual field and broadcasts massive global inhibition onto every `T5` neuron simultaneously, blacking out the motion layer.
- **Next Stage Blueprint (Stage 2a-bis → 2b → 3):** Replace point-LIF global `CT1` with **column-local compartmentalized `CT1` inhibition** (retaining 100% real `v783` `Tm → CT1 → T5` column wiring — matching our `FullConnectomeGradedAPL` architectural pattern) + graded/higher-gain `L3 → Tm9` slow channel before re-running the Moving-Stripe Gate (`G_5_2a`), then proceed to Stage 2b (pixel-to-`LPLC2/LC4` loom) and Stage 3 (Predator vs Passing Cloud, `l/v` sweep, closed-loop Sugar-vs-Shadow).

---

## Front-Door Calibration — Non-Spiking Graded Lamina `L2`/`L3` (`calibrate_lamina_front_door.py`, `56.9 s` GPU, 2026-12-29)
- **JSON:** `results/arc5/calibrate_lamina_front_door.json`
- **Connectome Weights:** **`W_csr` 100% UNTOUCHED** (`w_csr_modified = false`, `min_w = 1`, `w_syn = 0.275 mV`, `@torch.no_grad()`).
- **Important `FlyWire v783` `CT1` Side-Annotation Catch:** `CT1 idx 90883` (`side='right'` soma) innervates **`3,000 / 3,007` left-eye `T5` neurons (`56,087` syn)**, whereas `idx 79529` (`side='left'` soma) has `0` hits on left-eye `T5`. Both are zeroed in `W_csr`; `ColumnLocalCT1` binds real `idx 90883` outgoing weights onto `3,671` targets (`3,000 T5` + `671 Tm9`, `0` isolated, isotropic `sigma = 0.08, r_col = 0.16`, `kernel_mean_du = -0.00155, kernel_mean_dv = -0.00111`).
- **Why External `L2`/`L3` Input Rates Were Calibrated (Explicit Red-Team Disclosure):**
  - `L2` and `L3` are non-spiking graded lamina monopolar neurons in vivo.
  - Exact `FlyWire v783` anatomical fan-in per left-eye postsynaptic neuron:
    - `L2 → Tm1`: **`104.12` syn/cell** | `L2 → Tm2`: `90.62` | `L2 → Tm4`: `50.86`
    - `L3 → Tm9`: **`17.17` syn/cell** (**`6.063×` weaker** than `L2 → Tm1`; at `180 Hz`, `g_Tm9 = 4.26 mV < 7.0 mV` LIF threshold even with zero inhibition!)
  - Swept `3 × 4` grid (`B = 12`, `1.0 s`, `+u` bar, `BAR_SPEED = 0.75, BAR_HALF_W = 0.18, ct1_gain = 0.25`):
    - **Selected operating point (used verbatim across `exp_a5_02b`, `exp_a5_03`, `exp_a5_03b`, `exp_a5_04`):**
      - `L2_sustained = 550.0 Hz` (`r2 = 550.0 * (1.0 * dark2 + 0.80 * edge_on)`)
      - `L3 = 1500.0 Hz` (`r3 = 1500.0 * dark3`)
      - **Applied `L3/L2` rate ratio:** **`2.727×`** (strictly conservative vs `6.063×` anatomical deficit).
      - Result on `+u` bar: `Tm1=28.5, Tm2=26.3, Tm4=24.4, Tm9=10.2 Hz` (`Tm9/Tm1 = 0.36×`), `T5a=1.62, T5b=1.16, T5c=2.69, T5d=2.14 Hz` (`avg=1.90`), `LPLC2_L=0.52 Hz`, `gCT1(T5/Tm9) = −1.33 / −1.02 mV`.
      - *Note:* `in_band = 0` (none hit `T5avg >= 5.0 Hz` trial-mean within the grid ceiling `L2=550, L3=1500`), logged honestly as `FALLBACK_NO_CANDIDATE_MET_TARGET_BAND (max T5_mean_hz)` without cranking rates blindly.

---

## Local CPU Structural Audits (Zero GPU VRAM, 2026-12-29)
1. **`audit_lplc2_quadrants_and_widefield_cpu.py` (`1.7 s` CPU):** `results/arc5/audit_lplc2_quadrants_and_widefield_cpu.json`
   - **Check A — Giant inhibitory hub traps (`n_pre <= 4 & syn/pre > 500`, `16` flagged):** `CT1` #1 by `6.16×` (`n=1, 68,161 syn, 4,504 post`), `LT33` (`n=1, 11,065 syn, T5a–d`), `PVLP011` (`n=1, 4,892 syn, 108 LPLC2`), `Am1` (`n=1, 3,657`), `LPi12` (`n=1, 2,934, T5b`), `Dm17` (`n=2, 2,750/2,521.5`), `Li33` (`n=1, 2,329`), `LPi15` (`n=1, 2,294, T5a+LPLC2`), `Pm12` (`n=2, 2,027.5`), `VCH` (`n=1, 1,698`), `LPi14` (`T5b`), `LPi13` (`T5d`), `DCH` (`T5a`), `Dm14`, `cL21`.
   - **Check B — `T5a–d → LPLC2_L` 4-quadrant outward-expansion geometry (`108/108` cells):**
     - `T5a`: `n=107, syn=2,295, (−0.0001, +0.0135), angle=+90.3°`
     - `T5b`: `n=108, syn=3,171, (+0.0617, −0.0247), angle=−21.8°`
     - `T5c`: `n=107, syn=3,323, (−0.1375, +0.0101), angle=+175.8°`
     - `T5d`: `n=105, syn=2,327, (+0.1327, −0.0356), angle=−15.0°`
     - **Opposite-pair segregation:** **`T5c` vs `T5d = 169.2°` (`p_du = 5.72e-71`)**; **`T5a` vs `T5b = 112.1°` (`p_du = 1.51e-10`)**. Real `v783` synapse counts natively encode spatial opponent quadrants!
2. **`audit_lc4_lc9_pathways_cpu.py` (`4.9 s` CPU):** `results/arc5/audit_lc4_lc9_pathways_cpu.json`
   - **2-hop excitatory `L2/L3 → X → VPN_L` (syn/VPN cell):**
     - **`LC4` (`n=54`):** **`550.9` syn/cell** (`TmY3=177.4 [98% L2]`, `Tm4=131.9 [100% L2]`, `Tm2=115.2 [100% L2]`, `T2=93.5 [90% L2]`). Explains strong pixel-to-`LC4` escape activation!
     - **`LPLC2` (`n=108`):** `152.9` syn/cell (`Tm5f=51.7 [99% L3]`, `Tm20=31.3 [70% L3]`, `Tm4=18.7`) + direct `T5c (+29.5)`, `T4c (+29.0)`, minus giant `PVLP011 (−45.3)`.
     - **`LC31a` (`n=18`):** `130.7` syn/cell; **`LC6` (`n=65`):** `69.3` syn/cell.
     - **`LC9` (`n=87`, #1 `DNp09` Freeze driver):** **`30.5` syn/cell (`18.1×` weaker than `LC4`)** vs **`PVLP004,PVLP005 = −97.7` syn/cell** inhibition (`> 3×` its total 2-hop drive). Explains why `LC9_L → DNp09_L` stayed `0.00 Hz` from OFF-only `L2/L3` pixels!

---

## Stage 2a-bis (`G_5_2a_bis`) — Column-Local `CT1` Moving-Stripe Gate (`exp_a5_02b_column_local_ct1_stripe.py`, `1,455.6 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_02b_column_local_ct1_stripe.json` & `.png`
- **Verdict:** **`FAIL`** (`Arm B ≥ 0.20: 0/4`, `Arm B > A: 0/4`) — **zero hand-wired directionality, `W_csr` untouched!**
- **Causal `ColumnLocalCT1` Result (`B=8`, `BAR_SPEED=0.75, BAR_HALF_W=0.18, DUR_MS=2000`):**
  - **Cloud-Dim Suppression (Arm B vs Arm C ablated):** **`72.0%`** (`T5` mean **`4.217 vs 15.040 Hz`, `diff=−10.823, p=3.77e-33, d=−456.12`**; per-active-pixel bar vs cloud: `~8.3 vs ~4.2 Hz/pixel`).
  - **Arm B (`Biophysical_Tau + LocalCT1`, `ct1_gain=0.25`) vs Arm C (`CT1 Ablated`, `gain=0.0`) Best-Axis `DSI`:**
    - `T5a`: `B = +0.0095 (p=2.07e-4)` vs `C = −0.0013 (p=0.233)` (**`7.3×` stronger**)
    - **`T5b`:** **`B = −0.0429 (p=3.51e-13)`** vs `C = −0.0037 (p=0.014)` (**`11.6×` amplification from strictly isotropic `CT1`!**)
    - `T5c`: `B = −0.0038 (p=0.017)` vs `C = +0.0007 (p=0.312)`
    - `T5d`: `B = −0.0052 (p=0.048)` vs `C = +0.0026 (p=2.43e-3)`
  - **Arm A (`Uniform 20 ms + LocalCT1`):** `Tm9=18.6 Hz` (nearly matched `Tm1=22.3 Hz`), vs Arm B `Tm9=9.0 Hz` (`tau_m=65 ms` attenuates response to `tau_syn=5 ms` pulses); `T5b DSI = −0.037 (p=8.34e-9)`.
  - **Physical reason `|DSI| < 0.20`:** `BAR_HALF_W=0.18` (`0.36` width) is `~18×` wider than the `~0.02` column spacing between `Tm1/2/4` and `Tm9`, washing out the `~26 ms` arrival lag inside a `480 ms` dwell.

---

## Stage 2b & 3a (`G_5_3a` & `l/v` Curve) — Full Pixel-to-Escape Looming (`exp_a5_03_pixel_looming_and_lv.py`, `464.9 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_03_pixel_looming_and_lv.json` & `.png`
- **Stage 1 VPN shortcut:** **100% UNPLUGGED** — all input enters strictly at left-eye `L2 + L3` pixels (`W_csr` untouched, `min_w = 1`, `ColumnLocalCT1`).
- **Verdict:** **`G_5_3a = FAIL`** (`LPLC2=False, DN=False` due to `Expanding_Loom` vs `Shrinking_Shadow`).
- **Part A (`l/v = 30 ms`, `1.2 s`, `N=8/arm`, exact millisecond-by-millisecond luminance-matched `Passing_Cloud`):**
  - `Quiet_Baseline`: `0.00 Hz` across every layer.
  - **`Passing_Cloud`:** **`0.00 Hz` across every single tracked layer** (`T5a`, `LPLC2_L`, `LC4_L`, `DNp01_L`, `DNp04_L`, `DNp06_R`, `DNp09_L`, `DNa02`).
  - `Expanding_Loom`: `T5a=0.34`, **`LPLC2_L=0.20 Hz (vs Cloud p=4.66e-7, d=+8.81)`**, `LC4_L=2.78`, **`DNp01_L (GF)=1.35 Hz mean / 18.8 Hz peak (vs Cloud p=3.42e-3)`**, **`DNp04_L=9.58 Hz mean / 87.5 Hz peak (vs Cloud p=8.50e-11)`**, **`DNp06_R=1.04 Hz (vs Cloud p=1.57e-3)`**, `DNp09_L=0.00`, `DNa02(L−R)=+5.10 Hz`.
  - `Shrinking_Shadow` *(onset-flash confound caught in PSTH!)*: `T5a=0.37, LPLC2_L=0.24, LC4_L=2.89, DNp01_L=2.08, DNp04_L=9.48, DNp06_R=1.77 Hz` — **peaked at `t = 30.0 ms`** because reversing `Expanding_Loom` flashed a full-eye dark disk instantaneously ON at `t = 0`. (`Expanding_Loom` ramped silently and burst right at collision `1,025–1,070 ms`!)
- **Part B (`l/v` Speed Sweep, `N=8/speed`) — Monotonic `TTC ∝ l/v` Scaling!**
  - `l/v=10 ms`: `LPLC2 peak=0.6 Hz (TTC=−32.5 ms)`, `LC4=6.5`, `DNp01_L peak=50.0 (TTC=−45.0 ms)`, `DNp04_L=12.5`, `DNp06_R=18.8`, `DNp09_L=0.0`
  - `l/v=20 ms`: `LPLC2 peak=1.7 Hz (TTC=+20.0 ms)`, `LC4=11.5`, `DNp01_L peak=50.0 (TTC=−5.7 ms)`, `DNp04_L=50.0`, `DNp06_R=12.5`, `DNp09_L=0.0`
  - `l/v=40 ms`: `LPLC2 peak=3.0 Hz (TTC=+42.5 ms)`, `LC4=25.5`, `DNp01_L peak=50.0 (TTC=+5.0 ms)`, `DNp04_L=112.5`, `DNp06_R=50.0`, `DNp09_L=0.0`
  - `l/v=80 ms`: `LPLC2 peak=3.1 Hz (TTC=+120.0 ms)`, `LC4=46.2`, `DNp01_L peak=87.5 (TTC=+127.5 ms)`, `DNp04_L=150.0`, `DNp06_R=62.5`, `DNp09_L=0.0`
  - *Honest biological note:* `DNp01_L`/`LPLC2_L` `TTC` matches canonical `θ_thresh ≈ const` scaling cleanly; however, `LC4` peak rose for slower `l/v` rather than faster `l/v` (because fast `l/v=10 ms` outran our `20 ms` frame step).

---

## Stage 2b Follow-Up (`G_5_3a_preadapted`) — Pre-Adapted Shrinking-Shadow Control (`exp_a5_03b_shrinking_preadapted_control.py`, `213.3 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_03b_shrinking_preadapted_control.json` & `.png`
- **Protocol:** `300 ms` steady pre-adaptation hold (`Shrinking_Shadow_PreAdapted` holds full dark disk steady for `300 ms` before shrinking, eliminating the `t=0` onset flash) followed by `1.2 s` scored motion window (`N=8/arm`). Original `exp_a5_03` (`G_5_3a = FAIL`) preserved untouched.
- **Verdict:** **`G_5_3a_preadapted = FAIL`** (`LPLC2=False, DN=False`) — **clean, unambiguous mechanistic result!**
  - `Passing_Cloud_PreAdapted`: **`0.00 Hz` across every layer.**
  - `Expanding_Loom_PreAdapted`: `T5a=0.35, LPLC2_L=0.21 (vs Cloud p=8.48e-8), LC4_L=2.80, DNp01_L=0.94 (vs Cloud p=0.038), DNp04_L=9.79 (vs Cloud p=2.68e-11), DNp06_R=0.83 Hz` (silent until collision `1,000–1,200 ms`).
  - `Shrinking_Shadow_PreAdapted`: `T5a=0.34, LPLC2_L=0.24 (vs Loom p=0.014, diff=−0.034), LC4_L=2.75, DNp01_L=0.94 (p=1.000), DNp04_L=9.69 (p=0.694), DNp06_R=0.94 (p=0.812) Hz` (bursts during `t=0..200 ms` rapid edge recession, then silent).
  - **Root cause proven:** Our OFF-only `L2/L3` + `ColumnLocalCT1` riverbed cleanly achieves **spatial edge-contrast vs uniform-cloud rejection (`0.00 Hz` Cloud vs `9.79 Hz` `DNp04_L`)**, but **not yet expansion-vs-contraction selectivity**, because `LC4` (`550.9` non-directional 2-hop `L2` edge synapses/cell) dominates `DNp01/DNp04` firing on any fast dark edge while `T5` `|DSI|` remains `0.01–0.04`.

---

## Stage 3b (`G_5_3c`) — Full-Pathway Pixel Sugar-vs-Shadow Conflict Arena (`exp_a5_04_sugar_vs_shadow_arena.py`, `671.7 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_04_sugar_vs_shadow_arena.json` & `.png`
- **Verdict:** **`PASS` (`3/3`: `loom_escape_beats_both=True, memory_safe=True, reflex_safe=True`)** — zero VPN shortcuts, `keyed_local_mbon_pe_full_adapt`, `B=24 (N=8/arm)`.
- **Conflict Window (`500 ms pre + 1000 ms pixel stim + 500 ms post`, left-biased `LH_Odor1` `160L/60R`):**
  - `No_Shadow`: `DNa02(L−R) = +40.00 / +30.25 / +25.50 Hz`, `LPLC2_L=0.00, DNp01_L=0.00, DNp04_L=0.00, DNp06_R=18.62 Hz`.
  - `Passing_Cloud`: `DNa02(L−R) = +40.75 / +29.00 / +27.50 Hz`, `LPLC2_L=0.00, DNp01_L=0.00, DNp04_L=0.00, DNp06_R=17.88 Hz`.
  - `Expanding_Loom_20ms`: `DNa02(L−R) = +35.75 / +27.75 / +21.00 Hz`, `LPLC2_L=0.09, DNp01_L=0.00`, **`DNp04_L=3.75 Hz` (vs `No_Shadow` & `Passing_Cloud`: `p=7.64e-8, d=+11.46`)**, `DNp06_R=17.88 Hz`.
  - *Honest tension vs Stage 1:* Under active `160L/60R` odor tracking, raw `L2/L3` pixels selectively fired `DNp04_L` & `LPLC2_L` without activating `DNp01_L` (`0.00 Hz`), shifting `DNp06_R` (`17.88 vs 18.62 Hz`), or overriding `DNa02(L−R)` (`diff=−2.50 Hz, p=0.340`).
- **Consolidated Memory & Reflex Integrity:**
  - Frozen recall `Pair(LH1−LH2)`: `No_Shadow=+0.3530 | Passing_Cloud=+0.3367 | Expanding_Loom_20ms=+0.3672` (**`diff=+0.0141, p=0.568`** — zero corruption).
  - Final `MN9_L` Bitter suppression: `No_Shadow=98.4% | Passing_Cloud=97.4% | Expanding_Loom_20ms=96.9%` (all comfortably `>= 90%`).

---

## Self-Audit Verification (2026-12-29)
- **`py_compile`:** `11/11` Arc 5 Python scripts passed.
- **AST zero-backprop scan:** `0` occurrences of `.backward`, `.optim`, or `requires_grad=True` across all `11` scripts.
- **Finite-JSON check:** `10/10` Arc 5 JSON files free of `NaN`/`Inf`.
- **Frozen baseline check:** Zero modifications to Arc 1–4.5 docs, `README.md`, or `paper/`.

---

## Mac M4 Cross-Specimen & Red-Team Audits (Direct 1 Gbps Ethernet, `Job 28+29`, 2026-12-29)
### Job 28 — `MaleCNS v1.0` Optic-Lobe Cross-Check (`results/arc5/audit_malecns_optic_lobe_mac.json`, `5.6 s` CPU)
- **Dataset:** `164,587` neurons, `25,563,197` edges, `5,918` properly labeled `histamine` neurons (`R1–6` lacks `v783`'s broken ACh/Glut label bug!).
- **Lamina → Tm fan-in asymmetry (`L2→Tm1 / L3→Tm9`):** `L2→Tm1=115.60`, `L2→Tm2=125.25`, `L2→Tm4=97.60`, `L3→Tm9=27.76` → **`4.165×` ratio** (confirms `v783`'s `6.063×` is conserved real biology!).
- **Optic-lobe "tiny hairs" (`< 5` syn):** `T5→LPLC2`: `18,322` edges, `66,874` syn, med `3.0`, **`70.4%` edges / `42.8%` syn `< 5`**; `T4→LPLC2`: `15,087` edges, `46,067` syn, med `2.0`, **`79.3%` edges / `55.1%` syn `< 5`** (confirms `min_w = 1` requirement!).
- **Giant inhibitory hubs conserved (including contralateral `CT1` rule!):**
  - `CT1`: `n=2, 253,693` syn (`T5=145,361, Tm9=17,277, LPLC2=4`); `CT1_L` (`bodyId 10009, somaSide='L'`) sends `80,978` syn exclusively to **right-eye** `T5a–d`!
  - `LT33`: `n=2, 36,885` syn (`T5=35,067, Tm9=201`).
  - `PVLP011`: `n=2, 57,159` syn (`LPLC2=9,657`).
- **`DN` excitatory inputs conserved:**
  - `DNp01` (GF): `#1 LC4 = 6,362`, `#2 LPLC2 = 4,862`.
  - `DNp09` (Freeze): `#1 LC9 = 1,977`, `#2 LC31a = 763`.
- **`T5a–d → LPLC2` 4-quadrant native hex coordinates (`assignedOlHex1/2`, Right Eye):**
  - **`T5a` vs `T5b` = `170.2°`** (`p_dhex1 = 7.87e-42`, `p_dhex2 = 1.71e-51`)
  - **`T5c` vs `T5d` = `178.8°`** (`p_dhex1 = 1.53e-73`, `p_dhex2 = 3.37e-79`)
  - **`T5a` vs `T5c` = `87.7°`** | **`T5b` vs `T5d` = `79.0°`** (textbook Euclidean orthogonal cross!).

### Job 29 — Independent Mac Red-Team Audit (`results/arc5/mac_arc5_redteam_audit.json`, `e89f136`)
- **Code integrity:** `PASS_WITH_DOC_TYPO` (`0` backprop, `0` shortcuts, `W_csr` untouched, `CT1 idx 90883` & isotropic bias `<0.002` verified; stale docstring `79529` in `ct1_local.py` fixed post-audit).
- **Data & frozen baseline:** `PASS_WITH_LOG_NUANCES` (`10/10` finite JSON, stats verified to `3.3e-16`, `0` frozen Arc 1–4.5/`paper/` edits).
- **All 6 Red-Team Findings Logged Verbatim:**
  1. **`[HIGH] RT_A5_01`:** `G_5_3c` (`exp_a5_04`) marked `PASS` via `DNp04_L = 3.75 Hz` alone, while `DNp01_L (GF) = 0.00 Hz`, `DNp06_R` flat (`17.88 vs 18.62 Hz`), and `DNa02(L−R)` unshifted (`+27.75 vs +30.25 Hz, p=0.340`) — should not be overclaimed as full behavioral odor-override.
  2. **`[HIGH] RT_A5_02`:** `exp_a5_03` Part B `LC4` `l/v` peak curve is inverted vs biology (originally suspected `20 ms` aliasing — *tested directly in `exp_a5_03c` at `2 ms` below and found still inverted!*).
  3. **`[HIGH] RT_A5_03`:** Zero expansion-vs-contraction selectivity and ipsilateral (`+5.10 Hz`) steering polarity from raw `L2/L3` pixels.
  4. **`[MEDIUM] RT_A5_04`:** Earlier `exp_a5_03` summary mixed `max(mean_psth)` in Part A with `mean(per_lane_peak)` in Part B, and omitted weak `v`-axis retinotopy correlation.
  5. **`[MEDIUM] RT_A5_05`:** Memory safety uses non-rejection `p >= 0.05` at `N=8` instead of equivalence testing (TOST); post-hoc best-axis `DSI` selection; unphysiological `L2/L3` rates (`550/1500 Hz`).
  6. **`[LOW] RT_A5_06`:** Stale `CT1 idx 79529` docstring in `ct1_local.py` (fixed!); `THEORY_ARC5.md` table left `Pending` (closed below!); shared `src/neurons.py` gained backwards-compatible optional `tau_m_vec=None`.

---

## Option 1 Step A (`G_5_2a_opt1`) — `2 ms` Fine-Edge, Graded Slow-`L3` & `LT33` Check (`exp_a5_02c_fine_edge_and_slow_tm9_dsi.py`, `1,226.2 s` GPU, 2026-12-29)
- **JSON / PNG:** `results/arc5/exp_a5_02c_fine_edge_and_slow_tm9_dsi.json` & `.png`
- **Protocol:** `CHUNK_STEPS = 20` (`2.0 ms` frames, `10×` finer), `BAR_HALF_W = 0.05`, `BAR_SPEED = 0.45`, `DUR_MS = 1500.0`, `B = 8`, uniform `τ_m = 20 ms` (keeps `Tm9` at `5.5–9.1 Hz` alongside `Tm1` at `7.6–13.2 Hz`), zero hand-wired directionality.
- **Verdict:** **`G_5_2a_opt1 = FAIL`** (`0/4 ≥ 0.20`), **but maps the exact additive point-LIF `DSI` ceiling (`4.2×` amplification, `4/4` statistically directional!):**
  - `Arm A (RawL3, CT1=0.25)`: `mean |DSI| = 0.0147` (`T5a=−0.0192 p=2.50e-4, T5b=−0.0266 p=3.41e-6, T5c=−0.0084 p=0.030, T5d=−0.0046 p=0.275`).
  - `Arm B (SlowL3 τ=45 ms, CT1=0.25)`: **`mean |DSI| = 0.0432`** (`T5a=−0.0085 p=0.269, T5b=−0.0626 p=1.21e-8, T5c=−0.0587 p=1.15e-10, T5d=+0.0430 p=7.51e-6`).
  - `Arm C (SlowL3 + NoLT33)`: `mean |DSI| = 0.0435` (`T5a=−0.0105, T5b=−0.0596, T5c=−0.0589, T5d=+0.0449`) — **identical to Arm B; cleanly rules out `LT33`!**
  - `Arm D (SlowL3, CT1=0.45)`: **`mean |DSI| = 0.0620` (`4.2×` vs Arm A, ALL `4/4` significant!):**
    - `T5a`: `best=u`, **`DSI=−0.0575 (p=1.18e-3)`**
    - `T5b`: `best=v`, **`DSI=−0.0549 (p=2.38e-3)`**
    - `T5c`: `best=v`, **`DSI=−0.0898 (p=5.56e-7)`**
    - `T5d`: `best=u`, **`DSI=+0.0458 (p=5.90e-4)`**

---

## Option 1 Step B (`G_5_3a_opt1`) — `2 ms` Looming, `PVLP011` Causal Check & `2 ms` `l/v` Curve (`exp_a5_03c_fine_looming_and_pvlp011_check.py`, `798.5 s` GPU, 2026-12-29)
- **JSON / PNG:** `results/arc5/exp_a5_03c_fine_looming_and_pvlp011_check.json` & `.png`
- **Config:** `--slow-l3 --ct1-gain 0.45` (`2.0 ms` frames, `300 ms` pre-adapt hold + `1.2 s` motion window, `B = 8`).
- **Verdict:** **`FAIL`** (`Intact_PVLP011_pass=False, PVLP011_Zeroed_pass=False`).
- **Part A (`Passing_Cloud` = `0.00 Hz` on every layer in both arms):**
  - `Intact_PVLP011`: `Expanding_Loom` `LPLC2=0.1505 (vs Cloud p=6.10e-8)`, `DNp01=1.25, DNp04=6.35, DNp06_R=0.42 Hz` vs `Shrinking` `LPLC2=0.2160 (p=1.81e-6), DNp01=0.73 (p=0.178), DNp04=6.67 (p=0.197), DNp06_R=0.42 Hz`.
  - `PVLP011_Zeroed`: `Expanding_Loom` `LPLC2=0.2913 (2× gain!)`, `DNp01=1.77, DNp04=6.98, DNp06_R=1.77 (4.2×!)` vs `Shrinking` `LPLC2=0.4475 (p=7.05e-14), DNp01=2.08 (p=0.409), DNp04=8.33 (p=2.73e-4), DNp06_R=2.60 (p=0.019)`. **Clean proof:** `PVLP011` is a real gain brake, NOT the missing expansion-vs-contraction switch.
- **Part B (`2 ms`-Frame `l/v` Speed Sweep, `Intact_PVLP011`, `mean(per_lane_peak)`):**
  - `l/v=10 ms`: `LPLC2 pk=0.6 (TTC=−102.75 ms)`, `LC4 pk=5.4`, `DNp01 pk=37.5 (TTC=−84.0 ms)`, `DNp04 pk=0.0`
  - `l/v=20 ms`: `LPLC2 pk=1.5 (TTC=−6.25 ms)`, `LC4 pk=8.9`, `DNp01 pk=50.0 (TTC=−44.43 ms)`, `DNp04 pk=50.0`
  - `l/v=40 ms`: `LPLC2 pk=2.1 (TTC=+23.75 ms)`, `LC4 pk=18.6`, `DNp01 pk=31.2 (TTC=−14.5 ms)`, `DNp04 pk=100.0`
  - `l/v=80 ms`: `LPLC2 pk=3.0 (TTC=+83.0 ms)`, `LC4 pk=28.4`, `DNp01 pk=43.8 (TTC=+69.86 ms)`, `DNp04 pk=106.2`
  - **Key takeaway:** Monotonic `TTC ∝ l/v` replicated cleanly at `2 ms`. **`LC4` stayed inverted (`5.4 → 28.4 Hz`) even at `2 ms` frames**, cleanly disproving `20 ms` frame aliasing (`RT_A5_02`) — `LC4` integrates sustained dark-edge area under our additive `L2` OFF drive rather than velocity differentiation.

---

## Arc 5 Close-Out Status (2026-12-29)
- **Arc 5 is CLOSED** (`THEORY_ARC5.md` updated to `CLOSED`).
- **Next:** Mac Job 30 (`audit_arc6_cx_and_shunting_prep_mac.json`) dispatched over direct 1 Gbps Ethernet (`msg 565`, `thread t_b8a2abd5`, `49.6 ms`) to prepare Arc 6 (Central Complex compass/steering) and optional Arc 5.5 (conductance-based shunting `T5`).
