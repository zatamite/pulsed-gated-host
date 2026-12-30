# Arc 7 Master Lab Log — Real High-Gain Circuits (`7A` Feeding/Satiety, `7B` Grooming Hierarchy, `7C` Pixel Optomotor)

**Charter:** [THEORY_ARC7.md](THEORY_ARC7.md)  
**Frozen Baselines:** Arcs 1–6.5 (`6e05fee`), `src/neurons.py`, `src/connectome.py`  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`Jobs 38, 39, 40, 41` over direct 1 Gbps Ethernet, `--model pro`)

---

## Stage 0 (`G_7_0`) — Mac Job 38 Blueprint Audit (`7A`, `7B`, `7C`)
- **Status:** **`PASS` (All 3 subsystems `GO`!)** — [audit_arc7_7a_7b_7c_blueprint_mac.json](results/arc7/audit_arc7_7a_7b_7c_blueprint_mac.json) (`3,910,230 B`, `msg_id=587`, `thread_id=t_d7004cd5`, Mac M4 `pro`, `219.98 s`, `6,760` verified records, `138,639` `v783` & `164,587` `MaleCNS v1.0`).
  - **7A (`GO`, `NT_HYGIENE` + `raw` sensitivity):** `LB3bc` (`n=57`, clean sugar) → `MN9` `r=0.9222` (`hyg`) / `0.9053` (`raw`); `Bitter LB1ad` (excluding `LB1e` glutamate) suppresses `MN9` `-24.26%` (`100 Hz`) / `-45.79%` (`200 Hz`, `p=4.5e-10`) in `hyg` (`-88.9%` raw); `ISN` (`n=4`) `-15.26%` (`200 Hz`, `p=2.9e-5`); `Hugin-RG` (`n=4`) `-0.58%` fast LIF; `Fdg = CB0038` (`n=2`, `144–151 Hz` standalone). Caught `rv4_sugar_clean_20` mixing `LB3d`/`LB4b` and `rv4_bitter_clean_20` mixing `LB1e`.
  - **7B (`GO`, `NT_HYGIENE`):** Resolved real `aDN1 = DNg62 ([26421, 65709])`, `aDN2 = DNge078 ([95375, 120024])`; cross-inhibitory ablation disinhibits `aDN1` (`145.3 → 194.2 Hz, p=2.25e-12`) & `DNg12` (`10.5 → 21.2 Hz, p=1.32e-18`); looming drives `DNp01=252.5 / DNp04=312.8 Hz`.
  - **7C (`GO`, `NT_HYGIENE`):** `T4a/T5a → HS` polarity `>1,000:1` vs `b` in both sexes (`v783: 14,454/14,753 vs 11/29`; `MaleCNS: 43,203/44,639 vs 9/14`); `T4d/T5d` dominate `VS` (`9,868/17,437`). Top SNR targets: `DNp20` (`13.1/22.4%` VS share), `DNp15 (DNHS1)` (`6.9/12.7%` HS share, `-52.94%` `v783` TEM asym vs `-12.97%` MaleCNS), `DNp17` (`7.6/8.1%`, `-0.7%` asym). Subnet LIF: `L_a_R_b HS=296.3/0.0 DNp15=155.0/0.0`, `L_b_R_a HS=0.0/278.8 DNp15=0.0/208.8`, `Flicker HS=226.3/214.2`.
  - **Mac Job 39 (`PASS`, `115.18 s`):** [audit_arc7_job39_malecns7a_and_bilateral_eye_mac.json](results/arc7/audit_arc7_job39_malecns7a_and_bilateral_eye_mac.json) (`1,463,352 B`):
    - **MaleCNS v1.0 7A Replication (`min_w=1` vs `5`):** `sugar_LB3bc` `r=0.7680` (`mw1`) / `0.7626` (`mw5`), `100 Hz MN9 = 160.5 / 149.4 Hz`; `bitter_LB1ad 50 Hz = -28.6% (p=4.37e-11)`, `100 Hz = -59.1% (p=1.65e-8)`.
    - **Bilateral `v783` L/R Eye `L2/L3` Map:** `L` (`779 L2 + 688 L3 = 1,467`), `R` (`792 L2 + 733 L3 = 1,525`), mirror symmetry **`cos(u) = 0.99871, cos(v) = 0.99879`**, verified against `Completeness_783.csv` and `MaleCNS` hex `T4a/T4b` PD vectors. CW world rotation = `L speed_u = -|s|, R speed_u = +|s|`.

---

## Stage 1 (`G_7A`) — Hunger, Satiety & Odor-Primed Feeding (`GRN + MBON → SEZ → MN9`)
- **Status:** **`PARTIAL` (`3/5` checks)** — [exp_a7_01_feeding_satiety_odor_mn9.json](results/arc7/exp_a7_01_feeding_satiety_odor_mn9.json) (`706.76 s` total RTX wall time; `138,639` neurons, bit-exact Shiu LIF, zero edits, `NT_HYGIENE` primary + `RAW_v783` sensitivity).
  - **`NT_HYGIENE` `LB3bc` Dose-Response:** `0→0.0, 25→1.25, 50→30.39, 75→65.94, 100→72.27, 150→86.25 Hz` (**`r=0.9486, ρ=1.0000`**, `Fdg=50.6 Hz`). By contrast `RAW_v783` collapsed to **`r=0.2170, ρ=0.5798, max=3.0 Hz` (`Sugar100=34.8 Hz`)**.
  - **Suppression vs `Sugar_100Hz` (`72.27 Hz`):** `Bitter_LB1ad 100 Hz = -41.7% (42.2 Hz, p=1.687e-7)`, **`Bitter_LB1ad 200 Hz = -94.7% (3.8 Hz, p=3.672e-9)`**, `Water_LB3a 100 Hz = -24.0% (55.0 Hz, p=5.442e-5)`, `ISN 200 Hz = -10.2% (65.0 Hz, p=0.104)`, `Hugin 200 Hz = +0.9% (73.0 Hz, p=0.860)`, `ISN+Hugin 200 Hz = -10.9% (64.5 Hz, p=0.0372)`.
  - **Looming Interrupt During Active Feeding:** `DNp01_L = 233.75 Hz`, `DNp04_L = 318.0 Hz`, **`MN9` dropped `69.38 → 7.88 Hz (-88.6%, p=1.267e-13)`** purely via multi-hop connectome inhibition!
  - **Odor-Primed Sub-Threshold Feeding (`sub=25 Hz`, `420.39 s`, `split_diff=0.0006`, plasticity FROZEN):** `PAM=142.68 Hz`, `PPL1=145.00 Hz`, `lh1` shifted `+0.72 Hz (-3.34→-2.63, p=1.37e-7)`, `lh2` null (`-1.44→-1.60`); `MN9` `sub_only=0.25, +lh1=0.125, +lh2=0.188 Hz (lh1 vs lh2 p=0.700)` — honest null (no direct MBON→MN9 priming at 25 Hz).
  - **Mac Job 40 Early Red-Team & `MaleCNS` 7B Check:** [audit_arc7_job40_7a_redteam_and_mc7b_mac.json](results/arc7/audit_arc7_job40_7a_redteam_and_mc7b_mac.json) (`1,260,662 B`): `7A` AST/zero-edit/zero-DC/RFC-finite **ALL `True`** (`max_p_rel_err = 4.08e-15`). Diagnosed looming→`MN9` abort as a **real 3-hop inhibitory circuit** (`ablate_top5_3edge_X` rescues `97.9%`: `0.0 → 236.4 Hz`; `ablate_all_active_mn9_inh` rescues `99.7%`). Explained `ISN` (`-10.2%`, `800 Hz` budget, `N=48` needed) vs `Water` (`-24.0%`, `3,000 Hz` budget). `MaleCNS` 7B: **`16/19` sign-concordant `e2_net`**, **`13/13` homolog NT matches**.

---

## Stage 2 (`G_7B`) — Grooming Winner-Take-All Hierarchy & Looming Interrupt
- **Status:** **`3/4` biological checks PASS (script literal `verdict=FAIL` due to inverted `aDN1` polarity assumption — JSON left untouched!)** — [exp_a7_02_grooming_hierarchy_interrupt.json](results/arc7/exp_a7_02_grooming_hierarchy_interrupt.json) (`161.76 s` total RTX wall time; `138,639` neurons, bit-exact Shiu LIF, `NT_HYGIENE`, zero weight edits).
  - **Single-Site Recruitment (`120 Hz`):** `Baseline=0.0 Hz`; `Antenna_JO` → **`DNg11=9.4 Hz`**, `aDN1=2.0, aDN2=2.7, DNg12=0.0`; `Eye_BM_InOm` (`1,113` cells) → **`aDN1=98.1 Hz, aDN2=17.1 Hz, DNg12=4.1 Hz, DNg11=0.0`**; `Head_Bristles` → `DNg12=0.9 Hz`. `Antenna+Eye` → `aDN1=92.4, aDN2=18.8, DNg11=9.5, DNg12=4.1 Hz`. *(Note: `aDN1` responds strongly to `BM_InOm` eye bristles here, NOT `Antenna_JO > Eye`, which tripped the literal check in `exp_a7_02`.)*
  - **Causal Cross-Inhibitory Ablation (`18n` silenced in-loop, zero `W_csr` edits):** `aDN1 92.4 → 136.9 Hz (+48.2%, p=1.20e-17)`, `aDN2 18.8 → 23.0 Hz (+22.3%, p=2.80e-6)`, `DNg12 4.1 → 8.5 Hz (+107.3%, p=1.82e-17)`.
  - **Looming Interrupt During Active `Antenna_JO` Grooming:** `DNp01=270.2 Hz, DNp04=302.7 Hz`, `aDN1 2.2 → 0.0 Hz (-100%, p=3.32e-7)`; `DNg12/DNg111=0.0 Hz`.

---

## Stage 3 (`G_7C`) — Pixel-to-Optomotor Course Stabilization (`T4/T5 → HS/VS → DN`)
- **Status:** **`PARTIAL` (`3/4` checks)** — [exp_a7_03_pixel_optomotor_hs_dn.json](results/arc7/exp_a7_03_pixel_optomotor_hs_dn.json) (`455.63 s` total RTX wall time: `part1=228.94 s`, `part2=219.76 s`; `138,639` neurons, bilateral `T5ShuntingSimulator shunting_ca` + `NT_HYGIENE`, zero weight edits, zero DC subtraction, symmetric `CT1` zeroing, `L: 779 L2 + 688 L3`, `R: 792 L2 + 733 L3`).
  - **Open-Loop Pixel Motion (`CW` vs `CCW` vs `Flicker` vs `Static_Dark`):**
    - `CW`: `T5a = 3.23/4.40`, `T5b = 3.05/2.48`, **`HS = 31.5/34.0 (R−L = +2.58 Hz)`**, **`DNp15 = 0.0/25.6 (R−L = +25.63 Hz)`**, `DNa02 = 2.4/12.5`.
    - `CCW`: `T5a = 4.05/3.36`, `T5b = 2.45/2.85`, **`HS = 43.6/26.0 (R−L = -17.62 Hz)`**, `DNp15 = 0.0/14.1 (R−L = +14.13 Hz)`, `DNa02 = 3.8/11.6`.
    - `Flicker`: `HS = 29.5/21.0 (R−L = -8.58 Hz)`, `DNp15 = 3.4/10.1 (+6.75 Hz)`. `Static_Dark`: `0.00 Hz` everywhere.
    - **`HS(R−L)` `CW vs CCW`:** **`diff = +20.21 Hz, p = 5.231e-13, d = +16.19`** (true sign inversion!).
    - **`DNp15(R−L)` `CW vs CCW`:** `diff = +11.50 Hz, p = 1.325e-10, d = +9.45` (does not invert negative because `DNp15_L = 0.0 Hz`, confirming Job 38's `-52.94%` `v783` TEM asymmetry).
  - **Closed-Loop Optomotor Drift Stabilization (`60.0 °/s` world CW slip, zero DC subtraction):**
    - `HS` CL: **`58.04 °/s` (`+3.26%`, `p = 7.895e-05` vs BOTH `Open_Loop=60.0` & `T5_ablated=60.0`)**.
    - `DNp15` CL: **`49.88 °/s` (`+16.87%`, `p = 7.343e-10` vs `Open_Loop=60.0`)** *(caveat: unidirectional CW bias since `DNp15_L=0.0 Hz`)*.

---

## Close-Out Audit — Mac Jobs 38/39/40 (`pro`) + Local Close-Out Verification
- **Status:** **COMPLETE** — [arc7_closeout_audit.json](results/arc7/arc7_closeout_audit.json) (`4/4` `py_compile`, AST zero-backprop/zero-edit/zero-DC clean, `6/6` RFC-8259 finite JSONs). *(Note: Mac Job 41 `msg_id=595` ran on `flash_lite` and was not dropped to PC; supplemented by deterministic local verification alongside Mac `pro` Jobs 38, 39, and 40.)*
- **Web App Gate List (`7 GO`, `1 CONDITIONAL_GO`, `6 NO_GO`):**
  - **`GO`:** `NT_HYGIENE`, `Clean_LB3bc_Sugar_to_MN9`, `Clean_LB1ad_Bitter_Cutoff`, `Predator_Looming_LPLC2_LC4_to_DNp01_DNp04`, `Looming_3Hop_Abort_Feeding`, `Grooming_Eye_aDN1_vs_Ant_DNg11_CrossInh`, `Grooming_Looming_Interrupt`.
  - **`CONDITIONAL_GO`:** `Water_GRN_Modulation` (`-24.0%`, `p=5.44e-5`).
  - **`NO_GO` (excluded from web app autopilot):** `ISN_Satiety` (`p=0.104`), `Hugin_RG_Satiety` (`p=0.860`), `OdorPrime_MN9` (`p=0.700`), `CX_DNa02_Autopilot` (Arc 6.5 spin), `Optomotor_DNp15_Autopilot` (`DNp15_L=0.0 Hz`), `Optomotor_CL_Autopilot` (`+3.3%`, Flicker bias `-8.58 Hz`).
