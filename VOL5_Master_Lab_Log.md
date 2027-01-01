# Volume 5 Master Lab Log — Kickoff (`V5.1`–`V5.4`)

All numbers logged verbatim from strict RFC-8259 JSON outputs under `v5/results/`. Zero backprop, strictly `@torch.no_grad()`, zero edits to frozen Volumes 1–4.

---

## `V5.1` — Steering-MN Synaptic Autopsy & `DNa02` 3D Turning Positive Control (`PASS`)
- **Script:** `v5/experiments/exp_v5_01_steering_mn_autopsy_and_yaw.py`
- **Result:** `v5/results/exp_v5_01_steering_mn_autopsy_and_yaw.json` (`wall = 242.6 s`)
- **Part A (CPU `MaleCNS v1.0 min_w=1`):**
  - `vnc_motor = 708`, `mapped_v32b = 252`, `unmapped_leg_cand = 76`
  - `DNa02` unmapped 2-hop leg share: **`6.84%`** (`93.16%` already mapped!)
  - `DNa02_R`: `h1_map = 488, h1_unm = 59, h2_map = 916,944, h2_unm = 63,551 (6.5%)` — top unmapped: `Fe reductor MN (20)`, `Ta levator MN (5)`, `ltm2-femur MN (12)`
  - `DNa01_R`: `9.3%` unmapped | `DNb01_R`: `6.0%` unmapped | `DNp15_R`: `12.0%` unmapped
- **Part B (RTX + MuJoCo `.venv_v2` CRN, `n = 16`/cond, `2,000 ms`, `ALPHA_RIN = 1.0`, `gi = 0.0080`):**
  - `DNa02_R_180`: `yaw = -13.90 ± 11.59°`, `dx = +0.29 mm`, `up = 1.000`, `DNa02_RL = +180.8 Hz`, `ThC_pro_RL = +6.84 Hz`, `ThC_ret_RL = -13.31 Hz`, `pop = 6.17 Hz`
  - `DNa02_L_180`: `yaw = -2.65 ± 12.77°`, `dx = -0.03 mm`, `up = 1.000`, `DNa02_RL = -175.1 Hz`, `ThC_pro_RL = -0.15 Hz`, `ThC_ret_RL = -3.20 Hz`, `pop = 6.22 Hz`
  - `Neutral_Walk`: `yaw = -11.21 ± 10.45°`, `dx = +0.25 mm`, `up = 1.000`, `DNa02_RL = +9.0 Hz`, `pop = 7.03 Hz`
  - **Paired `DNa02_R_180 - DNa02_L_180`:** **`-11.248 ± 16.853°`, `paired_p = 0.01749`, `d_z = -0.6674`** (**`PASS`**; right/CW turn = negative Z-up yaw!)

## `V5.2` — Full 303K-Neuron Coupled Two-Fly Brain-to-Brain Dyad (`PARTIAL 3/4`)
- **Script:** `v5/experiments/exp_v5_02_dual_283k_brain_dyad.py`
- **Result:** `v5/results/exp_v5_02_dual_283k_brain_dyad.json` (`wall = 497.4 s`)
- **Scale & VRAM:** `MaleCNS v1.0` (`164,587n`, COBA+SFA) + `FlyWire v783` (`138,639n`, LIF) = **`303,226` unique neurons**; `2` batches × `B = 32` male + `32` female (`64` full brains live simultaneously); **peak VRAM = `1,405.8 MB`**.
- **Pre-Loom Means (`200–1000 ms`, `n = 16` dyads/cond):**
  - `Virgin_Coupled`: `M: dPR1=341.6, vPR6=0.0, GF=0.0` | `F: JO_B=217.8, vpoDN=77.0, aIPg=0.0, GF=25.4`
  - `Mated_Rejected`: `M: dPR1=340.2, vPR6=0.0, GF=0.0` | `F: JO_B=217.7, vpoDN=0.0, aIPg=14.8, GF=33.0`
  - `Muted_Male_Control`: `M: dPR1=342.5, vPR6=0.0, GF=0.0` | `F: JO_B=0.0, vpoDN=75.9, aIPg=0.0, GF=0.0`
  - `Predator_Loom_Interrupt`: `M: dPR1=342.3, vPR6=0.0, GF=0.0` | `F: JO_B=217.2, vpoDN=75.7, aIPg=0.0, GF=25.2`
- **Key Welch Contrasts:**
  - `virgin_vs_muted_F_JOB`: `+217.757 Hz (p = 2.753e-38, d = +392.909)`
  - `virgin_vs_muted_F_vpoDN`: `+1.094 Hz (p = 0.3977, d = +0.303)` (`G1 FAIL` — tonic `SAG = 120 Hz` alone saturates `vpoDN`)
  - `virgin_vs_mated_F_vpoDN`: **`+76.992 Hz (p = 7.432e-22, d = +31.513)`** (`G2 PASS`)
  - `virgin_vs_mated_F_aIPg`: **`-14.823 Hz (p = 2.668e-17, d = -15.598)`**
  - `virgin_vs_mated_M_dPR1`: **`+1.445 Hz (p = 4.900e-3, d = +1.075)`**
  - `loom_vs_pre_M_dPR1`: **`-277.094 Hz (p = 2.034e-9, d = -4.480)`**, abort latency = **`130.0 ms`** (`G3 PASS`)
  - `loom_vs_pre_M_GF`: **`+391.188 Hz (p = 2.229e-32, d = +158.631)`**
  - `loom_vs_pre_F_vpoDN`: **`-5.852 Hz (p = 1.183e-4, d = -1.569)`**
  - `loom_vs_pre_F_GF`: **`+220.094 Hz (p = 4.359e-48, d = +94.690)`** (`G4 PASS`)
  - Dyadic loom `song ↔ vpoDN` cross-correlation: `r = 0.2103`.

## `V5.3` — Zero-Direct-DAN Natural Taste + GNG Sugar-Ingestion MB Learning (`NO_GO 0/3`)
- **Script:** `v5/experiments/exp_v5_03_natural_taste_mb_learning.py`
- **Result:** `v5/results/exp_v5_03_natural_taste_mb_learning.json` (`wall = 1,460.1 s`)
- **Parity:** `200` steps, `13,350` reference spikes, **`0` mismatches**. `ZERO_DIRECT_DAN_DRIVE = True`.
- **Stage 0/0b & Block DA Excess (`DAN_PAM_sugar_sub`, `n = 9`; `DAN_PPL1_bitter_sub`, `n = 7`):**
  - `d_pam_base_sub = 0.0 Hz`, `d_ppl1_base_sub = 125.714 Hz`
  - `A+sugar300`: `PAM_sub = 0.0 Hz` | `A+sugar+GNG`: **`PAM_sub = +3.7 Hz`, `PPL1_sub = +20.48 Hz` (collateral spillover!)** | `A+bitter`: `PPL1_sub = +5.71 Hz`
  - Block 1 mean excess: `solo_pos_PAM_ex = +0.01 Hz`, **`gng_pos_PAM_ex = +5.43 Hz`**, `gng_neg_PPL1_ex = +4.75 Hz`
  - Block 3 mean excess: `solo_pos_PAM_ex = +0.04 Hz`, **`gng_pos_PAM_ex = +5.78 Hz`**, `gng_neg_PPL1_ex = +3.60 Hz`
- **Arm Valence (`ddV` Hz):**
  - `natural_sugar_only`: `P1 = +0.47, P2 = +0.12, P3_rev = +0.17`, `dw = 0.0089 → 0.0090 → 0.0118`
  - `natural_sugar_gng_ingestion`: `P1 = +0.67, P2 = -0.16, P3_rev = +0.07`, `dw = 0.0112 → 0.0113 → 0.0131` (`vs frozen P1: +0.491, p = 0.2418`; `vs shuffled P1: +0.748, p = 0.0670`)
  - `frozen_ctrl`: `P1 = +0.18, P2 = +0.30, P3_rev = +0.04`, `dw = 0.0000`
  - `shuffled_locks_ctrl`: `P1 = -0.08, P2 = -0.20, P3_rev = +0.05`, `dw = 0.0135 → 0.0135 → 0.0152`

## `V5.4` — 3-Stage Developmental Scaling Law (`PASS`)
- **Script:** `v5/experiments/exp_v5_04_three_stage_developmental_scaling.py`
- **Result:** `v5/results/exp_v5_04_three_stage_developmental_scaling.json` (`wall = 56.0 s`)
- **Topology & Live Escape Latency (`n = 16`/stage, `1 ms` bins):**
  - `Larva_L1_Winding2023`: `N = 2,956`, `E = 116,922`, `KC = 144`, `KC/PN = 0.70`, `fan-in = 70.9`, escape onset = **`15.0 ms`** (`peak = 93.8 Hz @ 341.0 ms`)
  - `Adult_Female_FlyWire_v783`: `N = 138,639` (`46.9×`), `E = 15,091,983`, `KC = 5,177` (`36.0×`), `KC/PN = 7.56`, `fan-in = 648.6` (`9.15×`), escape onset = **`5.0 ms`** (`peak = 750.0 Hz @ 5.0 ms`)
  - `Adult_Male_MaleCNS_v1`: `N = 164,587` (`55.7×`), `E = 24,624,658` (`210.6×`), `KC = 4,062` (`28.2×`), `KC/PN = 15.50`, `fan-in = 610.8` (`8.61×`), escape onset = **`3.0 ms`** (`peak = 1000.0 Hz @ 3.0 ms`)
- **Integrity Audit (`v5/`):** `AST_OK = 4/4`, `FORBIDDEN_HITS = []`, `RFC8259_JSON_OK = 4/4`, frozen Volumes 1–4 diff = `[]`.
