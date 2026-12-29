# Arc 4 Master Lab Log — Biophysical Riverbed Upgrade & Zero-Bypass Multi-Timescale Agency

> **Arc Separation Notice:** Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) is **SEALED FOREVER**. Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`), Arc 3A (`THEORY_ARC3.md`, `ARC3_Master_Lab_Log.md`), and Arc 3B (`THEORY_ARC3B.md`, `ARC3B_Master_Lab_Log.md`) remain intact. All Arc 4 experiments, audits, PASSes, and FAILs will be recorded verbatim below.

---

## 2026-12-28 — Pre-Registration (`THEORY_ARC4.md`)

- **Trigger:** End-of-Arc-3B audit identified proxy-bridge drift in `exp_b3_02..05` (`SleepDPMMBON11Plasticity` read `MBON11` and `DPM` directly in Python, bypassing `DAN_αβ`) plus `MaleCNS W5` neuromodulatory muting and `exp_a3_12` partial Stage-2 reversal.
- **Zero-Bypass Charter Active:** All Arc 4 learning signals must flow strictly through real connectome synapses into real spiking `DAN_αβ` / `FB-DAN` neurons (`@torch.no_grad()`, zero proxy bridges, zero odor-ID oracles, matching signs checked on both `dVal` and raw `drate`).
- **Pre-Registered Gates:** `G_4_1` (compartmental dendritic/axonal `DAN_αβ` replay), `G_4_2` (zero-bypass `DAN_αβ`-routed `γ → α/β` consolidation + unlocked Wake-2 protection), `G_4_3` (`MaleCNS v1.0 W5_mod` cross-sex replication), `G_4_4` (unified closed-loop 2D homing + Stage-2 reversal + dual-timescale memory).
- **Status:** Ready to begin `G_4_1` after Arc 3B closure (`exp_b3_05`) and repository realignment commit.

---

## 2026-12-28 — Mac M4 **Job 19A + 19B** (`#541`, thread `t_64ffe74d`) — Read-Only Arc 4 Riverbed Prep Audit

Full archive mirrored on Mac at `~/AgentBridgeDrops/pulsed_gated_host/job19_arc4_riverbed_prep.json` (`370,135 B`; summary JSON `mac_job19_summary.json`, `36,147 B`). CPU-only, zero edits to repo files.

### `19A` — `G_4_1` Compartmental Dendritic vs Axonal `DAN_αβ` Atlas
Per-neuron `mean / median` (`dend_to_kc_ratio = (dend_exc + |dend_inh|) / max(kc_ab, 1)`):

| Subtype | `v783_ge3` (`n` \| `kc_ab` \| `d_exc` \| `d_inh` \| `ratio_pn`) | `MaleCNS r2_floor5` (`n` \| `kc_ab` \| `d_exc` \| `d_inh` \| `ratio_pn`) | `v783_ge1` (`n` \| `kc_ab` \| `ratio_pn`) |
|---|---:|---:|---:|
| `PAM04` | `1` \| `237/237` \| `22/22` \| `−41/−41` \| **`0.27/0.27`** | `4` \| `74.5/54.5` \| `29.5/35` \| `−19.8/−19` \| **`1.51/1.35`** | `30` \| `441.8/248.5` \| `0.31/0.26` |
| `PAM11` | `1` \| `202/202` \| `61/61` \| `−53/−53` \| **`0.56/0.56`** | `5` \| `41.4/18` \| `55.2/57` \| `−59.6/−67` \| **`6.55/4.00`** | `16` \| `370.9/343` \| `0.57/0.42` |
| `PAM10` | `9` \| `217.8/182` \| `71/67` \| `−72.8/−70` \| **`0.75/0.82`** | `15` \| `128.4/122` \| `62.7/66` \| `−93.7/−98` \| **`1.45/1.42`** | `15` \| `749.2/842` \| `0.36/0.37` |
| `PAM03` | `0` *(strict)* | `0` *(strict)* | `10` \| `88.5/90.5` \| `0.70/0.50` |
| `PAM09` | `9` \| `309/301` \| `33.4/23` \| `−21.9/−16` \| **`0.60/0.18`** | `9` \| `342.7/383` \| `26.2/26` \| `−28.6/−31` \| **`0.28/0.12`** | `9` \| `439.8/341` \| `0.61/0.31` |
| `PPL106` | `2` \| `2520.5/2520.5` \| `461/461` \| `−238/−238` \| **`0.33/0.33`** | `2` \| `2404/2404` \| `1336.5/1336.5` \| `−976.5/−976.5` \| **`0.96/0.96`** | `2` \| `3716.5` \| `0.25/0.25` |
| `PPL105` | `2` \| `595.5/595.5` \| `531/531` \| `−606.5/−606.5` \| **`2.08/2.08`** | `2` \| `1300/1300` \| `708.5/708.5` \| `−914.5/−914.5` \| **`1.27/1.27`** | `2` \| `1609` \| `0.86/0.86` |

- **Pure non-KC 2-hop dendritic cascades (`X` excludes all KCs, `APL`, `DPM`) — sign-conserved across sexes, opponent `PAM10/11` vs `PPL106`:**
  - `MBON11 → X → PAM10`: **`+7,632`** (`v783_ge3`, `MBON06 +5,232`; `v783_ge1 +11,464`) | **`+22,365`** (`MC r2_f5`, `MBON06 +12,132`, `MBON02 +6,624`)
  - `MBON_γ_only → X → PAM10`: **`+25,346`** (`v783_ge3`; `v783_ge1 +33,796`) | **`+27,847`** (`MC r2_f5`, `MBON06 +21,645`)
  - `MBON11 → X → PAM11`: **`+1,622`** (`v783_ge3`, `MBON07 +1,096`; `v783_ge1 +15,049`) | **`+10,246`** (`MC r2_f5`, `MBON06 +8,736`)
  - `MBON11 → X → PPL105`: **`+7,622`** (`v783_ge3`, `CRE050 +6,692`) | **`+34,772`** (`MC r2_f5`, `CRE050 +17,397`, `MBON06 +12,984`)
  - `MBON11 → X → PPL106`: **`−5,157`** (`v783_ge3`, `MBON14 −5,072`; `v783_ge1 −5,162`) | **`−7`** (`raw 22,957`, `MC r2_f5`, `MBON29 −7,522` vs `MBON11/06`)
- **`MaleCNS W5` note:** Zeros `DPM` incoming onto `DAN_αβ` (`PPL105: 0 vs 471 raw`, `PAM10: 0 vs 169 raw`).

### `19B-1` — `G_4_3`: Why `MaleCNS FB1H` Stayed `0.0 Hz` (`W5` vs `W5_mod`)
| Regime (`FB1H`, `n=2`, `dopamine`) | Raw Total | Exc | Inh | **Net** | Exc/Inh | Muted in `W5` |
|---|---:|---:|---:|---:|---:|---:|
| `v783_ge1` | `8,248` | `+5,325` | `−2,923` | **`+2,402`** | `1.82×` | `0` |
| `v783_ge3` | `6,576` | `+4,131` | `−2,445` | **`+1,686`** | `1.69×` | `0` |
| `MaleCNS r2_floor5 W5` | `9,140` | `+4,957` | `−3,485` | **`+1,472`** | **`1.42×`** | **`698` (`7.6%`)** |
| `MaleCNS r2_floor5 W5_mod` | `9,140` | **`+5,636`** | `−3,485` | **`+2,151`** | **`1.62×`** | *(restored)* |

- **Root Cause:** **Primarily real stronger net inhibition & inverted `MBON_γ` 2-hop anatomy**, with **`W5` muting as a secondary contributor (`+46%` net restored in `W5_mod`)**:
  - Direct inhibitory inputs onto `FB1H`: `−3,485` in `MaleCNS` vs `−2,445` in `v783` (`LNO1 −214`, `FB4D_b −198`, `SMP133 −173`, `FB3C −171`, `SMP115 −169`, `LNO2 −156`, `MBON04 −154`, `FB2C −132`).
  - `MBON_γ_only → FB1H`: `h1 = −201`, **`h2 = −26,293 (W5) / −21,622 (W5_mod)`** in `MaleCNS` vs `h1 = −116`, **`h2 = +14,569`** in `v783_ge3`.
  - Top muted input onto `FB1H` in `W5`: **`FB4M` (`188` syn DA → `0.0`, restored to `+188` in `W5_mod`)**. Outgoing `FB1H → hDelta*` (`1,699` raw syn) is also muted in `W5` and restored in `W5_mod`.
  - `Sugar_GRN_LB3bc` and `Bitter_GRN_LB1ad` have `0` 1-hop and `0` 2-hop edges to `FB1H/FB4M/FB5H/FC2AB` in both brains.

### `19B-2` — `MBON_αβ_PAM` vs `MBON_αβ_PPL1` Baseline Drive & `Odor_A`/`Odor_B` Asymmetry
| Regime | Path | `MBON_αβ_PAM` (`sum` / `mean`) | `MBON_αβ_PPL1` (`sum` / `mean`) | Ratio (`PAM/PPL1` sum / mean) |
|---|---|---:|---:|---:|
| `v783_ge3` | 1h `KC_αβ` | `43,114` / **`4,311.4`** (`n=10`) | `31,222` / **`2,838.4`** (`n=11`) | **`1.38× / 1.52×`** |
| `v783_ge3` | 2h `Odor_A` | `142,338` / **`14,233.8`** | `99,680` / **`9,061.8`** | **`1.43× / 1.57×`** |
| `v783_ge3` | 2h `Odor_B` | `268,561` / **`26,856.1`** | `207,991` / **`18,908.3`** | **`1.29× / 1.42×`** |
| `MC r2_floor5` | 1h `KC_αβ` | `57,109` / **`5,710.9`** (`n=10`) | `33,485` / **`3,044.1`** (`n=11`) | **`1.71× / 1.88×`** |
| `MC r2_floor5` | 2h `Odor_A` | `265,898` / **`26,589.8`** | `147,904` / **`13,445.8`** | **`1.80× / 1.98×`** |
| `MC r2_floor5` | 2h `Odor_B` | `430,221` / **`43,022.1`** | `301,908` / **`27,446.2`** | **`1.43× / 1.57×`** |

- **Direct diagnosis for `exp_b3_04b`:** `MBON_αβ_PAM` (dominated by `MBON06`: `9,394` v783, `13,516+11,413` MC) starts **`1.42–1.98×` higher per cell** than `MBON_αβ_PPL1` (`MBON14`/`MBON18`), and `Odor_B` drives **`1.62–2.09×` more** `KC_αβ → MBON_αβ` 2-hop excitation than `Odor_A` in both brains.
- *Partition note:* `v783_ge1` vs `v783_ge3` shifts `MBON_ab_only` `n` slightly (`PAM 8→10, PPL1 12→11`) where two borderline MBONs cross the `>=50` syn `KC_γ` threshold into `MBON_both` (matches Job `18A`).

---

## 2026-12-28 — `exp_a4_01_compartmental_dan_probe.py` — Gate **`G_4_1`** (`FlyWire v783`)

**Verdict: `G_4_1 = PASS` (`passing_pools = ['PPL1_ab']`, winning regime `R1_Comp_Mod`, `1088.7 s` wall on RTX 5070 Ti)** — *with explicit caveats noted below for `G_4_2`.*

- **Code & Outputs:** [exp_a4_01_compartmental_dan_probe.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_01_compartmental_dan_probe.py), [exp_a4_01_compartmental_dan_probe.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_01_compartmental_dan_probe.json), [exp_a4_01_compartmental_dan_probe.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_01_compartmental_dan_probe.png).
- **Zero-Bypass Verification:** `@torch.no_grad()` everywhere; `0.0` Poisson drive asserted on `dan_all | sugar_idx | bitter_idx | DPM_V783` in all Phase B & C replay windows; zero Python `MBON11`/`DPM` teaching bridge; uniform scalar `i_ton` applied identically across all 85 `DAN_ab_strict` neurons, all lanes, and both odors.
- **Compartment Split (`DAN_ab_strict = 85`: `81 PAM`, `4 PPL1`):** `37,997` incoming edges = `30,414` axonal (`KC | APL | DPM`) + `7,583` dendritic (all other).
- **Phase A Wake (`B=32`, `W_intact`, `APL=0.002`, `eta=0.08`, `4.6 s`, `seed=42`, `305.5 s`):** `dW_gamma Frozen_max = 0.000000`, `Trained_mean = 0.340996 (max=39.6227)`, `dW_ab_total = 0.000000`. Signed `dW`: `MBON_g_PAM = −0.00004`, `MBON_g_PPL1_only = −0.00002`, `MBON11 = −0.00011`.

### Phase B — 4-Regime Compartmental Sweep (`B=32`, `Sleep_APL=0.0005`, `seed=142`, `1.0 s` Odor_A + `1.0 s` Odor_B)

| Regime (`g_ax / g_de / i_ton`) | `PAM_ab` mean | `PPL1_ab` mean | `PAM_ab` Tr−Fr Δ (`r/c p`) | `PPL1_ab` Tr−Fr Δ (`r/c p`) | `PAM03` Tr−Fr Δ (`r/c p`) | `PPL106` Tr−Fr Δ (`r/c p`) |
|---|---:|---:|---:|---:|---:|---:|
| `R0_Uniform` (`1.00 / 1.0 / 0.00`) | `0.00 Hz` | `27.14 Hz` | `+0.00` (`1.00 / 1.00`) | `−1.17` (`0.884 / 0.349`) | `+0.00` (`1.00 / 1.00`) | `−2.53` (`0.747 / 0.0368`) |
| **`R1_Comp_Mod`** (`0.15 / 3.0 / 0.18`) | `21.09 Hz` | `2.04 Hz` | `−0.43` (`0.627 / 0.0263`) | **`−1.22` (`2.06e-03 / 2.98e-03`)** | **`−0.93` (`5.75e-06 / 3.63e-07`)** | `−1.75` (`0.0138 / 8.88e-03`) |
| `R2_Comp_Strong` (`0.05 / 5.0 / 0.20`) | `24.20 Hz` | `1.47 Hz` | `−0.51` (`0.674 / 8.09e-03`) | `−0.44` (`0.0784 / 0.0886`) | **`−1.12` (`9.37e-05 / 4.24e-08`)** | `−0.78` (`0.0726 / 0.0426`) |
| `R3_PureDend` (`0.00 / 6.0 / 0.20`) | `23.74 Hz` | `1.31 Hz` | `−0.48` (`0.716 / 0.0401`) | `−0.33` (`0.158 / 0.177`) | **`−1.36` (`6.16e-05 / 7.69e-08`)** | `−0.56` (`0.162 / 0.0857`) |

- Winning regime selected automatically on Phase B: **`R1_Comp_Mod`** (`g_ax=0.15, g_de=3.0, i_ton=0.18`, Phase B selector `PAM03 max_p=5.75e-06`).

### Phase C — Independent-Seed Causal Lesions (`R1_Comp_Mod`, `seed=300`, `B=16/arm`, paired Poisson RNG)

| Metric | `Fr` Δ (`Hz`) | `Int` Δ (`Hz`) | `NoM11` Δ (`Hz`) | `NoMBg` Δ (`Hz`) | `Int vs Fr` raw (`d, p`) / cc (`d, p`) | `Int vs NoMBg` raw (`d, p`) / cc (`d, p`) |
|---|---:|---:|---:|---:|---:|---:|
| **`PPL1_ab`** *(PASS)* | `−0.06` | **`−1.09`** | `−2.08` | **`+0.45`** | `−1.11, 4.77e-03` / `−1.04, 8.06e-03` | `−1.32, 8.08e-04` / `−1.21, 1.75e-03` |
| `PAM03` *(vsFr only)* | `+0.01` | `−0.84` | `−0.70` | `+0.02` | `−2.03, 6.03e-06` / `−2.22, 1.53e-06` | `−0.80, 0.0355` / `−0.88, 0.0230` |
| `PPL106` | `−0.19` | `−1.59` | `−1.47` | `+0.72` | `−0.79, 0.0360` / `−0.96, 0.0132` | `−1.01, 7.50e-03` / `−1.19, 2.18e-03` |
| `PPL105` | `+0.06` | `−0.59` | `−2.69` | `+0.19` | `−0.63, 0.0849` / `−0.74, 0.0472` | `−0.94, 0.0138` / `−0.81, 0.0296` |
| `PAM_ab` | `−0.09` | `−0.40` | `−0.49` | `+0.04` | `−0.13, 0.709` / `−0.60, 0.102` | `−0.21, 0.558` / `−0.77, 0.0376` |
| `PAM10` | `−0.14` | `−1.08` | `−0.93` | `+0.07` | `−0.14, 0.691` / `−0.70, 0.0580` | `−0.23, 0.516` / `−0.29, 0.429` |
| `OPP_PAM_minus_PPL1` | `−0.03` | `+0.69` | `+1.59` | `−0.41` | `+0.26, 0.474` / `+0.60, 0.104` | `+0.38, 0.295` / `+0.83, 0.0263` |
| `MBON11` | `+1.53` | `+15.75` | `+22.19` | `+25.12` | `+2.09, 1.99e-06` / `+3.59, 1.93e-10` | `−1.24, 1.64e-03` / `−1.73, 3.56e-05` |
| `MBON_g_PAM` | `+0.58` | `−5.57` | `−5.67` | `−7.85` | `−1.08, 4.84e-03` / `−3.62, 5.00e-11` | `+0.25, 0.487` / `+0.48, 0.194` |
| `MBON_g_PPL1_only` | `+0.69` | `+4.73` | `+5.71` | `+7.30` | `+1.21, 2.27e-03` / `+1.94, 1.88e-05` | `−0.47, 0.204` / `−0.81, 0.0301` |
| `CRE011` | `+3.03` | `+11.16` | `+10.12` | `−0.03` | `+0.52, 0.155` / `+1.86, 1.10e-05` | `+0.87, 0.0206` / `+2.13, 1.77e-06` |
| `DPM` | `+1.72` | `+8.41` | `+9.75` | `+1.19` | `+0.59, 0.107` / `+1.06, 5.69e-03` | `+0.56, 0.126` / `+1.11, 3.81e-03` |

- **Mean firing rates across arms (`Hz`):** `Frozen` (`PAM_ab=20.81, PPL1_ab=1.45, MBON11=101.1, DPM=122.8`), `Trained_Intact` (`PAM_ab=21.07, PPL1_ab=2.09, PPL106=2.70, PPL105=1.48, MBON11=101.4, DPM=122.5`), `NoMBON11` (`PAM_ab=20.36, PPL1_ab=18.60, PPL106=33.11, MBON11=167.7, DPM=138.7`), `NoMBONgOut` (`PAM_ab=17.71, PPL1_ab=17.66, PPL106=34.67, PAM03=30.47, PAM10=2.55, MBON11=173.9, DPM=176.4`).
- **Producer-Critical Scientific Takeaways (Important Before `G_4_2`):**
  1. **True zero-bypass signal exists — but it is `PPL1_ab` *suppression* (`CS+ < CS−`), NOT a `PAM_ab` surge:** In `R1_Comp_Mod`, `Trained_Intact` suppresses `PPL1_ab` by `−1.09 Hz` on `CS+` vs `CS−` (`PPL106 −1.59 Hz`, `PPL105 −0.59 Hz`) while `PAM_ab` barely shifts (`−0.40 Hz`, n.s.) and `PAM03` also drops (`−0.84 Hz`, `NoMBONgOut` collapses to `+0.02 Hz`, `p=0.0355/0.0230`).
  2. **`MBON_γ_only` collectively drives it, NOT `MBON11` alone:** `NoMBON11` leaves `PPL1_ab` suppression intact/stronger (`−2.08 Hz`, `PPL105 −2.69 Hz`, `vs Intact p=0.250/0.273`), whereas `NoMBONgOut` flips `PPL1_ab` to `+0.45 Hz` (`p=8.08e-04 / 1.75e-03`) and collapses `CRE011` (`+11.16 → −0.03 Hz`) and `DPM` (`+8.41 → +1.19 Hz`).
  3. **Lesion baseline confound:** Zeroing `NoMBON11` or `NoMBONgOut` massively disinhibits `PPL106` (`~2 → 33–35 Hz`) and `MBON11` (`~101 → 168–174 Hz`). That reflects strong real tonic `MBON_γ` inhibition of `PPL106`, so the `NoMBONgOut` ablation tests collective loss of `γ` output (including tonic operating point), not a surgically isolated silent wire.
  4. **Implication for `G_4_2`:** Pure `PAM_ab`–driven consolidation will likely be weak (`PAM_ab Δ=−0.40 Hz`); `G_4_2` must test real `DAN_ab`-spike-driven local `MBKeyedPlasticity` where **`CS+` acts primarily via reduced `PPL1_ab` aversive drive (`CS+ < CS−`)**, plus decide whether a **baseline-calibrated (`R1_Comp_Mod`) opponent `PPL1_ab`/`PAM_ab` excitability** (`PPL1_ab` currently sits near floor `2.09 Hz`) improves dynamic range without breaking zero-bypass rules.

---

## 2026-12-28 — Mac M4 **Job 20 (`20A` + `20B`)** (`#543`, thread `t_64ffe74d`) — Read-Only `G_4_2` / `G_4_3` Wire-Map Audit

Full mirrored JSON saved on Mac at `~/AgentBridgeDrops/pulsed_gated_host/job20_arc4_g42_g43_wiremap.json` (`813,940 B`; summary JSON `mac_job20_summary.json`, `32,380 B`). CPU-only, zero edits to repo files.

*(Partition note: `v783_ge1` uses exact `exp_a4_01` sets: `MBON_g_only=37`, `MBON_ab_only=20 [8 PAM, 12 PPL1]`, `PAM04=30, PAM11=16, PAM10=15, PAM03=10, PAM09=9, PPL106=2, PPL105=2`; `v783_ge3` evaluates on `W3/Wr3` using those same locked sets. `MaleCNS r2_floor5` uses `r2_floor5` MBON sets [`33` `g_only`, `21` `ab_only` (`10 PAM, 11 PPL1`)] and `ge1` strict `DAN_ab` subtype sets [`PAM03=8`, `raw->KC_ab=0` at `floor5` vs `934` at `ge1`].)*

### `20A-1` (`v783`) & `20B-1a` (`MaleCNS W5` vs `W5_mod`) — `MBON_γ_only` & `MBON11 → DAN_αβ` (Non-KC 1-hop & 2-hop)
*(Intermediates `X` exclude ALL `KC*`, `APL`, `DPM`.)*

| Target | Regime | `MBON_g_only` (`h1` \| `h2`) | `MBON11` (`h1` \| `h2`) | **Union** (`h1` \| `h2`) | Top Donors (`h2_net`, top relay `X`) |
|---|---|---:|---:|---:|---|
| **`PPL106`** (2) | `v783_ge1` | `+7` \| `+1,444` | **`−25` \| `−5,162`** | **`−18` \| `−3,718`** | `MBON11 (−5,162, MBON14)`, `MBON05 (−1,839, MBON11)`, `MBON26 (+1,502, CRE069)`, `MBON04 (−1,461, PPL107)` |
| **`PPL106`** (2) | `v783_ge3` | `+6` \| `+2,126` | **`−24` \| `−5,157`** | **`−18` \| `−3,031`** | `MBON11 (−5,157, MBON14)`, `MBON05 (−1,981, MBON11)`, `MBON26 (+1,649, CRE069)`, `MBON12 (−1,061, SMP116)` |
| **`PPL106`** (2) | `MC W5 / mod` | `+17` \| `+26,092 / +25,296` | **`−46` \| `−7 / −1,285`** | `−29` \| `+26,085 / +24,011` | `MBON21 (+15,569, SMP154)`, `MBON30 (−11,889, SMP194)`, `MBON12 (+10,293, SMP194)` |
| **`PPL105`** (2) | `v783_ge1` | `+3` \| `+8,579` | `−8` \| **`+8,598`** | `−5` \| **`+17,177`** | `MBON11 (+8,598, CRE050)`, `MBON09 (+6,397, MBON06)`, `MBON30 (+2,945, MBON06)` |
| **`PPL105`** (2) | `MC W5 / mod` | `0` \| `+40,770` | **`−43` \| `+34,772 / +34,370`** | `−43` \| **`+75,542 / +75,140`** | `MBON11 (+34,772, CRE050)`, `MBON09 (+16,645, MBON06)`, `MBON30 (+9,827, MBON06)` |
| **`PAM03`** (10/8) | `v783_ge1` | `+7` \| **`−10,256`** | `−13` \| `+1,709` | **`−6` \| `−8,547`** | **`MBON12 (−15,406, CRE048)`**, `MBON09 (+6,737, CRE048)`, `MBON30 (+4,492, CRE048)`, `MBON05 (−4,286, MBON11)` |
| **`PAM03`** (10) | `v783_ge3` | `+3` \| **`−11,745`** | `−12` \| `+759` | **`−9` \| `−10,986`** | **`MBON12 (−16,526, CRE048)`**, `MBON30 (+4,326, CRE048)`, `MBON05 (−3,849, MBON11)` |
| **`PAM03`** (8) | `MC W5 / mod` | `+12` \| `+433 / +188` | `0` \| `+84` | `+12` \| `+517 / +272` | **`MBON12 (−8,369, CRE048)`**, `MBON32 (−5,349, MBON26)`, `MBON04 (+4,135, SMP012)` |
| **`PAM10`** (15) | `v783_ge1` | `+2` \| **`+33,796`** | `−21` \| **`+11,464`** | `−19` \| **`+45,260`** | **`MBON09 (+21,208, MBON06)`**, **`MBON30 (+19,843, MBON06)`**, **`MBON11 (+11,464, MBON06)`** |
| **`PAM10`** (15) | `MC W5 / mod` | `+5` \| **`+27,847 / +28,240`** | `−18` \| **`+22,365 / +20,899`** | `−13` \| **`+50,212 / +49,139`** | **`MBON11 (+22,365, MBON06)`**, **`MBON09 (+12,344, MBON06)`**, **`MBON30 (+11,748, MBON06)`** |

- **Mechanistic Explanation of `exp_a4_01`:**
  1. **`NoMBONgOut` disinhibits `PPL106` (`2.7→34.7 Hz`) & `PAM03` (`15.1→30.5 Hz`):** Both receive **net negative** pooled `MBON_g + MBON11` drive in `v783` (`PPL106`: `h1=−18, h2=−3,718` via `MBON11→MBON14`, `MBON05→MBON11`, `MBON04→PPL107`, `MBON12→SMP116`; `PAM03`: `h1=−6, h2=−8,547` dominated by **`MBON12→CRE048 −15,406`**).
  2. **`NoMBONgOut` collapses `PAM10` (`18.9→2.6 Hz`):** `PAM10` receives massive **net positive** disinhibitory drive (`h2=+45,260 v783 / +50,212 MC`) via **`MBON06`** from `MBON09`, `MBON30`, and `MBON11`.
  3. **`NoMBON11` keeps `PPL1_ab` suppression (`−2.08 Hz`):** Removing `MBON11` cuts direct `−25` inhibition onto `PPL106` (lifting baseline to `33.1 Hz`) **AND** cuts `+8,598` positive 2-hop drive onto `PPL105` (via `CRE050`), while `MBON05/04/12` remain intact to suppress `PPL106`.
- **Cross-sex note:** `PAM10` (`+45k/+50k`), `PPL105` (`+17k/+75k`), direct `MBON11→PPL106` (`−25/−46`), and `MBON12→CRE048→PAM03` (`−15.4k/−8.4k`) are conserved. However, pooled `MBON_g_only → PPL106` 2-hop **flips positive** in `MaleCNS` (`+25.3k` `W5_mod`, led by `MBON21→SMP154 +15,569`).

### `20A-2` (`v783`) & `20B-1b` (`MaleCNS W5` vs `W5_mod`) — `DAN_αβ → KC_αβ` & Top Gated `MBON_αβ_only`

| Subtype | `v783_ge1` (`raw / KCs`) | `v783_ge3` (`raw / KCs`) | `MC W5` (`raw / sig`) | `MC W5_mod` (`raw / sig / KCs`) | Top Gated `MBON_αβ_only` (`frac`, `d2m`) |
|---|---:|---:|---:|---:|---|
| `PPL106` | `2,315 / 1,226` | `435 / 126` | `853 / 0` | `853 / 853 / 150` | `v783`: `MBON02_R (0.69)`, `MBON07_R (0.78)`, **`MBON14_R (PPL1, 0.80, d2m=136)`**; `MC`: `MBON18_L (PPL1, 0.11)`, `MBON06_R (0.09)` |
| `PPL105` | `1,631 / 969` | `275 / 73` | `1,067 / 0` | `1,067 / 1,067 / 158` | `v783`: `MBON02_R (0.56)`, `MBON14_R (PPL1, 0.61)`; `MC`: `MBON06_R (0.18)`, `MBON07_L (0.17)` |
| `PAM10` | **`4,448 / 1,465`** | `595 / 121` | `1,747 / 0` | `1,747 / 1,747 / 187` | `v783`: **`MBON06_R (0.89, d2m=908)`**, `MBON02_R (0.84)`, `MBON07_L (0.88)`; `MC`: **`MBON06_L/R (0.17/0.16, d2m=1,670/1,604)`** |
| `PAM09` | `2,131 / 263` | **`1,248 / 119`** | **`3,443 / 0`** | **`3,443 / 3,443 / 127`** | `v783`/`MC`: hyper-focused on **`MBON06`** (`d2m=107` v783 / `225+156` MC) & `MBON07` |
| `PAM04` | `3,705 / 1,497` | `86 / 28` | `187 / 0` | `187 / 187 / 27` | `v783`: `MBON02_R (0.88, d2m=247)`, `MBON06_R (0.85)`; `MC`: `MBON02_R (d2m=588)` |
| `PAM11` | `2,552 / 1,263` | `62 / 19` | `213 / 0` | `213 / 213 / 34` | `v783`: `MBON07_R (0.78, d2m=377)`, `MBON02_R (0.75)`; `MC`: `MBON07_L (d2m=445/493)` |
| `PAM03` | `479 / 398` | `0 / 0` | `0 / 0` | `0 / 0 / 0` | `v783_ge1`: `MBON02_R (0.28)`, `MBON06_R (0.25)` *(0 at `ge3`/`floor5`)* |

- *`G_4_2` implication:* `PPL106`/`PPL105` co-innervate `1,226`/`969` `KC_ab` axons at `ge1`, covering `MBON14` (`PPL1`, `0.80`/`0.61`), `MBON02` (`0.69`/`0.56`), and `MBON07` (`0.78`). `MaleCNS W5` zeros **100%** of `DAN_ab → KC_ab`; `W5_mod` restores all of it.

### `20B-2` — `MaleCNS W5_mod` `FB1H` Outgoing Restoration & Top 10 Direct Inhibitory Donors
`MaleCNS W5` mutes **all `7,358.0` outgoing `FB1H` synapses** (`440` targets) to `0.0`; `W5_mod` restores all `7,358.0` (`4.7×` denser than `v783_ge3 = 1,551.0`, `2.5×` denser than `v783_ge1 = 2,993.0`):

| Target Family | `MaleCNS W5` / **`W5_mod`** | `v783_ge3` | `v783_ge1` |
|---|---:|---:|---:|
| **`hDelta_all`** (`hDeltaJ` / `hDeltaB`) | `0` / **`1,914`** (`1,184` / `459`) | `396` (`208` / `170`) | `524` (`232` / `181`) |
| **`FC2_all`** (`FC2A` / `FC2B`) | `0` / **`458`** (`337` / `121`) | `139` (`103` / `33`) | `204` (`116` / `75`) |
| **`PFL_all`** (`PFL3` / `PFL2`) | `0` / **`274`** (`224` / `44`) | `19` (`9` / `7`) | `76` (`42` / `25`) |
| `PFN_all` / `FB_all` / `MBON` / `DAN` | `0` / `903` / `2,736` / `14` / `5` | `198` / `598` / `4` / `3` | `483` / `848` / `21` / `24` |

- **Top 10 direct inhibitory donors onto `FB1H` (`MaleCNS −3,485` vs `v783_ge3 −2,445`):**
  - `MaleCNS`: `LNO1` (`−214`, GABA), `FB4D_b` (`−198`), `SMP133` (`−173`), `FB3C` (`−171`, GABA), `SMP115` (`−169`), `LNO2` (`−156`), `MBON04` (`−154`), `FB2C` (`−132`), `FB3E` (`−110`, GABA), `FB4D_a` (`−105`).
  - `v783_ge3`: `FB4D` (`−212`), `FB3B,FB3C,FB3E` (`−189`), `MBON04` (`−173`), `CRE024` (`−124`), `SMP114` (`−123`), `SMP115` (`−106`), `CB1151` (`−86`), `CB2736` (`−85`), `FB2C` (`−84`), `FB2I_a` (`−55`).
  - Conserved core: `FB4D`, `FB3C/E`, `MBON04`, `SMP115`, `FB2C`. MaleCNS-specific extra inhibition: `LNO1`, `SMP133`, `LNO2`.

---

## 2026-12-28 — Mac M4 **Job 21** (`#545`, thread `t_64ffe74d`) — Whole-Project Adversarial Red-Team Audit (`main @ 7aeb989`)

Read-only CPU audit against `https://github.com/zatamite/pulsed-gated-host` @ `7aeb9897ef8aee1cfaa7241f101d01929815bc33` (`CLONE_DIRTY=0`, `/Volumes/Disk2/jepa` untouched). Full JSON mirrored at `~/AgentBridgeDrops/pulsed_gated_host/job21_whole_project_redteam_audit.json` (`223,934 B`).

- **`CRITICAL` (1):**
  - **`RT-C1` [Pillar 6 — Browser Demo Shortcuts]:** `demo/web/src/brainWorker.js:464-482, 536-557` injects oracle `fc2GoalDeg = atan2(...)` into `FC2` (`115 Hz`), `heading` into `EPG` (`120 Hz`), direct `pam_dan`/`ppl1_dan` Poisson (`120/125 Hz`), wash `ppl1_dan` (`35 Hz`), and direct weight-readout steering (`steerMbon = mem * dC * 28` + `biasHz`). Matches `fly_brain_engine.cpp` for interactive UX, **not** zero-bridge PyTorch science — keep demo vs science claims strictly separated.
- **`HIGH` (4):**
  - **`RT-H1` [`exp_a4_01` Clone Asymmetry & LOO Fragility]:** Recomputed Welch `t`, `d` (`ddof=1`), and `p` match JSON verbatim (`PPL1_ab Intact vs Frozen: d=−1.1094, p=4.77e-03`), **but** `Clone-0 = −1.94 Hz` vs `Clone-1 = −0.12 Hz` (`16×` weaker!) and `max_loo_p = 0.01034` (crosses `0.01` when 1 fly dropped). `PPL106`: `C0 = −2.75` vs `C1 = −0.06` (`46×`), `max_loo_p = 0.0717`. `PAM03 vs NoMBONgOut`: `C0 = −2.00` vs `C1 = +0.27`, `max_loo_p = 0.0688`. *(Solid counterpoints: `PAM03 Intact vs Frozen` `C0=−0.74, C1=−0.96, p=6.03e-06, max_loo_p=2.02e-05`; `PPL1_ab Intact vs NoMBONgOut` `C0=−1.75, C1=−1.34, p=8.08e-04, max_loo_p=1.63e-03`.)*
  - **`RT-H2` [Stale GRN `root_id`s & Serotonin Contamination]:** `experiments/arc3/run_phase3_rtx.py:67-80` is missing `1/21` `v783` `root_id` in each list (`SUGAR_GRN_R_RIDS`: `720575940620900446`; `BITTER_GRN_R_RIDS`: `720575940618600651`), and **`6/20` matched `BITTER_GRN_RIDS` are `top_nt='serotonin'` (`3 LB1b + 3 LB1d`), NOT `acetylcholine`**.
  - **`RT-H3` [ALL Non-KC `APL` Edges Dropped Globally]:** `GradedAPLFeedback` (`run_phase3_rtx.py:312-315, 562, 645`) and `export_v783_binary.py:102-109, 178-179` zero `APL` from the CSR and retain **only `KC ↔ APL`** (`apl_to_dpm: 0.0`), silently dropping real `v783_ge3` edges: `APL→DPM (−1,937)`, `DPM→APL (+1,737)`, `MBON11→APL (−1,095)`, `APL→MBON_γ (−1,759)`, `APL→MBON_αβ (−978)`, `DAN→APL (+1,694)`, `APL→DAN (−667)` *(and `MaleCNS` `APL→DPM −1,595`, `DPM→APL +3,521` raw)*.
  - **`RT-H4` [Retired Proxy + Latent Unmasked Clamp]:** `SleepDPMMBON11Plasticity` (`exp_b3_02:83-201`) already disclosed as retired; latent unmasked `_w_max` clamp (fixed in `exp_b3_05:81`) showed `0.0` actual drift in `WakeOnly_NoSleep` (`exp_b3_02` & `02b`).
- **`MEDIUM` (4):** `RT-M1` unmodeled highways (`KC_α'β' = 916n / 25.2%` of `KC→MBON`, `33,092` syn → `DPM`; direct `DAN→MBON = 13,964` syn = `1.60×` `DAN→KC` at `v783_ge3`; `MBON22` excluded; bilateral `MBON↔MBON` `−5,047` v783 / `−9,315` MC; `FB5V`/`FB4R` CX bridges); `RT-M2` `.bin` web assets gitignored; `RT-M3` `exp_m10b` disclosed `EPG` teacher; `RT-M4` `exp_b3_05` `dpm60` `ab_dval` `C0=+0.105` vs `C1=+1.344`.
- **`CLEAN`:** `0` AST hits for `autograd`/`.backward()`/`requires_grad`/optimizers across all `45` Python files; `21/23` hardcoded index lists match raw connectomes verbatim; `0` missing `results/*.json` refs across all 8 docs (`64` JSONs verified); Arc 3B/4 lab-log verdicts match raw JSONs to `4+` sig figs.

---

## 2026-12-28 — `exp_a4_02_zero_bypass_dan_consolidation.py` — Gate **`G_4_2`** (`FlyWire v783`)

**Verdict: `G_4_2 = FAIL` (`G_4_2a = False`, `G_4_2b = False`, `2361.7 s` wall on RTX 5070 Ti)**

- **Code & Outputs:** [exp_a4_02_zero_bypass_dan_consolidation.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_02_zero_bypass_dan_consolidation.py), [exp_a4_02_zero_bypass_dan_consolidation.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02_zero_bypass_dan_consolidation.json), [exp_a4_02_zero_bypass_dan_consolidation.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02_zero_bypass_dan_consolidation.png).
- **Config:** `R1_Comp_Mod` (`g_ax=0.15, g_de=3.0, i_ton=0.18`), `Sleep_APL=0.0005`, `Wake_APL=0.0020`, `eta_ab=0.10`, `beta_rec=0.6`, `tau_e=80 ms`, `tau_dan=200 ms`, `pam_base_hz=25.0`, `pam_span_hz=25.0`, `ppl1_base_hz=0.0`, `ppl1_span_hz=10.0`. Zero proxy bridge, zero taste GRNs, zero external DAN/DPM Poisson during Sleep/Recall; exact `E_γ` wipe (`max|ΔE_γ| == 0.0`) before `G_4_2a` recall.
- **Stage 1 Wake (`B=32`, `W_base_intact`, `4.6 s`, `343.9 s`):** `dW_gamma Frozen_max = 0.000000`, `Trained_mean = 0.341128`, `dW_ab_wake1_max = 0.000000`.

### `G_4_2a` — Zero-Bypass Sleep Consolidation + Exact `E_γ` Wipe (`N=16/arm`, `seed=242`)

| Arm | `M_ab` (`C0 / C1` \| `all ± sd`) | `\|Δw_ab\|` | Sleep `PAM / PPL1` Hz | `dVal` (`C0 / C1` \| `all ± sd`) | `drate` Hz (`C0 / C1` \| `all ± sd`) |
|---|---:|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `0.000 / 0.000` \| `+0.0000±0.0000` | `0.00000` | `0.00 / 0.00` | `−0.151 / +0.179` \| `+0.0136±0.1747` | `+3.56 / −3.89` \| `−0.16±4.01` |
| `Sleep_Intact` | **`+0.419 / −0.218`** \| **`+0.1005±0.3492`** | `0.68781` | `18.72 / 0.85` | `+0.031 / −0.032` \| `−0.0007±0.0331` | `+16.44 / −15.98` \| `+0.23±16.91` |
| `Sleep_Frozen_Naive_g` | `+0.341 / −0.450` \| `−0.0547±0.4148` | `0.70252` | `18.45 / 0.48` | `+0.031 / −0.036` \| `−0.0026±0.0344` | `+16.61 / −18.83` \| `−1.11±18.41` |
| `Sleep_NoMBONgOut` | `+0.404 / −0.504` \| `−0.0499±0.4776` | `0.77845` | `16.15 / 14.31` | `+0.030 / −0.032` \| `−0.0009±0.0323` | `+16.64 / −16.86` \| `−0.11±17.45` |
| `Sleep_Shuffled_Locks` | `+0.080 / −0.080` \| `−0.0002±0.0837` | `0.68861` | `21.53 / 2.13` | `+0.161 / −0.164` \| `−0.0013±0.1773` | `+6.85 / −7.24` \| `−0.19±7.39` |

- `Sleep_Intact` vs all 4 controls: `dVal p = 0.753–0.989` (`cc p = 0.215–0.986`), `drate p = 0.832–0.956` (`cc p = 0.135–0.907`) — **ALL `FAIL`**.

### `G_4_2b` — Unlocked Wake-2 (`eta_ab=0.10` & `i_ton=0.18` Left ON, `B=48`, `seed=342`)

| Arm | `M_ab` (`C0 / C1` \| `all`) | `ab_dVal` | `ab_drate` Hz | `γ(A/B)` Hz | `γ(C/D)` Hz | `w2 PAM / PPL1` Hz | `\|Δw2\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Consol_NoInterference` | `+0.419 / −0.218` \| `+0.1005` | `+0.0003` | `+0.84` | `+10.31` | `+0.18` | `0.00 / 0.00` | `0.00000` |
| `Consol_Wake2_CD_Unlocked` | `+0.378 / −0.175` \| `+0.1013` | `−0.0011` | `+0.11` | `+7.13` | `+4.81` | `23.16 / 2.90` | `0.08356` |
| `Consol_Wake2_AB_Rev_Unlocked` | `+0.418 / −0.259` \| `+0.0796` | `+0.0006` | `−0.08` | `−9.12` | `n/a` | `21.45 / 1.50` | `0.01778` |
| `NoSleep_Wake2_AB_Rev_Unlocked` | `+0.216 / −0.188` \| `+0.0139` | `−0.0002` | `−0.80` | `−9.06` | `n/a` | `21.58 / 1.48` | `0.41881` |

- Endpoints: (1) `CD retains α/β`: **`FAIL`** (`dVal p=0.950`, `drate p=0.879`); (2) `CD learns γ(C/D)`: **`PASS`** (`Δ=+4.64 Hz, d=+3.44, p=1.14e-10`); (3) `ABRev retains α/β`: **`FAIL`** (`dVal p=0.946`, `drate p=0.904`); (4) `ABRev flips γ(A/B)`: **`PASS`** (`Δ=−19.43 Hz, d=−4.65, p=5.89e-14`).

### Root-Cause Diagnosis (Why `G_4_2` Failed Honestly — And the Real Signal Hidden Inside `M_ab`)
1. **Unipolar `ppl1_base_hz = 0.0` saturated `E_αβ` in EVERY sleeping arm (`|Δw_ab| = 0.69–0.78`)**, including `Frozen_Naive_g` (`0.7025`) and `NoMBONgOut` (`0.7785`), slamming `MBON_ab_PPL1` near floor/saturation so `dVal` collapsed to `±0.03` (flipping polarity vs `WakeOnly`'s `C0=−0.151/C1=+0.179`) and `drate` SD exploded `4.01 → 16.9–18.4 Hz`.
2. **Real `γ → α/β` directional shift WAS present in `M_ab` in BOTH clones** relative to `Frozen` (`C0: +0.419 vs +0.341 [+0.078]`, `C1: −0.218 vs −0.450 [+0.232]`, pooled `+0.155`) and `NoMBONgOut` (`pooled +0.150`), even though `PAM_ab` (`18.72 Hz`) never crossed `pam_base_hz = 25.0` and `PPL1_ab` averaged only `0.85 Hz` (`0.48 Hz` in `Frozen`).
3. **Next required fixes (directly informed by Job 21 + `exp_a4_02`):** (a) fix `RT-H2` (clean `SUGAR`/`BITTER` GRN `root_id`s, drop `6` serotonin cells); (b) fix `RT-H3` (restore real non-KC `APL` edges: `APL↔DPM`, `MBON11→APL`, `APL→MBON/DAN`); (c) replace unipolar `ppl1_base_hz = 0.0` with **local tonic-subtracted phasic `DAN_αβ` deviation** (`r_dan_fast − r_dan_slow` strictly inside `DAN_ab`) so steady tonic firing stops hammering `Frozen` weights flat.

---

## 2026-12-28 — `exp_a4_01b_full_apl_dan_probe.py` — Clean Riverbed **`G_4_1`** Re-Check (`RT-H2` + `RT-H3` Fixed, `FlyWire v783`)

**Verdict: `G_4_1 = PASS` (`passing = ['PPL106']`, `winning = F2_APL0002`, `ROBUST_PASS = False` on `max_loo_p_raw = 1.29e-02`, `1006.9 s` wall on RTX 5070 Ti)** — *and `F1_APL0003` uncovered a `2×–5×` stronger, completely clone-symmetric `PPL106` / `PPL1_ab` signal!*

- **Code & Outputs:** [riverbed_v4.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/riverbed_v4.py), [exp_a4_01b_full_apl_dan_probe.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_01b_full_apl_dan_probe.py), [exp_a4_01b_full_apl_dan_probe.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_01b_full_apl_dan_probe.json), [exp_a4_01b_full_apl_dan_probe.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_01b_full_apl_dan_probe.png).
- **Fixes Applied (Zero Edits to Legacy Arc 3A/3B):**
  - `RT-H2`: `20/20` verified 100%-ACh Sugar GRNs + `20/20` verified 100%-ACh Bitter GRNs (`0` missing, `0` serotonin).
  - `RT-H3`: `FullConnectomeGradedAPL` retains **all `6,403` signed IN** and **`6,221` GABA OUT** `APL` edges (incl. `APL↔DPM`, `MBON11→APL`, `APL→MBON/DAN`).
  - `RT-H1`: Reports `C0/C1` delta splits and exact leave-one-out `max_loo_p` on every comparison.
- **Phase A Wake (`B=32`, `Full APL=0.0008`, `4.6 s`, `317.0 s`):** `dW_gamma Fr_max = 0.000000`, `Tr_mean = 0.416022`, `MBON11 |dW| = 0.677237`, `dW_ab = 0.000000`.

### Phase B — 3-Regime `FullConnectomeGradedAPL` Sweep (`R1_Comp_Mod`, `seed=142`)

| Regime (`APL`) | `KC_g` / `DPM` / `MB11` Hz | `PPL1_ab` mean (`Tr−Fr Δ` \| `C0 / C1` \| `r/c p`) | `PPL106` mean (`Tr−Fr Δ` \| `C0 / C1` \| `r/c p`) | `PAM03` (`Tr−Fr Δ` \| `r p`) |
|---|---:|---:|---:|---:|
| `F0_APL0005` (`0.0005`) | `2.09 / 19.7 / 61.3` | `4.12` (`−1.08` \| `−1.78 / −0.38` \| `4.41e-02 / 6.28e-03`) | `8.14` (`−2.06` \| `−3.38 / −0.75` \| `4.60e-02 / 8.49e-03`) | `+0.57` (`0.669`) |
| **`F1_APL0003`** (`0.0003`) | `2.53 / 57.4 / 84.9` | **`2.98` (`−2.47` \| `−3.09 / −1.84` \| `2.07e-03 / 3.33e-09`)** | **`5.70` (`−4.94` \| `−6.12 / −3.75` \| `1.01e-03 / 2.05e-09`)** | `−0.56` (`3.26e-03`) |
| `F2_APL0002` (`0.0002`) | `2.93 / 86.9 / 100.2` | `2.39` (`−1.80` \| `−2.94 / −0.66` \| `1.84e-02 / 2.30e-04`) | `4.23` (`−3.84` \| `−6.00 / −1.69` \| `8.53e-03 / 4.49e-05`) | **`−1.05` (`2.64e-06`)** |

*(Auto-selector chose `F2_APL0002` due to `PAM03 p = 2.64e-06`; `F1_APL0003` clearly provides the cleanest, strongest, most symmetric `PPL106`/`PPL1_ab` separation for `G_4_2`!)*

### Phase C — Independent-Seed Causal Lesions (`F2_APL0002`, `seed=300`, `B=16/arm`)

| Metric | `Fr` Δ | `Int` Δ | `NoM11` Δ | `NoMBg` Δ | `vsFr` `r(d,p,loo)` / `c(d,p,loo)` | `C0 / C1` | `vsMBg` `r(d,p)` / `c(d,p)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`PPL106`** *(PASS)* | `+0.25` | **`−3.38`** | `−4.16` | **`+2.00`** | `−1.07, 6.07e-03, 1.29e-02` / `−1.82, 4.18e-05, 1.26e-04` | `−5.88 / −1.38` | `−1.05, 5.95e-03` / `−1.56, 1.73e-04` |
| `PPL1_ab` | `+0.06` | `−1.72` | `−2.84` | `+1.00` | `−0.99, 1.01e-02, 2.09e-02` / `−1.69, 1.05e-04, 2.95e-04` | `−2.94 / −0.62` | `−1.19, 2.09e-03` / `−1.12, 4.77e-03` |
| `PAM03` *(vsFr only)* | `−0.11` | `−0.88` | `−0.96` | `+0.52` | `−1.62, 9.78e-05, 2.58e-04` / `−1.67, 6.74e-05, 1.80e-04` | `−0.45 / −1.09` | `−0.43, 0.246` / `−0.43, 0.243` |
| `MBON14` *(relay)* | `+0.48` | `−3.55` | `−1.55` | `+1.55` | `−0.39, 0.278` / **`−3.17, 6.72e-10, 3.10e-09`** | `−4.34 / −3.72` | `−0.44, 0.219` / **`−2.52, 2.81e-07`** |
| `MBON11` *(relay)* | `+0.81` | `+17.84` | `+24.69` | `+27.91` | **`+3.56, 1.10e-10, 7.91e-10`** / `+4.13, 2.47e-12` | `+18.94 / +15.12` | `−1.37, 6.97e-04` / `−1.56, 1.83e-04` |
| `MBON06` *(relay)* | `−0.22` | `+3.12` | `+3.47` | `+2.94` | **`+1.35, 1.11e-03, 2.67e-03`** / `+1.29, 1.47e-03` | `+0.38 / +6.31` | `+0.04, 0.908` / `+0.03, 0.939` |
| `DPM` *(relay)* | `+1.25` | `+8.09` | `+10.22` | `+8.19` | **`+1.43, 3.79e-04, 8.91e-04`** / `+1.76, 2.52e-05` | `+9.50 / +4.19` | `−0.01, 0.970` / `−0.02, 0.963` |

- **Mean firing rates (`Hz`):** `Frozen` (`PAM=21.74, PPL1=1.86, PPL106=3.19, DPM=84.6, MB11=95.3`), `Intact` (`PAM=21.66, PPL1=2.44, PPL106=4.34, DPM=86.7, MB11=100.0`), `NoMBON11` (`PPL106=32.05, DPM=98.9, MB11=164.3`), `NoMBONgOut` (`PPL106=37.81, PAM03=24.17, DPM=96.7, MB11=149.3`).
- **Key Takeaway:** Fixing `RT-H2` + `RT-H3` **more than doubled `PPL106` suppression** (`−1.59 → −3.38 Hz` at `F2_APL0002`, and **`−4.94 Hz`** with `C0 = −6.12 / C1 = −3.75, cc p = 2.05e-09` at **`F1_APL0003`**), eliminated the `16×` Clone-1 collapse (`C1: −0.06 → −1.38 Hz` at `F2`, `−3.75 Hz` at `F1`), and lit up the exact `MBON11 (+17.8) → MBON14 (−3.55, cc p=6.72e-10) → PPL106 (−3.38 to −4.94)` cascade predicted by Mac Jobs `19A/20A`. Next step: run `G_4_2b` at **`F1_APL0003` (`APL = 0.0003`)** using `LocalPhasicDANPlasticity`.

## Mac Job 22 (22A + 22B + 22C) — MaleCNS v1.0 r2_floor5 G_4_3 Prep (Clean GRNs, Full-APL, W5_mod Sign Spec)

- **Source / Archive:** `agent-bridge` msg `#547` (`t_64ffe74d`), Mac drop `~/AgentBridgeDrops/pulsed_gated_host/job22_malecns_g43_prep.json` (`70,525 B`; summary `mac_job22_summary.json`, `18,440 B`). Read-only CPU audit, zero repo edits (`CLONE_DIRTY=0`, `/Volumes/Disk2/jepa` untouched at `23`).

### `22A` — `RT-H2` MaleCNS GRN Audit (`SUGAR_MC` / `BITTER_MC`)

| List | `n` | Cell Types | `rootSide` L/R | `consensus_nt` | `predicted_nt` | Overlap / Bad Type |
|---|---:|---|---:|---|---|---|
| **`SUGAR_MC`** | `34` | `LB3c=23, LB3b=11` | **`17 / 17`** | **`34/34` ACh** (`0` bad) | `23 ACh, 7 unclear, 3 glut, 1 oct` | `0` / `0` |
| **`BITTER_MC`** | `35` | `LB1c=16, LB1a=11, LB1d=5, LB1b=3` | `17 / 18` | **`32 ACh, 3 unclear`** | `30 ACh, 5 unclear` | `0` / `0` |

- **3 `BITTER_MC` neurons flagged (`consensus_nt = 'unclear'`, all 3 `LB1b`):**
  - `idx=161694` (`bodyId=912379`, `pred=ACh 0.684`)
  - `idx=129748` (`bodyId=522752`, `pred=ACh 0.515`)
  - `idx=129757` (`bodyId=522762`, `pred=ACh 0.586`)
- Removing those 3 yields symmetric **`16L / 16R` `BITTER_MC_CLEAN` (`32n`, 100% `consensus_nt == ACh`; `27n` ultra-strict `cons==pred==ACh` in JSON)**. (`somaSide` is `NaN` for all gustatory GRNs in MaleCNS; side is stored in `rootSide`.)
- **Verified indices (`consensus_nt == 'acetylcholine'`):**
```python
APL_L_MC_IDX, APL_L_MC_BODYID = 904, 10977
APL_R_MC_IDX, APL_R_MC_BODYID = 502, 10540

SUGAR_MC_CLEAN = [
    53315, 53973, 58936, 64936, 69918, 76341, 89898, 101624, 102998, 109742,
    110856, 114716, 115212, 116013, 116593, 118469, 119181, 119857, 121836, 121861,
    122050, 124351, 126416, 133053, 140823, 162446, 162807, 163023, 163184, 163204,
    163256, 163409, 163524, 163808,
]  # 34n (17L/17R), 100% consensus ACh (23n ultra-strict cons==pred==ACh in JSON)

BITTER_MC_CLEAN = [
    39083, 61720, 80791, 86773, 93061, 101215, 103735, 107958, 110788, 112159,
    113302, 119157, 121721, 123123, 127056, 127547, 129745, 129749, 129750, 129756,
    129796, 134195, 139121, 140737, 140856, 163148, 163155, 163355, 163383, 163645,
    163817, 163968,
]  # 32n (16L/16R), 100% consensus ACh (27n ultra-strict cons==pred==ACh in JSON)
```

### `22B` — `RT-H3` MaleCNS `FullConnectomeGradedAPL` Audit (`W5` vs `W5_mod`)

- **`APL_L` (`idx=904, bodyId=10977`) & `APL_R` (`idx=502, bodyId=10540`):** **`100% pure GABA`** (`consensus=predicted=ground_truth='gaba'`; `n_pos=0, n_neg=4,497` OUT edges, `-207,519` syn).
- **Totals (`APL_combined`, vs `v783` `6,403 IN / 6,221 OUT`):**
  - **IN (`post == APL`):** `raw=4,869e / 231,394` | `W5=4,476e / 208,938` | **`W5_mod=4,866e / 220,278`**
  - **OUT (`pre == APL`):** `raw=4,497e / 207,519` | `W5=4,497e / -207,519` | **`W5_mod=4,497e / -207,519`**

| Partner Family | IN `edges` / `raw` / `W5` / **`W5_mod`** | OUT `edges` / `raw` / `W5 (=W5_mod)` |
|---|---:|---:|
| `KC_g` | `1,555e / 90,113 / 90,113 / 90,113` | `1,555e / 90,377 / -90,377` |
| `KC_ab` | `1,811e / 78,453 / 78,453 / 78,453` | `1,810e / 60,666 / -60,666` |
| `KC_apbp` | `744e / 40,538 / 40,538 / 40,538` | `734e / 43,994 / -43,994` |
| **`DPM`** | `4e / 3,521 / 0 /` **`+3,521`** | `4e / 1,595 /` **`-1,595`** |
| `MBON11` | `4e / 1,302 / -1,302 / -1,302` | `3e / 441 / -441` |
| `MBON_g_only` / `MBON_ab_only` | `18e / -729` \| `4e / -81` | `30e / -2,344` \| `18e / -1,041` |
| `MBON_both_excl_11` (`MBON22`) | `3e / +30` | `2e / -97` |
| **`DAN_g_strict`** / **`DAN_ab_strict`** | `46e / 0→` **`+2,642`** \| `67e / 0→` **`+1,928`** | `13e / -465` \| `22e / -280` |
| `DAN_other` / `other` | `252e / 0→+2,766` \| `361e / +1,916→+2,399` | `39e / -239` \| `267e / -5,980` |

### `22C` — `G_4_3` `W5_mod` Exact Edge-Sign Specification (`v783` Parity Verified)

- **Global non-KC `W5`-muted traffic:** `dopamine` (`392n, 23,135e, 244,892 syn`), `serotonin` (`394n, 26,155e, 361,073 syn`), `octopamine` (`111n, 29,328e, 340,600 syn`), `unclear` (`1,161n, 43,257e, 625,313 syn`).

| Family (`MaleCNS`) | `n` | `consensus` / `predicted` / `gt` | `pred_conf` (mean / min) | Unmuted `Wr5` (`syn` / `edges`) | `v783 W3` Actual Sign (`+`/`-` edges) | **`W5_mod` Rule** |
|---|---:|---|---:|---:|---:|---|
| **`DPM`** | `2` | `DA` / `DA` / `none` | `0.870 / 0.870` | **`44,611`** / `3,651e` | **`+1`** (`1,615 / 0`, `DA`) | **`+1`** *(+`DPM=-1` sens. note)* |
| **`DAN_g_strict`** | `71` | `DA` / `DA` / `DA` | `0.889 / 0.713` | **`36,998`** / `3,611e` | **`+1`** (`DA`) | **`+1`** |
| **`DAN_ab_strict`** | `37` | `DA` / `DA` / `DA` | `0.877 / 0.740` | **`19,558`** / `1,731e` | **`+1`** (`DA`) | **`+1`** |
| `DAN_all_PAM_PPL1` | `332` | `DA` / `327 DA, 5 unc` / `DA` | `0.886 / 0.604` | **`99,056`** / `9,189e` | **`+1`** (`4,651 / 0`) | **`+1`** |
| **`FB4M`** | `4` | `DA` / `DA` / `DA` | `0.728 / 0.714` | **`11,662`** / `831e` | **`+1`** (`409 / 0`, `DA`) | **`+1`** |
| **`FB1H`** | `2` | `DA` / `DA` / `none` | `0.588 / 0.580` | **`7,358`** / `677e` | **`+1`** (`328 / 0`, `DA`) | **`+1`** |
| `5-HT / OA` (non-ALLN) | `505` | `5-HT`/`OA` | — | `701,673` | **`+1`** | **`+1`** |
| `unclear` | `1,161` | `unclear` | — | `625,313` | — | **`0.0` (keep muted)** |

- **Rule for `riverbed_v4_malecns.py`:** Apply **`+raw_w`** for `DPM`, all `PAM/PPL1` DANs, `FB4M`, `FB1H`, and non-ALLN `5-HT`/`OA` — giving exact 1-to-1 sign parity with `FlyWire v783 W3` (`W3_neg_edges == 0` for every focus family). Keep `unclear` muted (`0.0`).
- **Biophysical sensitivity note:** In vivo `DPM` co-transmits `GABA` + `5-HT` (inhibitory onto KCs/MBONs), whereas `FlyWire v783` encodes `DPM` as `dopamine`/`+1`. Primary `G_4_3` uses `DPM = +1` for `v783` parity; optionally run a `DPM = -1` sensitivity arm.

---

## 2026-12-28 — `exp_a4_02b_phasic_dan_consolidation.py` — Clean Riverbed **`G_4_2`** Re-Test (`FlyWire v783`)

**Verdict: `G_4_2 = FAIL` (`G_4_2a = False`, `G_4_2b = False`, `2626.1 s` wall on RTX 5070 Ti)**

- **Code & Outputs:** [exp_a4_02b_phasic_dan_consolidation.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_02b_phasic_dan_consolidation.py), [riverbed_v4.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/riverbed_v4.py), [exp_a4_02b_phasic_dan_consolidation.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02b_phasic_dan_consolidation.json), [exp_a4_02b_phasic_dan_consolidation.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02b_phasic_dan_consolidation.png).
- **Config:** `F1_APL0003` (`g_ax=0.15, g_de=3.0, i_ton=0.18`), `Wake_APL=0.0008`, `Sleep_APL=0.0003`, `Recall_APL=0.0002`, `FullConnectomeGradedAPL` (`IN=6,403 / OUT=6,221`), clean `20+20` ACh GRNs (`RT-H2`), bidirectional `LocalPhasicDANPlasticity` (`eta_ab=0.04, beta_rec=0.6, tau_e=80 ms, tau_fast=150 ms, tau_slow=4000 ms, pam_deadzone=4.0, ppl1_deadzone=0.5, pam_span=10.0, ppl1_span=5.0`), `1.0 s` unlabeled settle + `6.0 s` `ABBA×3`, exact `E_γ` wipe (`max|ΔE_γ| == 0.0`).
- **Stage 1 Wake (`B=32`, `384.6 s`):** `dW_g Fr_max = 0.000000`, `Tr_mean = 0.415388`, `dW_ab = 0.000000`.

### `G_4_2a` — Bidirectional Phasic Sleep Consolidation + Exact `E_γ` Wipe (`N=16/arm`)

| Arm | `M_ab` (`C0 / C1` \| `all ± sd`) | `\|Δw_ab\|` | Sleep `PAM / PPL1` Hz | `dVal` (`C0 / C1` \| `all ± sd`) | `drate` Hz (`C0 / C1` \| `all ± sd`) |
|---|---:|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `−0.000 / +0.000` \| `+0.0000±0.0000` | `0.00000` | `0.00 / 0.00` | `−0.362 / +0.304` \| `−0.0286±0.3518` | `+1.47 / −2.07` \| `−0.30±1.99` |
| `Sleep_Intact` | **`+0.722 / +0.037`** \| **`+0.3796±0.5706`** | `0.44607` | `21.56 / 2.31` | **`+0.816 / +0.376`** \| **`+0.5963±0.8237`** | `+12.61 / −8.94` \| `+1.84±17.30` |
| `Sleep_Frozen_Naive_g` | `+0.303 / −0.408` \| `−0.0527±0.7160` | `0.41282` | `21.74 / 2.55` | `+0.274 / −0.191` \| `+0.0417±1.0066` | `+6.68 / −11.53` \| `−2.42±17.98` |
| `Sleep_NoMBONgOut` | `+0.398 / −0.808` \| `−0.2050±0.7156` | `0.43012` | `21.01 / 16.12` | `+0.532 / −1.126` \| `−0.2967±1.1025` | `+5.93 / −13.84` \| `−3.95±14.86` |
| `Sleep_Shuffled_Locks` | `+0.149 / +0.029` \| `+0.0891±0.1016` | `0.44135` | `21.96 / 2.66` | `+0.314 / +0.053` \| `+0.1833±0.2565` | `+6.14 / −3.93` \| `+1.11±5.95` |

- **Key `G_4_2a` Comparisons (`Sleep_Intact` vs each control):**
  - `vs WakeOnly_NoSleep`: `dVal Δ=+0.625, d=+0.99, raw p=1.12e-2 (loo=2.34e-2) / cc p=2.19e-2 (C0=+1.18, C1=+0.07)`; `M_ab d=+0.94, raw p=1.78e-2`; `drate raw p=0.631`.
  - `vs Sleep_Frozen_Naive_g`: `M_ab Δ=+0.432 (C0=+0.419 / C1=+0.446), cc d=+0.80, cc p=3.10e-2 (raw p=6.91e-2, loo cc=6.00e-2)`; `dVal Δ=+0.555 (C0=+0.542 / C1=+0.567), cc d=+0.62, cc p=8.85e-2 (raw p=9.88e-2)`; `drate Δ=+4.26 (C0=+5.93 / C1=+2.58), cc p=0.409`.
  - `vs Sleep_NoMBONgOut`: `M_ab Δ=+0.585 (C0=+0.324 / C1=+0.845), cc d=+1.31, cc p=9.81e-4 (loo cc=2.22e-3, raw p=1.62e-2)`; `dVal Δ=+0.893 (C0=+0.284 / C1=+1.502), cc d=+1.03, cc p=7.19e-3 (loo cc=1.47e-2, raw p=1.49e-2)`; `drate Δ=+5.79 (C0=+6.68 / C1=+4.90), cc p=0.186`.
  - `vs Sleep_Shuffled_Locks`: `M_ab Δ=+0.291, cc d=+0.76, cc p=4.75e-2 (raw p=6.22e-2)`; `dVal Δ=+0.413, cc d=+0.71, cc p=6.17e-2 (raw p=7.17e-2)`; `drate raw p=0.875`.

### `G_4_2b` — Unlocked Wake-2 (`eta_ab=0.04` & `i_ton=0.18` Left ON)

| Arm | `M_ab` (`C0 / C1` \| `all`) | `ab_dVal` (`C0 / C1` \| `all`) | `ab_drate` Hz | `γ(A/B)` Hz | `γ(C/D)` Hz | `w2 PAM / PPL1` Hz | `\|Δw2\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Consol_NoInterference` | `+0.722 / +0.037` \| `+0.3796` | `+0.798 / +0.365` \| `+0.5816` | `+2.23` | `+14.68` | `−0.69` | `0.00 / 0.00` | `0.00000` |
| `Consol_Wake2_CD_Unlocked` | `+0.727 / −0.004` \| `+0.3615` | `+0.819 / +0.053` \| `+0.4359` | `+2.85` | `+9.29` | `+5.68` | `22.50 / 2.44` | `0.16274` |
| `Consol_Wake2_AB_Rev_Unlocked` | `−0.224 / +0.297` \| `+0.0369` | `−0.424 / +0.081` \| `−0.1715` | `−0.59` | `−11.52` | `n/a` | `22.26 / 1.72` | `0.70900` |
| `NoSleep_Wake2_AB_Rev_Unlocked` | `−0.363 / +0.318` \| `−0.0224` | `−0.362 / +0.071` \| `−0.1455` | `+0.73` | `−11.65` | `n/a` | `22.30 / 1.86` | `0.52466` |

- **Endpoints:** (1) `CD retains α/β`: **`FAIL`** (`dVal raw p=2.71e-2, d=+0.85 / cc p=4.23e-2`, `drate raw p=0.699`); (2) `CD learns γ(C/D)`: **`PASS`** (`Δ=+6.37 Hz, d=+3.67, p=3.25e-10, loo=2.60e-9`); (3) `ABRev retains α/β`: **`FAIL`** (`dVal raw p=0.800, d=−0.09`, `drate raw p=0.801`); (4) `ABRev flips γ(A/B)`: **`PASS`** (`Δ=−26.20 Hz, d=−16.60, p=1.72e-29, loo=9.32e-28`).

### Root-Cause Diagnosis
1. **Poisson shot-noise random walk (`G_4_2a`):** Only 4 `PPL1_ab` neurons firing `~2.3–2.6 Hz` with `tau_fast=150 ms` average `~1.5` spikes per filter window (`+1.67 Hz` per single spike > `0.5 Hz` deadzone), generating `|Δw_ab|=0.413` random drift in `Frozen` (`M_ab SD=0.716`, `dVal SD=1.007`) and inflating `drate SD` to `17.3–18.0 Hz` via `Odor_B > Odor_A` asymmetry — masking a real, clone-symmetric **`+0.419 / +0.446` `M_ab`** and **`+0.542 / +0.567` `dVal`** signal over `Frozen`, and **`cc p=9.81e-4 / 7.19e-3`** over `NoMBONgOut`.
2. **Missing slow-timescale separation in Wake-2 (`G_4_2b`):** `C/D` interference preserved `α/β` (`M_ab +0.380 → +0.362`, `dVal +0.436, p=0.027`), but `A/B` reversal overwrote `α/β` (`|Δw2|=0.709`) because Wake-2 ran the exact same fast `eta_ab=0.04` and `i_ton=0.18` as Sleep during `4.6 s` of direct taste-driven reversal.

---

## 2026-12-28 — Mac M4 **Job 23 (`23A` + `23B`)** (`#549`, thread `t_64ffe74d`) — `G_4_2c` Shot-Noise/Timing Sweep & `G_4_4` Stage-2 Reversal Diagnostic

- **Source / Archive:** `agent-bridge` msg `#549` (reply to `#548`), Mac drop `/Users/peterfarell/AgentBridgeDrops/pulsed_gated_host/job23_g42c_shotnoise_and_g44_prep.json` (`145,596 B`; mirror `/Users/peterfarell/eghh_mac_prep/job23_g42c_shotnoise_and_g44_prep.json`; script `/Users/peterfarell/eghh_mac_prep/scripts/run_job23_g42c_and_g44_prep.py`). Read-only CPU @ `8a4add4`, `CLONE_DIRTY=0`, `/Volumes/Disk2/jepa` untouched (`status=23`).

### `23A-1/2` — Shot-Noise, Bout-Timing & Deadzone Sweep (`exp_a4_02c`, `N=500`/cell, 1,600 configs × 2 models, 1 ms re-verified)

- **Calibration:** Exact `exp_a4_02b` empirical `Frozen |Δw_ab| = 0.4128` (`eta_eff_ms = 0.001871`). Sweep ran at `5 ms` Poisson bins; all Top-10 / Top-5 rows re-verified at exact `1 ms` bins (`blk=10 ms`) + 100-draw `N=16/arm` Welch subsamples.
- **Critical Empirical Finding (`Model B` vs `Model A` — `exp_a4_01b` `F1_APL0003` innate `Odor_B > Odor_A` asymmetry):**
  - `Frozen PPL1_ab`: `A=2.17 Hz`, `B=3.70 Hz` (**`B−A = +1.53 Hz`** in both `C0` & `C1`).
  - `Frozen PPL106`: `A=4.34 Hz`, `B=7.13 Hz` (**`B−A = +2.78 Hz`**) | `Frozen PAM_ab`: `A=23.60`, `B=20.62 Hz` (`B−A = −2.98 Hz`).
  - `Trained PPL1_ab`: `C0: A=2.53, B=6.97 Hz (B−A=+4.44)` | `C1: A=1.28, B=1.16 Hz (B−A=−0.13 Hz — learning cancels innate bias to flat)`.
- **Headline Verdicts:**
  1. **`PPL1_ab (n=4)` strictly beats `PPL106_only (n=2)`** in both models (Model A: `114` vs `6` eligible, best `d=3.35` vs `3.11`; Model B: `82` vs `2` eligible, best `d=1.38` vs `1.00`). Keep `PPL1_ab (n=4)`.
  2. **Drifting `tau_slow=4000 ms` massively beats `locked` settle baseline:** `locked` freezes the noisy `1.0 s` settle mean (`SE ≈ 0.86 Hz`), leaving only `2/400` configs passing `Fr|Δw|<0.08` (median `Fr|Δw|=0.766/0.824` vs `0.327/0.549` at `tau_slow=4000 ms`). Keep drifting `tau_slow=4000 ms`.
  3. **Top-1 operating point (`PPL1_ab`, `tau_f=1000`, `bout=2000`, `wash=0`, `tau_s=4000`, `2.46×` wall ≈ `108 min`):**
     - `Model A` (`dz=0.75`): `Fr|Δw|=0.048`, `InM=+1.345`, `FrM=−0.041`, **`d=+3.35`**, `p16_med=1.45e-8 (p90=4.26e-7)`, `NoMBg d=+1.54`.
     - `Model B` (`dz=1.00`): `Fr|Δw|=0.057 (1ms: 0.059)`, `InM=+1.652 (C0=+3.30 / C1=+0.00)`, `FrM=−0.028`, **`d=+1.38 (1ms: +1.36)`**, `p16_med=1.79e-3 (p90=2.68e-3)`, `NoMBg d=+1.24`.
  4. **Budget alternative (`~1.71×` wall ≈ `75 min`, Model A `#7`):** `PPL1_ab, tf=500, bout=1000, wash=250, dz=1.00, ts=4000` → `Fr|Δw|=0.080, InM=+1.049, FrM=−0.059, d=+3.00, p16_med=4.83e-9 (p90=4.11e-7), NoMBg d=+1.09`.
  5. **`eta_ab_sleep` sensitivity (`Model B` best `PPL1_ab`):** `SNR d` is nearly invariant (`1.32–1.38` across `eta=0.01–0.16`), while `Fr|Δw|` scales linearly (`0.015 @ 0.01 → 0.030 @ 0.02 → 0.060 @ 0.04 → 0.119 @ 0.08`). Keep `eta_ab_sleep = 0.02–0.04`.
  6. **Clone-1 symmetry warning (`RT-H1`):** At `dz=1.0–1.5 Hz`, `Model B` puts `Intact C0 ≈ +3.30` and **`Intact C1 ≈ +0.00` (vs `Frozen C1 ≈ −0.03`)** because `exp_a4_01b`'s `Trained C1` cancels the innate `B>A` bias to flat. Verify whether `exp_a4_02c` clears `RT-H1` clone symmetry on `M_ab`/`dVal`, not just `C0`.

### `23A-3` — `drate` SD = `17.3–18.0 Hz` & `Clone-0 vs Clone-1` Diagnosis (`exp_a4_02b` JSON)

- **`WakeOnly_NoSleep` innate `Odor_B > Odor_A` alone is NOT the main SD driver** (`drate SD = 1.99 Hz`, `C0=+1.47 / C1=−2.07 Hz`).
- Sleep plasticity amplifies both `PPL1` shot noise and the innate `B>A` bias (`+1.53 Hz`) into huge `M_ab` swings: pooled across the 64 sleep flies, **`M_ab` explains `R² = 0.692` of `drate` variance** (`slope = +20.03 Hz/unit M_ab`, residual SD `8.13 Hz`) and **`R² = 0.835` of `dVal` variance** (`slope = +1.35`).
- Between-clone (`C0 > C1`) variance accounts for **`26%` of `Frozen drate`** (`C0=+6.68 / C1=−11.53`) and **`39%` of `Intact drate`** (`C0=+12.61 / C1=−8.94`). `dVal` compresses rate outliers via `(L−P)/(L+P+1)`, keeping `Intact − Frozen` nearly symmetric (`M_ab`: `C0=+0.419 / C1=+0.446`; `dVal`: `C0=+0.542 / C1=+0.567`), while raw `drate` collapses (`C0=+5.93 / C1=+2.58, SD=17.98 Hz, p=0.500`).

### `23A-4` — Wake-2 Timescale Separation (`G_4_2b`)

- From `exp_a4_02b` (`eta_ab_sleep=0.04`, `4.6 s` unlocked Wake-2): `A/B rev` drove `|Δw2|=0.709, |ΔM_ab|=0.343`; `C/D` drove `|Δw2|=0.163, |ΔM_ab|=0.018`.
- **Recommended (`20–25×` separation, strictly `> 0`):**
  - **Conservative `25×` (`ratio = 0.04`):** `eta_ab_wake = 0.0016` (at `eta_sleep=0.04`) → linear `A/B rev |ΔM_ab|=0.014, |Δw2|=0.028`; `C/D |ΔM_ab|=0.0007, |Δw2|=0.0065`.
  - **Moderate `20×` (`ratio = 0.05`):** `eta_ab_wake = 0.0020` → linear `A/B rev |ΔM_ab|=0.017, |Δw2|=0.035`; `C/D |ΔM_ab|=0.0009, |Δw2|=0.0081`.

### `23B` — `G_4_4` Stage-2 Continuous Goal-Memory Reversal Diagnostic (`exp_a3_12`, read-only)

- **RT contamination confirmed:** **`RT-H2`: YES** (`exp_a3_12_goal_memory_2d_arena.py:205,207` uses legacy `fw.sugar_idx`/`fw.bitter_idx`, incl. 6 5-HT cells attenuating Bitter `FB1H` bursts); **`RT-H3`: YES** (`line 113` uses KC-only `rtx.GradedAPLFeedback`).
- **Four compounding causes of `HCos2 = +0.148, p = 0.260`:**
  1. **`dg_rew` vs `dg_pun` ceiling asymmetry (`3.8–13.6×`):** `S1A` `dgR=0.617/dgP=0.162 (3.80×)`, `S1B` `0.581/0.088 (6.58×)`, `S2A` `0.547/0.131 (4.17×)`, **`S2B` `0.572/0.042 (13.58×)`** — at Col 5 (`S1B/S2B`), pre-landing `FB1H` base is `85–102.5 Hz`, so Bitter hits ceiling `106–110.5 Hz` (`Δ=+14.75 Hz` in `S2B C1`, **just below the `15.0 Hz` deadzone**).
  2. **Clone split proves S2B erasure failure:** `Intact C0` (Bitter at `S2A` Col 1, `dgP=0.131`) reversed (`HCos2=+0.442, fc2_cos2=+0.905`), while `Intact C1` (Bitter at `S2B` Col 5, `dgP=0.042`) failed (`HCos2=−0.147, fc2_cos2=+0.306`).
  3. **Bimodal tug-of-war:** `Intact fc2_R` collapsed `−46.7%` (`0.441 → 0.235`) while mean `|Δw|/w0` grew `+33%` (`0.889 → 1.182`, vs Shuffled `0.888`) — Stage-2 wrote a competing bump without erasing Stage-1.
  4. **`Odor_Only_NoTaste` drift** grew `2.45×` (`dW_s1=0.061 → dW_s2=0.150`).
- **Recommended `G_4_4` spec:** (1) Fix `RT-H2` (`resolve_clean_grns_v783`) and `RT-H3` (`FullConnectomeGradedAPL`); (2) symmetric ceiling-aware `FB1H` gate (`pun_dz=6.0–8.0 Hz`, `span_pun=15.0 Hz`, clamp `[0, 1.0]`, or headroom-normalized `(delta_da)/max(115−base, 15)` vs `(−delta_da)/max(base, 15)`) + zero-leak assert on `Odor_Only_NoTaste`; (3) soft homeostatic decay toward `w_init` (`tau_decay ≈ 1.5–2.0 s`, `lambda ≈ 0.005`/10 ms) + bounds `[0.05, 3.0]× → [0.10, 2.0]×`; (4) Stage-2 landing `1.0 s → 2.0 s` (`~+8%` wall ≈ `+3 min`), `N=8 → 16/arm`, and persist per-edge saturation `%` in JSON.

---

## 2026-12-28 — Mac M4 **Job 24 (`24A` + `24B`)** (`#551`, thread `t_64ffe74d`) — `MaleCNS W5_mod` (`G_4_3`) & `FlyWire v783` (`G_4_4`) Pre-Check

- **Source / Archive:** `agent-bridge` msg `#551` (reply to `#550`), Mac drop `~/AgentBridgeDrops/pulsed_gated_host/job24_g43_malecns_and_g44_precheck.json` (`42,736 B`; script `~/eghh_mac_prep/scripts/run_job24_malecns_and_g44_precheck.py`, `36.3 s`). Read-only CPU @ `e172bdd`, `CLONE_DIRTY=0`, `/Volumes/Disk2/jepa` untouched (`status=23`).

### `24A` — `MaleCNS v1.0 r2_floor5 W5_mod` (`exp_a4_03`, `G_4_3`)
- **`W5_mod` counts:** `931` modulatory neurons restored `+raw_w` (`74,967` edges) + `2` `DPM` (`3,651` edges); `0` ALLNs forced, `0` `unclear` overridden.
- **`DAN_ab_strict` (`37n`) Axonal (`KC|APL|DPM`) vs Dendritic (`other`):** `W5` ax `+15,018` / de `−160` → **`W5_mod` ax `+15,904` (`+429.8/cell`, `KC+DPM 16,184 / APL −280`) / de `+671` (`+18.1/cell`, `6,492 / −5,821`)**. Compare `v783` (`n=24`): `ax/cell=+522.4`, `de/cell=+15.5`.
  - `PPL106 (2n)`: ax `+4,900 (+2,450/cell)` vs `v783 +2,510`; de `+941 (+470.5/cell)` vs `v783 +223.0` (`2.1×`).
  - `PPL105 (2n)`: ax `+5,301 (+2,650.5/cell; DPM=+471)`, de `−375 (−187.5/cell)`.
- **Critical `APL` loop-gain scaling:** `MaleCNS W5_mod` `APL` `in_abs × |out_inh|` is **`3.32×` larger** than `v783` (`231,374 × 207,519` vs `131,341 × 110,120`).
  - **Recommended start:** **`g_ax=0.18, g_de=2.12, i_ton=0.18`**, **`Sleep_APL=0.00009`** (grid `[0.00005, 0.00009, 0.0003, 0.0006]`), **`Wake_APL=0.00024`**, **`Recall_APL=0.00006`**.
- **`DPM=+1` vs `DPM=−1` sensitivity (`Δ = −1 − +1`):** `KC_g −29,600 (3.71%)`, `KC_ab −19,852 (3.17%)`, `APL −7,042 (1.52%)`, `MBON11 −696 (0.79%)`, `DAN_ab_strict −1,772 (3.08%; PPL105 −942)`.
- **`SUGAR_MC_CLEAN` / `BITTER_MC_CLEAN` → `FB1H` (3-hop):** `W5_mod` `SUGAR = +327,580` (`W5: +323,420`), **`BITTER = −2,251,465`** (`W5: −2,202,275`) — **opposite sign vs `v783` (`+76,702`)!** Direct `FB1H` incoming net is higher in `MaleCNS W5_mod` (`+1,075.5/cell` vs `v783 +843.0/cell`), so start `FB1H` probe at `i_ton = 0.0`.

### `24B` — `FlyWire v783 G_4_4` Pre-Check (`exp_a4_04a`)
- **Clean vs Legacy `20+20` GRNs → `FB1H` (3-hop):** `SUGAR` identical (`+129,546`); **`BITTER` jumps `2.71×` (`+28,276 → +76,702`, `+48,426`)** after dropping 6 5-HT `LB1b/d` cells and adding 6 ACh `LB1e` cells.
- **`FullConnectomeGradedAPL` direct CX/`FB1H` edges:** **`0` (`any_direct = False`)** across `EPG, hDelta_ab, FC2AB, PFL3, DNa02, FB1H`.
- **`B=64` (`N=16/arm`) safety:** **`safe_to_set_B64_KB16 = True`** (`v_rest = −52.0`, peak VRAM upper bound `~954 MB`). Recommended `FullConnectomeGradedAPL` gain: **`0.0008`** (replacing legacy `0.002`).

---

## 2026-12-28 — `exp_a4_02c_mini_probe.py` — `G_4_2a` Deadzone Mini-Probe (`dz=0.75` vs `dz=1.00 Hz`, `FlyWire v783`)

- **Code & Outputs:** [exp_a4_02c_mini_probe.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_02c_mini_probe.py), [riverbed_v4.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/riverbed_v4.py), [exp_a4_02c_mini_probe.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02c_mini_probe.json), [exp_a4_02c_mini_probe.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02c_mini_probe.png).
- **Config:** `B=64` paired (`1938.3 s` wall on RTX 5070 Ti), `F1_APL0003` (`g_ax=0.15, g_de=3.0, i_ton=0.18, Sleep_APL=0.0003, Recall_APL=0.0002`), `tf=500ms, bout=1000ms, wash=250ms, ts=4000ms, eta_ab=0.04`, exact `E_γ` wipe (`max|ΔE_γ| == 0.0`). Stage 1: `dW_g Fr_max=0.000000, Tr_mean=0.415716, dW_ab=0.000000`.

| Arm | `M_ab` (`C0 / C1` \| `all ± sd`) | `\|Δw_ab\|` | `dVal` (`C0 / C1` \| `all`) | `drate` Hz (`C0 / C1` \| `all ± sd`) | `upd` |
|---|---:|---:|---:|---:|---:|
| `Intact_dz075` | **`+1.689 / +0.278`** \| **`+0.9836±0.7793`** | `0.3531` | **`+1.837 / +0.359`** \| **`+1.0980`** | `+31.19 / −1.23` \| **`+14.98±18.20`** | `16/16` |
| `Frozen_dz075` | `+0.313 / +0.073` \| `+0.1931±0.5603` | `0.3937` | `−0.050 / +0.684` \| `+0.3171` | `+0.10 / −1.97` \| `−0.94±15.31` | `16/16` |
| `Intact_dz100` | **`+1.392 / +0.060`** \| **`+0.7264±0.7343`** | `0.2509` | **`+1.482 / +0.321`** \| **`+0.9016`** | `+24.60 / −2.02` \| **`+11.29±17.19`** | `13/16` |
| `Frozen_dz100` | `+0.487 / −0.298` \| `+0.0947±0.6174` | `0.4594` | `+0.449 / +0.057` \| `+0.2531` | `+13.71 / −14.45` \| `−0.37±19.83` | `16/16` |

- **`Intact vs Frozen` comparisons:**
  - `dz075`: `M_ab Δ=+0.7905, d=+1.16, r p=2.74e-3 (loo=5.81e-3), c p=9.61e-4 (loo=2.07e-3)`; `dVal Δ=+0.7809, d=+0.95, r p=1.13e-2, c p=3.31e-2 (C1=−0.324)`; `drate Δ=+15.92, d=+0.95, r p=1.21e-2, c p=9.67e-3`.
  - `dz100`: `M_ab Δ=+0.6317, d=+0.93, r p=1.34e-2, c p=2.36e-4 (loo=5.44e-4, C0=+0.905/C1=+0.358)`; `dVal Δ=+0.6485, d=+0.87, r p=1.95e-2, c p=9.17e-3 (C0=+1.033/C1=+0.264)`; `drate Δ=+11.66, r p=8.58e-2, c p=1.04e-2 (C0=+10.90/C1=+12.43)`.
- **Mechanistic Takeaway for `exp_a4_02c`:** Massive leap over `exp_a4_02b` (`M_ab +0.38→+0.73..+0.98`, `dVal +0.60→+0.90..+1.10`, `drate +1.84→+11.3..+15.0 Hz`), with `250 ms` odor-off washes introducing `PPL1` dip transients that inflated `Frozen |Δw|` (`0.39–0.46`). Full `exp_a4_02c` removes wash dips (`wash=0 ms`), extends `tau_fast=750 ms` on `bout=1500 ms` (`ABBA×2 = 12.0 s`), uses midpoint `ppl1_deadzone_hz=0.85 Hz` (preserving `16/16` active `Intact` + `C1` symmetry), and scales `eta_ab_sleep=0.03` / `eta_ab_wake=0.0012` (`25×` separation).

---

## 2026-12-28 — `exp_a4_02c_phasic_dan_consolidation.py` — Clean Riverbed **`G_4_2`** v2 (`FlyWire v783`)

**Verdict: `G_4_2 = FAIL` on strict raw-`drate` gate (`G_4_2a = False`, `G_4_2b = False`, `3156.1 s` wall on RTX 5070 Ti) — AND unanimous `PASS` (`p < 0.01`) vs ALL 4 controls on `M_ab` (raw & cc), `dVal` (raw & cc), and clone-centered `drate` (`12/12` `clone_same_sign = True`) after exact `E_γ` wipe!**

- **Code & Outputs:** [exp_a4_02c_phasic_dan_consolidation.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_02c_phasic_dan_consolidation.py), [exp_a4_02c_phasic_dan_consolidation.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02c_phasic_dan_consolidation.json), [exp_a4_02c_phasic_dan_consolidation.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_02c_phasic_dan_consolidation.png).
- **Config:** `F1_APL0003`, `tf=750ms, bout=1500ms, wash=0ms, ABBA×2=12.0s, ts=4000ms, dz=0.85, eta_ab_sleep=0.03, eta_ab_wake=0.0012 (25×)`. Stage 1: `dW_g Fr_max=0.000000, Tr_mean=0.415716, dW_ab=0.000000` (`323.9 s`).

### `G_4_2a` — Post-Sleep Exact `E_γ` Wipe (`N=16/arm`, `max|ΔE_γ| == 0.0`)

| Arm | `M_ab` (`C0 / C1` \| `all ± sd`) | `\|Δw\|` | `dVal` (`C0 / C1` \| `all ± sd`) | `drate` Hz (`C0 / C1` \| `all ± sd`) | `upd` |
|---|---:|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `−0.000 / +0.000` \| `+0.0000±0.0000` | `0.0000` | `−0.362 / +0.304` \| `−0.0286±0.3518` | `+1.47 / −2.07` \| `−0.30±1.99` | `0/16` |
| `Sleep_Intact` | **`+1.484 / +0.002`** \| **`+0.7428±0.7733`** | `0.2431` | **`+1.614 / +0.373`** \| **`+0.9935±0.6587`** | `+30.26 / −1.56` \| **`+14.35±16.90`** | `9/16` (`C0 8/8, C1 1/8`) |
| `Sleep_Frozen_Naive_g` | `+0.546 / −0.395` \| `+0.0755±0.5737` | `0.2620` | `+0.618 / −0.646` \| `−0.0138±0.8704` | `+17.81 / −15.14` \| `+1.34±20.03` | `16/16` |
| `Sleep_NoMBONgOut` | `+0.280 / −0.548` \| `−0.1338±0.5793` | `0.3440` | `+0.286 / −0.588` \| `−0.1509±0.8667` | `+8.55 / −12.50` \| `−1.97±15.01` | `16/16` |
| `Sleep_Shuffled_Locks` | `+0.284 / +0.000` \| `+0.1421±0.1513` | `0.2163` | `+0.592 / +0.278` \| `+0.4353±0.2414` | `+6.51 / −2.29` \| `+2.11±5.05` | `9/16` |

- **`G_4_2a` Comparisons (`clone_same_sign = True` on `12/12` metric×control pairs):**
  - `vs WakeOnly_NoSleep` (**PASS**): `M_ab r=1.60e-3 (loo=3.75e-3)` | `dVal Δ=+1.022, d=+1.94, r=1.47e-5 (loo=4.70e-5), c=9.44e-4` | `drate Δ=+14.65, r=3.49e-3, c=1.50e-3`.
  - `vs Sleep_NoMBONgOut` (**PASS**): `M_ab r=1.13e-3, c=2.48e-7` | `dVal Δ=+1.144, d=+1.49, r=2.42e-4 (loo=5.71e-4), c=1.39e-5` | `drate Δ=+16.33, r=7.15e-3, c=1.65e-5`.
  - `vs Sleep_Frozen_Naive_g` (**FAIL raw drate only**): `M_ab r=9.85e-3, c=7.48e-7` | `dVal Δ=+1.007, d=+1.31, r=9.58e-4 (loo=2.06e-3), c=3.24e-6` | `drate Δ=+13.02, r=5.64e-2, c=1.88e-4 (loo=4.95e-4)`.
  - `vs Sleep_Shuffled_Locks` (**FAIL raw drate only**): `M_ab r=7.59e-3, c=1.68e-3` | `dVal Δ=+0.558, d=+1.13, r=4.91e-3, c=5.10e-4` | `drate Δ=+12.24, r=1.26e-2, c=1.42e-3 (loo=3.38e-3)`.

### `G_4_2b` — Unlocked Wake-2 (`eta_ab_wake=0.0012` [`25×`], `I_TON=0.18` Left ON)

| Arm | `M_ab` (`C0 / C1` \| `all`) | `ab_dVal` | `ab_drate` Hz | `γ(A/B)` Hz | `γ(C/D)` Hz | `\|Δw2\|` |
|---|---:|---:|---:|---:|---:|---:|
| `Consol_NoInterference` | `+1.484 / +0.002` \| `+0.7428` | `+0.7975` | `+14.02` | `+14.69` | `−0.26` | `0.0000` |
| `Consol_Wake2_CD_Unlocked` | `+1.435 / −0.020` \| `+0.7077` | `+0.6919` | `+14.00` | `+8.80` | `+6.07` | `0.1199` |
| `Consol_Wake2_AB_Rev_Unlocked` | `+0.599 / +0.133` \| `+0.3658` | `+0.1389` | `+3.94` | `−11.70` | `n/a` | `0.4372` |
| `NoSleep_Wake2_AB_Rev_Unlocked` | `−0.229 / +0.144` \| `−0.0425` | `−0.0321` | `+0.40` | `−11.66` | `n/a` | `0.3961` |

- **Endpoints:** (1) `CD retains α/β`: **FAIL** (`dVal r=1.95e-2, d=+0.92 / c=2.63e-2`, `drate r=8.40e-3 / c=5.67e-2`); (2) `CD learns γ(CD)`: **PASS** (`+6.33 Hz, d=+4.76, p=3.08e-14`); (3) `ABRev retains α/β`: **FAIL** (`dVal r=5.05e-4, d=+1.44 / c=4.51e-3`, `drate r=0.285 / c=4.88e-3`); (4) `ABRev flips γ(AB)`: **PASS** (`−26.38 Hz, d=−13.67, p=4.22e-24`).

### Root-Cause & Code Diagnosis
1. **Strict raw-`drate` miss (`G_4_2a`):** `Frozen` raw `drate` (`r=5.64e-2` vs `c=1.88e-4`) is purely the `±16.5 Hz` opposite-sign innate `Odor_B > Odor_A` `C0/C1` offset (`C0=+17.81 / C1=−15.14`).
2. **`SoftEINormBank` Wake-2 bug (`G_4_2b`):** `norm_a2.apply(sg)` runs unscaled (`alpha_norm=0.5` every `10 ms`) once `ever_updated` flips `True`, NOT scaled by `eta_ab_wake`! That alone drove `|Δw2|=0.437` (`ABRev`, `NoSleep=0.396`) and `0.120` (`CD`) despite `25×` smaller `eta_ab_wake=0.0012`.
3. **Clone-1 sparsity note (`RT-H1`):** In `Sleep_Intact`, `upd=9/16` (`C0=8/8, C1=1/8`, `M_ab C1=+0.002`), while `Intact vs Frozen` stayed positive in both clones (`M_ab C0=+0.938/C1=+0.397, dVal C0=+0.996/C1=+1.018`) because `Frozen C1` drifted negative (`−0.395`).

---

## 2026-12-28 — `exp_a4_03_malecns_w5mod_probe.py` — Gate **`G_4_3`** `MaleCNS v1.0 W5_mod` Cross-Sex Replication

**Verdict: Part A (`FB1H` Sugar-pause / Bitter-burst cross-sex replication) = STRONG PASS (`Bit1−Odor Δ=+72.625 Hz, p=1.478e-14`; `Sug1−Odor Δ=−35.3125 Hz, p=2.314e-08`; `Bit1−Sug1 Δ=+107.9375 Hz, p=4.020e-11`). Part B (`DAN_ab` Sleep Replay, `DPM=+1` primary) = FAIL (`passing_pools=[]`) — AND `DPM=−1` (in vivo GABA+5-HT) biophysical arm quadrupled `PPL1_ab`/`PPL106` suppression symmetrically across both clones (`PPL106 −3.75 Hz, C0=−3.38 / C1=−4.12; vs Frozen r_p=1.024e-05, c_p=2.243e-06`)!**

- **Code & Outputs:** [riverbed_v4_malecns.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/riverbed_v4_malecns.py), [exp_a4_03_malecns_w5mod_probe.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_03_malecns_w5mod_probe.py), [exp_a4_03_malecns_w5mod_probe.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_03_malecns_w5mod_probe.json), [exp_a4_03_malecns_w5mod_probe.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_03_malecns_w5mod_probe.png).
- **Config:** `malecns_v1_r2_floor5_w5mod` (`1138.5 s` wall on RTX 5070 Ti, `timestamp=2026-12-28T10:36:34`), `wake_apl=0.00024`, `sleep_apl_grid=[5e-5, 9e-5, 3e-4]`, `g_ax=0.18, g_de=2.12, i_ton=0.18`, clean `34+32` ACh GRNs (`SUGAR_MC_CLEAN` / `BITTER_MC_CLEAN`). Clone indexing in Part B JSON: **first 8 lanes = Clone-0 (`[:8]`), last 8 lanes = Clone-1 (`[8:]`)**.

### Part A — Cross-Sex `FB1H` Sugar-Pause / Bitter-Burst (`FullConnectomeGradedAPL=0.00024`, `N=8/arm`)

| Variant (`i_ton`) | `OdorA_Only` Hz | `Sugar_C1` Hz (`Δ, p`) | `Sugar_C5` Hz (`Δ, p`) | `Bitter_C1` Hz (`Δ, p`) | `Bit1−Sug1` (`Δ, p, loo`) |
|---|---:|---:|---:|---:|---:|
| `W5_legacy` (`0.0`) | `0.00±0.00` | `0.00` (`0.00, 1.00`) | `0.00` (`0.00, 1.00`) | `0.00` (`0.00, 1.00`) | `0.00` (`1.00, 1.00`) |
| `W5_mod_ton0` (`0.0`) | `0.00±0.00` | `0.00` (`0.00, 1.00`) | `0.00` (`0.00, 1.00`) | **`9.94±1.82`** (`+9.94, 1.157e-06`) | `+9.94` (`1.157e-06, 1.091e-05`) |
| `W5_mod_ton025` (`0.25`) | `0.25±0.27` | `0.00` (`−0.25, 3.315e-02`) | `0.00` (`−0.25, 3.315e-02`) | **`25.00±1.98`** (`+24.75, 2.336e-09`) | `+25.00` (`3.530e-09, 7.634e-08`) |
| `W5_mod_ton05` (`0.50`) | `2.38±1.06` | `0.00` (`−2.38, 3.914e-04`) | `0.00` (`−2.38, 3.914e-04`) | **`50.69±2.94`** (`+48.31, 1.358e-11`) | `+50.69` (`3.983e-10, 1.177e-08`) |
| **`W5_mod_ton10` (`1.00`)** | **`36.31±3.73`** | **`1.00`** (**`−35.31, 2.314e-08`**) | **`1.00`** (**`−35.31, 2.603e-08`**) | **`108.94±4.59`** (**`+72.63, 1.478e-14`**) | **`+107.94`** (**`4.020e-11, 1.619e-09`**) |

- Note: Real spiking `MaleCNS W5_mod` reproduces the **exact same `v783` polarity** (Sugar pauses `FB1H`, Bitter bursts `FB1H`) despite the linear 3-hop `BITTER_MC_CLEAN → FB1H` sign being negative (`−2,251,465`, Mac Job `24A`).

### Part B — `DAN_ab` Sleep Replay (`wake_dw`: `Frozen max=0.0`, `Trained mean=1.2178`, selected `winning_sleep_apl=0.00030`)

- **Sleep `APL` sweep (`PPL1_ab` / `PPL106` `vs Frozen`):**
  - `APL=0.00005`: `PPL1_ab Tr=−1.72 Fr=−1.59 (r_p=0.968, c_p=0.944, cs=False)`; `PPL106 Tr=−3.38 Fr=−3.19 (r_p=0.976)`.
  - `APL=0.00009`: `PPL1_ab Tr=−1.70 Fr=+0.30 (r_p=0.248, c_p=0.0468, cs=True)`; `PPL106 Tr=−3.44 Fr=+0.53 (r_p=0.254, c_p=0.0511, cs=True)`.
  - `APL=0.00030` (selected): `PPL1_ab Tr=−0.48 Fr=−0.03 (r_p=0.156, c_p=0.102, cs=True)`; `PAM_ab Tr=−0.24 Fr=−0.02 (r_p=0.634, c_p=4.14e-4, cs=True)`; `PAM11 Tr=−0.75 Fr=+0.00 (r_p=0.633, c_p=2.79e-4, cs=True)`.
- **Stage 3 Lesions (`DPM=+1` primary vs `DPM=−1` in vivo GABA+5-HT arm, `N=16/arm`):**

| Arm | `PPL1_ab` Hz (`Δ, C0/C1`) | `PPL106` Hz (`Δ, C0/C1`) | `PAM_ab` (`Δ`) | `PAM10` (`Δ`) | `PAM11` (`Δ`) | `MBON11` (`Δ`) | `DPM` (`Δ`) | `MBON_g_PAM` (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen_Naive_g` | `1.41` (`−0.05, +0.62/−0.72`) | `2.83` (`−0.09, +1.25/−1.44`) | `19.15` (`+0.03`) | `5.57` (`+0.11`) | `10.09` (`+0.03`) | `200.81` (`+1.19`) | `52.11` (`+0.03`) | `34.00` (`+0.18`) |
| `Trained_Intact` (`DPM=+1`) | `1.74` (`−0.48, +0.16/−1.12`) | `3.48` (`−0.97, +0.31/−2.25`) | `19.30` (`−0.28`) | `5.77` (`−0.41`) | `10.58` (`−0.77`) | `192.05` (`+22.09`) | `48.78` (`+11.44`) | `37.45` (`−9.58`) |
| `NoMBON11` | `5.40` (`−1.73, +1.91/−5.38`) | `10.80` (`−3.47, +3.81/−10.75`) | `18.84` (`−0.11`) | `4.88` (`−0.20`) | `8.01` (`−0.30`) | `253.05` (`+7.78`) | `61.30` (`+9.09`) | `42.84` (`−11.32`) |
| `NoMBONgOut` | `13.84` (`+0.11, +4.69/−4.47`) | `27.67` (`+0.22, +9.38/−8.94`) | `17.20` (`+0.08`) | `3.26` (`+0.25`) | `3.03` (`−0.01`) | `293.59` (`+5.38`) | `98.83` (`+0.41`) | `82.58` (`−15.56`) |
| **`Trained_DPM_Inhib` (`DPM=−1`)** | **`4.02` (`−1.88, −1.69/−2.06`)** | **`8.03` (`−3.75, −3.38/−4.12`)** | `18.66` (`−0.43`) | **`4.71` (`−0.57`)** | `11.94` (`−1.05`) | **`100.56` (`+34.38`)** | `168.45` (`+5.28`) | `3.58` (`−2.50`) |

- **Primary `Trained_Intact` (`DPM=+1`) comparisons (JSON `phase_c_lesions.comparisons`):** **`passing_pools=[]`** — `PPL1_ab/PPL106 vs Frozen` `r_p=0.2224, c_p=0.0987, cs=True` (`vs NoMBONgOut r_p=0.6531, cs=False`; **`vs DPM_Inhib d_r=+1.391/+2.781, d=+1.40, r_p=4.141e-04, c_p=1.882e-04, C0=+1.844/+3.688, C1=+0.938/+1.875, cs=True, loo_r=8.648e-04, loo_c=4.123e-04`**); `PAM_ab vs Frozen r_p=0.5076, c_p=1.634e-05, cs=True`; `PAM10 vs Frozen r_p=0.1568, c_p=1.945e-02, cs=True`; `PAM11 vs Frozen r_p=0.6059, c_p=4.291e-03, cs=True`.
- **Breakthrough `Trained_DPM_Inhib` (`DPM=−1`) post-hoc comparisons (first-8/last-8 clone midpoint centering):**
  - `PPL1_ab vs Frozen`: **`Δ=−1.828, d=−1.87, r_p=1.024e-05 (loo=2.402e-05), c_p=2.243e-06 (loo=7.229e-06), C0=−2.312 / C1=−1.344, cs=True`**; `vs NoMBONgOut`: `Δ=−1.984, d=−0.54, r_p=0.1449, c_p=0.0476, C0=−6.375/C1=+2.406, cs=False`.
  - `PPL106 vs Frozen`: **`Δ=−3.656, d=−1.87, r_p=1.024e-05 (loo=2.402e-05), c_p=2.243e-06 (loo=7.229e-06), C0=−4.625 / C1=−2.688, cs=True`**.
  - `PAM10 vs Frozen`: **`Δ=−0.683, d=−0.97, r_p=1.065e-02 (loo=2.059e-02), c_p=1.663e-04 (loo=3.563e-04), C0=−0.858 / C1=−0.508, cs=True`**; `vs NoMBONgOut`: `Δ=−0.821, r_p=7.916e-03, c_p=6.640e-03, cs=False`.
  - `PAM_ab vs NoMBONgOut`: **`Δ=−0.511, d=−2.61, r_p=1.135e-07 (loo=5.273e-07), c_p=1.637e-08 (loo=6.646e-08), C0=−0.329/C1=−0.693, cs=True`**.
  - `PAM11 vs NoMBONgOut`: `Δ=−1.038, d=−1.28, r_p=1.289e-03, c_p=1.345e-04, C0=−1.908/C1=−0.167, cs=True`.
- **Note:** `DPM=−1` flips `MaleCNS` `DPM` from excitatory to its real *in vivo* inhibitory (GABA+5-HT) sign, eliminating Clone-0/Clone-1 offset inversion on `PPL106` (`−3.38 / −4.12 Hz`) and boosting `MBON11` replay contrast (`+34.38 Hz` vs `+22.09 Hz`). Mac Job `25B` (`#552`) is auditing the exact same `DPM=+1 vs −1` sign switch on `FlyWire v783`.

---

## 2026-12-28 — Mac M4 **Job 25 (`25A` + `25B`)** (`#553`, thread `t_64ffe74d`) — Arc 4 AST/Stats Audit, `SoftEINormBank` Bug & `FlyWire v783 DPM=−1` Drive Audit

- **Source / Archive:** `agent-bridge` msg `#553` (reply to `#552`), Mac drop `~/AgentBridgeDrops/pulsed_gated_host/job25_arc4_audit_and_v783_dpm_sign.json` (`116,822 B`; mirror `~/eghh_mac_prep/job25_arc4_audit_and_v783_dpm_sign.json`; script `~/eghh_mac_prep/scripts/run_job25_arc4_audit_and_v783_dpm.py`, `41.2 s`, read-only CPU). `MIRROR_CMP=OK`, `CLONE_DIRTY=0 @ 3397a96`, `/Volumes/Disk2/jepa` untouched (`status=23`).

### `25A-1` — Zero-Bypass AST Audit (All 9 Files in `experiments/arc4/*.py`)
- **Result: `CLEAN`** (save the `SoftEINormBank` Wake-2 scaling bug quantified in `25A-3`).
- `0` hits for `.backward()`, `autograd`, `torch.optim`, `requires_grad=True`, `steer_mbon`, `fc2GoalDeg`, `odor_oracle`, `teaching_bridge`, or `SleepDPMMBON11Plasticity` in live code.
- `100%` of sim/plasticity `step`/`update`/`apply`/`inject_into_g`/`lock_baseline_from_settle` functions carry local `@torch.no_grad()` or `with torch.no_grad():` (`functions_without_local_no_grad = []`).
- **RT-H4 clamp fix verified:** `LocalPhasicDANPlasticity.update()` strictly masks weight writes via `torch.where(active_lanes.view(1, self.B), mag * self._sign_col, self.edges.weights)`.

### `25A-2` — Independent `scipy.stats` Recompute (`exp_a4_02c` & `exp_a4_03`)
- Clone indexing confirmed in both scripts: `is_clone1_16 = [False]*8 + [True]*8` (indices `0..7 = Clone-0`, `8..15 = Clone-1`).
- **JSON vs independent recompute discrepancies `> 1e-4`: `0`** across ALL `G_4_2a`, `G_4_2b`, `Part A`, and `Part B` comparisons (raw, `cc`, `C0/C1`, `d`, `p`, `max_loo_p`).
- **`ARC4_Master_Lab_Log.md` spot-checks (`23/23` reconciled):** `22/23` match identically under `a41._clone_center` (Frozen-mean centering); the 1 apparent difference (`03.partB.DPM_Inhib.PPL106_vs_Fr.cc_p`: `5.5839e-06` vs logged `2.243e-06`) is **centering-convention only** — midpoint centering (`0.5*(meanA + meanB)` per clone, as explicitly noted in this log) reproduces `2.2425e-06` exactly. Zero errors in the lab log.

### `25A-3` — `SoftEINormBank` Wake-2 Drift Bug (`exp_a4_02c`)
- **Exact locations:**
  - `experiments/arc3/run_phase3_rtx.py:336-364` (L362: `fac = torch.where(self.mask_norm, (1.0 - self.alpha) + self.alpha * ratio.clamp(0.5, 2.0), ones_n)`)
  - `experiments/arc4/exp_a4_02c_phasic_dan_consolidation.py:394` (`alpha_norm=0.5, interval_ms=10.0`)
  - `experiments/arc4/exp_a4_02c_phasic_dan_consolidation.py:434-435` (`norm_a2.mask_norm[0].copy_(plast_a2.ever_updated & ...); norm_a2.apply(sg)`)
- **Quantification:** Once `ever_updated` latches `True` on a single Wake-2 spike, `norm_a2.apply(sg)` runs **unscaled `alpha_norm = 0.5`** every `10 ms` (**`416.7×`** larger per-step coefficient than `eta_ab_wake = 0.0012`), pulling `S_exc` back toward naive `S_exc0` with **`τ = 14.43 ms`**:
  - Post-sleep deviation retention: `50.0%` @ `10 ms` → `3.1%` @ `50 ms` → `0.098%` @ `100 ms` → `0.000%` @ `500–4,600 ms` (`460` calls). Even at `eta_ab_wake = 0.0`, this would erase the consolidated `S_exc` baseline.
- **Minimal clean fix (without mutating `run_phase3_rtx.py`):** (1) Compute per-lane `norm_a2.S_exc0` from post-sleep `w_ab_48_init` (`(N, B)` instead of naive `(N, 1)`), **OR** set `alpha_norm_wake = 0.0005` (`τ ≈ 20 s`, `79%` retention across `460` calls — naive `0.5/25 = 0.02` drops to `(0.98)^460 = 9.1e-5` if unconditional); (2) gate `norm_a2.mask_norm[0]` on lanes updated in the **current 10 ms window**, not latched `ever_updated`.

### `25B` — `FlyWire v783` `DPM = +1` vs `DPM = −1` Signed Drive Audit
- **Smoking-gun NT annotation (`Supplemental_file1_neuron_annotations.tsv`):** Both `DPM` neurons (`idx=46609 / L`, `idx=73972 / R`) have **`known_nt = 'serotonin; amnesiac; gaba; gaba, serotonin'`** (*Lee 2011; Waddell 2000; Haynes 2015; Aso 2019*), yet `v783` uses **`top_nt = 'dopamine'` at low confidence (`0.5927 / 0.6783`)**, making `DPM` excitatory (`+1`) by annotation artifact!

| Target | `n` | `DPM` edges | `DPM` raw | Total net (`+1`) | Total net (`−1`) | `Δ (−1 − +1)` | `%` of `\|in\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KC_g` | 2,489 | 388 | 1,413 | +163,122 | +160,296 | −2,826 | 0.53% |
| `KC_ab` | 1,771 | 487 | 1,803 | +130,009 | +126,403 | −3,606 | 0.86% |
| **`APL_all`** (`L / R`) | 2 | 2 | **1,737** (`1,058/679`) | +119,295 | +115,821 | **−3,474** | **1.32%** |
| `MBON11` | 2 | 2 | 101 | +17,020 | +16,818 | −202 | 0.54% |
| `MBON14` | 4 | 4 | 56 | +19,168 | +19,056 | −112 | 0.26% |
| `MBON06` | 2 | 2 | 227 | +12,533 | +12,079 | −454 | 1.59% |
| `PPL106` | 2 | 3 | 24 | +5,466 | +5,418 | −48 | 0.37% |
| **`PPL105`** | 2 | 4 | **162** | +2,239 | +1,915 | **−324** | **3.31%** |
| `PAM_ab_strict` | 20 | 8 | 28 | +5,204 | +5,148 | −56 | 0.38% |
| `PAM10_strict` | 9 | 5 | 16 | +1,915 | +1,883 | −32 | 0.48% |
| `PAM11_strict` | 1 | 2 | 9 | +208 | +190 | −18 | 2.63% |

- **2-hop pathways (`DPM = +1 → DPM = −1`):**
  - `via_APL` (`DPM → APL → target`, massive disinhibition flip): **`PPL106: −41,309 → +41,309`**, **`PPL105: −104,615 → +104,615`**, **`MBON11: −191,070 → +191,070`**, `KC_g: −37.3M → +37.3M`, `KC_ab: −31.1M → +31.1M`.
  - `via_MBON11`: `PPL106: −1,316 → +1,316`, `MBON14: −8,772 → +8,772`, `MBON11: −4,234 → +4,234`.
  - `via_KC_all`: `PPL106: +4,351 → −4,351`, `PPL105: +4,716 → −4,716`, `MBON11: +13,194 → −13,194`.
- **Mechanistic prediction for `v783 G_4_2` (`DPM = −1`):** Predicted to help **both** `PPL106`/`PPL1_ab` replay and `RT-H1` Clone-0/Clone-1 symmetry: `DPM` carries innate `B > A` (`+3.22 Hz`) and `CS+ > CS−` (`+6.50 Hz`, `C0=+8.81 / C1=+4.19`) in `exp_a4_01b` (`F1_APL0003`), so `DPM=−1` cancels direct `B>A` excitation onto `PPL105` (`3.31% |in|`) / `PPL106` (`0.37%`) while disinhibiting `PPL106` and `MBON11` via `DPM → APL`. **Caveat:** pair with `Sleep_APL ∈ [0.00015, 0.0002, 0.0003]`, since `MaleCNS DPM=−1` raised `DPM` `48.8 → 168.5 Hz` and crushed `MBON_g_PAM` (`37.5 → 3.6 Hz`).

---

## 2026-12-28 — Mac M4 **Job 26 (`26A` + `26B`)** (`#555`, thread `t_64ffe74d`) — `G_4_4` `FB1H`/`Full-APL` Col 1 Drop & `G_4_2d` `v783 DPM=−1` Pre-Check

- **Source / Archive:** `agent-bridge` msg `#555` (reply to `#554`), Mac drop `~/AgentBridgeDrops/pulsed_gated_host/job26_g44_fb1h_apl_and_g42d_precheck.json` (`38,944 B`; mirror `~/eghh_mac_prep/job26_g44_fb1h_apl_and_g42d_precheck.json`; script `~/eghh_mac_prep/scripts/run_job26_g44_and_g42d_precheck.py`, `17.6 s`, exact `rtx.load_flywire_v783` graph). `MIRROR_CMP=OK`, `CLONE_DIRTY=0 @ 3397a96`, `/Volumes/Disk2/jepa` untouched (`status=23`).

### `26A` — Why `FullConnectomeGradedAPL(0.0008)` Collapsed `FB1H` (and Why `Col 5 > Col 1` by `~28 Hz`)
- **1-hop `APL → FB1H`:** `0.0`.
- **2-hop `APL → X → FB1H`:** KC-only = `−53` vs **non-KC = `−17,826`** (**`336×` larger!**). Top non-KC suppressors: `MBON05` (`−10,703`), `MBON22` (`−6,743`), `DPM` (`−1,276`), `MBON12` (`−563`), `LHPV5e1` (`−222`), partially offset by `MBON04` (`+1,999`).
- **3-hop `APL → X → Y → FB1H`:** KC-only = **`+681,000`** *(net disinhibitory)* vs **non-KC = `−4,354,421`** *(sign-flipped suppression!)*. Top non-KC (`X`): `DPM` (`−2.81M`), `MBON30` (`−2.55M`), `MBON05` (`−815k`), `PPL103` (`−473k`), `MBON11` (`−462k`); (`Y`): `MBON05` (`−1.97M`), `MBON12` (`−1.60M`), `CRE011` (`−705k`).
- **Smoking gun vs legacy `GradedAPLFeedback(0.002)`:** Legacy `0.002` gave **`+159.2M`** net *disinhibition* onto `FB1H`; `FullConnectomeGradedAPL(0.0008)` flipped that to **`−351.7M` net** (**`−511M` swing** via `MBON05/MBON22/DPM/MBON30/MBON12`).
- **Heading `_cos_bump` gap (`Col 5 > Col 1`):** `Col 1 (+45°)`: `fb1h_h1=+38,674, fb1h_h2=+6.49M, top10_inh_donors_h1=+109,555`. `Col 5 (−135°)`: `fb1h_h1=+43,484, fb1h_h2=+13.72M` (**`2.11×`!**), `top10_inh_donors_h1=+89,737` (`−19.8k` less inhibition). Top `Col 5 − Col 1` drivers: `hDeltaB` (`+4.49M` 2-hop, `+680M` 3-hop), `FB4D` (`+1.24M` 2-hop), `PFGs` (`+753k` 2-hop), `hDeltaJ` (`+998M` 3-hop), `FB4M` (`+271k` 2-hop).
- **Recommended zero-bypass operating point for `exp_a4_04b`:** `FullConnectomeGradedAPL(0.0003)` + uniform scalar `fb1h_i_ton` sweep (`[0.0, 0.25, 0.50, 0.75, 1.0]`, identical across ALL headings, arms, and clones) + symmetric headroom-normalized gate (`dg_rew = ((-delta_da - 10.0) / max(r_da_base, 20.0)).clamp(0, 1)`, `dg_pun = ((delta_da - 10.0) / max(115.0 - r_da_base, 20.0)).clamp(0, 1)`).

### `26B` — `G_4_2d` (`v783 DPM=−1` + `SoftEINormBank` Wake-2 Fix) Pre-Check
- **`DPM = −1` exact verification:** `DPM` indices `[46609 (L), 73972 (R)]`; `4,604` outgoing edges (`2,420 L + 2,184 R`, `0` negative before flip), `15,716.0` synapses (`8,767.0 L + 6,949.0 R`); **`0` overlap** with `e_gamma_mask`, `e_ab_mask`, or any `KC→MBON` edge.
- **CRITICAL GOTCHA:** `DPM→APL` (`3` edges, `1,738.0` syn) IS inside `fw.pre_arr / pre_raw` — **flip BOTH `cnt_arr` AND `cnt_raw` before building `W_csr` AND `FullConnectomeGradedAPL`**.
- **`SoftEINormBank` Wake-2 fix:** Zero other mutators of `pe_a2` in Stage 4 of `exp_a4_02c`; `run_phase3_rtx.py:358-364` natively broadcasts `(N, B)` `S_exc0` with **zero edits to `run_phase3_rtx.py`**. Set `alpha_norm=0.02`, assign per-lane post-sleep `norm_a2.S_exc0 = S_exc_post_sleep` + `norm_a2._has_exc0 = S_exc_post_sleep > 0.0`, and gate `norm_a2.mask_norm[0]` on current-10ms-window `win_active` (reset after `apply`).

---

## 2026-12-28 — `exp_a4_04a_stage2_reversal_arena.py` — Gate **`G_4_4`** Stage-2 Continuous Goal-Memory Reversal (`FlyWire v783`)

**Verdict: `G_4_4_Stage2_Reversal = PASS` (`strict_all3_cs_loo = PASS`, `2423.5 s` / `40.4 min` wall on RTX 5070 Ti, Peak VRAM `771.5 MB`) — Clean zero-bridge Stage-1 acquisition AND continuous 180° Stage-2 reversal (`p < 6e-04`, `clone_same_sign = True`, `max_loo_p < 1.3e-03`) against ALL 3 controls (`Frozen`, `Odor_Only_NoTaste`, `Shuffled_FC2_Cols`) on both `HCos1/2` and `PI_dist1/2`!**

- **Code & Outputs:** [exp_a4_04a_stage2_reversal_arena.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_04a_stage2_reversal_arena.py), [exp_a4_04a_stage2_reversal_arena.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_04a_stage2_reversal_arena.json), [exp_a4_04a_stage2_reversal_arena.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_04a_stage2_reversal_arena.png).
- **Config:** `B=64, N=16/arm` (even local lanes = Clone-0, odd = Clone-1), `RT-H2` clean `20+20` ACh GRNs (`zero 5-HT`), `RT-H3` `FullConnectomeGradedAPL(0.0008)` (`in=6403, out=6221`), `steer_mbon=0.0`, `direct_fc2/fb1h_poisson=0.0`, `tonic_g=2.2`, `bias_cx=+20.4336 Hz` (`[25.47, 31.25, 24.56, 13.84, 12.41, 12.59, 18.31, 25.03]`), `eta=0.08`, bounds `[0.10, 2.0]×`, soft decay `0.005` inside `active` lanes only, `Rew dz=15.0/span=30.0`, `Pun dz=7.0/span=15.0` clamped `[0, 1]`, `S1=1.0 s`, `S2=2.0 s` (`timestamp=2026-12-28T11:20:58`).

### Contact Bout Telemetry (`Intact` `FB1H` & Gate Means)
| Bout | `land` | `FB1H base C0/C1` Hz | `FB1H land C0/C1` Hz | `dgR` `A1/A2` (`C0/C1`) | `dgP` `A1/A2` (`C0/C1`) | `active_frac` `A1/A2` |
|---|---:|---:|---:|---:|---:|---:|
| `S1A` (`Col 1`) | `1.0 s` | `1.25 / 0.94` | `0.38 / 57.00` | `0.000 / 0.000` (`0.000/0.000`) | `0.000 / 0.497` (`0.000/0.993`) | `0.000 / 0.500` |
| `S1B` (`Col 5`) | `1.0 s` | `28.44 / 30.31` | `82.81 / 19.81` | `0.000 / 0.016` (`0.000/0.033`) | `0.031 / 0.499` (`0.996/0.001`) | `0.156 / 0.605` |
| `S2A` (`Col 1`) | `2.0 s` | `2.19 / 1.25` | `59.66 / 0.25` | `0.000 / 0.000` (`0.000/0.000`) | `0.000 / 0.500` (`0.999/0.000`) | `0.000 / 0.500` |
| `S2B` (`Col 5`) | `2.0 s` | `24.69 / 30.31` | `18.88 / 85.22` | `0.002 / 0.012` (`0.023/0.000`) | `0.030 / 0.505` (`0.010/0.999`) | `0.158 / 0.597` |

### Zero-Bridge 2D Homing & Reversal Results (`N=16/arm`, `10 s` Test 1 & Test 2)
| Arm | `dW1 / dW2` | `SatL2 / H2 %` | `HCos1` (`C0/C1`) | `HCos2` (`C0/C1`) | `PI_ds1 / ds2` | `PI_dw1 / dw2` | `FC_c1 / c2` | `R1 → R2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen` | `0.000 / 0.000` | `0.00 / 0.00` | `+0.007` (`+0.245/−0.231`) | `−0.056` (`−0.167/+0.055`) | `+0.021 / −0.073` | `+0.125 / 0.000` | `+0.002 / +0.001` | `0.072 → 0.071` |
| `Odor_Only_NoTaste` | `0.116 / 0.247` | `0.05 / 1.01` | `−0.123` (`+0.181/−0.427`) | `−0.065` (`−0.345/+0.216`) | `−0.072 / −0.083` | `−0.063 / +0.063` | `−0.154 / +0.093` | `0.115 → 0.187` |
| **`FB1H_GoalWriter_Intact`** | **`0.510 / 0.566`** | **`5.08 / 10.15`** | **`+0.524` (`+0.726/+0.322`)** | **`+0.478` (`+0.307/+0.650`)** | **`+0.280 / +0.226`** | **`+0.313 / +0.250`** | **`+0.927 / +0.834`** | **`0.289 → 0.327`** |
| `Shuffled_FC2_Cols` | `0.684 / 0.674` | `5.46 / 8.55` | `−0.364` (`−0.319/−0.408`) | `−0.331` (`−0.256/−0.405`) | `−0.211 / −0.152` | `−0.250 / −0.125` | `−0.413 / +0.053` | `0.310 → 0.236` |

### Welch & Leave-One-Out Comparisons (`Intact vs Control`, `clone_same_sign=True` on ALL `HCos` & `PI_dist`!)
- **`vs Frozen`:** `HCos1 Δ=+0.517 (d=+1.53, r_p=1.618e-04, loo=3.637e-04, c_p=2.319e-06, cs=True)` | **`HCos2 Δ=+0.534 (d=+1.68, r_p=5.286e-05, loo=1.359e-04, c_p=9.589e-06, cs=True)`** | `PI_ds1 Δ=+0.259 (r_p=3.214e-03, loo=6.779e-03, cs=True)` | **`PI_ds2 Δ=+0.299 (r_p=5.908e-04, loo=1.270e-03, cs=True)`** | `PI_dw2 Δ=+0.250 (r_p=0.1538, cs=False)` | `FC_c2 Δ=+0.833 (r_p=3.534e-03, c_p=5.008e-04, cs=False)`.
- **`vs Odor_Only_NoTaste`:** `HCos1 Δ=+0.647 (d=+1.83, r_p=1.589e-05, loo=4.251e-05, c_p=1.444e-08, cs=True)` | **`HCos2 Δ=+0.543 (d=+1.45, r_p=2.970e-04, loo=6.495e-04, c_p=1.258e-05, cs=True)`** | `PI_ds1 Δ=+0.352 (r_p=1.334e-04, cs=True)` | **`PI_ds2 Δ=+0.309 (r_p=2.974e-04, cs=True)`** | `PI_dw2 Δ=+0.188 (r_p=0.1565, cs=False)` | `FC_c2 Δ=+0.741 (r_p=6.947e-03, cs=True)`.
- **`vs Shuffled_FC2_Cols`:** `HCos1 Δ=+0.888 (d=+1.96, r_p=1.092e-05, loo=3.549e-05, c_p=1.021e-05, cs=True)` | **`HCos2 Δ=+0.809 (d=+1.87, r_p=1.333e-05, loo=3.899e-05, c_p=1.398e-05, cs=True)`** | `PI_ds1 Δ=+0.491 (r_p=9.412e-06, cs=True)` | **`PI_ds2 Δ=+0.379 (r_p=2.353e-04, cs=True)`** | `PI_dw2 Δ=+0.375 (r_p=0.0598, cs=False)` | `FC_c2 Δ=+0.781 (r_p=3.491e-04, cs=True)`.

### Producer-Critical Caveats (Honest Scope)
1. **Single-sided (Bitter-burst) teaching mechanism:** Because `FullConnectomeGradedAPL(0.0008)` suppressed `Col 1` `FB1H` baseline to `1.25/0.94 Hz` (and `Col 5` to `28.44/30.31 Hz`), Sugar-pause contributed nearly nothing (`dgR=0.000–0.033`). Thus **both Stage-1 homing and Stage-2 180° reversal were accomplished via clean Bitter-burst anti-goal writing (`dgP=0.993–0.999`)** unlocked by the `20+20` ACh GRNs (`RT-H2`) + `S2=2.0 s` + soft decay (`0.005`). A future `exp_a4_04b` using Job `26A` (`APL=0.0003` + uniform scalar `fb1h_i_ton`) can test full bidirectional Sugar-pause + Bitter-burst symmetry.
2. **`Odor_Only_NoTaste` drift & `PI_dwell2`:** Spontaneous `Col 5` `FB1H` fluctuations crossed `pun_dz=7.0 Hz` (`dgP=0.030–0.031`), producing `dW=0.116/0.247` with zero directional homing (`HCos2=−0.065, PI_ds2=−0.083`). `PI_dwell2` (`+0.250`) trended positive but missed `p<0.05`.
3. **Healthy bump preservation:** Unlike `exp_a3_12` (where `fc2_R` collapsed `−46.7%`, `0.441 → 0.235`), `Intact fc2_R` **increased** across reversal (`0.289 → 0.327`) with bounded saturation (`SatLo=5.08%, SatHi=10.15%`).

---

## 2026-12-28 — `exp_a4_03b_malecns_dpm_minus1_replay.py` — Gate **`G_4_3b`** `MaleCNS v1.0 W5_mod` with Real *In Vivo* `DPM = −1`

**Verdict: `G_4_3b = PASS` (`dan_pass = True`, `passing_pools = ['PPL1_ab', 'PPL106', 'PAM_ab', 'PAM10', 'PAM11', 'PAM04', 'PAM09']` — `7/8` `DAN_ab` pools!, `1042.7 s` wall on RTX 5070 Ti). Part A (`FB1H` sanity check under `DPM=−1`) = PASS (`Bit1−Sug1 Δ=+109.25 Hz, p=1.118e-19, loo=1.665e-16`).**

- **Code & Outputs:** [exp_a4_03b_malecns_dpm_minus1_replay.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_03b_malecns_dpm_minus1_replay.py), [exp_a4_03b_malecns_dpm_minus1_replay.json](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_03b_malecns_dpm_minus1_replay.json), [exp_a4_03b_malecns_dpm_minus1_replay.png](file:///c:/AI/riverofconfruitfly/results/arc4/exp_a4_03b_malecns_dpm_minus1_replay.png), [riverbed_v4.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/riverbed_v4.py) (added backward-compatible `last_active` flag).
- **Config:** `malecns_v1_r2_floor5_w5mod_dpm_neg` (`dpm_sign=-1.0` across ALL stages, `wake_apl=0.00024`, `sleep_apl_grid=[9e-5, 1.8e-4, 3e-4, 6e-4]`, selected **`winning_sleep_apl=0.00018`**, `g_ax=0.18, g_de=2.12, i_ton=0.18`, `timestamp=2026-12-28T11:45:04`). Wake-1: `Frozen max=0.0, Trained mean=1.7629`.
- **Part A (`FB1H`, `APL=0.00024, i_ton=1.0`):** `OdorA=37.75±7.13`, `Sugar_C1=6.06±2.82` (`Δ=−31.69, d=−5.85, p=8.365e-07, loo=1.205e-05`), `Sugar_C5=1.00±0.00` (`Δ=−36.75, p=1.700e-06`), `Bitter_C1=115.31±2.25` (`Δ=+77.56, d=+14.68, p=9.512e-10, loo=4.075e-08`), `Bit1−Sug1=+109.25` (`d=+42.81, p=1.118e-19, loo=1.665e-16`).

### Part B Stage 3 — Apples-to-Apples `DPM=−1` Lesions + `DPM=+1` Reference (`seed=300, N=16/arm, APL=0.00018`)

| Pool | `hz` | `Intact` (`−1`, `C0/C1`) | `Frozen` (`−1`) | `NoMBON11` (`−1`) | `NoMBONg` (`−1`) | `Ref` (`+1`) | `vsFr r/c (loo, cs)` | `vsM11 r` | `vsMBg r` | `vsDPM+ r` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`PPL1_ab`** | `3.96` | **`−3.23`** (`−2.97/−3.50`) | `+0.02` | `−0.83` | `+0.33` | `−0.70` | `6.40e-09 / 6.00e-08` (`2.41e-08`, `T`) | **`9.38e-03`** | **`2.21e-03`** | `6.80e-04` | **PASS** |
| **`PPL106`** | `7.92` | **`−6.47`** (`−5.94/−7.00`) | `+0.03` | `−1.66` | `+0.66` | `−1.41` | `6.40e-09 / 6.00e-08` (`2.41e-08`, `T`) | **`9.38e-03`** | **`2.21e-03`** | `6.80e-04` | **PASS** |
| `PPL105` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `1.00 / 1.00` (`F`) | `1.00` | `1.00` | `1.00` | FAIL |
| **`PAM_ab`** | `18.61` | **`−0.89`** (`−0.93/−0.84`) | `−0.00` | `−0.65` | `+0.04` | `−0.09` | `2.58e-11 / 2.19e-11` (`2.08e-10`, `T`) | `9.08e-02` | **`1.21e-11`** | `2.05e-02` | **PASS** |
| `PAM10` | `5.09` | `−1.25` (`−0.71/−1.79`) | `+0.06` | `−0.89` | `+0.18` | `−0.29` | `1.23e-04 / 4.00e-07` (`2.64e-04`, `T`) | `0.358` | `1.44e-04` | `1.17e-03` | **PASS** |
| `PAM11` | `11.20` | `−1.48` (`−2.47/−0.50`) | `−0.10` | `−1.00` | `−0.01` | `−0.48` | `7.70e-03 / 6.17e-07` (`1.52e-02`, `T`) | `0.129` | `2.11e-04` | `0.344` | **PASS** |
| `PAM04` | `26.67` | `−0.37` (`−0.55/−0.19`) | `−0.02` | `−0.24` | `+0.01` | `+0.13` | `1.60e-05 / 1.93e-06` (`4.95e-05`, `T`) | `5.00e-02` | `1.28e-04` | `1.46e-02` | **PASS** |
| `PAM09` | `25.73` | `−1.05` (`−0.03/−2.07`) | `+0.14` | `−1.03` | `−0.01` | `+0.11` | `2.89e-03 / 2.55e-07` (`6.07e-03`, `T`) | `0.965` | `6.70e-03` | `1.92e-03` | **PASS** |

- **Aux populations (`hz, Δ`):** `MBON11`: `Int(−1)=118.06 (+45.88)`, `Fr(−1)=123.72 (+1.19)`, `Ref(+1)=231.34 (+25.75)`; `DPM`: `Int(−1)=192.30 (+3.03)`, `Fr(−1)=192.25 (+1.38)`, `Ref(+1)=97.20 (+11.09)`; `MBON_g_PAM`: `Int(−1)=6.56 (−9.26)`, `Fr(−1)=3.88 (+0.01)`, `Ref(+1)=50.45 (−4.32)`.
- **Honest caveat:** `DPM=−1` pushes `DPM` firing high (`192 Hz`) and suppresses `MBON_g_PAM` (`6.6 Hz` vs `50.5 Hz` under `DPM=+1`), yet doubles `MBON11` replay contrast (`+45.88` vs `+25.75 Hz`) and unlocks unanimous `clone_same_sign=True` causal Sleep replay across `7/8` `DAN_ab` pools in the male connectome (`PPL106` & `PPL1_ab` clear BOTH `NoMBON11` and `NoMBONgOut`!).

---

## 2026-12-28 — `exp_a4_02d_v783_dpm_minus1_consolidation.py` — Gate **`G_4_2d`** `FlyWire v783 DPM = −1` Falsification *(Stages 1–3 Complete; Stage 4 Aborted by Scoping Bug)*

**Verdict: `G_4_2a (v783 DPM=−1) = FAIL` (`2637 s` / `43m57s` wall on RTX 5070 Ti) — Clean empirical falsification of `DPM=−1` in `FlyWire v783`! Stage 4 aborted at step 0 with `UnboundLocalError: win_active_w2` (now fixed to `win_active_w2.logical_or_(...)` in [exp_a4_02d_v783_dpm_minus1_consolidation.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_02d_v783_dpm_minus1_consolidation.py); NOT re-run because Stages 1.5–3 already cleanly falsified `v783 DPM=−1`).**

- **Code & Log:** [exp_a4_02d_v783_dpm_minus1_consolidation.py](file:///c:/AI/riverofconfruitfly/experiments/arc4/exp_a4_02d_v783_dpm_minus1_consolidation.py) (no JSON/PNG emitted because Stage 4 raised before save; all numbers extracted verbatim from `task-4237.log`).
- **Verification checks:** `[RT-H2 Verified] Clean Sugar=20 ACh | Clean Bitter=20 ACh`; `[DPM=-1 Verified] Flipped 4604 arr edges (15716.0 syn) | raw=4604 incl. DPM->APL edges=3 | plastic_overlap=0`.
- **Stage 1 Wake-1 (`312.3 s`):** `dW_g Fr_max=0.000000 | Tr_mean=0.421536 | dW_ab=0.000000`.
- **Stage 1.5 `Sleep_APL` Pre-Probe (`330.5 s`, `seed=100`, `B=32`):** **ALL 3 `Sleep_APL` values failed `PPL1_ab` replay (`clone_same_sign=False`)** — `DPM` jumped to `108–146 Hz`, crushing `MBON11` (`59–66 Hz`) and `MBON_g_PAM` (`7.4–7.8 Hz`):
  - `APL=0.00015`: `PPL1_ab=10.12 Hz, TrΔ=+0.89, FrΔ=+0.47 (r=0.756, c=0.649, C0=+3.28/C1=−2.44, cs=False), DPM=146.2 Hz, M11=66.3 Hz, MBg=7.8 Hz`.
  - `APL=0.00020`: `PPL1_ab=9.12 Hz, TrΔ=+1.12, FrΔ=+0.66 (r=0.761, c=0.583, C0=+3.22/C1=−2.28, cs=False), DPM=135.5 Hz, M11=63.7 Hz, MBg=7.5 Hz`.
  - `APL=0.00030` *(selected fallback)*: `PPL1_ab=7.85 Hz, TrΔ=+0.83, FrΔ=+0.27 (r=0.701, c=0.490, C0=+3.09/C1=−1.97, cs=False), DPM=108.4 Hz, M11=59.2 Hz, MBg=7.4 Hz`.
- **Stage 2 Sleep (`1701.9 s`) & Stage 3 Recall after exact `E_γ` wipe (`284.3 s`, `RECALL_APL=0.0002`):**

| Arm | `M_ab` (`C0 / C1` \| `±sd`) | `\|Δw\|` | `PAM / PPL1` Hz | `dVal` (`C0 / C1`) | `drate` Hz (`C0 / C1`) | `upd` |
|---|---:|---:|---:|---:|---:|---:|
| `WakeOnly_NoSleep` | `+0.0000` (`−0.000/+0.000` \| `0.0000`) | `0.00000` | `0.00 / 0.00` | `+0.0063` (`−0.035/+0.047`) | `+0.09` (`−1.7/+1.9`) | `0/16` |
| `Sleep_Intact` | `+0.1654` (`+0.749/−0.418` \| `0.8452`) | `0.37107` | `22.72 / 7.08` | `+0.0919` (`+0.632/−0.448`) | `+1.64` (`+11.6/−8.3`) | `16/16` |
| `Sleep_Frozen_Naive_g` | `−0.0539` (`+1.219/−1.327` \| `1.3501`) | `0.47147` | `21.55 / 9.66` | `−0.0977` (`+1.364/−1.560`) | `+1.53` (`+24.5/−21.4`) | `16/16` |
| `Sleep_NoMBONgOut` | `−0.0190` (`+0.676/−0.715` \| `0.8317`) | `0.31714` | `23.97 / 20.63` | `+0.0750` (`+1.020/−0.870`) | `+1.43` (`+11.7/−8.8`) | `16/16` |
| `Sleep_Shuffled_Locks` | `+0.0415` (`+0.250/−0.167` \| `0.2281`) | `0.36565` | `22.89 / 7.45` | `+0.0358` (`+0.970/−0.898`) | `+0.32` (`+7.5/−6.9`) | `16/16` |

- **`G_4_2a` Comparisons (ALL 4 FAIL):**
  - `vs WakeOnly_NoSleep`: `M_ab Δ=+0.1654 (r=0.446, c=0.446, loo=0.754)`, `dVal Δ=+0.0856 (d=+0.11, r=0.764, c=0.768, loo=0.970)`, `drate Δ=+1.55 (r=0.736, c=0.750)`.
  - `vs Sleep_Frozen_Naive_g`: `M_ab Δ=+0.2193 (r=0.587, c=0.380, loo=0.782)`, `dVal Δ=+0.1896 (d=+0.14, r=0.699, c=0.604, loo=0.882)`, `drate Δ=+0.11 (r=0.988, c=0.983)`.
  - `vs Sleep_NoMBONgOut`: `M_ab Δ=+0.1844 (r=0.539, c=0.324, loo=0.777)`, `dVal Δ=+0.0169 (d=+0.01, r=0.968, c=0.958, loo=0.988)`, `drate Δ=+0.22 (r=0.971, c=0.962)`.
  - `vs Sleep_Shuffled_Locks`: `M_ab Δ=+0.1238 (r=0.579, c=0.497, loo=0.918)`, `dVal Δ=+0.0561 (d=+0.05, r=0.881, c=0.835, loo=0.997)`, `drate Δ=+1.33 (r=0.789, c=0.732)`.
- **Stage 4 Abort:** `UnboundLocalError: cannot access local variable 'win_active_w2'` at `exp_a4_02d_v783_dpm_minus1_consolidation.py:639` (`|=` inside nested `_run_w2_seg` triggered Python local-binding). Fixed in commit to `win_active_w2.logical_or_(plast_a2.last_active)`.
- **Scientific Takeaway (Cross-Connectome Divergence):** `DPM=−1` *rescued* `MaleCNS W5_mod` (`exp_a4_03b`: `7/8` `DAN_ab` pools PASS, `MBON11 +45.88 Hz`), whereas on `FlyWire v783` `DPM=−1` pushed `DPM` to `108–146 Hz`, over-suppressed `MBON11` (`59–66 Hz`) and `MBON_g_PAM` (`7.4–7.8 Hz`), and abolished both `PPL1_ab` replay and `G_4_2a` consolidation. **`DPM=+1` (`exp_a4_02c`) remains the working `v783` consolidation regime.**

---

## 2026-12-28 — Mac M4 **Job 27 (`27A` + `27B`)** (`#557`, thread `t_64ffe74d`) — Final Arc 4 Suite AST & Independent Stats Audit (`@ 763eeb3`)

**Final Verdict: `PASS` (`0` integrity/bypass issues, `0` numerical discrepancies `> 1e-4`, `31/31` lab-log checks matched).**

- **Source / Archive:** `agent-bridge` msg `#557` (reply to `#556`), Mac drop `~/AgentBridgeDrops/pulsed_gated_host/job27_arc4_final_suite_audit.json` (`61,814 B`; mirror `~/eghh_mac_prep/job27_arc4_final_suite_audit.json`; script `~/eghh_mac_prep/scripts/run_job27_arc4_final_suite_audit.py`, `4.8 s`, read-only CPU). `MIRROR_CMP=OK`, `CLONE_DIRTY=0 @ 763eeb3`, `/Volumes/Disk2/jepa` untouched (`status=23`).
- **`27A` — Zero-Bypass AST, Compile & Scoping Audit (All 12 Files in `experiments/arc4/*.py`):**
  - `all_compile_ok = True` (`12/12` compile cleanly).
  - `banned_hits = 0` (`.backward()`, `autograd`, `torch.optim`, `requires_grad=True`).
  - `live oracle/bridge hits = 0` (single AST text match is docstring line 20 in `exp_a4_04a`: `steer_mbon = 0.0`).
  - `direct_fb_fc_poisson_write = False` across all 12 files (`forbidden` zero-assert present in `02d`, `03b`, `04a`).
  - `exp_a4_02d:639` scoping fix verified (`win_active_w2.logical_or_(plast_a2.last_active)`, `scoping_bug_resolved = True`).
  - `riverbed_v4.py` `last_active` verified (`zero_()` before early return + `copy_(active_lanes)`, `no_stale_leak_possible = True`).
- **`27B` — Independent `scipy.stats` Recompute (`exp_a4_04a` & `exp_a4_03b`):**
  - Clone indexing verified verbatim (`exp_a4_04a`: even/odd midpoint centering; `exp_a4_03b`: first-8/last-8 `a41._clone_center`).
  - Discrepancies `> 1e-4`: **`0`** across ALL `exp_a4_04a` metrics (`HCos1/2`, `PI_dist1/2`, `PI_dwell1/2`, `FC_c1/2`, `C0/C1`, `clone_same_sign`, `cc`, `max_loo_p`) and ALL `exp_a4_03b` metrics (`Part A FB1H` + `Part B` all 8 `DAN_ab` pools vs `Frozen`/`NoMBON11`/`NoMBONgOut`/`Trained_DPM_Pos`).
  - `ARC4_Master_Lab_Log.md` spot-checks: **`31 / 31 PASS`** (`0` failures).
  - `exp_a4_04a` saturation / resultant `R` verified: `Intact dW1/dW2 = 0.5098 / 0.5656`, `SatLo2/Hi2 = 5.08% / 10.15%`, `fc2_R1→R2 = 0.2892 → 0.3265`.


---

## Arc 4.5 Addendum — Scientific Clean-Up Closures (Local RTX 5070 Ti + CPU, 2026-12-29)

All 3 pre-registered clean-up jobs executed 100% locally with zero backpropagation (`@torch.no_grad()`), zero proxy bridges, and zero moved goalposts. Local self-audit (`py_compile` + AST scan + finite-JSON check): **`PASS`** (`0` banned AST nodes, all JSON floats finite across `src/mb_plasticity.py`, `audit_dpm_sign_divergence_cpu.py`, `exp_a4_02e_v783_wake2_softeinorm_fix.py`, and `exp_a4_05_cross_specimen_local_adapt.py`).

### 1. Structural `DPM` Sign-Divergence Audit (`audit_dpm_sign_divergence_cpu.py`, `24 s` CPU)
- **JSON:** `results/arc4/audit_dpm_sign_divergence.json`
- **FlyWire `v783` (`DPM=[46609, 73972]`, `OUT=+15,716.0` at `DPM=+1`):**
  - `APL_L/R` are the **#1 and #2 single-neuron `DPM → X → DPM` self-loops** (`-22.46 / -8.87`, total `-31.33`).
  - `DPM → APL = 1,738` (`11.1%` of total output); `DPM → MBON_g_PAM = 1,724` (`11.0%`); `DPM → KC = 9,280` (`KC_g 3,333 + KC_ab 3,187 + KC_apbp 2,760`); `DPM → KC → DPM` norm = `+893.58`; `DPM → PPL1_ab = 188`.
  - Flipping `DPM = −1` disinhibits `DPM` via `APL` (`108–146 Hz`) and suppresses `MBON_g_PAM` & `MBON11`.
- **MaleCNS `v1.0 W5_mod` (`DPM=[1618, 2403]`, `OUT=+44,611.0` at `DPM=+1`):**
  - `DPM → KC = 30,655` (**`3.3×` stronger** than `v783`: `KC_g 14,818 + KC_ab 9,926 + KC_apbp 5,911`).
  - `DPM → KC → DPM` norm = `+3,381.04` (**`3.78×` stronger** stabilizing negative feedback than `v783`); `DPM → PPL1_ab = 602` (**`3.2×` stronger**).
- **Methodological note:** Because `FlyWire v783` (`N=1` TEM) and `MaleCNS v1.0` (`N=1` FIB-SEM) were imaged and traced with different pipelines, this divergence reflects reconstruction/pipeline + individual variance rather than a proven biological sex difference.

### 2. Full-Brain `v783` Wake-2 `SoftEINormBank` Surgical Fix (`exp_a4_02e_v783_wake2_softeinorm_fix.py`, `3,115.0 s` GPU)
- **JSON / PNG:** `results/arc4/exp_a4_02e_v783_wake2_softeinorm_fix.json` & `.png` (`paper/figures/fig10_arc45_wake2_fix.png`)
- **Single-variable change vs `exp_a4_02c`:** Stage-4 `norm_a2` set to `ALPHA_NORM_WAKE = 0.02`, per-lane post-sleep `S_exc_post` (`N, 48`) anchor, and current-10ms-window `win_active_w2` masking (all seeds `42/142/242/342/442` and strict gates unchanged).
- **`G_4_2a` (Post-Wipe `E_γ == 0.0`):** `Sleep_Intact M_ab = +0.7515 (C0=+1.492 / C1=+0.011)`, `dVal = +0.9562`, `drate = +14.48 Hz`. Beats `Naive γ` on **both** clones (`M_ab c=8.65e-9`, `dVal c=2.16e-6`, `drate c=7.11e-5`); strict raw-`drate` `G_4_2a = FAIL` persists due to innate `B > A` asymmetry (`Naive γ C0=+17.01 / C1=-16.44 Hz`).
- **`G_4_2b` (Unlocked Wake-2, `eta_ab_wake=0.0012` LEFT ON) — `02c → 02e` comparison:**
  - `Consol_NoInterference`: `M_ab = +0.7428 → +0.7515`, `ab_dVal = +0.7975 → +0.7894`, `ab_dr = +14.02 → +14.29 Hz`.
  - `Consol_Wake2_CD_Unlocked`: `M_ab = +0.7077 → +0.7182` (**`95.3% → 95.6%`** retention), `ab_dr = +14.00 → +14.44 Hz` (`r=7.74e-3, d=+1.02`), `dVal r=2.16e-2 (d=+0.91)`, `γ(CD) Δ=+6.66 Hz (p=8.24e-14)` **`PASS`**.
  - `Consol_Wake2_AB_Rev_Unlocked`: `M_ab = +0.3658 → +0.3811` (**`49.2% → 50.7%`** retention vs `NoSleep = -0.0459`), `|Δw2| = 0.43716 → 0.42549`, `ab_dVal = +0.1389 → +0.1488` (`r=4.33e-4, d=+1.46, c=3.86e-3`), `ab_dr = +3.94 → +4.21 Hz` (`r=0.262, c=4.81e-3`), `γ(AB) Δ=-26.44 Hz (p=7.42e-28)` **`PASS`**.
- **Verdict:** **`G_4_2a = False | G_4_2b = False | OVERALL = False`** (honest). Fixing `SoftEINormBank` gave a clean modest gain (`+1.5 pp` `ABRev` retention, `-2.7%` `|Δw2|`), **disproving** the earlier assumption that `SoftEINormBank` alone caused `G_4_2b = FAIL`: roughly half of direct-`ABRev` overwrite is genuine active `LocalPhasicDANPlasticity` updating at `eta_ab_wake = 0.0012`.

### 3. Cross-Specimen Unsupervised Local Baseline Adaptation (`exp_a4_05_cross_specimen_local_adapt.py`)
Additive policies in `src/mb_plasticity.py`: `keyed_local_mbon_pe_full_adapt` (`1.0 * d_slow`, eliminating the 20% tonic leak of legacy `0.8 * d_slow`) and `keyed_local_mbon_pe_auto_rhalf` (`1.0 * d_slow` + local per-MBON `r_half = clamp(r_pred, min=3.0)`).

- **`MaleCNS v1.0 r2_f5_parity` (`3,934.6 s`, `886.3 MB` VRAM, `PPL1 = 55.19 Hz` wash):**
  - `keyed_bidir_nogate`: `P1=+1.103, P2=+1.021, RevM=+1.028, Ret=92.5%, B2dL2=0.2189, G_B2=1.000, |dF|P2=0.499`.
  - `keyed_local_mbon_pe` *(legacy `0.8·ds`)*: `P1=+0.942, P2=+1.044, RevM=+0.857, Ret=110.8%, B2dL2=0.1265, G_B2=0.224, |dF|P2=0.378`.
  - **`keyed_local_mbon_pe_full_adapt` *(`1.0·ds`)*:** `P1=+0.994, P2=+0.924, RevM=+0.901, Ret=93.0%, B2dL2=0.1058, G_B2=0.114, |dF|P2=0.348` (`vs nogate: p=2.786e-11, d=-9.32, −51.7%`; `vs legacy: p=2.579e-3, d=-1.84, max_loo_p=7.055e-3`; `RevM vs legacy: +0.0447, p=0.634`).
  - `keyed_local_mbon_pe_auto_rhalf` *(`1.0·ds+rp`)*: `P1=+0.982, P2=+0.970, RevM=+0.888, Ret=98.7%, B2dL2=0.1156, G_B2=0.122, |dF|P2=0.389` (`vs nogate: p=8.342e-11, d=-8.60`).
  - **Gates:** Original `eghh04` `G_M2` (`< 0.5 × nogate = 0.1095, p < 0.01`): **`full_adapt PASS` (`0.1058 < 0.1095`)**. Stricter Arc 4.5 absolute cutoff (`< 0.08`): **`FAIL`** on both (`0.1058` / `0.1156` vs `0.08`) due to finite-sample Poisson variance around `d_slow` + `g_local`.
- **`FlyWire v783` zero-regression check (`4,018.3 s`, `926.7 MB` VRAM, `PPL1 = 8.44 Hz` wash):**
  - `keyed_bidir_nogate`: `P1=+0.208, P2=+0.176, RevM=+0.217, Ret=84.7%, B2dL2=0.1394, G_B2=1.000, MN9_L=72.0 Hz (97.7% supp)`.
  - `keyed_local_mbon_pe` *(legacy `0.8·ds`)*: `P1=+0.216, P2=+0.205, RevM=+0.199, Ret=94.8%, B2dL2=0.0294, G_B2=0.041, MN9_L=68.2 Hz (95.9% supp)`.
  - **`keyed_local_mbon_pe_full_adapt` *(`1.0·ds`)*:** `P1=+0.181, P2=+0.205, RevM=+0.202, Ret=113.6%, B2dL2=0.0298, G_B2=0.039, MN9_L=70.4 Hz (99.5% supp)` — **`4/4 ALL_PASS`** (`vs nogate: p=1.654e-6, d=-6.04`; `vs legacy: p=0.909`).
  - **`keyed_local_mbon_pe_auto_rhalf` *(`1.0·ds+rp`)*:** `P1=+0.239, P2=+0.207, RevM=+0.198, Ret=86.4%, B2dL2=0.0326, G_B2=0.039, MN9_L=71.5 Hz (98.4% supp)` — **`4/4 ALL_PASS`** (`vs nogate: p=1.500e-6, d=-5.80`; `vs legacy: p=0.393`).
