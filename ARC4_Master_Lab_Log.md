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
