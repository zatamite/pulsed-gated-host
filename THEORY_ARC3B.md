# Arc 3B Theory & Pre-Registration — Offline Sleep Replay & `γ → α/β` Memory Consolidation (`10A`)

**Status:** Pre-registered (December 27, 2026) — **Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) remains SEALED FOREVER; Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`) and Arc 3A (`THEORY_ARC3.md`, `ARC3_Master_Lab_Log.md`) remain intact.**  
**Theme:** *Putting the River in the Riverbed* — testing whether **offline sleep replay** transfers a fragile short-term `γ`-lobe odor memory into a stable long-term `α/β`-lobe memory strictly through the real published *Drosophila* connectome (`MBON_γ / MBON11 → DAN_αβ → KC_αβ → MBON_αβ`, modulated by `dFB / ER5 / ExR1 / DPM / APL`) with **zero backpropagation (`@torch.no_grad()`), zero external taste GRNs, and zero external DAN injection during sleep**.

---

## 1. Published Foundations

- **Dag et al. (*Nature*, 2023)** — Sleep-dependent memory consolidation via `dFB` / `DPM` / dopaminergic neuron replay of wake-encoded Mushroom Body traces.
- **Ichinose et al. (*eLife*, 2015; *Nat Commun*, 2021)** — Recurrent `MBON-α1` / `PAM-α1` feedback loops and `γ → α/β` systems consolidation.
- **Perisse et al. (*Neuron*, 2016)** — `MBON11 (MVP2)` feedforward GABAergic gating from `γ` compartments onto `α/β` and dopaminergic circuits.
- **Cognigni et al. (*Curr Opin Neurobiol*, 2018)** — Multi-timescale parallel and sequential Mushroom Body memory architecture.

All spiking dynamics remain **100% pure PyTorch CUDA sparse LIF (`@torch.no_grad()`, zero backprop)** on real published connectomes (`FlyWire v783` repaired and `MaleCNS v1.0 r2_floor5`).

---

## 2. Verified `FlyWire v783` Strict Compartment Partition & Signed Wiring (Pre-Run Audit)

Directly measured from `data/flywire/` (`task-2898` and `task-2910`):

### 2.1 Kenyon Cell & Stimulus Overlap
- `KC_γ = 2,489` (`Odor_A = 885`, `Odor_B = 618`, overlap `= 195`, Jaccard `J = 0.1491`)
- `KC_αβ = 1,771` (`Odor_A = 416`, `Odor_B = 717`, overlap `= 129`, Jaccard `J = 0.1285`)
- `KC_α'β' = 916` (excluded from strict `γ ↔ α/β` transfer test)

### 2.2 Disjoint MBON & DAN Pools (`≥50` syn for MBON lobe assignment; `≥10` syn strict dominance for DANs)
- **`MBON_γ_only = 37`** (`18 PAM_dom`, `17 PPL1_dom`, `2 OTH`): `MBON01, 04, 05, 09, 12, 20, 21, 25/34, 26, 27, 29, 30, 32, 33, 35`
- **`MBON_αβ_only = 20`** (`8 PAM_dom`: `MBON02, 06, 07, 24`; `12 PPL1_dom`: `MBON14, 18, 19, 23`) — strictly disjoint from `KC_γ` (`< 50` syn)
- **`MBON_both = 6`** (excluded from `MBON_αβ_only` readout): `MBON11 [32109, 59405]`, `MBON22 [27377, 116755]`, `MBON07 [60420]`, `MBON24 [102657]`
- **`DAN_γ_strict = 208`**: `PAM08(45), PAM01(41), PAM12(23), PAM05(20), PAM07(18), PAM06(15), PAM14(13), PAM13(12), PAM02(9), PAM15(3), PPL107(2), PPL101(2)`
- **`DAN_αβ_strict = 85`** (**81 PAM**: `PAM04(31), PAM11(16), PAM10(15), PAM03(10), PAM09(9)` + **4 PPL1**: `PPL106(2), PPL105(2)`) — strictly disjoint from `DAN_γ_strict`

### 2.3 Signed Bridge & Sleep-Circuit Pathways (`v783`)
| Pathway | Edges / Note | Net Signed |
|---|---|---:|
| `MBON_γ_PAM → PAM_αβ` (`ge1`) | `40e` (top: `MBON24 +54`) | **+51** |
| `MBON_γ_PAM → PPL1_αβ` (`ge1`) | `3e` (top: `MBON29 +7`) | **+8** |
| `MBON_γ_PPL1 → PAM_αβ` (`ge1`) | `60e` (`MBON11 −113`, `MBON12 +14`) | **−100** |
| `MBON_γ_PPL1 → PPL1_αβ` (`ge1`) | `9e` (`MBON11 −33`, `MBON12 +3`) | **−30** |
| `MBON11 → PAM_αβ` (`ge1`) | `46e` (`PAM11 −55`, `PAM04 −22`, `PAM10 −21`) | **−113** |
| `MBON11 → PPL1_αβ` (`ge1`) | `7e` (`PPL106 −25`, `PPL105 −8`) | **−33** |
| `MBON11 → MBON_αβ_PAM` | `16e` | **−306** |
| `MBON11 → MBON_αβ_PPL1` | `17e` | **−223** |
| `MBON_αβ_PAM → PAM_αβ` | `203e` | **−783** |
| `MBON_αβ_PAM → PPL1_αβ` | `9e` | **−96** |
| `MBON_αβ_PPL1 → PAM_αβ` | `36e` | **+170** |
| `MBON_αβ_PPL1 → PPL1_αβ` | `23e` | **+199** |
| `MBON_γ_PAM → X → PAM_αβ` (2-hop `ge3`) | indirect | **+22,804** |
| `MBON_γ_PAM → X → PPL1_αβ` (2-hop `ge3`) | indirect | **−2,493** |
| `MBON_γ_PPL1 → X → PAM_αβ` (2-hop `ge3`) | indirect | **+258,537** |
| `MBON_γ_PPL1 → X → PPL1_αβ` (2-hop `ge3`) | indirect | **+125,971** |
| `FB6A_dFB → DAN_αβ` | Mac `17B` | **−60** |
| `DPM → APL` / `APL → DPM` | Mac `17B` (`DPM` annotated dopamine) | **+1,737 / −1,937** |

---

## 3. Hypotheses & Pre-Registered Falsification Gates

- **`H_3B1` (Connectome-Routed Offline Sleep Consolidation):** After wake conditioning confined strictly to `E_γ` (`KC_γ → MBON_γ_only ∪ MBON11`, leaving `E_αβ` frozen), unlabeled offline reactivation of `Odor_A` vs `Odor_B` (with **zero** Sugar/Bitter GRNs and **zero** external DAN drive) drives a selective, causally `MBON11`/`MBON_γ`-dependent firing contrast in endogenous `DAN_αβ` (`PAM_αβ` / `PPL1_αβ`). When local three-factor plasticity is enabled solely on `E_αβ` (`KC_αβ → MBON_αβ_only`) gated by endogenous `DAN_αβ`, `α/β` acquires the odor valence independently — surviving complete reset of `E_γ` back to naive `w_init` and protecting against catastrophic forgetting when `γ` subsequently learns a new odor pair `C/D`.
- **`H_3B0` (Null):** `MBON_γ / MBON11` outputs are too weak, silent, or unselective during live whole-brain spiking replay to differentiate `Odor_A` vs `Odor_B` inside `DAN_αβ`, or consolidation fails once `E_γ` is reset to naive weights.

| Gate | Script | Pass Criterion | Mandatory Negative Controls |
|---|---|---|---|
| **`G_B1`** | `exp_b3_01` | Offline replay (`0` taste GRNs, `0` external DAN Poisson) drives significant `Odor_A − Odor_B` contrast in `PAM_αβ` and/or `PPL1_αβ` (or subtype `PAM11/PAM10/PAM04/PPL106`) vs `Frozen_Naive_γ` (`p < 0.01`, `|d| ≥ 0.8`), AND lesioning `MBON11` or `All_MBON_γ_Out` significantly reduces or collapses it. | `Frozen_Naive_γ`, `NoMBON11`, `NoMBONgOut` |
| **`G_B2`** | `exp_b3_02` | After wake trains ONLY `E_γ` (`dW_αβ = 0`) and offline sleep replay trains ONLY `E_αβ` via endogenous `DAN_αβ` (`0` taste GRNs, `0` external DAN Poisson), **resetting `E_γ` to naive `w_init`** leaves significant `Odor_A` vs `Odor_B` valence on `MBON_αβ_only` (`p < 0.01`, `|d| ≥ 0.8`). | `WakeOnly_NoSleep`, `Sleep_NoReplay`, `Sleep_MBON_Lesion`, `Sleep_Shuffled_DAN_αβ` |
| **`G_B3`** | `exp_b3_03` | After Wake 1 (`A/B → γ`) → Sleep (`A/B → α/β`), Wake 2 overwrites `γ` with orthogonal `C/D` (`η_αβ = 0`): `α/β` retains `A/B` (`p < 0.01`) while `γ` learns `C/D` (`p < 0.01`). | `NoSleep_Control`, `Unconsolidated_γ` |
| **`G_B4`** | `exp_b3_04` | Cross-sex replication of `G_B1` + `G_B2` on independent male `MaleCNS v1.0 r2_floor5` (explicitly documenting `DPM`/outgoing-DA muting in `MaleCNS W5`). | `Frozen_Naive_γ`, `NoMBON11` |

---

## 4. Non-Negotiable Anti-Cheating Charter

1. `@torch.no_grad()` everywhere — zero backpropagation, zero surrogate gradients.
2. **ZERO taste GRNs (`Sugar`/`Bitter`) and ZERO external DAN Poisson during offline sleep replay.**
3. Strict compartment isolation: `E_γ` only in Wake (`dW_αβ == 0`), `E_αβ` only in Sleep (with `MBON_αβ_only` strictly excluding `MBON11`, `MBON22`, `MBON07[60420]`, `MBON24[102657]`).
4. Every `PASS` and `FAIL` logged verbatim in `ARC3B_Master_Lab_Log.md` without moving goalposts.
5. Verify linear anatomy predictions via a fast GPU spiking probe (`exp_b3_01`) before running full consolidation sweeps (`exp_b3_02+`).
