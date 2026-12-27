# Arc 3A Theory & Pre-Registration — Closing the Action-Selection Sluice Gate (`EPG/FC2 → PFL3/DNa03 → DNa02`)

**Status:** Pre-registered (December 27, 2026) — **Arc 1 (`THEORY.md`, `PGHH_Master_Lab_Log.md`) remains SEALED FOREVER; Arc 2 (`THEORY_EGHH.md`, `EGHH_Master_Lab_Log.md`) remains intact.**  
**Theme:** *Putting the River in the Riverbed* — closing the final dry sluice gate connecting Mushroom Body continual learning (`KC→MBON`, `keyed_local_mbon_pe`) natively to Central Complex compass steering (`EPG/FC2 → PFL3 → DNa02`) and direct premotor steering (`DNa03/LAL → DNa02`) with **zero backpropagation and zero readout bridge**.

---

## 1. Published Foundations & Reused Conventions

- **Westeinde et al. (*Nature*, 2024)** — `EPG` / `PFL3` / `DNa02` heading-goal comparison & opposite `±90°` `PFL3_L/R` PB–FB phase shifts. Reference repo: `https://github.com/wilson-lab/WesteindeWilson_AnalysisCode`.
- **Mussells Pires et al. (*Nature*, 2024)** — `FC2` goal vector representation feeding `PFL3` / `PFL2`.
- **Rayshubskiy et al. (*eLife*, 2024/2025)** — `DNa02` / `DNa03` steering transfer. Reference repo: `https://github.com/SashaRayshubskiy/eLife_102230_analysis_code`.
- **FC2 Goal Circuit (`FlyWire` / `Hemibrain`)** — `FC2A/B/C` column normalization. Reference repo: `https://github.com/Common-Origin-inc/fc2-goal-circuit`.

All spiking dynamics stay **100% pure PyTorch CUDA sparse LIF (`@torch.no_grad()`, zero backprop)** on real published connectomes (`FlyWire v783` repaired and `MaleCNS v1.0 r2_floor5`).

---

## 2. Verified `FlyWire v783` Signed Central Complex Connectivity (Pre-Run Audit)

Directly measured from `demo/assets/v783_connectome.bin` (`repair_al_nt_signs=True`; `Delta7`, `FB4O`, `FB4X` are all inhibitory glutamate `-1`):

| Pathway | Edges | Pos Syn | Neg Syn | Net Signed | Role |
|---|---:|---:|---:|---:|---|
| `EPG (47) → Delta7 (42)` | 960 | +3,698 | 0 | **+3,698** | Ring-attractor feedback |
| `Delta7 → EPG` | 336 | +34 | −1,576 | **−1,542** | Sinusoidal bump sharpening |
| `EPG → PFL3_L (12) / PFL3_R (12)` | 56 / 52 | +347 / +324 | 0 / 0 | **+347 / +324** | Heading phase input |
| `Delta7 → PFL3_L / PFL3_R` | 118 / 127 | +28 / +26 | −1,138 / −1,207 | **−1,110 / −1,181** | Anti-phase shaping |
| `FC2 (85) → PFL3_L / PFL3_R / PFL2 (12)` | 246 / 230 / 242 | +1,152 / +1,318 / +1,608 | 0 | **+1,152 / +1,318 / +1,608** | Goal-vector input |
| **Route A1:** `MBON_PAM → FB4O (8)` | 47 | +262 | −85 | **+177** | Appetitive relay |
| **Route A1:** `FB4O → FC2 / PFL3_L / PFL3_R` | 182 / 47 / 54 | 0 | −572 / −122 / −141 | **−572 / −122 / −141** | PAM LTD quiets `FB4O` → disinhibits `FC2` |
| **Route A2:** `MBON_PPL1 → FB4X (2)` | 10 | +11 | −149 | **−138** | Aversive relay |
| **Route A2:** `FB4X → FC2 / PFL3_L / PFL3_R` | 97 / 17 / 17 | 0 | −1,305 / −45 / −43 | **−1,305 / −45 / −43** | PPL1 LTD wakes `FB4X` → brakes `FC2` |
| **Route B:** `MBON_PAM → DNa03_L / R` | 4 / 4 | +189 / +115 | 0 | **+189 / +115** | Opposite net valence sign |
| **Route B:** `MBON_PPL1 → DNa03_L / R` | 4 / 3 | +2 / 0 | −126 / −170 | **−124 / −170** | Direct aversive modulation |
| `PFL3_L → DNa02_R / DNa03_R` | 12 / 12 | +258 / +208 | 0 | **+258 / +208** | Contralateral push-pull |
| `PFL3_R → DNa02_L / DNa03_L` | 12 / 12 | +238 / +244 | 0 | **+238 / +244** | Contralateral push-pull |
| `DNa03_L → DNa02_L` / `DNa03_R → DNa02_R` | 1 / 1 | +250 / +264 | 0 | **+250 / +264** | Ipsilateral premotor relay |

---

## 3. Hypotheses & Pre-Registered Falsification Gates

- **`H_CX1` (Dual-Valve Push-Pull Gate):** With an 8-column `EPG(θ)` heading bump and `FC2` goal bump live, `PFL3` converts phase mismatch into clean sinusoidal `DNa02 L−R` steering. **Route A (`MBON → FB4O/FB4X → FC2 → PFL3`)** modulates allocentric goal-approach gain (`+` Reward, `−` Punishment), while **Route B (`MBON → DNa03 → DNa02`)** delivers direct egocentric turning/braking — jointly yielding a native spiking `DNa02 L−R` shift with **zero readout bridge**.
- **`H_CX0` (Null):** Route A and Route B cancel out, or `FB4O/FB4X` modulation is too weak to shift native `DNa02 L−R` above whole-brain spiking noise.

| Gate | Pass Criterion | Negative Controls |
|---|---|---|
| **`G_A3_1`** | 8-angle `EPG` sweep vs fixed `FC2` col `0` produces sinusoidal `DNa02 L−R` (`|peak| >= 20 Hz`, $R^2 \ge 0.70$, `p < 1e-4` vs shuffled column map). | Shuffled `EPG` columns |
| **`G_A3_2`** | Virtual lesion separates **Intact**, **Route A Only (`MBON→DNa03` zeroed)**, and **Route B Only (`FB4O/FB4X` zeroed)** under Reward vs Punishment. | `Frozen` + `Ortho_Shuf` |
| **`G_A3_3`** | Zero-bridge native `DNa02 L−R` flips significantly for Reward vs Punishment (`p < 0.01`, `|d| >= 0.8`). | `Frozen` + `Ortho_Shuf` (`p > 0.10`) |
| **`G_A3_4`** | Closed-loop 2D arena (`B = 64`, pure native `DNa02 L−R` + live `EPG(θ)`) beats `Frozen` on learned dwell & post-swap reversal (`p < 0.01`). | `Frozen`, `NoGate`, `Global V_live` |
| **`G_A3_5`** | Cross-sex replication on independent male `MaleCNS v1.0` (`B = 32`). | `Frozen` |

---

## 4. Non-Negotiable Anti-Cheating Charter

1. Zero backpropagation (`@torch.no_grad()` everywhere).
2. Zero synthetic/mocked connectomes; all indices come from real `FlyWire v783` / `MaleCNS v1.0`.
3. Every `FAIL` logged verbatim without moving goalposts.
4. No Colab GPU spend until RTX Phase 2 (`G_A3_1`–`G_A3_3`) passes locally.
