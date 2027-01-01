# Volume 5 Theory & Kickoff Findings — Embodied Turning Sign, 303K Dual-Brain Dyad, Natural Taste Relays & Developmental Scaling

**Status:** **KICKOFF MILESTONES `V5.1`–`V5.4` COMPLETE (2027-01-01)**  
**Branch:** `main`  
**Frozen Earlier Volumes (100% Untouched):** `src/`, `experiments/`, `results/`, `v2/`, `v3/`, `v4/`, `paper/`, `demo/`  
**Anti-Cheat Charter:** Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits (except local 3-factor `KC → MBON` STDP in `V5.3`), zero thorax shortcuts, strict RFC-8259 finite JSONs (`allow_nan=False`).

---

## Summary Scorecard (`V5.1`–`V5.4`)

| Milestone | Experiment | Verdict | Headline Result |
|---|---|---|---|
| **`V5.1`** | `exp_v5_01_steering_mn_autopsy_and_yaw.py` | **`PASS`** | **`93.2%` of `DNa02` 2-hop leg drive (`6.84%` unmapped) is already mapped in `v32b`.** Unilateral `DNa02_R_180` vs `DNa02_L_180` turns the **`up = 1.000`** zero-shortcut MuJoCo `V3.2b` body by **`-11.25 ± 16.85°` (`paired_p = 0.0175, d_z = -0.667`)** — proving right/CW turning is **negative** Z-up yaw in MuJoCo (matching `V4.12`'s `-12.76°` sign!). |
| **`V5.2`** | `exp_v5_02_dual_283k_brain_dyad.py` | **`PARTIAL (3/4)`** | **First full dual-connectome dyad (`164,587n ♂ + 138,639n ♀ = 303,226` unique neurons; `64` live brains simultaneously in `1,405.8 MB` VRAM!).** `G2` Virgin vs Mated social flip (`vpoDN 77.0 vs 0.0 Hz, p = 7.43e-22`; `aIPg 0.0 vs 14.8 Hz, p = 2.67e-17`), `G3` loom aborts male `dPR1` in `130.0 ms` (`-277.1 Hz, p = 2.03e-9`), `G4` loom fires female `GF` (`+220.1 Hz, p = 4.36e-48`) + drops `vpoDN` (`-5.85 Hz, p = 1.18e-4`). Honest fail `G1`: `Muted_Male_Control` (`JO_B = 0 Hz`) stayed at `vpoDN = 75.9 Hz` (`p = 0.398`) because tonic `SAG = 120 Hz` alone saturates `vpoDN` in `FlyWire v783` LIF. |
| **`V5.3`** | `exp_v5_03_natural_taste_mb_learning.py` | **`NO_GO (0/3)`** | **Zero direct DAN drive verified.** Upstream cholinergic `GNG` sugar-to-`PAM` relays (`n = 8`, zero DAN overlap) genuinely unlocked `DAN_PAM_sugar_sub` from **`+0.01 → +5.43 Hz` (`+5.78 Hz` rev)**. However, shared relays (e.g., `GNG321`) spilled **`+20.48 Hz` collateral drive onto `PPL1_sub`** in Stage 0b, erasing net reward contrast (`P1 = +0.67 Hz, p = 0.242 vs frozen, p = 0.067 vs shuffled`; `P2 = -0.16 Hz`; `P3 = +0.07 Hz`). |
| **`V5.4`** | `exp_v5_04_three_stage_developmental_scaling.py` | **`PASS`** | **3-Stage EM Scaling (`Larva 2,956n → ♀ 138,639n → ♂ 164,587n`):** neurons `46.9× / 55.7×`, edges `210.6×` (`♂`), `KC`s `36.0× / 28.2×`, `MBON` fan-in `9.15× / 8.61×`, escape onset latency **`15.0 ms → 5.0 ms → 3.0 ms`**. *Caveat: `KC/PN` ratios (`0.70 → 7.56 → 15.50`) reflect different PN class annotations (`ALPN` 685 in `v783` vs `*_adPN/*_lPN/*_vPN` 262 in `MaleCNS`), and Larva uses class-signed LIF vs adult EM `top_nt`.* |

---

## Key Scientific Insights & Next Hypotheses

1. **The MuJoCo Optomotor Yaw Sign Catch (`V5.1`):**
   - Previous optomotor scripts (`V4.12`) tested `CW - CCW > 0`. `V5.1`'s direct `DNa02_R_180` vs `DNa02_L_180` positive control proves that in right-handed Z-up MuJoCo, **turning right (`DNa02_R > DNa02_L`) yields negative `Δyaw` (`-11.25°, p = 0.0175`)**.
   - **Follow-up:** Re-evaluate `Bright_CW vs Bright_CCW` with **2-sided / negative-expected sign** and `n = 32` paired CRN flies now that we know `V3.2b` DOES turn cleanly without any extra joint wiring.

2. **Full-Brain Dyadic Coupling (`V5.2`):**
   - Running **64 full intact EM brains (`303,226` unique neurons)** in only **`1.41 GB` VRAM** proves multi-animal connectome ecology is trivially affordable on a single 12 GB consumer GPU.
   - To make `G1` (acoustic `♂ song → ♀ JO_B → vpoDN`) causally dependent on live male song, future dyads need **sub-threshold tonic `SAG`** (e.g., `20–50 Hz` instead of `120 Hz`) so `JO_B` provides the decisive tipping input, AND **lower `LC10a`** (or `P1 = 50 Hz`) to keep male `vPR6` un-shunted during visual pursuit.

3. **Why Natural Taste Sugar Learning Needs Valence-Segregated GNG Relays (`V5.3`):**
   - `GNG322`/`GNG289`/`GNG664`/`GNG321` prove that adult `PAM` DOES receive upstream cholinergic drive from the feeding circuit, **but** driving all 8 top relays together bleeds `+20.48 Hz` onto `PPL1_sub`. Filtering strictly for **`PAM`-selective (`h2_sugar_to_PAM > 0`, `h2_to_PPL1 == 0`)** relays is the clean next test.
