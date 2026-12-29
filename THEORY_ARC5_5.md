# Arc 5.5 — Adapting-`L2` + Shunting & Dendritic `Ca²⁺` `T5` Motion Physics (`THEORY_ARC5_5.md`)

**Status:** **CLOSED** (2026-12-29 — Breakthrough on `T5` Directionality & Escape-DN Loom Selectivity; `LPLC2` Still Leaked via Non-Adapting `L3`)  
**Frozen Baselines:** Arcs 1–5 (`origin/main @ c5dc195`, Preprint `v2.1` / Release `v4.1`, `src/neurons.py`, `paper/`) remain **100% frozen and untouched**.

## 1. Core Hypothesis
In Arc 5 (`exp_a5_02c`), additive point-LIF `T5a–d` neurons capped at `mean |DSI| = 0.0620` (max `0.0898`), and static non-adapting `L2` fired `550 Hz` forever on steady black — causing `Shrinking_Shadow ≈ Expanding_Loom` and inverting `LC4`'s `l/v` curve.

Arc 5.5 tested two **true-to-*Drosophila*** upgrades with **zero connectome weight edits**, **zero backprop**, and **zero hardcoded subtype labels**:
1. **Real Adapting High-Pass `L2` OFF Filter** (Clark et al. 2011; Silies et al. 2013): `dark_hp = clip(dark - dark_adapt, 0, 1)`, `τ_adapt = 40 ms`, `L2_PEAK = 990 Hz`, `L2_TONIC = 82.5 Hz`.
2. **Real *Drosophila* `T5` GABA/GluClα Conductance Shunting + Local Dendritic `Ca²⁺` Amplification** (Groschner et al. *Nature* 2022; cholinergic `Tm` inputs — NOT mammalian NMDA): applied **ONLY to the `6,005` `T5a–d` neurons** (`E_exc = 0, E_inh = -58 mV`); all other `132,634` neurons remain bit-exact Shiu LIF.

## 2. Final Gate Scorecard (All Verdicts Verbatim)

| Gate | Stage | Experiment | Result | Headline Evidence |
| :--- | :---: | :--- | :---: | :--- |
| **`Job 31`** | Prep | `audit_arc5_5_t5_shunting_blueprint_mac.json` (Mac M4) | **`PASS`** | Mapped `T5` multicellular inhibitor offsets (`v783` + `MaleCNS`); 1-cell ODE predicted Arm 1 (`k_ca=0`) subthreshold (`6.43 mV`) and proposed sharper `Ca²⁺` gate (`g_exc=1.4, g_inh=2.0, k_ca=4.0, v_half=-44, v_slope=0.8`). |
| **`G_5_5_1`** | 1 | `exp_a5_5_01_shunting_moving_stripe.py` (`1,467.9 s` RTX) | **`FAIL`** *(3/4 ≥0.20!)* | **Arm 3 (`Shunting_Ca_BoutonCT1`, zero subtype labels) smashed `≥ 0.20` on `3/4` subtypes (`mean \|DSI\| = 0.2522`, `T5b=−0.2855, T5c=−0.3304, T5d=+0.3437, p≤1.67e-11`)** and beat cloud (`0.058 vs 0.040 Hz` bar/cloud!). Missed `G_5_5_1=True` by 1 subtype on `> Arm 0` (`2/4` vs `3/4`, `T5c p=4.09e-5, T5d p=3.48e-4`) strictly because adapting `L2` boosted `Arm 0` itself `2.8×` vs Arc 5 (`T5b=+0.2123, T5c=−0.2505`). |
| **`G_5_5_2a`** | 2 | `exp_a5_5_02_shunting_pixel_looming.py` (`603.1 s` RTX) | **`FAIL`** | `LPLC2_L` beat `Passing_Cloud` (`0.1225 vs 0.00 Hz, p=3.30e-9`) but still fired more on `Shrinking_Shadow` (`0.1890 Hz, ratio=0.65×, p=2.11e-9`) via non-adapting `L3 → Tm5f/Tm20` sustained dark-area drive. |
| **`G_5_5_2b`** | 2 | `exp_a5_5_02_shunting_pixel_looming.py` (`603.1 s` RTX) | **`PASS`** | **Pure `L2/L3` pixels achieved `0.00 Hz` rejection of BOTH `Passing_Cloud` AND `Shrinking_Shadow` on `T5a`, `LC4_L`, `DNp01_L` (GF), and `DNp04_L`!** `Expanding_Loom` drove **`DNp04_L = 1.67 Hz` (`8/8` replicates, `SD=0.00` vs `0.00/0.00 Hz`)**, `DNp01_L = 0.21 Hz`, `LC4_L = 0.63 Hz`, `T5a = 0.02 Hz`. Monotonic `TTC ∝ l/v` replicated across ALL 4 layers (`LC4`, `LPLC2`, `DNp04`, `DNp01`). |
| **`Job 32`** | Audit | `mac_arc5_5_redteam_audit.json` (Mac M4) | *DISPATCHED* | Independent post-push red-team verification over direct 1 Gbps Ethernet. |

## 3. Key Takeaways for Preprint & Arc 6
1. **Adapting high-pass `L2` was the single biggest missing piece of Arc 5:** On plain additive LIF alone (`Arm 0`), adapting `L2` jumped `T5` `|DSI|` `2.8×` and made a `5%`-wide bar beat a `100%`-wide cloud (`0.033 vs 0.027 Hz`). Downstream, it **completely silenced `Shrinking_Shadow` on `LC4_L`, `DNp01_L`, and `DNp04_L` (`9.69 Hz → 0.00 Hz`)!**
2. **Real *Drosophila* `T5` shunting + dendritic `Ca²⁺` + per-cell `CT1` bouton:** Cleared `0.20` on `3/4` subtypes (`T5b=−0.2855, T5c=−0.3304, T5d=+0.3437`, zero subtype labels, `W_csr` split conservation `5.1e-8`).
3. **Two remaining honest limits:** (a) `LPLC2` still receives non-adapting `L3 → Tm5f/Tm20` drive so `G_5_5_2a` failed (`0.65×`); (b) `LC4` peak rate still rose with slower `l/v` (`4.4 → 31.9 Hz`) because slower looms expose more simultaneous darkening circumference pixels.
4. **Next:** Arc 6A — **Central Complex Compass & Vector Steering (`EPG → PFL3 → DNa02`)**, already pre-audited by Mac Job 30 (`PFL3 → DNa02` = `496` contra / `0` ipsi in `v783`, `736` contra / `0` ipsi in `MaleCNS v1.0`).
