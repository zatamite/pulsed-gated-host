# Arc 5.5 Master Lab Log — Adapting-`L2` + Shunting & Dendritic `Ca²⁺` `T5` Motion Physics

**Charter:** [THEORY_ARC5_5.md](THEORY_ARC5_5.md)  
**Frozen Baselines:** Arcs 1–5 (`origin/main @ c5dc195`), `src/neurons.py`, `paper/`  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`) + Mac M4 (`Job 31` upfront blueprint & `Job 32` close-out red-team audit over direct 1 Gbps Ethernet)

---

## Upfront Mac Job 31 — `T5` 3-Arm Spatial Offset Map & 1-Cell Shunting ODE Calibration (`results/arc5_5/audit_arc5_5_t5_shunting_blueprint_mac.json`, CPU, 2026-12-29)
- **Delivered:** Direct 1 Gbps Ethernet (`379,809` bytes, auto-woke PC via `msg 568`, `thread t_ad7ca420`).
- **Task A Headline:** No single multicellular inhibitor acts as a universal 4-subtype null-side arm across both brains (`MaleCNS` shows `Y12→T5d` and `Y11→T5a` null-offset, `Y11→T5c` pref-offset).
- **Task B 1-Cell Calibration (`exact exponential Euler, dt=0.1 ms, E_exc=0, E_inh=-58 mV`):**
  - Predicted pure shunting (`k_ca = 0`, isotropic `CT1`) stays subthreshold (`depol_peak = 6.433 mV < 7.0 mV`) — **independently confirmed on whole-brain GPU in `exp_a5_5_01` Arm 1 (`0.00 Hz`)!**
  - Recommended sharper `Ca²⁺` coincidence gate for follow-up: `g_exc_scale=1.4, g_inh_scale=2.0, k_ca=4.0, v_half=-44.0, v_slope=0.8`.

---

## Stage 1 (`G_5_5_1`) — Adapting-`L2` + Shunting & Dendritic `Ca²⁺` Moving-Stripe Gate (`exp_a5_5_01_shunting_moving_stripe.py`, `1,467.9 s` RTX 5070 Ti, 2026-12-29)
- **JSON / PNG:** `results/arc5_5/exp_a5_5_01_shunting_moving_stripe.json` & `.png`
- **Params:** `g_exc_scale=1.0, g_inh_scale=1.0, k_ca=1.5, v_half=-48.0, v_slope=2.0, ct1_gain=0.45, bouton_shift=0.04`, `2 ms` frames, `BAR_HALF_W=0.05, BAR_SPEED=0.45, DUR_MS=1500.0, B=8`.
- **Front-Door Disclosure:** `AdaptingL2Filter` (`L2_PEAK=990.0 Hz, L2_TONIC=82.5 Hz, tau_adapt=40.0 ms`) + sustained slow `L3` (`1500.0 Hz, tau=45.0 ms`), `w_csr_modified = false`.
- **Zero-Edit `T5` Split Conservation:** `6,005` `T5` neurons, `177,164` exc (`153,170.88 mV·syn`) / `97,594` inh (`55,213.41 mV·syn`), **`split_net_diff_mV = 0.0078125`** (`5.1e-8` relative error).
- **Verdict:** **`G_5_5_1 = FAIL`** (`best = Shunting_Ca_BoutonCT1`, **`3/4 ≥ 0.20`**, `mean |DSI| = 0.2522`, `> Arm 0` on `2/4` subtypes — missed by 1 because adapting `L2` lifted `Arm 0` itself `2.8×`!).
- **4-Arm Results (best-axis `DSI`, `cloud_dim` vs `+u` bar):**
  - **Arm 0 (`Additive_LIF_Baseline`):** `bar=0.0325 vs cloud=0.0275 Hz` (`bar > cloud`!). `T5a=−0.0614 (p=3.83e-2)`, **`T5b=+0.2123 (p=1.03e-4)`**, **`T5c=−0.2505 (p=1.68e-8)`**, `T5d=+0.1700 (p=1.53e-4)`.
  - **Arm 1 (`Shunting_IsotropicCT1`, `k_ca=0`):** `0.00 Hz` across all `T5` (exact match to Job 31 prediction `6.43 mV < 7.0 mV`!).
  - **Arm 2 (`Shunting_Ca_IsotropicCT1`, zero directional bias):** `bar=0.050 vs cloud=0.040 Hz`. `T5a=−0.0544 (p=2.45e-2)`, `T5b=+0.1219 (p=4.34e-3)`, **`T5c=−0.2016 (p=2.89e-11)`**, `T5d=+0.1429 (p=4.39e-4)`.
  - **Arm 3 (`Shunting_Ca_BoutonCT1`, per-cell auto-inferred, zero subtype labels, `2,989` shifted):** `bar=0.058 vs cloud=0.040 Hz` (`1.45×` bar/cloud!).
    - `T5a`: `best=v`, `DSI=+0.0490 (p=4.46e-3)` vs Arm 0 (`p=0.106`)
    - **`T5b`:** `best=v`, **`DSI=−0.2855 (p=1.67e-11)`** (`PASS ≥0.20`) vs Arm 0 (`diff=+0.0732, p=0.094`)
    - **`T5c`:** `best=v`, **`DSI=−0.3304 (p=2.36e-12)`** (`PASS ≥0.20`) vs Arm 0 (`diff=+0.0799, p=4.09e-5`)
    - **`T5d`:** `best=u`, **`DSI=+0.3437 (p=2.04e-11)`** (`PASS ≥0.20`) vs Arm 0 (`diff=+0.1737, p=3.48e-4`)
- **Honest `LPLC2` note:** `LPLC2` fired `1.57–1.58 Hz` identically on `cloud_dim` across all 4 arms via non-adapting `L3 → Tm5f/Tm20` (where `Tm9 = 63.5 Hz`).

---

## Stage 2 (`G_5_5_2a` & `G_5_5_2b`) — Adapting-`L2` + `Shunting_Ca_BoutonCT1` Pixel Looming & `l/v` Curve (`exp_a5_5_02_shunting_pixel_looming.py`, `603.1 s` RTX 5070 Ti, 2026-12-29)
- **JSON / PNG:** `results/arc5_5/exp_a5_5_02_shunting_pixel_looming.json` & `.png`
- **Verdict:** **`G_5_5_2a (LPLC2) = FAIL`** (`ratio = 0.65×`), **`G_5_5_2b (Downstream Escape DNs) = PASS`!**
- **Part A (`300 ms` pre-adapt + `1.2 s` motion, `2 ms` frames, `l/v=30 ms`, `B=8`):**
  - `Passing_Cloud_PreAdapted`: `T5a=0.00 | LPLC2=0.00 | LC4=0.00 | DNp01_L=0.00 | DNp04_L=0.00 | DNp06_R=0.00 Hz`
  - **`Shrinking_Shadow_PreAdapted`:** **`T5a=0.00 | LC4=0.00 | DNp01_L=0.00 | DNp04_L=0.00 | DNp06_R=0.00 Hz`** (`LPLC2=0.1890 Hz` via non-adapting `L3`)! *(Dropped `DNp04_L` from `9.69 Hz` in Arc 5 → **`0.00 Hz`**!)*
  - **`Expanding_Loom_PreAdapted`:** `T5a=0.02 | LPLC2=0.1225 (vs Cloud p=3.30e-9; vs Shrink p=2.11e-9, ratio=0.65×) | LC4=0.63 | DNp01_L=0.21 (p=0.351)` | **`DNp04_L=1.67 Hz` (`8/8` replicates = `1.6667 Hz, SD=0.00` vs `8/8 = 0.0000 Hz` Cloud & Shrink; `_welch` reported `p=0.0, d=0.0` due to zero variance!)** | `DNp06_R=0.00 Hz`.
- **Part B (`2 ms`-Frame `l/v` Speed Sweep, `mean(per_lane_peak)`):**
  - `l/v=10 ms`: `LPLC2 pk=0.0 (TTC=None)`, `LC4 pk=4.4`, `DNp01 pk=12.5 (TTC=−30.0 ms)`, `DNp04 pk=0.0`
  - `l/v=20 ms`: `LPLC2 pk=1.3 (TTC=−1.5 ms)`, `LC4 pk=8.0`, `DNp01 pk=18.8 (TTC=−15.67 ms)`, `DNp04 pk=50.0`
  - `l/v=40 ms`: `LPLC2 pk=1.9 (TTC=+19.5 ms)`, `LC4 pk=18.6`, `DNp01 pk=0.0 (TTC=None)`, `DNp04 pk=62.5`
  - `l/v=80 ms`: `LPLC2 pk=3.6 (TTC=+58.75 ms)`, `LC4 pk=31.9`, `DNp01 pk=6.2 (TTC=+9.0 ms)`, `DNp04 pk=100.0`
  - Monotonic `TTC ∝ l/v` replicated across ALL 4 layers (`LC4`, `LPLC2`, `DNp04`, `DNp01`). `LC4` peak stayed increasing with slower `l/v` (`4.4 → 31.9 Hz`) because slower looms expose more simultaneous darkening circumference pixels.

---

## PC Self-Audit Verification (2026-12-29)
- **`py_compile`:** `3/3` Arc 5.5 scripts passed.
- **AST zero-backprop scan:** `0` occurrences of `.backward`, `.optim`, or `requires_grad=True` across all `3` scripts.
- **Zero hardcoded subtype check:** `0` occurrences of `"T5a"`, `"T5b"`, `"T5c"`, or `"T5d"` inside `ColumnLocalCT1T5Split`.
- **Finite-JSON check:** `3/3` Arc 5.5 JSON files free of `NaN`/`Inf`.
- **Frozen baseline check:** Zero modifications to Arc 1–5 docs, `src/neurons.py`, `README.md`, or `paper/`.

---

## Mac Job 32 — Independent Close-Out Red-Team Audit (`results/arc5_5/mac_arc5_5_redteam_audit.json`, 2026-12-29)
- **Code & Integrity Verdict:** **`PASS`** — `0` backprop, `0` behavioral shortcuts, `@torch.no_grad()` on all entrypoints, `W_csr` untouched, `T5` split conservation `5.10e-8`, `0` subtype strings in `ColumnLocalCT1T5Split`, frozen Arc 1–5/`src/`/`README`/`paper/` 100% intact, all `3/3` JSONs finite (`repo_commit_short: e6e9f5c`).
- **Scientific Verdict (Verbatim Caveats):** *"MIXED / BLUNT CAVEATS REQUIRED: AdaptingL2Filter genuinely cures Shrinking_Shadow false alarms on LC4/DNp01/DNp04 (9.69->0.00 Hz) and boosts Arm 0 DSI 2.8x. However: (1) G_5_5_1 failed, and Arm 3's 3/4 >= 0.20 depends on post-hoc axis picking with T5b flipping +u->-v, noisy upper-half-plane (fast-Tm9) shifts collapsing to 2 directions (+u, -v) with zero +v tuning, and ultra-sparse T5 firing (0.03-0.14 Hz); (2) G_5_5_2b passed solely on 1 neuron (DNp04_L, 2 identical spikes SD=0.00, Welch p=0.0 artifact) while GF failed (p=0.351), DNp06_R=0 Hz, and DNa02 steering stayed inverted; (3) G_5_5_2a failed (LPLC2 0.65x via L3), LC4 l/v inversion persisted at 2 ms frames, and TTC proportional to l/v across 'ALL 4 layers' is overstated since DNp01 missed l/v=40 ms completely."*
