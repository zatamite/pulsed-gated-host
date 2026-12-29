# Arc 5 — Full-Pathway Vision & Looming-Shadow Reactions (`THEORY_ARC5.md`)

**Status:** ACTIVE (Pre-Registered 2026-12-29)  
**Frozen Baseline:** Arcs 1–4.5 (**Preprint `v2.1` / GitHub Release `v4.1`**, `origin/main @ 10810df`) remain completely frozen. No Arc 1–4.5 logs, scripts, or paper files may be modified by Arc 5.

## 1. Core Goal & Anti-Cheating Charter
Test whether defensive visual-looming reactions (Giant Fiber takeoff, freezing, and unilateral evasive turning) emerge **strictly from real published *Drosophila* connectome pathways** (`FlyWire v783` primary, `MaleCNS v1.0` optic-lobe cross-check) and compete naturally with our established odor-steering (`LHPV10b1 → DNa02`), memory (`KC → MBON` via `keyed_local_mbon_pe_full_adapt`), and survival reflex (`MN9_L`) loops — **without corrupting learned memories**.

1. **Zero Backpropagation:** `@torch.no_grad()` everywhere; zero `autograd` / `.backward()`.
2. **Zero Behavioral Shortcuts:** No `"if shadow then flee"` rules in the final model. Every escape, freeze, or turn signal flows exclusively through real connectome synapses.
3. **Honest Physical Limits:** Document every unmapped biophysical limitation upfront rather than fudging weights to hide it.
4. **Zero Moved Goalposts:** Every pre-registered gate is logged verbatim as `PASS` or `FAIL`.

## 2. Upfront Physical Limitations (Documented Before Running Compute)
1. **Unmapped `ShakB` Electrical Gap Junctions (`LPLC2/LC4 → DNp01`):** FlyWire `v783` maps chemical synapses only. Stage 1 tests chemical-only sufficiency onto `DNp01` (Giant Fiber) and parallel escape DNs (`DNp04`, `DNp02`, `DNp11`, `DNp06`) honestly.
2. **Non-Spiking Graded Photoreceptors & Lamina + Broken `R1–6` NT Labels:** In raw `v783`, `R1–6` (`8,452` cells) are labeled `5,343 ACh / 1,675 Glut` because FlyWire's 6-class classifier omits **histamine** (real *Drosophila* photoreceptors are 100% inhibitory histaminergic `-1` onto `L1/L2/L3`). Stage 2 enters cleanly at graded `L2` (fast transient OFF) and `L3` (sustained OFF, main driver of `Tm9` at `+28,878` syn vs `L2 → Tm9 = +210` syn), keeping `L2/L3 → Tm → T5 → LPLC2` 100% real `v783` connectivity.
3. **Uniform-`τ` Point-LIF Motion Limitation:** Standard Shiu LIF assigns uniform `τ_m = 20 ms, t_delay = 1.8 ms` to every neuron, lacking the differential `Tm9` (slow) vs. `Tm1/Tm2/Tm4` (fast) temporal filtering required for `T5` direction selectivity (Lappalainen et al., *Nature* 2024). Stage 2a explicitly pits **Arm A (Uniform Shiu LIF)** against **Arm B (Biophysical cell-type `τ_m`)**.
4. **Optic-Lobe Population Bundling ("Tiny Hairs" Warning):** Unlike central-brain trunk highways, **`91.3%` of `T5 → LPLC2` edges (`76.6%` of synapses; med = `2.0`)** and **`93.6%` of `T4 → LPLC2` edges (`81.7%` of synapses; med = `2.0`)** have `< 5` synapses. `FlyWire v783` runs at `min_w = 1` intact; central-brain `min_w = 5.0` must **never** be applied inside the optic lobe.
5. **Freeze (`DNp09`) Wiring Reality:** In `v783`, `LPLC2 → DNp09` is only `+64` syn and `LC4 → DNp09 = 0`. The actual #1 and #2 direct excitatory inputs onto `DNp09` are **`LC9 (+1,251 syn)`** and **`LC31a (+763 syn)`**.

## 3. Pre-Registered Stage Ladder & Pass/Fail Gates

| Gate | Stage | Experiment | Pre-Registered Criterion |
| :--- | :---: | :--- | :--- |
| **`G_5_0`** | 0 | `audit_optic_lobe_foundation.py` (CPU) | Complete `v783` + `MaleCNS` optic-lobe inventory, `< 5` edge table, `DN` chemical input atlas, and left-eye `(u, v)` PCA retinotopic map (`r > 0.85` `T5` vs mean presynaptic `L2/L3` column coords) saved to `results/arc5/audit_optic_lobe_foundation.json`. |
| **`G_5_1a`** | 1 | `exp_a5_01_alarm_bells_and_conflict.py` | **Takeoff chemical sufficiency:** `LPLC2_L + LC4_L` (`150 Hz`) drives `DNp01` and/or `DNp04/DNp02/DNp11` `≥ 10 Hz` (`p < 0.01` vs baseline). Exact `DNp01` chemical-only rate logged honestly even if sub-threshold without `ShakB`. |
| **`G_5_1b`** | 1 | `exp_a5_01_alarm_bells_and_conflict.py` | **Freeze:** `LC9_L + LC31a_L` (`150 Hz`) excites `DNp09` `≥ 15 Hz` (`p < 0.01` vs baseline). |
| **`G_5_1c`** | 1 | `exp_a5_01_alarm_bells_and_conflict.py` | **Evasive Turn & Odor Override:** Left-eye looming VPN bundle (`LPLC2_L + LC4_L + LC6_L + LC9_L + LC31a_L`) flips contralateral `DNp06` (`R > L, p < 0.01`) and significantly shifts `DNa02 (L − R)` rightward (`p < 0.01`) against competing left-biased `LH_Odor1` attraction. |
| **`G_5_1d`** | 1 | `exp_a5_01_alarm_bells_and_conflict.py` | **Memory & Reflex Safety:** Shadow override does NOT corrupt learned `KC → MBON` odor valence post-shadow (`\|ΔV_post_shadow\| < 0.03, p ≥ 0.05` vs no-shadow control) and preserves `MN9_L` Bitter suppression `≥ 90%`. |
| **`G_5_2a`** | 2a | `exp_a5_02_moving_stripe_gate.py` | **Moving-Stripe Direction Selectivity:** Moving dark bar across left-eye `(u, v)` grid (`L2/L3` OFF front-door). **Arm B (`Biophysical τ_m`: `L2=10, L3=45, Tm1/2/4=12, Tm9=65, CT1=10 ms`)** achieves mean `\|DSI\| ≥ 0.20` (`p < 0.01` pref vs null) on `≥ 3/4` `T5a–d` subtypes and beats **Arm A (`Uniform 20 ms`)** (`p < 0.01`). |
| **`G_5_2b` / `G_5_3`** | 2b–3 | *Pending Stage 1 & 2a data* | Full pixel-to-loom (`LPLC2/LC4`), Predator vs Passing Cloud vs Shrinking control, `l/v` speed sweep, and closed-loop Sugar-vs-Shadow arena. |
