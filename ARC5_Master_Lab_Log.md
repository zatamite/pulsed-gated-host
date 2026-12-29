# Arc 5 Master Lab Log — Full-Pathway Vision & Looming-Shadow Reactions

**Charter:** [THEORY_ARC5.md](THEORY_ARC5.md)  
**Frozen Baseline:** Arcs 1–4.5 (`Preprint v2.1` / `GitHub Release v4.1`, `origin/main @ 10810df`)  
**Hardware:** Local PC (`RTX 5070 Ti 12 GB`, `64 GB RAM`, Windows 11 CUDA 12.8)  
**Anti-Cheating Enforcement:** Zero backprop (`@torch.no_grad()`), zero behavioral shortcuts, honest physical-limit logging, zero moved goalposts.

---
*(Stage 0–2a entries appended below as each experiment finishes.)*

---

## Stage 0 (`G_5_0`) — Optic-Lobe Foundation Audit (`audit_optic_lobe_foundation.py`, CPU, 2026-12-29)
- **JSON:** `results/arc5/audit_optic_lobe_foundation.json`
- **Verdict:** **`PASS`**
- **Key Findings:**
  - `FlyWire v783` (`min_w = 1` intact) contains the full bilateral optic lobe (`77,541` optic + `8,038` visual projection neurons, 100% with 3D EM coordinates): `LPLC2=210`, `LC4=104`, `LC6=125`, `LC16=151`, `DNp01=2`, `DNp09=2`, `T4a–d=6,241`, `T5a–d=6,005`.
  - **Raw `R1–6` NT defect:** `8,452` `R1–6` cells are labeled `5,343 ACh / 1,675 Glut` instead of `100% histamine (-1)`.
  - **Optic-lobe "tiny hairs" warning:** `T5 → LPLC2` has `91.3%` edges (`76.6%` syn, med `2.0`) `< 5` syn; `T4 → LPLC2` has `93.6%` edges (`81.7%` syn, med `2.0`) `< 5` syn — `min_w = 5.0` must NEVER be applied inside the optic lobe.
  - **Verified `DN` chemical input atlas:** `DNp01` (GF) #1 `LPLC2 (+1,080)` / #2 `LC4 (+805)`; `DNp09` (Freeze) #1 `LC9 (+1,251)` / #2 `LC31a (+763)` (whereas `LPLC2 → DNp09 = +64`, `LC4 → DNp09 = 0`).
  - **Synapse-propagated left-eye `L2/L3 → Tm → T5` `(u, v)` retinotopy (`3,007 / 3,009 = 99.93%` mapped):**
    - `T5a`: `741/741` (`both=738`), `corr_u=+0.978`, `fast−Tm9=(-0.00504, +0.01797)`
    - `T5b`: `753/753` (`both=751`), `corr_u=+0.974`, `fast−Tm9=(+0.00804, +0.01745)`
    - `T5c`: `773/775` (`both=769`), `corr_u=+0.975`, `fast−Tm9=(-0.01665, +0.02577)`
    - `T5d`: `740/740` (`both=738`), `corr_u=+0.979`, `fast−Tm9=(+0.02557, +0.01426)`
  - `MaleCNS v1.0` includes both complete optic lobes with built-in hexagonal ommatidium coordinates (`assignedOlHex1/2`).

---

## Stage 1 (`G_5_1a–d`) — Downstream Looming "Alarm Bells" & Odor Conflict (`exp_a5_01_alarm_bells_and_conflict.py`, `649.1 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_01_alarm_bells_and_conflict.json` & `.png`
- **Verdict:** **`4/4 ALL_PASS`** (`G_5_1a=True, G_5_1b=True, G_5_1c=True, G_5_1d=True`) — **pure chemical synapses, zero `ShakB` fudging, zero shortcuts!**
- **Part A (150 Hz Left-Eye VPNs, `B=48, N=8/arm`):**
  - `Baseline`: `DNp01_L=0.0, DNp09_L=0.0, DNp04_L=0.0, DNp06=0.0/0.0, DNa02(L−R)=+0.0, MDN_R=0.0 Hz`.
  - `LPLC2_L` (size): `DNp01_L=169.9, DNp04_L=213.4, DNp06_L/R=1.0/82.9, DNa02(L−R)=−36.4 Hz` (hard contralateral rightward escape turn).
  - `LC4_L` (speed): `DNp01_L=125.9, DNp04_L=273.4, DNp06_L/R=0.0/58.2, DNa02(L−R)=−12.8 Hz`.
  - `LPLC2_L+LC4_L` (summation): **`DNp01_L=229.9 Hz` (`p=3.59e-15, d=+128.40`)**, **`DNp04_L=314.2 Hz` (`p=1.76e-18, d=+381.49`)**, `DNp06_L/R=1.0/99.8, MDN_R=9.7 Hz`.
  - `LC9_L+LC31a_L` (Freeze): **`DNp09_L=196.6 Hz` (`p=1.78e-14, d=+102.15`)**, `DNp01_L=0.2, DNp04_L=0.0 Hz`, **ipsilateral** `DNp06_L/R=111.8/7.4, DNa02(L−R)=+40.4 Hz` *(unexpected real-wiring antagonism with `LPLC2/LC4`!)*.
  - `Full_Loom_L`: `DNp01_L=257.6, DNp09_L=195.5, DNp04_L=312.9, DNp06_L/R=113.1/131.5 (p=1.22e-8), DNa02(L−R)=−0.5, MDN_R=22.8 Hz`.
- **Part B (Left-Biased `LH_Odor1` Conflict + Memory & Reflex Safety, `keyed_local_mbon_pe_full_adapt`, `N=8/arm`):**
  - Pre-shadow `DNa02(L−R)`: `NoSh=+36.25 | Sh=+36.50 Hz`.
  - During shadow sweep: `NoSh=+29.75 | Sh=+0.25 Hz` (**`diff=−29.50 Hz, p=1.39e-5, d=−4.81`**).
  - Post-shadow recovery: `NoSh=+23.25 | Sh=+25.75 Hz`.
  - Trained `KC → MBON` recall `Pair(LH1−LH2)`: `NoSh=+0.3446 | Sh=+0.3510` (**`diff=+0.0064, p=0.764`** — zero corruption).
  - Final `MN9_L` Sugar / Bitter supp: `NoSh=111.4 Hz / 98.4% | Sh=113.1 Hz / 98.7%`.

---

## Stage 2a (`G_5_2a`) — Moving-Stripe Direction-Selectivity Gate (`exp_a5_02_moving_stripe_gate.py`, `654.6 s` GPU)
- **JSON / PNG:** `results/arc5/exp_a5_02_moving_stripe_gate.json` & `.png`
- **Verdict:** **`FAIL`** (`Arm B ≥ 0.20: 0/4`, `Arm B > A: 0/4`; small `T5a/T5b` `DSI = -0.125, p = 0.351` only in Arm B).
- **Exact Root Cause Identified (24 s CPU/GPU Layer Diagnostic — The Optic-Lobe Twin of Arc 1's `APL` Bug!):**
  - At `600 Hz L2/L3`, `Tm1/Tm2/Tm4` fired strongly (`53.8–78.5 Hz`), `Tm9` was weaker (`6.66 Hz`, `L3 → Tm9` med `15 syn` vs `L2 → Tm1` med `105 syn`), and **`T5a` was actively hyperpolarized `−6.11 mV` below rest (`0.00 Hz`)**.
  - Active presynaptic input proxy (`syn·Hz / T5a`): **`CT1 = −7,972.7` (full) / `−6,608.0` (bar)** vs **ALL excitatory `Tm1+Tm2+Tm4+Tm9` combined = `+3,697.6` (full) / `+1,414.0` (bar)**!
  - **Physical explanation:** Just like `APL` in the Mushroom Body, **`CT1` is a single giant electrically compartmentalized amacrine neuron** whose 1,000+ local boutons inhibit individual eye columns *locally* in vivo. In a point-LIF soma, `CT1` pools spikes across the entire visual field and broadcasts massive global inhibition onto every `T5` neuron simultaneously, blacking out the motion layer.
- **Next Stage Blueprint (Stage 2a-bis → 2b → 3):** Replace point-LIF global `CT1` with **column-local compartmentalized `CT1` inhibition** (retaining 100% real `v783` `Tm → CT1 → T5` column wiring — matching our `FullConnectomeGradedAPL` architectural pattern) + graded/higher-gain `L3 → Tm9` slow channel before re-running the Moving-Stripe Gate (`G_5_2a`), then proceed to Stage 2b (pixel-to-`LPLC2/LC4` loom) and Stage 3 (Predator vs Passing Cloud, `l/v` sweep, closed-loop Sugar-vs-Shadow).
