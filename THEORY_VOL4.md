# Volume 4 Theory & Pre-Registered Charter — Nonlinear 471-DN Optogenetic Atlas, `30 × 30` Conflict/Synergy Matrix & Unified Whole-Fly Behavior

**Status:** **MILESTONE `V4.0` IN PROGRESS (started 2026-12-31)**  
**Branch:** `volume-4` (cleanly branched from frozen Volume 3 / `v8.0` release `a74abd0`)  
**Frozen Earlier Volumes (DO NOT MODIFY):**
- **Volume 1 (`v6.0`):** `src/`, `experiments/arc1..9/`, `results/arc1..9/`
- **Volume 2 (`v7.0`):** `v2/`, `paper/`
- **Volume 3 (`v8.0`):** `v3/`, `demo/`
**Primary Connectome:** `MaleCNS v1.0` (`164,587` traced Brain+VNC neurons, FIB-SEM, `NT_HYGIENE min_w=1`)

---

## Why Volume 4 Starts With `V4.0` (The Nonlinear Optogenetic Atlas)
In Volume 3, a `7.89 s` linear CPU matrix (`v3_smart_capability_matrix.json`) proved that `V_inf_hi` / `E/I` separates `GO` from `FAIL` circuits (`AUROC = 0.767, p = 0.0130`) and found `324` untested bilateral DNs sitting in the biophysical sweet spot. However, static 2-hop linear sums cannot capture:
1. Nonlinear conductance shunting (`COBA` reversal-potential saturation),
2. `Slowpoke K_Ca` spike-frequency adaptation (`delta_g_sfa = 0.10`),
3. Active sub-threshold voltage (`V_m`) near `-45 mV` on silent hubs (`vPR6`, `Delta7`, `Mi1`), or
4. Pairwise nonlinear synergy / conflict (`R(i+j) - (R(i) + R(j) - R(base))`) across competing behaviors.

### Anti-Cheat Charter (Unchanged Across Volumes 1–4)
- Strictly `@torch.no_grad()`, zero backprop, zero per-edge weight edits, zero DC-offset subtraction, zero hand-coded CPGs or `if/else` action arbiters.
- Real published `MaleCNS v1.0` connectome (`CC BY 4.0`). Strict RFC-8259 finite JSON checkpoints (`allow_nan=False`).

---

## Milestone `V4.0` — Dual Concurrent Execution Plan
| Track | Hardware | Scope | Output |
|---|---|---|---|
| **Local Fast Atlas (`--mode local_fast`)** | PC RTX 5070 Ti (`16 GB`) | ALL `471` bilateral DNs + `58` canonical modules + `baseline` (`n_reps = 2`, `B = 128`, `800 ms`, `57` readouts incl. `36` leg MNs & `vPR6/Delta7/Mi1` `V_m`) | `v4/results/exp_v4_00_local_fast_atlas.json` |
| **Publishable Atlas (`--mode h100_publishable`)** | Colab H100 (`80 GB`, zero copy-paste) | **Part A:** ALL `471` DNs + `58` modules (`n_reps = 8`, Welch `p` & Cohen's `d` vs baseline) · **Part B:** `30 × 30` pairwise nonlinear conflict/synergy matrix (`435` unique pairs + `30` singles × `n_reps = 4`) | `exp_v4_00_h100_471dn_atlas.json` + `exp_v4_00_h100_30x30_pairs.json` |
