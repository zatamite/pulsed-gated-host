# `experiments/sandbox/` — Parallel Hypothesis Sandbox

Use this isolated directory to test exploratory combinations of the modular PGHH plugins without altering mainline logs (`PGHH_Master_Lab_Log.md`) or mainline experiments (`exp00`–`exp02b`).

## Rules
1. Write all sandbox outputs strictly to `results/sandbox/<experiment_name>/` (never overwrite `results/exp0*.json` or `PGHH_Master_Lab_Log.md`).
2. Keep the 4-rule Anti-Cheating Lab Charter intact: `@torch.no_grad()`, real FlyWire `v630`/`v783` tables only, log real GPU numbers, Windows-safe `pathlib.Path` + `encoding="utf-8"`.
3. Only promote a sandbox idea into mainline once it beats the baseline on every relevant Pass Gate.

## Composable Plugin Template

```python
from pathlib import Path
from src.connectome import load_flywire_connectome, select_recurrent_plastic_mask, split_connectome
from src.neurons import LIFParams, LIFSimulator
from src.plasticity import STDPParams, UngatedThreeFactorSTDP
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.gating import GateParams, BatchedGateBank

conn = load_flywire_connectome(Path("data/flywire/verified_ids.json"), device="cuda")
mask, sel_info = select_recurrent_plastic_mask(conn, seed_neuron_indices=..., max_edges=200_000)
W_frozen, plastic = split_connectome(conn, mask, batch_size=4, device="cuda")

sim = LIFSimulator(conn.n_neurons, batch_size=4, W_csr=W_frozen, plastic_edges=plastic, device="cuda")
stdp = UngatedThreeFactorSTDP(plastic, conn.n_neurons, etas=[0.0, 1e-4, 1e-3, 1e-2],
                              params=STDPParams(mode="soft_bound", bound_mult=2.5))
homeo = HomeostaticBank(plastic, conn.n_neurons, lane_modes=["both"] * 4,
                        params=HomeostasisParams(r_cap=200.0, alpha_norm=0.5))
gates = BatchedGateBank(conn.n_neurons, lane_policies=["always_on", "pe_gate", "pe_pulsed", "pe_pulsed"],
                        params=GateParams(pe_thresh=0.35, k_pe=6.0), device="cuda")

# Inside simulation step loop:
# spk = sim.step(poi_idx, poi_probs)
# g_post = gates.step(spk, t_ms=t_ms)
# stdp.update(spk, mod_signal=1.0, t_ms=t_ms, gate_post=g_post)
# homeo.update_rates(spk)
# homeo.apply(step + 1, diverged_lanes=stdp._diverged)
```
