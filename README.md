# pulsed-gated-host (`PGHH v2.0`)

Computational neuroscience falsification lab testing the **Pulsed Gated-Host Hypothesis (PGHH v2.0)** on the full adult *Drosophila* connectome (FlyWire, Shiu et al. 2024) using pure PyTorch CUDA sparse matrix-matrix (`SpMM`) simulation.

- **GitHub Repository (Private):** `https://github.com/zatamite/pulsed-gated-host`
- **NotebookLM Workspace:** [Pulsed Gated-Host Connectome Research (PGHH v2.0)](https://notebook.google.com/notebook/b011a16d-eb46-4282-a3a0-4eab50f92b7e)
- **Master Lab Log:** [PGHH_Master_Lab_Log.md](PGHH_Master_Lab_Log.md)
- **Formal Theory:** [THEORY.md](THEORY.md)

## Non-Negotiable Anti-Cheating Lab Charter

1. **Zero Hidden Backprop:** No `loss.backward()` or PyTorch autograd anywhere on connectome weights. All simulation loops execute under `@torch.no_grad()`.
2. **No Fake FlyWire Data:** Real published FlyWire connectivity and completeness tables are fetched from `https://github.com/philshiu/Drosophila_brain_model`. Any download failure exits loudly with manual instructions. A separate `--synthetic-smoke-test` CLI flag exists strictly for tensor-shape checks and labels all output as synthetic.
3. **Log Real Numbers Only:** Every metric in `PGHH_Master_Lab_Log.md` and `results/*.json` comes directly from executed GPU runs. Failed gates are logged honestly as `FAIL`.
4. **Windows-Safe Python:** All file I/O uses `pathlib.Path` and explicit `encoding="utf-8"`.

## Repository Layout

```text
pulsed-gated-host/
├── README.md
├── THEORY.md
├── PGHH_Master_Lab_Log.md
├── requirements.txt
├── .gitignore
├── data/
│   └── .gitkeep
├── scripts/
│   ├── download_flywire.py
│   └── sync_master_log.py
├── src/
│   ├── __init__.py
│   ├── connectome.py
│   ├── neurons.py
│   └── plasticity.py
├── experiments/
│   ├── exp00_dry_riverbed.py
│   └── exp01_erosion.py
└── results/
    └── .gitkeep
```

## 5-Phase Falsification Roadmap

| Phase | Name | Purpose | Status |
|---|---|---|---|
| **Phase 0 (`v0.0`)** | The Dry Riverbed | Verify static FlyWire LIF connectome reproduces Shiu et al. (2024) sugar-evoked MN9 proboscis extension and bitter suppression on CUDA (`SpMM`). | Pending run |
| **Phase 1 (`v1.0`)** | Controlled Erosion | Unfreeze a targeted recurrent `PlasticEdgeSet` under ungated 3-factor STDP (`M(t) = 1.0`, no homeostasis, no upper clip) and confirm controlled destabilization vs frozen `eta = 0.0` control. | Pending run |
| **Phase 2 (`v2.0`)** | Homeostatic Banks | Add biologically grounded homeostatic / synaptic scaling stabilizers to test whether activity stays bounded without destroying stimulus selectivity. | Planned |
| **Phase 3 (`v3.0`)** | Pulsed PE Gating | Introduce prediction-error (`PE+ / PE-`) pulsed neuromodulatory gating of `M(t)` during associative odor/taste conditioning. | Planned |
| **Phase 4 (`v4.0`)** | Falsification & Stress | Long-horizon stability, distractors, reversal learning, and ablation of pulsed gating vs continuous wash. | Planned |

## Quick Start (Windows / RTX 5070 Ti 12 GB)

```powershell
# 1. Create virtual environment with CUDA 12.8 PyTorch (Blackwell sm_120)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Fetch real FlyWire connectome tables and verify neuron IDs
.\.venv\Scripts\python.exe scripts\download_flywire.py

# 3. Run Phase 0: The Dry Riverbed (batch_size=4 + B=1,4,8,16 scaling benchmark)
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py

# 4. Run Phase 1: Controlled Erosion (requires Phase 0 PASS)
.\.venv\Scripts\python.exe experiments\exp01_erosion.py
```

Smoke test (synthetic graph strictly for shape verification, never logged as FlyWire):

```powershell
.\.venv\Scripts\python.exe experiments\exp00_dry_riverbed.py --synthetic-smoke-test
```
