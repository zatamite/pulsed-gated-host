"""Independent local verifier for Volume 3 exp_v3_11 (CX PFL3 -> DNa02 R_in sweep).

Checks:
  1. AST hygiene across v3/experiments/exp_v3_11_cx_dna02_rin_sweep.py & export_v8_embodied_asset.py.
  2. Strict RFC-8259 finite JSON check on exp_v3_11_cx_dna02_rin_sweep.json & v3_embodied_traces_v8.json.
  3. Independent Welch/exact stat recomputation across ALL 36 stats in exp_v3_11 (max_rel_p_err < 1e-12).
  4. Zero edits to frozen Volume 1 (`src/`, `experiments/`, `results/`) and Volume 2 (`v2/`, `paper/`).
     (Note: `demo/web/` now carries the additive V3.3 `v8.0` tab explicitly requested by the user.)
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_RES = REPO_ROOT / "v3" / "results"
V8_ASSET = REPO_ROOT / "demo" / "web" / "public" / "assets" / "v3_embodied_traces_v8.json"
FORBIDDEN_CODE = (".backward(", "torch.optim", "autograd.grad", "requires_grad=True", "requires_grad_(True)")


def _reject(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant: {tok}")


def _is_fin(o: Any) -> bool:
    if isinstance(o, float):
        return math.isfinite(o)
    if isinstance(o, dict):
        return all(_is_fin(v) for v in o.values())
    if isinstance(o, list):
        return all(_is_fin(v) for v in o)
    return True


def main() -> None:
    report: dict[str, Any] = {}
    all_ok = True

    ast_bad = []
    for pf in (
        REPO_ROOT / "v3" / "experiments" / "exp_v3_11_cx_dna02_rin_sweep.py",
        REPO_ROOT / "v3" / "experiments" / "export_v8_embodied_asset.py",
    ):
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        for tok in FORBIDDEN_CODE:
            if tok in src:
                ast_bad.append(f"{pf.name}:{tok}")
    report["ast_hygiene"] = {"violations": ast_bad, "pass": len(ast_bad) == 0}
    if ast_bad:
        all_ok = False

    j_checks: dict[str, Any] = {}
    for p in (V3_RES / "exp_v3_11_cx_dna02_rin_sweep.json", V8_ASSET):
        txt = p.read_text(encoding="utf-8")
        d = json.loads(txt, parse_constant=_reject)
        ok = _is_fin(d)
        j_checks[p.name] = {"bytes": len(txt), "valid": ok}
        if not ok:
            all_ok = False
    report["json_checks"] = j_checks

    d11 = json.loads((V3_RES / "exp_v3_11_cx_dna02_rin_sweep.json").read_text(encoding="utf-8"), parse_constant=_reject)
    max_rel = 0.0
    n_st = 0
    for r in d11["runs"]:
        ca, s = r["arms"], r["stats"]
        for k, a_key, b_key, t_key in (
            ("s1_vs_unif", "Raw_DNa02", "FC2_UNIFORM", "s1_trials"),
            ("s1_vs_shuf", "Raw_DNa02", "FC2_SHUF", "s1_trials"),
            ("s1_vs_open", "Raw_DNa02", "Open_Loop", "s1_trials"),
            ("s2_vs_unif", "Raw_DNa02", "FC2_UNIFORM", "s2_trials"),
            ("s2_vs_shuf", "Raw_DNa02", "FC2_SHUF", "s2_trials"),
            ("s2_vs_open", "Raw_DNa02", "Open_Loop", "s2_trials"),
        ):
            xa = np.asarray(ca[a_key][t_key], dtype=np.float64)
            xb = np.asarray(ca[b_key][t_key], dtype=np.float64)
            if xa.std() == 0.0 and xb.std() == 0.0:
                p = 1.0 if np.allclose(xa, xb) else 0.0
            else:
                p = float(stats.ttest_ind(xa, xb, equal_var=False).pvalue)
            rp = abs(p - float(s[k]["p"])) / max(1e-300, float(s[k]["p"]), p) if (p > 0.0 or s[k]["p"] > 0.0) else 0.0
            max_rel = max(max_rel, rp)
            n_st += 1
    report["stats_recomputation"] = {"n_tests": n_st, "max_rel_p_err": max_rel, "pass": (n_st == 36 and max_rel < 1e-12)}
    if not report["stats_recomputation"]["pass"]:
        all_ok = False

    # Frozen Vol 1 & Vol 2 engine/experiment/result/paper check
    proc = subprocess.run(
        ["git", "diff", "--name-only", "00c48e6", "--", "src", "experiments", "results", "v2", "paper"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    report["frozen_science_diff"] = {"base": "00c48e6", "changed_files": changed, "pass": len(changed) == 0}
    if changed:
        all_ok = False

    report["all_passed"] = all_ok
    out_p = V3_RES / "v3_11_local_verify.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
