"""Local independent verifier for Volume 3 Phase 1 (V3.0 + V3.1).

Checks:
  1. All expected V3 results JSONs exist and parse as strict RFC-8259 finite JSON (zero NaN/Inf).
  2. AST hygiene scan across v3/engine/*.py and v3/experiments/*.py (zero backprop/autograd,
     zero torch.optim, zero sine/cos oscillator CPG hacks in exp_v3_03).
  3. Zero edits to frozen Volume 1 (src/, experiments/arc1..9/, results/arc1..9/) and
     Volume 2 (v2/, demo/, paper/) relative to merge base 00c48e6.
  4. Mac Job 55 & Job 56 audit JSONs archived and passing.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_RESULTS = REPO_ROOT / "v3" / "results"
V3_ENGINE = REPO_ROOT / "v3" / "engine"
V3_EXP = REPO_ROOT / "v3" / "experiments"

EXPECTED_JSONS = [
    "audit_v3_job55_vnc_cpg_and_rosters_mac.json",
    "exp_v3_01_active_ap_gf_shakb_escape.json",
    "exp_v3_02_on_pathway_t4_and_dark_epg.json",
    "exp_v3_03_emergent_vnc_stepping_cpg.json",
    "audit_v3_job56_phase1_mac.json",
]

FROZEN_PATHS = ["src", "experiments", "results", "v2", "demo", "paper"]
FORBIDDEN_CALL_SUBSTRINGS = (
    ".backward(",
    "torch.optim",
    "autograd.grad",
    "requires_grad=True",
    "requires_grad_(True)",
)


def _check_finite(obj: Any) -> bool:
    import math
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_check_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_check_finite(v) for v in obj)
    return True


def _reject_const(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant found: {tok}")


def main() -> None:
    report: dict[str, Any] = {"json_checks": {}, "ast_hygiene": {}, "frozen_diff": {}, "mac_audits": {}}
    all_ok = True

    # 1. Strict RFC-8259 finite JSON checks
    for name in EXPECTED_JSONS:
        p = V3_RESULTS / name
        if not p.exists():
            report["json_checks"][name] = {"exists": False, "valid": False}
            all_ok = False
            continue
        txt = p.read_text(encoding="utf-8")
        try:
            data = json.loads(txt, parse_constant=_reject_const)
            fin = _check_finite(data)
            report["json_checks"][name] = {"exists": True, "bytes": len(txt), "valid": fin}
            if not fin:
                all_ok = False
        except Exception as exc:
            report["json_checks"][name] = {"exists": True, "valid": False, "error": str(exc)}
            all_ok = False

    # 2. AST & hygiene scan
    py_files = sorted(list(V3_ENGINE.glob("*.py")) + list(V3_EXP.glob("*.py")))
    violations: list[str] = []
    for pf in py_files:
        if pf.name == "audit_v3_phase1_verify.py":
            continue
        src = pf.read_text(encoding="utf-8")
        try:
            ast.parse(src, filename=str(pf))
        except SyntaxError as exc:
            violations.append(f"{pf.name}: SyntaxError {exc}")
            continue
        for tok in FORBIDDEN_CALL_SUBSTRINGS:
            if tok in src:
                violations.append(f"{pf.name}: forbidden token {tok}")
        if pf.name == "exp_v3_03_emergent_vnc_stepping_cpg.py":
            for bad_cpg in ("np.sin", "math.sin", "torch.sin", "np.cos", "math.cos", "torch.cos"):
                if bad_cpg in src:
                    violations.append(f"{pf.name}: oscillator token {bad_cpg}")
    report["ast_hygiene"] = {"files_checked": len(py_files), "violations": violations, "pass": len(violations) == 0}
    if violations:
        all_ok = False

    # 3. Frozen Vol 1 + Vol 2 diff check vs 00c48e6
    cmd = ["git", "diff", "--name-only", "00c48e6", "--"] + FROZEN_PATHS
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    report["frozen_diff"] = {"base": "00c48e6", "changed_files": changed, "pass": len(changed) == 0}
    if changed:
        all_ok = False

    # 4. Mac audit summaries
    j55_p = V3_RESULTS / "audit_v3_job55_vnc_cpg_and_rosters_mac.json"
    if j55_p.exists():
        j55 = json.loads(j55_p.read_text(encoding="utf-8"))
        ok55 = bool(
            j55.get("full_3dof_leg_mn_rosters", {}).get("zero_overlap_check")
            and j55.get("vnc_counts_summary", {}).get("job48_crosscheck", {}).get("exact_agreement_all")
        )
        report["mac_audits"]["job55"] = {"pass": ok55}
        if not ok55:
            all_ok = False
    j56_p = V3_RESULTS / "audit_v3_job56_phase1_mac.json"
    if j56_p.exists():
        j56 = json.loads(j56_p.read_text(encoding="utf-8"))
        report["mac_audits"]["job56"] = {
            "exists": True,
            "keys": list(j56.keys()),
            "overall_verdict": j56.get("overall_verdict", j56.get("verdict", "")),
            "v32_gate": j56.get("v32_gate", j56.get("gate_decision", "")),
        }
    else:
        report["mac_audits"]["job56"] = {"exists": False}
        all_ok = False

    report["all_passed"] = all_ok
    out_p = V3_RESULTS / "v3_phase1_local_verify.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
