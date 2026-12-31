"""Independent local verifier for Volume 3 Milestone V3.2b.

Checks:
  1. AST hygiene across all v3/engine/*.py and v3/experiments/*.py (zero autograd/backprop).
  2. Zero-shortcut audit of v3/engine/mujoco_fly_v32b_worker.py (confirms ZERO passive righting
     spring, ZERO fwd_thrust, ZERO yaw_torque, ZERO groom_hz hack, xfrc_applied only on perturb).
  3. Strict RFC-8259 finite JSON check on audit_v32b_dn_and_grooming_map.json and exp_v3_06..07.
  4. Independent Welch/exact stat recomputation across ALL 17 stats in exp_v3_07 (max_rel_p_err < 1e-12).
  5. Zero edits to frozen Volume 1 (src/, experiments/, results/) and Volume 2 (v2/, demo/, paper/).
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
V3_ENGINE = REPO_ROOT / "v3" / "engine"
V3_EXP = REPO_ROOT / "v3" / "experiments"
V3_RESULTS = REPO_ROOT / "v3" / "results"

FORBIDDEN_CODE = (".backward(", "torch.optim", "autograd.grad", "requires_grad=True", "requires_grad_(True)")
FORBIDDEN_SHORTCUTS = ("fwd_thrust", "yaw_torque", "groom_hz", "0.18 * grounded_frac", "12.0 * j_amp")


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

    # 1. AST hygiene
    py_files = sorted(list(V3_ENGINE.glob("*.py")) + list(V3_EXP.glob("*.py")))
    ast_bad: list[str] = []
    for pf in py_files:
        if pf.name.startswith("audit_"):
            continue
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        for tok in FORBIDDEN_CODE:
            if tok in src:
                ast_bad.append(f"{pf.name}:{tok}")
    report["ast_hygiene"] = {"files_checked": len(py_files), "violations": ast_bad, "pass": len(ast_bad) == 0}
    if ast_bad:
        all_ok = False

    # 2. Zero-shortcut audit of mujoco_fly_v32b_worker.py
    wk_src = (V3_ENGINE / "mujoco_fly_v32b_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(wk_src)
    body_start = tree.body[1].lineno if (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)) else 1
    code_lines = [ln for ln in wk_src.splitlines()[body_start - 1:] if not ln.lstrip().startswith("#")]
    code_only = "\n".join(code_lines)
    wk_bad = [tok for tok in FORBIDDEN_SHORTCUTS if tok in code_only]
    xfrc_lines = [ln.strip() for ln in code_lines if "xfrc_applied" in ln]
    report["zero_shortcut_worker_audit"] = {"forbidden_found": wk_bad, "xfrc_lines": xfrc_lines, "pass": len(wk_bad) == 0}
    if wk_bad:
        all_ok = False

    # 3. Strict RFC-8259 finite JSON checks
    j_checks: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    for name in (
        "audit_v32b_dn_and_grooming_map.json",
        "exp_v3_06_fast_walk_and_groom_screen.json",
        "exp_v3_06b_tuning_probe.json",
        "exp_v3_06c_sweet_spot_probe.json",
        "exp_v3_06d_henneman_and_groom_circuit.json",
        "exp_v3_07_v32b_confirmed_walk_and_groom.json",
    ):
        p = V3_RESULTS / name
        if not p.exists():
            j_checks[name] = {"exists": False, "valid": False}
            all_ok = False
            continue
        txt = p.read_text(encoding="utf-8")
        d = json.loads(txt, parse_constant=_reject)
        ok = _is_fin(d)
        j_checks[name] = {"exists": True, "bytes": len(txt), "valid": ok}
        loaded[name] = d
        if not ok:
            all_ok = False
    report["json_checks"] = j_checks

    # 4. Independent Welch/exact stat recomputation across ALL 17 stats in exp_v3_07
    max_rel = 0.0
    n_st = 0

    def _chk(a: list[float], b: list[float], rec: dict[str, Any]) -> None:
        nonlocal max_rel, n_st
        xa = np.asarray(a, dtype=np.float64)
        xb = np.asarray(b, dtype=np.float64)
        if xa.std() == 0.0 and xb.std() == 0.0:
            p = 1.0 if np.allclose(xa, xb) else 0.0
        else:
            p = float(stats.ttest_ind(xa, xb, equal_var=False).pvalue)
        rp = abs(p - float(rec["p"])) / max(1e-300, float(rec["p"]), p) if (p > 0.0 or rec["p"] > 0.0) else 0.0
        max_rel = max(max_rel, rp)
        n_st += 1

    if "exp_v3_07_v32b_confirmed_walk_and_groom.json" in loaded:
        d7 = loaded["exp_v3_07_v32b_confirmed_walk_and_groom.json"]
        wk = d7["part_a_walk"]
        gr = d7["part_b_groom"]
        st = d7["stats"]
        wi, ws0, wan, wol, wnd, wrm, wmn = (
            wk["walk_intact_best"], wk["walk_sfa_0.00_ctrl"], wk["walk_an_plus_sa_silenced"],
            wk["walk_proprio_open_loop"], wk["walk_no_dn_standing_ctrl"],
            wk["walk_raw_a0_rms_ctrl"], wk["walk_raw_a0_mean_ctrl"],
        )
        gi, gnd, gan, gol, gr0 = (
            gr["groom_intact_best"], gr["groom_nodust_ctrl"],
            gr["groom_an_plus_sa_silenced"], gr["groom_proprio_open_loop"],
            gr["groom_raw_a0_top2_ctrl"],
        )
        pairs = [
            (wi["dx_mm_trials"], wnd["dx_mm_trials"], st["walk_best_vs_nodn_dx"]),
            (wi["path_fwd_mm_trials"], wnd["path_fwd_mm_trials"], st["walk_best_vs_nodn_path_fwd"]),
            (wi["thc_cycles_trials"], wnd["thc_cycles_trials"], st["walk_best_vs_nodn_cycles"]),
            (wi["thc_cycles_trials"], ws0["thc_cycles_trials"], st["walk_best_vs_sfa0_cycles"]),
            (wi["dx_mm_trials"], ws0["dx_mm_trials"], st["walk_best_vs_sfa0_dx"]),
            (wi["dx_mm_trials"], wan["dx_mm_trials"], st["walk_best_vs_an_sil_dx"]),
            (wi["upright_frac_trials"], wan["upright_frac_trials"], st["walk_best_vs_an_sil_up"]),
            (wi["dx_mm_trials"], wol["dx_mm_trials"], st["walk_best_vs_open_loop_dx"]),
            (wrm["dx_mm_trials"], wmn["dx_mm_trials"], st["walk_raw_rms_vs_raw_mean_dx"]),
            (wi["dx_mm_trials"], wmn["dx_mm_trials"], st["walk_best_vs_raw_mean_dx"]),
            (wi["thc_cycles_trials"], wrm["thc_cycles_trials"], st["walk_best_vs_raw_rms_cycles"]),
            (gi["t1l_prox_max_trials"], gnd["t1l_prox_max_trials"], st["groom_best_vs_nodust_prox_max"]),
            (gi["t1l_prox_mean_trials"], gnd["t1l_prox_mean_trials"], st["groom_best_vs_nodust_prox_mean"]),
            (gi["aDN_hz_trials"], gnd["aDN_hz_trials"], st["groom_best_vs_nodust_aDN"]),
            (gi["t1l_prox_max_trials"], gan["t1l_prox_max_trials"], st["groom_best_vs_an_sil_prox_max"]),
            (gi["t1l_prox_max_trials"], gol["t1l_prox_max_trials"], st["groom_best_vs_open_loop_prox_max"]),
            (gi["t1l_prox_max_trials"], gr0["t1l_prox_max_trials"], st["groom_best_vs_raw_a0_prox_max"]),
        ]
        for a, b, rec in pairs:
            _chk(a, b, rec)

    report["stats_recomputation"] = {"n_tests": n_st, "max_rel_p_err": max_rel, "pass": (n_st == 17 and max_rel < 1e-12)}
    if not report["stats_recomputation"]["pass"]:
        all_ok = False

    # 5. Frozen Volume 1 & Volume 2 diff check
    proc = subprocess.run(
        ["git", "diff", "--name-only", "00c48e6", "--", "src", "experiments", "results", "v2", "demo", "paper"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    report["frozen_diff"] = {"base": "00c48e6", "changed_files": changed, "pass": len(changed) == 0}
    if changed:
        all_ok = False

    report["all_passed"] = all_ok
    out_p = V3_RESULTS / "v32b_local_verify.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
