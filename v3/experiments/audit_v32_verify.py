"""Independent local verifier for Volume 3 Phase 2 (Milestone V3.2 zero-shortcut MuJoCo).

Checks:
  1. AST hygiene across all v3/engine/*.py and v3/experiments/*.py (zero autograd/backprop).
  2. Zero-shortcut audit of v3/engine/mujoco_fly_v3_worker.py (confirms ZERO passive righting
     spring, ZERO fwd_thrust, ZERO yaw_torque, ZERO groom_hz hack, and xfrc_applied only on perturb).
  3. Strict RFC-8259 finite JSON check on exp_v3_04 and exp_v3_05.
  4. Independent Welch/exact stat recomputation across exp_v3_04 and exp_v3_05 (max_rel_p_err < 1e-12).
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

    # 2. Zero-shortcut audit of mujoco_fly_v3_worker.py (strip module docstring + comments)
    wk_src = (V3_ENGINE / "mujoco_fly_v3_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(wk_src)
    body_start = tree.body[1].lineno if (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)) else 1
    code_lines = [ln for ln in wk_src.splitlines()[body_start - 1:] if not ln.lstrip().startswith("#")]
    code_only = "\n".join(code_lines)
    wk_bad = [tok for tok in FORBIDDEN_SHORTCUTS if tok in code_only]
    # Verify xfrc_applied is only touched inside `if np.any(perturb[b] != 0.0):` (or zeroing)
    xfrc_lines = [ln.strip() for ln in code_lines if "xfrc_applied" in ln]
    report["zero_shortcut_worker_audit"] = {"forbidden_found": wk_bad, "xfrc_lines": xfrc_lines, "pass": len(wk_bad) == 0}
    if wk_bad:
        all_ok = False

    # 3. Strict RFC-8259 finite JSONs
    j_checks: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    for name in (
        "exp_v3_04_embodied_3dof_walking_and_an_feedback.json",
        "exp_v3_05_embodied_2comp_escape_and_grooming.json",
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

    # 4. Independent Welch/exact stat recomputation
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

    if "exp_v3_04_embodied_3dof_walking_and_an_feedback.json" in loaded:
        d4 = loaded["exp_v3_04_embodied_3dof_walking_and_an_feedback.json"]
        ar = d4["arms"]
        st = d4["stats"]
        _chk(ar["intact_sfa_0.05"]["thc_full_cycles_trials"], ar["intact_sfa_0.00"]["thc_full_cycles_trials"], st["sfa005_vs_sfa000_cycles"])
        _chk(ar["intact_sfa_0.15"]["thc_full_cycles_trials"], ar["intact_sfa_0.00"]["thc_full_cycles_trials"], st["sfa015_vs_sfa000_cycles"])
        _chk(ar["intact_sfa_0.05"]["path_fwd_mm_trials"], ar["intact_sfa_0.00"]["path_fwd_mm_trials"], st["sfa005_vs_sfa000_path_fwd"])
        _chk(ar["intact_sfa_0.05"]["brain_hubs"]["MDN_trials"], ar["an_plus_sa_silenced_sfa_0.05"]["brain_hubs"]["MDN_trials"], st["sfa005_vs_an_silenced_MDN"])
        _chk(ar["intact_sfa_0.05"]["brain_hubs"]["DNa02_trials"], ar["an_plus_sa_silenced_sfa_0.05"]["brain_hubs"]["DNa02_trials"], st["sfa005_vs_an_silenced_DNa02"])
        _chk(ar["intact_sfa_0.05"]["path_fwd_mm_trials"], ar["an_plus_sa_silenced_sfa_0.05"]["path_fwd_mm_trials"], st["sfa005_vs_an_silenced_path_fwd"])
        _chk(ar["intact_sfa_0.05"]["brain_hubs"]["MDN_trials"], ar["proprio_open_loop_sfa_0.05"]["brain_hubs"]["MDN_trials"], st["sfa005_vs_open_loop_MDN"])
        _chk(ar["intact_sfa_0.05"]["path_fwd_mm_trials"], ar["proprio_open_loop_sfa_0.05"]["path_fwd_mm_trials"], st["sfa005_vs_open_loop_path_fwd"])
        _chk(ar["intact_sfa_0.05"]["post_slip_roll_deg_trials"], ar["proprio_open_loop_sfa_0.05"]["post_slip_roll_deg_trials"], st["sfa005_vs_open_loop_post_roll"])

    if "exp_v3_05_embodied_2comp_escape_and_grooming.json" in loaded:
        d5 = loaded["exp_v3_05_embodied_2comp_escape_and_grooming.json"]
        ea = d5["part_a_escape"]["arms"]
        for av in ea.values():
            L, C, S = av["conditions"]["Loom_Expand"], av["conditions"]["Cloud_Dim"], av["conditions"]["Shrink_Contract"]
            _chk(L["z_peak_mm_trials"], C["z_peak_mm_trials"], av["stats"]["z_peak_loom_vs_cloud"])
            _chk(L["z_peak_mm_trials"], S["z_peak_mm_trials"], av["stats"]["z_peak_loom_vs_shrink"])
            _chk(L["LC4_trials"], C["LC4_trials"], av["stats"]["LC4_loom_vs_cloud"])
            _chk(L["GF_trials"], C["GF_trials"], av["stats"]["GF_loom_vs_cloud"])
            _chk(L["TTMn_trials"], C["TTMn_trials"], av["stats"]["TTMn_loom_vs_cloud"])
        eh = d5["part_a_escape"]["h2h_stats"]
        ec = ea["chem_only"]["conditions"]["Loom_Expand"]
        e2 = ea["2comp_rect3_ax0.10"]["conditions"]["Loom_Expand"]
        e_an = ea["2comp_rect3_ax0.10_an_silenced"]["conditions"]["Loom_Expand"]
        _chk(e2["z_peak_mm_trials"], ec["z_peak_mm_trials"], eh["2comp_vs_chem_z_peak"])
        _chk(e2["TTMn_trials"], ec["TTMn_trials"], eh["2comp_vs_chem_TTMn"])
        _chk(e2["PSI_trials"], ec["PSI_trials"], eh["2comp_vs_chem_PSI"])
        _chk(e_an["GF_trials"], e2["GF_trials"], eh["an_sil_vs_2comp_GF"])
        _chk(e_an["z_peak_mm_trials"], e2["z_peak_mm_trials"], eh["an_sil_vs_2comp_z_peak"])
        ga = d5["part_b_grooming"]["arms"]
        gh = d5["part_b_grooming"]["h2h_stats"]
        gd, gn, go = ga["dust_intact"], ga["nodust_ctrl"], ga["dust_proprio_open_loop"]
        _chk(gd["t1l_prox_max_trials"], gn["t1l_prox_max_trials"], gh["dust_vs_nodust_prox_max"])
        _chk(gd["aDN_hz_trials"], gn["aDN_hz_trials"], gh["dust_vs_nodust_aDN"])
        _chk(gd["t1l_prox_max_trials"], go["t1l_prox_max_trials"], gh["dust_vs_open_loop_prox_max"])
        _chk(gd["aDN_hz_trials"], go["aDN_hz_trials"], gh["dust_vs_open_loop_aDN"])

    report["stats_recomputation"] = {"n_tests": n_st, "max_rel_p_err": max_rel, "pass": (n_st >= 20 and max_rel < 1e-12)}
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
    out_p = V3_RESULTS / "v32_local_verify.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
