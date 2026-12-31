"""Independent local verifier for exp_v3_09 (Embodied V3.2b Escape) and exp_v3_10 (Whole-CNS R_in).

Checks:
  1. AST hygiene across all v3/engine/*.py and v3/experiments/*.py.
  2. Zero-shortcut worker audit of v3/engine/mujoco_fly_v32b_worker.py.
  3. Strict RFC-8259 finite JSON checks on exp_v3_09 and exp_v3_10.
  4. Independent Welch/exact stat recomputation across ALL stats in exp_v3_09 and exp_v3_10 (max_rel_p_err < 1e-12).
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

    wk_src = (V3_ENGINE / "mujoco_fly_v32b_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(wk_src)
    body_start = tree.body[1].lineno if (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)) else 1
    code_lines = [ln for ln in wk_src.splitlines()[body_start - 1:] if not ln.lstrip().startswith("#")]
    code_only = "\n".join(code_lines)
    wk_bad = [tok for tok in FORBIDDEN_SHORTCUTS if tok in code_only]
    report["zero_shortcut_worker_audit"] = {"forbidden_found": wk_bad, "pass": len(wk_bad) == 0}
    if wk_bad:
        all_ok = False

    j_checks: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    for name in (
        "exp_v3_09_embodied_v32b_escape.json",
        "exp_v3_10_whole_cns_rin_ceilings.json",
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

    if "exp_v3_09_embodied_v32b_escape.json" in loaded:
        d9 = loaded["exp_v3_09_embodied_v32b_escape.json"]
        ar = d9["arms"]
        for av in ar.values():
            L, C, S = av["conditions"]["Loom_Expand"], av["conditions"]["Cloud_Dim"], av["conditions"]["Shrink_Contract"]
            s = av["stats"]
            _chk(L["z_peak_mm_trials"], C["z_peak_mm_trials"], s["z_peak_loom_vs_cloud"])
            _chk(L["z_peak_mm_trials"], S["z_peak_mm_trials"], s["z_peak_loom_vs_shrink"])
            _chk(L["air_ms_trials"], C["air_ms_trials"], s["air_ms_loom_vs_cloud"])
            _chk(L["LC4_trials"], C["LC4_trials"], s["LC4_loom_vs_cloud"])
            _chk(L["GF_trials"], C["GF_trials"], s["GF_loom_vs_cloud"])
            _chk(L["TTMn_trials"], C["TTMn_trials"], s["TTMn_loom_vs_cloud"])
            _chk(L["PSI_trials"], C["PSI_trials"], s["PSI_loom_vs_cloud"])
            _chk(L["DLMn_ab_trials"], C["DLMn_ab_trials"], s["DLMn_ab_loom_vs_cloud"])
        h = d9["h2h_stats"]
        ec = ar["chem_only_sg0.05_a0"]["conditions"]["Loom_Expand"]
        e0 = ar["2comp_rect3_ax0.10_sg0.05_a0"]["conditions"]["Loom_Expand"]
        e6 = ar["2comp_rect3_ax0.10_sg0.05_a60"]["conditions"]["Loom_Expand"]
        ea = ar["2comp_rect3_ax0.10_an_sil_sg0.05_a0"]["conditions"]["Loom_Expand"]
        _chk(e0["z_peak_mm_trials"], ec["z_peak_mm_trials"], h["2comp_a0_vs_chem_z_peak"])
        _chk(e0["TTMn_trials"], ec["TTMn_trials"], h["2comp_a0_vs_chem_TTMn"])
        _chk(e0["PSI_trials"], ec["PSI_trials"], h["2comp_a0_vs_chem_PSI"])
        _chk(e6["z_peak_mm_trials"], e0["z_peak_mm_trials"], h["a60_vs_a0_z_peak"])
        _chk(e6["TTMn_trials"], e0["TTMn_trials"], h["a60_vs_a0_TTMn"])
        _chk(ea["GF_trials"], e0["GF_trials"], h["an_sil_vs_a0_GF"])
        _chk(ea["TTMn_trials"], e0["TTMn_trials"], h["an_sil_vs_a0_TTMn"])
        _chk(ea["z_peak_mm_trials"], e0["z_peak_mm_trials"], h["an_sil_vs_a0_z_peak"])

    if "exp_v3_10_whole_cns_rin_ceilings.json" in loaded:
        d10 = loaded["exp_v3_10_whole_cns_rin_ceilings.json"]
        for ep in d10["part_a_dark_epg"]:
            _chk(ep["cue"]["R_late_trials"], ep["nocue"]["R_late_trials"], ep["R_late_cue_vs_nocue"])
        for cl in d10["part_b_closed_loop_cx"]:
            ca, s = cl["arms"], cl["stats"]
            _chk(ca["Raw_DNa02"]["s1_trials"], ca["FC2_UNIFORM"]["s1_trials"], s["s1_vs_unif"])
            _chk(ca["Raw_DNa02"]["s1_trials"], ca["FC2_SHUF"]["s1_trials"], s["s1_vs_shuf"])
            _chk(ca["Raw_DNa02"]["s1_trials"], ca["Open_Loop"]["s1_trials"], s["s1_vs_open"])
            _chk(ca["Raw_DNa02"]["s2_trials"], ca["FC2_UNIFORM"]["s2_trials"], s["s2_vs_unif"])
            _chk(ca["Raw_DNa02"]["s2_trials"], ca["FC2_SHUF"]["s2_trials"], s["s2_vs_shuf"])
            _chk(ca["Raw_DNa02"]["s2_trials"], ca["Open_Loop"]["s2_trials"], s["s2_vs_open"])
        for sg in d10["part_c_courtship_vpr6"]:
            co, s = sg["conditions"], sg["stats"]
            _chk(co["P1_150Hz"]["vPR6"]["trials"], co["baseline"]["vPR6"]["trials"], s["P1_vs_base_vPR6"])
            _chk(co["P1_150Hz"]["dPR1"]["trials"], co["baseline"]["dPR1"]["trials"], s["P1_vs_base_dPR1"])
            _chk(co["P1_150Hz"]["wing_steering_MNs"]["trials"], co["baseline"]["wing_steering_MNs"]["trials"], s["P1_vs_base_wSteer"])
            _chk(co["P1_150Hz"]["vPR6"]["trials"], co["P1_150Hz_pIP10_sil"]["vPR6"]["trials"], s["P1_vs_pIP10sil_vPR6"])
            _chk(co["P1_150Hz"]["dPR1"]["trials"], co["P1_150Hz_pIP10_sil"]["dPR1"]["trials"], s["P1_vs_pIP10sil_dPR1"])
            _chk(co["P1_150Hz"]["wing_steering_MNs"]["trials"], co["P1_150Hz_pIP10_sil"]["wing_steering_MNs"]["trials"], s["P1_vs_pIP10sil_wSteer"])
        for on in d10["part_d_on_t4_motion"]:
            co, s = on["conditions"], on["stats"]
            _chk(co["Bright_CW"]["T4a_R_trials"], co["Bright_CCW"]["T4a_R_trials"], s["T4a_bright_cw_vs_ccw"])
            _chk(co["Bright_CW"]["T4b_R_trials"], co["Bright_CCW"]["T4b_R_trials"], s["T4b_bright_cw_vs_ccw"])
            _chk(co["Bright_CW"]["HS_RL_trials"], co["Bright_CCW"]["HS_RL_trials"], s["HS_bright_cw_vs_ccw"])

    report["stats_recomputation"] = {"n_tests": n_st, "max_rel_p_err": max_rel, "pass": (n_st == 92 and max_rel < 1e-12)}
    if not report["stats_recomputation"]["pass"]:
        all_ok = False

    proc = subprocess.run(
        ["git", "diff", "--name-only", "00c48e6", "--", "src", "experiments", "results", "v2", "demo", "paper"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    report["frozen_diff"] = {"base": "00c48e6", "changed_files": changed, "pass": len(changed) == 0}
    if changed:
        all_ok = False

    report["all_passed"] = all_ok
    out_p = V3_RESULTS / "v3_09_10_local_verify.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
