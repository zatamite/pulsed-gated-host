"""Independent local verifier for Volume 3 V3.2c (`exp_v3_12`, `exp_v3_13`, `exp_v3_14`).

Checks:
  1. AST hygiene & zero backprop / zero thorax shortcut checks across V3.2c engine & experiment files.
  2. Strict RFC-8259 finite JSON checks on `exp_v3_12..14` + `v3_embodied_traces_v8.json`.
  3. 100% Welch/exact stat recomputation across ALL stats in `exp_v3_12`, `exp_v3_13`, `exp_v3_14`.
  4. Frozen Volume 1/2 science diff check against `00c48e6`.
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


def _welch_p(xa: list[float], xb: list[float]) -> float:
    a = np.asarray(xa, dtype=np.float64)
    b = np.asarray(xb, dtype=np.float64)
    if a.std() == 0.0 and b.std() == 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def main() -> None:
    report: dict[str, Any] = {}
    all_ok = True

    # 1. AST hygiene
    ast_bad = []
    check_files = [
        REPO_ROOT / "v3" / "engine" / "mujoco_fly_v32c_worker.py",
        REPO_ROOT / "v3" / "engine" / "embodied_fly_v32c.py",
        REPO_ROOT / "v3" / "engine" / "test_v32c_escape_muscle.py",
        REPO_ROOT / "v3" / "experiments" / "exp_v3_12_counterbalanced_cx_swap.py",
        REPO_ROOT / "v3" / "experiments" / "exp_v3_13_preadapted_v32b_escape.py",
        REPO_ROOT / "v3" / "experiments" / "exp_v3_14_fast_canonical_walking.py",
    ]
    for pf in check_files:
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        for tok in FORBIDDEN_CODE:
            if tok in src:
                ast_bad.append(f"{pf.name}:{tok}")
    # Zero thorax shortcut check in v32c worker
    w_src = (REPO_ROOT / "v3" / "engine" / "mujoco_fly_v32c_worker.py").read_text(encoding="utf-8")
    for bad_sc in ("fwd_thrust", "yaw_torque", "groom_hz", "righting_spring"):
        if bad_sc in w_src:
            ast_bad.append(f"mujoco_fly_v32c_worker.py:{bad_sc}")
    report["ast_hygiene"] = {"n_files": len(check_files), "violations": ast_bad, "pass": len(ast_bad) == 0}
    if ast_bad:
        all_ok = False

    # 2. Strict RFC-8259 JSONs
    j_checks: dict[str, Any] = {}
    targets = [
        V3_RES / "exp_v3_12_counterbalanced_cx_swap.json",
        V3_RES / "exp_v3_13_preadapted_v32b_escape.json",
        V3_RES / "exp_v3_14_fast_canonical_walking.json",
        V8_ASSET,
    ]
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        d = json.loads(txt, parse_constant=_reject)
        ok = _is_fin(d)
        j_checks[p.name] = {"bytes": len(txt), "valid": ok}
        if not ok:
            all_ok = False
    report["json_checks"] = j_checks

    # 3. Welch/exact stat recomputation across ALL 3 JSONs
    n_st = 0
    max_rel = 0.0

    def chk(xa, xb, p_rep):
        nonlocal n_st, max_rel
        p = _welch_p(xa, xb)
        pr = float(p_rep)
        rp = abs(p - pr) / max(1e-300, pr, p) if (p > 0.0 or pr > 0.0) else 0.0
        max_rel = max(max_rel, rp)
        n_st += 1

    # exp_v3_12
    d12 = json.loads((V3_RES / "exp_v3_12_counterbalanced_cx_swap.json").read_text(encoding="utf-8"), parse_constant=_reject)
    for r in d12["runs"]:
        ca, s = r["arms"], r["stats"]
        for k, ak, bk, tk in (
            ("s1_vs_unif", "Raw_DNa02", "FC2_UNIFORM", "s1_trials"),
            ("s1_vs_shuf", "Raw_DNa02", "FC2_SHUF", "s1_trials"),
            ("s1_vs_open", "Raw_DNa02", "Open_Loop", "s1_trials"),
            ("s2_vs_unif", "Raw_DNa02", "FC2_UNIFORM", "s2_trials"),
            ("s2_vs_shuf", "Raw_DNa02", "FC2_SHUF", "s2_trials"),
            ("s2_vs_open", "Raw_DNa02", "Open_Loop", "s2_trials"),
        ):
            chk(ca[ak][tk], ca[bk][tk], s[k]["p"])

    # exp_v3_13
    d13 = json.loads((V3_RES / "exp_v3_13_preadapted_v32b_escape.json").read_text(encoding="utf-8"), parse_constant=_reject)
    for arm in d13["arms"].values():
        L, C, S = arm["conditions"]["Loom_Expand"], arm["conditions"]["Cloud_Dim"], arm["conditions"]["Shrink_Contract"]
        st = arm["stats"]
        chk(L["z_peak_mm_trials"], C["z_peak_mm_trials"], st["z_peak_loom_vs_cloud"]["p"])
        chk(L["z_peak_mm_trials"], S["z_peak_mm_trials"], st["z_peak_loom_vs_shrink"]["p"])
        chk(L["air_ms_trials"], C["air_ms_trials"], st["air_ms_loom_vs_cloud"]["p"])
        chk(L["air_ms_trials"], S["air_ms_trials"], st["air_ms_loom_vs_shrink"]["p"])
        chk(L["LC4_trials"], C["LC4_trials"], st["LC4_loom_vs_cloud"]["p"])
        chk(L["GF_trials"], C["GF_trials"], st["GF_loom_vs_cloud"]["p"])
        chk(L["GF_trials"], S["GF_trials"], st["GF_loom_vs_shrink"]["p"])
        chk(L["TTMn_trials"], C["TTMn_trials"], st["TTMn_loom_vs_cloud"]["p"])
        chk(L["TTMn_trials"], S["TTMn_trials"], st["TTMn_loom_vs_shrink"]["p"])
        chk(L["PSI_trials"], C["PSI_trials"], st["PSI_loom_vs_cloud"]["p"])
    ec = d13["arms"]["chem_only_a0"]["conditions"]["Loom_Expand"]
    e0 = d13["arms"]["2comp_rect3_ax0.10_a0"]["conditions"]["Loom_Expand"]
    e6 = d13["arms"]["2comp_rect3_ax0.10_a60"]["conditions"]["Loom_Expand"]
    ea = d13["arms"]["2comp_rect3_ax0.10_an_sil_a0"]["conditions"]["Loom_Expand"]
    h = d13["h2h_stats"]
    chk(e0["z_peak_mm_trials"], ec["z_peak_mm_trials"], h["2comp_a0_vs_chem_z_peak"]["p"])
    chk(e0["TTMn_trials"], ec["TTMn_trials"], h["2comp_a0_vs_chem_TTMn"]["p"])
    chk(e0["PSI_trials"], ec["PSI_trials"], h["2comp_a0_vs_chem_PSI"]["p"])
    chk(e6["z_peak_mm_trials"], e0["z_peak_mm_trials"], h["a60_vs_a0_z_peak"]["p"])
    chk(e6["TTMn_trials"], e0["TTMn_trials"], h["a60_vs_a0_TTMn"]["p"])
    chk(ea["GF_trials"], e0["GF_trials"], h["an_sil_vs_a0_GF"]["p"])
    chk(ea["TTMn_trials"], e0["TTMn_trials"], h["an_sil_vs_a0_TTMn"]["p"])
    chk(ea["z_peak_mm_trials"], e0["z_peak_mm_trials"], h["an_sil_vs_a0_z_peak"]["p"])

    # exp_v3_14
    d14 = json.loads((V3_RES / "exp_v3_14_fast_canonical_walking.json").read_text(encoding="utf-8"), parse_constant=_reject)
    cf = d14["part_b_confirm"]
    ci = cf["walk_canon_intact"]
    cnd = cf["walk_canon_no_dn_ctrl"]
    cs0 = cf["walk_canon_sfa0_ctrl"]
    can = cf["walk_canon_an_sil"]
    col = cf["walk_canon_open_loop"]
    craw = cf["walk_canon_raw_a0_ctrl"]
    st14 = d14["stats"]
    chk(ci["dx_mm_trials"], cnd["dx_mm_trials"], st14["canon_vs_nodn_dx"]["p"])
    chk(ci["path_fwd_mm_trials"], cnd["path_fwd_mm_trials"], st14["canon_vs_nodn_path_fwd"]["p"])
    chk(ci["thc_cycles_trials"], cnd["thc_cycles_trials"], st14["canon_vs_nodn_cycles"]["p"])
    chk(ci["thc_cycles_trials"], cs0["thc_cycles_trials"], st14["canon_vs_sfa0_cycles"]["p"])
    chk(ci["dx_mm_trials"], cs0["dx_mm_trials"], st14["canon_vs_sfa0_dx"]["p"])
    chk(ci["dx_mm_trials"], can["dx_mm_trials"], st14["canon_vs_an_sil_dx"]["p"])
    chk(ci["upright_frac_trials"], can["upright_frac_trials"], st14["canon_vs_an_sil_up"]["p"])
    chk(ci["dx_mm_trials"], col["dx_mm_trials"], st14["canon_vs_open_loop_dx"]["p"])
    chk(ci["dx_mm_trials"], craw["dx_mm_trials"], st14["canon_vs_raw_a0_dx"]["p"])

    report["stats_recomputation"] = {"n_tests": n_st, "max_rel_p_err": max_rel, "pass": (max_rel < 1e-12)}
    if not report["stats_recomputation"]["pass"]:
        all_ok = False

    # 4. Frozen Volume 1/2 science diff
    proc = subprocess.run(
        ["git", "diff", "--name-only", "00c48e6", "--", "src", "experiments", "results", "v2", "paper"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    report["frozen_science_diff"] = {"base": "00c48e6", "changed_files": changed, "pass": len(changed) == 0}
    if changed:
        all_ok = False

    report["all_passed"] = all_ok
    out_p = V3_RES / "v32c_local_verify.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
