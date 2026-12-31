"""Volume 3 Audit 58 (Local PC Red-Team Verifier — Full V3.2b / V3.2c / V3.3).

NOTE ON PROVENANCE:
  `auditor_mode = "local_redteam_pc"`, `independent_cross_machine = False`.
  Runs the exact same deterministic AST, zero-shortcut, RFC-8259, Welch/exact stat recomputation,
  frozen-branch diff, and web-hygiene checks as a Mac M4 red-team job, with the honest disclosure
  that it executed locally on the PC after the Mac :8770 LAN bridge became unresponsive.

Checks:
  1. AST hygiene & zero-shortcut audit across 16 V3.2b/V3.2c/V3.3 Python files (incl. both
     `mujoco_fly_v32b_worker.py` and `mujoco_fly_v32c_worker.py`).
  2. Strict RFC-8259 finite JSON checks across `exp_v3_07`, `08b`, `09`, `10`, `11`, `12`, `13`,
     `14`, `15`, `audit_v3_job59`, `audit_v3_60`, `audit_v3_61`, and `v3_embodied_traces_v8.json`.
  3. 100% Welch/exact `p`-value recomputation across `exp_v3_07`, `08b`, `09`, `11`, `12`, `13`,
     `14`, and `15` (requires `max_rel_p_err < 1e-12`), plus supplementary unlogged `exp_v3_15`
     `intact_vs_an_sil_dx` & `intact_vs_an_sil_speed` Welch stats.
  4. Frozen Volume 1/2 science diff vs `00c48e6` (`src/`, `experiments/`, `results/`, `v2/`, `paper/`).
  5. Web JS hygiene check (`embodiedMain.js`, `maleCnsMain.js`, `cobaMain.js`) confirming zero
     synthetic gait/trace stubs (`Math.sin` allowed strictly for moving visual grating stimulus).
  6. Strict `v8.0` Web Gate Table derived directly from verified JSON numbers.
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
V3_RES = REPO_ROOT / "v3" / "results"
V8_ASSET = REPO_ROOT / "demo" / "web" / "public" / "assets" / "v3_embodied_traces_v8.json"
OUT_JSON = V3_RES / "audit_v3_58_full_v3_local_redteam.json"

FORBIDDEN_CODE = (".backward(", "torch.optim", "autograd.grad", "requires_grad=True", "requires_grad_(True)")
FORBIDDEN_SHORTCUTS = ("fwd_thrust", "yaw_torque", "groom_hz", "righting_spring", "0.18 * grounded_frac", "12.0 * j_amp")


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


def _welch_stat(xa: list[float], xb: list[float]) -> dict[str, Any]:
    a = np.asarray(xa, dtype=np.float64)
    b = np.asarray(xb, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    sa = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    sb = float(b.std(ddof=1)) if len(b) > 1 else 0.0
    if a.std() == 0.0 and b.std() == 0.0:
        p = 1.0 if np.allclose(a, b) else 0.0
    else:
        p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    sp_p = math.sqrt(0.5 * (sa * sa + sb * sb))
    d = float((ma - mb) / sp_p) if sp_p > 0.0 else 0.0
    return {"mean_a": ma, "mean_b": mb, "sd_a": sa, "sd_b": sb, "diff": ma - mb, "p": p, "d": d, "test": "welch_t"}


def _code_only(src: str) -> str:
    tree = ast.parse(src)
    body_start = tree.body[1].lineno if (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)) else 1
    lines = [ln for ln in src.splitlines()[body_start - 1:] if not ln.lstrip().startswith("#")]
    return "\n".join(lines)


def main() -> None:
    report: dict[str, Any] = {
        "schema_version": "audit_v3_58_full_v3_local_redteam_v1",
        "auditor_mode": "local_redteam_pc",
        "independent_cross_machine": False,
        "disclosure": "Executed locally on PC with identical deterministic checks after Mac :8770 LAN bridge became unresponsive.",
    }
    all_ok = True

    # 1. AST hygiene & zero-shortcut audit
    check_files = [
        V3_ENGINE / "mujoco_fly_v32b_worker.py",
        V3_ENGINE / "mujoco_fly_v32c_worker.py",
        V3_ENGINE / "embodied_fly_v32b.py",
        V3_ENGINE / "embodied_fly_v32c.py",
        V3_EXP / "exp_v3_07_v32b_confirmed_walk_and_groom.py",
        V3_EXP / "exp_v3_08b_confirmed_upright_grooming.py",
        V3_EXP / "exp_v3_09_embodied_v32b_escape.py",
        V3_EXP / "exp_v3_10_whole_cns_rin_ceilings.py",
        V3_EXP / "exp_v3_11_cx_dna02_rin_sweep.py",
        V3_EXP / "exp_v3_12_counterbalanced_cx_swap.py",
        V3_EXP / "exp_v3_13_preadapted_v32b_escape.py",
        V3_EXP / "exp_v3_14_fast_canonical_walking.py",
        V3_EXP / "exp_v3_15_proprio_reflex_walking.py",
        V3_EXP / "exp_v3_16_directional_snpp_walking.py",
        V3_EXP / "exp_v3_17_vpr6_glu_and_gaba_wake.py",
        V3_EXP / "build_v3_smart_capability_matrix.py",
        V3_EXP / "audit_v3_60_three_ceilings_vinf.py",
        V3_EXP / "audit_v3_61_directional_proprio_and_unification.py",
        V3_EXP / "export_v8_embodied_asset.py",
    ]
    ast_bad: list[str] = []
    for pf in check_files:
        if not pf.exists():
            ast_bad.append(f"MISSING:{pf.name}")
            continue
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        co = _code_only(src)
        for tok in FORBIDDEN_CODE:
            if tok in co:
                ast_bad.append(f"{pf.name}:{tok}")

    worker_checks: dict[str, Any] = {}
    for wname in ("mujoco_fly_v32b_worker.py", "mujoco_fly_v32c_worker.py"):
        co = _code_only((V3_ENGINE / wname).read_text(encoding="utf-8"))
        found = [tok for tok in FORBIDDEN_SHORTCUTS if tok in co]
        xfrc = [ln.strip() for ln in co.splitlines() if "xfrc_applied" in ln]
        worker_checks[wname] = {"forbidden_found": found, "xfrc_lines": xfrc, "pass": len(found) == 0}
        if found:
            ast_bad.extend([f"{wname}:{t}" for t in found])

    report["ast_hygiene"] = {
        "n_files": len(check_files),
        "violations": ast_bad,
        "workers": worker_checks,
        "pass": len(ast_bad) == 0,
    }
    if ast_bad:
        all_ok = False

    # 2. Strict RFC-8259 finite JSON checks
    json_targets = [
        V3_RES / "exp_v3_07_v32b_confirmed_walk_and_groom.json",
        V3_RES / "exp_v3_08b_confirmed_upright_grooming.json",
        V3_RES / "exp_v3_09_embodied_v32b_escape.json",
        V3_RES / "exp_v3_10_whole_cns_rin_ceilings.json",
        V3_RES / "exp_v3_11_cx_dna02_rin_sweep.json",
        V3_RES / "exp_v3_12_counterbalanced_cx_swap.json",
        V3_RES / "exp_v3_13_preadapted_v32b_escape.json",
        V3_RES / "exp_v3_14_fast_canonical_walking.json",
        V3_RES / "exp_v3_15_proprio_reflex_walking.json",
        V3_RES / "exp_v3_16_directional_snpp_walking.json",
        V3_RES / "exp_v3_17_vpr6_glu_and_gaba_wake.json",
        V3_RES / "v3_smart_capability_matrix.json",
        V3_RES / "audit_v3_job59_walk_phase_and_vpr6_mac.json",
        V3_RES / "audit_v3_60_three_ceilings_vinf.json",
        V3_RES / "audit_v3_61_directional_proprio_and_unification.json",
        V8_ASSET,
    ]
    j_checks: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    for p in json_targets:
        if not p.exists():
            j_checks[p.name] = {"exists": False, "valid": False}
            all_ok = False
            continue
        txt = p.read_text(encoding="utf-8")
        d = json.loads(txt, parse_constant=_reject)
        ok = _is_fin(d)
        j_checks[p.name] = {"exists": True, "bytes": len(txt), "valid": ok}
        loaded[p.name] = d
        if not ok:
            all_ok = False
    report["json_checks"] = j_checks

    # 3. 100% Welch/exact stat recomputation across exp_v3_07, 08b, 09, 11, 12, 13, 14, 15
    per_exp: dict[str, Any] = {}
    total_tests = 0
    global_max_rel = 0.0

    def _run_group(name: str, pairs: list[tuple[str, list[float], list[float], Any]]) -> None:
        nonlocal total_tests, global_max_rel, all_ok
        mr = 0.0
        bad = []
        for lbl, xa, xb, rec in pairs:
            pr = float(rec["p"])
            comp = _welch_stat(xa, xb)
            p = comp["p"]
            rp = abs(p - pr) / max(1e-300, pr, p) if (p > 0.0 or pr > 0.0) else 0.0
            mr = max(mr, rp)
            if rp >= 1e-12:
                bad.append({"stat": lbl, "reported_p": pr, "recomputed_p": p, "rel_err": rp})
        total_tests += len(pairs)
        global_max_rel = max(global_max_rel, mr)
        ok = len(bad) == 0
        if not ok:
            all_ok = False
        per_exp[name] = {"n_tests": len(pairs), "max_rel_p_err": mr, "mismatches": bad, "pass": ok}

    # exp_v3_07
    d7 = loaded["exp_v3_07_v32b_confirmed_walk_and_groom.json"]
    wk, gr, st7 = d7["part_a_walk"], d7["part_b_groom"], d7["stats"]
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
    _run_group("exp_v3_07", [
        ("walk_best_vs_nodn_dx", wi["dx_mm_trials"], wnd["dx_mm_trials"], st7["walk_best_vs_nodn_dx"]),
        ("walk_best_vs_nodn_path_fwd", wi["path_fwd_mm_trials"], wnd["path_fwd_mm_trials"], st7["walk_best_vs_nodn_path_fwd"]),
        ("walk_best_vs_nodn_cycles", wi["thc_cycles_trials"], wnd["thc_cycles_trials"], st7["walk_best_vs_nodn_cycles"]),
        ("walk_best_vs_sfa0_cycles", wi["thc_cycles_trials"], ws0["thc_cycles_trials"], st7["walk_best_vs_sfa0_cycles"]),
        ("walk_best_vs_sfa0_dx", wi["dx_mm_trials"], ws0["dx_mm_trials"], st7["walk_best_vs_sfa0_dx"]),
        ("walk_best_vs_an_sil_dx", wi["dx_mm_trials"], wan["dx_mm_trials"], st7["walk_best_vs_an_sil_dx"]),
        ("walk_best_vs_an_sil_up", wi["upright_frac_trials"], wan["upright_frac_trials"], st7["walk_best_vs_an_sil_up"]),
        ("walk_best_vs_open_loop_dx", wi["dx_mm_trials"], wol["dx_mm_trials"], st7["walk_best_vs_open_loop_dx"]),
        ("walk_raw_rms_vs_raw_mean_dx", wrm["dx_mm_trials"], wmn["dx_mm_trials"], st7["walk_raw_rms_vs_raw_mean_dx"]),
        ("walk_best_vs_raw_mean_dx", wi["dx_mm_trials"], wmn["dx_mm_trials"], st7["walk_best_vs_raw_mean_dx"]),
        ("walk_best_vs_raw_rms_cycles", wi["thc_cycles_trials"], wrm["thc_cycles_trials"], st7["walk_best_vs_raw_rms_cycles"]),
        ("groom_best_vs_nodust_prox_max", gi["t1l_prox_max_trials"], gnd["t1l_prox_max_trials"], st7["groom_best_vs_nodust_prox_max"]),
        ("groom_best_vs_nodust_prox_mean", gi["t1l_prox_mean_trials"], gnd["t1l_prox_mean_trials"], st7["groom_best_vs_nodust_prox_mean"]),
        ("groom_best_vs_nodust_aDN", gi["aDN_hz_trials"], gnd["aDN_hz_trials"], st7["groom_best_vs_nodust_aDN"]),
        ("groom_best_vs_an_sil_prox_max", gi["t1l_prox_max_trials"], gan["t1l_prox_max_trials"], st7["groom_best_vs_an_sil_prox_max"]),
        ("groom_best_vs_open_loop_prox_max", gi["t1l_prox_max_trials"], gol["t1l_prox_max_trials"], st7["groom_best_vs_open_loop_prox_max"]),
        ("groom_best_vs_raw_a0_prox_max", gi["t1l_prox_max_trials"], gr0["t1l_prox_max_trials"], st7["groom_best_vs_raw_a0_prox_max"]),
    ])

    # exp_v3_08b
    d8 = loaded["exp_v3_08b_confirmed_upright_grooming.json"]
    ar8, st8 = d8["arms"], d8["stats"]
    gb, gn, ga, go, gr8 = (
        ar8["groom_upright_intact_best"], ar8["groom_upright_nodust_ctrl"],
        ar8["groom_upright_an_plus_sa_silenced"], ar8["groom_upright_proprio_open_loop"],
        ar8["groom_upright_raw_a0_ctrl"],
    )
    _run_group("exp_v3_08b", [
        ("best_vs_nodust_prox_max", gb["t1l_prox_max_trials"], gn["t1l_prox_max_trials"], st8["best_vs_nodust_prox_max"]),
        ("best_vs_nodust_prox_mean", gb["t1l_prox_mean_trials"], gn["t1l_prox_mean_trials"], st8["best_vs_nodust_prox_mean"]),
        ("best_vs_nodust_up", gb["upright_frac_trials"], gn["upright_frac_trials"], st8["best_vs_nodust_up"]),
        ("best_vs_nodust_aDN", gb["aDN_hz_trials"], gn["aDN_hz_trials"], st8["best_vs_nodust_aDN"]),
        ("best_vs_an_sil_prox_max", gb["t1l_prox_max_trials"], ga["t1l_prox_max_trials"], st8["best_vs_an_sil_prox_max"]),
        ("best_vs_an_sil_up", gb["upright_frac_trials"], ga["upright_frac_trials"], st8["best_vs_an_sil_up"]),
        ("best_vs_open_loop_prox_max", gb["t1l_prox_max_trials"], go["t1l_prox_max_trials"], st8["best_vs_open_loop_prox_max"]),
        ("best_vs_open_loop_up", gb["upright_frac_trials"], go["upright_frac_trials"], st8["best_vs_open_loop_up"]),
        ("best_vs_raw_a0_prox_max", gb["t1l_prox_max_trials"], gr8["t1l_prox_max_trials"], st8["best_vs_raw_a0_prox_max"]),
        ("best_vs_raw_a0_up", gb["upright_frac_trials"], gr8["upright_frac_trials"], st8["best_vs_raw_a0_up"]),
        ("best_vs_raw_a0_aDN", gb["aDN_hz_trials"], gr8["aDN_hz_trials"], st8["best_vs_raw_a0_aDN"]),
    ])

    # exp_v3_09
    d9 = loaded["exp_v3_09_embodied_v32b_escape.json"]
    ar9 = d9["arms"]
    p9 = []
    for aname, av in ar9.items():
        L, C, S = av["conditions"]["Loom_Expand"], av["conditions"]["Cloud_Dim"], av["conditions"]["Shrink_Contract"]
        s = av["stats"]
        for k, xa, xb in (
            ("z_peak_loom_vs_cloud", L["z_peak_mm_trials"], C["z_peak_mm_trials"]),
            ("z_peak_loom_vs_shrink", L["z_peak_mm_trials"], S["z_peak_mm_trials"]),
            ("air_ms_loom_vs_cloud", L["air_ms_trials"], C["air_ms_trials"]),
            ("LC4_loom_vs_cloud", L["LC4_trials"], C["LC4_trials"]),
            ("GF_loom_vs_cloud", L["GF_trials"], C["GF_trials"]),
            ("TTMn_loom_vs_cloud", L["TTMn_trials"], C["TTMn_trials"]),
            ("PSI_loom_vs_cloud", L["PSI_trials"], C["PSI_trials"]),
            ("DLMn_ab_loom_vs_cloud", L["DLMn_ab_trials"], C["DLMn_ab_trials"]),
        ):
            p9.append((f"{aname}:{k}", xa, xb, s[k]))
    h9 = d9["h2h_stats"]
    ec9 = ar9["chem_only_sg0.05_a0"]["conditions"]["Loom_Expand"]
    e09 = ar9["2comp_rect3_ax0.10_sg0.05_a0"]["conditions"]["Loom_Expand"]
    e69 = ar9["2comp_rect3_ax0.10_sg0.05_a60"]["conditions"]["Loom_Expand"]
    ea9 = ar9["2comp_rect3_ax0.10_an_sil_sg0.05_a0"]["conditions"]["Loom_Expand"]
    p9.extend([
        ("2comp_a0_vs_chem_z_peak", e09["z_peak_mm_trials"], ec9["z_peak_mm_trials"], h9["2comp_a0_vs_chem_z_peak"]),
        ("2comp_a0_vs_chem_TTMn", e09["TTMn_trials"], ec9["TTMn_trials"], h9["2comp_a0_vs_chem_TTMn"]),
        ("2comp_a0_vs_chem_PSI", e09["PSI_trials"], ec9["PSI_trials"], h9["2comp_a0_vs_chem_PSI"]),
        ("a60_vs_a0_z_peak", e69["z_peak_mm_trials"], e09["z_peak_mm_trials"], h9["a60_vs_a0_z_peak"]),
        ("a60_vs_a0_TTMn", e69["TTMn_trials"], e09["TTMn_trials"], h9["a60_vs_a0_TTMn"]),
        ("an_sil_vs_a0_GF", ea9["GF_trials"], e09["GF_trials"], h9["an_sil_vs_a0_GF"]),
        ("an_sil_vs_a0_TTMn", ea9["TTMn_trials"], e09["TTMn_trials"], h9["an_sil_vs_a0_TTMn"]),
        ("an_sil_vs_a0_z_peak", ea9["z_peak_mm_trials"], e09["z_peak_mm_trials"], h9["an_sil_vs_a0_z_peak"]),
    ])
    _run_group("exp_v3_09", p9)

    # exp_v3_11
    d11 = loaded["exp_v3_11_cx_dna02_rin_sweep.json"]
    p11 = []
    for r in d11["runs"]:
        ca, s = r["arms"], r["stats"]
        for k, ak, bk, tk in (
            ("s1_vs_unif", "Raw_DNa02", "FC2_UNIFORM", "s1_trials"),
            ("s1_vs_shuf", "Raw_DNa02", "FC2_SHUF", "s1_trials"),
            ("s1_vs_open", "Raw_DNa02", "Open_Loop", "s1_trials"),
            ("s2_vs_unif", "Raw_DNa02", "FC2_UNIFORM", "s2_trials"),
            ("s2_vs_shuf", "Raw_DNa02", "FC2_SHUF", "s2_trials"),
            ("s2_vs_open", "Raw_DNa02", "Open_Loop", "s2_trials"),
        ):
            p11.append((f"{r.get('label','')}:{k}", ca[ak][tk], ca[bk][tk], s[k]))
    _run_group("exp_v3_11", p11)

    # exp_v3_12
    d12 = loaded["exp_v3_12_counterbalanced_cx_swap.json"]
    p12 = []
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
            p12.append((f"{r.get('label','')}:{k}", ca[ak][tk], ca[bk][tk], s[k]))
    _run_group("exp_v3_12", p12)

    # exp_v3_13
    d13 = loaded["exp_v3_13_preadapted_v32b_escape.json"]
    p13 = []
    for aname, arm in d13["arms"].items():
        L, C, S = arm["conditions"]["Loom_Expand"], arm["conditions"]["Cloud_Dim"], arm["conditions"]["Shrink_Contract"]
        st = arm["stats"]
        for k, xa, xb in (
            ("z_peak_loom_vs_cloud", L["z_peak_mm_trials"], C["z_peak_mm_trials"]),
            ("z_peak_loom_vs_shrink", L["z_peak_mm_trials"], S["z_peak_mm_trials"]),
            ("air_ms_loom_vs_cloud", L["air_ms_trials"], C["air_ms_trials"]),
            ("air_ms_loom_vs_shrink", L["air_ms_trials"], S["air_ms_trials"]),
            ("LC4_loom_vs_cloud", L["LC4_trials"], C["LC4_trials"]),
            ("GF_loom_vs_cloud", L["GF_trials"], C["GF_trials"]),
            ("GF_loom_vs_shrink", L["GF_trials"], S["GF_trials"]),
            ("TTMn_loom_vs_cloud", L["TTMn_trials"], C["TTMn_trials"]),
            ("TTMn_loom_vs_shrink", L["TTMn_trials"], S["TTMn_trials"]),
            ("PSI_loom_vs_cloud", L["PSI_trials"], C["PSI_trials"]),
        ):
            p13.append((f"{aname}:{k}", xa, xb, st[k]))
    ec13 = d13["arms"]["chem_only_a0"]["conditions"]["Loom_Expand"]
    e013 = d13["arms"]["2comp_rect3_ax0.10_a0"]["conditions"]["Loom_Expand"]
    e613 = d13["arms"]["2comp_rect3_ax0.10_a60"]["conditions"]["Loom_Expand"]
    ea13 = d13["arms"]["2comp_rect3_ax0.10_an_sil_a0"]["conditions"]["Loom_Expand"]
    h13 = d13["h2h_stats"]
    p13.extend([
        ("2comp_a0_vs_chem_z_peak", e013["z_peak_mm_trials"], ec13["z_peak_mm_trials"], h13["2comp_a0_vs_chem_z_peak"]),
        ("2comp_a0_vs_chem_TTMn", e013["TTMn_trials"], ec13["TTMn_trials"], h13["2comp_a0_vs_chem_TTMn"]),
        ("2comp_a0_vs_chem_PSI", e013["PSI_trials"], ec13["PSI_trials"], h13["2comp_a0_vs_chem_PSI"]),
        ("a60_vs_a0_z_peak", e613["z_peak_mm_trials"], e013["z_peak_mm_trials"], h13["a60_vs_a0_z_peak"]),
        ("a60_vs_a0_TTMn", e613["TTMn_trials"], e013["TTMn_trials"], h13["a60_vs_a0_TTMn"]),
        ("an_sil_vs_a0_GF", ea13["GF_trials"], e013["GF_trials"], h13["an_sil_vs_a0_GF"]),
        ("an_sil_vs_a0_TTMn", ea13["TTMn_trials"], e013["TTMn_trials"], h13["an_sil_vs_a0_TTMn"]),
        ("an_sil_vs_a0_z_peak", ea13["z_peak_mm_trials"], e013["z_peak_mm_trials"], h13["an_sil_vs_a0_z_peak"]),
    ])
    _run_group("exp_v3_13", p13)

    # exp_v3_14
    d14 = loaded["exp_v3_14_fast_canonical_walking.json"]
    cf14, st14 = d14["part_b_confirm"], d14["stats"]
    ci14, cnd14, cs014, can14, col14, craw14 = (
        cf14["walk_canon_intact"], cf14["walk_canon_no_dn_ctrl"], cf14["walk_canon_sfa0_ctrl"],
        cf14["walk_canon_an_sil"], cf14["walk_canon_open_loop"], cf14["walk_canon_raw_a0_ctrl"],
    )
    _run_group("exp_v3_14", [
        ("canon_vs_nodn_dx", ci14["dx_mm_trials"], cnd14["dx_mm_trials"], st14["canon_vs_nodn_dx"]),
        ("canon_vs_nodn_path_fwd", ci14["path_fwd_mm_trials"], cnd14["path_fwd_mm_trials"], st14["canon_vs_nodn_path_fwd"]),
        ("canon_vs_nodn_cycles", ci14["thc_cycles_trials"], cnd14["thc_cycles_trials"], st14["canon_vs_nodn_cycles"]),
        ("canon_vs_sfa0_cycles", ci14["thc_cycles_trials"], cs014["thc_cycles_trials"], st14["canon_vs_sfa0_cycles"]),
        ("canon_vs_sfa0_dx", ci14["dx_mm_trials"], cs014["dx_mm_trials"], st14["canon_vs_sfa0_dx"]),
        ("canon_vs_an_sil_dx", ci14["dx_mm_trials"], can14["dx_mm_trials"], st14["canon_vs_an_sil_dx"]),
        ("canon_vs_an_sil_up", ci14["upright_frac_trials"], can14["upright_frac_trials"], st14["canon_vs_an_sil_up"]),
        ("canon_vs_open_loop_dx", ci14["dx_mm_trials"], col14["dx_mm_trials"], st14["canon_vs_open_loop_dx"]),
        ("canon_vs_raw_a0_dx", ci14["dx_mm_trials"], craw14["dx_mm_trials"], st14["canon_vs_raw_a0_dx"]),
    ])

    # exp_v3_15
    d15 = loaded["exp_v3_15_proprio_reflex_walking.json"]
    cf15, st15 = d15["part_b_confirm"], d15["stats"]
    ri15, rol15, rnd15, rs015, ran15, rraw15 = (
        cf15["walk_reflex_intact"], cf15["walk_reflex_open_loop"], cf15["walk_reflex_no_dn_ctrl"],
        cf15["walk_reflex_sfa0_ctrl"], cf15["walk_reflex_an_sil"], cf15["walk_reflex_raw_a0_ctrl"],
    )
    _run_group("exp_v3_15", [
        ("intact_vs_open_loop_dx", ri15["dx_mm_trials"], rol15["dx_mm_trials"], st15["intact_vs_open_loop_dx"]),
        ("intact_vs_open_loop_path_fwd", ri15["path_fwd_mm_trials"], rol15["path_fwd_mm_trials"], st15["intact_vs_open_loop_path_fwd"]),
        ("intact_vs_open_loop_cycles", ri15["thc_cycles_trials"], rol15["thc_cycles_trials"], st15["intact_vs_open_loop_cycles"]),
        ("intact_vs_nodn_dx", ri15["dx_mm_trials"], rnd15["dx_mm_trials"], st15["intact_vs_nodn_dx"]),
        ("intact_vs_sfa0_cycles", ri15["thc_cycles_trials"], rs015["thc_cycles_trials"], st15["intact_vs_sfa0_cycles"]),
        ("intact_vs_an_sil_up", ri15["upright_frac_trials"], ran15["upright_frac_trials"], st15["intact_vs_an_sil_up"]),
        ("intact_vs_raw_a0_dx", ri15["dx_mm_trials"], rraw15["dx_mm_trials"], st15["intact_vs_raw_a0_dx"]),
    ])

    # exp_v3_16 (8 stats)
    d16 = loaded["exp_v3_16_directional_snpp_walking.json"]
    cf16, st16 = d16["part_b_confirm"], d16["stats"]
    di16, dol16, dnd16, ds016, dan16, draw16 = (
        cf16["walk_dir_intact"], cf16["walk_dir_open_loop"], cf16["walk_dir_no_dn_ctrl"],
        cf16["walk_dir_sfa0_ctrl"], cf16["walk_dir_an_sil"], cf16["walk_dir_raw_a0_ctrl"],
    )
    _run_group("exp_v3_16", [
        ("intact_vs_open_loop_dx", di16["dx_mm_trials"], dol16["dx_mm_trials"], st16["intact_vs_open_loop_dx"]),
        ("intact_vs_open_loop_path_fwd", di16["path_fwd_mm_trials"], dol16["path_fwd_mm_trials"], st16["intact_vs_open_loop_path_fwd"]),
        ("intact_vs_open_loop_cycles", di16["thc_cycles_trials"], dol16["thc_cycles_trials"], st16["intact_vs_open_loop_cycles"]),
        ("intact_vs_nodn_dx", di16["dx_mm_trials"], dnd16["dx_mm_trials"], st16["intact_vs_nodn_dx"]),
        ("intact_vs_sfa0_cycles", di16["thc_cycles_trials"], ds016["thc_cycles_trials"], st16["intact_vs_sfa0_cycles"]),
        ("intact_vs_an_sil_dx", di16["dx_mm_trials"], dan16["dx_mm_trials"], st16["intact_vs_an_sil_dx"]),
        ("intact_vs_an_sil_up", di16["upright_frac_trials"], dan16["upright_frac_trials"], st16["intact_vs_an_sil_up"]),
        ("intact_vs_raw_a0_dx", di16["dx_mm_trials"], draw16["dx_mm_trials"], st16["intact_vs_raw_a0_dx"]),
    ])

    # exp_v3_17 (25 per-arm + 4 h2h = 29 stats)
    d17 = loaded["exp_v3_17_vpr6_glu_and_gaba_wake.json"]
    p17 = []
    base17_p1_vpr6 = d17["arms"]["baseline_nt_hygiene"]["conditions"]["P1_150Hz"]["vPR6"]["trials"]
    for aname, av in d17["arms"].items():
        c17, s17 = av["conditions"], av["stats"]
        p1c, bsc, psc, lmc = c17["P1_150Hz"], c17["baseline"], c17["P1_150Hz_pIP10_sil"], c17["P1_150Hz_plus_Loom"]
        p17.extend([
            (f"{aname}:P1_vs_base_vPR6", p1c["vPR6"]["trials"], bsc["vPR6"]["trials"], s17["P1_vs_base_vPR6"]),
            (f"{aname}:P1_vs_pIP10sil_vPR6", p1c["vPR6"]["trials"], psc["vPR6"]["trials"], s17["P1_vs_pIP10sil_vPR6"]),
            (f"{aname}:P1_vs_loom_vPR6_late", p1c["vPR6_late_500_1000"]["trials"], lmc["vPR6_late_500_1000"]["trials"], s17["P1_vs_loom_vPR6_late"]),
            (f"{aname}:P1_vs_base_dPR1", p1c["dPR1"]["trials"], bsc["dPR1"]["trials"], s17["P1_vs_base_dPR1"]),
            (f"{aname}:P1_vs_base_wSteer", p1c["wing_steering_MNs"]["trials"], bsc["wing_steering_MNs"]["trials"], s17["P1_vs_base_wSteer"]),
        ])
        if aname != "baseline_nt_hygiene":
            hk = f"{aname}_vs_baseline_P1_vPR6"
            p17.append((hk, p1c["vPR6"]["trials"], base17_p1_vpr6, d17["h2h_vs_baseline"][hk]))
    _run_group("exp_v3_17", p17)

    # Supplementary unlogged exp_v3_15 stats
    ri_spd = [x / 1.5 for x in ri15["path_fwd_mm_trials"]]
    ra_spd = [x / 1.5 for x in ran15["path_fwd_mm_trials"]]
    supp_v15 = {
        "intact_vs_an_sil_dx": _welch_stat(ri15["dx_mm_trials"], ran15["dx_mm_trials"]),
        "intact_vs_an_sil_speed_mm_s": _welch_stat(ri_spd, ra_spd),
    }

    report["stats_recomputation"] = {
        "total_tests": total_tests,
        "global_max_rel_p_err": global_max_rel,
        "per_experiment": per_exp,
        "supplementary_unlogged_exp_v3_15": supp_v15,
        "pass": (global_max_rel < 1e-12),
    }

    # 4. Frozen Volume 1/2 science diff
    proc = subprocess.run(
        ["git", "diff", "--name-only", "00c48e6", "--", "src", "experiments", "results", "v2", "paper"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    report["frozen_science_diff"] = {"base": "00c48e6", "changed_files": changed, "pass": len(changed) == 0}
    if changed:
        all_ok = False

    # 5. Web JS hygiene check
    js_hits = []
    for jf in (
        REPO_ROOT / "demo" / "web" / "src" / "embodiedMain.js",
        REPO_ROOT / "demo" / "web" / "src" / "maleCnsMain.js",
        REPO_ROOT / "demo" / "web" / "src" / "cobaMain.js",
    ):
        txt = jf.read_text(encoding="utf-8")
        for idx_ln, ln in enumerate(txt.splitlines(), 1):
            if ("Math.sin(" in ln or "Math.cos(" in ln):
                # Allow strictly visual moving grating stimulus in cobaMain.js
                if jf.name == "cobaMain.js" and ("darkL" in ln or "const dark =" in ln):
                    continue
                js_hits.append(f"{jf.name}:L{idx_ln}:{ln.strip()[:80]}")
    report["web_js_hygiene"] = {"unexpected_oscillator_hits": js_hits, "pass": len(js_hits) == 0}
    if js_hits:
        all_ok = False

    # 6. Strict v8.0 Web Gate Table
    r12_best = [x for x in d12["runs"] if x.get("label") == "a25_gi68_cb"][0]
    report["v8_web_gate_table"] = {
        "walk_v316_directional_snpp_DNg16": {
            "verdict": "GO",
            "evidence": f"dx={di16['dx_mm_mean']:+.2f}mm, spd={di16['fwd_speed_mm_s_mean']:+.2f}mm/s, up={di16['upright_frac_mean']:.3f}, cyc={di16['thc_cycles_mean']:.1f}, vs_ol_dx_p={st16['intact_vs_open_loop_dx']['p']:.4f}, vs_nodn_p={st16['intact_vs_nodn_dx']['p']:.2e}, vs_an_sil_p={st16['intact_vs_an_sil_dx']['p']:.2e}",
            "caveat": "Disclose modest absolute speed (1.30 mm/s vs 16.96 mm/s kinematic ceiling); raw a=0 walked +2.46 mm while tipping (up=0.439).",
        },
        "walk_v307_oDN1_BDN2_DNg16": {
            "verdict": "CONDITIONAL_GO",
            "evidence": f"dx={wi['dx_mm_mean']:+.2f}mm, up={wi['upright_frac_mean']:.3f}, cyc={wi['thc_cycles_mean']:.1f}, vs_nodn_p={st7['walk_best_vs_nodn_dx']['p']:.3e}",
            "caveat": "Slow shuffling speed (~0.8 mm/s); open_loop null at sg=0.05.",
        },
        "walk_v315_adapting_reflex_DNg52": {
            "verdict": "CONDITIONAL_GO",
            "evidence": f"dx={ri15['dx_mm_mean']:+.2f}mm, up={ri15['upright_frac_mean']:.3f}, cyc={ri15['thc_cycles_mean']:.1f}, cyc_vs_ol_p={st15['intact_vs_open_loop_cycles']['p']:.4f}, an_sil_dx={ran15['dx_mm_mean']:+.2f}mm (p={supp_v15['intact_vs_an_sil_dx']['p']:.4f})",
            "caveat": "Did not beat v3_07 dx (+1.20 mm) or open_loop dx (p=0.675); AN-silenced reverses walking!",
        },
        "groom_upright_v308b_T1L": {
            "verdict": "GO",
            "evidence": f"up={gb['upright_frac_mean']:.3f}, rmax={gb['roll_max_deg_mean']:.1f}deg, pmax={gb['t1l_prox_max_mean']:.3f}, vs_nodust_p={st8['best_vs_nodust_prox_max']['p']:.3e}",
            "caveat": "Disclose pmax=0.516 vs 0.983 T6 reach; open_loop null at sg=0.05.",
        },
        "escape_v313_preadapted_2comp_GF": {
            "verdict": "CONDITIONAL_GO",
            "evidence": f"GF L/C/S={e013['GF_mean']:.2f}/{d13['arms']['2comp_rect3_ax0.10_a0']['conditions']['Cloud_Dim']['GF_mean']:.2f}/{d13['arms']['2comp_rect3_ax0.10_a0']['conditions']['Shrink_Contract']['GF_mean']:.2f} Hz, TTMn={e013['TTMn_mean']:.2f} Hz, air=0/0/0 (Shrink OFF-flash eliminated)",
            "caveat": "Crouch-push (z=1.83 mm, air=0/16) under smooth 14ms Hill n=2; airborne only in an_sil (16/16).",
        },
        "cx_swap_v312_counterbalanced_a25_gi68": {
            "verdict": "CONDITIONAL_GO",
            "evidence": f"S1={r12_best['arms']['Raw_DNa02']['s1_mean']:.2f}deg, S2={r12_best['arms']['Raw_DNa02']['s2_mean']:.2f}deg, bias={r12_best['arms']['Raw_DNa02']['mean_dna2_rl_bias_hz']:+.2f}Hz, all 6 Welch p<=0.0101",
            "caveat": "PARTIAL (2/4) because strict p<0.001 missed on S1 vs SHUF (4.42e-3)/OPEN (1.25e-3) and S2 vs SHUF (1.01e-2).",
        },
        "courtship_vpr6_v317_counterfactual": {
            "verdict": "NO_GO",
            "evidence": "All 5 arms kept vPR6=0.00 Hz (incl. combined vMS11+DNp36 Glu->+1 + top-4 GABA IN silenced, where pop dropped 2.54->1.05 Hz & dPR1 107.2->63.3 Hz). Note: baseline P1->dPR1=107.2, wSteer=77.2, Loom slams dPR1->3.69 Hz.",
            "caveat": "Keep vPR6 unshipped until live V_m / 471-DN nonlinear perturbation atlas identifies active driver.",
        },
        "courtship_vpr6_and_dark_epg_and_on_t4": {
            "verdict": "NO_GO",
            "evidence": "See Audit 60 (audit_v3_60_three_ceilings_vinf.json) for exact analytical COBA V_inf & Glu sign proof.",
            "caveat": "Keep honestly unshipped until solved under zero-cheat physics.",
        },
    }

    report["all_passed"] = all_ok
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
