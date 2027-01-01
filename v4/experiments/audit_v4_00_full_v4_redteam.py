"""Volume 4 Milestone V4.6: Full Volume 4 Local Red-Team Audit.

Strictly read-only audit of all Volume 4 code, results, statistical claims, engine parity,
and frozen Volume 1-3 git immutability (`a74abd0`). Saves structured report to
`v4/results/audit_v4_00_full_v4_redteam.json`.

Checks:
  1. AST syntax + anti-cheat token scan across ALL `.py` files under `v4/`.
  2. Strict RFC-8259 finite JSON check (`parse_constant` + recursive finiteness) across
     EVERY `v4/results/*.json`, and assert zero `*.ckpt.json` checkpoint leftovers.
  3. Independent recomputation of Welch/exact `p`-values and Cohen's `d` from raw
     `*_trials` arrays across confirmed V4.1-V4.5 result JSONs (`max_abs_p_err < 1e-9`).
  4. Live 0-mismatch parity verification on all 3 Volume 4 engines:
     `v4_brake_sim`, `v4_graded_sim`, and `v4_mb_coba_sim`.
  5. Frozen Volumes 1-3 diff guard:
     `git diff --name-only a74abd0 -- src experiments results v2 v3 paper demo == []`.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.coba_sim import build_v2_csrs_from_raw
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v4.engine.v4_brake_sim import verify_parity as verify_v4_brake_parity
from v4.engine.v4_graded_sim import verify_v42_parity
from v4.engine.v4_mb_coba_sim import split_raw_for_kc_mbon, verify_v43_split_parity

V4_DIR = REPO_ROOT / "v4"
RESULTS_DIR = V4_DIR / "results"
OUT_JSON = RESULTS_DIR / "audit_v4_00_full_v4_redteam.json"
FROZEN_BASE_COMMIT = "a74abd0"
FROZEN_PATHS = ["src", "experiments", "results", "v2", "v3", "paper", "demo"]

FORBIDDEN_CODE_TOKENS = (
    ".backward(",
    "autograd",
    "xfrc_applied",
    "torch.optim",
    "nn.Parameter",
)


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant rejected: {tok}")


def _assert_finite_tree(obj: Any, path: str = "$") -> int:
    """Recursively verify every float/int is finite; return number of numeric leaves."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return 0
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite number at {path}: {obj}")
        return 1
    if isinstance(obj, list):
        cnt = 0
        for i, v in enumerate(obj):
            cnt += _assert_finite_tree(v, f"{path}[{i}]")
        return cnt
    if isinstance(obj, dict):
        cnt = 0
        for k, v in obj.items():
            cnt += _assert_finite_tree(v, f"{path}.{k}")
        return cnt
    return 0


def _scan_v4_python() -> dict[str, Any]:
    py_files = sorted(V4_DIR.rglob("*.py"))
    self_path = Path(__file__).resolve()
    ast_ok = 0
    ast_errors: list[str] = []
    anti_cheat_hits: list[dict[str, Any]] = []
    no_grad_engines: dict[str, bool] = {}

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(pf))
            ast_ok += 1
        except SyntaxError as exc:
            ast_errors.append(f"{pf.relative_to(REPO_ROOT)}: {exc}")
            continue

        if pf.resolve() != self_path:
            # Scan non-docstring, non-comment code lines only
            for lineno, line in enumerate(src.splitlines(), start=1):
                stripped = line.split("#", 1)[0]
                for tok in FORBIDDEN_CODE_TOKENS:
                    if tok in stripped:
                        anti_cheat_hits.append({
                            "file": str(pf.relative_to(REPO_ROOT)).replace("\\", "/"),
                            "line": lineno,
                            "token": tok,
                            "text": line.strip()[:140],
                        })

        if pf.parent.name == "engine":
            # Verify step method has @torch.no_grad decorator
            has_ng = False
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("_step"):
                    for dec in node.decorator_list:
                        d_src = ast.unparse(dec)
                        if "no_grad" in d_src:
                            has_ng = True
            no_grad_engines[pf.name] = has_ng

    return {
        "n_py_files": len(py_files),
        "ast_parsed_ok": ast_ok,
        "ast_errors": ast_errors,
        "anti_cheat_hits": anti_cheat_hits,
        "engine_step_no_grad": no_grad_engines,
        "pass": bool(len(ast_errors) == 0 and len(anti_cheat_hits) == 0 and all(no_grad_engines.values())),
    }


def _scan_v4_jsons() -> dict[str, Any]:
    ckpt_files = [str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in sorted(RESULTS_DIR.rglob("*.ckpt.json"))]
    json_files = [p for p in sorted(RESULTS_DIR.glob("*.json")) if p.resolve() != OUT_JSON.resolve()]
    checked: list[dict[str, Any]] = []
    errors: list[str] = []

    for jf in json_files:
        try:
            raw_txt = jf.read_text(encoding="utf-8")
            data = json.loads(raw_txt, parse_constant=_reject_nonfinite)
            n_num = _assert_finite_tree(data)
            checked.append({"file": jf.name, "bytes": len(raw_txt.encode("utf-8")), "numeric_leaves": n_num, "finite_ok": True})
        except Exception as exc:
            errors.append(f"{jf.name}: {exc}")

    return {
        "n_json_files": len(json_files),
        "n_ckpt_leftovers": len(ckpt_files),
        "ckpt_leftovers": ckpt_files,
        "errors": errors,
        "checked_files": checked,
        "pass": bool(len(errors) == 0 and len(ckpt_files) == 0 and len(json_files) > 0),
    }


def _check_stat_pair(checks: list[dict[str, Any]], tag: str, recorded: dict[str, Any], a: list[float], b: list[float]) -> None:
    if not recorded or not a or not b:
        return
    if "p" not in recorded or "d" not in recorded:
        return
    recomp = welch_or_exact(a, b)
    p_err = abs(float(recorded["p"]) - float(recomp["p"]))
    d_err = abs(float(recorded["d"]) - float(recomp["d"]))
    checks.append({
        "tag": tag,
        "n_a": len(a),
        "n_b": len(b),
        "p_rec": float(recorded["p"]),
        "p_recomp": float(recomp["p"]),
        "p_abs_err": p_err,
        "d_abs_err": d_err,
        "ok": bool(p_err < 1e-9 and d_err < 1e-6),
    })


def _recompute_stats() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def _load(name: str) -> dict[str, Any] | None:
        p = RESULTS_DIR / name
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    # V4.4a (exp_v4_10), V4.5a (exp_v4_12), and V4.5a-r2 (exp_v4_12b)
    for fn in (
        "exp_v4_10_malecns_mb_phasic_learning.json",
        "exp_v4_12_malecns_mb_full_reversal_and_taste.json",
        "exp_v4_12b_malecns_mb_full_confirm.json",
    ):
        d = _load(fn)
        if not d:
            continue
        arms = d["arms"]
        st = d["stats"]
        kp, kn, fr, sh = arms["keyed_phasic_dan"], arms["keyed_natural_taste"], arms["frozen_ctrl"], arms["shuffled_locks_ctrl"]
        mapping = [
            ("phasic_vs_frozen_P1_ddv", kp["valence"]["P1_acq_ddv_trials"], fr["valence"]["P1_acq_ddv_trials"]),
            ("phasic_vs_shuffled_P1_ddv", kp["valence"]["P1_acq_ddv_trials"], sh["valence"]["P1_acq_ddv_trials"]),
            ("phasic_vs_frozen_P2_ddv", kp["valence"]["P2_ret_ddv_trials"], fr["valence"]["P2_ret_ddv_trials"]),
            ("phasic_vs_shuffled_P2_ddv", kp["valence"]["P2_ret_ddv_trials"], sh["valence"]["P2_ret_ddv_trials"]),
            ("phasic_vs_frozen_P3_rev_ddv", kp["valence"]["P3_rev_ddv_trials"], fr["valence"]["P3_rev_ddv_trials"]),
            ("phasic_vs_shuffled_P3_rev_ddv", kp["valence"]["P3_rev_ddv_trials"], sh["valence"]["P3_rev_ddv_trials"]),
            ("natural_vs_frozen_P1_ddv", kn["valence"]["P1_acq_ddv_trials"], fr["valence"]["P1_acq_ddv_trials"]),
            ("natural_vs_frozen_P2_ddv", kn["valence"]["P2_ret_ddv_trials"], fr["valence"]["P2_ret_ddv_trials"]),
            ("natural_vs_frozen_P3_rev_ddv", kn["valence"]["P3_rev_ddv_trials"], fr["valence"]["P3_rev_ddv_trials"]),
        ]
        for k, a, b in mapping:
            if k in st:
                _check_stat_pair(checks, f"{fn}:{k}", st[k], a, b)

    # V4.4b (exp_v4_11) and V4.5b-r2 (exp_v4_13b)
    for fn_opt in (
        "exp_v4_11_embodied_optomotor_stabilized.json",
        "exp_v4_13b_embodied_optomotor_lowbias.json",
    ):
        d_opt = _load(fn_opt)
        if d_opt:
            for gk, gv in d_opt["runs"].items():
                cw, ccw, gry = gv["conds"]["Bright_CW"], gv["conds"]["Bright_CCW"], gv["conds"]["Static_Grey"]
                st = gv["stats"]
                _check_stat_pair(checks, f"{fn_opt}:{gk}:yaw_cw_ccw", st["delta_yaw_cw_vs_ccw"], cw["delta_yaw_deg_trials"], ccw["delta_yaw_deg_trials"])
                _check_stat_pair(checks, f"{fn_opt}:{gk}:yaw_cw_grey", st["delta_yaw_cw_vs_grey"], cw["delta_yaw_deg_trials"], gry["delta_yaw_deg_trials"])
                _check_stat_pair(checks, f"{fn_opt}:{gk}:HS_RL", st["HS_RL_cw_vs_ccw"], cw["HS_RL_trials"], ccw["HS_RL_trials"])
                _check_stat_pair(checks, f"{fn_opt}:{gk}:DNp15_RL", st["DNp15_RL_cw_vs_ccw"], cw["DNp15_RL_trials"], ccw["DNp15_RL_trials"])

    # V4.5b (exp_v4_13)
    d13 = _load("exp_v4_13_embodied_optomotor_yaw.json")
    if d13:
        for grp_name in ("stage_a_screen", "stage_b_confirm"):
            for lk, lv in d13.get(grp_name, {}).items():
                cw, ccw, gry = lv["conds"]["Bright_CW"], lv["conds"]["Bright_CCW"], lv["conds"]["Static_Grey"]
                st = lv["stats"]
                _check_stat_pair(checks, f"exp_v4_13:{lk}:yaw_cw_ccw", st["delta_yaw_cw_vs_ccw"], cw["delta_yaw_deg_trials"], ccw["delta_yaw_deg_trials"])
                _check_stat_pair(checks, f"exp_v4_13:{lk}:yaw_cw_grey", st["delta_yaw_cw_vs_grey"], cw["delta_yaw_deg_trials"], gry["delta_yaw_deg_trials"])
                _check_stat_pair(checks, f"exp_v4_13:{lk}:HS_RL", st["HS_RL_cw_vs_ccw"], cw["HS_RL_trials"], ccw["HS_RL_trials"])
                _check_stat_pair(checks, f"exp_v4_13:{lk}:DNp15_RL", st["DNp15_RL_cw_vs_ccw"], cw["DNp15_RL_trials"], ccw["DNp15_RL_trials"])

    # V4.2b (exp_v4_07), V4.5c (exp_v4_14), V4.5c-r2 (exp_v4_15), and V4.5d (exp_v4_16)
    for fn, pk_epg, pk_on in [
        ("exp_v4_07_v42b_compass_rin_and_on_t4_gain.json", "part_a_dark_compass", "part_b_on_t4_gain"),
        ("exp_v4_14_v45c_compass_and_t4_flicker.json", "part_a_dark_compass", "part_b_on_t4_flicker"),
        ("exp_v4_15_v45c_compass_delta7_focus.json", "part_a_dark_compass", None),
        ("exp_v4_16_v45d_on_t4_mi4_mi9_flicker.json", None, "part_b_on_t4_flicker"),
    ]:
        d = _load(fn)
        if not d:
            continue
        pa = d.get(pk_epg, {}) if pk_epg else {}
        if isinstance(pa, dict):
            for lk, lv in pa.items():
                if isinstance(lv, dict) and "R_late_cue_vs_nocue" in lv:
                    _check_stat_pair(checks, f"{fn}:{lk}:R_late", lv["R_late_cue_vs_nocue"], lv["cue"]["R_late_trials"], lv["nocue"]["R_late_trials"])
        pb = d.get(pk_on, {}) if pk_on else {}
        if isinstance(pb, dict):
            for lk, lv in pb.items():
                if isinstance(lv, dict) and "stats" in lv and "conds" in lv:
                    cw, ccw, flk = lv["conds"]["Bright_CW"], lv["conds"]["Bright_CCW"], lv["conds"]["Flicker"]
                    st = lv["stats"]
                    _check_stat_pair(checks, f"{fn}:{lk}:T4a_cw_ccw", st["T4a_R_cw_vs_ccw"], cw["T4a_R_trials"], ccw["T4a_R_trials"])
                    _check_stat_pair(checks, f"{fn}:{lk}:T4a_cw_flk", st["T4a_R_cw_vs_flicker"], cw["T4a_R_trials"], flk["T4a_R_trials"])
                    _check_stat_pair(checks, f"{fn}:{lk}:T4b_ccw_flk", st["T4b_R_ccw_vs_flicker"], ccw["T4b_R_trials"], flk["T4b_R_trials"])
                    _check_stat_pair(checks, f"{fn}:{lk}:HS_RL", st["HS_RL_cw_vs_ccw"], cw["HS_RL_trials"], ccw["HS_RL_trials"])

    max_p_err = max((c["p_abs_err"] for c in checks), default=0.0)
    max_d_err = max((c["d_abs_err"] for c in checks), default=0.0)
    n_fail = sum(1 for c in checks if not c["ok"])
    return {
        "n_checks": len(checks),
        "n_failed": n_fail,
        "max_abs_p_err": max_p_err,
        "max_abs_d_err": max_d_err,
        "failed_checks": [c for c in checks if not c["ok"]],
        "pass": bool(len(checks) > 0 and n_fail == 0),
    }


@torch.no_grad()
def _verify_all_engine_parities() -> dict[str, Any]:
    dev = torch.device("cuda")
    raw = mcl.load_malecns_raw(min_w=1)
    n = int(raw["n_neurons"])
    id2i = raw["id_to_idx"]
    ro_v3 = load_v32b_embodied_rosters(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    # 1. v4_brake_sim parity
    dn_odn1 = ro_v3["dn"]["oDN1"]
    p_t = torch.tensor(dn_odn1, dtype=torch.int64, device=dev)
    p_r = torch.full((len(dn_odn1), 1), 250.0, dtype=torch.float32, device=dev)
    sil_sample = [int(dn_odn1[0])]
    p_brake = verify_v4_brake_parity(n, csrs["W_exc"], csrs["W_inh"], ro_v3["vnc_sfa_idx"], p_t, p_r, sil_sample, dev, steps=200)

    # 2. v4_graded_sim parity
    j48 = json.loads((REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json").read_text(encoding="utf-8"))
    cx_r = j48["section_2_cx_ring_persistence"]["malecns_v1"]["rosters"]
    d7_idx = np.array([id2i[int(x["bodyId"])] for x in cx_r["Delta7"]["neurons"]], dtype=np.int64)
    epg_idx = mcl.load_malecns_cx_ring_angles(id2i)["epg_idx"]
    epg_t = torch.tensor(epg_idx, dtype=torch.int64, device=dev)
    epg_r = torch.full((len(epg_idx), 1), 80.0, dtype=torch.float32, device=dev)
    p_graded = verify_v42_parity(n, csrs["W_exc"], csrs["W_inh"], d7_idx, epg_t, epg_r, dev, steps=200)

    # 3. v4_mb_coba_sim split parity
    a61 = json.loads((REPO_ROOT / "v3" / "results" / "audit_v3_61_directional_proprio_and_unification.json").read_text(encoding="utf-8"))
    mb = a61["part_b_mb_unification"]["core_mb_bodyId_rosters"]
    def mb_ix(k: str) -> np.ndarray:
        return np.array(sorted({id2i[int(b)] for b in mb[k]["bodyIds"] if int(b) in id2i}), dtype=np.int64)
    kc_idx = np.unique(np.concatenate([mb_ix("KC_gamma"), mb_ix("KC_ab"), mb_ix("KC_apbp")]))
    mbon_app = mb_ix("MBON_approach")
    mbon_av = mb_ix("MBON_avoid")
    pam_idx = np.unique(mb_ix("DAN_PAM"))
    ppl1_idx = np.unique(mb_ix("DAN_PPL1"))
    csrs_fixed, pl_meta = split_raw_for_kc_mbon(raw, kc_idx, mbon_app, mbon_av, w_syn=0.275, device=dev)
    od_a = np.where(np.isin(raw["node_type"].astype(str), ["DP1m_adPN", "DM1_lPN", "DC1_adPN", "DM2_lPN"]))[0].astype(np.int64)
    od_t = torch.from_numpy(od_a).to(dev)
    od_r = torch.full((len(od_a), 1), 220.0, dtype=torch.float32, device=dev)
    p_mb = verify_v43_split_parity(n, csrs, csrs_fixed, pl_meta, kc_idx, pam_idx, ppl1_idx, ro_v3["vnc_sfa_idx"], od_t, od_r, dev, steps=200)

    ok_brake = (p_brake is not None and p_brake["mismatches"] == 0)
    ok_graded = (p_graded["mismatches"] == 0 and p_graded["mismatches_mixed"] == 0)
    ok_mb = (p_mb["mismatches"] == 0)
    return {
        "v4_brake_sim": p_brake,
        "v4_graded_sim": p_graded,
        "v4_mb_coba_sim": p_mb,
        "pass": bool(ok_brake and ok_graded and ok_mb),
    }


def _check_frozen_git_diff() -> dict[str, Any]:
    cmd = ["git", "diff", "--name-only", FROZEN_BASE_COMMIT, "--"] + FROZEN_PATHS
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    changed = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return {
        "base_commit": FROZEN_BASE_COMMIT,
        "frozen_paths": FROZEN_PATHS,
        "changed_files": changed,
        "pass": bool(len(changed) == 0),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[V4.6 RED-TEAM] Running full Volume 4 local red-team audit...", flush=True)
    py_scan = _scan_v4_python()
    print(f"  [1/5 AST & Anti-Cheat] pass={py_scan['pass']} files={py_scan['n_py_files']} hits={len(py_scan['anti_cheat_hits'])}", flush=True)

    json_scan = _scan_v4_jsons()
    print(f"  [2/5 Strict RFC-8259 JSONs] pass={json_scan['pass']} files={json_scan['n_json_files']} ckpts={json_scan['n_ckpt_leftovers']}", flush=True)

    stat_audit = _recompute_stats()
    print(f"  [3/5 Stat Recomputation] pass={stat_audit['pass']} checks={stat_audit['n_checks']} max_p_err={stat_audit['max_abs_p_err']:.3e} max_d_err={stat_audit['max_abs_d_err']:.3e}", flush=True)

    parity = _verify_all_engine_parities()
    print(f"  [4/5 Live Engine Parities] pass={parity['pass']} | brake={parity['v4_brake_sim']} | graded={parity['v4_graded_sim']} | mb={parity['v4_mb_coba_sim']}", flush=True)

    frozen = _check_frozen_git_diff()
    print(f"  [5/5 Frozen Vol 1-3 Diff Guard] pass={frozen['pass']} changed={frozen['changed_files']}", flush=True)

    all_pass = bool(py_scan["pass"] and json_scan["pass"] and stat_audit["pass"] and parity["pass"] and frozen["pass"])
    out = {
        "schema_version": "audit_v4_00_full_v4_redteam_v1",
        "ast_and_anticheat": py_scan,
        "json_finiteness": json_scan,
        "stat_recomputation": stat_audit,
        "engine_parities": parity,
        "frozen_git_diff": frozen,
        "overall_pass": all_pass,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_finite(out, OUT_JSON)
    print(f"\n[V4.6 RED-TEAM] OVERALL_PASS={all_pass} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
