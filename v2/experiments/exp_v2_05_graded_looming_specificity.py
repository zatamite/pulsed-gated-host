"""Volume 2 V2.2 (exp_v2_05): True Pixel-Driven Looming Specificity (Loom vs Cloud vs Shrink vs Static).

ZERO direct drive into LPLC2 or LC4! Presents true 2D visual stimuli strictly onto L1/L2/L3 (u, v)
retinal pixels on MaleCNS v1.0 min_w=1 NT_HYGIENE (B=64 = 4 conditions x 16 flies, dur=0.8 s,
readout=0.10-0.80 s, FRAME_STEPS=50 = 5 ms frames):
  - Loom_Expand     : dark disc centered at (0,0) expanding radially r(t) = 0.05 -> 0.95 (accelerating l/v)
  - Cloud_Dim       : uniform full-field darkening matched to area fraction A(t) = pi*r(t)^2/4
  - Shrink_Contract : exact time-reversed dark disc r(t) = 0.95 -> 0.05
  - Static_Bright   : constant bright field (0.0 darkening)

3 head-to-head arms:
  1. cuba_exact_spiking_L2L3
  2. coba_graded_L1L2L3_chem   (g_gap=0.0)
  3. coba_graded_L1L2L3_shakb  (10 Job 48 documented ShakB pairs at g_gap=5.0)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params, build_v2_csrs_from_raw
from v2.engine.optic_eye_map import (
    LaminaL1ONFilter,
    LaminaL2OFFFastFilter,
    LaminaL3OFFSlowFilter,
    build_malecns_2d_eye_map,
)

V200_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_00_parity_and_coba_bench.json"
JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_05_graded_looming_specificity.json"

FRAME_STEPS = 20  # 2.0 ms frames at dt=0.1 ms (matches Arc 5/8A)
L2_SPIKE_HZ = 990.0
L3_SPIKE_HZ = 1500.0
GRADED_GAIN_HZ = 1000.0
L1_DEPOL_MV = 7.0
L2_DEPOL_MV = 7.0
L3_DEPOL_MV = 10.5
DUR_MS = 800.0


def _loom_radius(frac: float) -> float:
    # Accelerating expansion r(t) from 0.05 to 0.95 (smooth l/v-like curve)
    f = min(max(frac, 0.0), 1.0)
    return 0.05 + 0.90 * (f ** 2.2)


def _disc_dark(u: np.ndarray, v: np.ndarray, radius: float) -> np.ndarray:
    rad = np.hypot(u, v)
    return np.clip((radius - rad) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def _run_arm(
    label: str,
    params: V2Params,
    use_graded: bool,
    n: int,
    csrs: dict[str, Any],
    eye: dict[str, Any],
    gap_pairs: list[tuple[int, int, bool]],
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_reps: int = 16,
) -> dict[str, Any]:
    conds = ["Loom_Expand", "Cloud_Dim", "Shrink_Contract", "Static_Bright"]
    B = len(conds) * n_reps
    l1L, u1L, v1L = eye["l1_L"]
    l1R, u1R, v1R = eye["l1_R"]
    l2L, u2L, v2L = eye["l2_L"]
    l2R, u2R, v2R = eye["l2_R"]
    l3L, u3L, v3L = eye["l3_L"]
    l3R, u3R, v3R = eye["l3_R"]

    if use_graded:
        ext_idx_np = np.concatenate([l1L, l1R, l2L, l2R, l3L, l3R]).astype(np.int64)
        graded_idx = ext_idx_np
    else:
        ext_idx_np = np.concatenate([l2L, l2R, l3L, l3R]).astype(np.int64)
        graded_idx = None
    ext_t = torch.from_numpy(ext_idx_np).to(dev)

    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        graded_idx=graded_idx,
        gap_pairs=gap_pairs if (params.mode == "coba" and params.g_gap > 0.0) else None,
        device=dev, seed=2501,
    )

    dt = params.dt
    fms = FRAME_STEPS * dt
    f1L = [LaminaL1ONFilter(len(l1L), fms) for _ in conds]
    f1R = [LaminaL1ONFilter(len(l1R), fms) for _ in conds]
    f2L = [LaminaL2OFFFastFilter(len(l2L), fms) for _ in conds]
    f2R = [LaminaL2OFFFastFilter(len(l2R), fms) for _ in conds]
    f3L = [LaminaL3OFFSlowFilter(len(l3L), fms) for _ in conds]
    f3R = [LaminaL3OFFSlowFilter(len(l3R), fms) for _ in conds]

    n_steps = int(round(DUR_MS / dt))
    start_st = int(round(100.0 / dt))
    dur_s = (n_steps - start_st) * dt * 1e-3

    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    for c0_st in range(0, n_steps, FRAME_STEPS):
        frac = ((c0_st + 0.5 * FRAME_STEPS) * dt) / DUR_MS
        r_exp = _loom_radius(frac)
        r_shr = _loom_radius(1.0 - frac)
        area_dim = float(min(1.0, math.pi * (r_exp ** 2) / 4.0))

        mat = np.zeros((len(ext_idx_np), B), dtype=np.float32)
        for ci, cond in enumerate(conds):
            b0, b1 = ci * n_reps, (ci + 1) * n_reps
            if cond == "Loom_Expand":
                d1L, d1R = _disc_dark(u1L, v1L, r_exp), _disc_dark(u1R, v1R, r_exp)
                d2L, d2R = _disc_dark(u2L, v2L, r_exp), _disc_dark(u2R, v2R, r_exp)
                d3L, d3R = _disc_dark(u3L, v3L, r_exp), _disc_dark(u3R, v3R, r_exp)
            elif cond == "Cloud_Dim":
                d1L = np.full(len(l1L), area_dim, dtype=np.float32)
                d1R = np.full(len(l1R), area_dim, dtype=np.float32)
                d2L = np.full(len(l2L), area_dim, dtype=np.float32)
                d2R = np.full(len(l2R), area_dim, dtype=np.float32)
                d3L = np.full(len(l3L), area_dim, dtype=np.float32)
                d3R = np.full(len(l3R), area_dim, dtype=np.float32)
            elif cond == "Shrink_Contract":
                d1L, d1R = _disc_dark(u1L, v1L, r_shr), _disc_dark(u1R, v1R, r_shr)
                d2L, d2R = _disc_dark(u2L, v2L, r_shr), _disc_dark(u2R, v2R, r_shr)
                d3L, d3R = _disc_dark(u3L, v3L, r_shr), _disc_dark(u3R, v3R, r_shr)
            else:
                d1L = np.zeros(len(l1L), dtype=np.float32)
                d1R = np.zeros(len(l1R), dtype=np.float32)
                d2L = np.zeros(len(l2L), dtype=np.float32)
                d2R = np.zeros(len(l2R), dtype=np.float32)
                d3L = np.zeros(len(l3L), dtype=np.float32)
                d3R = np.zeros(len(l3R), dtype=np.float32)

            r2L, r2R = f2L[ci].step(d2L), f2R[ci].step(d2R)
            r3L, r3R = f3L[ci].step(d3L), f3R[ci].step(d3R)
            if use_graded:
                r1L, r1R = f1L[ci].step(d1L), f1R[ci].step(d1R)
                col = np.concatenate([
                    r1L * L1_DEPOL_MV, r1R * L1_DEPOL_MV,
                    r2L * L2_DEPOL_MV, r2R * L2_DEPOL_MV,
                    r3L * L3_DEPOL_MV, r3R * L3_DEPOL_MV,
                ], axis=0)
            else:
                col = np.concatenate([
                    r2L * L2_SPIKE_HZ, r2R * L2_SPIKE_HZ,
                    r3L * L3_SPIKE_HZ, r3R * L3_SPIKE_HZ,
                ], axis=0)
            mat[:, b0:b1] = col[:, None]

        ten = torch.from_numpy(mat).to(dev)
        if use_graded:
            pi, pp = None, None
            g_idx, g_mv = ext_t, ten
        else:
            pi, pp = sim.configure_poisson_inputs(ext_t, ten, zero_refractory_on_active=True)
            g_idx, g_mv = None, None

        for st in range(c0_st, min(c0_st + FRAME_STEPS, n_steps)):
            spk = sim.step(pi, pp, graded_ext_idx=g_idx, graded_ext_mv=g_mv)
            if st >= start_st:
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                for k, t in ro.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)

    by_cond: dict[str, Any] = {}
    for ci, cond in enumerate(conds):
        c0, c1 = ci * n_reps, (ci + 1) * n_reps
        cd: dict[str, Any] = {"pop_hz": float(pop_hz[c0:c1].mean())}
        for k in ro:
            vals = cpu[k][c0:c1]
            cd[f"{k}_mean"] = float(vals.mean())
            cd[f"{k}_trials"] = [float(x) for x in vals]
        by_cond[cond] = cd

    st_out = {}
    for k in ("LPLC2", "LC4", "GF", "TTMn"):
        st_out[f"{k}_loom_vs_cloud"] = welch_or_exact(by_cond["Loom_Expand"][f"{k}_trials"], by_cond["Cloud_Dim"][f"{k}_trials"])
        st_out[f"{k}_loom_vs_shrink"] = welch_or_exact(by_cond["Loom_Expand"][f"{k}_trials"], by_cond["Shrink_Contract"][f"{k}_trials"])
        st_out[f"{k}_loom_vs_static"] = welch_or_exact(by_cond["Loom_Expand"][f"{k}_trials"], by_cond["Static_Bright"][f"{k}_trials"])

    L, C, S = by_cond["Loom_Expand"], by_cond["Cloud_Dim"], by_cond["Shrink_Contract"]
    checks = {
        "lplc2_loom_gt_cloud_p_lt_0_001": bool(st_out["LPLC2_loom_vs_cloud"]["diff"] > 0 and st_out["LPLC2_loom_vs_cloud"]["p"] < 0.001),
        "lplc2_loom_gt_shrink_p_lt_0_001": bool(st_out["LPLC2_loom_vs_shrink"]["diff"] > 0 and st_out["LPLC2_loom_vs_shrink"]["p"] < 0.001),
        "lc4_loom_gt_cloud_p_lt_0_001": bool(st_out["LC4_loom_vs_cloud"]["diff"] > 0 and st_out["LC4_loom_vs_cloud"]["p"] < 0.001),
        "no_seizure_pop_lt_10hz": bool(max(by_cond[c]["pop_hz"] for c in conds) < 10.0),
    }
    n_pass = sum(int(v) for v in checks.values())
    verdict = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 2 else "FAIL")
    print(
        f"  [{label:26s}] LPLC2 L/C/S={L['LPLC2_mean']:4.1f}/{C['LPLC2_mean']:4.1f}/{S['LPLC2_mean']:4.1f} "
        f"| LC4={L['LC4_mean']:4.1f}/{C['LC4_mean']:4.1f}/{S['LC4_mean']:4.1f} "
        f"| GF={L['GF_mean']:5.1f}/{C['GF_mean']:5.1f}/{S['GF_mean']:5.1f} "
        f"| TTMn={L['TTMn_mean']:4.1f} | pop={L['pop_hz']:.2f} Hz | {verdict} ({n_pass}/{len(checks)})",
        flush=True,
    )
    del sim
    return {
        "label": label,
        "use_graded_L1L2L3": use_graded,
        "g_gap": float(params.g_gap),
        "conditions": by_cond,
        "stats": st_out,
        "checks": checks,
        "checks_passed": f"{n_pass}/{len(checks)}",
        "verdict": verdict,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    v200 = json.loads(V200_JSON.read_text(encoding="utf-8"))
    j48 = json.loads(JOB48_JSON.read_text(encoding="utf-8"))
    ge = float(v200["locked_coba_params"]["g_unit_e"])
    gi = float(v200["locked_coba_params"]["g_unit_i"])
    print(f"[V2.5] Loading MaleCNS v1.0 min_w=1 (locked COBA ge={ge:.4f}, gi={gi:.4f})...", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    eye = build_malecns_2d_eye_map(raw)
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    mp = j48["section_3_shakb_giant_fiber_escape"]["matched_lr_pairs_for_w_gap"]
    gf_l, gf_r = id_to_idx[int(mp["DNp01_GF"]["L"][0])], id_to_idx[int(mp["DNp01_GF"]["R"][0])]
    ttmn_l, ttmn_r = id_to_idx[int(mp["TTMn"]["L"][0])], id_to_idx[int(mp["TTMn"]["R"][0])]
    psi_l, psi_r = id_to_idx[int(mp["PSI"]["L"][0])], id_to_idx[int(mp["PSI"]["R"][0])]
    gci_l = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["L"]]
    gci_r = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["R"]]
    dlmab = [id_to_idx[int(b)] for b in (mp["DLMn_a_b"]["L"] + mp["DLMn_a_b"]["R"])]

    gap_pairs: list[tuple[int, int, bool]] = [
        (gf_l, ttmn_l, True), (gf_r, ttmn_r, True),
        (gf_l, psi_l, True), (gf_r, psi_r, True),
    ]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))

    ro = {
        "LPLC2": torch.tensor(mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "LC4": torch.tensor(mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx), dtype=torch.int64, device=dev),
        "GF": torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev),
        "TTMn": torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev),
        "PSI": torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev),
        "DLMn_ab": torch.tensor(dlmab, dtype=torch.int64, device=dev),
    }

    arms = [
        _run_arm("cuba_exact_spiking_L2L3", V2Params(mode="cuba_exact"), False, n, csrs, eye, gap_pairs, ro, dev),
        _run_arm("coba_graded_L1L2L3_chem", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, g_gap=0.0, graded_gain_hz=GRADED_GAIN_HZ), True, n, csrs, eye, gap_pairs, ro, dev),
        _run_arm("coba_graded_L1L2L3_shakb", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, g_gap=5.0, graded_gain_hz=GRADED_GAIN_HZ), True, n, csrs, eye, gap_pairs, ro, dev),
    ]
    out = {
        "schema_version": "exp_v2_05_v1",
        "dataset": "malecns_v1.0_traced_only",
        "locked_coba_params": v200["locked_coba_params"],
        "eye_map_meta": eye["meta"],
        "stimulus_params": {
            "DUR_MS": DUR_MS, "FRAME_STEPS": FRAME_STEPS,
            "L2_SPIKE_HZ": L2_SPIKE_HZ, "L3_SPIKE_HZ": L3_SPIKE_HZ,
            "GRADED_GAIN_HZ": GRADED_GAIN_HZ,
            "L1_DEPOL_MV": L1_DEPOL_MV, "L2_DEPOL_MV": L2_DEPOL_MV, "L3_DEPOL_MV": L3_DEPOL_MV,
        },
        "arms": arms,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.5] DONE | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
