"""Volume 3 V3.2b (exp_v3_08): Fast Upright-Grooming Screen (Target: upright_frac >= 0.85).

Tests the two root causes of tipping diagnosed from `exp_v3_07` `groom_intact_best` (`up=0.519`):
  1. `alpha=0.85` + `gi=0.0062` + `sfa=0.00` over-excited `T3L/T3R CTr_lev` (`149/101` vs `dep 45/75`),
     lifting both hind legs off the floor by `t=100 ms`.
  2. Bilateral `DNg12_all (21 L + 21 R)` + bilateral `DNg16 (1 L + 1 R)` lifted both forelegs
     simultaneously (`T1L lev=333`, `T1R lev=256`).

Strictly zero-shortcut (`@torch.no_grad()`, zero backprop, zero per-edge edits, zero thorax
righting forces, zero `groom_hz` hack, zero CPGs).
3 batch-packed GPU runs (`B=28` each, `N_FLIES=4`, `1,000 ms`, `sens_gain=0.05`, `ge=0.0053`):
  - Batch 1: `alpha=0.85 [0.3, 10.0]`, `gi=0.0068`, `sfa=0.08`
  - Batch 2: `alpha=0.60 [0.4,  5.0]`, `gi=0.0070`, `sfa=0.05`
  - Batch 3: `alpha=0.60 [0.4,  5.0]`, `gi=0.0075`, `sfa=0.00`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite
from v2.engine.job52_rosters import LEGS
from v3.engine.embodied_fly_v32b import (
    EmbodiedFlyV32bBody,
    N_CMD,
    build_v3_sensory_rate_matrix,
    obs_v32b_to_sensory_rates_hz,
)
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_08_upright_grooming_screen.json"

FRAME_STEPS = 20
N_FLIES = 4
DUR_MS = 1000.0
GE = 0.0053
SENS_GAIN = 0.05


def _scale_csr_rows_by_motor_rin(
    raw: dict[str, Any], alpha: float, lo: float, hi: float, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device), {"alpha": 0.0, "lo": 1.0, "hi": 1.0}
    n = int(raw["n_neurons"])
    post = raw["post"]
    sc = raw["signed_cnt"].astype(np.float64)
    deg_in = np.zeros(n, dtype=np.float64)
    np.add.at(deg_in, post, np.abs(sc))
    vm = np.where(raw["node_superclass"] == "vnc_motor")[0]
    deg_med = float(np.median(deg_in[vm][deg_in[vm] > 0]))
    scale = np.ones(n, dtype=np.float32)
    scale[vm] = np.clip((deg_med / np.maximum(deg_in[vm], 50.0)) ** alpha, lo, hi).astype(np.float32)
    raw_scaled = dict(raw)
    raw_scaled["signed_cnt"] = raw["signed_cnt"].astype(np.float32) * scale[post]
    meta = {
        "alpha": float(alpha), "lo": float(lo), "hi": float(hi), "deg_med": deg_med,
        "scale_min": float(scale[vm].min()), "scale_med": float(np.median(scale[vm])), "scale_max": float(scale[vm].max()),
    }
    print(f"  [R_in scaling] {meta}", flush=True)
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device), meta


def _pool_readout(pool_counts: torch.Tensor, frame_s: float, mode: str) -> torch.Tensor:
    rates = pool_counts / frame_s
    if mode == "mean":
        return rates.mean(dim=0)
    if mode == "rms":
        return torch.sqrt((rates * rates).mean(dim=0) + 1e-12)
    if mode == "top2":
        k = min(2, int(rates.shape[0]))
        return torch.topk(rates, k=k, dim=0).values.mean(dim=0)
    raise ValueError(f"Unknown readout mode: {mode}")


def _build_drive_table(raw: dict[str, Any], ro: dict[str, Any]) -> dict[str, np.ndarray]:
    nsd = raw["node_side"].astype(str)
    ed = ro["extra_dns"]
    dng12_all = ed["DNg12_all"]
    dng12_e = ed["DNg12_e"]
    dng16 = ed["DNg16"]
    return {
        "DNg12_all": dng12_all,
        "DNg12_all_L": dng12_all[nsd[dng12_all] == "L"].astype(np.int64),
        "DNg12_e_L": dng12_e[nsd[dng12_e] == "L"].astype(np.int64),
        "DNg16": dng16,
        "DNg16_L": dng16[nsd[dng16] == "L"].astype(np.int64),
        "BM_InOm_L": ro["BM_InOm_L"],
    }


def _pack_poi(arm_specs: list[dict[str, Any]], drive_table: dict[str, np.ndarray], sens_idx: np.ndarray):
    keys = sorted({k for sp in arm_specs for k in sp["drives"]})
    idx_to_row: dict[int, int] = {}
    drive_idx_list: list[int] = []
    for k in keys:
        for ix in drive_table[k]:
            ii = int(ix)
            if ii not in idx_to_row:
                idx_to_row[ii] = len(drive_idx_list)
                drive_idx_list.append(ii)
    drive_idx = np.array(drive_idx_list, dtype=np.int64)
    B = len(arm_specs) * N_FLIES
    base = np.zeros((len(drive_idx), B), dtype=np.float32)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        for k, hz in sp["drives"].items():
            for ix in drive_table[k]:
                base[idx_to_row[int(ix)], b0:b1] = np.maximum(base[idx_to_row[int(ix)], b0:b1], float(hz))
    return np.concatenate([drive_idx, sens_idx.astype(np.int64)], axis=0), base, len(drive_idx)


@torch.no_grad()
def _run_batch(
    batch_name: str,
    arm_specs: list[dict[str, Any]],
    gi: float,
    delta_g_sfa: float,
    alpha_rin: float,
    clamp_bounds: tuple[float, float],
    n: int,
    csrs: dict[str, Any],
    ro: dict[str, Any],
    drive_table: dict[str, np.ndarray],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = len(arm_specs) * N_FLIES
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=gi, delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro["vnc_sfa_idx"] if delta_g_sfa > 0.0 else None,
        device=dev, seed=seed,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro["mn36_order"]]
    ttmn_l_t = torch.tensor(ro["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro["TTMn_R"], dtype=torch.int64, device=dev)
    adn_t = torch.tensor(ro["aDN"], dtype=torch.int64, device=dev)

    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    duty_acc = np.zeros((B, 6), dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)
    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    readout_modes = [str(sp["readout"]) for sp in arm_specs]
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        for _fi in range(n_frames):
            sr = obs_v32b_to_sensory_rates_hz(prev_obs, sens_gain=SENS_GAIN)
            rates_buf[n_drive:, :] = build_v3_sensory_rate_matrix(sr, ro["poi_group_pos"], n_sens, B, LEGS)
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)

            f_counts = [torch.zeros((len(mt), B), dtype=torch.float32, device=dev) for mt in mn36_t]
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                adn_acc.add_(sf.index_select(0, adn_t).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))

            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                cache: dict[str, np.ndarray] = {}
                for ai, rmode in enumerate(readout_modes):
                    if rmode not in cache:
                        cache[rmode] = _pool_readout(f_counts[mi], frame_s, rmode).cpu().numpy()
                    b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
                    mn_hz[b0:b1, mi] = cache[rmode][b0:b1]

            cmds[:, 0:36] = mn_hz
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()
            obs = body.step(cmds, pert)
            prev_obs = obs

            up_acc += obs[:, 54].astype(np.float64)
            roll_max = np.maximum(roll_max, np.abs(np.rad2deg(obs[:, 51].astype(np.float64))))
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))
            prox = obs[:, 55].astype(np.float64)
            prox_max = np.maximum(prox_max, prox)
            prox_acc += prox
            duty_acc += (obs[:, 36:42] > 0.02).astype(np.float64)
            mn_acc += mn_hz

    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    adn_hz = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    mn_mean = mn_acc / n_frames
    duty_mean = duty_acc / n_frames

    out_arms: dict[str, Any] = {}
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        leg_rates = {}
        tars_duty = {}
        for li, leg in enumerate(LEGS):
            m = mn_mean[b0:b1, li * 6:(li + 1) * 6].mean(axis=0)
            leg_rates[leg] = {
                "ThC_pro": float(m[0]), "ThC_ret": float(m[1]),
                "CTr_lev": float(m[2]), "CTr_dep_full": float(m[3]),
                "FTi_flex": float(m[4]), "FTi_ext": float(m[5]),
            }
            tars_duty[leg] = float(duty_mean[b0:b1, li].mean())
        t1 = leg_rates["T1L"]
        t1r = leg_rates["T1R"]
        finite_ok = bool(np.all(np.isfinite(prox_max[b0:b1])) and float(max_z[b0:b1].max()) < 50.0)
        rec = {
            "name": sp["name"], "drives": sp["drives"], "readout": sp["readout"],
            "alpha_rin": alpha_rin, "clamp_bounds": list(clamp_bounds),
            "ge": GE, "gi": gi, "delta_g_sfa": delta_g_sfa, "sens_gain": SENS_GAIN,
            "finite_and_bounded": finite_ok,
            "max_z_mm_global": float(max_z[b0:b1].max()),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_max_trials": [float(x) for x in prox_max[b0:b1]],
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "upright_frac_trials": [float(x) for x in (up_acc[b0:b1] / n_frames)],
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "tarsal_duty_per_leg": tars_duty,
            "leg_mn_rates_hz": leg_rates,
        }
        out_arms[sp["name"]] = rec
        print(
            f"  [{batch_name}:{sp['name']:36s}] up={rec['upright_frac_mean']:.3f} rmax={rec['roll_max_deg_mean']:5.1f}° "
            f"pmax={rec['t1l_prox_max_mean']:.3f} pmean={rec['t1l_prox_mean']:.3f} aDN={rec['aDN_hz_mean']:5.1f} "
            f"| T1L_l={t1['CTr_lev']:3.0f} T1R_l={t1r['CTr_lev']:3.0f} f/e={t1['FTi_flex']:3.0f}/{t1['FTi_ext']:3.0f} "
            f"| T3d={tars_duty['T3L']:.2f}/{tars_duty['T3R']:.2f} pop={rec['pop_hz_mean']:.2f}",
            flush=True,
        )
    print(f"  -> {batch_name} (B={B}) done in {time.perf_counter() - t0:.1f}s", flush=True)
    del sim
    return out_arms


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)

    print("[V3.08] Loading MaleCNS v1.0 min_w=1 + unilateral grooming rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt = _build_drive_table(raw, ro)
    print("[V3.08] Roster counts:", {k: int(len(v)) for k, v in dt.items()}, flush=True)
    n = int(raw["n_neurons"])

    batches: dict[str, Any] = {}
    rin_metas: dict[str, Any] = {}

    csrs_a85, rin_metas["a85"] = _scale_csr_rows_by_motor_rin(raw, alpha=0.85, lo=0.3, hi=10.0, device=dev)
    print("[V3.08] Batch 1: alpha=0.85 [0.3, 10.0], gi=0.0068, sfa=0.08...", flush=True)
    batches["b1_a85_gi68_sfa08"] = _run_batch("b1_a85", [
        {"name": "DNg12_all_L_BM50_DNg16_L_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM50_DNg16_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_bilat_BM50_DNg16_top2", "drives": {"DNg12_all": 200.0, "BM_InOm_L": 50.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_only_top2", "drives": {"DNg12_all_L": 200.0}, "readout": "top2"},
        {"name": "DNg12_e_L_BM50_DNg16_L_top2", "drives": {"DNg12_e_L": 250.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM50_DNg16_L_rms", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "rms"},
        {"name": "nodust_a85_gi68_sfa08_top2", "drives": {}, "readout": "top2"},
    ], 0.0068, 0.08, 0.85, (0.3, 10.0), n, csrs_a85, ro, dt, dev, 5301)
    del csrs_a85

    csrs_a60, rin_metas["a60"] = _scale_csr_rows_by_motor_rin(raw, alpha=0.60, lo=0.4, hi=5.0, device=dev)
    print("[V3.08] Batch 2: alpha=0.60 [0.4, 5.0], gi=0.0070, sfa=0.05...", flush=True)
    batches["b2_a60_gi70_sfa05"] = _run_batch("b2_a60_g70", [
        {"name": "DNg12_all_L_BM50_DNg16_L_a60_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_bilat_BM50_DNg16_a60_top2", "drives": {"DNg12_all": 200.0, "BM_InOm_L": 50.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM50_DNg16_a60_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM100_DNg16_L_a60_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 100.0, "DNg16_L": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_only_a60_top2", "drives": {"DNg12_all_L": 200.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM50_DNg16_L_a60_rms", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "rms"},
        {"name": "nodust_a60_gi70_sfa05_top2", "drives": {}, "readout": "top2"},
    ], 0.0070, 0.05, 0.60, (0.4, 5.0), n, csrs_a60, ro, dt, dev, 5302)

    print("[V3.08] Batch 3: alpha=0.60 [0.4, 5.0], gi=0.0075, sfa=0.00...", flush=True)
    batches["b3_a60_gi75_sfa00"] = _run_batch("b3_a60_g75", [
        {"name": "DNg12_all_L_BM50_DNg16_L_a60_gi75_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_bilat_BM50_DNg16_a60_gi75_top2", "drives": {"DNg12_all": 200.0, "BM_InOm_L": 50.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM50_DNg16_a60_gi75_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM100_DNg16_L_a60_gi75_top2", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 100.0, "DNg16_L": 300.0}, "readout": "top2"},
        {"name": "DNg12_all_L_only_a60_gi75_top2", "drives": {"DNg12_all_L": 200.0}, "readout": "top2"},
        {"name": "DNg12_all_L_BM50_DNg16_L_a60_gi75_rms", "drives": {"DNg12_all_L": 200.0, "BM_InOm_L": 50.0, "DNg16_L": 300.0}, "readout": "rms"},
        {"name": "nodust_a60_gi75_sfa00_top2", "drives": {}, "readout": "top2"},
    ], 0.0075, 0.00, 0.60, (0.4, 5.0), n, csrs_a60, ro, dt, dev, 5303)
    del csrs_a60

    all_bounded = all(a["finite_and_bounded"] for b in batches.values() for a in b.values())
    out = {
        "schema_version": "exp_v3_08_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "roster_counts": {k: int(len(v)) for k, v in dt.items()},
        "rin_metas": rin_metas,
        "batches": batches,
        "all_finite_bounded": all_bounded,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.08] ALL_BOUNDED={all_bounded} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
