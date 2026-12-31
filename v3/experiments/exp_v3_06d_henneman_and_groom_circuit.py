"""Volume 3 V3.2b (exp_v3_06d): Henneman Pool Readout, R_in alpha=0.85 & Grooming DNs (DNg12/aDN/DNg16).

Strictly zero-shortcut, global-law probe (ZERO backprop, ZERO per-edge edits, ZERO DC sub,
ZERO thorax shortcuts, ZERO groom_hz flag hack, ZERO CPG oscillators):
  1. Henneman recruitment-ordered pool readout applied IDENTICALLY to ALL 36 MN pools:
       - `mean`: uniform pool average (baseline)
       - `rms`:  sqrt(mean(r_i^2)) (gentle active-unit weighting)
       - `top2`: mean of top-2 active MNs per pool (models 1-3 slow/intermediate MNs driving force)
  2. Stronger unsupervised Turrigiano surface-area `R_in` scaling on `vnc_motor`:
     `alpha = 0.85`, clamped `[0.3, 10.0]` vs `alpha = 0.00`.
  3. True canonical grooming command DNs discovered in the CPU 2-hop audit WITHOUT `BM_InOm_L`
     saturation: `DNg12_all (42)`, `DNg12_e (6)`, `aDN (4)`, plus `BM_50 + DNg12 + DNg16`!
  4. Global muscle half-activation scalar check: `K_half_hz = 25.0` vs `50.0` (exact algebraic map
     `r_eff = r * (50.0 / K_half_hz)` so worker `r_eff / (r_eff + 50.0) == r / (r + K_half_hz)`).

3 packed GPU batches (`B=28` each, `N_FLIES=4`, `1,200 ms`).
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

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_06d_henneman_and_groom_circuit.json"

FRAME_STEPS = 20
N_FLIES = 4
DUR_MS = 1200.0


def _smooth_gauss(x: np.ndarray, bin_ms: float = 10.0, sigma_ms: float = 15.0) -> np.ndarray:
    half = int(round(3.0 * sigma_ms / bin_ms))
    t = np.arange(-half, half + 1, dtype=np.float64) * bin_ms
    k = np.exp(-0.5 * (t / sigma_ms) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def _tripod_cycles(tri_sm: np.ndarray, hyst_hz: float = 5.0) -> float:
    st, flips = 0, 0
    for v in tri_sm:
        ns = 1 if (st <= 0 and v > hyst_hz) else (-1 if (st >= 0 and v < -hyst_hz) else st)
        if st != 0 and ns != st:
            flips += 1
        st = ns
    return float(flips / 2.0)


def _scale_csr_rows_by_motor_rin(raw: dict[str, Any], alpha: float, lo: float, hi: float, device: torch.device) -> dict[str, torch.Tensor]:
    if alpha == 0.0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device)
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
    raw_scaled["signed_cnt"] = (raw["signed_cnt"].astype(np.float32) * scale[post])
    print(f"  [R_in scaling] alpha={alpha:.2f} deg_med={deg_med:.0f} scale[vm] min={scale[vm].min():.2f} med={np.median(scale[vm]):.2f} max={scale[vm].max():.2f}", flush=True)
    return build_v2_csrs_from_raw(raw_scaled, w_syn=0.275, device=device)


def _pool_readout_vec(pool_counts: torch.Tensor, frame_s: float, mode: str) -> torch.Tensor:
    """Global Henneman pool readout (identical rule across all 36 MN pools). pool_counts: [K, B]."""
    rates = pool_counts / frame_s
    if mode == "mean":
        return rates.mean(dim=0)
    if mode == "rms":
        return torch.sqrt((rates * rates).mean(dim=0) + 1e-12)
    if mode == "top2":
        k = min(2, int(rates.shape[0]))
        return torch.topk(rates, k=k, dim=0).values.mean(dim=0)
    raise ValueError(f"Unknown readout mode: {mode}")


def _build_drive_table(ro: dict[str, Any]) -> dict[str, np.ndarray]:
    ed = ro["extra_dns"]
    return {
        "oDN1": ro["dn"]["oDN1"],
        "BDN2": ro["dn"]["BDN2"],
        "DNg16": ed["DNg16"],
        "DNg12_all": ed["DNg12_all"],
        "DNg12_e": ed["DNg12_e"],
        "aDN": ro["aDN"],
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
    ge: float,
    gi: float,
    delta_g_sfa: float,
    alpha_rin: float,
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
    ds_frames = 5
    n_ds = n_frames // ds_frames

    sens_idx = ro["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V3Params(mode="coba", g_unit_e=ge, g_unit_i=gi, delta_g_sfa=delta_g_sfa, tau_sfa_gen_ms=120.0, E_k=-75.0)
    sim = V3BiophysicalSimulator(
        n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"],
        sfa_idx=ro["vnc_sfa_idx"] if delta_g_sfa > 0.0 else None,
        device=dev, seed=seed,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro["mn36_order"]]
    ttmn_l_t = torch.tensor(ro["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro["TTMn_R"], dtype=torch.int64, device=dev)
    adn_t = torch.tensor(ro["aDN"], dtype=torch.int64, device=dev)

    x_start = np.zeros(B, dtype=np.float64)
    path_fwd = np.zeros(B, dtype=np.float64)
    spd_acc = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    roll_max = np.zeros(B, dtype=np.float64)
    prox_max = np.zeros(B, dtype=np.float64)
    prox_acc = np.zeros(B, dtype=np.float64)
    mn_acc = np.zeros((B, 36), dtype=np.float64)
    adn_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)
    ds_thc_pro = np.zeros((n_ds, B, 6), dtype=np.float32)
    ds_thc_ret = np.zeros((n_ds, B, 6), dtype=np.float32)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    sg_vec = np.array([float(sp.get("sens_gain", 0.05)) for sp in arm_specs for _ in range(N_FLIES)], dtype=np.float32)
    readout_modes = [str(sp["readout"]) for sp in arm_specs]
    k_scale_vec = np.array([50.0 / float(sp.get("k_half_hz", 50.0)) for sp in arm_specs for _ in range(N_FLIES)], dtype=np.float32)

    with EmbodiedFlyV32bBody(batch_size=B, frame_dt_s=frame_s, substeps=5) as body:
        body.reset(seed=seed)
        prev_obs = body.step(cmds, pert)
        x_start[:] = prev_obs[:, 48]
        for fi in range(n_frames):
            sr = obs_v32b_to_sensory_rates_hz(prev_obs, sens_gain=1.0)
            for k in sr:
                shape_pad = (B,) + (1,) * (sr[k].ndim - 1)
                sr[k] = np.clip(sr[k] * sg_vec.reshape(shape_pad), 0.0, 220.0).astype(np.float32)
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
                # Compute all 3 modes cleanly per batch slice (global rule per arm)
                cache: dict[str, np.ndarray] = {}
                for ai, rmode in enumerate(readout_modes):
                    if rmode not in cache:
                        cache[rmode] = _pool_readout_vec(f_counts[mi], frame_s, rmode).cpu().numpy()
                    b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
                    mn_hz[b0:b1, mi] = cache[rmode][b0:b1]

            # Exact algebraic K_half_hz scaling (r_eff / (r_eff + 50) == r / (r + K_half))
            cmds[:, 0:36] = mn_hz * k_scale_vec[:, None]
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()
            obs = body.step(cmds, pert)
            prev_obs = obs

            spd_now = obs[:, 59].astype(np.float64)
            path_fwd += spd_now * frame_s
            spd_acc += spd_now
            up_acc += obs[:, 54].astype(np.float64)
            roll_max = np.maximum(roll_max, np.abs(np.rad2deg(obs[:, 51].astype(np.float64))))
            prox = obs[:, 55].astype(np.float64)
            prox_max = np.maximum(prox_max, prox)
            prox_acc += prox
            mn_acc += mn_hz
            bi = fi // ds_frames
            if bi < n_ds:
                ds_thc_pro[bi] += mn_hz[:, 0:36:6] / ds_frames
                ds_thc_ret[bi] += mn_hz[:, 1:36:6] / ds_frames

    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    adn_hz = (adn_acc / dur_s).cpu().numpy().astype(np.float64)
    mn_mean = mn_acc / n_frames
    out_arms: dict[str, Any] = {}
    burn = min(20, n_ds // 4)
    for ai, sp in enumerate(arm_specs):
        b0, b1 = ai * N_FLIES, (ai + 1) * N_FLIES
        cyc = []
        for b in range(b0, b1):
            ta = np.mean([ds_thc_pro[burn:, b, li] - ds_thc_ret[burn:, b, li] for li in (0, 3, 4)], axis=0)
            tb = np.mean([ds_thc_pro[burn:, b, li] - ds_thc_ret[burn:, b, li] for li in (1, 2, 5)], axis=0)
            cyc.append(_tripod_cycles(_smooth_gauss(ta - tb)))
        leg_rates = {}
        for li, leg in enumerate(LEGS):
            m = mn_mean[b0:b1, li * 6:(li + 1) * 6].mean(axis=0)
            leg_rates[leg] = {
                "ThC_pro": float(m[0]), "ThC_ret": float(m[1]),
                "CTr_lev": float(m[2]), "CTr_dep_full": float(m[3]),
                "FTi_flex": float(m[4]), "FTi_ext": float(m[5]),
            }
        t1 = leg_rates["T1L"]
        rec = {
            "name": sp["name"], "drives": sp["drives"],
            "readout": sp["readout"], "k_half_hz": float(sp.get("k_half_hz", 50.0)),
            "sens_gain": float(sp.get("sens_gain", 0.05)),
            "ge": ge, "gi": gi, "delta_g_sfa": delta_g_sfa, "alpha_rin": alpha_rin,
            "dx_mm_mean": float(dx_mm[b0:b1].mean()),
            "dx_mm_trials": [float(x) for x in dx_mm[b0:b1]],
            "path_fwd_mm_mean": float(path_fwd[b0:b1].mean()),
            "fwd_speed_mm_s_mean": float((spd_acc[b0:b1] / n_frames).mean()),
            "upright_frac_mean": float((up_acc[b0:b1] / n_frames).mean()),
            "roll_max_deg_mean": float(roll_max[b0:b1].mean()),
            "thc_cycles_mean": float(np.mean(cyc)),
            "t1l_prox_max_mean": float(prox_max[b0:b1].mean()),
            "t1l_prox_max_trials": [float(x) for x in prox_max[b0:b1]],
            "t1l_prox_mean": float((prox_acc[b0:b1] / n_frames).mean()),
            "aDN_hz_mean": float(adn_hz[b0:b1].mean()),
            "pop_hz_mean": float(pop_hz[b0:b1].mean()),
            "leg_mn_rates_hz": leg_rates,
        }
        out_arms[sp["name"]] = rec
        print(
            f"  [{batch_name}:{sp['name']:32s}] dx={rec['dx_mm_mean']:+5.2f} up={rec['upright_frac_mean']:.2f} rmax={rec['roll_max_deg_mean']:5.1f}° cyc={rec['thc_cycles_mean']:4.1f} "
            f"| pmax={rec['t1l_prox_max_mean']:.3f} aDN={rec['aDN_hz_mean']:5.1f} "
            f"| T1L p/r/l/d/f/e={t1['ThC_pro']:4.0f}/{t1['ThC_ret']:3.0f}/{t1['CTr_lev']:3.0f}/{t1['CTr_dep_full']:3.0f}/{t1['FTi_flex']:3.0f}/{t1['FTi_ext']:4.0f} | pop={rec['pop_hz_mean']:.2f}",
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
    print("[V3.06d] Loading MaleCNS v1.0 min_w=1...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    ro = load_v32b_embodied_rosters(raw)
    dt = _build_drive_table(ro)
    n = int(raw["n_neurons"])

    res: dict[str, Any] = {}
    csrs_a0 = _scale_csr_rows_by_motor_rin(raw, alpha=0.0, lo=0.3, hi=10.0, device=dev)
    print("[V3.06d] Batch 1: alpha=0.00 + Henneman readout (mean/rms/top2) + DNg12_all...", flush=True)
    res["b1_a0_henneman"] = _run_batch("b1_a0_h", [
        {"name": "oDN1_BDN2_DNg16_a0_mean", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "mean"},
        {"name": "oDN1_BDN2_DNg16_a0_rms", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "rms"},
        {"name": "oDN1_BDN2_DNg16_a0_top2", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_500_a0_rms", "drives": {"oDN1": 500.0, "BDN2": 400.0}, "readout": "rms"},
        {"name": "oDN1_BDN2_500_a0_top2", "drives": {"oDN1": 500.0, "BDN2": 400.0}, "readout": "top2"},
        {"name": "nodrive_a0_top2", "drives": {}, "readout": "top2"},
        {"name": "DNg12_all_only_a0_top2", "drives": {"DNg12_all": 200.0}, "readout": "top2"},
    ], 0.0053, 0.0065, 0.10, 0.0, n, csrs_a0, ro, dt, dev, 4901)
    del csrs_a0

    csrs_a85 = _scale_csr_rows_by_motor_rin(raw, alpha=0.85, lo=0.3, hi=10.0, device=dev)
    print("[V3.06d] Batch 2: alpha=0.85 [0.3,10] + Henneman + K_half=25 vs 50 (walk)...", flush=True)
    res["b2_a85_walk"] = _run_batch("b2_a85_w", [
        {"name": "oDN1_BDN2_DNg16_a85_mean", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "mean"},
        {"name": "oDN1_BDN2_DNg16_a85_top2", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_500_a85_top2", "drives": {"oDN1": 500.0, "BDN2": 400.0}, "readout": "top2"},
        {"name": "oDN1_BDN2_DNg16_a85_K25_top2", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "top2", "k_half_hz": 25.0},
        {"name": "oDN1_BDN2_500_a85_K25_rms", "drives": {"oDN1": 500.0, "BDN2": 400.0}, "readout": "rms", "k_half_hz": 25.0},
        {"name": "oDN1_BDN2_DNg16_a85_K25_mean", "drives": {"oDN1": 350.0, "BDN2": 250.0, "DNg16": 300.0}, "readout": "mean", "k_half_hz": 25.0},
        {"name": "nodrive_a85_top2", "drives": {}, "readout": "top2"},
    ], 0.0053, 0.0062, 0.10, 0.85, n, csrs_a85, ro, dt, dev, 4902)

    print("[V3.06d] Batch 3: Canonical grooming DNs (DNg12_all/e, aDN, DNg16) w/ alpha=0.85...", flush=True)
    res["b3_a85_groom"] = _run_batch("b3_a85_g", [
        {"name": "DNg12_all_only_top2", "drives": {"DNg12_all": 200.0}, "readout": "top2"},
        {"name": "DNg12_e_only_top2", "drives": {"DNg12_e": 250.0}, "readout": "top2"},
        {"name": "aDN_only_top2", "drives": {"aDN": 250.0}, "readout": "top2"},
        {"name": "BM_50_DNg12_all_top2", "drives": {"BM_InOm_L": 50.0, "DNg12_all": 200.0}, "readout": "top2"},
        {"name": "BM_50_DNg12_all_DNg16_top2", "drives": {"BM_InOm_L": 50.0, "DNg12_all": 200.0, "DNg16": 300.0}, "readout": "top2"},
        {"name": "BM_50_DNg12_e_DNg16_mean", "drives": {"BM_InOm_L": 50.0, "DNg12_e": 250.0, "DNg16": 300.0}, "readout": "mean"},
        {"name": "nodust_a85_top2", "drives": {}, "readout": "top2"},
    ], 0.0053, 0.0062, 0.00, 0.85, n, csrs_a85, ro, dt, dev, 4903)

    out = {
        "schema_version": "exp_v3_06d_v1",
        "dataset": "malecns_v1.0_traced_only",
        "body_backend": "mujoco_4_2_v32b_splayed_bio_t1_hill_zero_shortcut",
        "batches": res,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.06d] DONE in {out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
