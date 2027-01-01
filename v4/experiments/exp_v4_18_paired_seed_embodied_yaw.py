"""Volume 4 Track 1a (V4.8a): Paired-Seed 3D Embodied MuJoCo Optomotor Yaw Turning.

Directly tests whether `MaleCNS v1.0`'s genuine visual steering cascade (`HS -> DNp15 -> DNa02`)
produces a statistically significant paired optomotor yaw difference (`Bright_CW - Bright_CCW`)
once shared motor-noise variance is canceled by exact common-random-numbers (CRN) pairing!

Exact Experimental Parity (ZERO per-edge edits, ZERO thorax shortcuts, ZERO V3 edits):
  - `gi = 0.0080`, `oDN1 = 160.0`, `BDN2 = 100.0`, `DNg16 = 120.0`, `ALPHA_RIN = 0.85`, `parity = OFF`
    (the exact `exp_v4_13b` low-bias winning operating point where `HS_RL`, `DNp15_RL`, `DNa02_RL`
    were all strong and `up >= 0.99`).
  - `n = 32` strictly paired flies per condition (2 batches of `n = 16`, `B = 48`, `2,000 ms`,
    seeds `18001` & `18002`):
      1. 3 separate `EmbodiedFlyV32bBody(batch_size=16)` instances ALL reset with the SAME `seed`,
         giving bit-identical initial MuJoCo `qpos`/`qvel` for every paired fly `i`.
      2. `PairedLaneV4GradedSim` wraps `torch.rand`/`torch.randn` strictly when
         `generator is self.rng` and `shape[-1] == 3 * n_flies`, drawing `[..., n_flies]` once
         and repeating identically across `[Bright_CW, Bright_CCW, Static_Grey]`.
  - Reports BOTH unpaired Welch AND paired statistics (`ttest_rel`, `wilcoxon`, `d_z`, sign counts)
    on `CW - CCW`, `CW - Grey`, and `CCW - Grey`.
"""

from __future__ import annotations

import contextlib
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import ttest_rel, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3", "v3/experiments", "v4/engine", "v4/experiments"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from exp_v3_16_directional_snpp_walking import (
    ALPHA_RIN,
    DS_FRAMES,
    FRAME_STEPS,
    _build_directional_pos_map,
    _compute_directional_sens_matrix,
    _pack_poi,
    _pool_top2,
    _scale_csr_rows_by_motor_rin,
)
from exp_v4_09_v42b_eye_to_body_optomotor import (
    GE,
    GRADED_EXT_G,
    GRADED_GAIN_HZ,
    NOISE_MV_STD,
    TAU_M_GRADED_MS,
    _build_steer_rosters,
    _make_lamina_filters,
    _optic_frame_mv,
)
from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD
from v3.engine.job55_rosters import load_v32b_embodied_rosters
from v3.engine.optic_v3 import build_malecns_2d_eye_map
from v4.engine.v4_graded_sim import V4GradedBiophysicalSimulator, V4GradedParams

OUT_JSON = REPO_ROOT / "v4" / "results" / "exp_v4_18_paired_seed_embodied_yaw.json"
GI_VAL = 0.0080
DRIVES = {"oDN1": 160.0, "BDN2": 100.0, "DNg16": 120.0}
DUR_MS = 2000.0
BATCH_SEEDS = [18001, 18002]
N_PER_BATCH = 16
CONDS = ["Bright_CW", "Bright_CCW", "Static_Grey"]


@contextlib.contextmanager
def _paired_rng_lanes(target_rng: torch.Generator, n_conds: int, n_flies: int):
    """Draw [..., n_flies] once and tile identically across all `n_conds` lanes."""
    orig_rand = torch.rand
    orig_randn = torch.randn
    expected_b = n_conds * n_flies

    def _wrap(fn):
        def _paired(*args, **kwargs):
            gen = kwargs.get("generator", None)
            if gen is target_rng and len(args) >= 1:
                shape = args[0]
                if isinstance(shape, (tuple, list, torch.Size)) and len(shape) == 2 and shape[1] == expected_b:
                    base = fn((shape[0], n_flies), *args[1:], **kwargs)
                    return base.repeat(1, n_conds)
            return fn(*args, **kwargs)
        return _paired

    torch.rand = _wrap(orig_rand)  # type: ignore[assignment]
    torch.randn = _wrap(orig_randn)  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.rand = orig_rand  # type: ignore[assignment]
        torch.randn = orig_randn  # type: ignore[assignment]


class PairedLaneV4GradedSim(V4GradedBiophysicalSimulator):
    """Exact `V4GradedBiophysicalSimulator` with bit-identical CRN pairing across condition lanes."""

    def __init__(self, *args, n_conds: int, n_flies: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._n_conds = int(n_conds)
        self._n_flies = int(n_flies)

    @torch.no_grad()
    def step(
        self,
        poi_idx: torch.Tensor | None = None,
        poi_probs: torch.Tensor | None = None,
        graded_ext_idx: torch.Tensor | None = None,
        graded_ext_mv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with _paired_rng_lanes(self.rng, self._n_conds, self._n_flies):
            return super().step(poi_idx, poi_probs, graded_ext_idx, graded_ext_mv)


def _paired_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = a - b
    n = int(len(diff))
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0
    dz = (mean_d / sd_d) if sd_d > 1e-12 else 0.0
    t_res = ttest_rel(a, b)
    t_stat = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
    t_p = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0
    try:
        if np.all(diff == 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            wr = wilcoxon(diff, zero_method="wilcox")
            w_stat, w_p = float(wr.statistic), float(wr.pvalue)
    except Exception:
        w_stat, w_p = 0.0, 1.0
    welch = welch_or_exact(a.tolist(), b.tolist())
    return {
        "n_pairs": n,
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "mean_diff": round(mean_d, 4),
        "sd_diff": round(sd_d, 4),
        "se_diff": round(se_d, 4),
        "d_z": round(dz, 4),
        "paired_t": round(t_stat, 4),
        "paired_p": t_p,
        "wilcoxon_stat": round(w_stat, 3),
        "wilcoxon_p": w_p,
        "n_a_gt_b": int(np.sum(diff > 0.0)),
        "n_a_lt_b": int(np.sum(diff < 0.0)),
        "n_tie": int(np.sum(diff == 0.0)),
        "unpaired_welch_p": float(welch["p"]),
        "unpaired_welch_d": float(welch["d"]),
        "diffs": [round(float(x), 4) for x in diff],
    }


def _verify_crn_self_test(dev: torch.device) -> dict[str, Any]:
    g = torch.Generator(device=dev).manual_seed(777)
    with _paired_rng_lanes(g, 3, 16):
        u = torch.rand((12, 48), generator=g, device=dev, dtype=torch.float32)
        z = torch.randn((10, 48), generator=g, device=dev, dtype=torch.float32)
    eq_u = bool(torch.equal(u[:, :16], u[:, 16:32]) and torch.equal(u[:, :16], u[:, 32:48]))
    eq_z = bool(torch.equal(z[:, :16], z[:, 16:32]) and torch.equal(z[:, :16], z[:, 32:48]))
    assert eq_u and eq_z, "CRN lane pairing self-test FAILED!"
    return {"rand_lanes_bit_identical": eq_u, "randn_lanes_bit_identical": eq_z}


@torch.no_grad()
def _run_paired_batch(
    batch_idx: int,
    seed: int,
    n_flies: int,
    n: int,
    csrs_walk: dict[str, torch.Tensor],
    ro_v3: dict[str, Any],
    dir_map: dict[str, dict[str, np.ndarray]],
    eye: dict[str, Any],
    ext_np: np.ndarray,
    graded_groups: list[tuple],
    tonic_groups: list[tuple[np.ndarray, float]],
    ro_st: dict[str, torch.Tensor],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = len(CONDS) * n_flies
    dt = 0.1
    fms = FRAME_STEPS * dt
    frame_s = fms * 1e-3
    n_frames = int(round(DUR_MS / fms))

    drive_table = {
        "oDN1": ro_v3["dn"]["oDN1"],
        "BDN2": ro_v3["dn"]["BDN2"],
        "DNg16": ro_v3["extra_dns"]["DNg16"],
    }
    arm_specs = [{"name": c, "drives": DRIVES} for c in CONDS]
    sens_idx = ro_v3["all_sens_idx"]
    n_sens = len(sens_idx)
    poi_all_np, base_drive_np, n_drive = _pack_poi(arm_specs, drive_table, sens_idx, n_flies)
    poi_all = torch.from_numpy(poi_all_np).to(dev)
    ext_t = torch.from_numpy(ext_np).to(dev)
    rates_buf = np.zeros((n_drive + n_sens, B), dtype=np.float32)
    rates_buf[:n_drive, :] = base_drive_np

    params = V4GradedParams(
        mode="coba", g_unit_e=GE, g_unit_i=GI_VAL,
        delta_g_sfa=0.10, tau_sfa_gen_ms=120.0, E_k=-75.0,
        graded_gain_hz=GRADED_GAIN_HZ, tau_m_graded_ms=TAU_M_GRADED_MS,
        graded_ext_g=GRADED_EXT_G, graded_noise_mv_std=NOISE_MV_STD,
        graded_mode="sigmoid", graded_v_half_mv=-52.0, graded_k_mv=2.0,
    )
    sim = PairedLaneV4GradedSim(
        n, B, params, W_exc=csrs_walk["W_exc"], W_inh=csrs_walk["W_inh"],
        sfa_idx=ro_v3["vnc_sfa_idx"],
        graded_groups=graded_groups, tonic_groups=tonic_groups,
        device=dev, seed=seed, n_conds=len(CONDS), n_flies=n_flies,
    )

    mn36_t = [torch.tensor(arr, dtype=torch.int64, device=dev) for _, _, arr in ro_v3["mn36_order"]]
    ttmn_l_t = torch.tensor(ro_v3["TTMn_L"], dtype=torch.int64, device=dev)
    ttmn_r_t = torch.tensor(ro_v3["TTMn_R"], dtype=torch.int64, device=dev)
    st_keys = ("HS_L", "HS_R", "DNp15_L", "DNp15_R", "DNa02_L", "DNa02_R", "DNa01_L", "DNa01_R")
    st_acc = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in st_keys}
    pop_acc = torch.zeros(B, dtype=torch.float32, device=dev)

    filters = _make_lamina_filters(eye, fms, CONDS)
    modes = ["resist"] * B
    rg_vec = np.full(B, 0.50, dtype=np.float32)
    cmds = np.zeros((B, N_CMD), dtype=np.float32)
    pert = np.zeros((B, 4), dtype=np.float32)

    yaw_prev = np.zeros(B, dtype=np.float64)
    yaw_unwrapped = np.zeros(B, dtype=np.float64)
    up_acc = np.zeros(B, dtype=np.float64)
    x_start = np.zeros(B, dtype=np.float64)
    max_z = np.zeros(B, dtype=np.float64)

    # Three separate MuJoCo fleets ALL reset with the IDENTICAL seed -> bit-exact paired initial qpos/qvel!
    with (
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b_cw,
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b_ccw,
        EmbodiedFlyV32bBody(batch_size=n_flies, frame_dt_s=frame_s, substeps=5) as b_gry,
    ):
        bodies = [b_cw, b_ccw, b_gry]
        for bd in bodies:
            bd.reset(seed=seed)
        prev_obs = np.concatenate([
            bd.step(cmds[ci * n_flies:(ci + 1) * n_flies], pert[ci * n_flies:(ci + 1) * n_flies])
            for ci, bd in enumerate(bodies)
        ], axis=0)
        init_pos_max_diff = float(max(
            np.abs(prev_obs[:n_flies, 48:54] - prev_obs[n_flies:2 * n_flies, 48:54]).max(),
            np.abs(prev_obs[:n_flies, 48:54] - prev_obs[2 * n_flies:, 48:54]).max(),
        ))
        print(f"  [Batch {batch_idx} seed={seed}] init pose max L-inf diff across 3 fleets = {init_pos_max_diff:.3e}", flush=True)
        x_start[:] = prev_obs[:, 48]
        yaw_prev[:] = prev_obs[:, 53].astype(np.float64)
        prev_tars_f = np.clip(prev_obs[:, 36:42], 0.0, 6.0).copy()

        for fi in range(n_frames):
            t_s = (fi + 0.5) * frame_s
            live_sens, prev_tars_f = _compute_directional_sens_matrix(
                prev_obs, prev_tars_f, frame_s, ro_v3, dir_map, n_sens, B, modes, rg_vec
            )
            rates_buf[n_drive:, :] = live_sens
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(rates_buf).to(dev), zero_refractory_on_active=True)
            g_mv = torch.from_numpy(_optic_frame_mv(eye, filters, CONDS, n_flies, t_s)).to(dev)

            f_counts = [torch.zeros((len(mt), B), dtype=torch.float32, device=dev) for mt in mn36_t]
            f_tl = torch.zeros(B, dtype=torch.float32, device=dev)
            f_tr = torch.zeros(B, dtype=torch.float32, device=dev)
            for _ in range(FRAME_STEPS):
                spk = sim.step(pi, pp, graded_ext_idx=ext_t, graded_ext_mv=g_mv)
                sf = spk.to(torch.float32)
                pop_acc.add_(sf.mean(0))
                f_tl.add_(sf.index_select(0, ttmn_l_t).mean(0))
                f_tr.add_(sf.index_select(0, ttmn_r_t).mean(0))
                for k in st_keys:
                    st_acc[k].add_(sf.index_select(0, ro_st[k]).mean(0))
                for mi, mt in enumerate(mn36_t):
                    f_counts[mi].add_(sf.index_select(0, mt))

            mn_hz = np.zeros((B, 36), dtype=np.float32)
            for mi in range(36):
                mn_hz[:, mi] = _pool_top2(f_counts[mi], frame_s).cpu().numpy()
            cmds[:, 0:36] = mn_hz
            cmds[:, 36] = (f_tl / frame_s).cpu().numpy()
            cmds[:, 37] = (f_tr / frame_s).cpu().numpy()

            obs = np.concatenate([
                bd.step(cmds[ci * n_flies:(ci + 1) * n_flies], pert[ci * n_flies:(ci + 1) * n_flies])
                for ci, bd in enumerate(bodies)
            ], axis=0)
            prev_obs = obs

            ynow = obs[:, 53].astype(np.float64)
            yaw_unwrapped += np.arctan2(np.sin(ynow - yaw_prev), np.cos(ynow - yaw_prev))
            yaw_prev[:] = ynow
            up_acc += obs[:, 54].astype(np.float64)
            max_z = np.maximum(max_z, obs[:, 50].astype(np.float64))

    dyaw_deg = np.rad2deg(yaw_unwrapped)
    dx_mm = prev_obs[:, 48].astype(np.float64) - x_start
    up_arr = up_acc / n_frames
    dur_s = DUR_MS * 1e-3
    pop_hz = (pop_acc / dur_s).cpu().numpy().astype(np.float64)
    st_cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in st_acc.items()}

    out = {"seed": int(seed), "init_pose_max_diff": init_pos_max_diff, "elapsed_sec": round(time.perf_counter() - t0, 2), "conds": {}}
    for ci, c in enumerate(CONDS):
        b0, b1 = ci * n_flies, (ci + 1) * n_flies
        out["conds"][c] = {
            "yaw_deg": dyaw_deg[b0:b1].tolist(),
            "dx_mm": dx_mm[b0:b1].tolist(),
            "upright": up_arr[b0:b1].tolist(),
            "pop_hz": pop_hz[b0:b1].tolist(),
            "HS_RL": (st_cpu["HS_R"][b0:b1] - st_cpu["HS_L"][b0:b1]).tolist(),
            "DNp15_RL": (st_cpu["DNp15_R"][b0:b1] - st_cpu["DNp15_L"][b0:b1]).tolist(),
            "DNa02_RL": (st_cpu["DNa02_R"][b0:b1] - st_cpu["DNa02_L"][b0:b1]).tolist(),
            "bounded": bool(np.all(np.isfinite(dyaw_deg[b0:b1])) and float(max_z[b0:b1].max()) < 50.0),
        }
        print(
            f"    [{c:12s}] yaw={dyaw_deg[b0:b1].mean():+6.2f}±{dyaw_deg[b0:b1].std(ddof=1):5.2f}° "
            f"dx={dx_mm[b0:b1].mean():+5.2f}mm up={up_arr[b0:b1].mean():.3f} "
            f"HS={np.mean(out['conds'][c]['HS_RL']):+6.1f} DNa02={np.mean(out['conds'][c]['DNa02_RL']):+6.2f} "
            f"pop={pop_hz[b0:b1].mean():.2f}",
            flush=True,
        )
    del sim
    return out


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    crn_check = _verify_crn_self_test(dev)
    print(f"[V4.18 V4.8a] CRN self-test OK: {crn_check}", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    ro_v3 = load_v32b_embodied_rosters(raw)
    dir_map, _ = _build_directional_pos_map(raw, ro_v3)
    eye = build_malecns_2d_eye_map(raw)
    ro_st = _build_steer_rosters(raw, ro_v3, dev)
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    l1_idx = np.unique(np.concatenate([eye["l1_L"][0], eye["l1_R"][0]])).astype(np.int64)
    l23_idx = np.unique(np.concatenate([eye["l2_L"][0], eye["l2_R"][0], eye["l3_L"][0], eye["l3_R"][0]])).astype(np.int64)
    ext_np = np.concatenate([eye[k][0] for k in ("l1_L", "l1_R", "l2_L", "l2_R", "l3_L", "l3_R")]).astype(np.int64)
    mi1_tm3_idx = np.unique(np.concatenate([np.where(nt == "Mi1")[0], np.where(nt == "Tm3")[0]])).astype(np.int64)
    t4ab_idx = np.where(np.isin(nt, ["T4a", "T4b"]))[0].astype(np.int64)
    graded_groups = [
        (l1_idx, -52.0, 2.0, GRADED_GAIN_HZ, "sigmoid"),
        (l23_idx, -52.0, 2.0, GRADED_GAIN_HZ, "relu_vrest"),
        (mi1_tm3_idx, -48.5, 2.0, 200.0, "sigmoid"),
    ]
    tonic_groups = [(mi1_tm3_idx, 0.22), (t4ab_idx, 0.06)]
    csrs_walk, rin_meta = _scale_csr_rows_by_motor_rin(raw, alpha=ALPHA_RIN, device=dev)

    batches = []
    for bi, sd in enumerate(BATCH_SEEDS):
        batches.append(_run_paired_batch(
            bi + 1, sd, N_PER_BATCH, n, csrs_walk, ro_v3, dir_map, eye, ext_np,
            graded_groups, tonic_groups, ro_st, dev,
        ))

    pooled = {}
    for c in CONDS:
        pooled[c] = {
            k: np.concatenate([np.asarray(b["conds"][c][k], dtype=np.float64) for b in batches])
            for k in ("yaw_deg", "dx_mm", "upright", "pop_hz", "HS_RL", "DNp15_RL", "DNa02_RL")
        }

    stats = {
        "yaw_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["yaw_deg"], pooled["Bright_CCW"]["yaw_deg"]),
        "yaw_CW_vs_Grey": _paired_stats(pooled["Bright_CW"]["yaw_deg"], pooled["Static_Grey"]["yaw_deg"]),
        "yaw_CCW_vs_Grey": _paired_stats(pooled["Bright_CCW"]["yaw_deg"], pooled["Static_Grey"]["yaw_deg"]),
        "HS_RL_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["HS_RL"], pooled["Bright_CCW"]["HS_RL"]),
        "DNp15_RL_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["DNp15_RL"], pooled["Bright_CCW"]["DNp15_RL"]),
        "DNa02_RL_CW_vs_CCW": _paired_stats(pooled["Bright_CW"]["DNa02_RL"], pooled["Bright_CCW"]["DNa02_RL"]),
    }

    summary_conds = {
        c: {
            "n_flies": int(len(pooled[c]["yaw_deg"])),
            "yaw_deg_mean": round(float(pooled[c]["yaw_deg"].mean()), 3),
            "yaw_deg_sd": round(float(pooled[c]["yaw_deg"].std(ddof=1)), 3),
            "dx_mm_mean": round(float(pooled[c]["dx_mm"].mean()), 3),
            "upright_mean": round(float(pooled[c]["upright"].mean()), 3),
            "pop_hz_mean": round(float(pooled[c]["pop_hz"].mean()), 3),
            "HS_RL_mean": round(float(pooled[c]["HS_RL"].mean()), 2),
            "DNp15_RL_mean": round(float(pooled[c]["DNp15_RL"].mean()), 2),
            "DNa02_RL_mean": round(float(pooled[c]["DNa02_RL"].mean()), 2),
        }
        for c in CONDS
    }

    min_up = min(summary_conds[c]["upright_mean"] for c in CONDS)
    all_bounded = all(b["conds"][c]["bounded"] for b in batches for c in CONDS)
    ycw = stats["yaw_CW_vs_CCW"]
    verdict = {
        "EMBODIED_UPRIGHT_GE_090": bool(min_up >= 0.90),
        "PAIRED_YAW_P05": bool(min_up >= 0.90 and ycw["paired_p"] < 0.05),
        "WILCOXON_YAW_P05": bool(min_up >= 0.90 and ycw["wilcoxon_p"] < 0.05),
        "UNPAIRED_WELCH_YAW_P05": bool(min_up >= 0.90 and ycw["unpaired_welch_p"] < 0.05),
        "DNA02_STEERING_PAIRED_P05": bool(stats["DNa02_RL_CW_vs_CCW"]["paired_p"] < 0.05),
        "HS_DNp15_CASCADE_INTACT": bool(stats["HS_RL_CW_vs_CCW"]["paired_p"] < 1e-10 and stats["DNp15_RL_CW_vs_CCW"]["paired_p"] < 1e-10),
        "ALL_BOUNDED": all_bounded,
        "CRN_INIT_EXACT": all(b["init_pose_max_diff"] == 0.0 for b in batches),
    }

    print(
        f"\n[V4.18 SUMMARY n={len(pooled['Bright_CW']['yaw_deg'])} paired] "
        f"CW-CCW={ycw['mean_diff']:+.3f}°±{ycw['sd_diff']:.3f}° "
        f"(paired t={ycw['paired_t']:+.2f}, p={ycw['paired_p']:.3e}, wilcox p={ycw['wilcoxon_p']:.3e}, "
        f"d_z={ycw['d_z']:+.3f}, {ycw['n_a_gt_b']}>{ycw['n_a_lt_b']})",
        flush=True,
    )
    print(f"  VERDICT: {verdict}", flush=True)

    save_json_finite({
        "experiment": "exp_v4_18_paired_seed_embodied_yaw",
        "milestone": "V4.8a",
        "dataset": "malecns_v1.0_traced_only",
        "config": {"gi": GI_VAL, "drives": DRIVES, "alpha_rin": ALPHA_RIN, "dur_ms": DUR_MS, "batch_seeds": BATCH_SEEDS, "n_per_batch": N_PER_BATCH},
        "crn_self_test": crn_check,
        "rin_meta": rin_meta,
        "summary_conds": summary_conds,
        "paired_stats": stats,
        "verdict": verdict,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }, OUT_JSON)
    print(f"Saved {OUT_JSON} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
