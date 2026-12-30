"""Arc 7C (G_7C): Whole-Brain Bilateral Pixel-to-Optomotor (Pixels -> T4/T5 Shunting -> HS/VS -> DN).

Strict discipline:
  - 138,639 neurons (FlyWire v783, zero per-edge weight edits, min_w=1)
  - NT_HYGIENE (mute_fc2_5ht=False; flips GABA/Glut/Histamine +1 edges negative, mutes DA/OA/5HT except FC2)
  - Symmetric bilateral Arc 5.5 T5ShuntingSimulator (mode='shunting_ca' on ALL T5a-d, both eyes)
  - Exact Mac Job 39 verified bilateral L2/L3 (u_norm, v_norm) coordinates & CW/CCW truth table:
      I(u, t) = 0.5 + 0.5 * sin(2*pi*(k_u * u_norm - speed_u * t))
      dark    = 1.0 - I(u, t)
      World CW  rotation (L_b_R_a): L speed_u = -|s|, R speed_u = +|s| -> HS_R >> HS_L, DNp15_R >> DNp15_L
      World CCW rotation (L_a_R_b): L speed_u = +|s|, R speed_u = -|s| -> HS_L >> HS_R, DNp15_L >> DNp15_R
  - ZERO DC subtraction, ZERO subtype hacks, @torch.no_grad(), zero backprop.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "experiments/arc3", "experiments/arc4", "experiments/arc5", "experiments/arc5_5"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import ct1_local
import riverbed_v4 as rv4
import t5_shunting_engine as t5e
from experiments.arc6.cx_utils import DATA_FLYWIRE, save_json_finite, welch_or_exact
from src.neurons import LIFParams

RESULTS_ARC7 = REPO_ROOT / "results" / "arc7"
BP38_JSON = RESULTS_ARC7 / "audit_arc7_7a_7b_7c_blueprint_mac.json"
BP39_JSON = RESULTS_ARC7 / "audit_arc7_job39_malecns7a_and_bilateral_eye_mac.json"

FRAME_STEPS = 20          # 2.0 ms frames
TAU_L3_MS = 45.0
DRIVE_L3_HZ = ct1_local.L3_HZ
K_U = 1.5                 # spatial cycles across [-1, 1] normalized eye
SPEED_U = 2.0             # temporal drift (cycles/s) -> 60 deg/s equivalent


def _ridx(rosters: dict[str, Any], key: str) -> list[int]:
    return [int(r["idx"]) for r in rosters[key]["neurons"]]


@torch.no_grad()
def _run_pixel_cond(
    sim: t5e.T5ShuntingSimulator,
    apl: rv4.FullConnectomeGradedAPL,
    l2_L: tuple[np.ndarray, np.ndarray],
    l3_L: tuple[np.ndarray, np.ndarray],
    l2_R: tuple[np.ndarray, np.ndarray],
    l3_R: tuple[np.ndarray, np.ndarray],
    readouts: dict[str, torch.Tensor],
    cond: str,
    seed: int,
    dur_ms: float = 1200.0,
    readout_start_ms: float = 200.0,
) -> dict[str, np.ndarray]:
    B = sim.batch_size
    dt = sim.params.dt
    ns = int(round(dur_ms / dt))
    start_st = int(round(readout_start_ms / dt))
    l2L_idx, l2L_u = l2_L
    l3L_idx, l3L_u = l3_L
    l2R_idx, l2R_u = l2_R
    l3R_idx, l3R_u = l3_R

    poi_all = torch.from_numpy(np.concatenate([l2L_idx, l2R_idx, l3L_idx, l3R_idx]).astype(np.int64)).to(sim.device)
    n2L, n2R, n3L, n3R = len(l2L_idx), len(l2R_idx), len(l3L_idx), len(l3R_idx)

    flt2L = t5e.AdaptingL2Filter(n2L, frame_ms=FRAME_STEPS * dt)
    flt2R = t5e.AdaptingL2Filter(n2R, frame_ms=FRAME_STEPS * dt)
    alpha_l3 = 1.0 - math.exp(-(FRAME_STEPS * dt) / TAU_L3_MS)
    l3L_f = np.zeros(n3L, dtype=np.float32)
    l3R_f = np.zeros(n3R, dtype=np.float32)

    sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed)
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=sim.device) for k in readouts}

    for c0 in range(0, ns, FRAME_STEPS):
        t_s = ((c0 + 0.5 * FRAME_STEPS) * dt) * 1e-3
        if cond == "CW":
            # World CW (L_b_R_a): L = -SPEED_U, R = +SPEED_U (crisp 33% duty-cycle dark bars for AdaptingL2 OFF)
            d2L = (np.sin(2.0 * math.pi * (K_U * l2L_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
            d3L = (np.sin(2.0 * math.pi * (K_U * l3L_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
            d2R = (np.sin(2.0 * math.pi * (K_U * l2R_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
            d3R = (np.sin(2.0 * math.pi * (K_U * l3R_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
        elif cond == "CCW":
            # World CCW (L_a_R_b): L = +SPEED_U, R = -SPEED_U
            d2L = (np.sin(2.0 * math.pi * (K_U * l2L_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
            d3L = (np.sin(2.0 * math.pi * (K_U * l3L_u - SPEED_U * t_s)) < -0.5).astype(np.float32)
            d2R = (np.sin(2.0 * math.pi * (K_U * l2R_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
            d3R = (np.sin(2.0 * math.pi * (K_U * l3R_u + SPEED_U * t_s)) < -0.5).astype(np.float32)
        elif cond == "Flicker":
            val = 1.0 if (math.sin(2.0 * math.pi * SPEED_U * t_s) < -0.5) else 0.0
            d2L = np.full(n2L, val, dtype=np.float32); d3L = np.full(n3L, val, dtype=np.float32)
            d2R = np.full(n2R, val, dtype=np.float32); d3R = np.full(n3R, val, dtype=np.float32)
        else:  # Static_Dark
            d2L = np.zeros(n2L, dtype=np.float32); d3L = np.zeros(n3L, dtype=np.float32)
            d2R = np.zeros(n2R, dtype=np.float32); d3R = np.zeros(n3R, dtype=np.float32)

        r2L = flt2L.step(d2L); r2R = flt2R.step(d2R)
        l3L_f += alpha_l3 * (d3L - l3L_f); l3R_f += alpha_l3 * (d3R - l3R_f)
        r_vec = np.concatenate([r2L, r2R, DRIVE_L3_HZ * l3L_f, DRIVE_L3_HZ * l3R_f], axis=0)[:, None]
        rates = torch.from_numpy(np.broadcast_to(r_vec, (len(r_vec), B)).copy()).to(sim.device)
        pi, pp = sim.configure_poisson_inputs(poi_all, rates, zero_refractory_on_active=True)

        for st in range(c0, min(c0 + FRAME_STEPS, ns)):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            if st >= start_st:
                sf = spk.to(torch.float32)
                for k, t in readouts.items():
                    cnt[k].add_(sf.index_select(0, t).mean(0))

    dur_s = (dur_ms - readout_start_ms) * 1e-3
    return {k: (v / dur_s).cpu().numpy() for k, v in cnt.items()}


@torch.no_grad()
def _run_closed_loop_optomotor(
    sim: t5e.T5ShuntingSimulator,
    apl: rv4.FullConnectomeGradedAPL,
    l2_L: tuple[np.ndarray, np.ndarray],
    l3_L: tuple[np.ndarray, np.ndarray],
    l2_R: tuple[np.ndarray, np.ndarray],
    l3_R: tuple[np.ndarray, np.ndarray],
    hs_L_t: torch.Tensor,
    hs_R_t: torch.Tensor,
    dnp15_L_t: torch.Tensor,
    dnp15_R_t: torch.Tensor,
    all_t5_t: torch.Tensor,
    mode_driver: str,
    ablate_t5: bool,
    k_opt_dps_per_hz: float,
    world_slip_dps: float,
    seed: int,
    n_blocks: int = 24,
    block_ms: float = 50.0,
) -> dict[str, Any]:
    """Closed-loop optomotor drift stabilization; ZERO DC subtraction."""
    B = sim.batch_size
    dt = sim.params.dt
    l2L_idx, l2L_u = l2_L; l3L_idx, l3L_u = l3_L
    l2R_idx, l2R_u = l2_R; l3R_idx, l3R_u = l3_R
    poi_all = torch.from_numpy(np.concatenate([l2L_idx, l2R_idx, l3L_idx, l3R_idx]).astype(np.int64)).to(sim.device)
    n2L, n2R, n3L, n3R = len(l2L_idx), len(l2R_idx), len(l3L_idx), len(l3R_idx)

    # Per-lane filters & phase
    flt2L = [t5e.AdaptingL2Filter(n2L, frame_ms=FRAME_STEPS * dt) for _ in range(B)]
    flt2R = [t5e.AdaptingL2Filter(n2R, frame_ms=FRAME_STEPS * dt) for _ in range(B)]
    l3L_f = np.zeros((n3L, B), dtype=np.float32)
    l3R_f = np.zeros((n3R, B), dtype=np.float32)
    alpha_l3 = 1.0 - math.exp(-(FRAME_STEPS * dt) / TAU_L3_MS)

    sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed)
    phase_L = np.zeros(B, dtype=np.float64)
    phase_R = np.zeros(B, dtype=np.float64)
    fly_turn_dps = np.zeros(B, dtype=np.float64)
    slip_hist = np.zeros((n_blocks, B), dtype=np.float64)
    diff_hist = np.zeros((n_blocks, B), dtype=np.float64)

    blk_steps = int(round(block_ms / dt))
    blk_s = block_ms * 1e-3
    frame_s = (FRAME_STEPS * dt) * 1e-3

    for bi in range(n_blocks):
        sp_hsL = torch.zeros(B, device=sim.device)
        sp_hsR = torch.zeros(B, device=sim.device)
        sp_dL = torch.zeros(B, device=sim.device)
        sp_dR = torch.zeros(B, device=sim.device)

        # World slip > 0 (CW): L sees -speed, R sees +speed; fly CW turn reduces slip!
        net_slip_dps = world_slip_dps - fly_turn_dps
        speed_R = net_slip_dps / 30.0   # 60 dps -> 2.0 cycles/s
        speed_L = -speed_R

        for f0 in range(0, blk_steps, FRAME_STEPS):
            phase_L += speed_L * frame_s
            phase_R += speed_R * frame_s
            r_mat = np.zeros((n2L + n2R + n3L + n3R, B), dtype=np.float32)
            for b in range(B):
                d2L = (np.sin(2.0 * math.pi * (K_U * l2L_u - phase_L[b])) < -0.5).astype(np.float32)
                d3L = (np.sin(2.0 * math.pi * (K_U * l3L_u - phase_L[b])) < -0.5).astype(np.float32)
                d2R = (np.sin(2.0 * math.pi * (K_U * l2R_u - phase_R[b])) < -0.5).astype(np.float32)
                d3R = (np.sin(2.0 * math.pi * (K_U * l3R_u - phase_R[b])) < -0.5).astype(np.float32)
                r_mat[:n2L, b] = flt2L[b].step(d2L)
                r_mat[n2L:n2L + n2R, b] = flt2R[b].step(d2R)
                l3L_f[:, b] += alpha_l3 * (d3L - l3L_f[:, b])
                l3R_f[:, b] += alpha_l3 * (d3R - l3R_f[:, b])
            r_mat[n2L + n2R:n2L + n2R + n3L, :] = DRIVE_L3_HZ * l3L_f
            r_mat[n2L + n2R + n3L:, :] = DRIVE_L3_HZ * l3R_f
            pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(sim.device), zero_refractory_on_active=True)

            for _ in range(min(FRAME_STEPS, blk_steps - f0)):
                if ablate_t5:
                    sim.delay_buf[sim.delay_ptr, all_t5_t, :] = False
                apl.inject_into_g(sim.g)
                spk = sim.step(pi, pp)
                if ablate_t5:
                    spk[all_t5_t, :] = False
                    sim.v[all_t5_t, :] = sim.params.v_rest
                    sim.g[all_t5_t, :] = 0.0
                    sim.delay_buf[(sim.delay_ptr - 1) % sim.params.delay_steps, all_t5_t, :] = False
                apl.update(spk)
                sf = spk.to(torch.float32)
                sp_hsL.add_(sf.index_select(0, hs_L_t).mean(0))
                sp_hsR.add_(sf.index_select(0, hs_R_t).mean(0))
                sp_dL.add_(sf.index_select(0, dnp15_L_t).mean(0))
                sp_dR.add_(sf.index_select(0, dnp15_R_t).mean(0))

        hs_diff = ((sp_hsR - sp_hsL) / blk_s).cpu().numpy()
        dn_diff = ((sp_dR - sp_dL) / blk_s).cpu().numpy()
        if mode_driver == "hs":
            diff_hz = hs_diff
            fly_turn_dps = k_opt_dps_per_hz * diff_hz
        elif mode_driver == "dnp15":
            diff_hz = dn_diff
            fly_turn_dps = k_opt_dps_per_hz * diff_hz
        else:
            diff_hz = hs_diff
            fly_turn_dps = np.zeros(B, dtype=np.float64)

        slip_hist[bi] = np.abs(world_slip_dps - fly_turn_dps)
        diff_hist[bi] = diff_hz

    late_slip = slip_hist[-10:].mean(axis=0)  # final 500 ms
    return {
        "driver": mode_driver,
        "ablate_t5": bool(ablate_t5),
        "world_slip_dps": float(world_slip_dps),
        "k_opt_dps_per_hz": float(k_opt_dps_per_hz),
        "late_abs_slip_mean_dps": float(late_slip.mean()),
        "late_abs_slip_sd_dps": float(late_slip.std(ddof=1)),
        "late_abs_slip_lanes": [float(x) for x in late_slip],
        "late_diff_mean_hz": float(diff_hist[-10:].mean()),
        "slip_reduction_pct": float((1.0 - late_slip.mean() / max(1e-6, abs(world_slip_dps))) * 100.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bp38 = json.loads(BP38_JSON.read_text(encoding="utf-8"))
    bp39 = json.loads(BP39_JSON.read_text(encoding="utf-8"))
    r7c = bp38["section_7c_pixel_optomotor_t4t5_hs_vs_dn"]["v783"]["rosters"]

    # Bilateral L2/L3 verified coordinates from Mac Job 39
    cols = bp39["task2_bilateral_v783_eye_uv_map"]["l2_l3_columns_verified"]
    def _split(side: str, ct: str) -> tuple[np.ndarray, np.ndarray]:
        arr = [x for x in cols[side] if x["cell_type"] == ct]
        return np.array([int(x["idx"]) for x in arr], dtype=np.int64), np.array([float(x["u_norm"]) for x in arr], dtype=np.float32)

    l2_L = _split("L", "L2"); l3_L = _split("L", "L3")
    l2_R = _split("R", "L2"); l3_R = _split("R", "L3")
    print(f"[Arc 7C] Bilateral eye columns: L(L2={len(l2_L[0])}, L3={len(l3_L[0])}) | R(L2={len(l2_R[0])}, L3={len(l3_R[0])})")

    # Build NT_HYGIENE split T5 matrices for symmetric bilateral shunting_ca
    df_comp = pd.read_csv(DATA_FLYWIRE / "Completeness_783.csv", index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    n_neurons = len(idx_to_rid)
    assert n_neurons == 138639
    ann = pd.read_csv(DATA_FLYWIRE / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "top_nt", "side"], low_memory=False)
    id_to_ct = dict(zip(ann["root_id"].astype(str), ann["cell_type"].fillna("").astype(str)))
    id_to_nt = dict(zip(ann["root_id"].astype(str), ann["top_nt"].fillna("").astype(str).str.lower()))
    id_to_sd = dict(zip(ann["root_id"].astype(str), ann["side"].fillna("").astype(str).str.lower()))

    t5_types = ("T5a", "T5b", "T5c", "T5d")
    all_t5_idx = sorted(i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") in t5_types)

    df_con = pd.read_parquet(DATA_FLYWIRE / "Connectivity_783.parquet")
    pre_r = df_con["Presynaptic_Index"].to_numpy(np.int32)
    post_r = df_con["Postsynaptic_Index"].to_numpy(np.int32)
    cnt_r = df_con["Excitatory x Connectivity"].to_numpy(np.float32).copy()
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    ect_r = np.array([id_to_ct.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    inh_m = ((ent_r == "gaba") | (ent_r == "glutamate") | (ent_r == "histamine")) & (cnt_r > 0)
    cnt_r[inh_m] = -np.abs(cnt_r[inh_m])
    mod_m = ((ent_r == "dopamine") | (ent_r == "octopamine") | (ent_r == "serotonin")) & ~np.isin(ect_r, ["FC2A", "FC2B", "FC2C"])
    cnt_r[mod_m] = 0.0

    mb = json.loads((DATA_FLYWIRE / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    apl_l = int(mb["apl_by_side"]["apl_left"]["idx"])
    apl_r = int(mb["apl_by_side"]["apl_right"]["idx"])
    lif = LIFParams(w_syn=0.275, t_delay=1.8)
    base_zero = [apl_l, apl_r, ct1_local.CT1_LEFT_OPTIC_IDX, ct1_local.CT1_RIGHT_OPTIC_IDX]
    W_non_t5, W_t5_exc, W_t5_inh, split_stats = t5e.build_split_t5_matrices(
        pre_r, post_r, cnt_r, n_neurons, all_t5_idx, lif.w_syn, base_zero, device
    )
    assert split_stats["split_net_diff_mV"] < 1e-1, f"Split mismatch: {split_stats}"

    # Readout tensors (L/R split cleanly!)
    def _lr_split(key: str) -> tuple[list[int], list[int]]:
        ns = r7c[key]["neurons"]
        L = [int(x["idx"]) for x in ns if str(x.get("side", "")).upper().startswith("L")]
        R = [int(x["idx"]) for x in ns if str(x.get("side", "")).upper().startswith("R")]
        return L, R

    dnp15_L, dnp15_R = _lr_split("DNp15")
    dnp20_L, dnp20_R = _lr_split("DNp20")
    cv_L, cv_R = _lr_split("motor_CV_neck")
    dna02_L, dna02_R = _lr_split("DNa02")
    dnp17_L = [int(x["idx"]) for x in bp38["section_7c_pixel_optomotor_t4t5_hs_vs_dn"]["v783"]["direct_downstream_DNs_top50"] if x.get("cell_type") == "DNp17" and str(x.get("side", "")).upper().startswith("L")]
    dnp17_R = [int(x["idx"]) for x in bp38["section_7c_pixel_optomotor_t4t5_hs_vs_dn"]["v783"]["direct_downstream_DNs_top50"] if x.get("cell_type") == "DNp17" and str(x.get("side", "")).upper().startswith("R")]
    if not dnp17_L or not dnp17_R:
        dnp17_L = [i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") == "DNp17" and id_to_sd.get(r, "").startswith("l")]
        dnp17_R = [i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") == "DNp17" and id_to_sd.get(r, "").startswith("r")]

    def _by_ct_sd(cts: tuple[str, ...], side_prefix: str) -> list[int]:
        return [i for i, r in enumerate(idx_to_rid) if id_to_ct.get(r, "") in cts and id_to_sd.get(r, "").startswith(side_prefix)]

    hs_cts = ("HSN", "HSE", "HSS")
    vs_cts = ("VS1", "VS2", "VS3", "VS4", "VS5", "VS6", "VS7", "VS8", "VSm")
    ro_lists = {
        "T5a_L": _by_ct_sd(("T5a",), "l"), "T5a_R": _by_ct_sd(("T5a",), "r"),
        "T5b_L": _by_ct_sd(("T5b",), "l"), "T5b_R": _by_ct_sd(("T5b",), "r"),
        "HS_L": _by_ct_sd(hs_cts, "l"), "HS_R": _by_ct_sd(hs_cts, "r"),
        "VS_L": _by_ct_sd(vs_cts, "l"), "VS_R": _by_ct_sd(vs_cts, "r"),
        "H2_L": _ridx(r7c, "H2_L"), "H2_R": _ridx(r7c, "H2_R"),
        "DNp15_L": dnp15_L, "DNp15_R": dnp15_R,
        "DNp17_L": dnp17_L, "DNp17_R": dnp17_R,
        "DNp20_L": dnp20_L, "DNp20_R": dnp20_R,
        "CV_neck_L": cv_L, "CV_neck_R": cv_R,
        "DNa02_L": dna02_L, "DNa02_R": dna02_R,
    }
    print(
        f"[Arc 7C] Readout sizes: T5a={len(ro_lists['T5a_L'])}/{len(ro_lists['T5a_R'])} "
        f"T5b={len(ro_lists['T5b_L'])}/{len(ro_lists['T5b_R'])} "
        f"HS={len(ro_lists['HS_L'])}/{len(ro_lists['HS_R'])} "
        f"VS={len(ro_lists['VS_L'])}/{len(ro_lists['VS_R'])} "
        f"DNp15={len(dnp15_L)}/{len(dnp15_R)} DNp17={len(dnp17_L)}/{len(dnp17_R)} DNp20={len(dnp20_L)}/{len(dnp20_R)}"
    )
    ro_t = {k: torch.tensor(v, dtype=torch.int64, device=device) for k, v in ro_lists.items() if len(v) > 0}

    B = 8
    sim = t5e.T5ShuntingSimulator(
        n_neurons, B, W_non_t5, W_t5_exc, W_t5_inh, all_t5_idx,
        mode="shunting_ca", params=lif, e_exc=0.0, e_inh=-58.0,
        g_exc_scale=1.0, g_inh_scale=1.0, k_ca=1.5, v_half=-48.0, v_slope=2.0,
        device=device, seed=7301,
    )
    apl = rv4.FullConnectomeGradedAPL(n_neurons, B, apl_l, apl_r, pre_r, post_r, cnt_r, [0.002] * B, lif.w_syn, 5.0, lif.dt, device)

    t1 = time.perf_counter()
    part1: dict[str, Any] = {}
    raw1: dict[str, dict[str, np.ndarray]] = {}
    for ci, cond in enumerate(["CW", "CCW", "Flicker", "Static_Dark"]):
        out_c = _run_pixel_cond(sim, apl, l2_L, l3_L, l2_R, l3_R, ro_t, cond, seed=7310 + ci)
        raw1[cond] = out_c
        part1[cond] = {k: {"mean_hz": float(v.mean()), "sd_hz": float(v.std(ddof=1))} for k, v in out_c.items()}
        print(
            f"[7C {cond:11s}] T5a(L/R)={out_c['T5a_L'].mean():.2f}/{out_c['T5a_R'].mean():.2f} "
            f"T5b={out_c['T5b_L'].mean():.2f}/{out_c['T5b_R'].mean():.2f} | "
            f"HS={out_c['HS_L'].mean():.1f}/{out_c['HS_R'].mean():.1f} | "
            f"DNp15={out_c['DNp15_L'].mean():.1f}/{out_c['DNp15_R'].mean():.1f} | "
            f"DNa02={out_c['DNa02_L'].mean():.1f}/{out_c['DNa02_R'].mean():.1f}"
        )
    w1 = round(time.perf_counter() - t1, 2)

    hs_diff_cw = raw1["CW"]["HS_R"] - raw1["CW"]["HS_L"]
    hs_diff_ccw = raw1["CCW"]["HS_R"] - raw1["CCW"]["HS_L"]
    hs_diff_fl = raw1["Flicker"]["HS_R"] - raw1["Flicker"]["HS_L"]
    dn15_cw = raw1["CW"]["DNp15_R"] - raw1["CW"]["DNp15_L"]
    dn15_ccw = raw1["CCW"]["DNp15_R"] - raw1["CCW"]["DNp15_L"]
    dn15_fl = raw1["Flicker"]["DNp15_R"] - raw1["Flicker"]["DNp15_L"]

    st_hs_cw_ccw = welch_or_exact(hs_diff_cw, hs_diff_ccw)
    st_dn15_cw_ccw = welch_or_exact(dn15_cw, dn15_ccw)

    # Part 2: Closed-loop optomotor drift stabilization (world CW slip = +60 deg/s, ZERO DC subtraction)
    t2 = time.perf_counter()
    all_t5_t = torch.tensor(all_t5_idx, dtype=torch.int64, device=device)
    cl_hs = _run_closed_loop_optomotor(sim, apl, l2_L, l3_L, l2_R, l3_R, ro_t["HS_L"], ro_t["HS_R"], ro_t["DNp15_L"], ro_t["DNp15_R"], all_t5_t, "hs", False, 0.5, 60.0, seed=7321)
    cl_dn = _run_closed_loop_optomotor(sim, apl, l2_L, l3_L, l2_R, l3_R, ro_t["HS_L"], ro_t["HS_R"], ro_t["DNp15_L"], ro_t["DNp15_R"], all_t5_t, "dnp15", False, 0.5, 60.0, seed=7322)
    cl_op = _run_closed_loop_optomotor(sim, apl, l2_L, l3_L, l2_R, l3_R, ro_t["HS_L"], ro_t["HS_R"], ro_t["DNp15_L"], ro_t["DNp15_R"], all_t5_t, "open", False, 0.0, 60.0, seed=7323)
    cl_ab = _run_closed_loop_optomotor(sim, apl, l2_L, l3_L, l2_R, l3_R, ro_t["HS_L"], ro_t["HS_R"], ro_t["DNp15_L"], ro_t["DNp15_R"], all_t5_t, "hs", True, 0.5, 60.0, seed=7324)
    w2 = round(time.perf_counter() - t2, 2)

    st_cl_hs_vs_open = welch_or_exact(np.array(cl_hs["late_abs_slip_lanes"]), np.array(cl_op["late_abs_slip_lanes"]))
    st_cl_hs_vs_t5ab = welch_or_exact(np.array(cl_hs["late_abs_slip_lanes"]), np.array(cl_ab["late_abs_slip_lanes"]))
    st_cl_dn_vs_open = welch_or_exact(np.array(cl_dn["late_abs_slip_lanes"]), np.array(cl_op["late_abs_slip_lanes"]))

    print(
        f"[7C Optomotor CL] HS slip={cl_hs['late_abs_slip_mean_dps']:.1f}deg/s ({cl_hs['slip_reduction_pct']:+.1f}%, vsOpen p={st_cl_hs_vs_open['p']:.2e}, vsT5abl p={st_cl_hs_vs_t5ab['p']:.2e}) | "
        f"DNp15 slip={cl_dn['late_abs_slip_mean_dps']:.1f}deg/s ({cl_dn['slip_reduction_pct']:+.1f}%, vsOpen p={st_cl_dn_vs_open['p']:.2e}) | "
        f"T5abl={cl_ab['late_abs_slip_mean_dps']:.1f} | Open={cl_op['late_abs_slip_mean_dps']:.1f}"
    )

    checks = {
        "hs_cw_vs_ccw_inversion_p_lt_0_001": bool(hs_diff_cw.mean() > 0 and hs_diff_ccw.mean() < 0 and st_hs_cw_ccw["p"] < 0.001),
        "dnp15_cw_vs_ccw_inversion_p_lt_0_001": bool(dn15_cw.mean() > 0 and dn15_ccw.mean() < 0 and st_dn15_cw_ccw["p"] < 0.001),
        "closed_loop_hs_beats_open_and_t5abl_p_lt_0_01": bool(st_cl_hs_vs_open["p"] < 0.01 and st_cl_hs_vs_open["diff"] < 0 and st_cl_hs_vs_t5ab["p"] < 0.01 and st_cl_hs_vs_t5ab["diff"] < 0),
        "closed_loop_dnp15_beats_open_p_lt_0_01": bool(st_cl_dn_vs_open["p"] < 0.01 and st_cl_dn_vs_open["diff"] < 0),
    }
    verdict = "PASS" if all(checks.values()) else ("PARTIAL" if (checks["hs_cw_vs_ccw_inversion_p_lt_0_001"] or checks["dnp15_cw_vs_ccw_inversion_p_lt_0_001"]) else "FAIL")
    total_wall = round(time.perf_counter() - t0, 2)
    out = {
        "schema_version": "arc7c_v1",
        "gate": "G_7C",
        "verdict": verdict,
        "gate_checks": checks,
        "wall_sec": {"part1": w1, "part2": w2, "total": total_wall},
        "t5_split_stats": split_stats,
        "nt_hygiene": {"inh_flipped_edges": int(inh_m.sum()), "mod_muted_edges": int(mod_m.sum()), "mute_fc2_5ht": False},
        "part1_open_loop_pixel_motion": part1,
        "part1_bilateral_stats": {
            "hs_R_minus_L_cw_mean": float(hs_diff_cw.mean()),
            "hs_R_minus_L_ccw_mean": float(hs_diff_ccw.mean()),
            "hs_R_minus_L_flicker_mean": float(hs_diff_fl.mean()),
            "hs_cw_vs_ccw": st_hs_cw_ccw,
            "dnp15_R_minus_L_cw_mean": float(dn15_cw.mean()),
            "dnp15_R_minus_L_ccw_mean": float(dn15_ccw.mean()),
            "dnp15_R_minus_L_flicker_mean": float(dn15_fl.mean()),
            "dnp15_cw_vs_ccw": st_dn15_cw_ccw,
        },
        "part2_closed_loop_optomotor": {
            "hs_closed_loop": cl_hs,
            "dnp15_closed_loop": cl_dn,
            "open_loop": cl_op,
            "t5_ablated_hs": cl_ab,
            "hs_vs_open": st_cl_hs_vs_open,
            "hs_vs_t5_ablated": st_cl_hs_vs_t5ab,
            "dnp15_vs_open": st_cl_dn_vs_open,
        },
    }
    out_path = RESULTS_ARC7 / "exp_a7_03_pixel_optomotor_hs_dn.json"
    save_json_finite(out, out_path)
    print(f"[Arc 7C] Saved {out_path} | verdict={verdict} | total_wall={total_wall:.2f}s")


if __name__ == "__main__":
    main()
