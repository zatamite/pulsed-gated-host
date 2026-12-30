"""Volume 2 V2.1 (exp_v2_03): ShakB Gap-Junction Escape Latency & VNC (DLMn_ab / vPR6) under COBA.

Strictly uses Mac Job 48 literature-documented ShakB pairs inside toggleable W_gap:
  - GF -> TTMn (L=10010->804642, R=10001->800146): rectifying
  - GF -> PSI  (L=10010->802401, R=10001->903327): rectifying
  - GF <-> AMMC-A1 (GCI alias, L=[10017,10020,10257], R=[10146,10277,532199]): ohmic

Part A: LPLC2+LC4 (150 Hz, 300 ms) spike latency (t_first_TTMn - t_first_GF, t_first_PSI - t_first_GF)
        across CUBA-exact (chem), COBA (g_gap=0 chem control), and COBA+ShakB g_gap in {0.5, 1.5, 3.0, 5.0}.
        Gate: TTMn latency < 5.0 ms AND Welch p < 0.001 speedup vs g_gap=0.
Part B: B=64 (4 arms x 16 flies, 1.0 s: Loom_150, P1_100, Ant_JO_120, Rest_0) under CUBA-exact vs COBA
        checking DLMn_ab tonic firing and vPR6 / pIP10 / dPR1 / vMS / wSteer.
"""

from __future__ import annotations

import argparse
import json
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

V200_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_00_parity_and_coba_bench.json"
JOB48_JSON = REPO_ROOT / "v2" / "results" / "audit_v2_job48_biophysics_rosters_mac.json"
OUT_JSON = REPO_ROOT / "v2" / "results" / "exp_v2_03_shakb_escape_and_vnc.json"


@torch.no_grad()
def _run_latency(
    label: str,
    params: V2Params,
    n: int,
    csrs: dict[str, Any],
    loom_idx: np.ndarray,
    gf_t: torch.Tensor,
    ttmn_t: torch.Tensor,
    psi_t: torch.Tensor,
    dlmab_t: torch.Tensor,
    gap_pairs: list[tuple[int, int, bool]],
    dev: torch.device,
    B: int = 16,
) -> dict[str, Any]:
    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        gap_pairs=gap_pairs if (params.mode == "coba" and params.g_gap > 0.0) else None,
        device=dev, seed=2301,
    )
    rates = torch.full((len(loom_idx), B), 150.0, dtype=torch.float32, device=dev)
    pi, pp = sim.configure_poisson_inputs(loom_idx, rates, zero_refractory_on_active=True)

    dt = params.dt
    n_steps = int(round(300.0 / dt))
    t_gf = torch.full((B,), -1.0, dtype=torch.float32, device=dev)
    t_ttmn = torch.full((B,), -1.0, dtype=torch.float32, device=dev)
    t_psi = torch.full((B,), -1.0, dtype=torch.float32, device=dev)
    c_gf = torch.zeros(B, dtype=torch.float32, device=dev)
    c_ttmn = torch.zeros(B, dtype=torch.float32, device=dev)
    c_psi = torch.zeros(B, dtype=torch.float32, device=dev)
    c_dlm = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(n_steps):
        spk = sim.step(pi, pp)
        t_ms = st * dt
        sg = spk.index_select(0, gf_t).any(0)
        stt = spk.index_select(0, ttmn_t).any(0)
        sp_ = spk.index_select(0, psi_t).any(0)
        t_gf = torch.where((t_gf < 0) & sg, torch.full_like(t_gf, t_ms), t_gf)
        t_ttmn = torch.where((t_ttmn < 0) & stt, torch.full_like(t_ttmn, t_ms), t_ttmn)
        t_psi = torch.where((t_psi < 0) & sp_, torch.full_like(t_psi, t_ms), t_psi)
        sf = spk.to(torch.float32)
        c_gf.add_(sf.index_select(0, gf_t).mean(0))
        c_ttmn.add_(sf.index_select(0, ttmn_t).mean(0))
        c_psi.add_(sf.index_select(0, psi_t).mean(0))
        c_dlm.add_(sf.index_select(0, dlmab_t).mean(0))

    tg = t_gf.cpu().numpy().astype(np.float64)
    tt = t_ttmn.cpu().numpy().astype(np.float64)
    tp = t_psi.cpu().numpy().astype(np.float64)
    lat_ttmn = [float(tt[i] - tg[i]) for i in range(B) if tg[i] >= 0 and tt[i] >= 0]
    lat_psi = [float(tp[i] - tg[i]) for i in range(B) if tg[i] >= 0 and tp[i] >= 0]
    res = {
        "label": label,
        "g_gap": float(params.g_gap),
        "gf_hz": float((c_gf / 0.3).mean().item()),
        "ttmn_hz": float((c_ttmn / 0.3).mean().item()),
        "psi_hz": float((c_psi / 0.3).mean().item()),
        "dlmab_hz": float((c_dlm / 0.3).mean().item()),
        "n_ttmn_fired": len(lat_ttmn),
        "n_psi_fired": len(lat_psi),
        "ttmn_lat_ms_mean": float(np.mean(lat_ttmn)) if lat_ttmn else None,
        "ttmn_lat_ms_sd": float(np.std(lat_ttmn, ddof=1)) if len(lat_ttmn) > 1 else 0.0,
        "ttmn_lat_trials": lat_ttmn,
        "psi_lat_ms_mean": float(np.mean(lat_psi)) if lat_psi else None,
        "psi_lat_trials": lat_psi,
    }
    tl_s = f"{res['ttmn_lat_ms_mean']:5.2f} ms" if res["ttmn_lat_ms_mean"] is not None else "  N/A   "
    pl_s = f"{res['psi_lat_ms_mean']:5.2f} ms" if res["psi_lat_ms_mean"] is not None else "  N/A   "
    print(
        f"  [LAT {label:14s}] GF={res['gf_hz']:5.1f} TTMn={res['ttmn_hz']:5.1f} PSI={res['psi_hz']:5.1f} DLMab={res['dlmab_hz']:5.1f} "
        f"| TTMn_lat={tl_s} ({len(lat_ttmn)}/{B}) | PSI_lat={pl_s} ({len(lat_psi)}/{B})",
        flush=True,
    )
    del sim
    return res


@torch.no_grad()
def _run_vnc_panel(
    label: str,
    params: V2Params,
    n: int,
    csrs: dict[str, Any],
    loom_idx: np.ndarray,
    p1_idx: np.ndarray,
    jo_idx: np.ndarray,
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    n_arm: int = 16,
) -> dict[str, Any]:
    arms = ["Loom_150", "P1_100", "Ant_JO_120", "Rest_0"]
    B = len(arms) * n_arm
    sim = V2BiophysicalSimulator(
        n, B, params,
        W_signed=csrs["W_signed"] if params.mode != "coba" else None,
        W_exc=csrs["W_exc"] if params.mode == "coba" else None,
        W_inh=csrs["W_inh"] if params.mode == "coba" else None,
        device=dev, seed=2302,
    )
    l_t = torch.tensor(loom_idx, dtype=torch.int64, device=dev)
    p_t = torch.tensor(p1_idx, dtype=torch.int64, device=dev)
    j_t = torch.tensor(jo_idx, dtype=torch.int64, device=dev)
    poi_all = torch.cat([l_t, p_t, j_t], dim=0)
    o1 = len(l_t)
    o2 = o1 + len(p_t)
    r_mat = np.zeros((len(poi_all), B), dtype=np.float32)
    r_mat[:o1, 0:n_arm] = 150.0
    r_mat[o1:o2, n_arm : 2 * n_arm] = 100.0
    r_mat[o2:, 2 * n_arm : 3 * n_arm] = 120.0
    pi, pp = sim.configure_poisson_inputs(poi_all, torch.from_numpy(r_mat).to(dev), zero_refractory_on_active=True)

    n_steps = 10000
    s_start = 1500
    dur_s = (n_steps - s_start) * params.dt * 1e-3
    cnt = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    for st in range(n_steps):
        spk = sim.step(pi, pp)
        if st >= s_start:
            sf = spk.to(torch.float32)
            for k, t in ro.items():
                cnt[k].add_(sf.index_select(0, t).mean(0))

    cpu = {k: (v / dur_s).cpu().numpy().astype(np.float64) for k, v in cnt.items()}
    out_a = {}
    for ai, am in enumerate(arms):
        c0, c1 = ai * n_arm, (ai + 1) * n_arm
        out_a[am] = {k: float(cpu[k][c0:c1].mean()) for k in ro}
        print(
            f"  [VNC {label:10s}] {am:10s} | GF={out_a[am]['GF']:5.1f} DLMab={out_a[am]['DLMn_ab']:5.1f} "
            f"| vPR6={out_a[am]['vPR6']:4.2f} pIP10={out_a[am]['pIP10']:5.1f} dPR1={out_a[am]['dPR1']:5.1f} vMS={out_a[am]['vMS']:4.1f} wSt={out_a[am]['wSteer']:5.1f}",
            flush=True,
        )
    del sim
    return {"label": label, "arms": out_a}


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
    print(f"[V2.3] Loading MaleCNS v1.0 min_w=1 (locked COBA ge={ge:.4f}, gi={gi:.4f})...", flush=True)

    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s2 = bp["section_2_8a_rosters_symmetry_and_eye_map"]["rosters"]
    s3 = bp["section_3_8b_brain_vnc_mn_and_minw_bottlenecks"]["rosters_8b"]
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]
    id_to_idx = raw["id_to_idx"]
    n = int(raw["n_neurons"])
    csrs = build_v2_csrs_from_raw(raw, w_syn=0.275, device=dev)

    mp = j48["section_3_shakb_giant_fiber_escape"]["matched_lr_pairs_for_w_gap"]
    gf_l, gf_r = id_to_idx[int(mp["DNp01_GF"]["L"][0])], id_to_idx[int(mp["DNp01_GF"]["R"][0])]
    ttmn_l, ttmn_r = id_to_idx[int(mp["TTMn"]["L"][0])], id_to_idx[int(mp["TTMn"]["R"][0])]
    psi_l, psi_r = id_to_idx[int(mp["PSI"]["L"][0])], id_to_idx[int(mp["PSI"]["R"][0])]
    gci_l = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["L"]]
    gci_r = [id_to_idx[int(b)] for b in mp["GCI_alias_AMMC_A1"]["R"]]
    dlmab_idx = [id_to_idx[int(b)] for b in (mp["DLMn_a_b"]["L"] + mp["DLMn_a_b"]["R"])]

    # Strictly documented ShakB electrical pairs: (pre, post, rectifying)
    gap_pairs: list[tuple[int, int, bool]] = [
        (gf_l, ttmn_l, True),
        (gf_r, ttmn_r, True),
        (gf_l, psi_l, True),
        (gf_r, psi_r, True),
    ]
    for gl in gci_l:
        gap_pairs.append((gf_l, gl, False))  # ohmic
    for gr in gci_r:
        gap_pairs.append((gf_r, gr, False))

    loom_idx = np.sort(np.concatenate([
        mcl.ids_from_records(s2["LPLC2"]["neurons"], id_to_idx),
        mcl.ids_from_records(s2["LC4"]["neurons"], id_to_idx),
    ]))
    p1_idx = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    jo_idx = mcl.extract_by_type_mask(raw, lambda a: a["type"].fillna("").astype(str).str.match(r"^JO[-_A-Z]", na=False))

    gf_t = torch.tensor([gf_l, gf_r], dtype=torch.int64, device=dev)
    ttmn_t = torch.tensor([ttmn_l, ttmn_r], dtype=torch.int64, device=dev)
    psi_t = torch.tensor([psi_l, psi_r], dtype=torch.int64, device=dev)
    dlmab_t = torch.tensor(dlmab_idx, dtype=torch.int64, device=dev)

    print(f"[V2.3] Part A: ShakB Escape Latency ({len(gap_pairs)} documented pairs)...", flush=True)
    lat_rows = [
        _run_latency("cuba_exact", V2Params(mode="cuba_exact"), n, csrs, loom_idx, gf_t, ttmn_t, psi_t, dlmab_t, gap_pairs, dev),
        _run_latency("coba_gap_0.0", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, g_gap=0.0), n, csrs, loom_idx, gf_t, ttmn_t, psi_t, dlmab_t, gap_pairs, dev),
    ]
    for gg in (0.5, 1.5, 3.0, 5.0):
        lat_rows.append(_run_latency(f"coba_gap_{gg:.1f}", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi, g_gap=gg), n, csrs, loom_idx, gf_t, ttmn_t, psi_t, dlmab_t, gap_pairs, dev))

    # Compare each ShakB arm against COBA g_gap=0 control
    lat_stats = {}
    base_tt = lat_rows[1]["ttmn_lat_trials"]
    for row in lat_rows[2:]:
        if len(row["ttmn_lat_trials"]) >= 2 and len(base_tt) >= 2:
            lat_stats[f"{row['label']}_vs_gap0"] = welch_or_exact(row["ttmn_lat_trials"], base_tt)

    best_gap_pass = any(
        (r["ttmn_lat_ms_mean"] is not None and r["ttmn_lat_ms_mean"] < 5.0)
        and (f"{r['label']}_vs_gap0" in lat_stats and lat_stats[f"{r['label']}_vs_gap0"]["diff"] < 0 and lat_stats[f"{r['label']}_vs_gap0"]["p"] < 0.001)
        for r in lat_rows[2:]
    )

    print("[V2.3] Part B: DLMn_ab tonicity & vPR6 under CUBA-exact vs COBA...", flush=True)
    ro = {
        "GF": gf_t,
        "TTMn": ttmn_t,
        "DLMn_ab": dlmab_t,
        "vPR6": torch.tensor(mcl.ids_from_records(s4["vPR6"], id_to_idx), dtype=torch.int64, device=dev),
        "pIP10": torch.tensor(mcl.ids_from_records(s4["pIP10"], id_to_idx), dtype=torch.int64, device=dev),
        "dPR1": torch.tensor(mcl.ids_from_records(s4["dPR1"], id_to_idx), dtype=torch.int64, device=dev),
        "vMS": torch.tensor(mcl.ids_from_records(s4["vMS11_16"], id_to_idx), dtype=torch.int64, device=dev),
        "wSteer": torch.tensor(mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx), dtype=torch.int64, device=dev),
    }
    vnc_cuba = _run_vnc_panel("cuba_exact", V2Params(mode="cuba_exact"), n, csrs, loom_idx, p1_idx, jo_idx, ro, dev)
    vnc_coba = _run_vnc_panel("coba", V2Params(mode="coba", g_unit_e=ge, g_unit_i=gi), n, csrs, loom_idx, p1_idx, jo_idx, ro, dev)

    out = {
        "schema_version": "exp_v2_03_v1",
        "dataset": "malecns_v1.0_traced_only",
        "locked_coba_params": v200["locked_coba_params"],
        "shakb_pairs_provenance": {
            "n_pairs": len(gap_pairs),
            "rectifying": ["GF_L->TTMn_L", "GF_R->TTMn_R", "GF_L->PSI_L", "GF_R->PSI_R"],
            "ohmic": ["GF_L<->AMMC-A1_L (3 pairs)", "GF_R<->AMMC-A1_R (3 pairs)"],
            "source": "Job 48 matched_lr_pairs_for_w_gap (published Drosophila GF ShakB anatomy)",
        },
        "part_a_latency": lat_rows,
        "part_a_stats_vs_gap0": lat_stats,
        "part_a_shakb_pass_lt_5ms_p_lt_0_001": best_gap_pass,
        "part_b_vnc_panel": {"cuba_exact": vnc_cuba, "coba": vnc_coba},
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V2.3] SHAKB_PASS={best_gap_pass} | total={out['total_runtime_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
