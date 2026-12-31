"""Volume 3 Exp V3.17: Courtship vPR6 Causal Wake Test (Glu Sign Flip vs GABA Disinhibition).

Explicit Provenance Flag:
  `experiment_type = "causal_counterfactual_receptor_and_disinhibition_probe"`
  Does NOT alter default `NT_HYGIENE` anywhere else in the codebase.

Directly tests Audit 60 (`v3/results/audit_v3_60_three_ceilings_vinf.json`):
  - Under global `NT_HYGIENE`, `vPR6` (8n) stays locked at 0.00 Hz (`V_inf = -49.14 mV`).
  - Just 2 glutamatergic neurons (`DNp36`) inject `-94,052` 2-hop negative weight from `P1 -> vPR6`,
    burying `pIP10 (+11,205) + pMP2 (+615)` by 8x!
  - Tests 5 targeted arms (`n_reps = 16`, `1,000 ms`, `MaleCNS v1.0 min_w=1`, `g_e=0.0053, g_i=0.0080`):
      1. `baseline_nt_hygiene`            (0 flips, 0 silencing — exact baseline check)
      2. `dnp36_glu_exc`                  (flip outgoing Glu `-1 -> +1` on 2 `DNp36` neurons ONLY)
      3. `vms11_plus_dnp36_glu_exc`       (flip outgoing Glu `-1 -> +1` on `vMS11` 14n + `DNp36` 2n)
      4. `top4_gaba_silenced`             (100% strict `NT_HYGIENE`, silence IN05B037/IN06B059/IN05B057/IN00A032)
      5. `top4_gaba_sil_plus_glu_exc`     (combined disinhibition + `vMS11+DNp36` Glu flip)
  - Each arm runs 4 conditions: `baseline`, `P1_150Hz`, `P1_150Hz_pIP10_sil`, and
    `P1_150Hz_plus_Loom` (LPLC2+LC4 at 150 Hz during `t = 500..1000 ms` to test looming interrupt).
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
for sub in ("", "experiments/arc6", "experiments/arc8", "v2", "v3"):
    p = str(REPO_ROOT / sub) if sub else str(REPO_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

import malecns_loader as mcl
from cx_utils import save_json_finite, welch_or_exact
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params, build_v2_csrs_from_raw

OUT_JSON = REPO_ROOT / "v3" / "results" / "exp_v3_17_vpr6_glu_and_gaba_wake.json"

GE = 0.0053
GI = 0.0080
DUR_MS = 1000.0
LOOM_START_MS = 500.0
ST0_MS = 150.0
N_REPS = 16
TOP4_GABA_INS = ("IN05B037", "IN06B059", "IN05B057", "IN00A032")


def _build_cf_csrs(raw: dict[str, Any], flip_glu_pre_idx: np.ndarray | None, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build CSR matrices from exact raw `NT_HYGIENE`, optionally flipping Glu `-w -> +w` for named pre indices."""
    if flip_glu_pre_idx is None or len(flip_glu_pre_idx) == 0:
        return build_v2_csrs_from_raw(raw, w_syn=0.275, device=device), {"n_pre_neurons": 0, "n_edges_flipped": 0, "syn_flipped": 0.0}
    n = int(raw["n_neurons"])
    pre = raw["pre"]
    sc = raw["signed_cnt"].copy()
    is_glu = raw["node_nt"] == "glutamate"
    fm = np.zeros(n, dtype=bool)
    fm[np.asarray(flip_glu_pre_idx, dtype=np.int64)] = True
    edge_mask = fm[pre] & is_glu[pre] & (sc < 0.0)
    syn_flipped = float(np.abs(sc[edge_mask]).sum())
    n_edges_flipped = int(edge_mask.sum())
    sc[edge_mask] = -sc[edge_mask]
    raw_cf = dict(raw)
    raw_cf["signed_cnt"] = sc
    return build_v2_csrs_from_raw(raw_cf, w_syn=0.275, device=device), {
        "n_pre_neurons": int(len(flip_glu_pre_idx)),
        "n_edges_flipped": n_edges_flipped,
        "syn_flipped": syn_flipped,
    }


@torch.no_grad()
def _run_cond_batch(
    n: int,
    csrs: dict[str, Any],
    cond_specs: list[tuple[str, float, float]],  # (name, p1_hz, loom_hz_after_500ms)
    silence_idx: np.ndarray | None,
    p1_idx: np.ndarray,
    loom_idx: np.ndarray,
    ro: dict[str, torch.Tensor],
    dev: torch.device,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    B = len(cond_specs) * N_REPS
    params = V3Params(mode="coba", g_unit_e=GE, g_unit_i=GI, delta_sfa_mv=0.5)
    sim = V3BiophysicalSimulator(n, B, params, W_exc=csrs["W_exc"], W_inh=csrs["W_inh"], silence_idx=silence_idx, device=dev, seed=seed)

    poi_np = np.concatenate([p1_idx, loom_idx], axis=0).astype(np.int64)
    poi_t = torch.from_numpy(poi_np).to(dev)
    n_p1 = len(p1_idx)

    r_pre = np.zeros((len(poi_np), B), dtype=np.float32)
    r_post = np.zeros((len(poi_np), B), dtype=np.float32)
    for ci, (_, p1_hz, loom_hz) in enumerate(cond_specs):
        b0, b1 = ci * N_REPS, (ci + 1) * N_REPS
        r_pre[:n_p1, b0:b1] = float(p1_hz)
        r_post[:n_p1, b0:b1] = float(p1_hz)
        r_post[n_p1:, b0:b1] = float(loom_hz)

    pi_pre, pp_pre = sim.configure_poisson_inputs(poi_t, torch.from_numpy(r_pre).to(dev), zero_refractory_on_active=True)
    pi_post, pp_post = sim.configure_poisson_inputs(poi_t, torch.from_numpy(r_post).to(dev), zero_refractory_on_active=True)

    ns = int(round(DUR_MS / params.dt))
    st0 = int(round(ST0_MS / params.dt))
    st_loom = int(round(LOOM_START_MS / params.dt))
    dur_full_s = (ns - st0) * params.dt * 1e-3
    dur_late_s = (ns - st_loom) * params.dt * 1e-3

    cnt_full = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    cnt_late = {k: torch.zeros(B, dtype=torch.float32, device=dev) for k in ro}
    pop_full = torch.zeros(B, dtype=torch.float32, device=dev)

    for st in range(ns):
        spk = sim.step(pi_pre, pp_pre) if st < st_loom else sim.step(pi_post, pp_post)
        if st >= st0:
            sf = spk.to(torch.float32)
            pop_full.add_(sf.mean(0))
            for k, t in ro.items():
                m = sf.index_select(0, t).mean(0)
                cnt_full[k].add_(m)
                if st >= st_loom:
                    cnt_late[k].add_(m)

    out: dict[str, dict[str, np.ndarray]] = {}
    cpu_full = {k: (v / dur_full_s).cpu().numpy().astype(np.float64) for k, v in cnt_full.items()}
    cpu_late = {k: (v / dur_late_s).cpu().numpy().astype(np.float64) for k, v in cnt_late.items()}
    cpu_pop = (pop_full / dur_full_s).cpu().numpy().astype(np.float64)
    for ci, (cname, _, _) in enumerate(cond_specs):
        b0, b1 = ci * N_REPS, (ci + 1) * N_REPS
        d_c = {k: cpu_full[k][b0:b1] for k in ro}
        d_c["pop_hz"] = cpu_pop[b0:b1]
        for k in ("vPR6", "dPR1", "wing_steering_MNs", "GF", "TTMn"):
            d_c[f"{k}_late_500_1000"] = cpu_late[k][b0:b1]
        out[cname] = d_c
    del sim
    return out


def _pack_conds(raw_res: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    return {
        cn: {
            k: {
                "mean_hz": float(v.mean()),
                "sd_hz": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "trials": [float(x) for x in v],
            }
            for k, v in rd.items()
        }
        for cn, rd in raw_res.items()
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device)

    print("[V3.17] Loading MaleCNS v1.0 min_w=1 + Job 42 courtship + LPLC2/LC4 loom rosters...", flush=True)
    raw = mcl.load_malecns_raw(min_w=1)
    bp = mcl.load_job42_blueprint()
    s4 = bp["section_4_8d_courtship_wing_song_roster_and_lif"]["canonical_rosters"]
    id_to_idx = raw["id_to_idx"]
    nt = raw["node_type"].astype(str)
    n = int(raw["n_neurons"])

    p1_idx = mcl.ids_from_records(s4["P1_strict_coexpress_high_male_specific"], id_to_idx)
    pip10_idx = mcl.ids_from_records(s4["pIP10"], id_to_idx)
    pmp2_idx = mcl.ids_from_records(s4["pMP2"], id_to_idx)
    dpr1_idx = mcl.ids_from_records(s4["dPR1"], id_to_idx)
    vpr6_idx = mcl.ids_from_records(s4["vPR6"], id_to_idx)
    vms11_16_idx = mcl.ids_from_records(s4["vMS11_16"], id_to_idx)
    wsteer_idx = mcl.ids_from_records(s4["wing_steering_MNs"], id_to_idx)
    wpower_idx = np.where((raw["node_superclass"] == "vnc_motor") & np.char.startswith(nt, "DLMn") | np.char.startswith(nt, "DVMn"))[0].astype(np.int64)
    vms11_idx = np.where(nt == "vMS11")[0].astype(np.int64)
    dnp36_idx = np.where(nt == "DNp36")[0].astype(np.int64)
    gaba4_idx = np.where(np.isin(nt, TOP4_GABA_INS))[0].astype(np.int64)
    lplc2_idx = np.where(nt == "LPLC2")[0].astype(np.int64)
    lc4_idx = np.where(nt == "LC4")[0].astype(np.int64)
    loom_idx = np.unique(np.concatenate([lplc2_idx, lc4_idx])).astype(np.int64)
    gf_idx = np.where(nt == "DNp01")[0].astype(np.int64)
    ttmn_idx = np.where(nt == "TTMn")[0].astype(np.int64)

    assert len(p1_idx) == 47 and len(vpr6_idx) == 8 and len(dnp36_idx) == 2 and len(vms11_idx) == 14
    assert len(lplc2_idx) > 0 and len(lc4_idx) > 0 and len(gaba4_idx) == 21
    print(f"  [Rosters] P1={len(p1_idx)} pIP10={len(pip10_idx)} vPR6={len(vpr6_idx)} DNp36={len(dnp36_idx)} vMS11={len(vms11_idx)} GABA4={len(gaba4_idx)} LPLC2={len(lplc2_idx)} LC4={len(lc4_idx)} wPower={len(wpower_idx)}", flush=True)

    ro = {
        "P1_strict": torch.tensor(p1_idx, dtype=torch.int64, device=dev),
        "pIP10": torch.tensor(pip10_idx, dtype=torch.int64, device=dev),
        "pMP2": torch.tensor(pmp2_idx, dtype=torch.int64, device=dev),
        "dPR1": torch.tensor(dpr1_idx, dtype=torch.int64, device=dev),
        "vPR6": torch.tensor(vpr6_idx, dtype=torch.int64, device=dev),
        "vMS11_16": torch.tensor(vms11_16_idx, dtype=torch.int64, device=dev),
        "DNp36": torch.tensor(dnp36_idx, dtype=torch.int64, device=dev),
        "wing_steering_MNs": torch.tensor(wsteer_idx, dtype=torch.int64, device=dev),
        "wing_power_MNs": torch.tensor(wpower_idx, dtype=torch.int64, device=dev),
        "GF": torch.tensor(gf_idx, dtype=torch.int64, device=dev),
        "TTMn": torch.tensor(ttmn_idx, dtype=torch.int64, device=dev),
    }

    arm_defs = [
        ("baseline_nt_hygiene", None, None, "Strict global NT_HYGIENE baseline (zero flips, zero silencing)."),
        ("dnp36_glu_exc", dnp36_idx, None, "Counterfactual: flip outgoing Glu (-1->+1) on 2 DNp36 neurons ONLY."),
        ("vms11_plus_dnp36_glu_exc", np.unique(np.concatenate([vms11_idx, dnp36_idx])), None, "Counterfactual: flip outgoing Glu (-1->+1) on vMS11 (14n) + DNp36 (2n)."),
        ("top4_gaba_silenced", None, gaba4_idx, "Strict NT_HYGIENE (zero Glu flips): silence IN05B037/IN06B059/IN05B057/IN00A032 (21n)."),
        ("top4_gaba_sil_plus_glu_exc", np.unique(np.concatenate([vms11_idx, dnp36_idx])), gaba4_idx, "Combined: vMS11+DNp36 Glu flip + top-4 GABA IN silencing."),
    ]

    arms_out: dict[str, Any] = {}
    base_vpr6_p1: np.ndarray | None = None
    h2h_vs_base: dict[str, Any] = {}

    for ai, (name, flip_idx, sil_base, desc) in enumerate(arm_defs):
        ta = time.perf_counter()
        csrs, flip_meta = _build_cf_csrs(raw, flip_idx, dev)
        res = _run_cond_batch(
            n, csrs,
            [("baseline", 0.0, 0.0), ("P1_150Hz", 150.0, 0.0), ("P1_150Hz_plus_Loom", 150.0, 150.0)],
            sil_base, p1_idx, loom_idx, ro, dev, seed=9500 + ai * 100,
        )
        sil_pip10 = pip10_idx if sil_base is None else np.unique(np.concatenate([sil_base, pip10_idx]))
        res.update(_run_cond_batch(
            n, csrs, [("P1_150Hz_pIP10_sil", 150.0, 0.0)],
            sil_pip10, p1_idx, loom_idx, ro, dev, seed=9550 + ai * 100,
        ))
        del csrs

        p1 = res["P1_150Hz"]
        bs = res["baseline"]
        ps = res["P1_150Hz_pIP10_sil"]
        lm = res["P1_150Hz_plus_Loom"]

        st = {
            "P1_vs_base_vPR6": welch_or_exact(p1["vPR6"], bs["vPR6"]),
            "P1_vs_pIP10sil_vPR6": welch_or_exact(p1["vPR6"], ps["vPR6"]),
            "P1_vs_loom_vPR6_late": welch_or_exact(p1["vPR6_late_500_1000"], lm["vPR6_late_500_1000"]),
            "P1_vs_base_dPR1": welch_or_exact(p1["dPR1"], bs["dPR1"]),
            "P1_vs_base_wSteer": welch_or_exact(p1["wing_steering_MNs"], bs["wing_steering_MNs"]),
        }
        if name == "baseline_nt_hygiene":
            base_vpr6_p1 = p1["vPR6"].copy()
        elif base_vpr6_p1 is not None:
            h2h_vs_base[f"{name}_vs_baseline_P1_vPR6"] = welch_or_exact(p1["vPR6"], base_vpr6_p1)

        arms_out[name] = {
            "description": desc,
            "flip_meta": flip_meta,
            "n_silenced_base": int(0 if sil_base is None else len(sil_base)),
            "conditions": _pack_conds(res),
            "stats": st,
            "runtime_sec": round(time.perf_counter() - ta, 2),
        }
        print(
            f"  [V3.17 {name:28s}] vPR6={p1['vPR6'].mean():5.2f} (base={bs['vPR6'].mean():4.2f}, pIP10sil={ps['vPR6'].mean():5.2f}, loom_late={lm['vPR6_late_500_1000'].mean():5.2f} vs p1_late={p1['vPR6_late_500_1000'].mean():5.2f}) "
            f"| dPR1={p1['dPR1'].mean():5.1f} wSteer={p1['wing_steering_MNs'].mean():4.1f} GF_loom={lm['GF_late_500_1000'].mean():4.1f} pop={p1['pop_hz'].mean():.2f} ({arms_out[name]['runtime_sec']:.1f}s)",
            flush=True,
        )

    out = {
        "schema_version": "exp_v3_17_v1",
        "experiment_type": "causal_counterfactual_receptor_and_disinhibition_probe",
        "dataset": "malecns_v1.0_traced_only",
        "params": {"g_unit_e": GE, "g_unit_i": GI, "delta_sfa_mv": 0.5, "dur_ms": DUR_MS, "loom_start_ms": LOOM_START_MS, "n_reps": N_REPS},
        "rosters": {
            "P1_strict": int(len(p1_idx)), "pIP10": int(len(pip10_idx)), "pMP2": int(len(pmp2_idx)),
            "dPR1": int(len(dpr1_idx)), "vPR6": int(len(vpr6_idx)), "vMS11": int(len(vms11_idx)),
            "DNp36": int(len(dnp36_idx)), "top4_gaba_ins": int(len(gaba4_idx)),
            "LPLC2": int(len(lplc2_idx)), "LC4": int(len(lc4_idx)),
        },
        "arms": arms_out,
        "h2h_vs_baseline": h2h_vs_base,
        "total_runtime_sec": time.perf_counter() - t0,
    }
    save_json_finite(out, OUT_JSON)
    print(f"[V3.17] Saved -> {OUT_JSON} (total={out['total_runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
