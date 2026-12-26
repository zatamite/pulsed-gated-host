"""EGHH Milestone C (eghh03): Closed-Loop 2D Odor-Plume Arena Driven by Real v783 DNs (B=16).

Embeds the repaired FlyWire v783 connectome (repair_al_nt_signs=True, hemispheric graded
non-spiking APL apl_gain=0.002, 62,261 KC->MBON plastic edges, strictly local
keyed_local_mbon_pe from Milestone B) into a continuous 2D circular arena:
  - Bilateral virtual antennae sample Gaussian plumes (Odor D, Odor E) -> drive 5L/5R ALPNs.
  - Real DNa02 (L=92992, R=904) steers heading; bilateral speed DNs (DNge053, DNa10, DNge037)
    modulate forward speed. ZERO RL, ZERO backprop, ZERO hardcoded chemotaxis rules.
  - Stepping into Sugar/Bitter plume cores fires real Sugar/Bitter GRNs + PAM/PPL1 live.

Stage 1 (Innate Closed-Loop Chemotaxis, 6,000 ms, B=16, Single Plume):
  - Lanes 0..7 : DNa02_live  (real DNa02 L-R turning)
  - Lanes 8..15: DNa02_blind (omega=0 random walk control, identical initial pose & noise)

Stage 2 (Closed-Loop Associative Foraging & Plume-Swap Reversal, B=16 = 4 Arms x 4 Flies):
  - Lanes  0.. 3: frozen_ctrl           (direct DN, frozen)
  - Lanes  4.. 7: ortho_shuf_direct_dn  (direct DN, orthogonal 50/50 locks + local_mbon_pe)
  - Lanes  8..11: local_mbon_direct_dn  (direct DN, real v783 locks + local_mbon_pe)
  - Lanes 12..15: local_mbon_pfl3_proxy (EXPLICIT PFL3 valence-sign bridge + local_mbon_pe)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats as sp_stats
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.arena import ArenaParams, OdorPlumeArena
from src.connectome import load_flywire_version, split_connectome, verify_split_equivalence
from src.homeostasis import HomeostasisParams, HomeostaticBank
from src.mb_plasticity import GradedAPLFeedback, MBKeyedPlasticity, MBPlasticityParams
from src.neurons import LIFParams, LIFSimulator

EGHH03_ARM_NAMES = [
    "frozen_ctrl",
    "ortho_shuf_direct_dn",
    "local_mbon_direct_dn",
    "local_mbon_pfl3_proxy",
]

DNA02_L, DNA02_R = 92992, 904
FWD_DN_INDICES = [124296, 97095, 60956, 85349, 5648, 84651]  # DNge053, DNa10, DNge037 (L/R)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EGHH Milestone C (eghh03): Closed-Loop 2D Odor-Plume Arena")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--w-syn", type=float, default=0.275)
    ap.add_argument("--t-delay", type=float, default=1.8)
    ap.add_argument("--eta", type=float, default=4.5e-2)
    ap.add_argument("--tau-e", type=float, default=80.0)
    ap.add_argument("--beta-rec", type=float, default=0.6)
    ap.add_argument("--bound-mult", type=float, default=2.5)
    ap.add_argument("--alpha-norm", type=float, default=0.5)
    ap.add_argument("--apl-gain", type=float, default=0.002)
    ap.add_argument("--tau-apl", type=float, default=5.0)
    ap.add_argument("--odor-max-hz", type=float, default=160.0)
    ap.add_argument("--taste-hz", type=float, default=100.0)
    ap.add_argument("--dan-hz", type=float, default=150.0)
    ap.add_argument("--ctrl-ms", type=float, default=10.0)
    ap.add_argument("--k-turn", type=float, default=0.25)
    ap.add_argument("--v-base", type=float, default=25.0)
    ap.add_argument("--r-fwd-ref", type=float, default=40.0)
    ap.add_argument("--tau-dn", type=float, default=100.0)
    ap.add_argument("--stage1-ms", type=float, default=6000.0)
    ap.add_argument("--forage-bout-ms", type=float, default=4000.0)
    ap.add_argument("--test-ms", type=float, default=6000.0)
    ap.add_argument("--probe-ms", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="v783")
    return ap.parse_args()


def _select_top_pam_dans(mb_meta: dict[str, Any], con_path: Path, k: int = 40) -> list[int]:
    pam_set = set(mb_meta["groups"]["pam_dan"]["indices"])
    target_set = set(mb_meta["groups"]["mbon"]["indices"]) | set(mb_meta["groups"]["kenyon_cell"]["indices"])
    df_con = pd.read_parquet(con_path)
    m = df_con["Presynaptic_Index"].isin(pam_set) & df_con["Postsynaptic_Index"].isin(target_set)
    agg = df_con.loc[m].assign(abs_syn=lambda d: d["Excitatory x Connectivity"].abs()).groupby("Presynaptic_Index")["abs_syn"].sum().sort_values(ascending=False)
    top = [int(i) for i in agg.index[:k].tolist()]
    if len(top) < k:
        for idx in sorted(pam_set):
            if idx not in top:
                top.append(idx)
            if len(top) >= k:
                break
    return top[:k]


def _welch_p(a: list[float], b: list[float]) -> float:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if aa.var(ddof=1) < 1e-18 and bb.var(ddof=1) < 1e-18:
        return 1.0 if abs(aa.mean() - bb.mean()) < 1e-12 else 0.0
    return float(sp_stats.ttest_ind(aa, bb, equal_var=False).pvalue)


@torch.no_grad()
def _run_mbon_probe(
    sim: LIFSimulator, apl: GradedAPLFeedback, cues: dict[str, list[int]],
    odor_hz: float, pam_dom_t: torch.Tensor, ppl1_dom_t: torch.Tensor,
    probe_ms: float, seed: int,
) -> dict[str, list[float]]:
    B = sim.batch_size
    n_steps = int(round(probe_ms / sim.params.dt))
    t_sec = probe_ms / 1000.0
    n_p, n_l = int(pam_dom_t.numel()), int(ppl1_dom_t.numel())
    out: dict[str, list[float]] = {}
    for ci, (cname, idxs) in enumerate(cues.items()):
        sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed + 37 * ci)
        rates = torch.full((len(idxs), B), odor_hz, dtype=torch.float32, device=sim.device)
        pi, pp = sim.configure_poisson_inputs(idxs, rates, zero_refractory_on_active=True)
        cp = torch.zeros(B, dtype=torch.float32, device=sim.device)
        cl = torch.zeros(B, dtype=torch.float32, device=sim.device)
        for _ in range(n_steps):
            apl.inject_into_g(sim.g)
            spk = sim.step(pi, pp)
            apl.update(spk)
            sf = spk.to(torch.float32)
            cp.add_(sf.index_select(0, pam_dom_t).sum(dim=0))
            cl.add_(sf.index_select(0, ppl1_dom_t).sum(dim=0))
        rp = cp / (n_p * t_sec)
        rl = cl / (n_l * t_sec)
        out[cname] = [float(x) for x in ((rl - rp) / (rl + rp + 1.0)).cpu().tolist()]
    return out


def _draw_arena(ax: plt.Axes, params: ArenaParams, single: bool, title: str, swap_colors: bool = False) -> None:
    circ = plt.Circle((0, 0), params.radius_mm, fill=False, color="#111827", lw=1.5)
    ax.add_patch(circ)
    if not single:
        c0 = "#dc2626" if swap_colors else "#059669"
        l0 = "Odor D (Punish)" if swap_colors else "Odor D (Reward)"
        ax.add_patch(plt.Circle(params.plume0_xy, params.core_radius_mm, color=c0, alpha=0.18, label=l0))
        ax.add_patch(plt.Circle(params.plume0_xy, params.sigma_mm, fill=False, color=c0, ls="--", lw=0.9))
    c1 = "#059669" if swap_colors else "#dc2626"
    l1 = "Odor E (Reward)" if swap_colors else ("Odor E (Plume)" if single else "Odor E (Punish)")
    ax.add_patch(plt.Circle(params.plume1_xy, params.core_radius_mm, color=c1, alpha=0.18, label=l1))
    ax.add_patch(plt.Circle(params.plume1_xy, params.sigma_mm, fill=False, color=c1, ls="--", lw=0.9))
    ax.set_xlim(-106, 106); ax.set_ylim(-106, 106)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10.0)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")


def make_plot(
    arena_p: ArenaParams,
    s1_sum: dict[str, Any],
    t1_sum: dict[str, Any],
    t2_sum: dict[str, Any],
    arm_summaries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.5), dpi=140)
    fig.suptitle(
        "EGHH Milestone C (eghh03): Closed-Loop 2D Odor-Plume Arena Driven by Real v783 DNa02 Steering",
        fontsize=12.6, fontweight="bold",
    )

    # Panel A: Stage 1 innate chemotaxis tracks (DNa02_live vs DNa02_blind)
    ax = axes[0, 0]
    _draw_arena(ax, arena_p, single=True, title="Stage 1: Innate DNa02 Chemotaxis (6 s)")
    for b in range(8):
        ax.plot(s1_sum["x"][:, b], s1_sum["y"][:, b], color="#2563eb", lw=1.2, alpha=0.75, label="DNa02_live" if b == 0 else None)
    for b in range(8, 16):
        ax.plot(s1_sum["x"][:, b], s1_sum["y"][:, b], color="#94a3b8", lw=1.0, alpha=0.65, ls="--", label="DNa02_blind" if b == 8 else None)
    ax.scatter([0], [0], color="#111827", s=30, zorder=5)
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel B: Test 1 tracks (even Clone-0 flies: D=Reward, E=Punish)
    ax = axes[0, 1]
    _draw_arena(ax, arena_p, single=False, title="Stage 2B: Test 1 Tracks (C0 Flies: D=Rew, E=Pun)")
    acol = {"frozen_ctrl": "#64748b", "ortho_shuf_direct_dn": "#f59e0b", "local_mbon_direct_dn": "#2563eb", "local_mbon_pfl3_proxy": "#059669"}
    for ai, nm in enumerate(EGHH03_ARM_NAMES):
        for off in (0, 2):  # Clone 0 only so D=Reward matches shading
            b = 4 * ai + off
            ax.plot(t1_sum["x"][:, b], t1_sum["y"][:, b], color=acol[nm], lw=1.35, alpha=0.85, label=nm if off == 0 else None)
    ax.scatter([0], [0], color="#111827", s=30, zorder=5)
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel C: Test 2 post-swap tracks (even Clone-0 flies: E=NEW Reward, D=Punish)
    ax = axes[1, 0]
    _draw_arena(ax, arena_p, single=False, title="Stage 2D: Test 2 Post-Swap Tracks (C0: E=NEW Rew)", swap_colors=True)
    for ai, nm in enumerate(EGHH03_ARM_NAMES):
        for off in (0, 2):
            b = 4 * ai + off
            ax.plot(t2_sum["x"][:, b], t2_sum["y"][:, b], color=acol[nm], lw=1.35, alpha=0.85, label=nm if off == 0 else None)
    ax.scatter([0], [0], color="#111827", s=30, zorder=5)
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel D: Behavioral PI_1, PI_2 & Closed-Loop MBON Acq/Rev Scores
    ax = axes[1, 1]
    x = np.arange(len(arm_summaries)); w = 0.19
    short = [a.replace("local_mbon_", "lm_").replace("ortho_shuf_", "ortho_") for a in EGHH03_ARM_NAMES]
    ax.bar(x - 1.5 * w, [r["pi_1"]["mean"] for r in arm_summaries], w, yerr=[r["pi_1"]["sd"] for r in arm_summaries], capsize=2, color="#059669", label="PI_1 (Behav Acq)")
    ax.bar(x - 0.5 * w, [r["pi_2"]["mean"] for r in arm_summaries], w, yerr=[r["pi_2"]["sd"] for r in arm_summaries], capsize=2, color="#10b981", hatch="//", label="PI_2 (Behav Rev)")
    ax.bar(x + 0.5 * w, [r["mbon_acq"]["mean"] for r in arm_summaries], w, yerr=[r["mbon_acq"]["sd"] for r in arm_summaries], capsize=2, color="#2563eb", label="MBON Acq")
    ax.bar(x + 1.5 * w, [r["mbon_rev"]["mean"] for r in arm_summaries], w, yerr=[r["mbon_rev"]["sd"] for r in arm_summaries], capsize=2, color="#7c3aed", hatch="//", label="MBON Rev")
    ax.axhline(0.15, color="#059669", ls="--", lw=0.9, label="+0.15 PI Gate")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.0, rotation=12)
    ax.set_ylabel("Preference Index / MBON Score")
    ax.set_title("Closed-Loop Behavioral PI vs. Underlying MBON Learning")
    ax.legend(fontsize=7.3, ncol=2, loc="best")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    B = 16
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    t0_all = time.perf_counter()
    print("=" * 98)
    print("EGHH MILESTONE C (eghh03): CLOSED-LOOP 2D ODOR-PLUME ARENA DRIVEN BY REAL v783 DNa02 (B=16)")
    print("=" * 98)

    data_dir = REPO_ROOT / "data" / "flywire"
    mb = json.loads((data_dir / "mb_circuit_v783.json").read_text(encoding="utf-8"))
    ver_ids = json.loads((data_dir / "verified_ids.json").read_text(encoding="utf-8"))
    apl_l, apl_r = mb["apl_by_side"]["apl_left"]["idx"], mb["apl_by_side"]["apl_right"]["idx"]

    conn = load_flywire_version(
        data_dir, version="783", w_syn=args.w_syn, device=device,
        zero_out_pre_indices=[apl_l, apl_r], repair_al_nt_signs=True,
    )
    con_path = data_dir / conn.metadata["connectivity_file"]
    df_comp = pd.read_csv(data_dir / conn.metadata["completeness_file"], index_col=0)
    idx_to_rid = df_comp.index.astype(str).tolist()
    rid_to_idx = {r: i for i, r in enumerate(idx_to_rid)}
    tsv = pd.read_csv(data_dir / "Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "cell_type", "side", "top_nt"], low_memory=False)
    id_to_ct = dict(zip(tsv["root_id"].astype(str), tsv["cell_type"].fillna("").astype(str)))
    id_to_side = dict(zip(tsv["root_id"].astype(str), tsv["side"].fillna("").astype(str).str.lower()))
    id_to_nt = dict(zip(tsv["root_id"].astype(str), tsv["top_nt"].fillna("").astype(str).str.lower()))

    vg = ver_ids["groups"]
    sugar_idx = [rid_to_idx[str(r)] for r in vg["sugar_grn_right"]["root_ids"] if str(r) in rid_to_idx]
    bitter_idx = [rid_to_idx[str(r)] for r in vg["bitter_grn"]["root_ids"] if str(r) in rid_to_idx]

    kc_idx = mb["groups"]["kenyon_cell"]["indices"]
    mbon_all_idx = mb["groups"]["mbon"]["indices"]
    pam_dom_idx = sorted(mb["mbon_compartment_lock"]["indices_by_class"]["pam_dominant"])
    ppl1_dom_idx = sorted(mb["mbon_compartment_lock"]["indices_by_class"]["ppl1_dominant"])
    ppl1_dan_idx = mb["groups"]["ppl1_dan"]["indices"]
    pam_dan_top40 = _select_top_pam_dans(mb, con_path, k=40)

    # Balanced 5L / 5R bilateral ALPNs for both Odor D and Odor E
    alpn_ranked = [int(x) for x in mb["mb_afferents"]["alpn_to_kc"]["indices"]]
    def _bal_odor(gloms: list[str], k_side: int = 5) -> tuple[list[int], list[int]]:
        ls, rs = [], []
        for idx in alpn_ranked:
            ct = id_to_ct.get(idx_to_rid[idx], "")
            if (ct.split("_")[0] if "_" in ct else ct) not in gloms:
                continue
            sd = id_to_side.get(idx_to_rid[idx], "")
            if sd == "left" and len(ls) < k_side:
                ls.append(idx)
            elif sd == "right" and len(rs) < k_side:
                rs.append(idx)
        return ls, rs

    d_L, d_R = _bal_odor(["VA5", "DM3", "VC2"], 5)
    e_L, e_R = _bal_odor(["VC4", "DM5", "VA4"], 5)
    assert len(d_L) == 5 and len(d_R) == 5 and len(e_L) == 5 and len(e_R) == 5
    print(f"Balanced Bilateral ALPNs: Odor D={len(d_L)}L/{len(d_R)}R | Odor E={len(e_L)}L/{len(e_R)}R")
    print(f"Steering DNs: DNa02 L={DNA02_L}, R={DNA02_R} | Speed pool={FWD_DN_INDICES}")

    df_con_raw = pd.read_parquet(con_path)
    pre_r = df_con_raw["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post_r = df_con_raw["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    cnt_r = df_con_raw["Excitatory x Connectivity"].to_numpy(dtype=np.float32)
    ent_r = np.array([id_to_nt.get(idx_to_rid[int(i)], "") for i in pre_r], dtype=object)
    cnt_r = np.where(((ent_r == "gaba") | (ent_r == "glutamate")) & (cnt_r > 0), -np.abs(cnt_r), cnt_r)

    lif = LIFParams(w_syn=args.w_syn, t_delay=args.t_delay)
    dt_s = lif.dt / 1000.0
    ctrl_steps = max(1, int(round(args.ctrl_ms / lif.dt)))
    rec_every = max(1, int(round(50.0 / args.ctrl_ms)))
    decay_dn = math.exp(-lif.dt / args.tau_dn)
    alpha_dn = 1000.0 / args.tau_dn
    fwd_t = torch.tensor(FWD_DN_INDICES, dtype=torch.int64, device=device)
    pam_dom_t = torch.tensor(pam_dom_idx, dtype=torch.int64, device=device)
    ppl1_dom_t = torch.tensor(ppl1_dom_idx, dtype=torch.int64, device=device)
    arena_p = ArenaParams()

    # Exact KC->MBON split
    kc_m = np.zeros(conn.n_neurons, dtype=bool); kc_m[kc_idx] = True
    mb_m = np.zeros(conn.n_neurons, dtype=bool); mb_m[mbon_all_idx] = True
    pm = kc_m[conn.csr_pre] & mb_m[conn.csr_post]
    n_mb_edges = int(pm.sum())
    W_f, pe = split_connectome(conn, pm, batch_size=B, device=device)
    max_diff = verify_split_equivalence(conn.W_csr, W_f, pe, conn.n_neurons, batch_size=B, device=device)
    print(f"Plastic KC->MBON edges: {n_mb_edges:,} | Split max_abs_diff = {max_diff:.3e} mV")
    del conn.W_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sim = LIFSimulator(conn.n_neurons, B, W_f, params=lif, plastic_edges=pe, device=device, seed=args.seed)
    apl = GradedAPLFeedback(conn.n_neurons, B, apl_l, apl_r, kc_idx, pre_r, post_r, cnt_r, w_syn=args.w_syn, apl_gain=args.apl_gain, tau_apl=args.tau_apl, dt=lif.dt, device=device)

    all_poi = sorted(set(d_L + d_R + e_L + e_R + sugar_idx + bitter_idx + pam_dan_top40 + ppl1_dan_idx))
    pos = {i: p for p, i in enumerate(all_poi)}
    poi_t = torch.tensor(all_poi, dtype=torch.int64, device=device)
    dL_p = torch.tensor([pos[i] for i in d_L], dtype=torch.int64, device=device)
    dR_p = torch.tensor([pos[i] for i in d_R], dtype=torch.int64, device=device)
    eL_p = torch.tensor([pos[i] for i in e_L], dtype=torch.int64, device=device)
    eR_p = torch.tensor([pos[i] for i in e_R], dtype=torch.int64, device=device)
    sug_p = torch.tensor([pos[i] for i in sugar_idx], dtype=torch.int64, device=device)
    bit_p = torch.tensor([pos[i] for i in bitter_idx], dtype=torch.int64, device=device)
    pam_p = torch.tensor([pos[i] for i in pam_dan_top40], dtype=torch.int64, device=device)
    ppl1_p = torch.tensor([pos[i] for i in ppl1_dan_idx], dtype=torch.int64, device=device)

    # Set refractory = 0 once for all potential sensory/DAN inputs
    rates_buf = torch.zeros((len(all_poi), B), dtype=torch.float32, device=device)
    sim.ref_steps_nb[poi_t, :] = 0

    def _run_arena_phase(
        arena: OdorPlumeArena, dur_ms: float, desc: str,
        blind_mask: torch.Tensor | None,
        pfl3_mask: torch.Tensor | None,
        v_pre_d: float, v_pre_e: float,
        plastic_on: bool, mb_plast: MBKeyedPlasticity | None, homeo: HomeostaticBank | None,
        c0_rew_is_d: bool, us_on: bool, seed_val: int,
    ) -> dict[str, Any]:
        sim.reset_state(); apl.reset(); sim.rng.manual_seed(seed_val)
        if mb_plast is not None:
            mb_plast.reset_traces()
        r_dna_l = torch.zeros(B, dtype=torch.float32, device=device)
        r_dna_r = torch.zeros(B, dtype=torch.float32, device=device)
        r_fwd = torch.zeros(B, dtype=torch.float32, device=device)
        r_pam_m = torch.zeros(B, dtype=torch.float32, device=device)
        r_ppl1_m = torch.zeros(B, dtype=torch.float32, device=device)

        n_ctrl = int(round(dur_ms / args.ctrl_ms))
        c0_is_d_t = torch.tensor([(b % 2 == 0) == c0_rew_is_d for b in range(B)], dtype=torch.bool, device=device)
        n_steps_tot = 0
        us_d_hits = torch.zeros(B, dtype=torch.float32, device=device)
        us_e_hits = torch.zeros(B, dtype=torch.float32, device=device)
        # Share identical exploratory angular noise between live & blind pairs in Stage 1
        noise_rng = torch.Generator(device=device).manual_seed(seed_val + 777)

        with tqdm(total=n_ctrl, desc=desc, unit="ctrl", leave=False) as pbar:
            for ci in range(n_ctrl):
                c0L, c0R, c1L, c1R, in0, in1 = arena.sample_antennae()
                if us_on:
                    us_d_hits.add_(in0.float()); us_e_hits.add_(in1.float())
                if ci % rec_every == 0:
                    arena.record(in0, in1)

                # Update Poisson firing rates directly from bilateral antennae & plume core taste
                rates_buf.zero_()
                rates_buf[dL_p, :] = c0L * args.odor_max_hz
                rates_buf[dR_p, :] = c0R * args.odor_max_hz
                rates_buf[eL_p, :] = c1L * args.odor_max_hz
                rates_buf[eR_p, :] = c1R * args.odor_max_hz
                if us_on:
                    # Reward core -> Sugar GRN + PAM | Punish core -> Bitter GRN + PPL1
                    rew_hit = (in0 & c0_is_d_t) | (in1 & ~c0_is_d_t)
                    pun_hit = (in0 & ~c0_is_d_t) | (in1 & c0_is_d_t)
                    if bool(rew_hit.any().item()):
                        rh = rew_hit.float()
                        rates_buf[sug_p, :] += rh * args.taste_hz
                        rates_buf[pam_p, :] += rh * args.dan_hz
                    if bool(pun_hit.any().item()):
                        ph = pun_hit.float()
                        rates_buf[bit_p, :] += ph * args.taste_hz
                        rates_buf[ppl1_p, :] += ph * args.dan_hz
                probs_buf = (rates_buf * (lif.dt / 1000.0)).clamp(0.0, 1.0)

                for _ in range(ctrl_steps):
                    n_steps_tot += 1
                    apl.inject_into_g(sim.g)
                    spk = sim.step(poi_t, probs_buf)
                    apl.update(spk)
                    sf = spk.to(torch.float32)
                    r_dna_l.mul_(decay_dn).add_(sf[DNA02_L, :], alpha=alpha_dn)
                    r_dna_r.mul_(decay_dn).add_(sf[DNA02_R, :], alpha=alpha_dn)
                    r_fwd.mul_(decay_dn).add_(sf.index_select(0, fwd_t).mean(dim=0), alpha=alpha_dn)
                    if pfl3_mask is not None:
                        r_pam_m.mul_(decay_dn).add_(sf.index_select(0, pam_dom_t).mean(dim=0), alpha=alpha_dn)
                        r_ppl1_m.mul_(decay_dn).add_(sf.index_select(0, ppl1_dom_t).mean(dim=0), alpha=alpha_dn)
                    if plastic_on and mb_plast is not None and homeo is not None:
                        mb_plast.update(spk, t_ms=n_steps_tot * lif.dt)
                        homeo.apply(n_steps_tot)

                # Pure DNa02 L-R steering & speed DN modulation
                omega = args.k_turn * (r_dna_l - r_dna_r)
                if pfl3_mask is not None:
                    v_live = (r_ppl1_m - r_pam_m) / (r_ppl1_m + r_pam_m + 1.0)
                    c0_tot = 0.5 * (c0L + c0R); c1_tot = 0.5 * (c1L + c1R)
                    v_ref = (c0_tot * v_pre_d + c1_tot * v_pre_e) / (c0_tot + c1_tot + 1e-6)
                    sign_gain = torch.tanh(6.0 * (v_live - v_ref))
                    omega = torch.where(pfl3_mask, omega * sign_gain, omega)
                if blind_mask is not None:
                    omega = torch.where(blind_mask, torch.zeros_like(omega), omega)

                speed = args.v_base * (0.35 + 0.65 * (r_fwd / args.r_fwd_ref)).clamp(0.15, 1.8)
                if blind_mask is not None:
                    # Pair blind lanes 8..15 with identical noise as live lanes 0..7
                    half_n = torch.randn(8, generator=noise_rng, device=device) * (arena_p.exploratory_sigma_rad_sqrt_s * math.sqrt(args.ctrl_ms / 1000.0))
                    n_ov = torch.cat([half_n, half_n], dim=0)
                    arena.step(omega, speed, args.ctrl_ms / 1000.0, noise_override=n_ov)
                else:
                    arena.step(omega, speed, args.ctrl_ms / 1000.0)
                if (ci + 1) % 20 == 0:
                    pbar.update(20)
        res = arena.summarize()
        res["us_d_frac"] = [float(x) for x in (us_d_hits / max(n_ctrl, 1)).cpu().tolist()]
        res["us_e_frac"] = [float(x) for x in (us_e_hits / max(n_ctrl, 1)).cpu().tolist()]
        return res

    # Baseline open-loop MBON valence for Odor D and E (frozen)
    v_pre_all = _run_mbon_probe(sim, apl, {"odor_d": d_L + d_R, "odor_e": e_L + e_R}, 150.0, pam_dom_t, ppl1_dom_t, args.probe_ms, args.seed + 10)
    v_pre_d = float(np.mean(v_pre_all["odor_d"]))
    v_pre_e = float(np.mean(v_pre_all["odor_e"]))
    print(f"Baseline MBON Valence: V_pre(D)={v_pre_d:+.3f} | V_pre(E)={v_pre_e:+.3f}")

    # === STAGE 1: INNATE CLOSED-LOOP DNa02 CHEMOTAXIS (Single Plume, Frozen Weights) ===
    print("\n--- Stage 1: Innate Closed-Loop DNa02 Chemotaxis (6,000 ms, B=16) ---")
    ar1 = OdorPlumeArena(B, arena_p, device=device, seed=args.seed, single_plume=True)
    th_half = torch.rand(8, generator=ar1.rng, device=device) * (2.0 * math.pi) - math.pi
    ar1.reset(0.0, 0.0, init_theta=torch.cat([th_half, th_half], dim=0))
    blind_m = torch.tensor([b >= 8 for b in range(B)], dtype=torch.bool, device=device)
    s1_sum = _run_arena_phase(ar1, args.stage1_ms, "Stage 1 Innate DNa02", blind_m, None, v_pre_d, v_pre_e, False, None, None, True, False, args.seed + 100)
    live_dwell, blind_dwell = s1_sum["frac_core1"][:8], s1_sum["frac_core1"][8:]
    live_dist, blind_dist = s1_sum["mean_dist1"][:8], s1_sum["mean_dist1"][8:]
    p_dwell = _welch_p(live_dwell, blind_dwell)
    p_dist = _welch_p(live_dist, blind_dist)
    g_c1 = bool((p_dist < 0.05 or p_dwell < 0.05) and (np.mean(live_dwell) >= 1.5 * max(np.mean(blind_dwell), 1e-4) or np.mean(live_dist) < np.mean(blind_dist) - 8.0))
    print(f"  DNa02_live : dwell={100*np.mean(live_dwell):5.1f}%±{100*np.std(live_dwell,ddof=1):4.1f}% | mean_dist={np.mean(live_dist):5.1f}±{np.std(live_dist,ddof=1):4.1f} mm")
    print(f"  DNa02_blind: dwell={100*np.mean(blind_dwell):5.1f}%±{100*np.std(blind_dwell,ddof=1):4.1f}% | mean_dist={np.mean(blind_dist):5.1f}±{np.std(blind_dist,ddof=1):4.1f} mm")
    print(f"  Welch p(dwell)={p_dwell:.4g} | p(dist)={p_dist:.4g} -> G_C1_innate_chemotaxis={'PASS' if g_c1 else 'FAIL'}")

    # === STAGE 2: CLOSED-LOOP ASSOCIATIVE FORAGING & PLUME-SWAP REVERSAL ===
    policies = ["frozen"] * 4 + ["keyed_local_mbon_pe"] * 12
    mb_plast = MBKeyedPlasticity(
        plastic_edges=pe, n_neurons=conn.n_neurons,
        pam_dan_idx=pam_dan_top40, ppl1_dan_idx=ppl1_dan_idx,
        mbon_all_idx=mbon_all_idx, mbon_pam_dom_idx=pam_dom_idx, mbon_ppl1_dom_idx=ppl1_dom_idx,
        params=MBPlasticityParams(
            dt=lif.dt, tau_e=args.tau_e, eta=args.eta, beta_rec=args.beta_rec,
            bound_mult=args.bound_mult, w_syn=args.w_syn, dan_norm_hz=args.dan_hz,
            d_pam_base=0.0503, d_ppl1_base=0.1054,
        ),
        lane_policy_override=policies,
    )
    # Apply TRUE orthogonal 50/50 MBON partition to lanes 4..7 (ortho_shuf_direct_dn)
    rng_o = np.random.default_rng(123)
    p_perm = rng_o.permutation(pam_dom_idx).tolist()
    l_perm = rng_o.permutation(ppl1_dom_idx).tolist()
    ortho_pam_s = set(p_perm[: len(pam_dom_idx) // 2] + l_perm[: len(pam_dom_idx) // 2])
    ortho_ppl1_s = set(p_perm[len(pam_dom_idx) // 2 :] + l_perm[len(pam_dom_idx) // 2 :])
    post_np = pe.post_idx.cpu().numpy()
    o_pam_e = torch.tensor([1.0 if int(p) in ortho_pam_s else 0.0 for p in post_np], dtype=torch.float32, device=device)
    o_ppl1_e = torch.tensor([1.0 if int(p) in ortho_ppl1_s else 0.0 for p in post_np], dtype=torch.float32, device=device)
    mb_plast.mask_pam[:, 4:8] = o_pam_e.unsqueeze(1)
    mb_plast.mask_ppl1[:, 4:8] = o_ppl1_e.unsqueeze(1)

    homeo = HomeostaticBank(plastic_edges=pe, n_neurons=conn.n_neurons, lane_modes=["none"] * 4 + ["norm"] * 12,
                            params=HomeostasisParams(dt=lif.dt, alpha_norm=args.alpha_norm, homeo_interval_ms=10.0))
    pfl3_m = torch.tensor([b >= 12 for b in range(B)], dtype=torch.bool, device=device)
    ar2 = OdorPlumeArena(B, arena_p, device=device, seed=args.seed + 50, single_plume=False)

    print("\n--- Stage 2: Closed-Loop Associative Foraging & Plume-Swap Reversal ---")
    # 2A: Acquisition foraging (2 bouts: start near D, then start near E)
    ar2.reset(-25.0, 0.0, seed=args.seed + 201)
    b1a = _run_arena_phase(ar2, args.forage_bout_ms, "2A Bout1 Acq (near D)", None, pfl3_m, v_pre_d, v_pre_e, True, mb_plast, homeo, True, True, args.seed + 201)
    ar2.reset(25.0, 0.0, seed=args.seed + 202)
    b1b = _run_arena_phase(ar2, args.forage_bout_ms, "2A Bout2 Acq (near E)", None, pfl3_m, v_pre_d, v_pre_e, True, mb_plast, homeo, True, True, args.seed + 202)
    st_p1 = mb_plast.stats()
    vp1 = _run_mbon_probe(sim, apl, {"odor_d": d_L + d_R, "odor_e": e_L + e_R}, 150.0, pam_dom_t, ppl1_dom_t, args.probe_ms, args.seed + 300)

    # 2B: Frozen Behavioral Test 1 (start at (0,0), US OFF)
    th_t1 = torch.rand(4, generator=ar2.rng, device=device) * (2.0 * math.pi) - math.pi
    ar2.reset(0.0, 0.0, init_theta=th_t1.repeat(4))
    t1_sum = _run_arena_phase(ar2, args.test_ms, "2B Test 1 (US OFF)", None, pfl3_m, v_pre_d, v_pre_e, False, None, None, True, False, args.seed + 310)

    # 2C: Plume-Swap Reversal Foraging (Sugar/Bitter SWAPPED)
    ar2.reset(-25.0, 0.0, seed=args.seed + 401)
    b2a = _run_arena_phase(ar2, args.forage_bout_ms, "2C Bout1 Rev (near D)", None, pfl3_m, v_pre_d, v_pre_e, True, mb_plast, homeo, False, True, args.seed + 401)
    ar2.reset(25.0, 0.0, seed=args.seed + 402)
    b2b = _run_arena_phase(ar2, args.forage_bout_ms, "2C Bout2 Rev (near E)", None, pfl3_m, v_pre_d, v_pre_e, True, mb_plast, homeo, False, True, args.seed + 402)
    st_p2 = mb_plast.stats()
    vp2 = _run_mbon_probe(sim, apl, {"odor_d": d_L + d_R, "odor_e": e_L + e_R}, 150.0, pam_dom_t, ppl1_dom_t, args.probe_ms, args.seed + 500)

    # 2D: Frozen Behavioral Test 2 (start at (0,0), US OFF)
    th_t2 = torch.rand(4, generator=ar2.rng, device=device) * (2.0 * math.pi) - math.pi
    ar2.reset(0.0, 0.0, init_theta=th_t2.repeat(4))
    t2_sum = _run_arena_phase(ar2, args.test_ms, "2D Test 2 Post-Swap", None, pfl3_m, v_pre_d, v_pre_e, False, None, None, False, False, args.seed + 510)

    wall_sec = time.perf_counter() - t0_all
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    # Compute PI_1, PI_2, and MBON Acq/Rev aligned to each lane's contingency
    pi1, pi2, mbon_acq, mbon_rev = [], [], [], []
    for b in range(B):
        is_c1 = (b % 2) == 1
        t_rew1 = t1_sum["frac_core1"][b] if is_c1 else t1_sum["frac_core0"][b]
        t_pun1 = t1_sum["frac_core0"][b] if is_c1 else t1_sum["frac_core1"][b]
        pi1.append((t_rew1 - t_pun1) / (t_rew1 + t_pun1 + 1e-6))

        t_rew2 = t2_sum["frac_core0"][b] if is_c1 else t2_sum["frac_core1"][b]
        t_pun2 = t2_sum["frac_core1"][b] if is_c1 else t2_sum["frac_core0"][b]
        pi2.append((t_rew2 - t_pun2) / (t_rew2 + t_pun2 + 1e-6))

        dd1 = vp1["odor_d"][b] - v_pre_d; de1 = vp1["odor_e"][b] - v_pre_e
        dd2 = vp2["odor_d"][b] - v_pre_d; de2 = vp2["odor_e"][b] - v_pre_e
        mbon_acq.append((de1 - dd1) if is_c1 else (dd1 - de1))
        mbon_rev.append((dd2 - de2) if is_c1 else (de2 - dd2))

    def _ms(xs: list[float]) -> dict[str, float]:
        a = np.asarray(xs, dtype=np.float64)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0, "vals": [float(v) for v in xs]}

    print(f"\nWall={wall_sec:.1f} s ({wall_sec/60:.1f} min) | Peak VRAM={peak_mb:.1f} MB ({peak_mb/1024:.3f} GB)")
    print(f"\n{'Arm (N=4)':>22} | {'PI_1 (Acq)':>13} {'PI_2 (Rev)':>13} | {'MBON Acq':>13} {'MBON Rev':>13} | {'Drift':>5} {'MaxW':>5} | {'US_D%':>5} {'US_E%':>5}")
    print("-" * 118)
    arm_summaries: list[dict[str, Any]] = []
    for ai, nm in enumerate(EGHH03_ARM_NAMES):
        sl = slice(4 * ai, 4 * (ai + 1))
        usd = float(np.mean(b1a["us_d_frac"][sl] + b1b["us_d_frac"][sl])) * 100.0
        use = float(np.mean(b1a["us_e_frac"][sl] + b1b["us_e_frac"][sl])) * 100.0
        rec = {
            "arm": nm,
            "pi_1": _ms(pi1[sl]), "pi_2": _ms(pi2[sl]),
            "mbon_acq": _ms(mbon_acq[sl]), "mbon_rev": _ms(mbon_rev[sl]),
            "drift_p1": float(np.mean(st_p1["rel_l2_drift"][sl])),
            "drift_p2": float(np.mean(st_p2["rel_l2_drift"][sl])),
            "max_abs_w": float(np.max(st_p2["max_abs_w"][sl])),
            "acq_us_d_pct": usd, "acq_us_e_pct": use,
        }
        arm_summaries.append(rec)
        print(
            f"{nm:>22s} | {rec['pi_1']['mean']:+6.3f}±{rec['pi_1']['sd']:.3f} {rec['pi_2']['mean']:+6.3f}±{rec['pi_2']['sd']:.3f} | "
            f"{rec['mbon_acq']['mean']:+6.3f}±{rec['mbon_acq']['sd']:.3f} {rec['mbon_rev']['mean']:+6.3f}±{rec['mbon_rev']['sd']:.3f} | "
            f"{rec['drift_p2']:5.3f} {rec['max_abs_w']:5.1f} | {usd:4.1f}% {use:4.1f}%"
        )

    by = {r["arm"]: r for r in arm_summaries}
    dir_a, p3_a = by["local_mbon_direct_dn"], by["local_mbon_pfl3_proxy"]
    gates = {
        "G_C1_innate_chemotaxis": g_c1,
        "G_C2_closed_loop_learning_direct": bool(dir_a["mbon_acq"]["mean"] >= 0.10 and dir_a["mbon_rev"]["mean"] >= 0.10 and dir_a["max_abs_w"] < 500.0),
        "G_C2_closed_loop_learning_pfl3": bool(p3_a["mbon_acq"]["mean"] >= 0.10 and p3_a["mbon_rev"]["mean"] >= 0.10 and p3_a["max_abs_w"] < 500.0),
        "G_C3_behavioral_direct_dn": bool(dir_a["pi_1"]["mean"] >= 0.15 and dir_a["pi_2"]["mean"] >= 0.15),
        "G_C3_behavioral_pfl3_proxy": bool(p3_a["pi_1"]["mean"] >= 0.15 and p3_a["pi_2"]["mean"] >= 0.15),
    }
    print("\n--- Pre-Registered Milestone C Gates ---")
    for gk, gv in gates.items():
        print(f"  {gk:>34s}: {'PASS' if gv else 'FAIL'}")

    out_dir = REPO_ROOT / "results"; out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"eghh03_metrics_{args.tag}.json"
    png_path = out_dir / f"eghh03_closed_loop_arena_{args.tag}.png"
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "synthetic": False,
        "connectome_version": conn.version, "batch_size": B,
        "n_neurons": conn.n_neurons, "n_plastic_kc_mbon_edges": n_mb_edges,
        "split_max_abs_diff_mV": max_diff, "wall_sec": float(wall_sec), "peak_vram_mb": peak_mb,
        "params": vars(args),
        "stage1_innate": {
            "dna02_live_dwell": live_dwell, "dna02_blind_dwell": blind_dwell,
            "dna02_live_dist": live_dist, "dna02_blind_dist": blind_dist,
            "p_dwell": p_dwell, "p_dist": p_dist, "pass": g_c1,
        },
        "v_pre": {"odor_d": v_pre_d, "odor_e": v_pre_e},
        "arm_summaries": arm_summaries, "gates": gates,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_plot(arena_p, s1_sum, t1_sum, t2_sum, arm_summaries, png_path)
    print(f"\n[OK] Saved metrics: {json_path}")
    print(f"[OK] Saved plot:    {png_path}")


if __name__ == "__main__":
    main()
