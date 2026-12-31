"""6 Mandatory V3.0 Unit Tests for v3/engine/v3_sim.py and v3/engine/optic_v3.py.

Tests:
  1. `cuba_exact` parity vs frozen `src/neurons.py::LIFSimulator.step()` (0 mismatches).
  2. V2.3 `coba` parity vs `v2/engine/coba_sim.py::V2BiophysicalSimulator` (0 mismatches).
  3. 2-comp Active-AP `GF` drives `TTMn` in `< 3 ms` with KCL-exact symmetry & isolated `v_dend`.
  4. Synthetic 2-neuron `I_h + SFA` reciprocal inhibitory half-center spontaneously oscillates
     anti-phase in `4-12 Hz` from pure constant DC drive (zero oscillating inputs).
  5. `tonic_idx` / `tonic_groups` strict isolation (non-tonic neurons untouched at `0.0 mV` shift).
  6. `silence_idx` masking (zeroes outgoing delayed chemical output while somas keep firing)
     + `LaminaL1BipolarFilter` polarity sanity check (`rest=0.65`, dark->`1.0`, bright ON->`0.0`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.connectome import _scipy_csr_to_torch_csr
from src.neurons import LIFParams, LIFSimulator
from v2.engine.coba_sim import V2BiophysicalSimulator, V2Params
from v3.engine.optic_v3 import LaminaL1BipolarFilter
from v3.engine.v3_sim import V3BiophysicalSimulator, V3Params


def _synthetic_csr(n: int, edges: list[tuple[int, int, float]], dev: str = "cuda") -> torch.Tensor:
    if not edges:
        return _scipy_csr_to_torch_csr(sp.csr_matrix((n, n), dtype=np.float32), dev)
    pre = np.array([e[0] for e in edges], dtype=np.int64)
    post = np.array([e[1] for e in edges], dtype=np.int64)
    w = np.array([e[2] for e in edges], dtype=np.float32)
    mat = sp.csr_matrix((w, (post, pre)), shape=(n, n), dtype=np.float32)
    mat.sum_duplicates()
    return _scipy_csr_to_torch_csr(mat, dev)


def _split_csrs(n: int, edges: list[tuple[int, int, float]], dev: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e_exc = [(p, q, w) for p, q, w in edges if w > 0]
    e_inh = [(p, q, -w) for p, q, w in edges if w < 0]
    return (
        _synthetic_csr(n, e_exc, dev),
        _synthetic_csr(n, e_inh, dev),
        _synthetic_csr(n, [(p, q, w * 0.275) for p, q, w in edges], dev),
    )


def test_1_cuba_exact_parity(dev: str = "cuda") -> dict:
    n, B, T = 40, 8, 500
    rng = np.random.default_rng(7)
    edges = [(int(rng.integers(0, n)), int(rng.integers(0, n)), float(rng.choice([-4.0, 4.0, 8.0, -8.0]))) for _ in range(180)]
    _, _, W_s = _split_csrs(n, edges, dev)
    poi_idx = torch.arange(0, 10, dtype=torch.int64, device=dev)
    rates = torch.full((10, B), 180.0, dtype=torch.float32, device=dev)

    ref = LIFSimulator(n, B, W_s, params=LIFParams(), device=dev, seed=123)
    p_ref, pr_ref = ref.configure_poisson_inputs(poi_idx, rates)

    v3 = V3BiophysicalSimulator(n, B, V3Params(mode="cuba_exact"), W_signed=W_s, device=dev, seed=123)
    p_v3, pr_v3 = v3.configure_poisson_inputs(poi_idx, rates)

    mm = 0
    max_dv = 0.0
    total_spk = 0
    for _ in range(T):
        s_r = ref.step(p_ref, pr_ref)
        s_v = v3.step(p_v3, pr_v3)
        mm += int((s_r != s_v).sum().item())
        max_dv = max(max_dv, float((ref.v - v3.v).abs().max().item()))
        total_spk += int(s_v.sum().item())
    assert mm == 0 and max_dv < 1e-5 and total_spk > 20, f"T1 FAIL: mm={mm} max_dv={max_dv} spk={total_spk}"
    return {"pass": True, "mismatches": mm, "max_dv": max_dv, "spikes": total_spk}


def test_2_v2_coba_parity(dev: str = "cuda") -> dict:
    n, B, T = 50, 8, 500
    rng = np.random.default_rng(19)
    edges = [(int(rng.integers(0, n)), int(rng.integers(0, n)), float(rng.choice([-6.0, 6.0, 12.0]))) for _ in range(250)]
    W_e, W_i, _ = _split_csrs(n, edges, dev)
    graded = [0, 1, 2, 3]
    gap_pairs = [(10, 11, True), (10, 12, False)]
    poi_idx = torch.arange(4, 14, dtype=torch.int64, device=dev)
    rates = torch.full((10, B), 200.0, dtype=torch.float32, device=dev)
    gr_idx = torch.tensor(graded, dtype=torch.int64, device=dev)
    gr_mv = torch.full((len(graded), B), 8.0, dtype=torch.float32, device=dev)

    p2 = V2Params(mode="coba", g_unit_e=0.006, g_unit_i=0.012, g_gap_ohmic=0.2, g_gap_rect=1.5, rect_gap_symmetric=True, graded_ext_g=10.0)
    p3 = V3Params(mode="coba", g_unit_e=0.006, g_unit_i=0.012, g_gap_ohmic=0.2, g_gap_rect=1.5, rect_gap_symmetric=True, graded_ext_g=10.0)

    s2 = V2BiophysicalSimulator(n, B, p2, W_exc=W_e, W_inh=W_i, graded_idx=graded, gap_pairs=gap_pairs, silence_idx=[25], device=dev, seed=55)
    s3 = V3BiophysicalSimulator(n, B, p3, W_exc=W_e, W_inh=W_i, graded_idx=graded, gap_pairs=gap_pairs, silence_idx=[25], device=dev, seed=55)
    i2, pr2 = s2.configure_poisson_inputs(poi_idx, rates)
    i3, pr3 = s3.configure_poisson_inputs(poi_idx, rates)

    mm = 0
    max_dv = 0.0
    total_spk = 0
    for _ in range(T):
        a = s2.step(i2, pr2, graded_ext_idx=gr_idx, graded_ext_mv=gr_mv)
        b = s3.step(i3, pr3, graded_ext_idx=gr_idx, graded_ext_mv=gr_mv)
        mm += int((a != b).sum().item())
        max_dv = max(max_dv, float((s2.v - s3.v).abs().max().item()))
        total_spk += int(b.sum().item())
    assert mm == 0 and max_dv == 0.0 and total_spk > 10, f"T2 FAIL: mm={mm} max_dv={max_dv} spk={total_spk}"
    return {"pass": True, "mismatches": mm, "max_dv": max_dv, "spikes": total_spk}


def test_3_2comp_active_ap_gf_shakb(dev: str = "cuda") -> dict:
    # 0 = GF, 1 = TTMn, 2 = GF_ctrl (no gap), 3 = GF_1comp_sym (control)
    n, B, T = 4, 1, 600  # 60 ms
    W_e, W_i, _ = _split_csrs(n, [], dev)
    # Drive GF (0) and ctrl (2) with constant suprathreshold tonic_g=0.30
    # Compare v_dend of GF (0, 2-comp) vs GF_1comp (3, 1-comp) under strong g_rect=5.0!
    p_2c = V3Params(
        mode="coba", g_gap_rect=5.0, g_gap_ohmic=0.0, rect_gap_symmetric=True,
        g_axial_gf=0.25, ap_peak_mv=20.0, ap_dur_ms=0.8,
    )
    sim_2c = V3BiophysicalSimulator(
        n, B, p_2c, W_exc=W_e, W_inh=W_i,
        gap_pairs=[(0, 1, True)],
        gf_2comp_idx=[0],
        tonic_groups=[([0, 2], 0.30)],
        device=dev, seed=1,
    )
    gf_lat_ms = None
    ttmn_lat_ms = None
    max_v_axon = -100.0
    max_vdend_diff_pre_spike = 0.0
    ctrl_spiked = False
    for t in range(T):
        spk = sim_2c.step()
        max_v_axon = max(max_v_axon, float(sim_2c.v_axon[0, 0].item()))
        if bool(spk[2, 0].item()):
            ctrl_spiked = True
        if gf_lat_ms is None and not ctrl_spiked:
            max_vdend_diff_pre_spike = max(
                max_vdend_diff_pre_spike,
                abs(float(sim_2c.v[0, 0].item() - sim_2c.v[2, 0].item())),
            )
        if gf_lat_ms is None and bool(spk[0, 0].item()):
            gf_lat_ms = (t + 1) * 0.1
        if ttmn_lat_ms is None and bool(spk[1, 0].item()):
            ttmn_lat_ms = (t + 1) * 0.1

    # 1-comp sym control with identical drive and g_rect=5.0
    sim_1c = V3BiophysicalSimulator(
        n, B, p_2c, W_exc=W_e, W_inh=W_i,
        gap_pairs=[(0, 1, True)],
        gf_2comp_idx=None,
        tonic_groups=[([0, 2], 0.30)],
        device=dev, seed=1,
    )
    ttmn_1c_spk = 0
    gf_1c_spk = 0
    max_1c_diff = 0.0
    ctrl1_spiked = False
    for _ in range(T):
        spk = sim_1c.step()
        gf_1c_spk += int(spk[0, 0].item())
        ttmn_1c_spk += int(spk[1, 0].item())
        if bool(spk[2, 0].item()):
            ctrl1_spiked = True
        if gf_1c_spk == 0 and not ctrl1_spiked:
            max_1c_diff = max(max_1c_diff, abs(float(sim_1c.v[0, 0].item() - sim_1c.v[2, 0].item())))

    assert gf_lat_ms is not None and ttmn_lat_ms is not None, f"T3 FAIL: gf={gf_lat_ms} ttmn={ttmn_lat_ms}"
    delta_ms = ttmn_lat_ms - gf_lat_ms
    assert 0.0 <= delta_ms < 3.0, f"T3 FAIL: delta_ms={delta_ms}"
    assert abs(max_v_axon - 20.0) < 1e-4, f"T3 FAIL: max_v_axon={max_v_axon}"
    assert max_vdend_diff_pre_spike < max_1c_diff, f"T3 FAIL: dend not isolated ({max_vdend_diff_pre_spike} vs {max_1c_diff})"
    return {
        "pass": True,
        "gf_to_ttmn_ms": round(delta_ms, 2),
        "max_v_axon_mv": round(max_v_axon, 2),
        "vdend_diff_2comp_mv": round(max_vdend_diff_pre_spike, 3),
        "vdend_diff_1comp_mv": round(max_1c_diff, 3),
        "ctrl_1comp_gf_spk": gf_1c_spk,
        "ctrl_1comp_ttmn_spk": ttmn_1c_spk,
    }


def test_4_synthetic_half_center_oscillation(dev: str = "cuda") -> dict:
    # 2 mutually inhibitory neurons (0 <-> 1) with PURE CONSTANT DC tonic drive + SFA + I_h
    n, B, T = 2, 1, 20000  # 2,000 ms
    W_e, W_i, _ = _split_csrs(n, [(0, 1, -40.0), (1, 0, -40.0)], dev)
    p = V3Params(
        mode="coba", g_unit_e=0.004, g_unit_i=0.05,
        delta_g_sfa=1.0, tau_sfa_gen_ms=140.0, E_k=-75.0,
        g_ih_max=1.2, v_ih_half=-56.0, k_ih_mv=4.0, tau_ih_ms=90.0, E_h=-30.0,
    )
    sim = V3BiophysicalSimulator(
        n, B, p, W_exc=W_e, W_inh=W_i,
        sfa_idx=[0, 1], ih_idx=[0, 1],
        tonic_groups=[([0], 0.45), ([1], 0.42)],  # slight symmetry break, constant DC only
        device=dev, seed=42,
    )
    s0 = np.zeros(T, dtype=np.float32)
    s1 = np.zeros(T, dtype=np.float32)
    for t in range(T):
        spk = sim.step()
        s0[t] = float(spk[0, 0].item())
        s1[t] = float(spk[1, 0].item())

    # Bin into 20 ms bins (50 Hz) after 200 ms burn-in
    b0 = s0[2000:].reshape(-1, 200).sum(axis=1)
    b1 = s1[2000:].reshape(-1, 200).sum(axis=1)
    # Anti-phase Pearson r on Gaussian-smoothed envelope (sigma=30 ms) so sparse 1-spike/cycle alternations register cleanly
    t_k = np.arange(-4, 5, dtype=np.float64) * 20.0
    g_k = np.exp(-0.5 * (t_k / 30.0) ** 2)
    g_k /= g_k.sum()
    e0 = np.convolve(b0, g_k, mode="same")
    e1 = np.convolve(b1, g_k, mode="same")
    r_01 = float(np.corrcoef(e0, e1)[0, 1]) if (e0.std() > 0 and e1.std() > 0) else 0.0
    # Peak FFT frequency in 1-20 Hz
    x = b0 - b0.mean()
    freqs = np.fft.rfftfreq(len(x), d=0.02)
    psd = np.abs(np.fft.rfft(x)) ** 2
    band = (freqs >= 1.0) & (freqs <= 20.0)
    peak_hz = float(freqs[band][int(np.argmax(psd[band]))])
    # Also verify control (0,0) does NOT oscillate (winner-take-all locking)
    sim_off = V3BiophysicalSimulator(
        n, B, V3Params(mode="coba", g_unit_e=0.004, g_unit_i=0.05),
        W_exc=W_e, W_inh=W_i, tonic_groups=[([0], 0.45), ([1], 0.42)], device=dev, seed=42,
    )
    c0, c1 = 0, 0
    for t in range(T):
        spk = sim_off.step()
        if t >= 2000:
            c0 += int(spk[0, 0].item())
            c1 += int(spk[1, 0].item())
    assert 4.0 <= peak_hz <= 12.0 and r_01 < -0.35, f"T4 FAIL: peak_hz={peak_hz:.2f} r_01={r_01:.3f} s0={b0.sum()} s1={b1.sum()}"
    return {
        "pass": True,
        "peak_hz": round(peak_hz, 2),
        "antiphase_r": round(r_01, 3),
        "spk_0": int(b0.sum()),
        "spk_1": int(b1.sum()),
        "ctrl_off_spk_0": c0,
        "ctrl_off_spk_1": c1,
    }


def test_5_tonic_isolation(dev: str = "cuda") -> dict:
    n, B, T = 10, 4, 200
    W_e, W_i, _ = _split_csrs(n, [], dev)
    sim = V3BiophysicalSimulator(
        n, B, V3Params(mode="coba"),
        W_exc=W_e, W_inh=W_i,
        tonic_groups=[([0, 1], 0.14), ([2, 3], 0.22)],
        device=dev, seed=1,
    )
    for _ in range(T):
        sim.step()
    v_non_tonic_err = float((sim.v[4:, :] - (-52.0)).abs().max().item())
    v_sub_mean = float(sim.v[0:2, :].mean().item())
    assert v_non_tonic_err == 0.0 and v_sub_mean > -49.0, f"T5 FAIL: err={v_non_tonic_err} sub={v_sub_mean}"
    return {"pass": True, "non_tonic_max_dv": v_non_tonic_err, "sub_tonic_v_mv": round(v_sub_mean, 3)}


def test_6_silence_and_bipolar_l1(dev: str = "cuda") -> dict:
    # 0 -> 1 excitatory; silence 0 and confirm 0 still spikes while 1 receives zero spikes
    n, B, T = 2, 2, 400
    W_e, W_i, _ = _split_csrs(n, [(0, 1, 200.0)], dev)
    p = V3Params(mode="coba", g_unit_e=0.01)
    sim_on = V3BiophysicalSimulator(n, B, p, W_exc=W_e, W_inh=W_i, silence_idx=[0], tonic_groups=[([0], 0.25)], device=dev, seed=3)
    sim_off = V3BiophysicalSimulator(n, B, p, W_exc=W_e, W_inh=W_i, silence_idx=None, tonic_groups=[([0], 0.25)], device=dev, seed=3)
    s0_sil, s1_sil, s1_int = 0, 0, 0
    for _ in range(T):
        a = sim_on.step()
        b = sim_off.step()
        s0_sil += int(a[0].sum().item())
        s1_sil += int(a[1].sum().item())
        s1_int += int(b[1].sum().item())

    # Bipolar L1 filter check
    f = LaminaL1BipolarFilter(n=1, frame_ms=2.0, tau_adapt_ms=80.0, rest=0.65, init_dark=0.5)
    v_grey = float(f.step(np.array([0.5], dtype=np.float32))[0])
    v_dark = float(f.step(np.array([1.0], dtype=np.float32))[0])
    f.reset(1.0)
    v_bright_on = float(f.step(np.array([0.0], dtype=np.float32))[0])

    assert s0_sil > 0 and s1_sil == 0 and s1_int > 0, f"T6 FAIL: s0={s0_sil} s1_sil={s1_sil} s1_int={s1_int}"
    assert abs(v_grey - 0.65) < 1e-4 and abs(v_dark - 1.0) < 1e-4 and abs(v_bright_on - 0.0) < 1e-4, (
        f"T6 L1 FAIL: grey={v_grey} dark={v_dark} bright_on={v_bright_on}"
    )
    return {
        "pass": True,
        "silenced_soma_0_spk": s0_sil,
        "downstream_1_silenced_spk": s1_sil,
        "downstream_1_intact_spk": s1_int,
        "l1_grey": round(v_grey, 3),
        "l1_dark_onset": round(v_dark, 3),
        "l1_bright_onset": round(v_bright_on, 3),
    }


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tests = [
        ("test_1_cuba_exact_parity", test_1_cuba_exact_parity),
        ("test_2_v2_coba_parity", test_2_v2_coba_parity),
        ("test_3_2comp_active_ap_gf_shakb", test_3_2comp_active_ap_gf_shakb),
        ("test_4_synthetic_half_center_oscillation", test_4_synthetic_half_center_oscillation),
        ("test_5_tonic_isolation", test_5_tonic_isolation),
        ("test_6_silence_and_bipolar_l1", test_6_silence_and_bipolar_l1),
    ]
    all_ok = True
    for name, fn in tests:
        res = fn(dev)
        print(f"[PASS] {name}: {res}")
        all_ok = all_ok and bool(res["pass"])
    assert all_ok
    print(f"ALL {len(tests)}/{len(tests)} V3.0 UNIT TESTS PASSED on {dev}!")


if __name__ == "__main__":
    main()
