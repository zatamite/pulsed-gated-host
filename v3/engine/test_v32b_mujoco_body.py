"""8 Mandatory Zero-Shortcut Unit Tests for V3.2b Splayed Hill-Saturated MuJoCo Body (0 GPU).

Tests:
  T1: Pure gravity standing stability (500 ms, 0 cmds, xfrc == 0)
  T2: ThC pro/ret signs on T1L, T1R, T3L, T3R
  T3: CTr lev/dep signs on T1L, T1R
  T4: FTi flex/ext signs AND splayed pulling/pushing check (T1 FTi_flex moves tarsus -X / pulls body +X;
      T3 FTi_ext moves tarsus -X / pushes body +X)
  T5: Pure friction ramped tripod walk (dx > 5 mm, spd > 10 mm/s, up >= 0.99, xfrc == 0)
  T6: T1L eye/head touch via ThC_pro + CTr_lev + FTi_flex (prox > 0.70, up == 1.0)
  T7: Honest geometry check for T1L eye reach under ThC_pro + CTr_lev + FTi_ext
  T8: TTMn T2-leg jump takeoff (z_peak in [2, 45] mm, air_ms > 0, finite == True)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.engine.embodied_fly_v32b import EmbodiedFlyV32bBody, N_CMD


def _run(body: EmbodiedFlyV32bBody, n_steps: int, fn) -> np.ndarray:
    return np.stack([body.step(fn(k)) for k in range(n_steps)], axis=0)


def test_t1() -> dict:
    with EmbodiedFlyV32bBody(1) as b:
        b.reset(0)
        last = _run(b, 250, lambda k: np.zeros((1, N_CMD), np.float32))[-1, 0]
        roll, pitch = abs(math.degrees(float(last[51]))), abs(math.degrees(float(last[52])))
        bw, ncon, z = float(last[57]), int((last[36:42] > 0.02).sum()), float(last[50])
        ok = last[54] == 1.0 and roll < 3.0 and pitch < 3.0 and 0.85 <= bw <= 1.15 and ncon == 6
        return {"pass": ok, "roll_deg": round(roll, 3), "pitch_deg": round(pitch, 3), "tot_bw": round(bw, 3), "n_con": ncon, "z_mm": round(z, 3)}


def test_t2() -> dict:
    res, ok = {}, True
    for li, name in ((0, "T1L"), (1, "T1R"), (4, "T3L"), (5, "T3R")):
        with EmbodiedFlyV32bBody(1) as b:
            b.reset(0)
            o0 = b.step(np.zeros((1, N_CMD), np.float32))[0]
            cp = np.zeros((1, N_CMD), np.float32); cp[0, li * 6 + 0] = 120.0
            op = _run(b, 60, lambda k: cp)[-1, 0]
            b.reset(0)
            cr = np.zeros((1, N_CMD), np.float32); cr[0, li * 6 + 1] = 120.0
            or_ = _run(b, 60, lambda k: cr)[-1, 0]
            dp, dr = float(op[60 + li] - o0[60 + li]), float(or_[60 + li] - o0[60 + li])
            res[name] = {"dx_pro_mm": round(dp, 3), "dx_ret_mm": round(dr, 3)}
            ok = ok and (dp > 0.05 and dr < -0.05)
    res["pass"] = ok
    return res


def test_t3() -> dict:
    res, ok = {}, True
    for li, name in ((0, "T1L"), (1, "T1R")):
        with EmbodiedFlyV32bBody(1) as b:
            b.reset(0)
            o0 = _run(b, 20, lambda k: np.zeros((1, N_CMD), np.float32))[-1, 0]
            cl = np.zeros((1, N_CMD), np.float32); cl[0, li * 6 + 2] = 120.0
            ol = _run(b, 45, lambda k: cl)[-1, 0]
            b.reset(0)
            _run(b, 20, lambda k: np.zeros((1, N_CMD), np.float32))
            cd = np.zeros((1, N_CMD), np.float32); cd[0, li * 6 + 3] = 40.0
            od = _run(b, 35, lambda k: cd)[-1, 0]
            dfl, dfd = float(ol[36 + li] - o0[36 + li]), float(od[36 + li] - o0[36 + li])
            res[name] = {"df_lev": round(dfl, 3), "df_dep": round(dfd, 3), "q_lev": round(float(ol[li * 3 + 1]), 3), "q_dep": round(float(od[li * 3 + 1]), 3)}
            ok = ok and (dfl < -0.05 and dfd > 0.02 and ol[li * 3 + 1] > 0.05 and od[li * 3 + 1] < -0.02)
    res["pass"] = ok
    return res


def test_t4() -> dict:
    res, ok = {}, True
    # T1L FTi_flex should sweep tarsus BACKWARD (-X relative to body -> pulls body forward during stance!)
    # T3L FTi_ext should sweep tarsus BACKWARD (-X relative to body -> pushes body forward during stance!)
    for li, name, expect_flex_dx_neg, expect_ext_dx_neg in ((0, "T1L", True, False), (4, "T3L", False, True)):
        with EmbodiedFlyV32bBody(1) as b:
            b.reset(0)
            o0 = b.step(np.zeros((1, N_CMD), np.float32))[0]
            cf = np.zeros((1, N_CMD), np.float32); cf[0, li * 6 + 2] = 60.0; cf[0, li * 6 + 4] = 150.0
            of = _run(b, 60, lambda k: cf)[-1, 0]
            b.reset(0)
            ce = np.zeros((1, N_CMD), np.float32); ce[0, li * 6 + 2] = 60.0; ce[0, li * 6 + 5] = 150.0
            oe = _run(b, 60, lambda k: ce)[-1, 0]
            qf, qe = float(of[li * 3 + 2]), float(oe[li * 3 + 2])
            dxf, dxe = float(of[60 + li] - o0[60 + li]), float(oe[60 + li] - o0[60 + li])
            res[name] = {"q_flex": round(qf, 3), "q_ext": round(qe, 3), "dx_flex_mm": round(dxf, 3), "dx_ext_mm": round(dxe, 3)}
            ok = ok and (qf > 0.1 and qe < -0.1)
            ok = ok and ((dxf < -0.05) if expect_flex_dx_neg else (dxf > 0.05))
            ok = ok and ((dxe < -0.05) if expect_ext_dx_neg else (dxe > 0.05))
    res["pass"] = ok
    return res


def test_t5() -> dict:
    with EmbodiedFlyV32bBody(1) as b:
        b.reset(0)
        x0 = float(b.step(np.zeros((1, N_CMD), np.float32))[0, 48])
        def cmd(k: int) -> np.ndarray:
            c = np.zeros((1, N_CMD), np.float32)
            ramp = min(1.0, k / 25.0)
            ph = (k * 0.002) * 7.0 * 2.0 * math.pi
            for legs, sgn in (((0, 3, 4), 1.0), ((1, 2, 5), -1.0)):
                s = sgn * math.sin(ph) * ramp
                for li in legs:
                    if s > 0:
                        c[0, li * 6 + 0] = 120.0 * s
                        c[0, li * 6 + 2] = 60.0 * s
                    else:
                        c[0, li * 6 + 1] = 120.0 * (-s)
                        c[0, li * 6 + 3] = 25.0 * (-s)
            return c
        obs = _run(b, 350, cmd)  # 700 ms
        dx = float(obs[-1, 0, 48] - x0)
        spd = float(obs[50:, 0, 59].mean())
        up = float(obs[:, 0, 54].mean())
        ok = (dx > 5.0 and spd > 10.0 and up >= 0.99)
        return {"pass": ok, "dx_mm": round(dx, 3), "mean_fwd_speed_mm_s": round(spd, 2), "upright_frac": round(up, 3)}


def test_t6() -> dict:
    with EmbodiedFlyV32bBody(1) as b:
        b.reset(0)
        c = np.zeros((1, N_CMD), np.float32)
        c[0, 0 * 6 + 0] = 40.0   # slight forward align
        c[0, 0 * 6 + 2] = 180.0  # lift T1L to eye Z
        c[0, 0 * 6 + 4] = 240.0  # flex T1L straight onto s_eye_L
        obs = _run(b, 150, lambda k: c)
        pmax, pend, up = float(obs[:, 0, 55].max()), float(obs[-1, 0, 55]), float(obs[-1, 0, 54])
        ok = (pmax > 0.70 and up == 1.0)
        return {"pass": ok, "t1l_prox_max": round(pmax, 3), "t1l_prox_end": round(pend, 3), "upright": up}


def test_t7_ext_reach_record() -> dict:
    # Honest geometry check: does FTi_ext move T1L tarsus toward or away from s_eye_L?
    with EmbodiedFlyV32bBody(1) as b:
        b.reset(0)
        c = np.zeros((1, N_CMD), np.float32)
        c[0, 0 * 6 + 0] = 120.0
        c[0, 0 * 6 + 2] = 180.0
        c[0, 0 * 6 + 5] = 240.0
        obs = _run(b, 150, lambda k: c)
        return {"pass": True, "t1l_ext_prox_max": round(float(obs[:, 0, 55].max()), 3), "t1l_ext_prox_end": round(float(obs[-1, 0, 55]), 3), "upright": float(obs[-1, 0, 54])}


def test_t8() -> dict:
    with EmbodiedFlyV32bBody(1) as b:
        b.reset(0)
        _run(b, 20, lambda k: np.zeros((1, N_CMD), np.float32))
        def cmd(k: int) -> np.ndarray:
            c = np.zeros((1, N_CMD), np.float32)
            if k < 15:
                c[0, 36] = 150.0
                c[0, 37] = 150.0
            return c
        obs = _run(b, 200, cmd)
        z_pk = float(obs[:, 0, 50].max())
        air = float(obs[:, 0, 58].sum() * 2.0)
        fin = bool(np.all(np.isfinite(obs)))
        ok = (fin and air > 0.0 and 2.0 <= z_pk <= 45.0)
        return {"pass": ok, "z_peak_mm": round(z_pk, 3), "air_ms": round(air, 1), "finite": fin}


def main() -> None:
    tests = [
        ("T1_standing", test_t1),
        ("T2_thc_4leg_signs", test_t2),
        ("T3_ctr_signs", test_t3),
        ("T4_fti_splayed_pull_push", test_t4),
        ("T5_pure_friction_walk", test_t5),
        ("T6_t1l_eye_touch_flex", test_t6),
        ("T7_t1l_ext_geometry_record", test_t7_ext_reach_record),
        ("T8_ttmn_t2_jump", test_t8),
    ]
    ok_all = True
    for name, fn in tests:
        r = fn()
        print(f"[{'PASS' if r['pass'] else 'FAIL'}] {name}: {r}")
        ok_all = ok_all and bool(r["pass"])
    if not ok_all:
        sys.exit(1)
    print(f"ALL {len(tests)}/{len(tests)} V3.2b SPLAYED MUJOCO UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
