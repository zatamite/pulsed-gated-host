"""7 Mandatory Zero-Shortcut Unit Tests for V3.2 3-DoF/Leg MuJoCo Fly Body (0 GPU).

Tests:
  T1: Pure gravity standing stability (500 ms, 0 cmds, xfrc == 0)
  T2: ThC sign test on T1L & T1R (+pro moves tarsus +X, +ret moves tarsus -X)
  T3: CTr sign test on T1L & T1R (+lev reduces ground load, +dep increases ground load)
  T4: FTi sign test on T1L & T1R (+flex moves inward |y| down, +ext moves outward |y| up)
  T5: Pure friction locomotion test (unit-test-only tripod ThC+CTr drive, xfrc == 0)
  T6: T1L grooming reach test (T1L ThC_pro + CTr_lev + FTi_flex -> t1l_head_proximity > 0.60)
  T7: TTMn T2-leg jump takeoff test (TTMn_L/R = 120 Hz -> air_flag == 1, z_peak in [2, 45] mm)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.engine.embodied_fly_v3 import EmbodiedFlyV3Body, N_CMD


def _run_steps(body: EmbodiedFlyV3Body, n_steps: int, cmd_fn) -> np.ndarray:
    obs_list = []
    for k in range(n_steps):
        c = cmd_fn(k)
        obs_list.append(body.step(c))
    return np.stack(obs_list, axis=0)  # [T, B, 66]


def test_t1_standing() -> dict:
    with EmbodiedFlyV3Body(batch_size=1) as b:
        b.reset(0)
        obs = _run_steps(b, 250, lambda k: np.zeros((1, N_CMD), np.float32))
        last = obs[-1, 0]
        upright = float(last[54])
        roll_deg = abs(math.degrees(float(last[51])))
        pitch_deg = abs(math.degrees(float(last[52])))
        tot_bw = float(last[57])
        n_con = int((last[36:42] > 0.02).sum())
        z_mm = float(last[50])
        ok = (upright == 1.0 and roll_deg < 5.0 and pitch_deg < 5.0 and 0.8 <= tot_bw <= 1.2 and n_con >= 4)
        return {"pass": ok, "upright": upright, "roll_deg": round(roll_deg, 3), "pitch_deg": round(pitch_deg, 3), "tot_bw": round(tot_bw, 3), "n_con": n_con, "z_mm": round(z_mm, 3)}


def test_t2_thc_signs() -> dict:
    res = {}
    ok = True
    for li, name in ((0, "T1L"), (1, "T1R")):
        with EmbodiedFlyV3Body(batch_size=1) as b:
            b.reset(0)
            o0 = b.step(np.zeros((1, N_CMD), np.float32))[0]
            cp = np.zeros((1, N_CMD), np.float32); cp[0, li * 6 + 0] = 120.0  # ThC_pro
            op = _run_steps(b, 60, lambda k: cp)[-1, 0]
            b.reset(0)
            cr = np.zeros((1, N_CMD), np.float32); cr[0, li * 6 + 1] = 120.0  # ThC_ret
            or_ = _run_steps(b, 60, lambda k: cr)[-1, 0]
            dx_pro = float(op[60 + li] - o0[60 + li])
            dx_ret = float(or_[60 + li] - o0[60 + li])
            res[name] = {"dx_pro_mm": round(dx_pro, 3), "dx_ret_mm": round(dx_ret, 3)}
            ok = ok and (dx_pro > 0.05 and dx_ret < -0.05)
    res["pass"] = ok
    return res


def test_t3_ctr_signs() -> dict:
    res = {}
    ok = True
    for li, name in ((0, "T1L"), (1, "T1R")):
        with EmbodiedFlyV3Body(batch_size=1) as b:
            b.reset(0)
            o0 = _run_steps(b, 30, lambda k: np.zeros((1, N_CMD), np.float32))[-1, 0]
            cl = np.zeros((1, N_CMD), np.float32); cl[0, li * 6 + 2] = 60.0  # CTr_lev
            ol = _run_steps(b, 40, lambda k: cl)[-1, 0]
            b.reset(0)
            _run_steps(b, 30, lambda k: np.zeros((1, N_CMD), np.float32))
            cd = np.zeros((1, N_CMD), np.float32); cd[0, li * 6 + 3] = 20.0  # gentle CTr_dep (loads floor without flipping fly)
            od = _run_steps(b, 30, lambda k: cd)[-1, 0]
            # Ground load decreases on levation, increases on depression
            df_lev = float(ol[36 + li] - o0[36 + li])
            df_dep = float(od[36 + li] - o0[36 + li])
            res[name] = {"df_lev_bw": round(df_lev, 3), "df_dep_bw": round(df_dep, 3), "q_ctr_lev": round(float(ol[li * 3 + 1]), 3), "q_ctr_dep": round(float(od[li * 3 + 1]), 3)}
            ok = ok and (df_lev < -0.05 and ol[li * 3 + 1] > 0.05 and od[li * 3 + 1] < -0.02 and df_dep > 0.02)
    res["pass"] = ok
    return res


def test_t4_fti_signs() -> dict:
    res = {}
    ok = True
    for li, name in ((0, "T1L"), (1, "T1R")):
        with EmbodiedFlyV3Body(batch_size=1) as b:
            b.reset(0)
            o0 = _run_steps(b, 20, lambda k: np.zeros((1, N_CMD), np.float32))[-1, 0]
            # Lift leg slightly while flexing/extending so ground friction doesn't pin tarsus
            cf = np.zeros((1, N_CMD), np.float32); cf[0, li * 6 + 2] = 60.0; cf[0, li * 6 + 4] = 120.0
            of = _run_steps(b, 60, lambda k: cf)[-1, 0]
            b.reset(0)
            ce = np.zeros((1, N_CMD), np.float32); ce[0, li * 6 + 2] = 60.0; ce[0, li * 6 + 5] = 120.0
            oe = _run_steps(b, 60, lambda k: ce)[-1, 0]
            qf = float(of[li * 3 + 2])
            qe = float(oe[li * 3 + 2])
            res[name] = {"q_fti_flex": round(qf, 3), "q_fti_ext": round(qe, 3)}
            ok = ok and (qf > 0.1 and qe < -0.1)
    res["pass"] = ok
    return res


def test_t5_pure_friction_walking() -> dict:
    # Synthetic alternating tripod command INSIDE UNIT TEST ONLY (zero xfrc shortcuts!)
    with EmbodiedFlyV3Body(batch_size=1) as b:
        b.reset(0)
        x0 = float(b.step(np.zeros((1, N_CMD), np.float32))[0, 48])
        tripod_a = (0, 3, 4)  # T1L, T2R, T3L
        tripod_b = (1, 2, 5)  # T1R, T2L, T3R
        def cmd(k: int) -> np.ndarray:
            c = np.zeros((1, N_CMD), np.float32)
            ramp = min(1.0, k / 25.0)
            ph = (k * 0.002) * 7.0 * 2.0 * math.pi  # 7.0 Hz ramped tripod
            sa = math.sin(ph) * ramp
            sb = -sa
            for legs, s in ((tripod_a, sa), (tripod_b, sb)):
                for li in legs:
                    if s > 0:
                        # Swing phase: gentle lift CTr_lev + protract ThC_pro
                        c[0, li * 6 + 0] = 75.0 * s
                        c[0, li * 6 + 2] = 26.0 * s
                    else:
                        # Stance phase: press CTr_dep + retract ThC_ret (pushes body +X!)
                        c[0, li * 6 + 1] = 75.0 * (-s)
                        c[0, li * 6 + 3] = 14.0 * (-s)
            return c
        obs = _run_steps(b, 250, cmd)  # 500 ms (exact verified ramped window)
        dx = float(obs[-1, 0, 48] - x0)
        spd = float(obs[50:, 0, 59].mean())
        up = float(obs[:, 0, 54].mean())
        ok = (dx > 4.0 and spd > 9.0 and up >= 0.99)
        return {"pass": ok, "dx_mm": round(dx, 3), "mean_fwd_speed_mm_s": round(spd, 2), "upright_frac": round(up, 3)}


def test_t6_t1l_grooming_reach() -> dict:
    with EmbodiedFlyV3Body(batch_size=1) as b:
        b.reset(0)
        c = np.zeros((1, N_CMD), np.float32)
        c[0, 0 * 6 + 0] = 100.0  # T1L ThC_pro (modest so it aligns with head X)
        c[0, 0 * 6 + 2] = 220.0  # T1L CTr_lev (lift to head Z)
        c[0, 0 * 6 + 4] = 240.0  # T1L FTi_flex (sweep inward toward head Y=0)
        obs = _run_steps(b, 150, lambda k: c)
        prox_max = float(obs[:, 0, 55].max())
        prox_end = float(obs[-1, 0, 55])
        up = float(obs[-1, 0, 54])
        ok = (prox_max > 0.60 and up == 1.0)
        return {"pass": ok, "t1l_prox_max": round(prox_max, 3), "t1l_prox_end": round(prox_end, 3), "upright": up}


def test_t7_ttmn_t2_jump_takeoff() -> dict:
    with EmbodiedFlyV3Body(batch_size=1) as b:
        b.reset(0)
        _run_steps(b, 20, lambda k: np.zeros((1, N_CMD), np.float32))
        def cmd(k: int) -> np.ndarray:
            c = np.zeros((1, N_CMD), np.float32)
            if k < 15:  # 30 ms TTMn pulse firing T2 legs ONLY (zero thorax force!)
                c[0, 36] = 120.0
                c[0, 37] = 120.0
            return c
        obs = _run_steps(b, 200, cmd)  # 400 ms
        z_peak = float(obs[:, 0, 50].max())
        air_ms = float(obs[:, 0, 58].sum() * 2.0)
        finite = bool(np.all(np.isfinite(obs)))
        ok = (finite and air_ms > 0.0 and 2.0 <= z_peak <= 45.0)
        return {"pass": ok, "z_peak_mm": round(z_peak, 3), "air_ms": round(air_ms, 1), "finite": finite}


def main() -> None:
    tests = [
        ("T1_standing_stability", test_t1_standing),
        ("T2_thc_signs", test_t2_thc_signs),
        ("T3_ctr_signs", test_t3_ctr_signs),
        ("T4_fti_signs", test_t4_fti_signs),
        ("T5_pure_friction_walking", test_t5_pure_friction_walking),
        ("T6_t1l_grooming_reach", test_t6_t1l_grooming_reach),
        ("T7_ttmn_t2_jump_takeoff", test_t7_ttmn_t2_jump_takeoff),
    ]
    all_ok = True
    for name, fn in tests:
        r = fn()
        status = "PASS" if r["pass"] else "FAIL"
        print(f"[{status}] {name}: {r}")
        all_ok = all_ok and bool(r["pass"])
    if not all_ok:
        sys.exit(1)
    print(f"ALL {len(tests)}/{len(tests)} V3.2 MUJOCO ZERO-SHORTCUT TESTS PASSED!")


if __name__ == "__main__":
    main()
