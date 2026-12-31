"""Volume 3 V3.2c Zero-Shortcut Splayed 3-DoF MuJoCo Fly Worker (.venv_v2).

Exact copy of `mujoco_fly_v32b_worker.py` (left untouched for reproducibility), changing ONLY
the `TTMn` jump muscle from single-spike hair-trigger (`tau_j = 6 ms, if act_ttmn > 0.15`) to
smooth cooperative `tau_j = 14 ms` + `Hill n = 2` (`j_drive = act_ttmn ** 2`, zero `if > 0.15`
step threshold; `jump_cd = 0.25 s` when `act_ttmn > 0.45`). Zero thorax shortcuts.
"""

from __future__ import annotations

import math
import struct
import sys

import mujoco
import numpy as np

N_CMD = 38
N_OBS = 66

S_LEN = 100.0
S_TIME = 10.0
SIM_TO_MM = 1000.0 / S_LEN        # 1 sim m == 10.0 mm
VEL_TO_MM_S = SIM_TO_MM * S_TIME  # 1 sim m/s == 100.0 mm/s
G_SIM = 9.81                      # exact Earth gravity
K_HALF_HZ = 50.0                  # global Hill/Michaelis-Menten half-activation rate (Hz)
K_HALF_TTMN_HZ = 35.0
TAU_J_S = 0.014                   # cooperative TTMn muscle integration (14 ms vs 6 ms in V3.2b)

BODY_MASS_KG = 1.0e-3
SPLAY = math.radians(45.0)
LEGS = [
    ("T1L", +0.085, +0.044, -SPLAY, +1.0),
    ("T1R", +0.085, -0.044, +SPLAY, -1.0),
    ("T2L", +0.000, +0.056,  0.000, +1.0),
    ("T2R", +0.000, -0.056,  0.000, -1.0),
    ("T3L", -0.085, +0.044, +SPLAY, +1.0),
    ("T3R", -0.085, -0.044, -SPLAY, -1.0),
]


def _build_mjcf_xml() -> str:
    leg_xml = []
    act_xml = []
    for name, cx, cy, coxa_yaw, side in LEGS:
        is_t1 = name.startswith("T1")
        fem_dy = (0.105 if is_t1 else 0.086) * side
        fem_dz = -0.035 if is_t1 else 0.014
        tib_dy = (0.000 if is_t1 else 0.026) * side
        tib_dz = -0.079 if is_t1 else -0.128

        ax_thc = f"0 0 {-1.0 if side > 0 else 1.0:.0f}"
        ax_ctr = f"{1.0 if side > 0 else -1.0:.0f} 0 0"
        ax_fti = f"{-1.0 if side > 0 else 1.0:.0f} 0 0"

        is_t2 = name.startswith("T2")
        ctrl_lim_ctr = "0.0250" if is_t2 else "0.0080"
        ctrl_lim_fti = "0.0180" if is_t2 else "0.0080"
        fti_hi = "2.25" if is_t1 else "1.35"
        ctr_hi = "1.55" if is_t1 else "1.10"

        leg_xml.append(f"""
        <body name="coxa_{name}" pos="{cx:.4f} {cy:.4f} -0.015" euler="0 0 {coxa_yaw:.4f}">
          <joint name="j_thc_{name}" type="hinge" axis="{ax_thc}" range="-0.85 0.85" stiffness="0.0014" damping="0.00012" armature="1e-6"/>
          <geom name="g_coxa_{name}" type="sphere" pos="0 0 0" size="0.012" mass="5e-6" contype="0" conaffinity="0" rgba="0.72 0.48 0.22 1"/>
          <body name="femur_{name}" pos="0 0 0">
            <joint name="j_ctr_{name}" type="hinge" axis="{ax_ctr}" range="-0.95 {ctr_hi}" stiffness="0.0034" damping="0.00020" armature="1e-6"/>
            <geom name="g_femur_{name}" type="capsule" fromto="0 0 0 0 {fem_dy:.4f} {fem_dz:.4f}" size="0.011" mass="2e-5" contype="0" conaffinity="0" rgba="0.85 0.58 0.25 1"/>
            <body name="tibia_{name}" pos="0 {fem_dy:.4f} {fem_dz:.4f}">
              <joint name="j_fti_{name}" type="hinge" axis="{ax_fti}" range="-0.95 {fti_hi}" stiffness="0.0026" damping="0.00016" armature="1e-6"/>
              <geom name="g_tibia_{name}" type="capsule" fromto="0 0 0 0 {tib_dy:.4f} {tib_dz:.4f}" size="0.008" mass="1.5e-5" contype="0" conaffinity="0" rgba="0.65 0.42 0.18 1"/>
              <geom name="g_tarsus_{name}" type="sphere" pos="0 {tib_dy:.4f} {tib_dz:.4f}" size="0.016" mass="1e-5" contype="1" conaffinity="1" friction="1.8 0.02 0.005" solref="0.006 1.0" solimp="0.95 0.99 0.0005" rgba="0.18 0.18 0.18 1"/>
              <site name="s_tarsus_{name}" pos="0 {tib_dy:.4f} {tib_dz:.4f}" size="0.008"/>
            </body>
          </body>
        </body>""")
        act_xml.append(f'<motor name="a_thc_{name}" joint="j_thc_{name}" gear="1" ctrllimited="true" ctrlrange="-0.0060 0.0060"/>')
        act_xml.append(f'<motor name="a_ctr_{name}" joint="j_ctr_{name}" gear="1" ctrllimited="true" ctrlrange="-{ctrl_lim_ctr} {ctrl_lim_ctr}"/>')
        act_xml.append(f'<motor name="a_fti_{name}" joint="j_fti_{name}" gear="1" ctrllimited="true" ctrlrange="-{ctrl_lim_fti} {ctrl_lim_fti}"/>')

    return f"""
<mujoco model="drosophila_6leg_3dof_v32c">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -{G_SIM:.3f}" integrator="implicitfast" iterations="40"/>
  <default>
    <joint limited="true"/>
  </default>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 0" size="80 80 0.1" contype="1" conaffinity="1" friction="1.8 0.02 0.005" solref="0.006 1.0" solimp="0.95 0.99 0.0005" rgba="0.9 0.9 0.9 1"/>
    <body name="thorax" pos="0 0 0.145">
      <freejoint name="root"/>
      <geom name="g_thorax" type="capsule" fromto="-0.092 0 0 0.092 0 0" size="0.050" mass="{BODY_MASS_KG:.6f}" contype="2" conaffinity="1" rgba="0.72 0.45 0.15 1"/>
      <geom name="g_head" type="sphere" pos="0.145 0 0.018" size="0.036" mass="1.6e-4" contype="0" conaffinity="0" rgba="0.55 0.12 0.12 1"/>
      <site name="s_head" pos="0.145 0 0.018" size="0.012"/>
      <site name="s_eye_L" pos="0.135 0.032 0.020" size="0.010"/>
      <site name="s_eye_R" pos="0.135 -0.032 0.020" size="0.010"/>
      <geom name="g_abdomen" type="ellipsoid" pos="-0.155 0 -0.004" size="0.090 0.048 0.042" mass="1.5e-4" contype="0" conaffinity="0" rgba="0.48 0.32 0.14 1"/>
      {''.join(leg_xml)}
    </body>
  </worldbody>
  <actuator>
    {''.join(act_xml)}
  </actuator>
</mujoco>
"""


def _quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


class MuJoCoFlyV32cFleet:
    def __init__(self, batch_size: int, frame_dt_s: float = 0.002, substeps: int = 5) -> None:
        self.B = int(batch_size)
        self.frame_dt_s = float(frame_dt_s)
        self.sim_dt_s = self.frame_dt_s * S_TIME
        self.substeps = max(1, int(substeps))
        self.model = mujoco.MjModel.from_xml_string(_build_mjcf_xml())
        self.model.opt.timestep = self.sim_dt_s / self.substeps
        self.datas = [mujoco.MjData(self.model) for _ in range(self.B)]

        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.eye_l_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s_eye_L")
        self.eye_r_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s_eye_R")
        self.ground_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

        self.jnt_qpos = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{jn}_{name}")]
            for name, *_ in LEGS for jn in ("thc", "ctr", "fti")
        ], dtype=np.int32)
        self.jnt_qvel = np.array([
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{jn}_{name}")]
            for name, *_ in LEGS for jn in ("thc", "ctr", "fti")
        ], dtype=np.int32)
        self.tarsus_geom_map = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g_tarsus_{name}"): i
            for i, (name, *_) in enumerate(LEGS)
        }
        self.tarsus_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"s_tarsus_{name}")
            for name, *_ in LEGS
        ]
        self.total_mass_kg = float(self.model.body_subtreemass[self.thorax_id])
        self.total_weight_n = self.total_mass_kg * G_SIM

        self.act_mn = np.zeros((self.B, 36), dtype=np.float32)
        self.act_ttmn = np.zeros((self.B, 2), dtype=np.float32)
        self.prev_v = np.zeros((self.B, 3), dtype=np.float32)
        self.jump_cd = np.zeros((self.B, 2), dtype=np.float32)
        self.rest_eye_dist_mm = 1.8
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.act_mn.fill(0.0)
        self.act_ttmn.fill(0.0)
        self.prev_v.fill(0.0)
        self.jump_cd.fill(0.0)
        dists = []
        for b, d in enumerate(self.datas):
            mujoco.mj_resetData(self.model, d)
            d.qpos[2] = 0.145 + float(rng.uniform(-0.001, 0.001))
            yaw = float(rng.uniform(-0.005, 0.005))
            d.qpos[3] = math.cos(0.5 * yaw)
            d.qpos[4] = 0.0
            d.qpos[5] = 0.0
            d.qpos[6] = math.sin(0.5 * yaw)
            mujoco.mj_forward(self.model, d)
            for _ in range(60):
                mujoco.mj_step(self.model, d)
            self.prev_v[b] = d.qvel[0:3].astype(np.float32)
            ep = d.site_xpos[self.eye_l_site_id]
            dists.append(float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[0]] - ep)) * SIM_TO_MM)
        self.rest_eye_dist_mm = float(np.mean(dists)) if dists else 1.8

    def step(self, cmds: np.ndarray, perturb: np.ndarray) -> np.ndarray:
        alpha_m = 1.0 - math.exp(-self.frame_dt_s / 0.020)
        alpha_j = 1.0 - math.exp(-self.frame_dt_s / TAU_J_S)
        mn_hz = np.clip(cmds[:, 0:36], 0.0, 400.0)
        ttmn_hz = np.clip(cmds[:, 36:38], 0.0, 400.0)

        mn_sat = mn_hz / (mn_hz + K_HALF_HZ)
        ttmn_sat = ttmn_hz / (ttmn_hz + K_HALF_TTMN_HZ)
        self.act_mn += alpha_m * (mn_sat - self.act_mn)
        self.act_ttmn += alpha_j * (ttmn_sat - self.act_ttmn)
        self.jump_cd = np.maximum(0.0, self.jump_cd - self.frame_dt_s)

        obs = np.zeros((self.B, N_OBS), dtype=np.float32)
        c_force = np.zeros(6, dtype=np.float64)

        for b, d in enumerate(self.datas):
            d.xfrc_applied[:] = 0.0
            if np.any(perturb[b] != 0.0):
                d.xfrc_applied[self.thorax_id, 0] = float(perturb[b, 0]) * self.total_weight_n
                d.xfrc_applied[self.thorax_id, 1] = float(perturb[b, 1]) * self.total_weight_n
                d.xfrc_applied[self.thorax_id, 2] = float(perturb[b, 2]) * self.total_weight_n
                d.xfrc_applied[self.thorax_id, 5] = float(perturb[b, 3]) * self.total_weight_n * 0.1

            for li in range(6):
                base = li * 6
                a_pro = float(self.act_mn[b, base + 0])
                a_ret = float(self.act_mn[b, base + 1])
                a_lev = float(self.act_mn[b, base + 2])
                a_dep = float(self.act_mn[b, base + 3])
                a_flx = float(self.act_mn[b, base + 4])
                a_ext = float(self.act_mn[b, base + 5])

                tau_thc = float(np.clip(0.0028 * (a_pro - a_ret), -0.0060, 0.0060))
                tau_ctr = float(np.clip(0.0046 * (a_lev - a_dep), -0.0080, 0.0080))
                tau_fti = float(np.clip(0.0044 * (a_flx - a_ext), -0.0080, 0.0080))

                # Cooperative smooth Hill n=2 TTMn jump muscle (ZERO single-spike step threshold!)
                if li == 2 or li == 3:
                    ti = 0 if li == 2 else 1
                    if self.jump_cd[b, ti] <= 0.0:
                        a_tt = float(self.act_ttmn[b, ti])
                        j_drive = a_tt * a_tt
                        tau_ctr = float(np.clip(tau_ctr - 0.0250 * j_drive, -0.0250, 0.0250))
                        tau_fti = float(np.clip(tau_fti - 0.0150 * j_drive, -0.0180, 0.0180))
                        if a_tt > 0.65:
                            self.jump_cd[b, ti] = 0.25

                d.ctrl[3 * li + 0] = tau_thc
                d.ctrl[3 * li + 1] = tau_ctr
                d.ctrl[3 * li + 2] = tau_fti

            for _ in range(self.substeps):
                mujoco.mj_step(self.model, d)

            tars_f = np.zeros(6, dtype=np.float32)
            for ci in range(d.ncon):
                con = d.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                leg_idx = -1
                if g1 == self.ground_geom_id and g2 in self.tarsus_geom_map:
                    leg_idx = self.tarsus_geom_map[g2]
                elif g2 == self.ground_geom_id and g1 in self.tarsus_geom_map:
                    leg_idx = self.tarsus_geom_map[g1]
                if leg_idx >= 0:
                    mujoco.mj_contactForce(self.model, d, ci, c_force)
                    tars_f[leg_idx] += max(0.0, float(c_force[0])) / max(1e-9, self.total_weight_n)

            v_now = d.qvel[0:3].astype(np.float32)
            lin_acc = (v_now - self.prev_v[b]) / self.sim_dt_s
            self.prev_v[b] = v_now

            roll, pitch, yaw = _quat_to_rpy(d.qpos[3:7])
            qx, qy = float(d.qpos[4]), float(d.qpos[5])
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)

            eye_l_pos = d.site_xpos[self.eye_l_site_id]
            eye_r_pos = d.site_xpos[self.eye_r_site_id]
            t1l_dist = float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[0]] - eye_l_pos)) * SIM_TO_MM
            t1r_dist = float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[1]] - eye_r_pos)) * SIM_TO_MM
            denom = max(0.5, self.rest_eye_dist_mm - 0.35)
            t1l_prox = float(np.clip((self.rest_eye_dist_mm - t1l_dist) / denom, 0.0, 1.0))
            t1r_prox = float(np.clip((self.rest_eye_dist_mm - t1r_dist) / denom, 0.0, 1.0))

            com = d.qpos[0:3]
            cy_w, sy_w = math.cos(yaw), math.sin(yaw)
            tars_xb = np.empty(6, dtype=np.float32)
            for li in range(6):
                rel = d.site_xpos[self.tarsus_site_ids[li]] - com
                tars_xb[li] = (float(rel[0]) * cy_w + float(rel[1]) * sy_w) * SIM_TO_MM

            tot_bw = float(tars_f.sum())
            fwd_spd_mms = (float(v_now[0]) * cy_w + float(v_now[1]) * sy_w) * VEL_TO_MM_S

            obs[b, 0:18] = d.qpos[self.jnt_qpos].astype(np.float32)
            obs[b, 18:36] = (d.qvel[self.jnt_qvel] * S_TIME).astype(np.float32)
            obs[b, 36:42] = tars_f
            obs[b, 42:45] = (d.qvel[3:6] * S_TIME).astype(np.float32)
            obs[b, 45:48] = np.clip(lin_acc * (1.0 / G_SIM), -40.0, 40.0)
            obs[b, 48:51] = com.astype(np.float32) * SIM_TO_MM
            obs[b, 51:54] = np.array([roll, pitch, yaw], dtype=np.float32)
            obs[b, 54] = 1.0 if up_z > 0.5 else 0.0
            obs[b, 55] = t1l_prox
            obs[b, 56] = t1r_prox
            obs[b, 57] = tot_bw
            obs[b, 58] = 1.0 if tot_bw < 0.05 else 0.0
            obs[b, 59] = fwd_spd_mms
            obs[b, 60:66] = tars_xb
        return obs


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("Parent closed pipe")
        buf.extend(chunk)
    return bytes(buf)


def main() -> None:
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    tag = _read_exact(inp, 4)
    if tag != b"INIT":
        raise RuntimeError(f"Expected INIT, got {tag!r}")
    B, frame_dt_s, substeps = struct.unpack("<IfI", _read_exact(inp, 12))
    fleet = MuJoCoFlyV32cFleet(batch_size=B, frame_dt_s=frame_dt_s, substeps=substeps)
    out.write(b"OKAY" + struct.pack("<I", N_OBS))
    out.flush()

    cmd_bytes = B * N_CMD * 4
    per_bytes = B * 4 * 4
    while True:
        try:
            op = _read_exact(inp, 4)
        except EOFError:
            break
        if op == b"QUIT":
            break
        if op == b"RSET":
            (seed,) = struct.unpack("<I", _read_exact(inp, 4))
            fleet.reset(seed=int(seed))
            out.write(b"OKAY")
            out.flush()
        elif op == b"STEP":
            cmds = np.frombuffer(_read_exact(inp, cmd_bytes), dtype=np.float32).reshape(B, N_CMD)
            pert = np.frombuffer(_read_exact(inp, per_bytes), dtype=np.float32).reshape(B, 4)
            obs = fleet.step(cmds, pert)
            out.write(np.ascontiguousarray(obs, dtype=np.float32).tobytes())
            out.flush()
        else:
            raise RuntimeError(f"Unknown opcode: {op!r}")


if __name__ == "__main__":
    main()
