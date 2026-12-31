"""Volume 3 V3.2 Zero-Shortcut 6-Leg, 3-DoF/Leg Articulated MuJoCo Fly Worker (.venv_v2).

Runs inside isolated `.venv_v2` (MuJoCo 4.2.0) over binary stdin/stdout struct pipe.

STRICT ZERO-SHORTCUT GUARANTEES:
  - ZERO passive thorax righting spring (V2.3's 0.18 N*m/rad spring REMOVED).
  - ZERO thorax forward-thrust or yaw-torque shortcuts (removed).
  - ZERO magic thorax jump impulse (`TTMn_L/R` directly fire the `T2L`/`T2R` CTr & FTi jump legs!).
  - ZERO `groom_hz` flag hack (`T1L` ThC/CTr/FTi MNs directly drive the `T1L` leg!).
  - `d.xfrc_applied[thorax_id]` is STRICTLY ZERO except explicit external `perturb` inputs.
  - ZERO hand-coded CPG oscillators or walking gait timers.

Exact unified joint sign convention on BOTH Left (+Y) and Right (-Y) legs:
  - j_thc_{leg} (Thorax-Coxa, vertical Z):
      Left  axis (0,  0, -1), Right axis (0,  0,  1)
      -> +angle / +torque ALWAYS protracts leg forward (+X)
      -> -angle / -torque ALWAYS retracts leg backward (-X, propelling body +X during stance)
  - j_ctr_{leg} (Coxa-Trochanter, horizontal X):
      Left  axis (1,  0,  0), Right axis (-1, 0,  0)
      -> +angle / +torque ALWAYS levates leg up (+Z, lifts foot off ground)
      -> -angle / -torque ALWAYS depresses leg down (-Z, loads ground / T2 jump push)
  - j_fti_{leg} (Femur-Tibia, horizontal X):
      Left  axis (-1, 0,  0), Right axis (1,  0,  0)
      -> +angle / +torque ALWAYS flexes tibia inward toward body/head (|y| decreases)
      -> -angle / -torque ALWAYS extends tibia outward/downward (|y| increases)

Command layout (N_CMD = 38 float32/fly):
  0..35 : 6 legs (T1L,T1R,T2L,T2R,T3L,T3R) x 6 disjoint MN pools:
          [ThC_pro, ThC_ret, CTr_lev, CTr_dep, FTi_flex, FTi_ext] (Hz)
  36    : TTMn_L (Hz) -> directly drives T2L CTr depression + FTi extension jump stroke
  37    : TTMn_R (Hz) -> directly drives T2R CTr depression + FTi extension jump stroke

Observation layout (N_OBS = 66 float32/fly):
  0..17  : joint pos (rad) [T1L(ThC,CTr,FTi), T1R(...), ..., T3R(...)]
  18..35 : joint vel (rad/s) same order
  36..41 : tarsal normal force (BW) [T1L..T3R]
  42..44 : body angvel (rad/s) [roll, pitch, yaw]
  45..47 : body linacc (g) [ax, ay, az]
  48..50 : body CoM (mm) [x, y, z]
  51..53 : body RPY (rad) [roll, pitch, yaw]
  54     : upright_flag (1.0 if up_z > 0.5 else 0.0)
  55..56 : t1l_head_proximity, t1r_head_proximity [0..1]
  57     : total_ground_bw
  58     : air_flag (1.0 if total_ground_bw < 0.05 else 0.0)
  59     : forward_speed_mm_s
  60..65 : tarsal x in body frame (mm) [T1L..T3R]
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
S_TIME = 10.0               # t_sim = 10 * t_real -> exact Earth gravity g_sim = 9.81 m/s^2!
SIM_TO_MM = 1000.0 / S_LEN  # 1 sim meter == 10.0 physical mm
VEL_TO_MM_S = SIM_TO_MM * S_TIME  # 1 sim m/s == 100.0 physical mm/s
G_SIM = 9.81                # Exact Earth gravity (rock-solid MuJoCo contact conditioning)

BODY_MASS_KG = 1.0e-3
LEGS = [
    ("T1L", +0.080, +0.048, +0.50, +1.0),
    ("T1R", +0.080, -0.048, -0.50, -1.0),
    ("T2L", +0.000, +0.056, +0.00, +1.0),
    ("T2R", +0.000, -0.056, +0.00, -1.0),
    ("T3L", -0.080, +0.048, -0.50, +1.0),
    ("T3R", -0.080, -0.048, +0.50, -1.0),
]


def _build_mjcf_xml() -> str:
    leg_xml = []
    act_xml = []
    for name, cx, cy, splay, side in LEGS:
        fem_dx = 0.040 * math.sin(splay)
        fem_dy = 0.075 * side
        fem_dz = 0.015
        tib_dx = 0.025 * math.sin(splay)
        tib_dy = 0.030 * side
        tib_dz = -0.128

        # Exact side-matched axes so +angle/+torque has identical anatomical meaning L and R
        ax_thc = f"0 0 {-1.0 if side > 0 else 1.0:.0f}"
        ax_ctr = f"{1.0 if side > 0 else -1.0:.0f} 0 0"
        ax_fti = f"{-1.0 if side > 0 else 1.0:.0f} 0 0"

        is_t2 = name.startswith("T2")
        ctrl_lim_ctr = "0.0250" if is_t2 else "0.0080"
        ctrl_lim_fti = "0.0180" if is_t2 else "0.0080"
        # Larger flexion range on T1 so grooming sweep cleanly reaches the head
        fti_hi = "1.85" if name.startswith("T1") else "1.30"
        ctr_hi = "1.45" if name.startswith("T1") else "1.10"

        leg_xml.append(f"""
        <body name="coxa_{name}" pos="{cx:.4f} {cy:.4f} -0.015">
          <joint name="j_thc_{name}" type="hinge" axis="{ax_thc}" range="-0.85 0.85" stiffness="0.0012" damping="0.00010" armature="1e-6"/>
          <geom name="g_coxa_{name}" type="sphere" pos="0 0 0" size="0.012" mass="5e-6" contype="0" conaffinity="0" rgba="0.72 0.48 0.22 1"/>
          <body name="femur_{name}" pos="0 0 0">
            <joint name="j_ctr_{name}" type="hinge" axis="{ax_ctr}" range="-0.95 {ctr_hi}" stiffness="0.0032" damping="0.00018" armature="1e-6"/>
            <geom name="g_femur_{name}" type="capsule" fromto="0 0 0 {fem_dx:.4f} {fem_dy:.4f} {fem_dz:.4f}" size="0.011" mass="2e-5" contype="0" conaffinity="0" rgba="0.85 0.58 0.25 1"/>
            <body name="tibia_{name}" pos="{fem_dx:.4f} {fem_dy:.4f} {fem_dz:.4f}">
              <joint name="j_fti_{name}" type="hinge" axis="{ax_fti}" range="-0.95 {fti_hi}" stiffness="0.0024" damping="0.00014" armature="1e-6"/>
              <geom name="g_tibia_{name}" type="capsule" fromto="0 0 0 {tib_dx:.4f} {tib_dy:.4f} {tib_dz:.4f}" size="0.008" mass="1.5e-5" contype="0" conaffinity="0" rgba="0.65 0.42 0.18 1"/>
              <geom name="g_tarsus_{name}" type="sphere" pos="{tib_dx:.4f} {tib_dy:.4f} {tib_dz:.4f}" size="0.016" mass="1e-5" contype="1" conaffinity="1" friction="1.8 0.02 0.005" solref="0.006 1.0" solimp="0.95 0.99 0.0005" rgba="0.18 0.18 0.18 1"/>
              <site name="s_tarsus_{name}" pos="{tib_dx:.4f} {tib_dy:.4f} {tib_dz:.4f}" size="0.008"/>
            </body>
          </body>
        </body>""")
        act_xml.append(f'<motor name="a_thc_{name}" joint="j_thc_{name}" gear="1" ctrllimited="true" ctrlrange="-0.0060 0.0060"/>')
        act_xml.append(f'<motor name="a_ctr_{name}" joint="j_ctr_{name}" gear="1" ctrllimited="true" ctrlrange="-{ctrl_lim_ctr} {ctrl_lim_ctr}"/>')
        act_xml.append(f'<motor name="a_fti_{name}" joint="j_fti_{name}" gear="1" ctrllimited="true" ctrlrange="-{ctrl_lim_fti} {ctrl_lim_fti}"/>')

    return f"""
<mujoco model="drosophila_6leg_3dof_v32">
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


class MuJoCoFlyV3Fleet:
    def __init__(self, batch_size: int, frame_dt_s: float = 0.002, substeps: int = 5) -> None:
        self.B = int(batch_size)
        self.frame_dt_s = float(frame_dt_s)
        self.sim_dt_s = self.frame_dt_s * S_TIME
        self.substeps = max(1, int(substeps))
        self.model = mujoco.MjModel.from_xml_string(_build_mjcf_xml())
        self.model.opt.timestep = self.sim_dt_s / self.substeps
        self.datas = [mujoco.MjData(self.model) for _ in range(self.B)]

        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.head_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s_head")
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

        # Passive biomechanical muscle low-pass filters (ZERO oscillators!)
        self.act_mn = np.zeros((self.B, 36), dtype=np.float32)
        self.act_ttmn = np.zeros((self.B, 2), dtype=np.float32)
        self.prev_v = np.zeros((self.B, 3), dtype=np.float32)
        self.jump_cd = np.zeros((self.B, 2), dtype=np.float32)
        self.rest_t1_dist_mm = 2.0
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
            # Settle 60 substeps under pure gravity (zero xfrc shortcuts)
            for _ in range(60):
                mujoco.mj_step(self.model, d)
            self.prev_v[b] = d.qvel[0:3].astype(np.float32)
            hp = d.site_xpos[self.head_site_id]
            dists.append(float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[0]] - hp)) * SIM_TO_MM)
        self.rest_t1_dist_mm = float(np.mean(dists)) if dists else 2.0

    def step(self, cmds: np.ndarray, perturb: np.ndarray) -> np.ndarray:
        alpha_m = 1.0 - math.exp(-self.frame_dt_s / 0.020)
        alpha_j = 1.0 - math.exp(-self.frame_dt_s / 0.006)
        mn_hz = np.clip(cmds[:, 0:36], 0.0, 400.0)
        ttmn_hz = np.clip(cmds[:, 36:38], 0.0, 400.0)

        self.act_mn += alpha_m * ((mn_hz / 60.0) - self.act_mn)
        self.act_ttmn += alpha_j * ((ttmn_hz / 40.0) - self.act_ttmn)
        self.jump_cd = np.maximum(0.0, self.jump_cd - self.frame_dt_s)

        obs = np.zeros((self.B, N_OBS), dtype=np.float32)
        c_force = np.zeros(6, dtype=np.float64)

        for b, d in enumerate(self.datas):
            # ZERO passive righting spring, ZERO fwd_thrust, ZERO yaw_torque, ZERO thorax jump impulse!
            # xfrc_applied is STRICTLY zero except explicit external perturbation input.
            d.xfrc_applied[:] = 0.0
            if np.any(perturb[b] != 0.0):
                d.xfrc_applied[self.thorax_id, 0] = float(perturb[b, 0]) * self.total_weight_n
                d.xfrc_applied[self.thorax_id, 1] = float(perturb[b, 1]) * self.total_weight_n
                d.xfrc_applied[self.thorax_id, 2] = float(perturb[b, 2]) * self.total_weight_n
                d.xfrc_applied[self.thorax_id, 5] = float(perturb[b, 3]) * self.total_weight_n * 0.1

            # 3-DoF joint torques strictly from the 36 disjoint leg MN pools
            for li in range(6):
                base = li * 6
                a_pro = float(self.act_mn[b, base + 0])
                a_ret = float(self.act_mn[b, base + 1])
                a_lev = float(self.act_mn[b, base + 2])
                a_dep = float(self.act_mn[b, base + 3])
                a_flx = float(self.act_mn[b, base + 4])
                a_ext = float(self.act_mn[b, base + 5])

                tau_thc = float(np.clip(0.0014 * (a_pro - a_ret), -0.0060, 0.0060))
                tau_ctr = float(np.clip(0.0024 * (a_lev - a_dep), -0.0080, 0.0080))
                tau_fti = float(np.clip(0.0022 * (a_flx - a_ext), -0.0080, 0.0080))

                # TTMn_L/R directly fires the T2L (li=2) / T2R (li=3) jump legs against the ground!
                if li == 2 or li == 3:
                    ti = 0 if li == 2 else 1
                    if self.act_ttmn[b, ti] > 0.15 and self.jump_cd[b, ti] <= 0.0:
                        j_drive = min(1.5, float(self.act_ttmn[b, ti]))
                        # Strong CTr depression (-Z) + FTi extension -> physical ground kick takeoff
                        tau_ctr = float(np.clip(tau_ctr - 0.0155 * j_drive, -0.0250, 0.0250))
                        tau_fti = float(np.clip(tau_fti - 0.0090 * j_drive, -0.0180, 0.0180))
                        if self.act_ttmn[b, ti] > 0.45:
                            self.jump_cd[b, ti] = 0.25

                d.ctrl[3 * li + 0] = tau_thc
                d.ctrl[3 * li + 1] = tau_ctr
                d.ctrl[3 * li + 2] = tau_fti

            for _ in range(self.substeps):
                mujoco.mj_step(self.model, d)

            # Tarsal ground contact normal forces (strictly from MuJoCo solver)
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
            qw, qx, qy, qz = float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)

            head_pos = d.site_xpos[self.head_site_id]
            t1l_dist = float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[0]] - head_pos)) * SIM_TO_MM
            t1r_dist = float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[1]] - head_pos)) * SIM_TO_MM
            denom = max(0.5, self.rest_t1_dist_mm - 0.55)
            t1l_prox = float(np.clip((self.rest_t1_dist_mm - t1l_dist) / denom, 0.0, 1.0))
            t1r_prox = float(np.clip((self.rest_t1_dist_mm - t1r_dist) / denom, 0.0, 1.0))

            # Tarsal x in body frame (mm) for sign verification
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
    fleet = MuJoCoFlyV3Fleet(batch_size=B, frame_dt_s=frame_dt_s, substeps=substeps)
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
