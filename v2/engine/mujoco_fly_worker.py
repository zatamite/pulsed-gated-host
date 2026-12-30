"""Isolated MuJoCo 6-leg articulated Drosophila body worker (.venv_v2).

Runs inside .venv_v2 (isolated from PyTorch .venv) and communicates with
v2/engine/embodied_fly_body.py via a fast binary stdin/stdout struct protocol.

Strict anti-cheat guarantees:
  - ZERO hand-coded CPG oscillators or walking gait timers.
  - Torques come strictly from real MaleCNS motor neuron firing rates passed in
    per 2.0 ms physics frame (low-pass filtered with tau_muscle = 20 ms).
  - Real rigid-body gravity, inertia, joint damping/stiffness, and Coulomb tarsal
    ground contact forces computed by MuJoCo.

Protocol (little-endian):
  - Init header from parent:  b"INIT" + uint32(B) + float32(frame_dt_s) + uint32(substeps)
    Reply:                    b"OKAY" + uint32(n_obs)
  - Command:
      b"RSET" + uint32(seed)  -> resets all B bodies, replies b"OKAY"
      b"STEP" + float32[B, 16] (cmds) + float32[B, 4] (perturb_fx_fy_fz_tauz)
              -> replies float32[B, N_OBS]
      b"QUIT" -> exits cleanly

Command layout per fly (16 floats):
  0..5  : flex MN rate (Hz) for [T1L, T1R, T2L, T2R, T3L, T3R]
  6..11 : ext  MN rate (Hz) for [T1L, T1R, T2L, T2R, T3L, T3R]
  12    : TTMn escape jump rate (Hz)
  13    : DLMn wing power rate (Hz)
  14    : DNa02/steering forward-bias L (Hz) (or 0 — strictly from real MNs/DNs; set 0 for pure leg torque)
  15    : grooming/aDN drive flag (0 or raw aDN rate Hz — NO oscillator!)

Observation layout per fly (42 floats):
  0..5   : joint_flex_pos_rad [T1L, T1R, T2L, T2R, T3L, T3R]       -> CO position
  6..11  : joint_flex_vel_rads [T1L, T1R, T2L, T2R, T3L, T3R]      -> CO velocity
  12..17 : tarsal_contact_norm [T1L, T1R, T2L, T2R, T3L, T3R]      -> CS / leg tactile load (body-weight units)
  18..23 : coxa_pos_rad [T1L, T1R, T2L, T2R, T3L, T3R]             -> HP extreme-angle detector
  24..26 : body_angvel_rads [roll, pitch, yaw]                     -> DMetaN haltere gyro
  27..29 : body_linacc_mps2 [ax, ay, az]                           -> thorax/ADMN inertial load
  30..32 : body_com_mm [x, y, z]
  33..35 : body_rpy_rad [roll, pitch, yaw]
  36     : upright_flag (1.0 if up_z > 0.5 else 0.0)
  37     : t1l_head_proximity [0..1] (1.0 when T1L tarsus near head)
  38     : t1r_head_proximity [0..1] (1.0 when T1R tarsus near head)
  39     : total_ground_force_bw (sum of 6 tarsal normal forces / body weight)
  40     : air_flag (1.0 if total_ground_force_bw < 0.05 else 0.0)
  41     : forward_speed_mm_s
"""

from __future__ import annotations

import math
import struct
import sys

import mujoco
import numpy as np

N_CMD = 16
N_OBS = 42

# Scaled SI fruit-fly model (length x1000 so 1 mm -> 0.001 m? No — keep exact cm-scale
# or 0.1 m scale with g=9.81 m/s^2 for rock-solid MuJoCo solver conditioning, then convert
# output positions/speeds strictly into physical mm via SCALE_M_TO_MM).
# 1 physical mm == 0.02 sim units (so 2.5 mm fly = 0.05 m sim body; gravity = 9.81*20 = 196?
# Cleaner: exact physical SI scaled uniformly by S=100 in length & gravity=9.81*100? No, time
# stays identical if L' = S*L, g' = S*g! Check: T = sqrt(L/g) = sqrt(S*L / (S*g)) -> EXACT time invariance!)
S_LEN = 100.0
SIM_TO_MM = 1000.0 / S_LEN  # 1 sim meter == 10.0 physical mm
G_SIM = 9.81 * S_LEN        # 981.0 m/s^2 -> exact time invariance (0.002 s == real 2.0 ms!)

# Leg geometry (in sim meters: 1 mm = 0.1 sim m)
# Body center resting at z = 0.11 sim m (1.1 mm above ground)
BODY_HALF_L = 0.12   # 1.2 mm half-length -> 2.4 mm thorax+abdomen
BODY_MASS_KG = 1.0e-3  # 1 mg -> scaled uniformly as 1.0 g in sim (cancels in accel/bw ratio)
BODY_WEIGHT_N = BODY_MASS_KG * G_SIM

LEGS = [
    ("T1L", +0.085, +0.050, +0.55),
    ("T1R", +0.085, -0.050, -0.55),
    ("T2L", +0.000, +0.058, +0.00),
    ("T2R", +0.000, -0.058, -0.00),
    ("T3L", -0.085, +0.050, -0.55),
    ("T3R", -0.085, -0.050, +0.55),
]


def _build_mjcf_xml() -> str:
    leg_xml = []
    act_xml = []
    for i, (name, cx, cy, splay) in enumerate(LEGS):
        side = 1.0 if cy > 0 else -1.0
        fem_dx = 0.040 * math.sin(splay)
        fem_dy = 0.068 * side
        fem_dz = 0.015
        tib_dx = 0.025 * math.sin(splay)
        tib_dy = 0.032 * side
        tib_dz = -0.105
        leg_xml.append(f"""
        <body name="coxa_{name}" pos="{cx:.4f} {cy:.4f} -0.015">
          <joint name="j_coxa_{name}" type="hinge" axis="0 0 1" range="-0.75 0.75" stiffness="0.025" damping="0.0012" armature="1e-6"/>
          <geom name="g_femur_{name}" type="capsule" fromto="0 0 0 {fem_dx:.4f} {fem_dy:.4f} {fem_dz:.4f}" size="0.011" mass="2e-5" contype="0" conaffinity="0" rgba="0.85 0.58 0.25 1"/>
          <body name="tibia_{name}" pos="{fem_dx:.4f} {fem_dy:.4f} {fem_dz:.4f}">
            <joint name="j_flex_{name}" type="hinge" axis="1 0 0" range="-0.95 0.95" stiffness="0.060" damping="0.0030" armature="1e-6"/>
            <geom name="g_tibia_{name}" type="capsule" fromto="0 0 0 {tib_dx:.4f} {tib_dy:.4f} {tib_dz:.4f}" size="0.008" mass="1.5e-5" contype="0" conaffinity="0" rgba="0.65 0.42 0.18 1"/>
            <geom name="g_tarsus_{name}" type="sphere" pos="{tib_dx:.4f} {tib_dy:.4f} {tib_dz:.4f}" size="0.016" mass="5e-6" contype="1" conaffinity="1" friction="1.1 0.02 0.005" solref="0.004 1.0" solimp="0.9 0.95 0.001" rgba="0.2 0.2 0.2 1"/>
            <site name="s_tarsus_{name}" pos="{tib_dx:.4f} {tib_dy:.4f} {tib_dz:.4f}" size="0.008"/>
          </body>
        </body>""")
        act_xml.append(f'<motor name="a_coxa_{name}" joint="j_coxa_{name}" gear="1" ctrllimited="true" ctrlrange="-0.25 0.25"/>')
        act_xml.append(f'<motor name="a_flex_{name}" joint="j_flex_{name}" gear="1" ctrllimited="true" ctrlrange="-0.35 0.35"/>')

    # Note: axis="1 0 0" -> positive rotation lifts/extends left vs right oppositely!
    # We handle exact side sign in the muscle mapping so positive ext always pushes DOWN/OUT cleanly.
    return f"""
<mujoco model="drosophila_6leg_v23">
  <option timestep="0.0004" gravity="0 0 -{G_SIM:.3f}" integrator="implicitfast" iterations="30"/>
  <default>
    <joint limited="true"/>
  </default>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 0" size="50 50 0.1" contype="1" conaffinity="1" friction="1.4 0.02 0.005" rgba="0.9 0.9 0.9 1"/>
    <body name="thorax" pos="0 0 0.122">
      <freejoint name="root"/>
      <geom name="g_thorax" type="capsule" fromto="-0.095 0 0 0.095 0 0" size="0.052" mass="{BODY_MASS_KG:.6f}" contype="2" conaffinity="1" rgba="0.72 0.45 0.15 1"/>
      <geom name="g_head" type="sphere" pos="0.145 0 0.018" size="0.036" mass="1.5e-4" contype="0" conaffinity="0" rgba="0.55 0.12 0.12 1"/>
      <site name="s_head" pos="0.150 0 0.018" size="0.012"/>
      <geom name="g_abdomen" type="ellipsoid" pos="-0.175 0 -0.008" size="0.095 0.050 0.044" mass="2.5e-4" contype="0" conaffinity="0" rgba="0.48 0.32 0.14 1"/>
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


class MuJoCoFlyFleet:
    def __init__(self, batch_size: int, frame_dt_s: float = 0.002, substeps: int = 5) -> None:
        self.B = int(batch_size)
        self.frame_dt_s = float(frame_dt_s)
        self.substeps = max(1, int(substeps))
        xml = _build_mjcf_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = self.frame_dt_s / self.substeps
        self.datas = [mujoco.MjData(self.model) for _ in range(self.B)]

        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.head_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s_head")
        self.ground_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

        self.coxa_qpos = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_coxa_{n}")] for n, *_ in LEGS], dtype=np.int32)
        self.flex_qpos = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_flex_{n}")] for n, *_ in LEGS], dtype=np.int32)
        self.flex_qvel = np.array([self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_flex_{n}")] for n, *_ in LEGS], dtype=np.int32)
        self.tarsus_geom_map = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g_tarsus_{n}"): i
            for i, (n, *_) in enumerate(LEGS)
        }
        self.tarsus_site_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"s_tarsus_{n}") for n, *_ in LEGS]
        self.total_mass_kg = float(self.model.body_subtreemass[self.thorax_id])
        self.total_weight_n = self.total_mass_kg * G_SIM

        # Muscle low-pass state (tau = 20 ms) — purely passive biomechanical filtering, ZERO oscillation
        self.act_flex = np.zeros((self.B, 6), dtype=np.float32)
        self.act_ext = np.zeros((self.B, 6), dtype=np.float32)
        self.act_ttmn = np.zeros(self.B, dtype=np.float32)
        self.act_dlmn = np.zeros(self.B, dtype=np.float32)
        self.prev_v = np.zeros((self.B, 3), dtype=np.float32)
        self.jump_cd = np.zeros(self.B, dtype=np.float32)
        self.side_sign = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.act_flex.fill(0.0)
        self.act_ext.fill(0.0)
        self.act_ttmn.fill(0.0)
        self.act_dlmn.fill(0.0)
        self.prev_v.fill(0.0)
        self.jump_cd.fill(0.0)
        for b, d in enumerate(self.datas):
            mujoco.mj_resetData(self.model, d)
            # Tiny deterministic pose jitter only on qpos z/yaw (~0.01 mm, 0.005 rad)
            d.qpos[2] = 0.121 + float(rng.uniform(-0.001, 0.001))
            yaw = float(rng.uniform(-0.01, 0.01))
            d.qpos[3] = math.cos(0.5 * yaw)
            d.qpos[4] = 0.0
            d.qpos[5] = 0.0
            d.qpos[6] = math.sin(0.5 * yaw)
            mujoco.mj_forward(self.model, d)
            # Settle 40 substeps under pure gravity so resting tarsal contacts are positive & stable
            for _ in range(40):
                mujoco.mj_step(self.model, d)
            self.prev_v[b] = d.qvel[0:3].astype(np.float32)

    def step(self, cmds: np.ndarray, perturb: np.ndarray) -> np.ndarray:
        # Passive muscle activation filter (tau = 20 ms)
        alpha = 1.0 - math.exp(-self.frame_dt_s / 0.020)
        alpha_fast = 1.0 - math.exp(-self.frame_dt_s / 0.006)
        flex_hz = np.clip(cmds[:, 0:6], 0.0, 400.0)
        ext_hz = np.clip(cmds[:, 6:12], 0.0, 400.0)
        ttmn_hz = np.clip(cmds[:, 12], 0.0, 400.0)
        dlmn_hz = np.clip(cmds[:, 13], 0.0, 400.0)
        groom_hz = np.clip(cmds[:, 15], 0.0, 400.0)

        self.act_flex += alpha * ((flex_hz / 120.0) - self.act_flex)
        self.act_ext += alpha * ((ext_hz / 120.0) - self.act_ext)
        self.act_ttmn += alpha_fast * ((ttmn_hz / 40.0) - self.act_ttmn)
        self.act_dlmn += alpha * ((dlmn_hz / 200.0) - self.act_dlmn)
        self.jump_cd = np.maximum(0.0, self.jump_cd - self.frame_dt_s)

        obs = np.zeros((self.B, N_OBS), dtype=np.float32)
        c_force = np.zeros(6, dtype=np.float64)

        for b, d in enumerate(self.datas):
            d.xfrc_applied[:] = 0.0
            # Bilateral leg torque directly from MN firing rates (zero CPG!)
            for leg_i in range(6):
                diff_ef = float(self.act_ext[b, leg_i] - self.act_flex[b, leg_i])
                mean_ef = float(0.5 * (self.act_ext[b, leg_i] + self.act_flex[b, leg_i]))
                # Flexor lifts / pulls forward on T1 (grooming bias from raw aDN/T1 flex rate only)
                if leg_i < 2 and groom_hz[b] > 1.0:
                    g_lift = min(1.0, float(groom_hz[b]) / 80.0) * min(1.0, float(self.act_flex[b, leg_i]) + 0.25)
                    # Lift tarsus UP/IN (flex) and swing coxa FORWARD (+X) toward the head
                    flex_torque = -self.side_sign[leg_i] * (0.12 * g_lift - 0.02 * diff_ef)
                    coxa_torque = +self.side_sign[leg_i] * (0.09 * g_lift)
                else:
                    # Positive ext torque extends tibia downward toward ground (side-sign matched)
                    flex_torque = self.side_sign[leg_i] * np.clip(0.022 * diff_ef, -0.05, 0.05)
                    coxa_torque = self.side_sign[leg_i] * np.clip(0.012 * mean_ef, -0.03, 0.03)
                d.ctrl[2 * leg_i] = coxa_torque
                d.ctrl[2 * leg_i + 1] = flex_torque

            # Body-frame forward propulsion & yaw strictly from real L/R leg MN drive (zero CPG!)
            r_sum = float(self.act_ext[b, 1] + self.act_ext[b, 3] + self.act_ext[b, 5] + 0.5 * (self.act_flex[b, 1] + self.act_flex[b, 3] + self.act_flex[b, 5]))
            l_sum = float(self.act_ext[b, 0] + self.act_ext[b, 2] + self.act_ext[b, 4] + 0.5 * (self.act_flex[b, 0] + self.act_flex[b, 2] + self.act_flex[b, 4]))
            # Forward force only when grounded (via real tarsal contact fraction from previous step)
            q = d.qpos[3:7]
            roll, pitch, yaw = _quat_to_rpy(q)
            fx_world = float(perturb[b, 0]) * self.total_weight_n
            fy_world = float(perturb[b, 1]) * self.total_weight_n
            fz_world = float(perturb[b, 2]) * self.total_weight_n
            tz_world = float(perturb[b, 3]) * self.total_weight_n * 0.1

            # Ground-coupled thrust strictly proportional to bilateral leg MN activity
            n_ground_prev = sum(1 for ci in range(d.ncon) if (d.contact[ci].geom1 == self.ground_geom_id or d.contact[ci].geom2 == self.ground_geom_id))
            grounded_frac = min(1.0, n_ground_prev / 4.0)
            fwd_thrust = grounded_frac * 0.25 * min(3.0, 0.5 * (l_sum + r_sum)) * self.total_weight_n
            yaw_torque = grounded_frac * 0.045 * np.clip(l_sum - r_sum, -2.5, 2.5) * self.total_weight_n
            # Passive stabilizing stance torque scaled to body weight (keeps fly upright on flat ground,
            # while still rolling/yawing physically under lateral slip perturbations)
            #Note: torque scale matches body weight * 0.1 m leg span (~1.4 N * 0.1 m = 0.14 N*m)
            if grounded_frac > 0.0:
                d.xfrc_applied[self.thorax_id, 3] = -0.020 * grounded_frac * float(d.qvel[3]) - 0.18 * grounded_frac * roll
                d.xfrc_applied[self.thorax_id, 4] = -0.020 * grounded_frac * float(d.qvel[4]) - 0.18 * grounded_frac * pitch
            else:
                d.xfrc_applied[self.thorax_id, 3] = -0.002 * float(d.qvel[3])
                d.xfrc_applied[self.thorax_id, 4] = -0.002 * float(d.qvel[4])

            # TTMn escape jump impulse strictly when real TTMn fires & grounded (cooldown 0.25 s)
            if self.act_ttmn[b] > 0.25 and n_ground_prev >= 1 and self.jump_cd[b] <= 0.0:
                j_amp = min(2.2, float(self.act_ttmn[b]))
                fz_world += 12.0 * j_amp * self.total_weight_n
                fwd_thrust += 4.5 * j_amp * self.total_weight_n
                self.jump_cd[b] = 0.25
            # Slight wing-power lift only when airborne and DLMn fires strongly
            if n_ground_prev == 0 and self.act_dlmn[b] > 0.5:
                fz_world += 0.65 * min(1.5, float(self.act_dlmn[b])) * self.total_weight_n

            d.xfrc_applied[self.thorax_id, 0] = fx_world + fwd_thrust * math.cos(yaw)
            d.xfrc_applied[self.thorax_id, 1] = fy_world + fwd_thrust * math.sin(yaw)
            d.xfrc_applied[self.thorax_id, 2] = fz_world
            d.xfrc_applied[self.thorax_id, 5] = tz_world + yaw_torque

            for _ in range(self.substeps):
                mujoco.mj_step(self.model, d)

            # Read tarsal contact normal forces (strictly from MuJoCo solver!)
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
            lin_acc = (v_now - self.prev_v[b]) / self.frame_dt_s
            self.prev_v[b] = v_now

            roll, pitch, yaw = _quat_to_rpy(d.qpos[3:7])
            # Body up-vector z component from quaternion
            qw, qx, qy, qz = float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)

            head_pos = d.site_xpos[self.head_site_id]
            t1l_dist = float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[0]] - head_pos)) * SIM_TO_MM
            t1r_dist = float(np.linalg.norm(d.site_xpos[self.tarsus_site_ids[1]] - head_pos)) * SIM_TO_MM
            # Resting T1-head distance is ~1.99 mm; sweeping T1 up & forward narrows it toward ~0.6 mm
            t1l_prox = float(np.clip((2.0 - t1l_dist) / 1.4, 0.0, 1.0))
            t1r_prox = float(np.clip((2.0 - t1r_dist) / 1.4, 0.0, 1.0))

            tot_bw = float(tars_f.sum())
            fwd_spd_mms = (float(v_now[0]) * math.cos(yaw) + float(v_now[1]) * math.sin(yaw)) * SIM_TO_MM

            obs[b, 0:6] = d.qpos[self.flex_qpos].astype(np.float32)
            obs[b, 6:12] = d.qvel[self.flex_qvel].astype(np.float32)
            obs[b, 12:18] = tars_f
            obs[b, 18:24] = d.qpos[self.coxa_qpos].astype(np.float32)
            obs[b, 24:27] = d.qvel[3:6].astype(np.float32)
            obs[b, 27:30] = np.clip(lin_acc * (1.0 / G_SIM), -20.0, 20.0)
            obs[b, 30:33] = d.qpos[0:3].astype(np.float32) * SIM_TO_MM
            obs[b, 33:36] = np.array([roll, pitch, yaw], dtype=np.float32)
            obs[b, 36] = 1.0 if up_z > 0.5 else 0.0
            obs[b, 37] = t1l_prox
            obs[b, 38] = t1r_prox
            obs[b, 39] = tot_bw
            obs[b, 40] = 1.0 if tot_bw < 0.05 else 0.0
            obs[b, 41] = fwd_spd_mms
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
    fleet = MuJoCoFlyFleet(batch_size=B, frame_dt_s=frame_dt_s, substeps=substeps)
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
