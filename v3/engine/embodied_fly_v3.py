"""Client wrapper + monotonic proprioceptive transducers for Volume 3 V3.2 3-DoF MuJoCo body."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_V2_PY = REPO_ROOT / ".venv_v2" / "Scripts" / "python.exe"
WORKER_PY = Path(__file__).resolve().parent / "mujoco_fly_v3_worker.py"

N_CMD = 38
N_OBS = 66


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("MuJoCo V3 worker closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class EmbodiedFlyV3Body:
    """Persistent subprocess client driving B parallel zero-shortcut 3-DoF MuJoCo flies."""

    def __init__(self, batch_size: int, frame_dt_s: float = 0.002, substeps: int = 5) -> None:
        self.B = int(batch_size)
        self.frame_dt_s = float(frame_dt_s)
        self.substeps = int(substeps)
        if not VENV_V2_PY.exists():
            raise FileNotFoundError(f"Missing isolated MuJoCo venv at {VENV_V2_PY}")
        self.backend = "mujoco_4_2_v32_3dof_zero_shortcut"
        self.proc = subprocess.Popen(
            [str(VENV_V2_PY), str(WORKER_PY)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"INIT" + struct.pack("<IfI", self.B, self.frame_dt_s, self.substeps))
        self.proc.stdin.flush()
        ack = _read_exact(self.proc.stdout, 8)
        if ack[:4] != b"OKAY":
            err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
            raise RuntimeError(f"MuJoCo V3 worker INIT failed: {ack!r} {err}")
        (n_obs,) = struct.unpack("<I", ack[4:8])
        if n_obs != N_OBS:
            raise RuntimeError(f"Expected N_OBS={N_OBS}, got {n_obs}")

    def reset(self, seed: int = 0) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"RSET" + struct.pack("<I", int(seed)))
        self.proc.stdin.flush()
        ack = _read_exact(self.proc.stdout, 4)
        if ack != b"OKAY":
            raise RuntimeError(f"MuJoCo V3 worker RSET failed: {ack!r}")

    def step(self, cmds: np.ndarray, perturb: np.ndarray | None = None) -> np.ndarray:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        c = np.ascontiguousarray(cmds, dtype=np.float32)
        if c.shape != (self.B, N_CMD):
            raise ValueError(f"cmds shape {c.shape} != {(self.B, N_CMD)}")
        if perturb is None:
            p = np.zeros((self.B, 4), dtype=np.float32)
        else:
            p = np.ascontiguousarray(perturb, dtype=np.float32)
            if p.shape != (self.B, 4):
                raise ValueError(f"perturb shape {p.shape} != {(self.B, 4)}")
        self.proc.stdin.write(b"STEP" + c.tobytes() + p.tobytes())
        self.proc.stdin.flush()
        raw = _read_exact(self.proc.stdout, self.B * N_OBS * 4)
        return np.frombuffer(raw, dtype=np.float32).reshape(self.B, N_OBS).copy()

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(b"QUIT")
                self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def __enter__(self) -> "EmbodiedFlyV3Body":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def obs_v3_to_sensory_rates_hz(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Strictly monotonic linear/rectified physical transducers (ZERO CPGs, ZERO switches)."""
    # jpos: [B, 6, 3] = (ThC, CTr, FTi)
    jpos = obs[:, 0:18].reshape(-1, 6, 3)
    jvel = obs[:, 18:36].reshape(-1, 6, 3)
    tars_f = np.clip(obs[:, 36:42], 0.0, 6.0)
    angvel = obs[:, 42:45]
    linacc = obs[:, 45:48]

    # CO: femur-tibia + coxa-trochanter deflection & velocity
    co_mag = np.clip(
        (np.abs(jpos[:, :, 2]) + 0.5 * np.abs(jpos[:, :, 1])) * 90.0
        + (np.abs(jvel[:, :, 2]) + 0.5 * np.abs(jvel[:, :, 1])) * 4.0,
        0.0, 220.0,
    )
    cs_mag = np.clip(tars_f * 160.0, 0.0, 220.0)
    # HP: thorax-coxa deflection near extreme angles
    hp_mag = np.clip(np.maximum(0.0, np.abs(jpos[:, :, 0]) - 0.08) * 260.0, 0.0, 220.0)
    tac_mag = np.clip((tars_f > 0.02).astype(np.float32) * 35.0 + tars_f * 90.0, 0.0, 220.0)

    halt_l = np.clip(np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, angvel[:, 0]) * 20.0 + np.maximum(0.0, angvel[:, 2]) * 16.0, 0.0, 220.0)
    halt_r = np.clip(np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, -angvel[:, 0]) * 20.0 + np.maximum(0.0, -angvel[:, 2]) * 16.0, 0.0, 220.0)
    wing_l = np.clip(np.abs(linacc[:, 2]) * 20.0 + np.maximum(0.0, linacc[:, 1]) * 30.0, 0.0, 220.0)
    wing_r = np.clip(np.abs(linacc[:, 2]) * 20.0 + np.maximum(0.0, -linacc[:, 1]) * 30.0, 0.0, 220.0)

    return {
        "CO": co_mag.astype(np.float32),
        "CS": cs_mag.astype(np.float32),
        "HP": hp_mag.astype(np.float32),
        "tactile": tac_mag.astype(np.float32),
        "haltere_L": halt_l.astype(np.float32),
        "haltere_R": halt_r.astype(np.float32),
        "wing_L": wing_l.astype(np.float32),
        "wing_R": wing_r.astype(np.float32),
    }


def build_v3_sensory_rate_matrix(
    sr: dict[str, np.ndarray],
    group_pos: list[tuple[str, str, np.ndarray]],
    n_sens: int,
    B: int,
    legs: tuple[str, ...] = ("T1L", "T1R", "T2L", "T2R", "T3L", "T3R"),
) -> np.ndarray:
    rates = np.zeros((n_sens, B), dtype=np.float32)
    leg_i_map = {name: i for i, name in enumerate(legs)}
    for mod, slot, pos in group_pos:
        if mod == "CO":
            val = sr["CO"][:, leg_i_map[slot]]
        elif mod == "CS":
            val = sr["CS"][:, leg_i_map[slot]]
        elif mod == "HP":
            val = sr["HP"][:, leg_i_map[slot]]
        elif mod == "leg_tactile_bristles":
            val = sr["tactile"][:, leg_i_map[slot]]
        elif mod == "haltere":
            val = sr["haltere_L"] if slot == "L" else sr["haltere_R"]
        elif mod == "wing":
            val = sr["wing_L"] if slot == "L" else sr["wing_R"]
        else:
            continue
        rates[pos, :] = val[None, :]
    return rates
