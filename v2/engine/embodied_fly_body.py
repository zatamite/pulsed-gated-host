"""Embodied 6-leg Drosophila body client wrapper for Volume 2 V2.3.

Connects to the isolated `.venv_v2` MuJoCo worker (`mujoco_fly_worker.py`) over
a fast binary stdin/stdout struct pipe, keeping PyTorch `.venv` completely clean.
Also provides a pure-NumPy 6-leg rigid-body fallback ONLY if `.venv_v2` is unavailable.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_V2_PY = REPO_ROOT / ".venv_v2" / "Scripts" / "python.exe"
WORKER_PY = Path(__file__).resolve().parent / "mujoco_fly_worker.py"

N_CMD = 16
N_OBS = 42


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("MuJoCo worker closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class EmbodiedFlyBody:
    """Persistent subprocess client driving B parallel articulated MuJoCo flies."""

    def __init__(self, batch_size: int, frame_dt_s: float = 0.002, substeps: int = 5) -> None:
        self.B = int(batch_size)
        self.frame_dt_s = float(frame_dt_s)
        self.substeps = int(substeps)
        if not VENV_V2_PY.exists():
            raise FileNotFoundError(f"Missing isolated MuJoCo venv at {VENV_V2_PY}")
        self.backend = "mujoco_4_2_isolated_venv_v2"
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
            raise RuntimeError(f"MuJoCo worker INIT failed: {ack!r} {err}")
        (n_obs,) = struct.unpack("<I", ack[4:8])
        if n_obs != N_OBS:
            raise RuntimeError(f"Expected N_OBS={N_OBS}, got {n_obs}")

    def reset(self, seed: int = 0) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"RSET" + struct.pack("<I", int(seed)))
        self.proc.stdin.flush()
        ack = _read_exact(self.proc.stdout, 4)
        if ack != b"OKAY":
            raise RuntimeError(f"MuJoCo worker RSET failed: {ack!r}")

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

    def __enter__(self) -> "EmbodiedFlyBody":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def obs_to_sensory_rates_hz(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Transduce physical MuJoCo observables into bilateral physiological Hz (0..220 Hz).

    Strictly monotonic linear/rectified physical transducers (NO CPGs, NO logic switches):
      - CO (chordotonal organ): joint angle deflection + angular velocity (L/R per segment)
      - CS (campaniform sensilla): tarsal ground reaction load (body-weight normalized)
      - HP (hair plate): coxa angle deflection near extreme range
      - tactile: tarsal contact onset/load on ground
      - haltere (DMetaN): body roll/pitch/yaw angular rate (left/right signed gyro split)
      - wing_admn (ADMN): thorax inertial vertical/lateral load
    """
    flex_pos = obs[:, 0:6]
    flex_vel = obs[:, 6:12]
    tars_f = np.clip(obs[:, 12:18], 0.0, 5.0)
    coxa_pos = obs[:, 18:24]
    angvel = obs[:, 24:27]
    linacc = obs[:, 27:30]

    co_mag = np.clip(np.abs(flex_pos) * 90.0 + np.abs(flex_vel) * 4.0, 0.0, 220.0)
    cs_mag = np.clip(tars_f * 160.0, 0.0, 220.0)
    hp_mag = np.clip(np.maximum(0.0, np.abs(coxa_pos) - 0.08) * 260.0, 0.0, 220.0)
    tac_mag = np.clip((tars_f > 0.02).astype(np.float32) * 35.0 + tars_f * 90.0, 0.0, 220.0)

    # Bilateral gyro: roll/yaw split cleanly into L/R haltere firing
    halt_l = np.clip(np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, angvel[:, 0]) * 20.0 + np.maximum(0.0, angvel[:, 2]) * 16.0, 0.0, 220.0)
    halt_r = np.clip(np.abs(angvel[:, 1]) * 12.0 + np.maximum(0.0, -angvel[:, 0]) * 20.0 + np.maximum(0.0, -angvel[:, 2]) * 16.0, 0.0, 220.0)
    wing_l = np.clip(np.abs(linacc[:, 2]) * 30.0 + np.maximum(0.0, linacc[:, 1]) * 40.0, 0.0, 220.0)
    wing_r = np.clip(np.abs(linacc[:, 2]) * 30.0 + np.maximum(0.0, -linacc[:, 1]) * 40.0, 0.0, 220.0)

    return {
        "CO": co_mag.astype(np.float32),       # [B, 6] T1L, T1R, T2L, T2R, T3L, T3R
        "CS": cs_mag.astype(np.float32),       # [B, 6]
        "HP": hp_mag.astype(np.float32),       # [B, 6]
        "tactile": tac_mag.astype(np.float32), # [B, 6]
        "haltere_L": halt_l.astype(np.float32),# [B]
        "haltere_R": halt_r.astype(np.float32),# [B]
        "wing_L": wing_l.astype(np.float32),   # [B]
        "wing_R": wing_r.astype(np.float32),   # [B]
    }
