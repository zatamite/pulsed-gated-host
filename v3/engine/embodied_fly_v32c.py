"""Client wrapper for Volume 3 V3.2c cooperative Hill n=2 TTMn escape MuJoCo body."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from v3.engine.embodied_fly_v32b import (
    N_CMD,
    N_OBS,
    build_v3_sensory_rate_matrix,
    obs_v32b_to_sensory_rates_hz,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_V2_PY = REPO_ROOT / ".venv_v2" / "Scripts" / "python.exe"
WORKER_PY = Path(__file__).resolve().parent / "mujoco_fly_v32c_worker.py"


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("MuJoCo V3.2c worker closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class EmbodiedFlyV32cBody:
    """Persistent subprocess client driving B parallel V3.2c cooperative-TTMn MuJoCo flies."""

    def __init__(self, batch_size: int, frame_dt_s: float = 0.002, substeps: int = 5) -> None:
        self.B = int(batch_size)
        self.frame_dt_s = float(frame_dt_s)
        self.substeps = int(substeps)
        if not VENV_V2_PY.exists():
            raise FileNotFoundError(f"Missing isolated MuJoCo venv at {VENV_V2_PY}")
        self.backend = "mujoco_4_2_v32c_hill2_ttmn_zero_shortcut"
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
            raise RuntimeError(f"MuJoCo V3.2c worker INIT failed: {ack!r} {err}")
        (n_obs,) = struct.unpack("<I", ack[4:8])
        if n_obs != N_OBS:
            raise RuntimeError(f"Expected N_OBS={N_OBS}, got {n_obs}")

    def reset(self, seed: int = 0) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(b"RSET" + struct.pack("<I", int(seed)))
        self.proc.stdin.flush()
        ack = _read_exact(self.proc.stdout, 4)
        if ack != b"OKAY":
            raise RuntimeError(f"MuJoCo V3.2c worker RSET failed: {ack!r}")

    def step(self, cmds: np.ndarray, perturb: np.ndarray | None = None) -> np.ndarray:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        c = np.ascontiguousarray(cmds, dtype=np.float32)
        if c.shape != (self.B, N_CMD):
            raise ValueError(f"cmds shape {c.shape} != {(self.B, N_CMD)}")
        p = np.zeros((self.B, 4), dtype=np.float32) if perturb is None else np.ascontiguousarray(perturb, dtype=np.float32)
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

    def __enter__(self) -> "EmbodiedFlyV32cBody":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


__all__ = [
    "EmbodiedFlyV32cBody",
    "N_CMD",
    "N_OBS",
    "obs_v32b_to_sensory_rates_hz",
    "build_v3_sensory_rate_matrix",
]
