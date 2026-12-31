"""Unit tests for Volume 3 V3.2c cooperative Hill n=2 TTMn escape muscle."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.engine.embodied_fly_v32c import EmbodiedFlyV32cBody, N_CMD


def main() -> None:
    with EmbodiedFlyV32cBody(batch_size=3, frame_dt_s=0.002, substeps=5) as body:
        body.reset(seed=0)
        z_peak = np.zeros(3, dtype=np.float64)
        air_ms = np.zeros(3, dtype=np.float64)
        # Lane 0: rest control (0 Hz)
        # Lane 1: single isolated 2 ms 500 Hz spike (must NOT lift off!)
        # Lane 2: real 150 Hz / 30 ms TTMn burst (exact V3.2b T8 duration; MUST launch 2.0 <= z_peak <= 45.0 mm!)
        for fi in range(150):  # 300 ms
            cmds = np.zeros((3, N_CMD), dtype=np.float32)
            if fi == 20:
                cmds[1, 36] = 500.0
                cmds[1, 37] = 500.0
            if 20 <= fi < 35:
                cmds[2, 36] = 150.0
                cmds[2, 37] = 150.0
            obs = body.step(cmds)
            z_peak = np.maximum(z_peak, obs[:, 50])
            air_ms += (obs[:, 58] > 0.5).astype(np.float64) * 2.0

    print(f"Lane 0 (rest):            z_peak={z_peak[0]:.3f} mm | air={air_ms[0]:.1f} ms")
    print(f"Lane 1 (1x2ms 500Hz spk): z_peak={z_peak[1]:.3f} mm | air={air_ms[1]:.1f} ms")
    print(f"Lane 2 (150Hz/30ms brst): z_peak={z_peak[2]:.3f} mm | air={air_ms[2]:.1f} ms")

    assert air_ms[0] == 0.0, f"Rest lifted off! {air_ms[0]}"
    assert air_ms[1] == 0.0 and z_peak[1] < 1.8, f"Single spike lifted off! z={z_peak[1]} air={air_ms[1]}"
    assert 2.0 <= z_peak[2] <= 45.0 and air_ms[2] > 0.0, f"Real TTMn burst failed to launch! z={z_peak[2]} air={air_ms[2]}"
    print("PASS: V3.2c cooperative Hill n=2 TTMn muscle unit tests (3/3)!")


if __name__ == "__main__":
    main()
