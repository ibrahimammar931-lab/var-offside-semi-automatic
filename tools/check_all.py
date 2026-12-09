"""Every check of the refactor, in one go (CPU, no real data, ~5 min). Exit code 0 = all passed.

  static       tools/static_check.py (stage 0), tools/roundtrip_check.py (stages 1-4), tools/check_config.py (stages 1-4)
  imports      tools/import_check.py (every module; GPU libraries replaced by stand-ins)
  equivalence  notebook cells vs package on synthetic data: calibration, fusion, live offside, 3D sections 0-3

usage: python tools/check_all.py [--quick]      (--quick: static + imports only)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tools"
RUNS = [
    ("stage 0 names / constants / defaults", [T / "static_check.py", "calib2d", "calib3d"]),
    ("stage 1 round trip", [T / "roundtrip_check.py", "tracking"]),
    ("stage 2 round trip", [T / "roundtrip_check.py", "fusion"]),
    ("stage 3 round trip", [T / "roundtrip_check.py", "live"]),
    ("stage 4 round trip", [T / "roundtrip_check.py", "recon3d"]),
    ("stage 1 settings", [T / "check_config.py", "tracking", "offside.tracking.config:TrackingConfig"]),
    ("stage 2 settings", [T / "check_config.py", "fusion", "offside.fusion.config:FusionConfig"]),
    ("stage 3 settings", [T / "check_config.py", "live", "offside.live.config:LiveConfig"]),
    ("stage 4 settings", [T / "check_config.py", "recon3d", "offside.recon3d.config:Recon3DConfig"]),
    ("imports", [T / "import_check.py"]),
]
EQUIV = [
    ("stage 0 equivalence", [T / "equivalence_check_calibration.py"]),
    ("stage 2 equivalence", [T / "equivalence_check_fusion.py"]),
    ("stage 3 equivalence", [T / "equivalence_check_live.py"]),
    ("stage 4 (sections 0-3) equivalence", [T / "equivalence_check_recon3d.py"]),
]


def main():
    runs = RUNS + ([] if "--quick" in sys.argv else EQUIV)
    bad = []
    for name, cmd in runs:
        r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        last = [l for l in r.stdout.splitlines() if l.strip()][-1:] or [r.stderr.strip()[-200:]]
        ok = r.returncode == 0
        print(f"{'PASS' if ok else 'FAIL'}  {name:38s} {last[0][:110]}")
        if not ok:
            bad.append(name)
    print(f"\n{len(runs) - len(bad)}/{len(runs)} passed" + (f"; failed: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
