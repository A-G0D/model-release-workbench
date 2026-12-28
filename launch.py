#!/usr/bin/env python3
"""Portable launcher: runs workbench.main() with this script's directory as the base.

Usage: python launch.py      (stop with Ctrl-C)
MIT License - Copyright (c) 2026 Project contributors
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_PY = (3, 12)


def run():
    if sys.version_info < MIN_PY:
        sys.stderr.write("launch.py: Python %d.%d or newer is required (found %s)\n"
                         % (MIN_PY + (sys.version.split()[0],)))
        return 2
    # Make start-up independent of the caller's working directory.
    os.chdir(HERE)
    if str(HERE) not in sys.path[:1]:
        sys.path.insert(0, str(HERE))
    try:
        import workbench
    except ImportError as exc:
        sys.stderr.write("launch.py: cannot import workbench from %s: %s\n" % (HERE, exc))
        return 2
    try:
        rc = workbench.main()
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(run())
