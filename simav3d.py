"""Deprecated CLI entry point shim — use `simav_axisimetrico.py` instead."""
import sys
from simav_axisimetrico import main as _main

def main(argv=None) -> int:
    print("DEPRECATION NOTICE: 'simav3d.py' has been renamed to 'simav_axisimetrico.py'.", file=sys.stderr)
    return _main(argv)

if __name__ == "__main__":
    raise SystemExit(main())
