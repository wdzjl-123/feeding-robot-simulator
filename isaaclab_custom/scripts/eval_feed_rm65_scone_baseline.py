#!/usr/bin/env python
"""Compatibility wrapper for the SCONE baseline script."""

from __future__ import annotations

from pathlib import Path
import runpy


def main() -> None:
    target = Path(__file__).resolve().parent / "baselines" / "scone" / "eval_feed_rm65_scone_baseline.py"
    if not target.is_file():
        raise FileNotFoundError(f"Expected SCONE baseline script at: {target}")
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
