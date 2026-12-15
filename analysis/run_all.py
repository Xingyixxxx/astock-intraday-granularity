"""Run every analysis module in order (CPU only, about 5 minutes on a laptop; the first run also builds the caches in
data/derived/). Usage:

    uv run python -m analysis.run_all            # everything
    uv run python -m analysis.run_all a02 a04    # selected modules
"""

from __future__ import annotations

import importlib
import sys
import time

MODULES = ["a01_predictability", "a02_deciles", "a03_factors", "a04_portfolio", "a05_signal", "a06_regimes", "a07_explain"]


def main():
    want = sys.argv[1:]
    for name in MODULES:
        if want and not any(name.startswith(w) for w in want):
            continue
        t0 = time.time()
        print(f"== {name}")
        importlib.import_module(f"analysis.{name}").main()
        print(f"   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
