"""Build the shared uncompressed bar cache read by BarStore (data.bar_cache), so that several training processes
share one copy of the bars in host RAM instead of each decompressing its own (~35 GB for 1m, all years).

    python -m astock2.barcache --res 1m 5m                 # -> /dev/shm/astock_bars/{X_1m.npy, index_1m.npz, ...}
    python -m astock2.barcache --res 1m --out /root/autodl-tmp/bar_cache

/dev/shm is RAM (lost on reboot; rebuild takes a few minutes). Writes to a temp name and renames when complete.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from astock2 import config


def build(data_root: Path, res: str, out: Path, workers: int) -> None:
    dates = pl.read_csv(data_root / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})["date"].to_list()
    root = data_root / f"bars_{res}"
    paths = [root / d[:4] / f"{d}.npz" for d in dates]
    L = 241 if res == "1m" else 49

    def n_of(p: Path) -> int:
        if not p.exists():
            return 0
        with np.load(p) as z:
            return int(z["sid"].shape[0])

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        counts = np.array(list(ex.map(n_of, paths)), dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(counts)])
    out.mkdir(parents=True, exist_ok=True)
    xp, tmp = out / f"X_{res}.npy", out / f"X_{res}.npy.tmp"
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(int(off[-1]), L, 7))
    sid = np.zeros(int(off[-1]), dtype=np.int32)
    print(f"{res}: {int(off[-1]):,} stock-days, {X.nbytes / 1e9:.1f} GB", flush=True)

    def fill(i: int) -> None:
        if counts[i] == 0:
            return
        with np.load(paths[i]) as z:
            a, b = off[i], off[i + 1]
            X[a:b] = z["X"]
            sid[a:b] = z["sid"]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fill, range(len(paths))))
    X.flush()
    np.savez(out / f"index_{res}.npz", sid=sid, off=off)
    os.replace(tmp, xp)
    print(f"{res}: done in {time.time() - t0:.0f}s -> {xp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", nargs="+", default=["1m", "5m"])
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cfg = config.load("i5")
    out = Path(a.out or cfg["data"]["bar_cache"])
    for r in a.res:
        build(Path(cfg["paths"]["data_root"]), r, out, a.workers)


if __name__ == "__main__":
    main()
