"""Data stores used by the trainer.

DailyStore : dense [D, S] / [D, S, F] arrays from astock_v2_data/daily (kept on the training device).
BarStore   : per-day 5m / 1m bar tensors (bars_5m|bars_1m/YYYY/YYYYMMDD.npz), optionally held in RAM.
TickStore  : per-day compact tick files (tick_compact/YYYY/YYYYMMDD.parquet) + tick_ref.npz, streamed.
DayLoader  : background-thread prefetch over a known sequence of days.
"""

from __future__ import annotations

import collections
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# ----------------------------------------------------------------------------------------------- daily


class DailyStore:
    def __init__(self, data_root: str | Path, device: torch.device, horizons=(5, 20), drop: list[str] | None = None):
        root = Path(data_root)
        import json

        import polars as pl

        cal = pl.read_csv(root / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})
        self.dates: list[str] = cal["date"].to_list()
        self.di = {d: i for i, d in enumerate(self.dates)}
        st = pl.read_csv(root / "meta" / "stocks.csv", schema_overrides={"code": pl.Utf8})
        self.codes: list[str] = st["code"].to_list()
        self.sid = {c: i for i, c in enumerate(self.codes)}
        meta = json.loads((root / "daily" / "features.json").read_text(encoding="utf-8"))
        self.feature_names = [f["name"] for f in meta["features"]]
        self.D, self.S = len(self.dates), len(self.codes)
        X = np.load(root / "daily" / "X_daily.npy", mmap_mode="r")
        assert X.shape[:2] == (self.D, self.S), (X.shape, self.D, self.S)
        # data.drop_features: name prefixes to leave out, e.g. ["m_"] (market-level features, equal for every stock)
        keep = [i for i, n in enumerate(self.feature_names) if not any(n.startswith(p) for p in (drop or []))]
        self.feature_names = [self.feature_names[i] for i in keep]
        self.F = len(keep)
        self.device = device
        Xa = np.array(X) if len(keep) == X.shape[2] else np.ascontiguousarray(X[:, :, keep])
        self.X = torch.from_numpy(Xa).to(device)                              # float16 [D,S,F]
        a = np.load(root / "daily" / "arrays.npz")
        t = lambda k, dt=None: torch.from_numpy(a[k] if dt is None else a[k].astype(dt)).to(device)  # noqa: E731
        self.in_grid = t("in_grid")
        self.eligible = t("eligible")
        self.y = {}
        self.end = {}
        for h in horizons:
            self.y[f"y_raw_{h}"] = t(f"y_raw_{h}")
            self.y[f"y_cs_{h}"] = t(f"y_cs_{h}")
            self.end[h] = t(f"end_{h}", np.int32)
        self.pre_close = a["pre_close"]  # numpy, only used by tick prep

    def first_on_or_after(self, d: str) -> int:
        import bisect
        return bisect.bisect_left(self.dates, str(d))

    def last_on_or_before(self, d: str) -> int:
        import bisect
        return bisect.bisect_right(self.dates, str(d)) - 1


# ----------------------------------------------------------------------------------------------- bars


@dataclass
class BarDay:
    sid: torch.Tensor   # [N] long
    X: torch.Tensor     # [N, L, 7] float16


class BarStore:
    """bars_<res>/YYYY/YYYYMMDD.npz; `ram=True` keeps every loaded day in host memory (1m all years ~40 GB)."""

    def __init__(self, data_root: str | Path, res: str, dates: list[str], ram: bool = True, threads: int = 8,
                 cache: str | Path | None = None):
        self.root = Path(data_root) / f"bars_{res}"
        self.dates = dates
        self.ram = ram
        self.mem: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.threads = threads
        self.L = 241 if res == "1m" else 49
        # shared uncompressed cache (astock2.barcache): one memmap read by every process, so several runs can share
        # the host RAM (page cache / tmpfs) instead of each holding its own decompressed copy
        self.shared = None
        if cache:
            xp, ip = Path(cache) / f"X_{res}.npy", Path(cache) / f"index_{res}.npz"
            if xp.exists() and ip.exists():
                ix = np.load(ip)
                assert len(ix["off"]) == len(dates) + 1, "bar cache built for another calendar"
                self.shared = (np.load(xp, mmap_mode="r"), ix["sid"], ix["off"])
                self.ram = False
                print(f"  [bars] shared cache {xp} ({self.shared[0].shape[0]:,} stock-days)", flush=True)

    def _path(self, di: int) -> Path:
        d = self.dates[di]
        return self.root / d[:4] / f"{d}.npz"

    def _read(self, di: int):
        if self.shared is not None:
            X, sid, off = self.shared
            a, b = int(off[di]), int(off[di + 1])
            return (sid[a:b].astype(np.int64), np.ascontiguousarray(X[a:b])) if b > a else None
        p = self._path(di)
        if not p.exists():
            return None
        z = np.load(p)
        return z["sid"].astype(np.int64), z["X"]

    def ensure(self, dis) -> None:
        if not self.ram:
            return
        need = [d for d in sorted(set(int(x) for x in dis)) if d not in self.mem]
        if not need:
            return
        with ThreadPoolExecutor(self.threads) as ex:
            for d, r in zip(need, ex.map(self._read, need)):
                if r is not None:
                    self.mem[d] = r
        gb = sum(x.nbytes for _, x in self.mem.values()) / 1e9
        print(f"  [bars] in RAM: {len(self.mem)} days, {gb:.1f} GB", flush=True)

    def load_host(self, di: int):
        if di in self.mem:
            return self.mem[di]
        r = self._read(di)
        if r is not None and self.ram:
            self.mem[di] = r
        return r

    def to_device(self, host, device) -> BarDay | None:
        if host is None:
            return None
        sid, X = host
        return BarDay(torch.from_numpy(sid).to(device, non_blocking=True),
                      torch.from_numpy(X).to(device, non_blocking=True))


# ----------------------------------------------------------------------------------------------- ticks

TICK_COLS = ["sid", "slot", "dt", "dp", "prel", "lamt", "side", "aggr", "pas"]


@dataclass
class TickDay:
    seg_sid: torch.Tensor    # [n_seg] long, stock id of each segment (sorted)
    seg_start: torch.Tensor  # [n_seg + 1] long offsets into the trade arrays
    cols: dict               # name -> tensor [n_trades]
    n: int
    ref: torch.Tensor        # [n_seg, 3] float32: ref log trade amount, ref log aggr p99, ref log pass p99


class TickStore:
    def __init__(self, tick_root: str | Path, dates: list[str], n_stocks: int):
        self.root = Path(tick_root)
        self.dates = dates
        ref_p = self.root / "tick_ref.npz"
        if not ref_p.exists():
            raise FileNotFoundError(f"{ref_p} missing: run `python -m astock2.tick_prep --build-ref` first")
        z = np.load(ref_p)
        self.ref = z["ref"]          # float16 [D, S, 3]
        assert self.ref.shape[0] == len(dates) and self.ref.shape[1] == n_stocks

    def _path(self, di: int) -> Path:
        d = self.dates[di]
        return self.root / d[:4] / f"{d}.parquet"

    def load_host(self, di: int):
        import pyarrow.parquet as pq

        p = self._path(di)
        if not p.exists():
            return None
        t = pq.read_table(p, columns=TICK_COLS, use_threads=True)
        cols = {c: t.column(c).to_numpy() for c in TICK_COLS}
        sid = cols.pop("sid")
        if len(sid) == 0:
            return None
        b = np.flatnonzero(np.diff(sid)) + 1
        seg_start = np.concatenate([[0], b, [len(sid)]]).astype(np.int64)
        seg_sid = sid[seg_start[:-1]].astype(np.int64)
        ref = self.ref[di, seg_sid].astype(np.float32)
        pin = torch.cuda.is_available()
        out = {k: (torch.from_numpy(np.ascontiguousarray(v)).pin_memory() if pin else torch.from_numpy(np.ascontiguousarray(v)))
               for k, v in cols.items()}
        return seg_sid, seg_start, out, len(sid), ref

    def to_device(self, host, device) -> TickDay | None:
        if host is None:
            return None
        seg_sid, seg_start, cols, n, ref = host
        return TickDay(torch.from_numpy(seg_sid).to(device), torch.from_numpy(seg_start).to(device),
                       {k: v.to(device, non_blocking=True) for k, v in cols.items()}, n,
                       torch.from_numpy(ref).to(device))


# ----------------------------------------------------------------------------------------------- loader


class DayLoader:
    """Iterate host-side loads of a known day sequence in a background thread (bounded queue), in order.
    `workers` > 1 reads that many days concurrently: one tick day of 2025 size takes ~3 s to decode and pin on one
    thread (the GPU needs ~1 s for it without grad), three threads bring that to ~1 s/day."""

    def __init__(self, store, days: list[int], prefetch: int = 3, workers: int = 1):
        self.store, self.days = store, list(days)
        self.workers = max(int(workers), 1)
        self.q: queue.Queue = queue.Queue(maxsize=max(prefetch, 1))
        self.th = threading.Thread(target=self._work, daemon=True)
        self._stop = False
        self.th.start()

    def _work(self):
        if self.workers == 1:
            for d in self.days:
                if self._stop:
                    break
                try:
                    r = self.store.load_host(d)
                except Exception as e:  # surfaced in the main thread
                    self.q.put((d, e))
                    return
                self.q.put((d, r))
            self.q.put(None)
            return
        with ThreadPoolExecutor(self.workers) as ex:
            pending: collections.deque = collections.deque()
            it = iter(self.days)
            while not self._stop:
                while len(pending) < self.workers:  # keep `workers` reads in flight, hand them over in order
                    d = next(it, None)
                    if d is None:
                        break
                    pending.append((d, ex.submit(self.store.load_host, d)))
                if not pending:
                    break
                d, f = pending.popleft()
                try:
                    r = f.result()
                except Exception as e:  # surfaced in the main thread
                    for _, g in pending:
                        g.cancel()
                    self.q.put((d, e))
                    return
                self.q.put((d, r))
            for _, g in pending:
                g.cancel()
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            d, r = item
            if isinstance(r, Exception):
                raise r
            yield d, r

    def close(self):
        self._stop = True
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass


def device_auto(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and os.environ.get("ASTOCK_MPS", "0") == "1":
        return torch.device("mps")
    return torch.device("cpu")
