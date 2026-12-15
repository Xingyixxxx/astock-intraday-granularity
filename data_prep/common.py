"""Shared paths and helpers for the Mac-side data preparation (XY raw drive -> YF output drive).

Raw files are read-only. Everything is written under OUT_ROOT (default /Volumes/YF/astock_v2_data),
which is the folder that gets uploaded to Quark and downloaded on AutoDL.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import polars as pl

RAW_ROOT = Path(os.environ.get("ASTOCK_RAW", "/Volumes/XY/A股数据"))
# 2026-01-05..2026-07-24 1d_price files on XY were overwritten by margin data (134 files). The v1 derived
# panel below was built before that and matches 1d_price exactly on every overlapping day (2025 and
# 2026-07-27..2026-09-11), so it is used to patch the broken days.
PATCH_2026 = Path(os.environ.get("ASTOCK_PATCH_2026",
                                 "/Volumes/XY/stock_research_derived/clean_daily/y2026/daily_panel.parquet"))
OUT_ROOT = Path(os.environ.get("ASTOCK_OUT", "/Volumes/YF/astock_v2_data"))

INDEX_MAIN = RAW_ROOT / "指数数据/指数数据更新至2026.9.11/index_daily"
INDEX_INCR = RAW_ROOT / "指数数据/指数数据（增量数据9.14-9.18）/index_daily.parquet"

READ_START = "20160601"   # warm-up for 60-day features before the first training date (2017-02)
READ_END = "20260918"     # last day with 1d_price / 1m_price on XY

A_PREFIXES = ["000", "001", "002", "003", "300", "301", "302", "600", "601", "603", "605", "688", "689"]
MARKET_INDEX = "000300.SH"
HORIZONS = (5, 20)

# 241-slot intraday grid (verified on 1m files and on tick data, see PLAN.md):
# slot 0 = 09:30 bar (opening call auction print), slots 1..120 = 09:31..11:30, slots 121..240 = 13:01..15:00
N_SLOTS_1M = 241
N_SLOTS_5M = 49
BAR_CHANNELS = ["ret", "hi", "lo", "oc", "vshare", "vrel", "mask"]


def out(sub: str) -> Path:
    p = OUT_ROOT / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def is_sidecar(p: Path) -> bool:
    return p.name.startswith(".")


def day_files(product_dir: str, start: str, end: str) -> list[tuple[str, Path]]:
    base = RAW_ROOT / product_dir
    res = []
    for ydir in sorted(base.iterdir()):
        if is_sidecar(ydir) or not ydir.is_dir() or not ydir.name.isdigit():
            continue
        if ydir.name < start[:4] or ydir.name > end[:4]:
            continue
        for f in sorted(ydir.iterdir()):
            if is_sidecar(f) or f.suffix != ".parquet":
                continue
            if start <= f.stem <= end:
                res.append((f.stem, f))
    return res


def read_calendar(start: str, end: str) -> list[str]:
    cal = pl.read_parquet(RAW_ROOT / "A股日线/calendar.parquet")
    return cal.filter((pl.col("date") >= start) & (pl.col("date") <= end))["date"].sort().to_list()


def a_share_mask(code: pl.Expr) -> pl.Expr:
    return (code.str.ends_with(".SH") | code.str.ends_with(".SZ")) & code.str.slice(0, 3).is_in(A_PREFIXES)


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


class Timer:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {self.name} ...", flush=True)
        return self

    def __exit__(self, *a):
        print(f"[{time.strftime('%H:%M:%S')}] {self.name} done ({time.time() - self.t0:.0f}s)", flush=True)
