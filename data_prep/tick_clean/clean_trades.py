"""Keep individual Shanghai/Shenzhen A-share executions; one input row remains one output row."""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

# These aliases describe this vendor export, not the native exchange feed.
COLUMNS = {
    "code": ("wind_code", "万得代码"),
    "date": ("date", "自然日"),
    "time": ("time", "时间"),
    "trade_id": ("trade_id", "成交编号"),
    "trade_code": ("trade_code", "成交代码"),
    "bs_flag": ("bs_flag", "BS标志"),
    "price": ("price", "成交价格"),
    "volume": ("volume", "成交数量"),
    "ask_order_id": ("ask_order_id", "叫卖序号"),
    "bid_order_id": ("bid_order_id", "叫买序号"),
}
A_SHARE_RE = r"^(60\d{4}\.SH|68[89]\d{3}\.SH|00[0-3]\d{3}\.SZ|30[0-2]\d{3}\.SZ)$"
SCHEMA = pa.schema([
    ("code", pa.large_string()), ("date", pa.uint32()), ("time", pa.uint32()),
    ("trade_id", pa.uint64()), ("bs_flag", pa.large_string()),
    ("price", pa.float64()), ("volume", pa.uint64()),
    ("ask_order_id", pa.uint64()), ("bid_order_id", pa.uint64()),
])
LOG_FIELDS = ["date", "status", "n_raw", "n_non_stock", "n_cancel", "n_invalid", "n_output",
              "seconds", "source", "error"]


def clean_batch(df: pl.DataFrame, date: str) -> tuple[pl.DataFrame, dict]:
    """Filter rows and standardize columns. No grouping, sorting, deduplication or inferred signals."""
    df = df.with_columns(
        pl.col("code").cast(pl.String).str.strip_chars(" \t\r\n\x00").str.to_uppercase(),
        pl.col("trade_code").cast(pl.String).fill_null("").str.strip_chars(" \t\r\n\x00").str.to_uppercase(),
        pl.col("bs_flag").cast(pl.String).fill_null("").str.strip_chars(" \t\r\n\x00").str.to_uppercase(),
    )
    n_raw = df.height
    df = df.filter(pl.col("code").str.contains(A_SHARE_RE))
    n_stock = df.height
    # C is this archive's Shenzhen cancellation code; 4 is the native-feed equivalent.
    trade_code = df["trade_code"]
    # Shanghai exports also use A for executions and the literal 0x00 for a blank code.
    known_code = trade_code.is_in(["", "0", "F", "C", "4"]) | (
        df["code"].str.ends_with(".SH") & trade_code.is_in(["A", "0X00"])
    )
    if not known_code.all():
        examples = df.filter(~known_code).select("code", "trade_code").unique().head(5).rows()
        raise ValueError(f"unrecognized trade_code (stock, flag): {examples!r}")
    df = df.filter(~pl.col("trade_code").is_in(["C", "4"]))
    n_execution = df.height
    p, v = pl.col("price").cast(pl.Float64), pl.col("volume").cast(pl.Float64)
    t = pl.col("time").cast(pl.Int64)
    valid = (p.is_finite() & (p > 0) & v.is_finite() & (v > 0) & (v == v.floor())
             & (t >= 0) & (t < 240_000_000) & ((t // 100_000) % 100 < 60)
             & ((t // 1_000) % 100 < 60))
    df = df.filter(valid)
    if df["date"].null_count() or not (df["date"].cast(pl.UInt32) == int(date)).all():
        raise ValueError(f"source date does not match folder date {date}")
    if not df["bs_flag"].is_in(["", "N", "B", "S"]).all():
        raise ValueError("unrecognized bs_flag; expected B/S/N or blank")
    stats = {"n_raw": n_raw, "n_non_stock": n_raw - n_stock, "n_cancel": n_stock - n_execution,
             "n_invalid": n_execution - df.height, "n_output": df.height}
    result = df.select(
        "code", pl.col("date").cast(pl.UInt32), pl.col("time").cast(pl.UInt32),
        pl.col("trade_id").cast(pl.UInt64),
        pl.when(pl.col("bs_flag") == "").then(pl.lit("N")).otherwise(pl.col("bs_flag")).alias("bs_flag"),
        (pl.col("price").cast(pl.Float64) / 10_000).alias("price"),
        pl.col("volume").cast(pl.UInt64),
        pl.col("ask_order_id").cast(pl.UInt64), pl.col("bid_order_id").cast(pl.UInt64),
    )
    return result, stats


def process_day(source: str, date: str, out: str, batch_rows: int, threads: int) -> dict:
    start = time.perf_counter()
    rec = {"date": date, "status": "ok", "source": source}
    target = Path(out) / date[:4] / f"{date}.parquet"
    tmp = target.with_suffix(".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        pa.set_cpu_count(threads)
        with pq.ParquetFile(source) as pf:
            mapping = {}
            for canonical, aliases in COLUMNS.items():
                found = next((n for n in aliases if n in pf.schema_arrow.names), None)
                if found is None:
                    raise ValueError(f"missing column {canonical}; expected {aliases}")
                mapping[found] = canonical
            with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", compression_level=3,
                                  use_dictionary=["code", "bs_flag"]) as writer:
                for batch in pf.iter_batches(batch_size=batch_rows, columns=list(mapping), use_threads=True):
                    df, counts = clean_batch(pl.from_arrow(batch).rename(mapping), date)
                    for key, value in counts.items():
                        rec[key] = rec.get(key, 0) + value
                    writer.write_table(df.to_arrow().cast(SCHEMA))
            if rec.get("n_raw", 0) != pf.metadata.num_rows:
                raise ValueError("read row count differs from input metadata")
        os.replace(tmp, target)
    except Exception as exc:  # noqa: BLE001 - record the failed day and continue other dates
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}")
        tmp.unlink(missing_ok=True)
    rec["seconds"] = round(time.perf_counter() - start, 2)
    return rec


def find_days(root: Path, start: str, end: str) -> list[tuple[str, Path]]:
    days = {}
    for path in root.rglob("逐笔成交.parquet"):
        date = path.parent.name
        if len(date) == 8 and date.isdigit() and start <= date <= end:
            if date in days:
                raise ValueError(f"duplicate date {date}: {days[date]} and {path}")
            days[date] = path
    return sorted(days.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", default="00000000", help="inclusive YYYYMMDD")
    parser.add_argument("--end", default="99999999", help="inclusive YYYYMMDD")
    parser.add_argument("--workers", type=int, default=4, help="parallel days")
    parser.add_argument("--threads", type=int, default=4, help="threads per worker")
    parser.add_argument("--batch-rows", type=int, default=500_000, help="rows read at once; does not merge trades")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.root.is_dir() or args.start > args.end:
        parser.error("check input directory and date range")
    if min(args.workers, args.threads, args.batch_rows) < 1:
        parser.error("workers, threads and batch-rows must be positive")
    days = find_days(args.root, args.start, args.end)
    if not days:
        parser.error("no <YYYYMMDD>/逐笔成交.parquet files found")
    todo = [(d, p) for d, p in days if args.overwrite or not (args.out / d[:4] / f"{d}.parquet").exists()]
    print(f"Found {len(days)} days; {len(todo)} to clean", flush=True)
    if not todo:
        return
    # Spawned workers import Polars after inheriting this setting (also works on Windows).
    os.environ["POLARS_MAX_THREADS"] = str(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "manifest.csv"
    new_file = not log.exists() or log.stat().st_size == 0
    errors = 0
    with log.open("a", newline="", encoding="utf-8") as handle, ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        jobs = [pool.submit(process_day, str(p), d, str(args.out), args.batch_rows, args.threads) for d, p in todo]
        for job in as_completed(jobs):
            rec = job.result()
            writer.writerow(rec)
            handle.flush()
            errors += rec["status"] != "ok"
            detail = rec.get("error", f"{rec.get('n_output', 0):,} trades")
            print(f"{rec['date']} {rec['status']} {rec['seconds']}s {detail}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
