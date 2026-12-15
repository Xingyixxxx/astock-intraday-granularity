"""Cleaned tick parquet (tick_clean_out/YYYY/YYYYMMDD.parquet) -> compact per-trade model inputs.

    python -m astock2.tick_prep convert --years 2017 2018 --workers 4      # resumable, skips finished days
    python -m astock2.tick_prep convert --years 2024 --delete-source       # delete each source file after success
    python -m astock2.tick_prep build-ref                                  # after all days are converted
    python -m astock2.tick_prep check                                      # coverage vs calendar

Per trade (sorted by stock, original trade order within stock), parquet zstd:
    sid  u16  stock id (meta/stocks.csv)
    slot u8   0 = opening call (<09:30), 1..120 = 09:30..11:29 minute, 121..240 = 13:00..14:59, closing call -> 240
    dt   u8   round(16*log1p(ms since previous trade of the stock)), 0 for the first trade
    dp   i8   price change vs previous trade in ticks (0.01 yuan), clipped to +-127
    prel i16  round(1e4*log(price / exchange pre_close)) in bp
    lamt u8   round(13*(log(price*volume) - 2))           trade amount, log yuan
    side u8   bits 0-1: 1 buyer-initiated, 2 seller-initiated, 3 call auction, 0 unknown;
              bit 2: first fill of the aggressive order; bit 3: first fill of the passive order
    aggr u8   round(13*(log(cumulative amount of the aggressive order up to this trade) - 2))
    pas  u8   same for the passive order
Per stock-day stats (tick_stats/YYYY/YYYYMMDD.parquet): n, amount, median log trade amount,
p99 of log final aggressive / passive order amount.  `build-ref` turns them into tick_ref.npz [D, S, 3]:
trailing 20-trading-day means (including t, all known at t close) used to make order sizes relative per stock.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from astock2 import config

Q = 13.0
_G: dict = {}


def _init(data_root: str, threads: int, batch_rows: int = 15_000_000):
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    _G["batch_rows"] = batch_rows
    st = pl.read_csv(Path(data_root) / "meta" / "stocks.csv", schema_overrides={"code": pl.Utf8})
    _G["sidlut"] = dict(zip(st["code"].to_list(), st["sid"].to_list()))
    cal = pl.read_csv(Path(data_root) / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})
    _G["di"] = dict(zip(cal["date"].to_list(), cal["di"].to_list()))
    _G["pre"] = np.load(Path(data_root) / "daily" / "arrays.npz")["pre_close"]


def _q(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(np.round((np.log(x) - 2) * Q), 0, 255).astype(np.uint8)


def _order_cum(sid: np.ndarray, oid: np.ndarray, amt: np.ndarray, use: np.ndarray):
    """Cumulative amount of each order up to every trade (trade order within stock), first-fill flag,
    and the final amount of every order. Rows with use=False get cum=amt, first=True."""
    n = len(sid)
    cum = amt.copy()
    first = np.ones(n, dtype=bool)
    idx = np.flatnonzero(use)
    if len(idx) == 0:
        return cum, first, np.zeros(0), np.zeros(0, dtype=np.int64)
    key = (sid[idx] << 44) | oid[idx].astype(np.int64)
    o = np.argsort(key, kind="stable")          # stable => trade order kept inside each order
    ks, a = key[o], amt[idx][o]
    new = np.empty(len(ks), dtype=bool)
    new[0] = True
    new[1:] = ks[1:] != ks[:-1]
    cs = np.cumsum(a)
    start = np.flatnonzero(new)
    gid = np.cumsum(new) - 1
    base = (cs - a)[start]
    c_sorted = cs - base[gid]
    r = idx[o]
    cum[r] = c_sorted
    first[r] = new
    end = np.r_[start[1:], len(ks)] - 1
    return cum, first, cs[end] - base, ks[start] >> 44


SCHEMA = pa.schema([("sid", pa.uint16()), ("slot", pa.uint8()), ("dt", pa.uint8()), ("dp", pa.int8()), ("prel", pa.int16()),
                    ("lamt", pa.uint8()), ("side", pa.uint8()), ("aggr", pa.uint8()), ("pas", pa.uint8())])


def _batch(sid, t, px, vol, ask, bid, bs, pre_day):
    """Features for a set of whole stocks (rows grouped by stock, trade order inside each stock)."""
    n = len(sid)
    amt = px * vol
    ms = (t // 10_000_000) * 3_600_000 + (t // 100_000 % 100) * 60_000 + (t // 1000 % 100) * 1000 + t % 1000
    hm = (t // 10_000_000) * 60 + t // 100_000 % 100
    slot = np.select([t < 93_000_000, t < 113_000_000, t < 130_000_000, t < 150_000_000],
                     [0, np.clip(hm - 570 + 1, 1, 120), 120, np.clip(hm - 780 + 121, 121, 240)], 240).astype(np.uint8)
    auction = (t < 93_000_000) | (t >= 150_000_000)
    del hm
    s2 = np.where(auction, 3, bs).astype(np.uint8)
    segf = np.ones(n, dtype=bool)
    segf[1:] = sid[1:] != sid[:-1]
    seg_start = np.flatnonzero(segf)
    seg_id = np.cumsum(segf) - 1
    dms = np.diff(ms, prepend=ms[0]).astype(np.float64)
    dms[segf] = 0
    dt = np.clip(np.round(np.log1p(np.clip(dms, 0, None)) * 16), 0, 255).astype(np.uint8)
    del dms, ms
    dpx = np.diff(px, prepend=px[0]) * 100
    dpx[segf] = 0
    dp = np.clip(np.round(dpx), -127, 127).astype(np.int8)
    del dpx
    pre = pre_day[sid].astype(np.float64)
    pre = np.where(np.isfinite(pre) & (pre > 0), pre, px[seg_start][seg_id])
    prel = np.clip(np.round(np.log(px / pre) * 1e4), -32000, 32000).astype(np.int16)
    del pre
    cont = (s2 == 1) | (s2 == 2)
    aid = np.where(s2 == 1, bid, np.where(s2 == 2, ask, 0))
    acum, af, a_fin, a_sid = _order_cum(sid, aid, amt, cont & (aid > 0))
    del aid
    pid = np.where(s2 == 1, ask, np.where(s2 == 2, bid, 0))
    pcum, pf, p_fin, p_sid = _order_cum(sid, pid, amt, cont & (pid > 0))
    del pid
    side = (s2 + 4 * (af & cont) + 8 * (pf & cont)).astype(np.uint8)
    tbl = pa.table({"sid": sid.astype(np.uint16), "slot": slot, "dt": dt, "dp": dp, "prel": prel, "lamt": _q(amt),
                    "side": side, "aggr": _q(acum), "pas": _q(pcum)}, schema=SCHEMA)
    with np.errstate(divide="ignore"):
        st = (pl.DataFrame({"sid": sid, "v": np.log(amt), "amt": amt}).group_by("sid")
              .agg(pl.len().alias("n"), pl.col("amt").sum().alias("amount"), pl.col("v").median().alias("med_lamt"))
              .join(pl.DataFrame({"sid": a_sid, "v": np.log(a_fin)}).group_by("sid").agg(pl.col("v").quantile(0.99).alias("p99_aggr")),
                    on="sid", how="left")
              .join(pl.DataFrame({"sid": p_sid, "v": np.log(p_fin)}).group_by("sid").agg(pl.col("v").quantile(0.99).alias("p99_pass")),
                    on="sid", how="left"))
    return tbl, st


def convert_day(task) -> tuple[str, str, int, float, str]:
    date, src, dst, sdst, delete = task
    t0 = time.time()
    try:
        if os.path.exists(dst) and os.path.exists(sdst):
            return date, "skip", 0, 0.0, ""
        di = _G["di"].get(date)
        if di is None:
            return date, "no_calendar", 0, 0.0, ""
        tbl = pq.read_table(src, columns=["code", "time", "bs_flag", "price", "volume", "ask_order_id", "bid_order_id"],
                            read_dictionary=["code", "bs_flag"])
        lut_code = _G["sidlut"]

        def dict_map(table, col, f, fill, dtype):
            parts = []
            for ch in table.column(col).chunks:
                vals = ch.dictionary.to_pylist()
                lut = np.array([f(v) for v in vals] + [fill], dtype=dtype)
                parts.append(lut[ch.indices.fill_null(len(vals)).to_numpy(zero_copy_only=False)])
            return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)

        sid_all = dict_map(tbl, "code", lambda v: lut_code.get(v, -1), -1, np.int32)
        bs_all = dict_map(tbl, "bs_flag", lambda v: {"B": 1, "S": 2}.get((v or "").strip(), 0), 0, np.uint8)
        cols = {}
        for c in ("time", "price", "volume", "ask_order_id", "bid_order_id"):
            cols[c] = tbl.column(c).fill_null(0).to_numpy()
            tbl = tbl.drop_columns([c])
        del tbl
        pa.default_memory_pool().release_unused()
        keep = np.flatnonzero(sid_all >= 0)
        order = keep[np.argsort(sid_all[keep], kind="stable")]  # group by stock, source (time) order kept
        del keep
        sid_sorted = sid_all[order]
        n = len(order)
        nb = max(1, -(-n // _G["batch_rows"]))
        cuts = sorted({0, n} | {int(np.searchsorted(sid_sorted, sid_sorted[k * n // nb], "left")) for k in range(1, nb)})
        pre_day = _G["pre"][di]
        for p in (dst, sdst):
            os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = dst + ".tmp"
        stats = []
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", compression_level=3) as w:
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b <= a:
                    continue
                o = order[a:b]
                tb, st = _batch(sid_sorted[a:b].astype(np.int64), cols["time"][o].astype(np.int64),
                                cols["price"][o].astype(np.float64), cols["volume"][o].astype(np.float64),
                                cols["ask_order_id"][o].astype(np.int64), cols["bid_order_id"][o].astype(np.int64),
                                bs_all[o], pre_day)
                w.write_table(tb, row_group_size=4_000_000)
                stats.append(st)
                del tb
        os.replace(tmp, dst)
        pl.concat(stats).sort("sid").write_parquet(sdst + ".tmp")
        os.replace(sdst + ".tmp", sdst)
        if delete:
            os.remove(src)
        return date, "ok", n, time.time() - t0, ""
    except Exception as e:  # keep going; logged in tick_prep_manifest.csv
        return date, "error", 0, time.time() - t0, repr(e)[:300]


def _paths(cfg):
    p = cfg["paths"]
    return Path(p["data_root"]), Path(p["tick_src_root"]), Path(p["tick_root"])


def cmd_convert(cfg, years, workers, threads, delete, limit, batch_rows=15_000_000):
    data_root, src_root, out_root = _paths(cfg)
    tasks = []
    for ydir in sorted(src_root.iterdir()):
        if not ydir.is_dir() or not ydir.name.isdigit() or (years and int(ydir.name) not in years):
            continue
        for f in sorted(ydir.glob("*.parquet")):
            d = f.stem
            tasks.append((d, str(f), str(out_root / d[:4] / f"{d}.parquet"),
                          str(out_root.parent / "tick_stats" / d[:4] / f"{d}.parquet"), delete))
    if limit:
        tasks = tasks[:limit]
    print(f"{len(tasks)} source days under {src_root} -> {out_root} (workers={workers}, threads={threads})", flush=True)
    man = out_root / "tick_prep_manifest.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    new = not man.exists()
    mf = open(man, "a", buffering=1)
    if new:
        mf.write("date,status,n_trades,seconds,error\n")
    t0, done, n_tr = time.time(), 0, 0
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(data_root), threads, batch_rows)) as pool:
        for date, status, n, sec, err in pool.imap(convert_day, tasks, chunksize=1):
            done += 1
            n_tr += n
            if status != "skip":
                mf.write(f"{date},{status},{n},{sec:.1f},{err}\n")
            el = time.time() - t0
            if status == "error":
                print(f"  ERROR {date}: {err}", flush=True)
            if done % 10 == 0 or done == len(tasks):
                print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(tasks)} last={date} {status} "
                      f"{n_tr / 1e9:.2f}bn trades, {el / 60:.1f}m elapsed, eta {(len(tasks) - done) * el / done / 60:.1f}m", flush=True)


def cmd_build_ref(cfg, window: int = 20):
    data_root, _, out_root = _paths(cfg)
    cal = pl.read_csv(data_root / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})
    dates = cal["date"].to_list()
    S = pl.read_csv(data_root / "meta" / "stocks.csv").height
    D = len(dates)
    vals = np.full((D, S, 3), np.nan, dtype=np.float32)
    sroot = out_root.parent / "tick_stats"
    n = 0
    for i, d in enumerate(dates):
        p = sroot / d[:4] / f"{d}.parquet"
        if not p.exists():
            continue
        s = pl.read_parquet(p)
        sid = s["sid"].to_numpy().astype(np.int64)
        vals[i, sid, 0] = s["med_lamt"].to_numpy()
        vals[i, sid, 1] = s["p99_aggr"].fill_null(np.nan).to_numpy()
        vals[i, sid, 2] = s["p99_pass"].fill_null(np.nan).to_numpy()
        n += 1
    # trailing mean over the last `window` days with data (including t), per stock and channel
    ok = np.isfinite(vals)
    v0 = np.where(ok, vals, 0.0)
    cs = np.cumsum(v0, axis=0, dtype=np.float64)
    cc = np.cumsum(ok, axis=0)
    cs_l = np.concatenate([np.zeros((window, S, 3)), cs[:-window]], 0) if D > window else np.zeros_like(cs)
    cc_l = np.concatenate([np.zeros((window, S, 3)), cc[:-window]], 0) if D > window else np.zeros_like(cc)
    cnt = cc - cc_l
    ref = np.where(cnt > 0, (cs - cs_l) / np.maximum(cnt, 1), np.nan).astype(np.float32)
    # fall back to the same day's own value, then to cross-sectional medians
    ref = np.where(np.isfinite(ref), ref, vals)
    med = np.nanmedian(np.where(np.isfinite(ref), ref, np.nan), axis=1, keepdims=True)
    ref = np.where(np.isfinite(ref), ref, np.nan_to_num(med, nan=np.array([9.0, 13.0, 13.0])[None, None, :]))
    np.savez(out_root / "tick_ref.npz", ref=ref.astype(np.float16), days_with_stats=np.int32(n))
    print(f"tick_ref.npz: {n} days with stats, shape {ref.shape}")


def cmd_check(cfg):
    data_root, src_root, out_root = _paths(cfg)
    cal = pl.read_csv(data_root / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})["date"].to_list()
    have = {f.stem for f in out_root.glob("*/*.parquet")}
    src = {f.stem for f in src_root.glob("*/*.parquet")} if src_root.exists() else set()
    for y in sorted({d[:4] for d in cal}):
        days = [d for d in cal if d[:4] == y]
        print(f"{y}: calendar {len(days):3d} | compact {sum(d in have for d in days):3d} | source parquet {sum(d in src for d in days):3d}")
    size = sum(f.stat().st_size for f in out_root.glob("*/*.parquet")) / 1e9
    print(f"compact total {size:.1f} GB; tick_ref.npz {'present' if (out_root / 'tick_ref.npz').exists() else 'MISSING'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "build-ref", "check"])
    ap.add_argument("--exp", default="tick")
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--delete-source", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-rows", type=int, default=15_000_000, help="trades per processing batch (memory knob)")
    a = ap.parse_args()
    cfg = config.load(a.exp)
    if a.cmd == "convert":
        cmd_convert(cfg, a.years, a.workers, a.threads, a.delete_source, a.limit, a.batch_rows)
    elif a.cmd == "build-ref":
        cmd_build_ref(cfg)
    else:
        cmd_check(cfg)


if __name__ == "__main__":
    main()
