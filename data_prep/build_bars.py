"""1-minute vendor bars -> per-day model tensors for I1 (241 bars) and I5 (49 bars).

Run after build_daily (Mac, ~30-60 min, resumable; already written days are skipped):
    uv run python -m data_prep.build_bars --workers 6

Outputs (one file per trading day, all A shares with 1m data that day):
    bars_1m/YYYY/YYYYMMDD.npz   X float16 [N, 241, 7], sid int32 [N]
    bars_5m/YYYY/YYYYMMDD.npz   X float16 [N,  49, 7], sid int32 [N]

Grid: slot 0 = vendor 09:30 bar (opening call auction print + first seconds), slots 1..120 = 09:31..11:30,
121..240 = 13:01..15:00 (15:00 bar includes the closing call auction). Post-15:00 bars (2025+, STAR/ChiNext
after-hours fixed-price trading) are dropped. 5-minute bars are aggregated from the 1-minute grid
(bar 0 = slot 0, bar k = slots 5k-4..5k), which is the same convention as the vendor 5m files and avoids the
vendor's missing 09:30 5m bar after 2026-07-31.

Channels (percent units for returns):
    ret    = 100*log(C_k / C_{k-1}); C_{-1} = exchange pre_close of the day (ex-rights adjusted)
    hi, lo = 100*log(H/C), 100*log(L/C);  oc = 100*log(C/O)
    vshare = V_k / sum(V)
    vrel   = log1p(A_k / (hist_amt_20 / n_bars))   hist_amt_20 = mean daily amount over t-20..t-1
    mask   = V_k > 0
Missing bars are filled with the last close (zero return, zero volume, mask 0).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import polars as pl

from data_prep.common import BAR_CHANNELS, N_SLOTS_1M, N_SLOTS_5M, OUT_ROOT, RAW_ROOT

_G: dict = {}


def _init(out_root: str) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    a = np.load(os.path.join(out_root, "daily", "arrays.npz"))
    _G["pre_close"] = a["pre_close"]
    _G["hist_amt"] = a["hist_amt_20"]
    st = pl.read_csv(os.path.join(out_root, "meta", "stocks.csv"), columns=["sid", "code"])
    _G["sidmap"] = dict(zip(st["code"].to_list(), st["sid"].to_list()))
    _G["out"] = out_root


def slot_expr() -> pl.Expr:
    t = pl.col("trade_time")
    hm = t.str.slice(11, 2).cast(pl.Int32) * 60 + t.str.slice(14, 2).cast(pl.Int32)
    return pl.when(hm <= 690).then(hm - 570).otherwise(hm - 781 + 121).alias("slot")


def channels(O, H, L, C, V, A, pre, ref):
    eps = 1e-12
    Cp = np.concatenate([pre[:, None], C[:, :-1]], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = 100 * np.log(C / Cp)
        hi = 100 * np.log(H / C)
        lo = 100 * np.log(L / C)
        oc = 100 * np.log(C / O)
        vs = V.sum(1, keepdims=True)
        vshare = np.where(vs > 0, V / np.maximum(vs, eps), 0.0)
        vrel = np.log1p(A / ref[:, None])
    X = np.stack([ret, hi, lo, oc, vshare, vrel, (V > 0).astype(np.float64)], axis=-1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X[..., :4] = np.clip(X[..., :4], -25, 25)
    X[..., 5] = np.clip(X[..., 5], 0, 20)
    return X.astype(np.float16)


def process_day(task) -> tuple[str, int, float]:
    date, di, path = task
    t0 = time.time()
    y = date[:4]
    o1 = os.path.join(_G["out"], "bars_1m", y, f"{date}.npz")
    o5 = os.path.join(_G["out"], "bars_5m", y, f"{date}.npz")
    if os.path.exists(o1) and os.path.exists(o5):
        return date, -1, 0.0
    m = pl.read_parquet(path, columns=["code", "trade_time", "open", "high", "low", "close", "vol", "amount"])
    m = m.filter(pl.col("code").is_in(list(_G["sidmap"])))
    m = m.with_columns(slot_expr()).filter((pl.col("slot") >= 0) & (pl.col("slot") < N_SLOTS_1M))
    m = m.filter((pl.col("close") > 0) & (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0))
    m = m.unique(["code", "slot"], keep="first")
    m = m.with_columns(pl.col("code").replace_strict(_G["sidmap"], return_dtype=pl.Int32).alias("sid")).sort(["sid", "slot"])
    sid_all = m["sid"].to_numpy()
    sids = np.unique(sid_all)
    n = len(sids)
    row = np.searchsorted(sids, sid_all)
    col = m["slot"].to_numpy()
    S = N_SLOTS_1M
    arr = {}
    for k in ("open", "high", "low", "close", "vol", "amount"):
        a = np.full((n, S), np.nan)
        a[row, col] = m[k].cast(pl.Float64).to_numpy()
        arr[k] = a
    pre = _G["pre_close"][di, sids].astype(np.float64)
    first_open = arr["open"][np.arange(n), np.argmax(np.isfinite(arr["open"]), axis=1)]
    pre = np.where(np.isfinite(pre) & (pre > 0), pre, first_open)
    # forward-fill close over missing slots, starting from pre_close
    C = np.concatenate([pre[:, None], arr["close"]], axis=1)
    ok = np.isfinite(C)
    idx = np.where(ok, np.arange(S + 1)[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    C = C[np.arange(n)[:, None], idx][:, 1:]
    miss = ~np.isfinite(arr["close"])
    O = np.where(miss, C, arr["open"])
    H = np.where(miss, C, arr["high"])
    L = np.where(miss, C, arr["low"])
    V = np.where(miss, 0.0, np.nan_to_num(arr["vol"]))
    A = np.where(miss, 0.0, np.nan_to_num(arr["amount"]))
    hist = _G["hist_amt"][di, sids].astype(np.float64)
    day_amt = A.sum(1)
    base = np.where(np.isfinite(hist) & (hist > 0), hist, day_amt)
    base = np.where(base > 0, base, 1.0)
    X1 = channels(O, H, L, C, V, A, pre, base / N_SLOTS_1M)
    # 5-minute aggregation on the filled 1m grid
    def agg(x, f):
        return np.concatenate([x[:, :1], f(x[:, 1:].reshape(n, 48, 5))], axis=1)
    O5 = agg(O, lambda z: z[..., 0])
    H5 = agg(H, lambda z: z.max(-1))
    L5 = agg(L, lambda z: z.min(-1))
    C5 = agg(C, lambda z: z[..., -1])
    V5 = agg(V, lambda z: z.sum(-1))
    A5 = agg(A, lambda z: z.sum(-1))
    X5 = channels(O5, H5, L5, C5, V5, A5, pre, base / N_SLOTS_5M)
    for p, X in ((o1, X1), (o5, X5)):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, X=X, sid=sids.astype(np.int32))
        os.replace(tmp, p)
    return date, n, time.time() - t0


def main(workers: int, start: str | None, end: str | None) -> None:
    cal = pl.read_csv(OUT_ROOT / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})
    if start:
        cal = cal.filter(pl.col("date") >= start)
    if end:
        cal = cal.filter(pl.col("date") <= end)
    tasks = []
    for di, d in zip(cal["di"].to_list(), cal["date"].to_list()):
        p = RAW_ROOT / "A股分钟/1m_price" / d[:4] / f"{d}.parquet"
        if not p.exists():
            raise FileNotFoundError(p)
        tasks.append((d, di, str(p)))
    print(f"{len(tasks)} days, channels={BAR_CHANNELS}, out={OUT_ROOT}", flush=True)
    t0, done, skipped = time.time(), 0, 0
    log = open(OUT_ROOT / "bars_build.log", "a")
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(OUT_ROOT),)) as pool:
        for date, n, sec in pool.imap(process_day, tasks, chunksize=1):
            if n < 0:
                skipped += 1
                continue
            done += 1
            log.write(f"{date},{n},{sec:.2f}\n")
            if done % 50 == 0 or done + skipped == len(tasks):
                el = time.time() - t0
                rem = (len(tasks) - done - skipped) * el / max(done, 1)
                print(f"[{time.strftime('%H:%M:%S')}] {done + skipped}/{len(tasks)} (new {done}, skipped {skipped}) "
                      f"last={date} N={n} elapsed={el / 60:.1f}m eta={rem / 60:.1f}m", flush=True)
                log.flush()
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    main(a.workers, a.start, a.end)
