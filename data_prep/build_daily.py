"""Daily panel -> candidate pool, labels (5d / 20d), daily features D/S/M, model-ready dense arrays.

Run (Mac, ~5-10 min, ~20 GB RAM):
    uv run python -m data_prep.build_daily

Outputs under OUT_ROOT (default /Volumes/YF/astock_v2_data):
    meta/calendar.csv          di, date                       (2016-06-01 .. 2026-09-18 trading days)
    meta/stocks.csv            sid, code, name, list_date, board
    daily/panel.parquet        long table: raw prices, flags, labels, raw features (for local analysis + tick prep)
    daily/X_daily.npy          float16 [D, S, F] model inputs (per-date normalised, NaN -> 0)
    daily/arrays.npz           [D, S] masks / labels / helper prices
    daily/features.json        feature names, pack, normalisation rule

Conventions (carried over from v1, see PLAN.md §3):
- dense (code, date) grid between each code's first and last record; a missing record inside the span is a
  suspension day (rec_missing=1); the date axis is never compressed;
- candidate pool at t: SH/SZ A share, listing age >= 80 trading days before t, traded at t,
  >= 48 traded days in the 60-day window, full 60-day window inside the read range;
- y_raw_h = adj_close(t+h) / adj_open(t+1) - 1, invalid if no trade at t+1 or no record at t+h;
  y_cs_h = daily cross-sectional rank-gauss of y_raw_h over eligible & valid rows; end_h = calendar index of t+h
  (used for purging).
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl
from scipy.special import ndtri

from data_prep.common import (HORIZONS, INDEX_INCR, INDEX_MAIN, MARKET_INDEX, PATCH_2026, RAW_ROOT, READ_END, READ_START,
                         Timer, a_share_mask, day_files, out, read_calendar, write_json)

PRICE_COLS = ["code", "date", "open", "high", "low", "close", "pre_close", "vol", "amount", "adj_factor"]
WINDOW, MIN_VALID, MIN_AGE = 60, 48, 80

# ----------------------------------------------------------------------------------------------- raw readers


def read_prices(start: str, end: str) -> tuple[pl.DataFrame, list[str]]:
    frames, bad = [], []
    for d, p in day_files("A股日线/1d_price", start, end):
        if "open" not in pl.read_parquet_schema(p):
            bad.append(d)
            continue
        frames.append(pl.read_parquet(p, columns=PRICE_COLS))
    df = pl.concat(frames, how="vertical_relaxed")
    if bad:
        patch = (pl.read_parquet(PATCH_2026, columns=PRICE_COLS + ["rec_missing"])
                 .filter(pl.col("date").is_in(bad) & (pl.col("rec_missing") == 0)).drop("rec_missing"))
        missing = sorted(set(bad) - set(patch["date"].unique().to_list()))
        if missing:
            raise RuntimeError(f"{len(missing)} broken 1d_price days not covered by the 2026 patch: {missing[:5]}")
        df = pl.concat([df, patch], how="vertical_relaxed")
        print(f"  patched {len(bad)} broken 1d_price days ({bad[0]}..{bad[-1]}) from {PATCH_2026.name}")
    df = df.filter(a_share_mask(pl.col("code"))).unique(["code", "date"], keep="first")
    return df.with_columns([pl.col(c).cast(pl.Float64) for c in PRICE_COLS[2:]]), bad


def read_index(start: str, end: str) -> pl.DataFrame:
    keep = ["ts_code", "trade_date", "open", "close", "amount", "turnover_rate", "pe_ttm", "pb"]
    a = pl.read_parquet(INDEX_MAIN / f"{MARKET_INDEX}.parquet", columns=keep)
    frames = [a]
    if INDEX_INCR.exists():
        frames.append(pl.read_parquet(INDEX_INCR, columns=keep).filter(pl.col("ts_code") == MARKET_INDEX))
    ix = pl.concat([f.with_columns(pl.col("trade_date").cast(pl.Datetime("us")).dt.strftime("%Y%m%d").alias("date"))
                    .drop("trade_date", "ts_code") for f in frames], how="vertical_relaxed")
    ix = ix.unique("date", keep="first").sort("date")
    return ix.filter((pl.col("date") >= start) & (pl.col("date") <= end))


def read_basic() -> pl.DataFrame:
    return pl.read_parquet(RAW_ROOT / "A股日线/stock_basic.parquet",
                           columns=["code", "name", "market", "list_date", "delist_date"])


# ----------------------------------------------------------------------------------------------- panel


def build_grid(prices: pl.DataFrame, calendar: list[str]) -> pl.DataFrame:
    cal = pl.DataFrame({"date": calendar, "cidx": np.arange(len(calendar), dtype=np.int32)})
    p = prices.join(cal, on="date", how="inner")
    span = p.group_by("code").agg(pl.col("cidx").min().alias("c0"), pl.col("cidx").max().alias("c1"))
    grid = (span.with_columns(pl.int_ranges("c0", pl.col("c1") + 1, dtype=pl.Int32).alias("cidx"))
            .explode("cidx").select("code", "cidx").join(cal, on="cidx", how="left"))
    g = grid.join(p.drop("cidx"), on=["code", "date"], how="left").sort(["code", "cidx"])
    return g.with_columns(pl.col("close").is_null().cast(pl.Int8).alias("rec_missing"))


def add_listing_age(g: pl.DataFrame, basic: pl.DataFrame, full_cal: list[str]) -> pl.DataFrame:
    fc = np.array(full_cal)
    lb = basic.select("code", "list_date").filter(pl.col("list_date").is_not_null())
    lb = lb.with_columns(pl.Series("list_fidx", np.searchsorted(fc, lb["list_date"].to_numpy().astype(str)).astype(np.int32)))
    gf = pl.DataFrame({"date": full_cal, "fidx": np.arange(len(full_cal), dtype=np.int32)})
    g = g.join(gf, on="date", how="left").join(lb.select("code", "list_fidx"), on="code", how="left")
    first = g.filter(pl.col("rec_missing") == 0).group_by("code").agg(pl.col("fidx").min().alias("_first"))
    g = g.join(first, on="code", how="left").with_columns(pl.coalesce("list_fidx", "_first").alias("list_fidx"))
    return g.with_columns((pl.col("fidx") - pl.col("list_fidx")).alias("listing_age")).drop("_first", "fidx", "list_fidx")


def add_eligibility(g: pl.DataFrame) -> pl.DataFrame:
    traded = ((pl.col("rec_missing") == 0) & (pl.col("vol") > 0) & (pl.col("close") > 0) & (pl.col("open") > 0)
              & (pl.col("high") > 0) & (pl.col("low") > 0))
    g = g.with_columns(traded.fill_null(False).cast(pl.Int8).alias("traded"))
    g = g.with_columns(pl.col("traded").rolling_sum(WINDOW, min_samples=1).over("code").alias("valid_days_60"),
                       (pl.col("cidx") >= WINDOW - 1).alias("_full"))
    reason = (pl.when(pl.col("listing_age") < MIN_AGE).then(pl.lit("listing_age_lt_80"))
              .when(~pl.col("_full")).then(pl.lit("no_full_60d_window"))
              .when(pl.col("traded") == 0).then(pl.lit("no_trade_t"))
              .when(pl.col("valid_days_60") < MIN_VALID).then(pl.lit("valid_days_60_lt_48"))
              .otherwise(pl.lit(None)))
    return (g.with_columns(reason.alias("exclusion_reason"))
            .with_columns(pl.col("exclusion_reason").is_null().cast(pl.Int8).alias("eligible")).drop("_full"))


def rank_gauss_expr(y: str, mask: pl.Expr) -> pl.Expr:
    u = (pl.when(mask).then(pl.col(y)).rank("average").over("date") - 0.5) / mask.sum().over("date")
    return u


def add_labels(g: pl.DataFrame, n_cal: int) -> pl.DataFrame:
    g = g.with_columns((pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
                       (pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
    g = g.with_columns(pl.col("adj_open").shift(-1).over("code").alias("_o1"),
                       pl.col("vol").shift(-1).over("code").alias("_v1"))
    for h in HORIZONS:
        ch = pl.col("adj_close").shift(-h).over("code")
        reason = (pl.when(pl.col("cidx") + h >= n_cal).then(pl.lit("label_end_after_read_end"))
                  .when(pl.col("_o1").is_null() | (pl.col("_v1").fill_null(0) <= 0)).then(pl.lit("no_trade_t1_open"))
                  .when(ch.is_null()).then(pl.lit("no_record_th_close"))
                  .otherwise(pl.lit(None)))
        g = g.with_columns(reason.alias(f"label_reason_{h}"), ch.alias("_ch"))
        valid = pl.col(f"label_reason_{h}").is_null()
        g = g.with_columns(pl.when(valid).then(pl.col("_ch") / pl.col("_o1") - 1).alias(f"y_raw_{h}"),
                           pl.when(pl.col("cidx") + h < n_cal).then(pl.col("cidx") + h).otherwise(-1)
                           .cast(pl.Int32).alias(f"end_{h}"))
        m = (pl.col("eligible") == 1) & pl.col(f"y_raw_{h}").is_not_null()
        g = g.with_columns(rank_gauss_expr(f"y_raw_{h}", m).alias("_u"))
        g = g.with_columns(pl.when(m).then(pl.col("_u")).alias("_u"))
        u = g["_u"].to_numpy()
        g = g.with_columns(pl.Series(f"y_cs_{h}", ndtri(u), dtype=pl.Float64).fill_nan(None)).drop("_u", "_ch")
    return g.drop("_o1", "_v1")


# ----------------------------------------------------------------------------------------------- features

FEATS: list[dict] = []  # name, pack, norm ('cs' cross-sectional z, 'ts' time-series z, 'bin' keep 0/1)


def _reg(name, pack, norm="cs"):
    FEATS.append(dict(name=name, pack=pack, norm=norm))


def _roll(e: pl.Expr, fn: str, w: int, mp: int) -> pl.Expr:
    return getattr(e, f"rolling_{fn}")(window_size=w, min_samples=mp).over("code")


def limit_rate(code: pl.Expr, date: pl.Expr) -> pl.Expr:
    p3 = code.str.slice(0, 3)
    star = p3.is_in(["688", "689"])
    chinext = p3.is_in(["300", "301", "302"])
    return (pl.when(star).then(0.20).when(chinext & (date >= "20200824")).then(0.20).otherwise(0.10))


def d_features(g: pl.DataFrame) -> pl.DataFrame:
    g = g.sort(["code", "cidx"])
    g = g.with_columns((pl.col("close") * pl.col("adj_factor")).forward_fill().over("code").alias("_ac"),
                       pl.col("vol").fill_null(0.0).alias("_vol"), pl.col("amount").fill_null(0.0).alias("_amt"))
    g = g.with_columns((pl.col("_ac") / pl.col("_ac").shift(1).over("code")).log().alias("_lr"))
    for k in (1, 5, 10, 20, 60):
        g = g.with_columns((pl.col("_ac") / pl.col("_ac").shift(k).over("code") - 1).alias(f"d_ret_{k}"))
        _reg(f"d_ret_{k}", "D")
    g = g.with_columns(
        (pl.col("close") / pl.col("open") - 1).alias("d_oc_ret"),
        (pl.col("open") * pl.col("adj_factor") / pl.col("_ac").shift(1).over("code") - 1).alias("d_gap"),
        ((pl.col("high") - pl.col("low")) / pl.col("pre_close")).alias("d_amplitude"),
        pl.when(pl.col("high") > pl.col("low")).then((pl.col("close") - pl.col("low")) / (pl.col("high") - pl.col("low")))
        .otherwise(0.5).alias("d_close_pos"))
    for n in ("d_oc_ret", "d_gap", "d_amplitude", "d_close_pos"):
        _reg(n, "D")
    for w, mp in ((5, 4), (20, 15), (60, 45)):
        g = g.with_columns(_roll(pl.col("_lr"), "std", w, mp).alias(f"d_vol_{w}"))
        _reg(f"d_vol_{w}", "D")
    for w, mp in ((20, 15), (60, 45)):
        g = g.with_columns((pl.col("_ac") / _roll(pl.col("_ac"), "mean", w, mp) - 1).alias(f"d_ma_dev_{w}"))
        _reg(f"d_ma_dev_{w}", "D")
    g = g.with_columns((pl.col("_amt") + 1).log().alias("d_log_amount"), (pl.col("_vol") + 1).log().alias("d_log_vol"))
    _reg("d_log_amount", "D")
    _reg("d_log_vol", "D")
    for w, mp in ((5, 4), (20, 15), (60, 45)):
        for src, nm in (("_amt", "amount"), ("_vol", "vol")):
            hist = _roll(pl.col(src), "mean", w, mp).shift(1).over("code")
            g = g.with_columns(((pl.col(src) + 1) / (hist + 1)).log().alias(f"d_rel_{nm}_{w}"))
            _reg(f"d_rel_{nm}_{w}", "D")
    lim = limit_rate(pl.col("code"), pl.col("date"))
    up = (pl.col("pre_close") * (1 + lim) * 100).round() / 100
    dn = (pl.col("pre_close") * (1 - lim) * 100).round() / 100
    g = g.with_columns(
        _roll((pl.col("_lr") > 0).cast(pl.Float64), "mean", 20, 15).alias("d_up_ratio_20"),
        (pl.col("_ac") / _roll(pl.col("_ac"), "max", 20, 15) - 1).alias("d_dd_20"),
        pl.col("rec_missing").cast(pl.Float64).alias("d_rec_missing"),
        (WINDOW - pl.col("valid_days_60")).cast(pl.Float64).alias("d_missing_days_60"),
        (pl.col("close") >= up - 0.005).cast(pl.Float64).alias("d_close_limit_up"),
        (pl.col("close") <= dn + 0.005).cast(pl.Float64).alias("d_close_limit_down"),
        ((pl.col("high") == pl.col("low")) & (pl.col("vol") > 0)).cast(pl.Float64).alias("d_one_price"),
    )
    _reg("d_up_ratio_20", "D")
    _reg("d_dd_20", "D")
    for n in ("d_rec_missing", "d_close_limit_up", "d_close_limit_down", "d_one_price"):
        _reg(n, "D", "bin")
    _reg("d_missing_days_60", "D")
    return g.with_columns(
        _roll(pl.col("_amt"), "mean", 20, 1).shift(1).over("code").alias("hist_amt_20"),
    )


def s_features(g: pl.DataFrame, start: str, end: str) -> pl.DataFrame:
    cols = ["code", "date", "turnover_rate", "turnover_rate_f", "volume_ratio", "pe_ttm", "pb", "ps_ttm", "dv_ttm",
            "total_share", "float_share", "free_share", "log_mv", "log_cmv"]
    f = pl.concat([pl.read_parquet(p, columns=cols) for _, p in day_files("A股日线/1d_feature", start, end)],
                  how="vertical_relaxed").unique(["code", "date"], keep="first")
    g = g.join(f, on=["code", "date"], how="left").sort(["code", "cidx"])
    raw = {
        "s_log_mv": pl.col("log_mv"), "s_log_cmv": pl.col("log_cmv"),
        "s_turnover": pl.col("turnover_rate"), "s_turnover_f": pl.col("turnover_rate_f"),
        "s_volume_ratio": pl.col("volume_ratio"),
        "s_ep": pl.when(pl.col("pe_ttm") > 0).then(1 / pl.col("pe_ttm")).when(pl.col("pe_ttm").is_not_null()).then(0.0),
        "s_ep_nonpos": (pl.col("pe_ttm") <= 0).cast(pl.Float64),
        "s_bp": pl.when(pl.col("pb") > 0).then(1 / pl.col("pb")).when(pl.col("pb").is_not_null()).then(0.0),
        "s_sp": pl.when(pl.col("ps_ttm") > 0).then(1 / pl.col("ps_ttm")).when(pl.col("ps_ttm").is_not_null()).then(0.0),
        "s_dv_ttm": pl.col("dv_ttm") / 100.0,
        "s_float_ratio": pl.col("float_share") / pl.col("total_share"),
        "s_free_ratio": pl.col("free_share") / pl.col("float_share"),
    }
    g = g.with_columns([e.alias("_raw_" + k) for k, e in raw.items()])
    g = g.with_columns(_roll(pl.col("_raw_s_turnover"), "mean", 20, 10).alias("_raw_s_turnover_ma20"))
    # 1d_feature lagged one trading day (publication time not verified); ffill <= 10 days across suspensions
    for k in list(raw) + ["s_turnover_ma20"]:
        g = g.with_columns(pl.col("_raw_" + k).shift(1).over("code").forward_fill(limit=10).over("code").alias(k))
        _reg(k, "S", "bin" if k == "s_ep_nonpos" else "cs")
    g = g.with_columns(pl.col("dv_ttm").shift(1).over("code").is_null().cast(pl.Float64).alias("s_dv_missing"),
                       (pl.col("listing_age").cast(pl.Float64) + 1).log().alias("s_log_age"),
                       pl.col("code").str.ends_with(".SH").cast(pl.Float64).alias("s_is_sh"),
                       pl.col("code").str.slice(0, 3).is_in(["300", "301", "302"]).cast(pl.Float64).alias("s_is_chinext"),
                       pl.col("code").str.slice(0, 3).is_in(["688", "689"]).cast(pl.Float64).alias("s_is_star"))
    _reg("s_dv_missing", "S", "bin")
    _reg("s_log_age", "S")
    for n in ("s_is_sh", "s_is_chinext", "s_is_star"):
        _reg(n, "S", "bin")
    return g.drop([c for c in g.columns if c.startswith("_raw_")] + cols[2:])


def m_features(g: pl.DataFrame, idx: pl.DataFrame, calendar: list[str]) -> pl.DataFrame:
    m = pl.DataFrame({"date": calendar}).join(idx, on="date", how="left").sort("date")
    c = pl.col("close")
    m = m.with_columns((c / c.shift(1)).log().alias("m_lr"))
    ex = {f"m_ret_{k}": c / c.shift(k) - 1 for k in (1, 5, 20, 60)}
    for w in (20, 60):
        mp = int(w * 0.75)
        ex[f"m_vol_{w}"] = pl.col("m_lr").rolling_std(w, min_samples=mp)
        ex[f"m_ma_dev_{w}"] = c / c.rolling_mean(w, min_samples=mp) - 1
        ex[f"m_rel_amount_{w}"] = (pl.col("amount") / pl.col("amount").rolling_mean(w, min_samples=mp).shift(1)).log()
        ex[f"m_pe_chg_{w}"] = (pl.col("pe_ttm") / pl.col("pe_ttm").shift(w)).log()
        ex[f"m_pb_chg_{w}"] = (pl.col("pb") / pl.col("pb").shift(w)).log()
    ex["m_dd_60"] = c / c.rolling_max(60, min_samples=45) - 1
    ex["m_turnover"] = pl.col("turnover_rate")
    ex["m_turnover_chg_20"] = pl.col("turnover_rate") - pl.col("turnover_rate").rolling_mean(20, min_samples=15).shift(1)
    ex["m_pe_ttm"] = pl.col("pe_ttm")
    ex["m_pb"] = pl.col("pb")
    m = m.with_columns([e.alias(k) for k, e in ex.items()])
    for k in ex:
        _reg(k, "M", "ts")
    m = m.select(["date", "m_lr", pl.col("close").alias("m_close")] + list(ex))
    g = g.join(m, on="date", how="left").sort(["code", "cidx"])
    lr = pl.col("_lr")
    g = g.with_columns(
        (pl.col("d_ret_20") - (pl.col("m_close") / pl.col("m_close").shift(20).over("code") - 1)).alias("x_rel_ret_20"),
        (pl.col("d_ret_60") - (pl.col("m_close") / pl.col("m_close").shift(60).over("code") - 1)).alias("x_rel_ret_60"),
        (lr * pl.col("m_lr")).alias("_xy"), (pl.col("m_lr") ** 2).alias("_yy"), (lr ** 2).alias("_xx"))
    w, mp = 60, 40
    mx, my = _roll(lr, "mean", w, mp), _roll(pl.col("m_lr"), "mean", w, mp)
    cov = _roll(pl.col("_xy"), "mean", w, mp) - mx * my
    vy = _roll(pl.col("_yy"), "mean", w, mp) - my ** 2
    vx = _roll(pl.col("_xx"), "mean", w, mp) - mx ** 2
    g = g.with_columns((cov / vy).alias("x_beta_60"), (cov / (vx * vy).sqrt()).alias("x_corr_60"),
                       vx.alias("_vx"), vy.alias("_vy"))
    g = g.with_columns(
        (pl.col("_vx") - pl.col("x_beta_60") ** 2 * pl.col("_vy")).clip(lower_bound=0).sqrt().alias("x_resid_vol_60"),
        (pl.col("x_beta_60") * pl.col("m_ret_5")).alias("x_beta_x_mret5")).drop("_xy", "_yy", "_xx", "_vx", "_vy")
    for n in ("x_rel_ret_20", "x_rel_ret_60", "x_beta_60", "x_corr_60", "x_resid_vol_60", "x_beta_x_mret5"):
        _reg(n, "M")
    return g


# ----------------------------------------------------------------------------------------------- normalisation


def normalise(g: pl.DataFrame, calendar: list[str]) -> pl.DataFrame:
    """Per-date cross-sectional z (1%/99% winsorised) for stock features, trailing-250d z for market features.

    Statistics use rows with a daily record only; everything known at t close, no fold-dependent fitting.
    """
    has = pl.col("rec_missing") == 0
    exprs = []
    for f in FEATS:
        n, x = f["name"], pl.col(f["name"]).cast(pl.Float64)
        x = pl.when(x.is_finite()).then(x)
        if f["norm"] == "bin":
            exprs.append(x.fill_null(0.0).alias("z_" + n))
        elif f["norm"] == "cs":
            xv = pl.when(has).then(x)
            lo, hi = xv.quantile(0.01).over("date"), xv.quantile(0.99).over("date")
            exprs.append(xv.clip(lo, hi).alias("_w_" + n))
    g = g.with_columns(exprs)
    cs = [f["name"] for f in FEATS if f["norm"] == "cs"]
    z = []
    for n in cs:
        w = pl.col("_w_" + n)
        mu, sd = w.mean().over("date"), w.std().over("date")
        z.append(pl.when(sd > 1e-12).then((w - mu) / sd).otherwise(0.0).clip(-5, 5).fill_null(0.0).alias("z_" + n))
    g = g.with_columns(z).drop(["_w_" + n for n in cs])
    ts = [f["name"] for f in FEATS if f["norm"] == "ts"]
    m = g.select(["date"] + ts).unique("date", keep="first").sort("date")
    m = pl.DataFrame({"date": calendar}).join(m, on="date", how="left")
    mz = []
    for n in ts:
        x = pl.when(pl.col(n).is_finite()).then(pl.col(n))
        mu = x.rolling_mean(250, min_samples=60)
        sd = x.rolling_std(250, min_samples=60)
        mz.append(pl.when(sd > 1e-12).then((x - mu) / sd).otherwise(0.0).clip(-5, 5).fill_null(0.0).alias("z_" + n))
    m = m.with_columns(mz).select(["date"] + ["z_" + n for n in ts])
    return g.join(m, on="date", how="left")


# ----------------------------------------------------------------------------------------------- main


def main(start: str = READ_START, end: str = READ_END) -> None:
    FEATS.clear()
    calendar = read_calendar(start, end)
    full_cal = read_calendar("20000101", end)
    with Timer("read prices"):
        prices, bad = read_prices(start, end)
        have = set(prices["date"].unique().to_list())
        miss = [d for d in calendar if d not in have]
        if miss:
            raise RuntimeError(f"calendar days without price data: {miss[:10]}")
    with Timer("grid / pool / labels"):
        g = build_grid(prices, calendar)
        g = add_listing_age(g, read_basic(), full_cal)
        g = add_eligibility(g)
        g = add_labels(g, len(calendar))
    with Timer("features D/S/M"):
        g = d_features(g)
        g = s_features(g, start, end)
        g = m_features(g, read_index(start, end), calendar)
    with Timer("normalise"):
        g = normalise(g, calendar)

    stocks = sorted(g["code"].unique().to_list())
    sid = {c: i for i, c in enumerate(stocks)}
    g = g.with_columns(pl.col("code").replace_strict(sid, return_dtype=pl.Int32).alias("sid"))
    basic = read_basic()
    st = (pl.DataFrame({"sid": np.arange(len(stocks), dtype=np.int32), "code": stocks})
          .join(basic.select("code", "name", "market", "list_date"), on="code", how="left").rename({"market": "board"}))
    D, S = len(calendar), len(stocks)
    names = [f["name"] for f in FEATS]
    print(f"  D={D} dates ({calendar[0]}..{calendar[-1]}), S={S} stocks, F={len(names)} features, rows={g.height:,}")

    with Timer("write outputs"):
        pl.DataFrame({"di": np.arange(D, dtype=np.int32), "date": calendar}).write_csv(out("meta") / "calendar.csv")
        st.write_csv(out("meta") / "stocks.csv")
        write_json({"features": FEATS, "horizons": list(HORIZONS), "patched_1d_price_days": bad,
                    "read_start": start, "read_end": end}, out("daily") / "features.json")
        raw_keep = (["code", "sid", "date", "cidx", "open", "high", "low", "close", "pre_close", "vol", "amount",
                     "adj_factor", "rec_missing", "traded", "listing_age", "valid_days_60", "eligible", "exclusion_reason",
                     "hist_amt_20"] + [c for h in HORIZONS for c in (f"y_raw_{h}", f"y_cs_{h}", f"end_{h}", f"label_reason_{h}")]
                    + names)
        lp = g.select(raw_keep).with_columns([pl.col(c).cast(pl.Float32) for c in names + ["hist_amt_20"]])
        lp.rename({"cidx": "di"}).write_parquet(out("daily") / "panel.parquet", compression="zstd")
        r, c = g["cidx"].to_numpy(), g["sid"].to_numpy()
        X = np.lib.format.open_memmap(out("daily") / "X_daily.npy", mode="w+", dtype=np.float16, shape=(D, S, len(names)))
        for k, n in enumerate(names):
            col = np.zeros((D, S), dtype=np.float16)
            col[r, c] = g["z_" + n].to_numpy().astype(np.float16)
            X[:, :, k] = col
        X.flush()
        del X

        def dense(col, dtype, fill):
            a = np.full((D, S), fill, dtype=dtype)
            a[r, c] = g[col].fill_null(fill).to_numpy().astype(dtype)
            return a

        arrs = dict(
            in_grid=dense("rec_missing", np.int8, -1) >= 0,
            has_rec=dense("rec_missing", np.int8, 1) == 0,
            traded=dense("traded", np.int8, 0).astype(bool),
            eligible=dense("eligible", np.int8, 0).astype(bool),
            pre_close=dense("pre_close", np.float32, np.nan),
            close=dense("close", np.float32, np.nan),
            amount=dense("amount", np.float32, np.nan),
            hist_amt_20=dense("hist_amt_20", np.float32, np.nan),
        )
        for h in HORIZONS:
            arrs[f"y_raw_{h}"] = dense(f"y_raw_{h}", np.float32, np.nan)
            arrs[f"y_cs_{h}"] = dense(f"y_cs_{h}", np.float32, np.nan)
            arrs[f"end_{h}"] = dense(f"end_{h}", np.int16, -1)
        np.savez_compressed(out("daily") / "arrays.npz", **arrs)
    yr = pl.col("date").str.slice(0, 4)
    print(g.group_by(yr.alias("year")).agg(
        pl.col("date").n_unique().alias("days"), pl.col("code").n_unique().alias("stocks"),
        (pl.col("eligible") == 1).sum().alias("eligible"),
        ((pl.col("eligible") == 1) & pl.col("y_raw_5").is_not_null()).sum().alias("label5_valid"),
        ((pl.col("eligible") == 1) & pl.col("y_raw_20").is_not_null()).sum().alias("label20_valid"),
    ).sort("year"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=READ_START)
    ap.add_argument("--end", default=READ_END)
    a = ap.parse_args()
    main(a.start, a.end)
