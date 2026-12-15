"""Evaluate test predictions beyond rank IC: HAC t-stats and a Top-K long-only backtest with costs.

    python -m astock2.evaluate                                  # every finished exp (cold), seed-averaged
    python -m astock2.evaluate --exp d_only i5 lgb_di --folds F21 F22 F23
    python -m astock2.evaluate --combo d_only+i5 lgb_di+i5      # rank-average ensembles of experiments
    python -m astock2.evaluate --per-seed                       # also every single seed

Signals: score at t (after the close). Portfolio: 5 staggered sub-accounts; on signal day t one of them sells
(at the close of t, i.e. its holding ends at close t) and buys the Top-K tradable names at the open of t+1, holding
them to the close of t+5 (same timing as y_raw_5). Not buyable: no trade at t+1, or opening at the limit-up price.
Within a cohort the weights drift (buy and hold). Costs per traded fraction: commission 3 bp per side, transfer
fee 0.1 bp (0.2 bp before 2022-04-29), stamp duty on sales 10 bp (5 bp from 2023-08-28), slippage 5 bp per side.
Benchmark: the same scheme on every tradable eligible stock (equal weight, no costs). Not modelled: limit-down
on the exit day, ST stocks' 5% limit, minimum commission, capacity.

Writes to <export_root>, <tag> = the folds (e.g. F24_F25_F26); a signal is "<exp>[<n>s]" (seed-averaged percentile
ranks) or "<exp>[s<k>]" (one seed, --per-seed: daily IC and top50b150 only):
  eval_summary_<tag>.csv          one row per signal x period (year / all)
  eval_daily_<tag>.parquet        per signal x signal day t: rank_ic, n (stocks with score and label), ret_q01..q10
                                  (mean y_raw_5 = t+1 open -> t+5 close of each score decile, q10 = highest scores),
                                  ret_ls = q10 - q01 (overlapping 5-day returns, before costs)
  eval_port_daily_<tag>.parquet   per signal x spec x calendar day of the return: ret_gross / ret_net / ret_bench, cost
                                  (= gross - net), ex_net (= net - bench), nav_* (cumulative over the whole span),
                                  turnover (one-sided traded fraction of the whole portfolio that day), acc_turnover
                                  (of the sub-account that rebalanced), n_acc (active sub-accounts), n_buy, n_cand
                                  (buyable names), n_blocked (top-k names by score not buyable at the open)
  eval_holdings_<tag>.parquet     per seed-averaged signal x spec x signal day: the sub-account bought at buy_date's
                                  open: code, rank among buyable names (1 = best), kept (held over from its last cohort)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from astock2 import config

AY = 242  # trading days per year


def nw_t(x: np.ndarray, lag: int = 5) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / n))


class Market:
    """Dense [D, S] price arrays from daily/panel.parquet (cached next to the runs as eval_prices.npz)."""

    def __init__(self, data_root: Path, cache: Path):
        cal = pl.read_csv(data_root / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})
        st = pl.read_csv(data_root / "meta" / "stocks.csv", schema_overrides={"code": pl.Utf8})
        self.dates, self.codes = cal["date"].to_list(), st["code"].to_list()
        self.di = {d: i for i, d in enumerate(self.dates)}
        self.sid = {c: i for i, c in enumerate(self.codes)}
        D, S = len(self.dates), len(self.codes)
        if not cache.exists():
            p = pl.read_parquet(data_root / "daily" / "panel.parquet",
                                columns=["di", "sid", "open", "close", "pre_close", "adj_factor", "traded"])
            di, si = p["di"].to_numpy(), p["sid"].to_numpy()
            arr = {}
            for c in ("open", "close", "pre_close", "adj_factor"):
                a = np.full((D, S), np.nan, np.float64)
                a[di, si] = p[c].to_numpy().astype(np.float64)
                arr[c] = a
            tr = np.zeros((D, S), bool)
            tr[di, si] = p["traded"].to_numpy().astype(bool)
            arr["traded"] = tr
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **arr)
        z = np.load(cache)
        o, c, pc, af, tr = z["open"], z["close"], z["pre_close"], z["adj_factor"], z["traded"]
        ac = c * af
        for d in range(1, D):  # forward-fill adjusted close (suspensions: zero return)
            m = np.isnan(ac[d])
            ac[d, m] = ac[d - 1, m]
        with np.errstate(invalid="ignore", divide="ignore"):
            self.r_cc = np.nan_to_num(ac[1:] / ac[:-1] - 1, nan=0.0)          # return of day d = r_cc[d-1]
            self.r_cc = np.vstack([np.zeros((1, S)), self.r_cc])
            self.r_oc = np.where(tr, c / o - 1, 0.0)
            p3 = np.array([x[:3] for x in self.codes])
            star = np.isin(p3, ["688", "689"])
            chinext = np.isin(p3, ["300", "301", "302"])
            after = np.array(self.dates) >= "20200824"
            lim = np.where(star[None, :] | (chinext[None, :] & after[:, None]), 0.20, 0.10)
            up = np.round(pc * (1 + lim) * 100) / 100
            self.buyable = tr & np.isfinite(o) & ~(o >= up - 0.005)
        a = np.load(data_root / "daily" / "arrays.npz")
        self.y5 = a["y_raw_5"].astype(np.float64)
        self.eligible = a["eligible"]
        dates = np.array(self.dates)
        self.sell_cost = 0.0003 + np.where(dates < "20220429", 0.00002, 0.00001) + np.where(dates < "20230828", 0.001, 0.0005) + 0.0005
        self.buy_cost = 0.0003 + np.where(dates < "20220429", 0.00002, 0.00001) + 0.0005

    def matrix(self, df: pl.DataFrame, col: str = "score_5") -> np.ndarray:
        M = np.full((len(self.dates), len(self.codes)), np.nan)
        di = np.array([self.di[d] for d in df["date"].to_list()])
        si = np.array([self.sid[c] for c in df["code"].to_list()])
        M[di, si] = df[col].to_numpy()
        return M


def pct_rank(M: np.ndarray) -> np.ndarray:
    """Row-wise percentile ranks in (0, 1]; NaN stays NaN."""
    out = np.full_like(M, np.nan)
    for d in np.flatnonzero(np.isfinite(M).any(1)):
        ok = np.isfinite(M[d])
        r = M[d, ok].argsort().argsort()
        out[d, ok] = (r + 1) / ok.sum()
    return out


def backtest(mk: Market, M: np.ndarray, days: list[int], k: int | float, buf: int | None = None,
             holdings: bool = False) -> dict:
    """Top-k (int: names, float: fraction) long-only, 5 sub-accounts. buf: a held name is kept while it ranks within
    the top `buf` (holding buffer, lowers turnover); free slots are filled from the top.
    The portfolio return of a calendar day is the mean of the active sub-accounts' returns (equal capital per
    sub-account each day). Costs are charged on the buy day (t+1 open), so net = gross - cost exactly."""
    D = len(mk.dates)
    last = days[-1]
    net, gross, bench, costs = {}, {}, {}, {}   # calendar day -> list of sub-account values
    trade = {}   # buy day -> (sub-account turnover, names bought, buyable candidates, top-k names not buyable)
    hold = []    # (signal day, sub-account, sids, rank among candidates, kept from the previous cohort)
    turns = []
    prev = [None] * 5
    for j, d in enumerate(days):
        if d + 1 >= D:
            break
        acc = j % 5
        fin = np.isfinite(M[d])
        cand = np.flatnonzero(fin & mk.buyable[d + 1])
        if len(cand) < 20:
            continue
        kk = k if isinstance(k, int) else max(1, int(round(k * len(cand))))
        order = cand[np.argsort(-M[d, cand], kind="stable")]
        old = prev[acc]
        if buf and old is not None:
            keep = np.intersect1d(old, order[:buf])
            top = np.concatenate([keep, order[~np.isin(order, keep)][:kk - len(keep)]])
        else:
            top = order[:kk]
        f = 1.0 if old is None else 1 - len(np.intersect1d(old, top)) / kk
        prev[acc] = top
        turns.append(f)
        allf = np.flatnonzero(fin)
        blocked = int((~mk.buyable[d + 1, allf[np.argsort(-M[d, allf], kind="stable")][:kk]]).sum())
        trade[d + 1] = (f, len(top), len(cand), blocked)
        if holdings:
            pos = np.empty(len(mk.codes), np.int32)
            pos[order] = np.arange(1, len(order) + 1)
            kept = np.isin(top, old) if old is not None else np.zeros(len(top), bool)
            hold.append((d, acc, top, pos[top], kept))
        cost = f * (mk.sell_cost[d] if old is not None else 0.0) + f * mk.buy_cost[d + 1]
        hdays = [d + 1 + h for h in range(5) if d + 1 + h < D and d + 1 + h <= last + 5]
        for grp, store, c0 in ((top, gross, 0.0), (top, net, cost), (cand, bench, 0.0)):
            v_prev = 1.0
            val = np.ones(len(grp))
            for h, c in enumerate(hdays):
                val = val * (1 + (mk.r_oc[c, grp] if h == 0 else mk.r_cc[c, grp]))
                v = val.mean()
                r = v / v_prev - 1 - (c0 if h == 0 else 0.0)
                v_prev = v
                store.setdefault(c, []).append(r)
                if store is net:
                    costs.setdefault(c, []).append(c0 if h == 0 else 0.0)
    cal = sorted(net)
    tr = np.array([trade.get(c, (np.nan, np.nan, np.nan, np.nan)) for c in cal], dtype=np.float64).reshape(-1, 4)
    n_acc = np.array([len(net[c]) for c in cal])
    return dict(day=np.array(cal), net=np.array([np.mean(net[c]) for c in cal]),
                gross=np.array([np.mean(gross[c]) for c in cal]), bench=np.array([np.mean(bench[c]) for c in cal]),
                cost=np.array([np.mean(costs[c]) for c in cal]), n_acc=n_acc,
                acc_turnover=tr[:, 0], pf_turnover=np.nan_to_num(tr[:, 0]) / np.maximum(n_acc, 1),
                n_buy=tr[:, 1], n_cand=tr[:, 2], n_blocked=tr[:, 3], hold=hold,
                turnover=float(np.mean(turns)) if turns else float("nan"))


def perf(r: np.ndarray) -> dict:
    if len(r) < 10:
        return {}
    cum = np.cumprod(1 + r)
    dd = float((cum / np.maximum.accumulate(cum) - 1).min())
    return dict(ann=float(cum[-1] ** (AY / len(r)) - 1), vol=float(r.std() * np.sqrt(AY)),
                sharpe=float(r.mean() / r.std() * np.sqrt(AY)) if r.std() > 0 else float("nan"), mdd=dd)


SPECS = (("top50", 50, None), ("top50b150", 50, 150), ("topq10", 0.1, None))


def evaluate_signal(mk: Market, name: str, M: np.ndarray, days: list[int], periods: dict, specs=SPECS,
                    holdings: bool = False) -> tuple[list, pl.DataFrame, pl.DataFrame, pl.DataFrame | None]:
    """Returns summary rows, daily IC + decile returns, daily portfolio returns per spec, holdings (optional)."""
    nd = len(days)
    ric, nst = np.full(nd, np.nan), np.zeros(nd, np.int32)
    qret = np.full((nd, 10), np.nan)   # mean y_raw_5 of score deciles (q01 = lowest scores)
    for j, d in enumerate(days):
        ok = np.isfinite(M[d]) & np.isfinite(mk.y5[d])
        n = int(ok.sum())
        nst[j] = n
        if n >= 30:
            a, b = M[d, ok].argsort().argsort(), mk.y5[d, ok].argsort().argsort()
            ric[j] = np.corrcoef(a, b)[0, 1]
            q = a * 10 // n
            qret[j] = np.bincount(q, weights=mk.y5[d, ok], minlength=10) / np.maximum(np.bincount(q, minlength=10), 1)
    bts = {tag: backtest(mk, M, days, k, buf, holdings) for tag, k, buf in specs}
    daily = pl.DataFrame({"signal": name, "date": [mk.dates[d] for d in days], "rank_ic": ric, "n": nst,
                          **{f"ret_q{i + 1:02d}": qret[:, i] for i in range(10)}, "ret_ls": qret[:, 9] - qret[:, 0]})
    ports, hlds = [], []
    codes = np.array(mk.codes)
    for tag, bt in bts.items():
        if not len(bt["day"]):
            continue
        ports.append(pl.DataFrame({
            "signal": name, "spec": tag, "date": [mk.dates[c] for c in bt["day"]],
            "ret_gross": bt["gross"], "ret_net": bt["net"], "ret_bench": bt["bench"], "cost": bt["cost"],
            "ex_net": bt["net"] - bt["bench"], "nav_gross": np.cumprod(1 + bt["gross"]),
            "nav_net": np.cumprod(1 + bt["net"]), "nav_bench": np.cumprod(1 + bt["bench"]),
            "turnover": bt["pf_turnover"], "acc_turnover": bt["acc_turnover"], "n_acc": bt["n_acc"],
            "n_buy": bt["n_buy"], "n_cand": bt["n_cand"], "n_blocked": bt["n_blocked"]}))
        if holdings and bt["hold"]:
            ln = [len(h[2]) for h in bt["hold"]]
            hlds.append(pl.DataFrame({
                "signal": name, "spec": tag,
                "date": np.repeat([mk.dates[h[0]] for h in bt["hold"]], ln),
                "buy_date": np.repeat([mk.dates[h[0] + 1] for h in bt["hold"]], ln),
                "account": np.repeat([h[1] for h in bt["hold"]], ln).astype(np.int8),
                "code": codes[np.concatenate([h[2] for h in bt["hold"]])],
                "rank": np.concatenate([h[3] for h in bt["hold"]]),
                "kept": np.concatenate([h[4] for h in bt["hold"]])}))
    rows = []
    for pname, (lo, hi) in periods.items():
        sel = np.array([lo <= mk.dates[d] <= hi for d in days])
        x = ric[sel]
        row = dict(signal=name, period=pname, days=int(np.isfinite(x).sum()), rank_ic=float(np.nanmean(x)),
                   icir=float(np.nanmean(x) / np.nanstd(x)), t_hac=nw_t(x))
        for tag, bt in bts.items():
            cd = np.array([lo <= mk.dates[c] <= hi for c in bt["day"]]) if len(bt["day"]) else np.zeros(0, bool)
            if cd.sum() < 10:
                continue
            pn, pg, pb = perf(bt["net"][cd]), perf(bt["gross"][cd]), perf(bt["bench"][cd])
            ex = bt["net"][cd] - bt["bench"][cd]
            row.update({f"{tag}_ann_net": pn["ann"], f"{tag}_sharpe_net": pn["sharpe"], f"{tag}_mdd_net": pn["mdd"],
                        f"{tag}_ann_gross": pg["ann"], f"{tag}_ex_ann": float(ex.mean() * AY),
                        f"{tag}_ex_ann_gross": float((bt["gross"][cd] - bt["bench"][cd]).mean() * AY),
                        f"{tag}_ex_ir": float(ex.mean() / ex.std() * np.sqrt(AY)), f"{tag}_ex_t": nw_t(ex),
                        f"{tag}_ex_mdd": perf(ex)["mdd"], f"{tag}_turnover": bt["turnover"],
                        "bench_ann": pb["ann"], "bench_sharpe": pb["sharpe"]})
        rows.append(row)
    return rows, daily, (pl.concat(ports) if ports else None), (pl.concat(hlds) if hlds else None)


def load_runs(runs: Path, exp: str, mode: str, folds: list[str]) -> dict[int, pl.DataFrame]:
    by_seed: dict[int, list] = {}
    for f in folds:
        for sd in sorted((runs / exp / mode / f).glob("s*")):
            p = sd / "pred_test.csv"
            if (sd / "DONE").exists() and p.exists():
                by_seed.setdefault(int(sd.name[1:]), []).append(
                    pl.read_csv(p, columns=["date", "code", "score_5"], schema_overrides={"date": pl.Utf8, "code": pl.Utf8}))
    return {s: pl.concat(v) for s, v in by_seed.items() if len(v) == len(folds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*")
    ap.add_argument("--mode", default="cold")
    ap.add_argument("--folds", nargs="*", default=["F21", "F22", "F23"])
    ap.add_argument("--combo", nargs="*", default=[], help="exp1+exp2: average of the seed-averaged percentile ranks")
    ap.add_argument("--per-seed", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = config.load("i5")
    runs, data_root = Path(cfg["paths"]["runs_root"]), Path(cfg["paths"]["data_root"])
    out = Path(a.out or cfg["paths"]["export_root"])
    out.mkdir(parents=True, exist_ok=True)
    mk = Market(data_root, runs.parent / "derived" / "eval_prices.npz")
    exps = a.exp or sorted({p.parts[-5] for p in runs.glob(f"*/{a.mode}/*/s*/DONE")})
    folds = a.folds
    periods = {cfg["folds"][f]["test"][0][:4] if f != "F26" else "2026": tuple(cfg["folds"][f]["test"]) for f in folds}
    periods["all"] = (min(v[0] for v in periods.values()), max(v[1] for v in periods.values()))
    days = sorted({d for f in folds for d in range(mk.di.get(cfg["folds"][f]["test"][0], 0), len(mk.dates))
                   if cfg["folds"][f]["test"][0] <= mk.dates[d] <= cfg["folds"][f]["test"][1]})
    ens: dict[str, np.ndarray] = {}
    rows, dailies, ports, holds = [], [], [], []
    for e in exps:
        seeds = load_runs(runs, e, a.mode, folds)
        if not seeds:
            continue
        mats = {s: mk.matrix(df) for s, df in seeds.items()}
        R = np.nanmean(np.stack([pct_rank(m) for m in mats.values()]), 0) if len(mats) > 1 else pct_rank(next(iter(mats.values())))
        ens[e] = R
        name = f"{e}[{len(mats)}s]"
        r, dly, prt, hld = evaluate_signal(mk, name, R, days, periods, holdings=True)
        rows += r
        dailies.append(dly)
        ports += [prt] if prt is not None else []
        holds += [hld] if hld is not None else []
        if a.per_seed and len(mats) > 1:
            for s, m in mats.items():
                r, dly, prt, _ = evaluate_signal(mk, f"{e}[s{s}]", m, days, periods, specs=SPECS[1:2])
                rows += r
                dailies.append(dly)
                ports += [prt] if prt is not None else []
        print(f"  {name}: rank IC {next(x['rank_ic'] for x in rows if x['signal'] == name and x['period'] == 'all'):.4f}",
              flush=True)
    for c in a.combo:
        parts = c.split("+")
        if all(p in ens for p in parts):
            R = np.nanmean(np.stack([ens[p] for p in parts]), 0)
            r, dly, prt, hld = evaluate_signal(mk, c, R, days, periods, holdings=True)
            rows += r
            dailies.append(dly)
            ports += [prt] if prt is not None else []
            holds += [hld] if hld is not None else []
    summ = pl.DataFrame(rows)
    tag = "_".join(folds)
    summ.write_csv(out / f"eval_summary_{tag}.csv", float_precision=5)
    if dailies:
        pl.concat(dailies).write_parquet(out / f"eval_daily_{tag}.parquet")
        if ports:
            pl.concat(ports).write_parquet(out / f"eval_port_daily_{tag}.parquet")
    if holds:
        pl.concat(holds).write_parquet(out / f"eval_holdings_{tag}.parquet")
    show = ["signal", "period", "rank_ic", "icir", "t_hac", "top50_ex_ann_gross", "top50_ex_ann", "top50b150_ann_net",
            "top50b150_sharpe_net", "top50b150_ex_ann", "top50b150_ex_ir", "top50b150_ex_mdd", "top50b150_turnover",
            "topq10_ex_ann_gross", "topq10_ex_ann", "bench_ann"]
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=3):
        print(summ.filter(pl.col("period") == "all").select([c for c in show if c in summ.columns]))
    (out / f"eval_args_{tag}.json").write_text(json.dumps(vars(a)))


if __name__ == "__main__":
    main()
