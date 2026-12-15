"""Explain a trained intraday model: which time of day, bar channel and lag its score relies on.

    python -m astock2.explain --exp i5_nom --folds F24 F25 F26               # permutation + SHAP, every seed
    python -m astock2.explain --exp i5_nom --folds F24 --days 20 --kinds base bars bucket   # quick check
    python -m astock2.explain --exp i5_nom --folds F24 F25 F26 --report      # summary tables only

Both parts use the strict test days of each fold and that fold's ckpt_best.pt of every seed.

1. Permutation (global, in rank-IC units). A group of bar inputs (one 5-minute slot, a 30-minute bucket, a
   channel, ...) is swapped between the stocks of the same day (one random permutation per day, the same for
   every seed), so the market-wide pattern of that time of day is kept and only the stock-specific information
   in the group is lost. Every group is scored three ways: permuted on all 20 days of the window ("all"), only
   on the signal day ("lag0") or only on the 19 days before it ("hist"). Importance = drop of the daily rank IC
   (score vs y_raw_5). Group "base" (nothing permuted) reproduces pred_test.csv; "daily" permutes the daily
   features (all lags) instead of the bars. Signal "3s" = mean of the seeds' percentile ranks (as evaluate.py).
2. Expected gradients (local, SHAP-style; Erion et al. 2021, the estimator of shap.GradientExplainer). For a
   random sample of stocks per day: phi = E[(x - x') * grad f(x' + a (x - x'))], x' = the whole input window
   of another random stock of the same day, a ~ U(0, 1); the bar mask channel, has_z and in_grid stay at the
   stock's own values. sum(phi) ~= f(x) - E f(x'). phi covers every bar value of the window
   [20 lags, 49 slots, 6 channels] and the daily features [20 lags, F]; f = raw score_5 of one seed.

Slots (5m bars): 0 = 09:30 bar (opening call auction print), 1..24 = 09:31-09:35 .. 11:26-11:30,
25..48 = 13:01-13:05 .. 14:56-15:00 (the last one includes the closing call auction). Channels: ret, hi, lo,
oc, vshare, vrel (data_prep/build_bars.py). Lag 0 = signal day t, lag k = t - k.

Outputs in <export_root>/explain/ (one set per fold, <exp>_<fold>):
  perm_<exp>_<fold>.parquet        group, kind, variant (all|lag0|hist|-), signal (3s|s0..), date, rank_ic, n
  shap_day_<exp>_<fold>.npz        per test day x seed, averaged over the sampled stocks:
                                     bar_abs, bar_ls [day, seed, lag, slot, channel]: mean |phi|, and mean phi of
                                       the sample's top score decile minus its bottom decile
                                     daily_abs, daily_ls [day, seed, lag, feature]
                                     fx, fbase, phisum, n [day, seed]: mean f(x), mean E f(x'), mean sum(phi)
                                     dates, seeds, slots, channels, features, buckets
  shap_stock_<exp>_<fold>.parquet  per sampled stock-day, phi averaged over seeds: date, code, y_raw_5, score
                                     (mean raw score), gap (= f(x) - E f(x')), phi_sum, phi_daily, phi_bar,
                                     phi_bar_lag0, phi_bar_hist, phi_lag0_<bucket>, phi_hist_<bucket>,
                                     phi_ch_<channel> (all lags and slots)
  explain_summary_<exp>.csv        --report: IC drop per group x variant (3s), HAC t, per year
  shap_summary_<exp>.csv           --report: share of mean |phi| per slot / bucket / channel / lag / feature
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from astock2 import config, metrics
from astock2.data import BarStore, DailyStore
from astock2.models import Model

CHANNELS = ["ret", "hi", "lo", "oc", "vshare", "vrel"]  # channel 6 = mask: kept, never attributed
BUCKETS = {"auction": [0], "0931_1000": list(range(1, 7)), "1001_1030": list(range(7, 13)),
           "1031_1100": list(range(13, 19)), "1101_1130": list(range(19, 25)), "1301_1330": list(range(25, 31)),
           "1331_1400": list(range(31, 37)), "1401_1430": list(range(37, 43)), "1431_1500": list(range(43, 49))}
KINDS = ["base", "daily", "bars", "half", "bucket", "channel", "slot"]


def slot_labels() -> list[str]:
    out = ["09:30"]
    for k in range(1, 49):
        a = (9 * 60 + 30 if k <= 24 else 13 * 60) + 5 * ((k - 1) % 24) + 1
        b = a + 4
        out.append(f"{a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}")
    return out


def groups(kinds: list[str]) -> list[tuple[str, str, list[int] | None, list[int] | None]]:
    """(name, kind, slots, channels); a slot group swaps whole bars (mask included), a channel group one channel."""
    allc = list(range(7))
    g = [("base", "base", None, None), ("daily", "daily", None, None), ("bars", "bars", list(range(49)), allc),
         ("am", "half", list(range(1, 25)), allc), ("pm", "half", list(range(25, 49)), allc)]
    g += [(n, "bucket", s, allc) for n, s in BUCKETS.items()]
    g += [(f"ch_{c}", "channel", list(range(49)), [i]) for i, c in enumerate(CHANNELS)]
    g += [(f"slot_{k:02d}", "slot", [k], allc) for k in range(49)]
    return [x for x in g if x[1] in kinds]


class FoldData:
    """Bars of the test days of one fold (plus the W-1 days before) on the device, and stock -> row maps."""

    def __init__(self, cfg: dict, fold: str, daily: DailyStore, store: BarStore, dev, n_days: int | None):
        f = cfg["folds"][fold]
        self.W = cfg["data"]["window"]
        self.te0, self.te1 = daily.first_on_or_after(f["test"][0]), daily.last_on_or_before(f["test"][1])
        self.test = list(range(self.te0, self.te1 + 1))[: n_days or None]
        self.lo = max(0, self.te0 - self.W + 1)
        self.seq = list(range(self.lo, self.test[-1] + 1))
        self.bars: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        self.pos = torch.full((len(self.seq), daily.S), -1, dtype=torch.long, device=dev)
        for j, d in enumerate(self.seq):
            h = store.load_host(d)
            if h is None:
                self.bars.append(None)
                continue
            sid, X = torch.from_numpy(h[0]).to(dev), torch.from_numpy(np.ascontiguousarray(h[1])).to(dev)
            self.bars.append((sid, X))
            self.pos[j, sid] = torch.arange(sid.numel(), device=dev)

    def lags(self, d: int) -> list[int]:  # seq rows of t-W+1 .. t (oldest first, as the model sees them)
        j = d - self.lo
        return list(range(j - self.W + 1, j + 1))

    def window_bars(self, d: int, sids: torch.Tensor):
        """-> X [n, W, 49, 7] float16 (zeros where the stock has no bars), has [n, W] bool."""
        n = sids.numel()
        X = torch.zeros(n, self.W, 49, 7, dtype=torch.float16, device=sids.device)
        has = torch.zeros(n, self.W, dtype=torch.bool, device=sids.device)
        for k, jj in enumerate(self.lags(d)):
            if jj < 0 or self.bars[jj] is None:
                continue
            p = self.pos[jj, sids]
            ok = p >= 0
            X[ok, k] = self.bars[jj][1][p[ok]]
            has[:, k] = ok
        return X, has


def window_daily(daily: DailyStore, d: int, W: int, sids: torch.Tensor):
    dd = torch.arange(d - W + 1, d + 1, device=sids.device)
    return daily.X[dd[:, None], sids[None, :]].permute(1, 0, 2), daily.in_grid[dd[:, None], sids[None, :]].T


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def pct(s: torch.Tensor) -> torch.Tensor:
    r = torch.empty_like(s)
    r[s.argsort()] = torch.arange(1, s.numel() + 1, device=s.device, dtype=s.dtype)
    return r / s.numel()


def _perm(n: int, seed: int, dev) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed))
    return torch.randperm(n, generator=g).to(dev)


# ----------------------------------------------------------------------------------------------- permutation


@torch.no_grad()
def encode(fd: FoldData, models, d_model: int, S: int, slots=None, chans=None, gid: int = 0, rep: int = 0):
    """z of every stock-day in fd.seq for every model (bf16, like the trainer's cache); optional permutation."""
    dev = fd.pos.device
    Zs = [torch.zeros(len(fd.seq), S, d_model, dtype=torch.bfloat16, device=dev) for _ in models]
    if slots is not None:
        si = torch.tensor(slots, device=dev)[:, None]
        ci = torch.tensor(chans, device=dev)[None, :]
    for j, b in enumerate(fd.bars):
        if b is None:
            continue
        sid, X = b
        if slots is not None:
            p = _perm(sid.numel(), 1_000_003 * rep + 10_007 * gid + fd.seq[j], dev)
            X = X.clone()
            X[:, si, ci] = b[1][p][:, si, ci]
        with amp():
            for Z, m in zip(Zs, models):
                Z[j, sid] = m.intra(X).to(torch.bfloat16)
    return Zs


@torch.no_grad()
def score_day(fd, daily, models, Zc, d, tsid, Zp=None, daily_perm=None):
    """Scores [n_variants, n_seeds, n]: variants (all, lag0, hist) with Zp, else one (clean bars)."""
    W = fd.W
    lj = torch.tensor(fd.lags(d), device=tsid.device)
    has = (fd.pos[lj[:, None], tsid[None, :]] >= 0).T
    Xd, ing = window_daily(daily, d, W, tsid)
    if daily_perm is not None:
        Xd = window_daily(daily, d, W, tsid[daily_perm])[0]
    n = tsid.numel()
    out = []
    for k, m in enumerate(models):
        zc = Zc[k][lj[:, None], tsid[None, :]].permute(1, 0, 2)
        if Zp is None:
            Z, h, x, g = zc, has, Xd, ing
        else:
            zp = Zp[k][lj[:, None], tsid[None, :]].permute(1, 0, 2)
            lag0 = torch.cat([zc[:, :-1], zp[:, -1:]], 1)
            hist = torch.cat([zp[:, :-1], zc[:, -1:]], 1)
            Z, h, x, g = torch.cat([zp, lag0, hist]), has.repeat(3, 1), Xd.repeat(3, 1, 1), ing.repeat(3, 1)
        with amp():
            s = m.cross(Z.float(), h, x, g)[:, 0].float()
        out.append(s.view(-1, n))
    return torch.stack(out, 1)  # [V, seeds, n]


def run_perm(fd, daily, models, seeds, kinds, repeats, d_model, log) -> pl.DataFrame:
    y5 = daily.y["y_raw_5"]
    rows = []
    dates = daily.dates

    def collect(name, kind, variants, S_all, d, tsid):
        y = y5[d, tsid]
        for v, vn in enumerate(variants):
            sc = S_all[v]
            ens = torch.stack([pct(sc[k]) for k in range(len(seeds))]).mean(0)
            for sig, s in [("3s", ens)] + [(f"s{sd}", sc[k]) for k, sd in enumerate(seeds)]:
                _, ric = metrics.day_ic(s, y)
                rows.append((name, kind, vn, sig, dates[d], ric, int(torch.isfinite(y).sum())))

    t0 = time.time()
    Zc = encode(fd, models, d_model, daily.S)
    for gid, (name, kind, slots, chans) in enumerate(groups(kinds)):
        for rep in range(repeats if kind != "base" else 1):
            nm = name if repeats == 1 or kind == "base" else f"{name}#{rep}"
            t1 = time.time()
            Zp = encode(fd, models, d_model, daily.S, slots, chans, gid, rep) if slots is not None else None
            for d in fd.test:
                tsid = torch.nonzero(daily.eligible[d]).squeeze(1)
                if tsid.numel() == 0:
                    continue
                if kind == "base":
                    collect(nm, kind, ["-"], score_day(fd, daily, models, Zc, d, tsid), d, tsid)
                elif kind == "daily":
                    p = _perm(tsid.numel(), 1_000_003 * rep + 10_007 * gid + d, tsid.device)
                    collect(nm, kind, ["all"], score_day(fd, daily, models, Zc, d, tsid, daily_perm=p), d, tsid)
                else:
                    collect(nm, kind, ["all", "lag0", "hist"], score_day(fd, daily, models, Zc, d, tsid, Zp), d, tsid)
            del Zp
            if kind in ("base", "daily", "bars", "half", "bucket", "channel") or name.endswith("00") or name.endswith("48"):
                log(f"    perm {nm:12s} {time.time() - t1:5.1f}s")
    log(f"  permutation done in {(time.time() - t0) / 60:.1f} min")
    return pl.DataFrame(rows, schema=["group", "kind", "variant", "signal", "date", "rank_ic", "n"], orient="row")


# ----------------------------------------------------------------------------------------------- SHAP


def run_shap(fd, daily, models, seeds, n_stock, n_samp, budget, log):
    """Expected gradients on a random sample of stocks per test day (see the module docstring)."""
    W, F, S_ = fd.W, daily.F, len(models)
    nb = len(BUCKETS)
    y5 = daily.y["y_raw_5"]
    rows_chunk = max(1, budget // (W * 49))
    T = len(fd.test)
    out = {k: np.zeros((T, S_, W, 49, 6), np.float32) for k in ("bar_abs", "bar_ls")}
    out.update({k: np.zeros((T, S_, W, F), np.float32) for k in ("daily_abs", "daily_ls")})
    out.update({k: np.full((T, S_), np.nan, np.float32) for k in ("fx", "fbase", "phisum")})
    out["n"] = np.zeros((T, S_), np.int32)
    stock_tabs = []
    bidx = [torch.tensor(s) for s in BUCKETS.values()]
    t0 = time.time()
    for ti, d in enumerate(fd.test):
        tsid = torch.nonzero(daily.eligible[d]).squeeze(1)
        n_all = tsid.numel()
        if n_all < 50:
            continue
        g = torch.Generator().manual_seed(7919 * d + 17)
        pick = tsid[torch.randperm(n_all, generator=g)[:n_stock].to(tsid.device)]
        b = pick.numel()
        base = tsid[torch.randint(n_all, (b * n_samp,), generator=g).to(tsid.device)]
        alpha = torch.rand(b * n_samp, generator=g).to(tsid.device)
        Xw, has = fd.window_bars(d, pick)
        Xb, _ = fd.window_bars(d, base)
        Xb[..., 6] = Xw[..., 6].repeat_interleave(n_samp, 0)  # x' keeps the stock's own bar mask
        Xd, ing = window_daily(daily, d, W, pick)
        Xdb, _ = window_daily(daily, d, W, base)
        sidx = torch.arange(b, device=tsid.device).repeat_interleave(n_samp)
        acc = {k: 0.0 for k in ("score", "gap", "phi_daily", "phi_bar", "phi_bar_lag0", "phi_bar_hist")}
        acc_b0 = torch.zeros(b, nb, device=tsid.device)
        acc_bh = torch.zeros(b, nb, device=tsid.device)
        acc_ch = torch.zeros(b, 6, device=tsid.device)
        for k, m in enumerate(models):
            with torch.no_grad(), amp():
                fx = m.cross(m.intra(Xw.view(-1, 49, 7)).view(b, W, -1).float(), has, Xd, ing)[:, 0].float()
            phib = torch.zeros(b, W, 49, 6, device=tsid.device)
            phid = torch.zeros(b, W, F, device=tsid.device)
            fb = torch.zeros(b * n_samp, device=tsid.device)
            for r0 in range(0, b * n_samp, rows_chunk):
                r1 = min(b * n_samp, r0 + rows_chunk)
                si = sidx[r0:r1]
                x, xb = Xw[si].float(), Xb[r0:r1].float()
                xd, xdb = Xd[si].float(), Xdb[r0:r1].float()
                a = alpha[r0:r1]
                with torch.no_grad(), amp():
                    fb[r0:r1] = m.cross(m.intra(xb.view(-1, 49, 7)).view(r1 - r0, W, -1).float(),
                                        has[si], xdb, ing[si])[:, 0].float()
                xi = (xb + a[:, None, None, None] * (x - xb)).requires_grad_(True)
                di = (xdb + a[:, None, None] * (xd - xdb)).requires_grad_(True)
                with amp():
                    s = m.cross(m.intra(xi.view(-1, 49, 7)).view(r1 - r0, W, -1).float(), has[si], di, ing[si])[:, 0]
                gx, gd = torch.autograd.grad(s.float().sum(), [xi, di])
                phib.index_add_(0, si, ((x - xb) * gx)[..., :6])
                phid.index_add_(0, si, (xd - xdb) * gd)
            phib /= n_samp
            phid /= n_samp
            fbm = fb.view(b, n_samp).mean(1)
            psum = phib.sum((1, 2, 3)) + phid.sum((1, 2))
            q_hi, q_lo = torch.quantile(fx, 0.9), torch.quantile(fx, 0.1)
            top, bot = fx >= q_hi, fx <= q_lo
            out["bar_abs"][ti, k] = phib.abs().mean(0).cpu().numpy()
            out["bar_ls"][ti, k] = (phib[top].mean(0) - phib[bot].mean(0)).cpu().numpy()
            out["daily_abs"][ti, k] = phid.abs().mean(0).cpu().numpy()
            out["daily_ls"][ti, k] = (phid[top].mean(0) - phid[bot].mean(0)).cpu().numpy()
            out["fx"][ti, k], out["fbase"][ti, k], out["phisum"][ti, k] = float(fx.mean()), float(fbm.mean()), float(psum.mean())
            out["n"][ti, k] = b
            acc["score"] = acc["score"] + fx / S_
            acc["gap"] = acc["gap"] + (fx - fbm) / S_
            acc["phi_daily"] = acc["phi_daily"] + phid.sum((1, 2)) / S_
            acc["phi_bar"] = acc["phi_bar"] + phib.sum((1, 2, 3)) / S_
            acc["phi_bar_lag0"] = acc["phi_bar_lag0"] + phib[:, -1].sum((1, 2)) / S_
            acc["phi_bar_hist"] = acc["phi_bar_hist"] + phib[:, :-1].sum((1, 2, 3)) / S_
            for j, ix in enumerate(bidx):
                acc_b0[:, j] += phib[:, -1, ix.to(phib.device)].sum((1, 2)) / S_
                acc_bh[:, j] += phib[:, :-1, ix.to(phib.device)].sum((1, 2, 3)) / S_
            acc_ch += phib.sum((1, 2)) / S_
        tab = {"date": np.full(b, daily.dates[d]), "code": np.array(daily.codes)[pick.cpu().numpy()],
               "y_raw_5": y5[d, pick].cpu().numpy()}
        for kk, v in acc.items():
            tab[kk] = v.cpu().numpy()
        tab["phi_sum"] = tab["phi_daily"] + tab["phi_bar"]
        for j, bn in enumerate(BUCKETS):
            tab[f"phi_lag0_{bn}"] = acc_b0[:, j].cpu().numpy()
        for j, bn in enumerate(BUCKETS):
            tab[f"phi_hist_{bn}"] = acc_bh[:, j].cpu().numpy()
        for j, c in enumerate(CHANNELS):
            tab[f"phi_ch_{c}"] = acc_ch[:, j].cpu().numpy()
        stock_tabs.append(pl.DataFrame(tab))
        if ti == 0 or (ti + 1) % 25 == 0 or ti + 1 == T:
            el = time.time() - t0
            log(f"    shap day {ti + 1}/{T} {daily.dates[d]}  {el / (ti + 1):.2f}s/day  eta {el / (ti + 1) * (T - ti - 1) / 60:.1f} min")
    # lag axis: 0 = signal day t (the model sees oldest first)
    for k in ("bar_abs", "bar_ls", "daily_abs", "daily_ls"):
        out[k] = out[k][:, :, ::-1].copy()
    stock = pl.concat(stock_tabs).with_columns(pl.col(pl.Float64).cast(pl.Float32))
    gap, ps = stock["gap"].to_numpy(), stock["phi_sum"].to_numpy()
    log(f"  shap done in {(time.time() - t0) / 60:.1f} min; completeness: corr(sum phi, f(x) - E f(x')) "
        f"{np.corrcoef(gap, ps)[0, 1]:.3f}, mean |sum phi - gap| / std(gap) {np.abs(ps - gap).mean() / gap.std():.3f}")
    return out, stock


# ----------------------------------------------------------------------------------------------- report


def report(exp: str, folds: list[str], cfg: dict, xdir: Path) -> None:
    from astock2.evaluate import nw_t

    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_width_chars(200)
    pf = [xdir / f"perm_{exp}_{f}.parquet" for f in folds]
    if all(p.exists() for p in pf):
        P = pl.concat([pl.read_parquet(p) for p in pf]).filter(pl.col("signal") == "3s")
        base = P.filter(pl.col("group") == "base").select("date", pl.col("rank_ic").alias("ic0"))
        D = (P.filter(pl.col("group") != "base").join(base, on="date")
             .with_columns(drop=pl.col("ic0") - pl.col("rank_ic"), year=pl.col("date").str.slice(0, 4)))
        res = []
        for (g, k, v), sub in D.group_by(["group", "kind", "variant"], maintain_order=True):
            sub = sub.sort("date").filter(pl.col("drop").is_not_nan())
            x = sub["drop"].to_numpy()
            r = dict(group=g, kind=k, variant=v, ic_drop=float(x.mean()), t_hac=nw_t(x),
                     drop_pct=float(x.mean() / sub["ic0"].mean()), days=len(x))
            for y, sy in sub.group_by("year"):
                r[f"drop_{y[0]}"] = float(sy["drop"].mean())
            res.append(r)
        R = pl.DataFrame(res)
        R = R.select([c for c in R.columns if not c.startswith("drop_2")] + sorted(c for c in R.columns if c.startswith("drop_2")))
        R.write_csv(xdir / f"explain_summary_{exp}.csv", float_precision=6)
        print(f"== permutation: base rank IC (3s) {base['ic0'].fill_nan(None).mean():.4f}; drop = base - permuted (HAC t)")
        for kind in ["daily", "bars", "half", "bucket", "channel"]:
            print(R.filter(pl.col("kind") == kind).select("group", "variant", "ic_drop", "t_hac", "drop_pct", *[c for c in R.columns if c.startswith("drop_2")]))
        sl = R.filter((pl.col("kind") == "slot") & (pl.col("variant") == "all")).sort("ic_drop", descending=True)
        print("== top 12 single slots (variant all)")
        labs = slot_labels()
        print(sl.head(12).with_columns(label=pl.Series([labs[int(g[5:])] for g in sl.head(12)["group"]]))
              .select("group", "label", "ic_drop", "t_hac"))
    sf = [xdir / f"shap_day_{exp}_{f}.npz" for f in folds]
    if all(p.exists() for p in sf):
        Z = [np.load(p, allow_pickle=True) for p in sf]
        bar = np.concatenate([z["bar_abs"] for z in Z]).mean((0, 1))          # [lag, slot, ch]
        dly = np.concatenate([z["daily_abs"] for z in Z]).mean((0, 1))        # [lag, F]
        tot = bar.sum() + dly.sum()
        feats = list(Z[0]["features"])
        labs = slot_labels()
        rows = [dict(part="total", name="bars", share=bar.sum() / tot), dict(part="total", name="daily", share=dly.sum() / tot),
                dict(part="total", name="bars_lag0", share=bar[0].sum() / tot), dict(part="total", name="bars_hist", share=bar[1:].sum() / tot)]
        rows += [dict(part="slot_lag0", name=labs[s], share=bar[0, s].sum() / bar[0].sum()) for s in range(49)]
        rows += [dict(part="slot_all", name=labs[s], share=bar[:, s].sum() / bar.sum()) for s in range(49)]
        rows += [dict(part="bucket_lag0", name=n, share=bar[0, s].sum() / bar[0].sum()) for n, s in BUCKETS.items()]
        rows += [dict(part="bucket_all", name=n, share=bar[:, s].sum() / bar.sum()) for n, s in BUCKETS.items()]
        rows += [dict(part="channel", name=c, share=bar[..., i].sum() / bar.sum()) for i, c in enumerate(CHANNELS)]
        rows += [dict(part="lag_bars", name=str(l), share=bar[l].sum() / bar.sum()) for l in range(bar.shape[0])]
        rows += [dict(part="lag_daily", name=str(l), share=dly[l].sum() / dly.sum()) for l in range(dly.shape[0])]
        rows += [dict(part="feature", name=f, share=dly[:, i].sum() / dly.sum()) for i, f in enumerate(feats)]
        S = pl.DataFrame(rows)
        S.write_csv(xdir / f"shap_summary_{exp}.csv", float_precision=6)
        print("== SHAP (expected gradients): share of mean |phi|")
        for part in ["total", "bucket_lag0", "bucket_all", "channel"]:
            print(S.filter(pl.col("part") == part))
        print(S.filter(pl.col("part") == "lag_bars").head(6))
        print(S.filter(pl.col("part") == "feature").sort("share", descending=True).head(10))


# ----------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="run name under runs_root, e.g. i5_nom")
    ap.add_argument("--mode", default="cold")
    ap.add_argument("--folds", nargs="*", default=["F24", "F25", "F26"])
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--days", type=int, help="only the first N test days of each fold (quick check)")
    ap.add_argument("--kinds", nargs="*", default=KINDS, choices=KINDS, help="permutation groups")
    ap.add_argument("--repeats", type=int, default=1, help="permutations per group")
    ap.add_argument("--no-perm", action="store_true")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--shap-stocks", type=int, default=1000, help="sampled stocks per test day")
    ap.add_argument("--shap-samples", type=int, default=16, help="(baseline, alpha) draws per stock-day")
    ap.add_argument("--budget", type=int, default=2_000_000, help="bar tokens per backward pass")
    ap.add_argument("--report", action="store_true", help="only print / write the summary tables")
    ap.add_argument("--force", action="store_true", help="redo folds whose outputs exist")
    ap.add_argument("--tag", default="", help="suffix of the output names (e.g. _test)")
    a = ap.parse_args()

    here = config.load("i5")  # this machine's paths (ASTOCK_PATHS)
    exp_dir = Path(here["paths"]["runs_root"]) / a.exp / a.mode
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = here["paths"]
    cfg["data"]["bar_cache"] = here["data"].get("bar_cache")
    xdir = Path(here["paths"]["export_root"]) / "explain"
    xdir.mkdir(parents=True, exist_ok=True)
    name = a.exp + a.tag
    if a.report:
        report(name, a.folds, cfg, xdir)
        return
    if cfg["data"]["intraday"] != "bar5":
        raise SystemExit("the slot / bucket tables are for 5-minute bars (49 per day); this run is "
                         + cfg["data"]["intraday"])
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    daily = DailyStore(cfg["paths"]["data_root"], dev, drop=cfg["data"].get("drop_features"))
    store = BarStore(cfg["paths"]["data_root"], "5m", daily.dates, ram=False, cache=cfg["data"].get("bar_cache"))
    log(f"{a.exp}: daily F={daily.F}, folds {a.folds}")
    for fold in a.folds:
        fdir = exp_dir / fold
        seeds = a.seeds if a.seeds else sorted(int(p.name[1:]) for p in fdir.glob("s*") if (p / "DONE").exists())
        out_p = xdir / f"perm_{name}_{fold}.parquet"
        out_d, out_s = xdir / f"shap_day_{name}_{fold}.npz", xdir / f"shap_stock_{name}_{fold}.parquet"
        do_perm = not a.no_perm and (a.force or not out_p.exists())
        do_shap = not a.no_shap and (a.force or not out_d.exists())
        if not (do_perm or do_shap):
            log(f"{fold}: outputs exist, skipped")
            continue
        models = []
        for s in seeds:
            m = Model(cfg, daily.F).to(dev)
            m.load_state_dict(torch.load(fdir / f"s{s}" / "ckpt_best.pt", map_location=dev, weights_only=True))
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            models.append(m)
        fd = FoldData(cfg, fold, daily, store, dev, a.days)
        log(f"{fold}: seeds {seeds}, {len(fd.test)} test days {daily.dates[fd.test[0]]}..{daily.dates[fd.test[-1]]}, "
            f"{len(fd.seq)} days of bars on the GPU")
        if do_perm:
            P = run_perm(fd, daily, models, seeds, a.kinds, a.repeats, cfg["model"]["d"], log)
            P.write_parquet(out_p)
            b = P.filter(pl.col("group") == "base")
            log("  base rank IC " + ", ".join(f"{s} {b.filter(pl.col('signal') == s)['rank_ic'].mean():.4f}"
                                              for s in ["3s"] + [f"s{x}" for x in seeds]))
        if do_shap:
            out, stock = run_shap(fd, daily, models, seeds, a.shap_stocks, a.shap_samples, a.budget, log)
            np.savez_compressed(out_d, **out, dates=np.array([daily.dates[d] for d in fd.test]), seeds=np.array(seeds),
                                slots=np.array(slot_labels()), channels=np.array(CHANNELS),
                                features=np.array(daily.feature_names), buckets=np.array(list(BUCKETS)))
            stock.write_parquet(out_s)
        del fd, models
        torch.cuda.empty_cache()
    log(f"all done ({(time.time() - t0) / 60:.1f} min)")
    report(name, a.folds, cfg, xdir)


if __name__ == "__main__":
    main()
