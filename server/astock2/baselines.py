"""Ridge and LightGBM baselines on the same folds, labels, purging and output format as the Transformer runs.

    python -m astock2.baselines --model ridge --features d          # 72 daily features
    python -m astock2.baselines --model lgb   --features di         # + hand-made intraday factors from 5m bars
    python -m astock2.baselines --model lgb --features di --folds F24 F25 F26 --allow-test

Feature sets: d = the model's 72 standardised daily features at t; di = d + 17 intraday factors of day t computed
from the 5-minute bars (segment returns, realised vol / skew / kurtosis, up-vol share, price-volume correlation,
volume profile, efficiency ...) + 5-day means of 8 of them, each cross-sectionally winsorised and z-scored per day.
Target y_cs_5; model selection (ridge alpha, LightGBM rounds) by validation rank IC against y_raw_5.
Output: runs/<model>_<features>/cold/<fold>/s0/{pred_val,pred_test}.csv, summary.json, DONE.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from astock2 import config, metrics

INTRA = ["auc", "am1", "am2", "pm1", "last", "rv", "upshare", "rskew", "rkurt", "vs_open", "vs_close", "vs_cv",
         "corr_rv", "corr_absr_v", "hl", "eff", "vw_ret"]
INTRA_MA5 = ["rv", "rskew", "last", "corr_rv", "vs_close", "eff", "upshare", "auc"]


def _rowcorr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def intra_day(X: np.ndarray) -> np.ndarray:
    """X [N, 49, 7] (ret, hi, lo, oc, vshare, vrel, mask) -> [N, len(INTRA)] raw factors."""
    X = X.astype(np.float32)
    ret, hi, lo, vs = X[..., 0], X[..., 1], X[..., 2], X[..., 4]
    r, v = ret[:, 1:], vs[:, 1:]
    s2 = (r * r).sum(1) + 1e-8
    with np.errstate(invalid="ignore", divide="ignore"):
        f = [ret[:, 0], r[:, 0:6].sum(1), r[:, 6:24].sum(1), r[:, 24:42].sum(1), r[:, 42:48].sum(1), np.sqrt(s2),
             (np.clip(r, 0, None) ** 2).sum(1) / s2, np.sqrt(48) * (r ** 3).sum(1) / s2 ** 1.5, 48 * (r ** 4).sum(1) / s2 ** 2,
             vs[:, 0:7].sum(1), vs[:, 43:49].sum(1), v.std(1) / (v.mean(1) + 1e-8), _rowcorr(r, v), _rowcorr(np.abs(r), v),
             (hi - lo)[:, 1:].mean(1), np.abs(r.sum(1)) / (np.abs(r).sum(1) + 1e-8),
             (r * v).sum(1) / (v.sum(1) + 1e-8) - r.mean(1)]
    return np.stack(f, 1)


def zscore_day(a: np.ndarray) -> np.ndarray:
    """[S, K] with NaN = missing -> winsorised (1/99%) z-scores clipped to +-5, NaN kept."""
    out = np.full_like(a, np.nan)
    for k in range(a.shape[1]):
        x = a[:, k]
        ok = np.isfinite(x)
        if ok.sum() < 30:
            continue
        lo, hi = np.percentile(x[ok], [1, 99])
        y = np.clip(x[ok], lo, hi)
        sd = y.std()
        out[ok, k] = np.clip((y - y.mean()) / (sd if sd > 0 else 1), -5, 5)
    return out


def build_intra(cfg: dict, D: int, S: int, path: Path) -> np.ndarray:
    if path.exists():
        return np.load(path, mmap_mode="r")
    from astock2.data import BarStore
    cal = pl.read_csv(Path(cfg["paths"]["data_root"]) / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})
    store = BarStore(cfg["paths"]["data_root"], "5m", cal["date"].to_list(), False, 4, cfg["data"].get("bar_cache"))
    K = len(INTRA)
    Z = np.full((D, S, K), np.nan, np.float32)
    t0 = time.time()

    def one(d):
        h = store.load_host(d)
        if h is None:
            return
        sid, X = h
        raw = np.full((S, K), np.nan, np.float32)
        raw[sid] = intra_day(X)
        Z[d] = zscore_day(raw)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(D)))
    ma = []
    for name in INTRA_MA5:  # 5-day mean of the standardised factor (days with data only)
        z = Z[..., INTRA.index(name)]
        ok = np.isfinite(z)
        cs = np.nancumsum(np.nan_to_num(z), 0)
        cn = np.cumsum(ok, 0)
        s5 = cs - np.vstack([np.zeros((5, S)), cs[:-5]])
        n5 = cn - np.vstack([np.zeros((5, S)), cn[:-5]])
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(n5 >= 3, s5 / n5, np.nan)
        ma.append(np.stack([zscore_day(m[d][:, None])[:, 0] for d in range(D)]))
    F = np.concatenate([Z, np.stack(ma, -1)], -1)
    F = np.nan_to_num(F, nan=0.0).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, F)
    print(f"  intraday factors {F.shape} built in {time.time() - t0:.0f}s -> {path}", flush=True)
    return np.load(path, mmap_mode="r")


class Data:
    def __init__(self, cfg: dict, features: str, drop: list[str]):
        root = Path(cfg["paths"]["data_root"])
        self.dates = pl.read_csv(root / "meta" / "calendar.csv", schema_overrides={"date": pl.Utf8})["date"].to_list()
        self.codes = pl.read_csv(root / "meta" / "stocks.csv", schema_overrides={"code": pl.Utf8})["code"].to_list()
        a = np.load(root / "daily" / "arrays.npz")
        self.eligible = a["eligible"]
        self.y = {k: a[k] for k in ("y_raw_5", "y_cs_5", "y_raw_20", "y_cs_20")}
        self.end5 = a["end_5"].astype(np.int64)
        self.Xd = np.load(root / "daily" / "X_daily.npy", mmap_mode="r")
        D, S = self.eligible.shape
        self.Xi = build_intra(cfg, D, S, Path(cfg["paths"]["runs_root"]).parent / "derived" / "intra_feats_5m.npy") \
            if features == "di" else None
        names = [f["name"] for f in json.loads((root / "daily" / "features.json").read_text(encoding="utf-8"))["features"]]
        self.keep = np.array([i for i, n in enumerate(names) if not any(n.startswith(p) for p in drop)])
        self.names = [names[i] for i in self.keep] + (INTRA + [n + "_ma5" for n in INTRA_MA5] if self.Xi is not None else [])

    def first(self, d):
        import bisect
        return bisect.bisect_left(self.dates, d)

    def last(self, d):
        import bisect
        return bisect.bisect_right(self.dates, d) - 1

    def rows(self, d0: int, d1: int, label_end_before: int | None, need_label: bool):
        sl = slice(d0, d1 + 1)
        m = self.eligible[sl].copy()
        if need_label:
            m &= np.isfinite(self.y["y_cs_5"][sl])
            if label_end_before is not None:
                e = self.end5[sl]
                m &= (e >= 0) & (e < label_end_before)
        di, si = np.nonzero(m)
        return di + d0, si

    def X(self, di, si) -> np.ndarray:
        parts = [np.asarray(self.Xd[di, si], dtype=np.float32)[:, self.keep]]
        if self.Xi is not None:
            parts.append(np.asarray(self.Xi[di, si], dtype=np.float32))
        return np.concatenate(parts, 1)


def day_groups(di: np.ndarray):
    o = np.argsort(di, kind="stable")
    b = np.flatnonzero(np.diff(di[o])) + 1
    return np.split(o, b)


def mean_rank_ic(pred: np.ndarray, y: np.ndarray, groups) -> float:
    out = []
    for g in groups:
        p, t = pred[g], y[g]
        ok = np.isfinite(t)
        if ok.sum() < 30:
            continue
        out.append(np.corrcoef(p[ok].argsort().argsort(), t[ok].argsort().argsort())[0, 1])
    return float(np.mean(out)) if out else float("nan")


def summarize(D: Data, di, si, pred, label_end_before):
    y = D.y["y_raw_5"][di, si].astype(np.float64)
    if label_end_before is not None:
        e = D.end5[di, si]
        y = np.where((e >= 0) & (e < label_end_before), y, np.nan)
    ics, rics, tops = [], [], []
    for g in day_groups(di):
        s, t = torch.from_numpy(pred[g].astype(np.float64)), torch.from_numpy(y[g])
        ic, ric = metrics.day_ic(s, t)
        ics.append(ic)
        rics.append(ric)
        tops.append(metrics.top_spread(s, t))
    return metrics.summarize(ics, rics, tops)


def write_preds(D: Data, di, si, pred, path: Path):
    cols = {"date": np.array(D.dates)[di], "code": np.array(D.codes)[si], "score_5": pred.astype(np.float32)}
    for k in ("y_raw_5", "y_cs_5", "y_raw_20", "y_cs_20"):
        cols[k] = D.y[k][di, si]
    pl.DataFrame(cols).write_csv(path, float_precision=6)


def fit_ridge(Xtr, ytr, Xva, yva_raw, gva, log):
    mu = Xtr.mean(0)
    A = np.zeros((Xtr.shape[1], Xtr.shape[1]))
    b = np.zeros(Xtr.shape[1])
    for i in range(0, len(Xtr), 1_000_000):
        x = Xtr[i:i + 1_000_000].astype(np.float64) - mu
        A += x.T @ x
        b += x.T @ (ytr[i:i + 1_000_000] - ytr.mean())
    n = len(Xtr)
    best = (-np.inf, None, None)
    for lam in (1e-2, 1e-1, 1, 10, 100, 1000):
        w = np.linalg.solve(A + lam * n * 1e-3 * np.eye(len(b)), b)
        ic = mean_rank_ic((Xva - mu) @ w, yva_raw, gva)
        log(f"    ridge lambda {lam:g}: val rank IC {ic:.4f}")
        if ic > best[0]:
            best = (ic, lam, w)
    log(f"    -> lambda {best[1]:g}")
    w = best[2]
    return (lambda X: (X - mu) @ w), {"lambda": best[1], "val_rank_ic_sel": best[0]}


def fit_lgb(Xtr, ytr, Xva, yva_raw, gva, log, seed=0, threads=10):
    import lightgbm as lgb
    params = dict(objective="regression", learning_rate=0.02, num_leaves=63, min_data_in_leaf=5000,
                  feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, max_bin=63,
                  num_threads=threads, verbose=-1, seed=seed)
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=True)
    hist = []
    state = {"best": -np.inf, "it": 0}

    def cb(env):  # every 20 rounds: validation rank IC; stop after 200 rounds without improvement
        it = env.iteration + 1
        if it % 20:
            return
        ic = mean_rank_ic(env.model.predict(Xva, num_iteration=it), yva_raw, gva)
        hist.append((it, ic))
        if ic > state["best"]:
            state.update(best=ic, it=it)
        if it % 100 == 0:
            log(f"    lgb round {it}: val rank IC {ic:.4f} (best {state['best']:.4f}@{state['it']})")
        if it - state["it"] >= 200:  # lgb.train catches this and returns the booster built so far
            raise lgb.callback.EarlyStopException(state["it"] - 1, [])

    bst = lgb.train(params, dtr, num_boost_round=3000, callbacks=[cb])
    return bst, state, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ridge", "lgb"], required=True)
    ap.add_argument("--features", choices=["d", "di"], default="d")
    ap.add_argument("--folds", nargs="*", default=["F21", "F22", "F23"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--drop", nargs="*", default=["m_"], help="feature-name prefixes to leave out (default: market-level m_*)")
    ap.add_argument("--name")
    a = ap.parse_args()
    cfg = config.load("i5")
    name = a.name or f"{a.model}_{a.features}"
    for f in a.folds:
        if cfg["folds"][f]["role"] == "test" and not a.allow_test:
            raise SystemExit(f"{f} is a strict test fold; pass --allow-test once the model choices are frozen")
    t0 = time.time()
    D = Data(cfg, a.features, a.drop)
    print(f"[{time.strftime('%H:%M:%S')}] {name}: {len(D.names)} features, data in {time.time() - t0:.0f}s", flush=True)
    for fold in a.folds:
        rd = Path(cfg["paths"]["runs_root"]) / name / "cold" / fold / "s0"
        if (rd / "DONE").exists():
            print(f"  skip {fold}: DONE", flush=True)
            continue
        rd.mkdir(parents=True, exist_ok=True)
        logf = open(rd / "train.log", "a", encoding="utf-8")

        def log(msg):
            line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
            print(line, flush=True)
            logf.write(line + "\n")

        f = cfg["folds"][fold]
        tr0, tr1 = D.first(f["train"][0]), D.last(f["train"][1])
        v0, v1 = D.first(f["val"][0]), D.last(f["val"][1])
        te0, te1 = D.first(f["test"][0]), D.last(f["test"][1])
        t1 = time.time()
        di, si = D.rows(tr0, tr1, v0, True)
        Xtr, ytr = D.X(di, si), D.y["y_cs_5"][di, si].astype(np.float32)
        vdi, vsi = D.rows(v0, v1, None, False)
        Xva = D.X(vdi, vsi)
        e = D.end5[vdi, vsi]
        yva = np.where((e >= 0) & (e < te0), D.y["y_raw_5"][vdi, vsi], np.nan)
        gva = day_groups(vdi)
        log(f"== {name} {fold}: train {D.dates[tr0]}..{D.dates[tr1]} {len(ytr):,} rows x {Xtr.shape[1]} | val {len(vdi):,} rows")
        if a.model == "ridge":
            predict, info = fit_ridge(Xtr, ytr, Xva, yva, gva, log)
        else:
            bst, state, hist = fit_lgb(Xtr, ytr, Xva, yva, gva, log, threads=a.threads)
            it = state["it"]
            predict = lambda X, b=bst, n=it: b.predict(X, num_iteration=n)  # noqa: E731
            imp = sorted(zip(D.names, bst.feature_importance("gain")), key=lambda x: -x[1])[:15]
            info = {"best_round": it, "val_rank_ic_sel": state["best"], "top_gain": [(n, float(g)) for n, g in imp]}
            pl.DataFrame(hist, schema=["round", "val_rank_ic"], orient="row").write_csv(rd / "metrics.csv")
            log(f"    -> best round {it}, top features: {', '.join(n for n, _ in imp[:8])}")
        del Xtr, ytr
        tdi, tsi = D.rows(te0, te1, None, False)
        pv, pt = predict(Xva), predict(D.X(tdi, tsi))
        write_preds(D, vdi, vsi, pv, rd / "pred_val.csv")
        write_preds(D, tdi, tsi, pt, rd / "pred_test.csv")
        summ = dict(exp=name, mode="cold", fold=fold, seed=0, best_epoch=info.get("best_round"), epochs_run=None,
                    val=summarize(D, vdi, vsi, pv, te0), test=summarize(D, tdi, tsi, pt, None), info=info,
                    train_seconds=time.time() - t1)
        (rd / "summary.json").write_text(json.dumps(summ, indent=1))
        (rd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"done: val rankIC {summ['val']['rank_ic']:.4f} | test rankIC {summ['test']['rank_ic']:.4f} "
            f"(ICIR {summ['test']['rank_icir']:.3f}) | {(time.time() - t1) / 60:.1f} min")
        logf.close()


if __name__ == "__main__":
    main()
