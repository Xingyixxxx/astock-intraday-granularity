"""Permutation importance of tick input groups for a trained tick model (does it use order-level information?).

    python -m astock2.tick_perm --exp tick_nom --mode warm --folds F24 F25 F26        # every finished seed
    python -m astock2.tick_perm --exp tick_nom --mode warm --report                    # summary only

For every strict test day of a fold, the model's test predictions are recomputed with one group of trade
features taken from another stock of the same day (one random stock permutation per day and variant, the same
for every seed); the stock's own trade stream (count, timing, slot, all other features) is kept. The donor
trade is the one at the same relative position in the donor's stream (position * n_donor / n_own), and the
donor's features are computed with the donor's own reference levels, so values stay in distribution.
Every day of the 20-day window is permuted (all lags), because z of earlier days is re-encoded as well.

Encoding variants (each re-encodes every day):
  base          nothing changed (reproduces pred_test.csv up to bf16 noise)
  order         aggr_first, pass_first, aggr, pass from the donor stock  (= what X4 removes)
  order_size    aggr, pass (cumulative aggressive / passive order amount relative to the stock's level)
  order_first   aggr_first, pass_first (first fill of the aggressive / passive order)
  order_within  the four order features shuffled across the trades of the same stock-day (stock-level
                distribution kept, trade-level alignment lost)
  side          buy, sell flags from the donor (reference: trade sign)
Free variants (from the base encodings, no re-encoding):
  intra_all     whole intraday embedding z swapped between stocks on all 20 lags (all tick information)
  intra_lag0    z swapped on the signal day only
  daily         daily features swapped between stocks on all lags
Importance = drop of the daily rank IC (score vs y_raw_5). Signal "ms" = mean of the seeds' percentile ranks.

Outputs in <export_root>/explain_tick/: perm_<exp>_<fold>_s<seed>.parquet (date, code, y_raw_5, one score column
per variant) and tick_perm_summary_<exp>.csv (--report).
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
from astock2.data import DailyStore, DayLoader, TickStore
from astock2.models import TICK_FEATURES, Model, TickEncoder

ENC_VARIANTS = {
    "base": None,
    "order": ("cross", ["aggr_first", "pass_first", "aggr", "pass"]),
    "order_size": ("cross", ["aggr", "pass"]),
    "order_first": ("cross", ["aggr_first", "pass_first"]),
    "order_within": ("within", ["aggr_first", "pass_first", "aggr", "pass"]),
    "side": ("cross", ["buy", "sell"]),
}
FREE_VARIANTS = ["intra_all", "intra_lag0", "daily"]
COLS_USED = ("dt", "dp", "prel", "lamt", "side", "aggr", "pas")

# ---- donor patch: TickEncoder.features replaces some columns with the donor trades' features
_G: dict = {"idx": None}
_orig_features = TickEncoder.features


def _patched_features(self, c, a, b, seg_local, ref):
    f = _orig_features(self, c, a, b, seg_local, ref)
    if _G["idx"] is None:
        return f
    idx = _G["idx"][a:b]
    cs = {k: c[k][idx] for k in COLS_USED}
    fd = _orig_features(self, cs, 0, b - a, _G["jseg"][a:b], _G["ref"])
    cols = _G["cols"]
    f[:, cols] = fd[:, cols]
    return f


TickEncoder.features = _patched_features


def set_donor(day, how: str | None, names: list[str] | None, seed: int) -> None:
    if how is None:
        _G["idx"] = None
        return
    ss = day.seg_start
    n_seg = ss.numel() - 1
    cnt = ss[1:] - ss[:-1]
    dev = ss.device
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    seg = torch.repeat_interleave(torch.arange(n_seg, device=dev), cnt)
    pos = torch.arange(day.n, device=dev) - ss[:-1][seg]
    if how == "cross":
        perm = torch.randperm(n_seg, generator=g).to(dev)
        j = perm[seg]
        idx = ss[:-1][j] + torch.div(pos * cnt[j], cnt[seg], rounding_mode="floor")
        del seg
        _G["jseg"] = j
    else:  # within: random order of the stock's own trades
        r = torch.rand(day.n, generator=torch.Generator(device=dev).manual_seed(int(seed)), device=dev, dtype=torch.float64)
        idx = torch.sort(seg.double() + r).indices
        _G["jseg"] = seg
    del pos
    _G["idx"] = idx
    _G["ref"] = day.ref
    _G["cols"] = [TICK_FEATURES.index(n) for n in names]


def amp(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def encode(model, day, budget: int, dev):
    ss = day.seg_start.cpu().numpy()
    n_seg = len(ss) - 1
    zs, s0 = [], 0
    with amp(dev):
        while s0 < n_seg:
            s1 = min(max(int(np.searchsorted(ss, ss[s0] + budget, side="right")) - 1, s0 + 1), n_seg)
            zs.append(model.intra(day, s0, s1))
            s0 = s1
    return torch.cat(zs).float()


def subset_host(host, k: int):
    seg_sid, seg_start, cols, n, ref = host
    k = min(k, len(seg_sid))
    m = int(seg_start[k])
    return seg_sid[:k], seg_start[:k + 1], {c: v[:m] for c, v in cols.items()}, m, ref[:k]


@torch.no_grad()
def run_fold(cfg, fold, seeds, fdir, daily, store, dev, variants, budget, days_lim, max_stocks, log):
    W = cfg["data"]["window"]
    f = cfg["folds"][fold]
    te0, te1 = daily.first_on_or_after(f["test"][0]), daily.last_on_or_before(f["test"][1])
    test = list(range(te0, te1 + 1))[: days_lim or None]
    seq = list(range(max(0, test[0] - W + 1), test[-1] + 1))
    pos = {d: i for i, d in enumerate(seq)}
    models = []
    for s in seeds:
        m = Model(cfg, daily.F).to(dev)
        m.load_state_dict(torch.load(fdir / f"s{s}" / "ckpt_best.pt", map_location=dev, weights_only=True))
        m.eval()
        models.append(m)
    enc_v = [v for v in variants if v in ENC_VARIANTS]
    free_v = [v for v in variants if v in FREE_VARIANTS]
    d_model = cfg["model"]["d"]
    cache = {(si, v): torch.zeros(len(seq), daily.S, d_model, dtype=torch.bfloat16, device=dev)
             for si in range(len(seeds)) for v in enc_v}
    ok = torch.zeros(len(seq), daily.S, dtype=torch.bool, device=dev)
    rows = {si: {v: [] for v in enc_v + free_v} for si in range(len(seeds))}
    meta = []
    y = daily.y["y_raw_5"]
    t0 = time.time()
    it = DayLoader(store, seq, cfg["train"]["prefetch"], cfg["train"].get("load_workers", 1))
    for k, (d, host) in enumerate(it):
        if host is not None:
            if max_stocks:
                host = subset_host(host, max_stocks)
            day = store.to_device(host, dev)
            sid = day.seg_sid
            for vi, v in enumerate(enc_v):
                spec = ENC_VARIANTS[v]
                set_donor(day, *(spec if spec else (None, None)), seed=1_000_003 * (vi + 1) + d)
                for si, m in enumerate(models):
                    cache[(si, v)][pos[d], sid] = encode(m, day, budget, dev).to(torch.bfloat16)
                _G["idx"] = _G["jseg"] = _G["ref"] = None
            ok[pos[d], sid] = True
            del day
        if d >= test[0]:
            tsid = torch.nonzero(daily.eligible[d]).squeeze(1)
            if tsid.numel() == 0:
                continue
            lo = d - W + 1
            dd = torch.arange(lo, d + 1, device=dev)
            valid = dd >= seq[0]
            pi = (dd - seq[0]).clamp_min(0)
            has = (ok[pi[:, None], tsid[None, :]] & valid[:, None]).T
            dc_ = dd.clamp_min(0)
            Xd = daily.X[dc_[:, None], tsid[None, :]].permute(1, 0, 2)
            ing = (daily.in_grid[dc_[:, None], tsid[None, :]] & (dd >= 0)[:, None]).T
            p = torch.randperm(tsid.numel(), generator=torch.Generator().manual_seed(7_000_001 + d)).to(dev)
            for si, m in enumerate(models):
                for v in enc_v:
                    Z = cache[(si, v)][pi[:, None], tsid[None, :]].permute(1, 0, 2).float()
                    with amp(dev):
                        rows[si][v].append(m.cross(Z, has, Xd, ing)[:, 0].float().cpu())
                    if v == "base":
                        for fv in free_v:
                            Z2, h2, X2, i2 = Z, has, Xd, ing
                            if fv == "intra_all":
                                Z2, h2 = Z[p], has[p]
                            elif fv == "intra_lag0":
                                Z2, h2 = Z.clone(), has.clone()
                                Z2[:, -1], h2[:, -1] = Z[p, -1], has[p, -1]
                            else:
                                X2, i2 = Xd[p], ing[p]
                            with amp(dev):
                                rows[si][fv].append(m.cross(Z2, h2, X2, i2)[:, 0].float().cpu())
            meta.append((d, tsid.cpu(), y[d, tsid].float().cpu()))
        if (k + 1) % 20 == 0 or k + 1 == len(seq):
            el = time.time() - t0
            log(f"  {fold}: {k + 1}/{len(seq)} days, {el / 60:.1f} min, eta {(len(seq) - k - 1) * el / (k + 1) / 60:.1f} min")
    dates, codes = np.array(daily.dates), np.array(daily.codes)
    out = {}
    for si, s in enumerate(seeds):
        cols = {"date": np.concatenate([np.full(t.numel(), dates[d]) for d, t, _ in meta]),
                "code": codes[torch.cat([t for _, t, _ in meta]).numpy()],
                "y_raw_5": torch.cat([yy for _, _, yy in meta]).numpy()}
        for v, lst in rows[si].items():
            cols[v] = torch.cat(lst).numpy().astype(np.float32)
        out[s] = pl.DataFrame(cols)
    return out


def day_ics(P: pl.DataFrame, variants: list[str]) -> pl.DataFrame:
    """P: date, y_raw_5, <variant> columns -> rank IC per date and variant."""
    res = []
    for (date,), g in P.group_by(["date"], maintain_order=True):
        yy = torch.from_numpy(g["y_raw_5"].to_numpy().astype(np.float64))
        r = {"date": date, "n": g.height}
        for v in variants:
            r[v] = metrics.day_ic(torch.from_numpy(g[v].to_numpy().astype(np.float64)), yy)[1]
        res.append(r)
    return pl.DataFrame(res).sort("date")


def report(exp: str, folds: list[str], xdir: Path) -> None:
    from astock2.evaluate import nw_t

    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_width_chars(200)
    per_seed = {}
    for f in folds:
        for p in sorted(xdir.glob(f"perm_{exp}_{f}_s*.parquet")):
            per_seed.setdefault(int(p.stem.rsplit("_s", 1)[1]), []).append(pl.read_parquet(p))
    if not per_seed:
        print("no permutation outputs")
        return
    seeds = sorted(per_seed)
    P = {s: pl.concat(v) for s, v in per_seed.items()}
    variants = [c for c in P[seeds[0]].columns if c not in ("date", "code", "y_raw_5")]
    signals = {f"s{s}": P[s] for s in seeds}
    if len(seeds) > 1:  # mean of percentile ranks per day (rows of every seed are aligned)
        for s in seeds[1:]:
            assert P[s].select("date", "code").equals(P[seeds[0]].select("date", "code"))
        ms = P[seeds[0]].select("date", "code", "y_raw_5")
        for v in variants:
            acc = None
            for s in seeds:
                r = P[s].select((pl.col(v).rank().over("date") / pl.len().over("date")).alias("r"))["r"]
                acc = r if acc is None else acc + r
            ms = ms.with_columns((acc / len(seeds)).alias(v))
        signals["ms"] = ms
    out = []
    for sig, S in signals.items():
        IC = day_ics(S, variants).with_columns(year=pl.col("date").str.slice(0, 4))
        b = IC["base"].to_numpy()
        for v in variants:
            x = b - IC[v].to_numpy()
            r = dict(signal=sig, variant=v, rank_ic=float(np.nanmean(IC[v].to_numpy())), ic_drop=float(np.nanmean(x)),
                     t_hac=nw_t(x), drop_pct=float(np.nanmean(x) / np.nanmean(b)), days=int(np.isfinite(x).sum()))
            for (y,), g in IC.group_by(["year"], maintain_order=True):
                r[f"drop_{y}"] = float(np.nanmean(g["base"].to_numpy() - g[v].to_numpy()))
            out.append(r)
    R = pl.DataFrame(out)
    R.write_csv(xdir / f"tick_perm_summary_{exp}.csv", float_precision=6)
    print("== tick permutation: drop = base rank IC - permuted (HAC t, lag 5)")
    print(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="tick_nom")
    ap.add_argument("--mode", default="warm")
    ap.add_argument("--folds", nargs="*", default=["F24", "F25", "F26"])
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--variants", nargs="*", default=list(ENC_VARIANTS) + FREE_VARIANTS)
    ap.add_argument("--days", type=int, help="only the first N test days (quick check)")
    ap.add_argument("--max-stocks", type=int, help="only the first N stocks of every day (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, help="trades per encoder pass (default train.infer_chunk)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    here = config.load("tick")
    exp_dir = Path(here["paths"]["runs_root"]) / a.exp / a.mode
    xdir = Path(here["paths"]["export_root"]) / "explain_tick"
    xdir.mkdir(parents=True, exist_ok=True)
    name = a.exp + a.tag
    if a.report:
        report(name, a.folds, xdir)
        return
    assert "base" in a.variants
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = here["paths"]
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    budget = a.budget or int(cfg["train"]["infer_chunk"])
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    t0 = time.time()
    daily = DailyStore(cfg["paths"]["data_root"], dev, drop=cfg["data"].get("drop_features"))
    store = TickStore(cfg["paths"]["tick_root"], daily.dates, daily.S)
    log(f"{a.exp}/{a.mode}: variants {a.variants}, daily F={daily.F}")
    for fold in a.folds:
        fdir = exp_dir / fold
        seeds = a.seeds if a.seeds else sorted(int(p.name[1:]) for p in fdir.glob("s*") if (p / "DONE").exists())
        seeds = [s for s in seeds if a.force or not (xdir / f"perm_{name}_{fold}_s{s}.parquet").exists()]
        if not seeds:
            log(f"{fold}: outputs exist, skipped")
            continue
        log(f"{fold}: seeds {seeds}")
        out = run_fold(cfg, fold, seeds, fdir, daily, store, dev, a.variants, budget, a.days, a.max_stocks, log)
        for s, P in out.items():
            P.write_parquet(xdir / f"perm_{name}_{fold}_s{s}.parquet")
            ic = float(np.nanmean(day_ics(P, ["base"])["base"].to_numpy()))
            ref = None
            sp = fdir / f"s{s}" / "summary.json"
            if sp.exists() and not (a.days or a.max_stocks):
                import json
                ref = json.loads(sp.read_text())["test"]["rank_ic"]
            log(f"  {fold} s{s}: base rank IC {ic:.4f}" + (f" (pred_test {ref:.4f})" if ref is not None else ""))
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    log(f"all done ({(time.time() - t0) / 60:.1f} min)")
    report(name, a.folds, xdir)


if __name__ == "__main__":
    main()
