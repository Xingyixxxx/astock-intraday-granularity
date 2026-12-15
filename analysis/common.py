"""Shared helpers for the local (CPU-only) result analysis.

Everything here reads the unpacked result archives under data/raw/ (see analysis/prepare.py) and never needs a GPU.
The backtest / IC definitions are imported unchanged from server/astock2/evaluate.py, so every number is computed
exactly the way the training-side evaluation computed it; only the price source differs: the dense arrays are
rebuilt from the market panel shipped in the tick result pack (market_daily_20230901_20260918.parquet).
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from astock2 import evaluate as ev

DATA = ROOT / "data"
RAW = DATA / "raw"
DERIVED = DATA / "derived"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
for p in (DERIVED, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

EXPORTS = RAW / "exports_pack3" / "exports"
TICK = RAW / "tick" / "astock_tick_results_20261205"
RUNS = RAW / "runs" / "runs"
MARKET_PANEL = TICK / "market" / "market_daily_20230901_20260918.parquet"

TEST_FOLDS = {"F24": ("20240101", "20241231"), "F25": ("20250101", "20251231"), "F26": ("20260101", "20260918")}
YEARS = ["2024", "2025", "2026"]
AY = ev.AY

# model key -> (short Chinese label, where the predictions are, number of seeds)
MODELS: dict[str, tuple[str, str, int]] = {
    "d_only_nom": ("日线 Transformer", "runs", 3),
    "i5_nom": ("5 分钟", "runs", 3),
    "i1p_nom": ("1 分钟 patch", "runs", 3),
    "i1t_nom": ("1 分钟逐根", "runs", 3),
    "tick_nom": ("逐笔†", "tick", 2),
    "x4_nom": ("逐笔去订单†", "tick", 2),
    "d_gru": ("日线 GRU", "runs", 3),
    "h_ct": ("CNN+TF", "runs", 3),
    "h_tt": ("TCN+TF", "runs", 3),
    "h_cg": ("CNN+GRU", "runs", 3),
    "h_tg": ("TCN+GRU", "runs", 3),
    "lgb_d": ("LightGBM 日线", "runs", 1),
    "ridge_d": ("Ridge 日线", "runs", 1),
}
MAIN = ["d_only_nom", "i5_nom", "i1p_nom", "i1t_nom", "tick_nom"]
NOTE_TICK = "† 逐笔：2024 为冷启动（与分钟模型可比），2025–2026 为 4 个 epoch 的热启动微调，2 个种子"


def label(m: str) -> str:
    return MODELS[m][0] if m in MODELS else m


# ----------------------------------------------------------------------------------------------- statistics

def nw_t(x, lag: int = 5) -> float:
    """Newey-West t of the mean (Bartlett, lag 5: 5-day labels overlap). Same as evaluate.nw_t."""
    return ev.nw_t(np.asarray(x, dtype=np.float64), lag)


def nw_se(x, lag: int = 5) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(abs(x.mean() / ev.nw_t(x, lag))) if len(x) > 10 and x.mean() != 0 else float("nan")


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (FDR)."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for i, j in enumerate(o):
        run = min(run, p[j] * m / (m - i))
        adj[j] = run
    return adj


def p_from_t(t: float) -> float:
    from scipy.stats import norm
    return float(2 * norm.sf(abs(t)))


def spearman_rows(A: np.ndarray, B: np.ndarray, rows, min_n: int = 30) -> np.ndarray:
    """Daily cross-sectional Spearman correlation between two dense [D, S] arrays on the given rows."""
    out = np.full(len(rows), np.nan)
    for j, d in enumerate(rows):
        ok = np.isfinite(A[d]) & np.isfinite(B[d])
        if ok.sum() >= min_n:
            a, b = A[d, ok].argsort().argsort(), B[d, ok].argsort().argsort()
            out[j] = np.corrcoef(a, b)[0, 1]
    return out


# ----------------------------------------------------------------------------------------------- market

class LocalMarket:
    """Drop-in replacement for evaluate.Market built from the market panel (2023-09-01 .. 2026-09-18).

    Same attributes and the same formulas as evaluate.Market: dates, codes, di, sid, r_cc (forward-filled adjusted
    close-to-close return), r_oc (open-to-close of the buy day), buyable (traded at t+1 and not opening at the
    limit-up price), y5 (y_raw_5), eligible, buy_cost / sell_cost. Extra dense arrays for the factor analysis are
    built lazily by `char()`.
    """

    def __init__(self, path: Path = MARKET_PANEL):
        cache = DERIVED / "market_arrays.npz"
        st = pl.read_csv(TICK / "market" / "stocks.csv", schema_overrides={"code": pl.Utf8})
        self.codes = st["code"].to_list()
        self.sid = {c: i for i, c in enumerate(self.codes)}
        self.boards = st["board"].to_list()
        self.names = st["name"].to_list()
        S = len(self.codes)
        if not cache.exists():
            p = pl.read_parquet(path)
            dates = sorted(p["date"].unique().to_list())
            di = {d: i for i, d in enumerate(dates)}
            D = len(dates)
            r = np.array([di[d] for d in p["date"].to_list()])
            s = p["sid"].to_numpy()
            arr = {"dates": np.array(dates)}
            cols = ["open", "high", "low", "close", "pre_close", "adj_factor", "amount", "vol", "y_raw_5", "y_raw_20",
                    "s_log_mv", "s_log_cmv", "s_turnover", "s_ep", "s_bp", "x_beta_60", "d_close_limit_up",
                    "d_close_limit_down", "d_one_price", "s_is_chinext", "s_is_star"]
            for c in cols:
                a = np.full((D, S), np.nan, np.float64 if c in ("open", "close", "pre_close", "adj_factor") else np.float32)
                a[r, s] = p[c].cast(pl.Float64).to_numpy()
                arr[c] = a
            for c in ("traded", "eligible"):
                a = np.zeros((D, S), bool)
                a[r, s] = p[c].to_numpy().astype(bool)
                arr[c] = a
            np.savez(cache, **arr)
        z = np.load(cache)
        self._z = z
        self.dates = z["dates"].tolist()
        self.di = {d: i for i, d in enumerate(self.dates)}
        D = len(self.dates)
        o, c, pc, af, tr = z["open"], z["close"], z["pre_close"], z["adj_factor"], z["traded"]
        ac = c * af
        for d in range(1, D):
            m = np.isnan(ac[d])
            ac[d, m] = ac[d - 1, m]
        self.adj_close = ac
        with np.errstate(invalid="ignore", divide="ignore"):
            r_cc = np.nan_to_num(ac[1:] / ac[:-1] - 1, nan=0.0)
            self.r_cc = np.vstack([np.zeros((1, S)), r_cc])
            self.r_oc = np.where(tr, c / o - 1, 0.0)
            p3 = np.array([x[:3] for x in self.codes])
            star = np.isin(p3, ["688", "689"])
            chinext = np.isin(p3, ["300", "301", "302"])
            after = np.array(self.dates) >= "20200824"
            lim = np.where(star[None, :] | (chinext[None, :] & after[:, None]), 0.20, 0.10)
            up = np.round(pc * (1 + lim) * 100) / 100
            self.buyable = tr & np.isfinite(o) & ~(o >= up - 0.005)
        self.traded = tr
        self.y5 = z["y_raw_5"].astype(np.float64)
        self.y20 = z["y_raw_20"].astype(np.float64)
        self.eligible = z["eligible"]
        dates = np.array(self.dates)
        self.sell_cost = 0.0003 + np.where(dates < "20220429", 0.00002, 0.00001) + np.where(dates < "20230828", 0.001, 0.0005) + 0.0005
        self.buy_cost = 0.0003 + np.where(dates < "20220429", 0.00002, 0.00001) + 0.0005
        self.test_days = [i for i, d in enumerate(self.dates) if "20240101" <= d <= "20260918"]
        self._chars: dict[str, np.ndarray] = {}

    def raw(self, col: str) -> np.ndarray:
        return self._z[col]

    def year_of(self, rows) -> np.ndarray:
        return np.array([self.dates[d][:4] for d in rows])

    def matrix(self, df: pl.DataFrame, col: str = "score_5") -> np.ndarray:
        M = np.full((len(self.dates), len(self.codes)), np.nan)
        di = np.array([self.di[str(d)] for d in df["date"].to_list()])
        si = np.array([self.sid[c] for c in df["code"].to_list()])
        M[di, si] = df[col].to_numpy()
        return M

    def char(self, name: str) -> np.ndarray:
        """Dense [D, S] stock characteristics known at the close of t (used as controls)."""
        if name in self._chars:
            return self._chars[name]
        z = self._z
        r = np.where(self.traded, z["close"] / z["pre_close"] - 1, np.nan)       # daily return (ex-rights adjusted)
        ac = self.adj_close
        D = len(self.dates)

        def lagged(k):
            out = np.full_like(ac, np.nan)
            out[k:] = ac[k:] / ac[:-k] - 1
            return out

        def rolling(x, w, fn):
            out = np.full_like(x, np.nan, dtype=np.float64)
            for d in range(w - 1, D):
                with np.errstate(all="ignore"):
                    out[d] = fn(x[d - w + 1:d + 1], axis=0)
            return out

        if name == "size":
            v = z["s_log_mv"].astype(np.float64)
        elif name == "bp":
            v = z["s_bp"].astype(np.float64)
        elif name == "ep":
            v = z["s_ep"].astype(np.float64)
        elif name == "turnover":
            v = np.log(z["s_turnover"].astype(np.float64) + 1e-6)
        elif name == "beta":
            v = z["x_beta_60"].astype(np.float64)
        elif name == "rev5":
            v = lagged(5)
        elif name == "mom20":
            v = lagged(20)
        elif name == "vol20":
            v = rolling(r, 20, np.nanstd)
        elif name == "illiq":
            amt = z["amount"].astype(np.float64)
            with np.errstate(all="ignore"):
                v = np.log(rolling(np.abs(r) / np.where(amt > 0, amt, np.nan), 20, np.nanmean) + 1e-12)
        elif name == "limit_up":
            v = z["d_close_limit_up"].astype(np.float64)
        elif name == "ret1":
            v = r
        else:
            raise KeyError(name)
        self._chars[name] = v
        return v


CHARS = ["size", "bp", "ep", "turnover", "beta", "rev5", "mom20", "vol20", "illiq"]
CHAR_LABELS = {"size": "规模 log(市值)", "bp": "账面市值比 B/P", "ep": "盈利收益率 E/P", "turnover": "换手率",
               "beta": "Beta(60 日)", "rev5": "过去 5 日收益", "mom20": "过去 20 日收益", "vol20": "20 日波动率",
               "illiq": "Amihud 非流动性", "limit_up": "当日收盘涨停"}


@lru_cache(maxsize=1)
def market() -> LocalMarket:
    return LocalMarket()


# ----------------------------------------------------------------------------------------------- predictions

def _pred_frames(model: str) -> dict[int, pl.DataFrame]:
    """Test-fold predictions per seed (F24-F26 concatenated)."""
    src = MODELS[model][1]
    cols = ["date", "code", "score_5"]
    so = {"date": pl.Utf8, "code": pl.Utf8}
    if src == "tick":
        p = pl.read_csv(TICK / "preds" / f"{model}__warm" / "pred_test.csv", columns=cols + ["seed"], schema_overrides=so)
        return {int(s): g.drop("seed") for (s,), g in p.group_by(["seed"])}
    out: dict[int, list] = {}
    for f in TEST_FOLDS:
        for sd in sorted((RUNS / model / "cold" / f).glob("s*")):
            if (sd / "pred_test.csv").exists():
                out.setdefault(int(sd.name[1:]), []).append(pl.read_csv(sd / "pred_test.csv", columns=cols, schema_overrides=so))
    return {s: pl.concat(v) for s, v in out.items() if len(v) == len(TEST_FOLDS)}


def scores(model: str, seed: int | None = None) -> np.ndarray:
    """Dense [D, S] test-period signal: per-day percentile rank, averaged over seeds (= evaluate.py's "[ns]" signal).
    seed=k returns the percentile rank of a single seed. Cached in data/derived/."""
    tag = f"{model}" + (f"_s{seed}" if seed is not None else "")
    f = DERIVED / f"score_{tag}.npy"
    if f.exists():
        return np.load(f)
    mk = market()
    frames = _pred_frames(model)
    if seed is not None:
        R = ev.pct_rank(mk.matrix(frames[seed]))
    else:
        mats = [ev.pct_rank(mk.matrix(df)) for df in frames.values()]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                R = np.nanmean(np.stack(mats), 0) if len(mats) > 1 else mats[0]
    np.save(f, R)
    return R


def rerank(M: np.ndarray) -> np.ndarray:
    return ev.pct_rank(M)


# ----------------------------------------------------------------------------------------------- exports

def eval_daily() -> pl.DataFrame:
    """Daily rank IC and decile returns of every signal (pack3 export + tick warm export)."""
    a = pl.read_parquet(EXPORTS / "eval_daily_F24_F25_F26.parquet")
    b = pl.read_parquet(TICK / "eval" / "warm_F24_F26" / "eval_daily_F24_F25_F26.parquet")
    return pl.concat([a, b.select(a.columns)])


def eval_port() -> pl.DataFrame:
    a = pl.read_parquet(EXPORTS / "eval_port_daily_F24_F25_F26.parquet")
    b = pl.read_parquet(TICK / "eval" / "warm_F24_F26" / "eval_port_daily_F24_F25_F26.parquet")
    return pl.concat([a, b.select(a.columns)])


def sig(model: str) -> str:
    n = MODELS[model][2]
    return f"{model}[{n}s]"


# ----------------------------------------------------------------------------------------------- plotting

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# reference categorical palette (validated with the dataviz validator, light surface): fixed order, never cycled
C1, C2, C3, C4, C5, C6, C7, C8 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
MUTED = "#b5b5b5"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV_NEG, DIV_MID, DIV_POS = "#257de0", "#efefef", "#ec4647"
# fixed colour per model (identity follows the entity)
MCOLOR = {"i5_nom": C1, "d_only_nom": C2, "i1p_nom": C3, "i1t_nom": C4, "tick_nom": C5, "x4_nom": C5,
          "d_gru": C6, "lgb_d": C7, "ridge_d": C8, "h_ct": MUTED, "h_tt": MUTED, "h_cg": MUTED, "h_tg": MUTED}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    for name in ("PingFang SC", "Heiti SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei"):
        if name in font_manager.get_font_names():
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 13,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "font.size": 10.5, "legend.frameon": False,
        "legend.labelcolor": INK, "lines.linewidth": 2, "lines.solid_capstyle": "round", "figure.dpi": 110,
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white", "axes.unicode_minus": False,
    })
    return plt


def save(fig, name: str, note: str | None = None):
    if note:
        fig.text(0.01, -0.01, note, fontsize=8.5, color=INK2, ha="left", va="top", wrap=True)
    fig.savefig(FIG / f"{name}.png")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  figure  results/figures/{name}.png")


def write_table(df: pl.DataFrame, name: str, digits: int = 4):
    """CSV (full precision) + a Markdown copy for the report."""
    df.write_csv(TAB / f"{name}.csv", float_precision=6)
    df = df.with_columns([pl.col(c).cast(pl.Float64) for c, t in df.schema.items() if t == pl.Float32])
    fmt = df.with_columns([pl.col(c).round(digits) for c, t in df.schema.items() if t == pl.Float64])
    head = "| " + " | ".join(fmt.columns) + " |"
    sep = "|" + "|".join("---" for _ in fmt.columns) + "|"
    rows = ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in fmt.iter_rows()]
    (TAB / f"{name}.md").write_text("\n".join([head, sep, *rows]) + "\n")
    print(f"  table   results/tables/{name}.csv")
