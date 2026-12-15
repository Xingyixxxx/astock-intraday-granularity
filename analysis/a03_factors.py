"""A3 打分是不是已知因子的换皮：因子暴露、Fama-MacBeth、因子中性化 IC、按市值分组的 IC。

Controls (known at the close of t, from the market panel): log market cap, B/P, E/P, log turnover, 60-day beta,
past 5-day return (short-term reversal), past 20-day return, 20-day volatility, Amihud illiquidity (20-day).
Every regressor is rank-gauss transformed within the day (missing -> 0), so coefficients are "% of 5-day return per
1 cross-sectional SD"; the dependent variable is y_raw_5 in %. Daily OLS, Newey-West(5) t of the time-series mean.

Outputs
  tables/a03_exposure        每个模型得分与各特征的日度 Spearman 相关均值
  tables/a03_fama_macbeth    6 个设定的 FM 系数（% / SD）与 t、平均 R²
  tables/a03_neutral_ic      原始 IC vs 对 9 个特征 + 板块中性化后的 IC；5 分钟 − 日线的差
  tables/a03_ic_by_size      市值五分组内的 IC（每组约 1000 只）与 5 分钟 − 日线差
  figures/a03_exposure       暴露热力图（发散色：蓝负红正）
  figures/a03_ic_by_size     市值五分组 IC：日线、5 分钟、1 分钟逐根
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.special import ndtri

from analysis.common import (
    C1,
    C2,
    C4,
    CHAR_LABELS,
    CHARS,
    DIV_MID,
    DIV_NEG,
    DIV_POS,
    INK,
    INK2,
    YEARS,
    label,
    market,
    nw_t,
    save,
    scores,
    setup_mpl,
    write_table,
)

EXPO_MODELS = ["d_only_nom", "i5_nom", "i1p_nom", "i1t_nom", "d_gru", "lgb_d", "ridge_d", "tick_nom"]


def rank_gauss(v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float64)
    ok = np.isfinite(v)
    n = ok.sum()
    if n > 2:
        r = v[ok].argsort().argsort()
        out[ok] = ndtri((r + 0.5) / n)
    return out


def day_design(d: int, models: list[str], ok_extra=None):
    """Universe of day d (finite y5 and all model scores) and the rank-gauss design columns."""
    mk = market()
    ok = np.isfinite(mk.y5[d])
    for m in models:
        ok &= np.isfinite(scores(m)[d])
    if ok_extra is not None:
        ok &= ok_extra
    cols = {m: rank_gauss(scores(m)[d, ok]) for m in models}
    for c in CHARS:
        cols[c] = rank_gauss(mk.char(c)[d, ok])
    return ok, cols


def fm(spec_models: list[str], with_controls: bool, rows) -> dict:
    mk = market()
    names = spec_models + (CHARS if with_controls else [])
    coefs, r2 = [], []
    for d in rows:
        ok, cols = day_design(d, spec_models)
        if ok.sum() < 200:
            coefs.append(np.full(len(names) + 1, np.nan))
            r2.append(np.nan)
            continue
        y = mk.y5[d, ok] * 100
        X = np.column_stack([np.ones(ok.sum())] + [cols[n] for n in names])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        coefs.append(b)
        r2.append(1 - e.var() / y.var())
    C = np.array(coefs)
    return {"names": names, "coef": np.nanmean(C[:, 1:], 0), "t": [nw_t(C[:, k + 1]) for k in range(len(names))],
            "r2": float(np.nanmean(r2)), "days": int(np.isfinite(C[:, 0]).sum())}


def main():
    mk = market()
    rows = mk.test_days
    yr = mk.year_of(rows)
    for c in CHARS:
        mk.char(c)

    # ---------------------------------------------------------------- exposures
    erow = []
    for m in EXPO_MODELS:
        S = scores(m)
        sel_rows = rows if m != "tick_nom" else [d for d in rows if mk.dates[d] < "20250101"]
        r = dict(model=label(m))
        for c in CHARS:
            from analysis.common import spearman_rows
            r[c] = float(np.nanmean(spearman_rows(S, mk.char(c), sel_rows)))
        erow.append(r)
    expo = pl.DataFrame(erow)
    write_table(expo, "a03_exposure", digits=3)

    # ---------------------------------------------------------------- Fama-MacBeth
    specs = [("(1) 5 分钟", ["i5_nom"], False), ("(2) 仅控制变量", [], True), ("(3) 5 分钟 + 控制", ["i5_nom"], True),
             ("(4) 日线 TF + 控制", ["d_only_nom"], True), ("(5) 5 分钟 + 日线 TF + 控制", ["i5_nom", "d_only_nom"], True),
             ("(6) 5 分钟 + 日线 GRU + 控制", ["i5_nom", "d_gru"], True)]
    frow = []
    for name, ms, ctl in specs:
        res = fm(ms, ctl, rows)
        for v, b, t in zip(res["names"], res["coef"], res["t"]):
            frow.append(dict(spec=name, variable=label(v) if v not in CHARS else CHAR_LABELS[v], coef_pct_per_sd=float(b),
                             t_hac=t, avg_r2=res["r2"], days=res["days"]))
        print(f"  FM {name}: R2 {res['r2']:.4f}")
    write_table(pl.DataFrame(frow), "a03_fama_macbeth", digits=4)

    # ---------------------------------------------------------------- neutralised IC
    star, chinext = mk.raw("s_is_star"), mk.raw("s_is_chinext")
    nic = {}
    for m in EXPO_MODELS:
        S = scores(m)
        raw_ic, neu_ic = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for j, d in enumerate(rows):
            ok, cols = day_design(d, [m])
            if ok.sum() < 200:
                continue
            X = np.column_stack([np.ones(ok.sum())] + [cols[c] for c in CHARS] +
                                [np.nan_to_num(star[d, ok]), np.nan_to_num(chinext[d, ok])])
            s = cols[m]
            b, *_ = np.linalg.lstsq(X, s, rcond=None)
            res = s - X @ b
            yr_ = mk.y5[d, ok].argsort().argsort()
            raw_ic[j] = np.corrcoef(S[d, ok].argsort().argsort(), yr_)[0, 1]
            neu_ic[j] = np.corrcoef(res.argsort().argsort(), yr_)[0, 1]
        nic[m] = (raw_ic, neu_ic)
    nrow = []
    for m in EXPO_MODELS:
        sel = np.ones(len(rows), bool) if m != "tick_nom" else (yr == "2024")
        raw_ic, neu_ic = nic[m]
        nrow.append(dict(model=label(m), period="2024" if m == "tick_nom" else "2024-2026", ic_raw=np.nanmean(raw_ic[sel]),
                         ic_neutral=np.nanmean(neu_ic[sel]), t_neutral=nw_t(neu_ic[sel]),
                         retained=np.nanmean(neu_ic[sel]) / np.nanmean(raw_ic[sel]),
                         **{f"ic_neutral_{y}": np.nanmean(neu_ic[yr == y]) if sel[yr == y].any() else None for y in YEARS}))
    for a, b in [("i5_nom", "d_only_nom"), ("i1t_nom", "i5_nom"), ("i5_nom", "d_gru"), ("i5_nom", "lgb_d")]:
        d = nic[a][1] - nic[b][1]
        nrow.append(dict(model=f"{label(a)} − {label(b)}", period="2024-2026", ic_raw=np.nanmean(nic[a][0] - nic[b][0]),
                         ic_neutral=np.nanmean(d), t_neutral=nw_t(d), retained=None,
                         **{f"ic_neutral_{y}": np.nanmean(d[yr == y]) for y in YEARS}))
    write_table(pl.DataFrame(nrow), "a03_neutral_ic", digits=4)

    # ---------------------------------------------------------------- IC by size quintile
    size = mk.char("size")
    qmodels = ["d_only_nom", "i5_nom", "i1t_nom", "d_gru", "lgb_d"]
    icq = {m: np.full((len(rows), 5), np.nan) for m in qmodels}
    for j, d in enumerate(rows):
        ok = np.isfinite(mk.y5[d]) & np.isfinite(size[d])
        for m in qmodels:
            ok &= np.isfinite(scores(m)[d])
        n = ok.sum()
        if n < 200:
            continue
        q = size[d, ok].argsort().argsort() * 5 // n
        y = mk.y5[d, ok]
        for m in qmodels:
            s = scores(m)[d, ok]
            for k in range(5):
                g = q == k
                icq[m][j, k] = np.corrcoef(s[g].argsort().argsort(), y[g].argsort().argsort())[0, 1]
    qrow = []
    for k in range(5):
        r = dict(size_quintile=f"Q{k + 1}" + (" 最小" if k == 0 else " 最大" if k == 4 else ""))
        for m in qmodels:
            r[f"ic_{m}"] = np.nanmean(icq[m][:, k])
        d = icq["i5_nom"][:, k] - icq["d_only_nom"][:, k]
        r["diff_i5_donly"], r["t_diff"] = np.nanmean(d), nw_t(d)
        d2 = icq["i1t_nom"][:, k] - icq["i5_nom"][:, k]
        r["diff_i1t_i5"], r["t_diff2"] = np.nanmean(d2), nw_t(d2)
        qrow.append(r)
    write_table(pl.DataFrame(qrow), "a03_ic_by_size", digits=4)

    # ---------------------------------------------------------------- figures
    plt = setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    E = expo.select(CHARS).to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4.9))
    lim = 0.7
    nr, nc = E.shape
    im = ax.pcolormesh(np.arange(nc + 1), np.arange(nr + 1), E, cmap=cmap, vmin=-lim, vmax=lim, edgecolors="white",
                       linewidth=2)
    ax.invert_yaxis()
    short = {"size": "规模", "bp": "B/P", "ep": "E/P", "turnover": "换手率", "beta": "Beta", "rev5": "过去\n5 日收益",
             "mom20": "过去\n20 日收益", "vol20": "20 日\n波动率", "illiq": "Amihud\n非流动性"}
    ax.set_xticks(np.arange(nc) + 0.5, [short[c] for c in CHARS])
    ax.set_yticks(np.arange(nr) + 0.5, expo["model"].to_list())
    ax.xaxis.tick_top()
    for i in range(nr):
        for k in range(nc):
            ax.text(k + 0.5, i + 0.5, f"{E[i, k]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(E[i, k]) > 0.45 else INK)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_title("所有模型都偏好低波动、低换手、高 B/P、流动性差、近期下跌的股票；5 分钟与逐笔对波动和换手的依赖更轻",
                 pad=38)
    save(fig, "a03_exposure", "格内为得分与特征的日度截面 Spearman 相关在 2024-01 至 2026-09 的均值（逐笔仅 2024 年）。"
         "蓝 = 负相关，红 = 正相关。")

    # neutral IC: (a) levels raw vs neutral, (b) increments raw vs neutral with 95% CI
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1]})
    order = ["ridge_d", "d_only_nom", "lgb_d", "d_gru", "i1t_nom", "i1p_nom", "i5_nom"]
    for i, m in enumerate(order):
        raw_ic, neu_ic = nic[m]
        r, n_ = np.nanmean(raw_ic), np.nanmean(neu_ic)
        a1.plot([n_, r], [i, i], color="#d0d0d0", lw=2, zorder=1)
        a1.scatter([r], [i], s=48, color="#9a9a9a", zorder=2, edgecolor="white", linewidth=1.5,
                   label="原始 IC" if i == 0 else None)
        a1.scatter([n_], [i], s=48, color=C1, zorder=3, edgecolor="white", linewidth=1.5,
                   label="中性化后 IC" if i == 0 else None)
        a1.text(r + 0.002, i, f"保留 {n_ / r:.0%}", va="center", fontsize=8.5, color=INK2)
    a1.set_yticks(range(len(order)), [label(m) for m in order])
    a1.set_xlim(0, 0.115)
    a1.grid(axis="y", visible=False)
    a1.legend(loc="upper left", fontsize=9)
    a1.set_xlabel("全期 Rank IC")
    a1.set_title("(a) 剥离 9 个已知特征 + 板块后，IC 只剩 29–50%")
    comps = [("i5_nom", "d_only_nom"), ("i5_nom", "d_gru"), ("i5_nom", "lgb_d"), ("i1t_nom", "i5_nom")]
    for i, (a, b) in enumerate(comps):
        for off, k, c, lab in ((-0.14, 0, "#9a9a9a", "原始 IC 差"), (0.14, 1, C1, "中性化后 IC 差")):
            dlt = nic[a][k] - nic[b][k]
            mu = np.nanmean(dlt)
            se = abs(mu / nw_t(dlt))
            a2.plot([mu - 1.96 * se, mu + 1.96 * se], [i + off, i + off], color=c, lw=2)
            a2.scatter([mu], [i + off], s=44, color=c, zorder=3, edgecolor="white", linewidth=1.5,
                       label=lab if i == 0 else None)
            xt, ha = (mu + 1.96 * se + 0.0006, "left") if mu > 0 else (mu - 1.96 * se - 0.0006, "right")
            a2.text(xt, i + off, f"t = {nw_t(dlt):.1f}", va="center", ha=ha, fontsize=8.5, color=INK2)
    a2.axvline(0, color=INK2, lw=1)
    a2.set_yticks(range(len(comps)), [f"{label(a)} − {label(b)}" for a, b in comps])
    a2.invert_yaxis()
    a2.grid(axis="y", visible=False)
    a2.legend(loc="lower right", fontsize=9)
    a2.set_xlabel("日度 IC 差的均值（95% Newey-West 置信区间）")
    a2.set_title("(b) 中性化后 5 分钟的增量变大、变显著")
    fig.subplots_adjust(wspace=0.55)
    save(fig, "a03_neutral_ic", "中性化：每天把得分（rank-gauss）对规模、B/P、E/P、换手、Beta、过去 5/20 日收益、20 日波动、"
         "Amihud 非流动性及创业板/科创板哑变量做截面回归，取残差与 5 日收益算 Rank IC。2024-01 至 2026-09。")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(5)
    for off, m, c in ((-0.22, "d_only_nom", C2), (0.0, "i5_nom", C1), (0.22, "i1t_nom", C4)):
        v = [np.nanmean(icq[m][:, k]) for k in range(5)]
        ax.bar(x + off, v, width=0.2, color=c, label=label(m))
    ax.set_xticks(x, ["Q1\n最小市值", "Q2", "Q3", "Q4", "Q5\n最大市值"])
    ax.set_ylabel("组内日度 Rank IC 均值")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("5 分钟的增量集中在小盘股：最小一组 +0.018（t = 4.4），最大两组不显著")
    save(fig, "a03_ic_by_size", "每天按总市值把候选池分成 5 组（每组约 1000 只），在组内计算 Rank IC，再对 654 个信号日平均。")


if __name__ == "__main__":
    main()
