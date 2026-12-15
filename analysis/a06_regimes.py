"""A6 预测力随市场状态如何变化：滚动 IC、按市场状态分组的 IC、事件窗口。

All conditioning variables except the last are known at the close of the signal day t (ex-ante). The tercile cut-offs
are computed over the whole test period, so the split itself uses hindsight; it is descriptive, not a timing rule.

Outputs
  tables/a06_regime_ic     按市场状态三分位：各模型 IC，5 分钟 − 日线 Transformer 的差（HAC t）
  tables/a06_events        事件窗口：各模型 IC 与天数
  tables/a06_rolling_ic    60 日居中滚动 IC（逐日；首尾 30 天用不完整窗口，仅作描述）
  figures/a06_rolling_ic   (a) 60 日滚动 IC (b) 滚动 IC 差，阴影为事件窗口
  figures/a06_regime_ic    (a) 各状态下的 IC (b) 5 分钟相对日线的增量与 95% 置信区间
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

from analysis.common import (
    C1,
    C2,
    C6,
    C7,
    GRID,
    INK,
    INK2,
    label,
    market,
    nw_se,
    nw_t,
    save,
    scores,
    setup_mpl,
    spearman_rows,
    write_table,
)

warnings.simplefilter("ignore", RuntimeWarning)
MODELS_R = ["d_only_nom", "d_gru", "lgb_d", "i5_nom"]
COLORS = {"i5_nom": C1, "d_only_nom": C2, "d_gru": C6, "lgb_d": C7}
EVENTS = [("2024-01 小微盘踩踏", "20240102", "20240207"), ("2024-02 踩踏后反弹", "20240208", "20240329"),
          ("2024-09-24 政策急涨", "20240924", "20241031"), ("2025-04 关税冲击", "20250403", "20250430")]
SHORT = ["①", "②", "③", "④"]


def regime_vars(mk, days):
    """Market-state series on the signal day (dict name -> (label, values over `days`))."""
    r = mk.char("ret1")
    el = mk.eligible & np.isfinite(r)
    D = len(mk.dates)
    mret = np.array([np.nanmean(r[d, el[d]]) if el[d].any() else np.nan for d in range(D)])
    size = mk.char("size")
    smb = np.full(D, np.nan)
    for d in range(D):
        ok = el[d] & np.isfinite(size[d])
        if ok.sum() > 100:
            q = np.quantile(size[d, ok], [0.2, 0.8])
            smb[d] = r[d, ok & (size[d] <= q[0])].mean() - r[d, ok & (size[d] >= q[1])].mean()
    rev5 = mk.char("rev5")
    disp = np.array([np.nanstd(rev5[d, el[d]]) if el[d].any() else np.nan for d in range(D)])

    def trail(x, w, fn):
        return np.array([fn(x[max(0, d - w + 1):d + 1]) if d >= w - 1 else np.nan for d in range(D)])

    S = scores("i5_nom")
    fwd = np.array([np.nanmean(mk.y5[d, np.isfinite(S[d])]) if np.isfinite(S[d]).any() else np.nan for d in range(D)])
    out = {
        "mkt_ret20": ("过去 20 日市场收益", trail(np.log1p(mret), 20, np.nansum)),
        "mkt_vol20": ("过去 20 日市场波动", trail(mret, 20, np.nanstd)),
        "smb20": ("过去 20 日小盘 − 大盘", trail(smb, 20, np.nansum)),
        "disp5": ("个股 5 日收益的截面离散度", disp),
        "mkt_fwd5": ("同期 5 日市场涨跌（事后）", fwd),
    }
    return {k: (lab, v[days]) for k, (lab, v) in out.items()}


def _runs(sub, allv):
    idx = sorted(allv.index(d) for d in sub)
    out, start = [], None
    for k, i in enumerate(idx):
        if start is None:
            start = i
        if k == len(idx) - 1 or idx[k + 1] != i + 1:
            out.append(f"{allv[start]}-{allv[i]}")
            start = None
    return out


def main():
    mk = market()
    days = mk.test_days
    dates = np.array([mk.dates[d] for d in days])
    ic = {m: spearman_rows(scores(m), mk.y5, days) for m in MODELS_R}
    diff = ic["i5_nom"] - ic["d_only_nom"]
    diff_gru = ic["i5_nom"] - ic["d_gru"]

    # ---------------------------------------------------------------- regimes
    rv = regime_vars(mk, days)
    rows = []
    for key, (lab, x) in rv.items():
        ok = np.isfinite(x)
        cuts = np.quantile(x[ok], [1 / 3, 2 / 3])
        grp = np.where(~ok, -1, np.digitize(x, cuts))
        for g, gname in enumerate(("低", "中", "高")):
            sel = grp == g
            row = dict(variable=key, label=lab, tercile=gname, days=int(sel.sum()), x_mean=float(np.nanmean(x[sel])))
            for m in MODELS_R:
                row[f"ic_{m}"] = float(np.nanmean(ic[m][sel]))
            row["diff_i5_d_only"] = float(np.nanmean(diff[sel]))
            row["t_diff"] = nw_t(diff[sel])
            row["se_diff"] = nw_se(diff[sel])
            row["diff_i5_d_gru"] = float(np.nanmean(diff_gru[sel]))
            row["t_diff_gru"] = nw_t(diff_gru[sel])
            rows.append(row)
        # high-minus-low test of the increment (difference of two independent HAC means, approximate)
        hi, lo = grp == 2, grp == 0
        se = np.hypot(nw_se(diff[hi]), nw_se(diff[lo]))
        rows[-1]["t_high_minus_low"] = float((np.nanmean(diff[hi]) - np.nanmean(diff[lo])) / se)
    reg = pl.DataFrame(rows, infer_schema_length=None)
    write_table(reg, "a06_regime_ic", digits=4)

    # ---------------------------------------------------------------- events
    erows = []
    for name, a, b in EVENTS:
        sel = (dates >= a) & (dates <= b)
        erows.append(dict(event=name, start=a, end=b, days=int(sel.sum()),
                          **{f"ic_{m}": float(np.nanmean(ic[m][sel])) for m in MODELS_R},
                          diff_i5_d_only=float(np.nanmean(diff[sel]))))
    erows.append(dict(event="全检验期", start=dates[0], end=dates[-1], days=len(days),
                      **{f"ic_{m}": float(np.nanmean(ic[m])) for m in MODELS_R}, diff_i5_d_only=float(np.nanmean(diff))))
    write_table(pl.DataFrame(erows), "a06_events", digits=4)

    # ---------------------------------------------------------------- rolling
    W = 60

    def roll(x):
        s = pl.Series(x)
        return s.rolling_mean(W, min_samples=W // 2, center=True).to_numpy()

    rol = pl.DataFrame({"date": dates, **{f"ic_{m}": roll(ic[m]) for m in MODELS_R}, "diff_i5_d_only": roll(diff)})
    write_table(rol, "a06_rolling_ic", digits=4)
    for c in ("diff_i5_d_only", "ic_i5_nom", "ic_d_only_nom"):
        neg = rol.filter(pl.col(c) < 0)
        print(f"  rolling {c} < 0 on {neg.height} days:", neg["date"].to_list()[:1], neg["date"].to_list()[-1:],
              "runs:", _runs(neg["date"].to_list(), list(dates)))
    for m in MODELS_R:
        print(f"  min rolling IC {label(m)}: {np.nanmin(rol[f'ic_{m}'].to_numpy()):.4f}")

    # ---------------------------------------------------------------- figures
    plt = setup_mpl()
    from datetime import datetime

    import matplotlib.dates as mdates
    x = np.array([datetime.strptime(d, "%Y%m%d") for d in dates])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for (name, a, b), sh in zip(EVENTS, SHORT):
        for ax in (a1, a2):
            ax.axvspan(datetime.strptime(a, "%Y%m%d"), datetime.strptime(b, "%Y%m%d"), color=GRID, alpha=0.7, lw=0)
        a1.text(datetime.strptime(a, "%Y%m%d"), 0.215, sh, fontsize=10, color=INK2, va="top")
    for m in ("d_only_nom", "d_gru", "i5_nom"):
        a1.plot(x, rol[f"ic_{m}"], color=COLORS[m], lw=1.8, label=label(m))
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_ylim(-0.08, 0.22)
    a1.set_ylabel("60 日滚动 Rank IC")
    a1.legend(loc="lower left", ncol=3, fontsize=9)
    a1.set_title("(a) 各模型 IC 同涨同跌：2025 年 4 月前后约 0.20，2024 年 1 月和 2026 年 4—5 月转负")
    a2.plot(x, rol["diff_i5_d_only"], color=C1, lw=1.8)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.fill_between(x, 0, rol["diff_i5_d_only"], where=rol["diff_i5_d_only"] < 0, color=C2, alpha=0.25, lw=0)
    a2.set_ylabel("IC 差（5 分钟 − 日线）")
    a2.set_title("(b) 5 分钟的增量在 2024 年最大，2025 年后缩小到 0–0.02，踩踏期（①）为负")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    save(fig, "a06_rolling_ic", "灰色阴影为事件窗口：" + "；".join(f"{sh} {n}" for sh, (n, _, _) in zip(SHORT, EVENTS))
         + "（各窗口 IC 见 a06_events）。60 个信号日的居中滚动均值，首尾用不完整窗口；标签为 5 日收益，相邻窗口高度重叠。")

    fig, (b1, b2) = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    yl, ypos, y = [], [], 0
    for key in rv:
        sub = reg.filter(pl.col("variable") == key)
        for r in sub.iter_rows(named=True):
            yl.append(f"{r['label']}：{r['tercile']}")
            ypos.append(y)
            b1.plot([r["ic_d_only_nom"], r["ic_i5_nom"]], [y, y], color=GRID, lw=3, zorder=1)
            b1.scatter(r["ic_d_only_nom"], y, color=C2, s=46, zorder=3, edgecolor="white", linewidth=1.5)
            b1.scatter(r["ic_i5_nom"], y, color=C1, s=46, zorder=3, edgecolor="white", linewidth=1.5)
            lo, hi = r["diff_i5_d_only"] - 1.96 * r["se_diff"], r["diff_i5_d_only"] + 1.96 * r["se_diff"]
            b2.plot([lo, hi], [y, y], color=C1, lw=2, alpha=0.5)
            b2.scatter(r["diff_i5_d_only"], y, color=C1, s=40, zorder=3, edgecolor="white", linewidth=1.5)
            y += 1
        y += 0.8
    b1.scatter([], [], color=C2, s=46, label=label("d_only_nom"))
    b1.scatter([], [], color=C1, s=46, label=label("i5_nom"))
    b1.legend(loc="upper right", fontsize=9)
    b1.set_yticks(ypos, yl, fontsize=9)
    b1.invert_yaxis()
    b1.set_xlabel("Rank IC（组内日度均值）")
    b1.set_title("(a) 两个模型的 IC", fontsize=11.5)
    b2.axvline(0, color=INK2, lw=0.8)
    b2.set_xlabel("IC 差：5 分钟 − 日线 Transformer（95% CI）")
    b2.set_title("(b) 5 分钟 − 日线 Transformer", fontsize=11.5)
    fig.suptitle("同期大盘上涨时 IC 只有 0.02–0.05、下跌时约 0.13；5 分钟的增量集中在高波动和大盘上涨的时段",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold", color=INK)
    for ax in (b1, b2):
        ax.grid(axis="y", visible=False)
    save(fig, "a06_regime_ic", "每个状态变量按检验期三分位分成低/中/高三组（约 218 天/组）；除最后一个外都在信号日收盘时已知。"
         "置信区间用 HAC（lag 5）标准误；三分位界限用了全检验期的信息，属于描述性分组。")


if __name__ == "__main__":
    main()
