"""A1 预测力：各模型 Rank IC（含 95% HAC 置信区间、分年、20 日期限）+ 配对比较的多重检验校正 + 累计 IC。

Outputs
  tables/a01_ic_summary         每个模型：分年 IC、全期 IC、ICIR、HAC t、95% CI、IC>0 天数占比、对 20 日收益的 IC、单种子 IC 范围
  tables/a01_pairwise           配对日度 IC 差：均值、HAC t、p、Holm / BH 校正后的 p、分年差
  figures/a01_ic_forest         全期 Rank IC 与 95% CI（点 + 误差线）
  figures/a01_cum_ic            (a) 累计日度 IC；(b) 累计 IC 差：5 分钟 − 日线、1 分钟逐根 − 5 分钟
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.common import (
    C1,
    C4,
    INK,
    INK2,
    MCOLOR,
    MODELS,
    MUTED,
    NOTE_TICK,
    YEARS,
    bh,
    holm,
    label,
    market,
    nw_se,
    nw_t,
    p_from_t,
    save,
    scores,
    setup_mpl,
    spearman_rows,
    write_table,
)

PAIRS = [  # (left, right, question)
    ("i5_nom", "d_only_nom", "5 分钟日内的增量"),
    ("i1p_nom", "i5_nom", "5 分钟 → 1 分钟 patch"),
    ("i1t_nom", "i5_nom", "5 分钟 → 1 分钟逐根"),
    ("i1t_nom", "i1p_nom", "patch → 逐根"),
    ("i1p_nom", "d_only_nom", "1 分钟 patch 的增量"),
    ("i1t_nom", "d_only_nom", "1 分钟逐根的增量"),
    ("i5_nom", "d_gru", "5 分钟 vs 日线 GRU"),
    ("d_gru", "d_only_nom", "日线 GRU vs 日线 TF"),
    ("i5_nom", "lgb_d", "5 分钟 vs LightGBM"),
    ("i5_nom", "ridge_d", "5 分钟 vs Ridge"),
    ("h_tg", "i5_nom", "TCN+GRU vs 5 分钟 TF"),
    ("tick_nom", "i5_nom", "逐笔 vs 5 分钟（2024 冷启动）"),
    ("x4_nom", "tick_nom", "去订单特征（2024 冷启动）"),
]
TICK_ONLY_2024 = {"tick_nom", "x4_nom"}


def daily_ic(model: str, horizon: int = 5) -> np.ndarray:
    mk = market()
    y = mk.y5 if horizon == 5 else mk.y20
    return spearman_rows(scores(model), y, mk.test_days)


def main():
    mk = market()
    yr = mk.year_of(mk.test_days)
    ic = {m: daily_ic(m) for m in MODELS}
    ic20 = {m: daily_ic(m, 20) for m in MODELS}

    # ---------------------------------------------------------------- summary table
    rows = []
    for m, (lab, _, ns) in MODELS.items():
        x = ic[m]
        ok = np.isfinite(x)
        se = nw_se(x)
        seed_ic = []
        if ns > 1:
            for s in range(ns):
                try:
                    seed_ic.append(np.nanmean(spearman_rows(scores(m, s), mk.y5, mk.test_days)))
                except KeyError:
                    pass
        rows.append(dict(
            model=m, label=lab, seeds=ns,
            ic_2024=np.nanmean(x[yr == "2024"]), ic_2025=np.nanmean(x[yr == "2025"]), ic_2026=np.nanmean(x[yr == "2026"]),
            ic_all=np.nanmean(x), ci_lo=np.nanmean(x) - 1.96 * se, ci_hi=np.nanmean(x) + 1.96 * se,
            icir=np.nanmean(x) / np.nanstd(x), t_hac=nw_t(x), pos_days=float(np.mean(x[ok] > 0)),
            ic20_all=np.nanmean(ic20[m]), t20_hac=nw_t(ic20[m]),
            seed_ic_min=min(seed_ic) if seed_ic else None, seed_ic_max=max(seed_ic) if seed_ic else None))
    summ = pl.DataFrame(rows)
    write_table(summ, "a01_ic_summary")

    # ---------------------------------------------------------------- pairwise with multiple-testing correction
    prow = []
    for a, b, q in PAIRS:
        d = ic[a] - ic[b]
        sel = (yr == "2024") if (a in TICK_ONLY_2024 or b in TICK_ONLY_2024) else np.ones(len(d), bool)
        x = d[sel]
        t = nw_t(x)
        r = dict(left=label(a), right=label(b), question=q, period="2024" if sel.sum() < len(d) else "2024-2026",
                 days=int(np.isfinite(x).sum()), diff=float(np.nanmean(x)), t_hac=t, p=p_from_t(t),
                 win_rate=float(np.mean(x[np.isfinite(x)] > 0)))
        for y in YEARS:
            xy = d[yr == y]
            r[f"diff_{y}"] = float(np.nanmean(xy)) if sel[yr == y].any() else None
            r[f"t_{y}"] = nw_t(xy) if sel[yr == y].any() else None
        prow.append(r)
    pw = pl.DataFrame(prow)
    pw = pw.with_columns(pl.Series("p_holm", holm(pw["p"].to_numpy())), pl.Series("p_bh", bh(pw["p"].to_numpy())))
    write_table(pw, "a01_pairwise")

    # ---------------------------------------------------------------- horizon: does the increment survive at 20 days?
    hrow = []
    for a, b in [("i5_nom", "d_only_nom"), ("i1t_nom", "d_only_nom"), ("i5_nom", "d_gru"), ("i1t_nom", "i5_nom"),
                 ("d_gru", "d_only_nom"), ("i5_nom", "lgb_d")]:
        d5, d20 = ic[a] - ic[b], ic20[a] - ic20[b]
        hrow.append(dict(left=label(a), right=label(b), ic5_left=np.nanmean(ic[a]), ic20_left=np.nanmean(ic20[a]),
                         diff_h5=np.nanmean(d5), t_h5=nw_t(d5), diff_h20=np.nanmean(d20), t_h20=nw_t(d20, 20)))
    write_table(pl.DataFrame(hrow), "a01_horizon")

    # ---------------------------------------------------------------- figure: forest
    plt = setup_mpl()
    s = summ.sort("ic_all")
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    y = np.arange(s.height)
    for i, r in enumerate(s.iter_rows(named=True)):
        c = MCOLOR.get(r["model"], MUTED)
        ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=c, lw=2, solid_capstyle="round", alpha=0.9)
        ax.scatter([r["ic_all"]], [i], s=46, color=c, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(r["ci_hi"] + 0.0012, i, f"{r['ic_all']:.4f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [r["label"] for r in s.iter_rows(named=True)])
    ax.axvline(float(summ.filter(pl.col("model") == "d_only_nom")["ic_all"][0]), color=INK2, lw=1.2, ls=(0, (6, 4)))
    ax.text(float(summ.filter(pl.col("model") == "d_only_nom")["ic_all"][0]) + 0.0005, -0.75, "日线 TF 基准 0.0851",
            fontsize=8.5, color=INK2, ha="left")
    ax.set_ylim(-1.1, s.height - 0.4)
    ax.set_xlabel("全期 Rank IC（2024-01 至 2026-09，654 个信号日）")
    ax.grid(axis="y", visible=False)
    ax.set_title("13 个模型的 Rank IC 都显著为正（t > 6.4），最好与最差只差 0.015")
    save(fig, "a01_ic_forest", "点 = 日度 Rank IC 均值，线 = 95% Newey-West(5) 置信区间。神经网络为 3 个种子平均；逐笔 2 个种子；"
         "Ridge / LightGBM 1 个种子。\n" + NOTE_TICK)

    # ---------------------------------------------------------------- figure: cumulative IC + cumulative differences
    dates = np.array([mk.dates[d] for d in mk.test_days])
    from datetime import datetime

    import matplotlib.dates as mdates
    xd = [datetime.strptime(d, "%Y%m%d") for d in dates]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    for m in ["i5_nom", "i1t_nom", "d_only_nom", "lgb_d", "ridge_d"]:
        c = np.nancumsum(np.nan_to_num(ic[m]))
        a1.plot(xd, c, color=MCOLOR[m], lw=2 if m in ("i5_nom", "d_only_nom") else 1.4, label=label(m))
    a1.legend(loc="upper left", ncol=1, fontsize=9)
    a1.set_ylabel("累计日度 Rank IC")
    a1.set_title("(a) 累计 Rank IC：三年持续上升，没有明显的失效期")
    for (a, b), c in zip([("i5_nom", "d_only_nom"), ("i1t_nom", "i5_nom")], [C1, C4]):
        dd = np.nancumsum(np.nan_to_num(ic[a] - ic[b]))
        a2.plot(xd, dd, color=c)
        a2.text(xd[-1], dd[-1], f"  {label(a)} − {label(b)}", color=INK, fontsize=9, va="center")
    a2.axhline(0, color=INK2, lw=1)
    a2.set_ylabel("累计 IC 差")
    a2.set_title("(b) 累计 IC 差：5 分钟相对日线的增量约六成在 2024 年积累，1 分钟逐根的落后也集中在 2024 年")
    for ax in (a1, a2):
        for yy in ("2025-01-01", "2026-01-01"):
            ax.axvline(datetime.strptime(yy, "%Y-%m-%d"), color="#d9d9d9", lw=1)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.subplots_adjust(right=0.80, hspace=0.3)
    save(fig, "a01_cum_ic", "日度 Rank IC 的逐日累加；斜率 = 该时段的平均 IC。竖线为年份分界。")
    return summ, pw


if __name__ == "__main__":
    main()
