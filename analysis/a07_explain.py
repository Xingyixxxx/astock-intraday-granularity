"""A7 5 分钟模型用到了哪些日内信息、这些信息作用在截面的哪一端（基于 pack3 的 explain/ 导出，不重算模型）。

Two attribution methods are already in the export (server/astock2/explain.py):
  permutation importance  shuffle one input group across stocks on the same day -> drop in daily Rank IC
                          (measures the contribution to *ranking accuracy*)
  expected gradients      phi of each input relative to a random other stock's window, ~1000 sampled stocks per day
                          (measures the contribution to the *score*, whether or not it is right)
This module puts the two side by side per 5-minute slot, and uses the per-stock phi to ask whether the intraday part
of the score is itself asymmetric (does it mainly identify the losers?).

Outputs
  tables/a07_slot_profile    49 个 slot：只换当天该 slot 的 IC 下降（HAC t）与 SHAP |phi| 份额
  tables/a07_shap_deciles    按得分或其某个 SHAP 分量排序的十分组 5 日收益（去当日均值，bp）
  tables/a07_score_shape     按得分十分组：平均得分、日特征与日内 bar 的平均贡献、得分偏度
  figures/a07_slot_profile   (a) 置换：IC 下降 (b) SHAP：|phi| 份额
  figures/a07_shap_deciles   按不同分量排序的十分组收益
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.common import C1, C2, C3, C4, EXPORTS, INK, INK2, MUTED, nw_se, nw_t, save, setup_mpl, write_table

X = EXPORTS / "explain"
FOLDS = ("F24", "F25", "F26")


def slot_profile() -> pl.DataFrame:
    P = pl.concat([pl.read_parquet(X / f"perm_i5_nom_{f}.parquet") for f in FOLDS]).filter(pl.col("signal") == "3s")
    base = P.filter(pl.col("group") == "base").select("date", pl.col("rank_ic").alias("ic0"))
    D = (P.filter((pl.col("kind") == "slot") & (pl.col("variant") == "lag0")).join(base, on="date")
         .with_columns(drop=pl.col("ic0") - pl.col("rank_ic")).sort(["group", "date"]))
    shap = pl.read_csv(X / "shap_summary_i5_nom.csv").filter(pl.col("part") == "slot_lag0")
    names = shap["name"].to_list()
    rows = []
    for k in range(49):
        x = D.filter(pl.col("group") == f"slot_{k:02d}")["drop"].to_numpy()
        x = x[np.isfinite(x)]
        rows.append(dict(slot=k, time=names[k], ic_drop=float(x.mean()), se=nw_se(x), t_hac=nw_t(x),
                         shap_share=float(shap["share"][k])))
    return pl.DataFrame(rows)


def shap_stock() -> pl.DataFrame:
    s = pl.concat([pl.read_parquet(X / f"shap_stock_i5_nom_{f}.parquet") for f in FOLDS]).filter(pl.col("y_raw_5").is_finite())
    return s.with_columns((pl.col("y_raw_5") - pl.col("y_raw_5").mean().over("date")).alias("yd"))


def deciles_by(s: pl.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    t = s.with_columns(((pl.col(col).rank().over("date") - 1) / pl.col(col).count().over("date") * 10)
                       .floor().clip(0, 9).cast(pl.Int32).alias("d"))
    daily = t.group_by(["date", "d"]).agg((pl.col("yd").mean() * 1e4).alias("r")).sort(["d", "date"])
    m, se = np.zeros(10), np.zeros(10)
    for d in range(10):
        x = daily.filter(pl.col("d") == d)["r"].to_numpy()
        m[d], se[d] = x.mean(), nw_se(x)
    return m, se


COMPONENTS = [("score", "完整得分"), ("phi_daily", "只用日特征的贡献"), ("phi_bar", "只用日内 bar 的贡献（20 天）"),
              ("phi_bar_lag0", "只用当天 bar 的贡献"), ("phi_lag0_1431_1500", "只用当天 14:31–15:00 的贡献"),
              ("phi_ch_vshare", "只用成交量占比通道的贡献")]


def main():
    sp = slot_profile()
    write_table(sp, "a07_slot_profile", digits=5)
    top = sp.sort("ic_drop", descending=True).head(5)
    print("  top slots by IC drop:", list(zip(top["time"], top["ic_drop"].round(4), top["t_hac"].round(2))))
    print(f"  sum of 49 single-slot drops {sp['ic_drop'].sum():.4f}; last slot share of that "
          f"{sp['ic_drop'][48] / sp['ic_drop'].sum():.2f}; slots with t>2: {sp.filter(pl.col('t_hac') > 2)['time'].to_list()}")

    s = shap_stock()
    rows, dec = [], {}
    for col, lab in COMPONENTS:
        m, se = deciles_by(s, col)
        dec[col] = (m, se)
        rows.append(dict(sort_by=col, label=lab, **{f"q{d + 1:02d}": float(m[d]) for d in range(10)},
                         q01_se=float(se[0]), q10_se=float(se[9]), spread=float(m[9] - m[0])))
    write_table(pl.DataFrame(rows), "a07_shap_deciles", digits=1)

    t = s.with_columns(((pl.col("score").rank().over("date") - 1) / pl.col("score").count().over("date") * 10)
                       .floor().clip(0, 9).cast(pl.Int32).alias("d"))
    shape = (t.group_by("d").agg(pl.col("score").mean(), pl.col("phi_daily").mean(), pl.col("phi_bar").mean(),
                                 pl.col("phi_bar_lag0").mean(), pl.col("phi_lag0_1431_1500").mean(),
                                 (pl.col("yd").mean() * 1e4).alias("ret_bp"))
             .sort("d").with_columns((pl.col("d") + 1).alias("score_decile")).drop("d"))
    skew = s.group_by("date").agg(pl.col("score").skew().alias("a"), pl.col("phi_daily").skew().alias("b"),
                                  pl.col("phi_bar").skew().alias("c"))
    write_table(shape.select("score_decile", pl.all().exclude("score_decile")), "a07_score_shape", digits=3)
    print(f"  mean daily skewness: score {skew['a'].mean():.2f}, phi_daily {skew['b'].mean():.2f}, phi_bar {skew['c'].mean():.2f}")

    # ---------------------------------------------------------------- figures
    plt = setup_mpl()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    x = np.arange(49)
    hl = x == 48
    a1.bar(x, sp["ic_drop"] * 1e3, color=np.where(hl, C1, MUTED), width=0.75)
    a1.errorbar(x, sp["ic_drop"] * 1e3, yerr=1.96 * sp["se"] * 1e3, fmt="none", ecolor=INK2, elinewidth=0.8)
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_ylabel("IC 下降（×0.001）")
    a1.set_title("(a) 置换：只打乱当天某一根 5 分钟 bar，只有最后一根（14:56–15:00）让 IC 明显下降")
    a1.annotate(f"14:56–15:00\nIC −{sp['ic_drop'][48]:.4f}（t = {sp['t_hac'][48]:.1f}）", (48, sp["ic_drop"][48] * 1e3),
                xytext=(-16, -4), textcoords="offset points", ha="right", va="top", fontsize=9, color=INK)
    a2.bar(x, sp["shap_share"] * 100, color=np.where(hl, C1, np.where(x <= 6, C2, MUTED)), width=0.75)
    a2.set_ylabel("当天 bar 的 |φ| 份额（%）")
    a2.set_title(f"(b) SHAP：最后一根占当天 {sp['shap_share'][48] * 100:.0f}%，开盘半小时合计 {sp['shap_share'][:7].sum() * 100:.0f}%，但后者对排序几乎没有贡献")
    a2.set_xticks([0, 7, 13, 19, 25, 31, 37, 43, 48],
                  ["09:30", "10:00", "10:30", "11:00", "13:00", "13:30", "14:00", "14:30", "14:56"])
    a2.set_xlabel("当天的 5 分钟时段（09:30 为开盘集合竞价；11:30–13:00 午休；最后一根含收盘集合竞价）")
    save(fig, "a07_slot_profile", "置换：3 个种子平均得分，654 个检验日，误差线为 95% HAC 置信区间；"
         "SHAP：期望梯度，每天约 1000 只抽样股票；橙色为 09:30–10:00，蓝色为最后一根。")

    fig, ax = plt.subplots(figsize=(10.5, 5))
    cols = {"score": INK, "phi_daily": C2, "phi_bar": C1, "phi_lag0_1431_1500": C3, "phi_ch_vshare": C4}
    for col, lab in COMPONENTS:
        if col not in cols:
            continue
        m, _ = dec[col]
        ax.plot(np.arange(1, 11), m, color=cols[col], marker="o", ms=5, lw=2 if col != "score" else 2.4,
                ls="--" if col == "score" else "-", label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(np.arange(1, 11), [f"D{k}" for k in range(1, 11)])
    ax.set_xlabel("按所列分量在当日截面排序的十分组（D1 最低）")
    ax.set_ylabel("5 日收益，去当日截面均值（bp）")
    ax.legend(loc="lower right", fontsize=9)
    m_bar, m_day = dec["phi_bar"][0], dec["phi_daily"][0]
    ax.set_title(f"只按日内 bar 的贡献排序，最低一组 {m_bar[0]:.0f} bp，与完整得分相同；最高一组只有 +{m_bar[9]:.0f} bp")
    save(fig, "a07_shap_deciles", f"期望梯度的逐股分解（每天约 1000 只抽样股票，654 天）。日特征贡献排序的最低一组为 {m_day[0]:.0f} bp。"
         "分量之间并不独立（日特征与日内贡献的截面相关约 0.46）。")


if __name__ == "__main__":
    main()
