"""A5 信号本身的性质：持续性与换手、事后平滑（不重训的"换手惩罚"）、模型间相关、等权集成。

Smoothing and ensembles use only the saved test predictions (no retraining). They are chosen after seeing the test
period, so they are exploratory: equal weights, no fitted parameters, and every variant tried is reported.

Outputs
  tables/a05_persistence     得分的日间秩相关（滞后 1、5 日）与 Top50 换手
  tables/a05_smoothing       k 日均值平滑：IC、Top50 缓冲 150 与"剔除最低 10%"的净超额和换手
  tables/a05_signal_corr     模型两两的日度截面 Spearman 相关均值
  tables/a05_ensembles       等权集成：IC、相对 5 分钟的 IC 差（HAC t）、组合表现
  figures/a05_persistence    持续性 vs 换手（散点，直接标注）
  figures/a05_smoothing      平滑天数 k：(a) IC (b) Top50 缓冲 150 的净超额
  figures/a05_signal_corr    相关矩阵热力图（单色顺序色阶）
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

from analysis.common import (
    AY,
    C1,
    C2,
    C6,
    EXPORTS,
    INK,
    INK2,
    MCOLOR,
    MODELS,
    SEQ,
    TICK,
    ev,
    label,
    market,
    nw_t,
    save,
    scores,
    setup_mpl,
    spearman_rows,
    write_table,
)

warnings.simplefilter("ignore", RuntimeWarning)
OFFSETS = {"i1p_nom": (-6, -12, "right"), "i5_nom": (6, 2, "left"), "i1t_nom": (6, -12, "left"),
           "ridge_d": (6, 4, "left"), "d_only_nom": (-6, 6, "right")}
CORR_MODELS = ["d_only_nom", "d_gru", "lgb_d", "ridge_d", "i5_nom", "i1p_nom", "i1t_nom", "h_tg", "tick_nom"]


def lagged_corr(S: np.ndarray, rows: list[int], k: int) -> float:
    vals = []
    for d in rows:
        if d + k >= S.shape[0]:
            continue
        a, b = S[d], S[d + k]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 100:
            vals.append(np.corrcoef(a[ok].argsort().argsort(), b[ok].argsort().argsort())[0, 1])
    return float(np.mean(vals))


def smooth(S: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return S
    out = np.full_like(S, np.nan)
    for d in range(S.shape[0]):
        out[d] = np.nanmean(S[max(0, d - k + 1):d + 1], 0)
    out[~np.isfinite(S)] = np.nan          # same universe as the raw signal
    return out


def book_stats(mk, M, days, k, buf):
    bt = ev.backtest(mk, M, days, k, buf)
    ex = bt["net"] - bt["bench"]
    return float(ex.mean() * AY), nw_t(ex), bt["turnover"], float((bt["gross"] - bt["bench"]).mean() * AY)


def main():
    mk = market()
    days = mk.test_days
    yr = mk.year_of(days)
    summ = pl.read_csv(EXPORTS / "eval_summary_F24_F25_F26.csv")
    tsum = pl.read_csv(TICK / "eval" / "warm_F24_F26" / "eval_summary_F24_F25_F26.csv")
    summ = pl.concat([summ, tsum.select([c for c in summ.columns if c in tsum.columns])], how="diagonal_relaxed")

    # ---------------------------------------------------------------- persistence vs turnover
    prow = []
    for m in [k for k in MODELS if k not in ("x4_nom",)]:
        S = scores(m)
        ns = MODELS[m][2]
        row = summ.filter((pl.col("signal") == f"{m}[{ns}s]") & (pl.col("period") == "all"))
        prow.append(dict(model=label(m), key=m, autocorr_1d=lagged_corr(S, days, 1), autocorr_5d=lagged_corr(S, days, 5),
                         turnover_top50=float(row["top50_turnover"][0]) if row.height and "top50_turnover" in row.columns else None,
                         turnover_top50b150=float(row["top50b150_turnover"][0]) if row.height else None,
                         ic=float(row["rank_ic"][0]) if row.height else None))
    pers = pl.DataFrame(prow)
    write_table(pers.drop("key"), "a05_persistence", digits=3)

    # ---------------------------------------------------------------- smoothing
    srow = []
    for m in ["i5_nom", "d_only_nom", "d_gru"]:
        S = scores(m)
        for k in (1, 2, 3, 5, 10):
            Mk = smooth(S, k)
            ic = spearman_rows(Mk, mk.y5, days)
            ex_b, t_b, to_b, exg_b = book_stats(mk, Mk, days, 50, 150)
            ex_x, t_x, to_x, _ = book_stats(mk, Mk, days, 0.9, None)
            srow.append(dict(model=label(m), k_days=k, ic=float(np.nanmean(ic)), t_ic=nw_t(ic),
                             top50b150_ex_gross=exg_b, top50b150_ex_net=ex_b, top50b150_t=t_b, top50b150_turnover=to_b,
                             excl10_ex_net=ex_x, excl10_t=t_x, excl10_turnover=to_x))
        print(f"  smoothing {m} done")
    sm = pl.DataFrame(srow)
    write_table(sm, "a05_smoothing", digits=4)

    # ---------------------------------------------------------------- signal correlation
    n = len(CORR_MODELS)
    C = np.eye(n)
    rows24 = [d for d in days if mk.dates[d] < "20250101"]
    for i in range(n):
        for j in range(i + 1, n):
            rr = rows24 if "tick_nom" in (CORR_MODELS[i], CORR_MODELS[j]) else days
            C[i, j] = C[j, i] = float(np.nanmean(spearman_rows(scores(CORR_MODELS[i]), scores(CORR_MODELS[j]), rr)))
    write_table(pl.DataFrame({"model": [label(m) for m in CORR_MODELS],
                              **{label(m): C[:, k] for k, m in enumerate(CORR_MODELS)}}), "a05_signal_corr", digits=3)

    # ---------------------------------------------------------------- ensembles (equal-weight percentile average)
    combos = [["i5_nom"], ["i5_nom", "d_only_nom"], ["i5_nom", "d_gru"], ["i5_nom", "lgb_d"], ["i5_nom", "d_gru", "lgb_d"],
              ["d_only_nom", "i5_nom", "i1p_nom", "i1t_nom", "d_gru", "h_ct", "h_tt", "h_cg", "h_tg"]]
    base_ic = spearman_rows(scores("i5_nom"), mk.y5, days)
    erow = []
    for cb in combos:
        M = np.nanmean(np.stack([scores(m) for m in cb]), 0)
        M[~np.isfinite(scores("i5_nom"))] = np.nan
        ic = spearman_rows(M, mk.y5, days)
        d = ic - base_ic
        ex_b, t_b, to_b, _ = book_stats(mk, M, days, 50, 150)
        ex_x, t_x, to_x, _ = book_stats(mk, M, days, 0.9, None)
        name = " + ".join(label(m) for m in cb) if len(cb) < 5 else f"全部 {len(cb)} 个分钟/日线神经网络"
        erow.append(dict(combo=name, ic=float(np.nanmean(ic)), t_ic=nw_t(ic), diff_vs_i5=float(np.nanmean(d)),
                         t_diff=nw_t(d) if len(cb) > 1 else None,
                         **{f"ic_{y}": float(np.nanmean(ic[yr == y])) for y in ("2024", "2025", "2026")},
                         top50b150_ex_net=ex_b, top50b150_t=t_b, top50b150_turnover=to_b, excl10_ex_net=ex_x, excl10_t=t_x))
    # 2024 only: the tick model is cold-started only for F24
    sel = yr == "2024"
    for cb in (["i5_nom"], ["i5_nom", "tick_nom"], ["i5_nom", "d_gru", "tick_nom"]):
        M = np.nanmean(np.stack([scores(m) for m in cb]), 0)
        M[~np.isfinite(scores("i5_nom"))] = np.nan
        ic = spearman_rows(M, mk.y5, days)
        d = (ic - base_ic)[sel]
        erow.append(dict(combo=" + ".join(label(m) for m in cb) + "（仅 2024）", ic=float(np.nanmean(ic[sel])),
                         t_ic=nw_t(ic[sel]), diff_vs_i5=float(np.nanmean(d)), t_diff=nw_t(d) if len(cb) > 1 else None,
                         ic_2024=float(np.nanmean(ic[sel]))))
    write_table(pl.DataFrame(erow, infer_schema_length=None), "a05_ensembles", digits=4)

    # ---------------------------------------------------------------- figures
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for r in pers.iter_rows(named=True):
        if r["turnover_top50b150"] is None:
            continue
        c = MCOLOR.get(r["key"], "#b5b5b5")
        ax.scatter(r["autocorr_1d"], r["turnover_top50b150"] * 100, s=60, color=c, edgecolor="white", linewidth=2, zorder=3)
        dx, dy, ha = OFFSETS.get(r["key"], (6, 4, "left"))
        ax.annotate(r["model"], (r["autocorr_1d"], r["turnover_top50b150"] * 100), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.8, color=INK, ha=ha)
    ax.set_xlabel("得分的日间秩相关（t 与 t+1）")
    ax.set_ylabel("Top50 缓冲 150 的单边换手（%）")
    ax.set_title("日内模型的得分每天变化更大，换手因此是日线模型的 2–3 倍")
    save(fig, "a05_persistence", "每个点一个模型；横轴为相邻两日得分的截面 Spearman 相关均值，纵轴为每次调仓时子账户被替换的持仓比例。")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for m, c in (("i5_nom", C1), ("d_only_nom", C2), ("d_gru", C6)):
        f = sm.filter(pl.col("model") == label(m))
        a1.plot(f["k_days"], f["ic"], color=c, marker="o", ms=5, label=label(m))
        a2.plot(f["top50b150_turnover"] * 100, f["top50b150_ex_net"] * 100, color=c, marker="o", ms=5, label=label(m))
        for r in f.iter_rows(named=True):
            if r["k_days"] in (1, 10):
                a2.annotate(f"k={r['k_days']}", (r["top50b150_turnover"] * 100, r["top50b150_ex_net"] * 100),
                            xytext=(5, 5) if r["k_days"] == 1 else (-5, -13), ha="left" if r["k_days"] == 1 else "right",
                            textcoords="offset points", fontsize=8.5, color=INK2)
    a1.set_xlabel("平滑天数 k（过去 k 日百分位得分的均值）")
    a1.set_ylabel("全期 Rank IC")
    a1.set_xticks([1, 2, 3, 5, 10])
    a1.legend(loc="lower left", fontsize=9)
    a1.set_title("(a) 平滑会损失 IC，5 分钟模型损失最快")
    a2.axhline(0, color=INK2, lw=1)
    a2.set_xlabel("Top50 缓冲 150 的单边换手（%）")
    a2.set_ylabel("年化净超额（%）")
    a2.legend(loc="upper right", fontsize=9)
    a2.set_title("(b) 换手降到一半以下，三个模型的净超额都随之下降")
    save(fig, "a05_smoothing", "平滑只用测试期已保存的预测，不重训；属于看过结果后的探索性检验。")

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff"] + SEQ)
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), C, cmap=cmap, vmin=0.4, vmax=1, edgecolors="white", linewidth=2)
    ax.invert_yaxis()
    labs = [label(m) for m in CORR_MODELS]
    ax.set_xticks(np.arange(n) + 0.5, labs, rotation=40, ha="left")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n) + 0.5, labs)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j + 0.5, i + 0.5, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if C[i, j] > 0.8 else INK)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("日内模型彼此相关 0.92–0.93，与日线模型只有 0.76–0.89", pad=70)
    save(fig, "a05_signal_corr", "格内为两个模型得分的日度截面 Spearman 相关均值（含逐笔的格子只用 2024 年）。")


if __name__ == "__main__":
    main()
