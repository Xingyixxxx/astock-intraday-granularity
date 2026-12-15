"""A2 排序改善在哪一端：十分组（逐年、去市场均值）、两端不对称检验、50 分位收益响应曲线。

Deciles follow evaluate.py: q = rank * 10 // n among stocks with a score and a valid y_raw_5 on day t; returns are
y_raw_5 (t+1 open -> t+5 close, before costs). "Demeaned" = minus the equal-weight mean of all such stocks that day,
so the three years (2025 bull market vs flat 2024 / 2026) become comparable.

Outputs
  tables/a02_deciles            模型 × 年份 × 十分组的去均值 5 日收益（bp）
  tables/a02_asymmetry          相对日线 TF：低分组下降量、高分组上升量、两者之差（HAC t），分年
  tables/a02_tails              最低 / 最高 1%、2%、10% 的去均值收益（bp）
  figures/a02_deciles_years     小多图：2024 / 2025 / 2026 / 全期 十分组，日线 vs 5 分钟
  figures/a02_response_curve    50 个分位桶的去均值收益：头部 2% 是否继续上升
"""

from __future__ import annotations

import numpy as np
import polars as pl

from analysis.common import C1, C2, INK, INK2, MCOLOR, YEARS, label, market, nw_t, save, scores, setup_mpl, write_table

MODELS_D = ["d_only_nom", "i5_nom", "i1p_nom", "i1t_nom", "d_gru", "lgb_d", "tick_nom"]


def bucket_returns(model: str, nb: int) -> np.ndarray:
    """[days, nb] mean demeaned y_raw_5 per score bucket (bucket nb-1 = highest scores)."""
    mk = market()
    M = scores(model)
    out = np.full((len(mk.test_days), nb), np.nan)
    for j, d in enumerate(mk.test_days):
        ok = np.isfinite(M[d]) & np.isfinite(mk.y5[d])
        n = int(ok.sum())
        if n < 30:
            continue
        y = mk.y5[d, ok]
        q = M[d, ok].argsort().argsort() * nb // n
        out[j] = np.bincount(q, weights=y - y.mean(), minlength=nb) / np.maximum(np.bincount(q, minlength=nb), 1)
    return out * 1e4   # bp


def main():
    mk = market()
    yr = mk.year_of(mk.test_days)
    dec = {m: bucket_returns(m, 10) for m in MODELS_D}

    rows = []
    for m in MODELS_D:
        for y in YEARS + ["all"]:
            sel = (yr == y) if y != "all" else np.ones(len(yr), bool)
            v = np.nanmean(dec[m][sel], 0)
            rows.append(dict(model=label(m), period=y, **{f"q{k + 1:02d}": float(v[k]) for k in range(10)},
                             spread=float(v[9] - v[0])))
    write_table(pl.DataFrame(rows), "a02_deciles", digits=1)

    # ---------------------------------------------------------------- asymmetry vs the daily Transformer
    arow = []
    for m in ["i5_nom", "i1p_nom", "i1t_nom", "d_gru", "lgb_d", "tick_nom"]:
        for y in YEARS + ["all"]:
            if m == "tick_nom" and y not in ("2024",):
                continue
            sel = (yr == y) if y != "all" else np.ones(len(yr), bool)
            low = dec["d_only_nom"][sel, 0] - dec[m][sel, 0]       # how much lower the model's bottom decile is
            high = dec[m][sel, 9] - dec["d_only_nom"][sel, 9]      # how much higher its top decile is
            asym = low - high
            arow.append(dict(model=label(m), vs="日线 Transformer", period=y, days=int(np.isfinite(low).sum()),
                             low_drop_bp=np.nanmean(low), t_low=nw_t(low), high_rise_bp=np.nanmean(high), t_high=nw_t(high),
                             asym_bp=np.nanmean(asym), t_asym=nw_t(asym),
                             low_share=np.nanmean(low) / (np.nanmean(low) + np.nanmean(high))))
    write_table(pl.DataFrame(arow), "a02_asymmetry", digits=3)

    # ---------------------------------------------------------------- tails (1% ~ 50 stocks, close to a Top-50 book)
    trow = []
    curves = {}
    for m in MODELS_D:
        b100 = bucket_returns(m, 100)
        b50 = bucket_returns(m, 50)
        curves[m] = b50
        sel_all = np.ones(len(yr), bool) if m != "tick_nom" else (yr == "2024")
        trow.append(dict(model=label(m), period="2024" if m == "tick_nom" else "all",
                         bottom1=np.nanmean(b100[sel_all, 0]), bottom2=np.nanmean(b50[sel_all, 0]),
                         bottom10=np.nanmean(dec[m][sel_all, 0]), top10=np.nanmean(dec[m][sel_all, 9]),
                         top2=np.nanmean(b50[sel_all, -1]), top1=np.nanmean(b100[sel_all, -1]),
                         t_top1=nw_t(b100[sel_all, -1]), t_top2=nw_t(b50[sel_all, -1]), t_top10=nw_t(dec[m][sel_all, 9])))
    write_table(pl.DataFrame(trow), "a02_tails", digits=2)

    # ---------------------------------------------------------------- figure: small multiples by year
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
    x = np.arange(10)
    for ax, y in zip(axes, YEARS + ["all"]):
        sel = (yr == y) if y != "all" else np.ones(len(yr), bool)
        for off, m, c in ((-0.19, "d_only_nom", C2), (0.19, "i5_nom", C1)):
            v = np.nanmean(dec[m][sel], 0)
            ax.bar(x + off, v, width=0.36, color=c, label=label(m))
        ax.axhline(0, color=INK2, lw=0.9)
        ax.set_xticks([0, 4, 9], ["Q1\n最低", "Q5", "Q10\n最高"])
        ax.grid(axis="x", visible=False)
        ax.set_title({"all": "全期 2024–2026"}.get(y, f"{y} 年"), fontsize=11.5)
    axes[0].set_ylabel("相对当日全池均值的 5 日收益（bp）")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("三个年份同一形态：加入 5 分钟后最低一组再低 21–31 bp，最高一组只多 5–9 bp", x=0.01, ha="left",
                 fontsize=13.5, fontweight="semibold", color=INK)
    fig.subplots_adjust(top=0.82, wspace=0.08)
    save(fig, "a02_deciles_years", "每个模型按自己的当日得分分十组；柱高 = 组内等权 5 日收益（t+1 开盘→t+5 收盘）减去当日全池等权均值，"
         "未扣费。去均值后 2025 年牛市与 2024 / 2026 年可以放在一起比较。")

    # ---------------------------------------------------------------- figure: 50-bucket response curve (+ zoom on the head)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1, 1]})
    xs = (np.arange(50) + 0.5) * 2
    for m in ["d_only_nom", "i5_nom", "lgb_d"]:
        v = np.nanmean(curves[m], 0)
        for ax in (a1, a2):
            ax.plot(xs, v, color=MCOLOR[m], lw=2 if m != "lgb_d" else 1.5, marker="o", ms=3.5, label=label(m))
    for ax in (a1, a2):
        ax.axhline(0, color=INK2, lw=0.9)
        ax.set_xlabel("得分分位（%），右侧为得分最高")
    a1.set_xlim(0, 100)
    a1.set_ylabel("相对全池均值的 5 日收益（bp）")
    a1.legend(loc="lower right", fontsize=9.5)
    a1.set_title("(a) 全部 50 个分位桶：信息集中在最低 10%")
    a2.set_xlim(50, 100)
    a2.set_ylim(-15, 35)
    a2.axvspan(98, 100, color="#f0f0f0", zorder=0)
    a2.text(97.5, 31, "头部 2%（≈100 只）", fontsize=8.5, color=INK2, ha="right")
    a2.set_title("(b) 放大上半区：头部平缓，LightGBM 在最高分位反而回落")
    save(fig, "a02_response_curve", "按当日得分分 50 个桶（每桶约 100 只），桶内去均值 5 日收益在 654 个信号日上平均，未扣费。")


if __name__ == "__main__":
    main()
