"""A4 从排序到多头组合：只做多前沿、成本敏感性与盈亏平衡滑点、持仓画像。

All portfolios use evaluate.backtest unchanged (5 staggered sub-accounts, t+1 open buy, hold to t+5 close, no buying
at the opening limit-up, commission 3 bp, transfer 0.1 bp, stamp duty 5 bp on sales, slippage 5 bp per side;
benchmark = equal weight of all buyable candidates, no costs). Excess = arithmetic mean daily (portfolio - benchmark)
x 242; t = Newey-West(5).

Outputs
  tables/a04_frontier          持有比例 100%（全池）/ 90%（剔除最低一成）/ ... / Top50：毛超额、净超额、成本、换手、t
  tables/a04_cost_sensitivity  每边滑点 0–30 bp 下的净超额与盈亏平衡滑点
  tables/a04_holdings_profile  Top50（缓冲 150）持仓的特征分位、板块占比、开盘涨停买不进的比例
  figures/a04_frontier         (a) 毛超额 (b) 净超额 随持有比例的变化
  figures/a04_cost             净超额随滑点变化
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl

from analysis.common import AY, EXPORTS, INK2, MCOLOR, TICK, ev, label, market, nw_t, save, scores, setup_mpl, write_table

PF_MODELS = ["i5_nom", "d_only_nom", "d_gru", "lgb_d"]
KS = [(1.0, None, "全池 100%"), (0.9, None, "剔除最低 10%"), (0.7, None, "前 70%"), (0.5, None, "前 50%"),
      (0.3, None, "前 30%"), (0.2, None, "前 20%"), (0.1, None, "前 10%"), (0.05, None, "前 5%"), (50, None, "Top50"),
      (50, 150, "Top50 缓冲150")]


def stats(bt: dict) -> dict:
    g, n, b, c = bt["gross"], bt["net"], bt["bench"], bt["cost"]
    ex_g, ex_n = g - b, n - b
    return dict(ann_gross=ev.perf(g)["ann"], ann_net=ev.perf(n)["ann"], ann_bench=ev.perf(b)["ann"],
                ex_gross=float(ex_g.mean() * AY), ex_net=float(ex_n.mean() * AY), cost=float(c.mean() * AY),
                t_ex_gross=nw_t(ex_g), t_ex_net=nw_t(ex_n), sharpe_net=ev.perf(n)["sharpe"], turnover=bt["turnover"])


def market_with_slippage(mk, slip_bp: float):
    """Same market, slippage per side changed from 5 bp to slip_bp (all other fees unchanged)."""
    d = (slip_bp - 5) / 1e4
    return SimpleNamespace(dates=mk.dates, codes=mk.codes, buyable=mk.buyable, r_oc=mk.r_oc, r_cc=mk.r_cc,
                           sell_cost=mk.sell_cost + d, buy_cost=mk.buy_cost + d)


def main():
    mk = market()
    days = mk.test_days

    # ---------------------------------------------------------------- frontier
    frow = []
    for m in PF_MODELS:
        M = scores(m)
        for k, buf, name in KS:
            bt = ev.backtest(mk, M, days, k, buf)
            frow.append(dict(model=label(m), book=name, **stats(bt)))
        print(f"  frontier {m} done")
    front = pl.DataFrame(frow)
    write_table(front, "a04_frontier", digits=4)

    # paired: is the 5-minute model's exclusion book better than the daily models'? (same days, same benchmark)
    prow = []
    for k, buf, name in [(0.9, None, "剔除最低 10%"), (50, 150, "Top50 缓冲150"), (0.1, None, "前 10%")]:
        bts = {m: ev.backtest(mk, scores(m), days, k, buf) for m in ["i5_nom", "d_only_nom", "d_gru"]}
        for b in ["d_only_nom", "d_gru"]:
            for col in ("gross", "net"):
                d = bts["i5_nom"][col] - bts[b][col]
                prow.append(dict(book=name, left=label("i5_nom"), right=label(b), basis=col,
                                 diff_ann=float(d.mean() * AY), t_hac=nw_t(d)))
    write_table(pl.DataFrame(prow), "a04_paired_books", digits=4)

    # ---------------------------------------------------------------- cost sensitivity / break-even slippage
    crow = []
    slips = [0, 5, 10, 20, 30]
    for m in ["i5_nom", "d_only_nom", "d_gru"]:
        M = scores(m)
        for k, buf, name in [(50, 150, "Top50 缓冲150"), (50, None, "Top50"), (0.1, None, "前 10%"), (0.9, None, "剔除最低 10%")]:
            vals = {}
            for s in slips:
                st = stats(ev.backtest(market_with_slippage(mk, s), M, days, k, buf))
                vals[s] = st
            a = vals[0]["ex_net"]
            slope = (vals[0]["ex_net"] - vals[10]["ex_net"]) / 10
            crow.append(dict(model=label(m), book=name, turnover=vals[5]["turnover"],
                             **{f"ex_net_slip{s}": vals[s]["ex_net"] for s in slips},
                             breakeven_slip_bp=a / slope if slope > 0 else None))
    write_table(pl.DataFrame(crow), "a04_cost_sensitivity", digits=4)

    # ---------------------------------------------------------------- holdings profile (top50b150 from the exports)
    h = pl.concat([pl.read_parquet(EXPORTS / "eval_holdings_F24_F25_F26.parquet").filter(pl.col("spec") == "top50b150"),
                   pl.read_parquet(TICK / "eval" / "warm_F24_F26" / "eval_holdings_F24_F25_F26.parquet")
                   .filter(pl.col("spec") == "top50b150")], how="diagonal_relaxed")
    port = pl.concat([pl.read_parquet(EXPORTS / "eval_port_daily_F24_F25_F26.parquet"),
                      pl.read_parquet(TICK / "eval" / "warm_F24_F26" / "eval_port_daily_F24_F25_F26.parquet")],
                     how="diagonal_relaxed")
    chars = {c: mk.char(c) for c in ("size", "vol20", "turnover", "rev5", "illiq", "bp")}
    pct = {}
    for c, A in chars.items():
        P = np.full_like(A, np.nan)
        for d in days:
            ok = np.isfinite(A[d]) & mk.eligible[d]
            P[d, ok] = (A[d, ok].argsort().argsort() + 0.5) / ok.sum()
        pct[c] = P
    lim_up = mk.raw("d_close_limit_up")
    hrow = []
    for sname in ["i5_nom[3s]", "d_only_nom[3s]", "d_gru[3s]", "lgb_d[1s]", "i1t_nom[3s]", "tick_nom[2s]"]:
        g = h.filter(pl.col("signal") == sname)
        if g.height == 0:
            continue
        di = np.array([mk.di[d] for d in g["date"].to_list()])
        si = np.array([mk.sid[c] for c in g["code"].to_list()])
        y = mk.y5[di, si]
        ymean = np.array([np.nanmean(mk.y5[d][mk.eligible[d]]) for d in di])
        pp = port.filter((pl.col("signal") == sname) & (pl.col("spec") == "top50"))
        r = dict(signal=sname, model=label(sname.split("[")[0]), n_rows=g.height,
                 **{f"pct_{c}": float(np.nanmean(pct[c][di, si])) for c in pct},
                 share_chinext_star=float(np.mean([mk.codes[s][:3] in ("300", "301", "302", "688", "689") for s in si])),
                 share_limit_up_t=float(np.nanmean(lim_up[di, si])), kept_share=float(g["kept"].mean()),
                 hold_ret_vs_pool_bp=float(np.nanmean(y - ymean) * 1e4),
                 top50_blocked_share=float((pp["n_blocked"].drop_nulls() / 50).mean()) if pp.height else None)
        hrow.append(r)
    write_table(pl.DataFrame(hrow), "a04_holdings_profile", digits=3)

    # ---------------------------------------------------------------- figures
    plt = setup_mpl()
    names = ["全池", "剔除\n最低10%", "前70%", "前50%", "前30%", "前20%", "前10%", "前5%", "Top50"]
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for m in PF_MODELS:
        f = front.filter((pl.col("model") == label(m)) & (pl.col("book") != "Top50 缓冲150"))
        for ax, col in ((a1, "ex_gross"), (a2, "ex_net")):
            v = f[col].to_numpy() * 100
            ax.plot(x, v, color=MCOLOR[m], marker="o", ms=5, lw=2 if m in ("i5_nom", "d_only_nom") else 1.4, label=label(m))
    for ax in (a1, a2):
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, names, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    a1.set_ylabel("相对全池等权的年化超额（%）")
    a1.set_title("(a) 扣费前：越集中超额越高（LightGBM 例外）")
    a2.set_title("(b) 扣费后：剔除最低 10% 已有 3.9%（t = 4.3），继续集中 t 降到 1 以下")
    a1.legend(loc="lower left", fontsize=9.5)
    save(fig, "a04_frontier", "每个点是一种只做多组合：按得分持有可买股票的前 x%（等权），5 个错开子账户，t+1 开盘买入、持有到 t+5 收盘。"
         "“剔除最低 10%”= 用打分只做排除。基准为全部可买候选股等权、不扣费。2024-01 至 2026-09。\n5 分钟模型的净超额 t：剔除最低 10% 4.3，前 50% 1.3，前 10% 0.7，Top50 0.4（全表见 a04_frontier）。")

    c = pl.DataFrame(crow).filter(pl.col("book") == "Top50 缓冲150")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for r in c.iter_rows(named=True):
        m = {label(k): k for k in PF_MODELS}[r["model"]]
        v = [r[f"ex_net_slip{s}"] * 100 for s in slips]
        ax.plot(slips, v, color=MCOLOR[m], marker="o", ms=5, label=f"{r['model']}（换手 {r['turnover']:.0%}）")
        if r["breakeven_slip_bp"] is not None and 0 < r["breakeven_slip_bp"] < 35:
            ax.annotate(f"盈亏平衡 ≈ {r['breakeven_slip_bp']:.0f} bp", (r["breakeven_slip_bp"], 0), xytext=(0, 14),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(5, color="#cfcfcf", lw=1)
    ax.text(5.3, ax.get_ylim()[1] * 0.92, "基准设定 5 bp", fontsize=8.5, color=INK2)
    ax.set_xlabel("每边滑点（bp），佣金、过户费、印花税不变")
    ax.set_ylabel("年化净超额（%）")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Top50（缓冲 150）：5 分钟模型的盈亏平衡滑点仅约 14 bp，日线 GRU 约 36 bp")
    save(fig, "a04_cost", "盈亏平衡滑点 = 年化净超额降到 0 时的每边滑点（按 0 与 10 bp 两点线性外推）。")


if __name__ == "__main__":
    main()
