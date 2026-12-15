"""Paired daily rank-IC difference with HAC (Newey-West, lag 5) t-stat, overall and per year:
    python tools/icdiff.py exports/eval_daily_F24_F25_F26.parquet i5_nom-d_only_nom i1t_nom-i5_nom
"""
import sys, numpy as np, polars as pl
d = pl.read_parquet(sys.argv[1]).pivot(on="signal", index="date", values="rank_ic").sort("date")
cols = {c.split("[")[0]: c for c in d.columns if c != "date"}
def hac_t(x, L=5):
    x = x - x.mean(); n = len(x); g = (x * x).mean()
    for k in range(1, L + 1):
        g += 2 * (1 - k / (L + 1)) * (x[k:] * x[:-k]).mean()
    return np.sqrt(g / n)
pairs = [p.split("-") for p in sys.argv[2:]]
for a, b in pairs:
    t = d.select("date", (pl.col(cols[a]) - pl.col(cols[b])).alias("x")).drop_nulls().filter(pl.col("x").is_not_nan())
    x = t["x"].to_numpy(); yr = t["date"].str.slice(0, 4).to_numpy()
    m = x.mean(); se = hac_t(x)
    py = " ".join(f"{y}:{x[yr == y].mean():+.4f}" for y in sorted(set(yr)))
    print(f"{a:>10} - {b:<10} {m:+.4f}  t {m/se:5.2f}  win {np.mean(x>0):.0%}  {py}")
