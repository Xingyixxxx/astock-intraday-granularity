"""Compact view of an evaluate summary:  python tools/show.py exports/eval_summary_F24_F25_F26.csv [all|2024|"*"]"""
import sys, polars as pl
d = pl.read_csv(sys.argv[1])
c = ["signal", "period", "rank_ic", "icir", "top50_ex_ann_gross", "top50b150_ex_ann", "top50b150_ex_ir", "top50b150_sharpe_net", "top50b150_ex_mdd", "topq10_ex_ann"]
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(400); pl.Config.set_tbl_cols(-1); pl.Config.set_fmt_str_lengths(30); pl.Config.set_tbl_hide_column_data_types(True)
per = sys.argv[2] if len(sys.argv) > 2 else "all"
print(d.filter(pl.col("period") == per if per != "*" else pl.lit(True)).select(c).with_columns(pl.col(pl.Float64).round(3)))
