# data_prep — 数据清洗与准备（不上传服务器）

| 部分 | 在哪跑 | 输入 | 输出 |
|---|---|---|---|
| `build_daily.py` | 本机 Mac | XY `A股数据/A股日线`、指数、v1 的 2026 修补面板 | YF `astock_v2_data/meta, daily` |
| `build_bars.py` | 本机 Mac | XY `A股数据/A股分钟/1m_price` + 上一步的 `daily/arrays.npz` | YF `astock_v2_data/bars_1m, bars_5m` |
| `tick_clean/` | 实验室 Windows | HF `逐笔成交.parquet` | 夸克 `tick_clean_out/YYYY/YYYYMMDD.parquet`（已完成） |

逐笔的第二步（清洗后 parquet → 模型用的紧凑格式）在服务器上做：`server/astock2/tick_prep.py`。

## 重新生成（约 8 分钟）

在仓库根目录下（uv 环境）：

```bash
uv run python -m data_prep.build_daily               # ~1 分钟，峰值内存 ~26 GB
uv run python -m data_prep.build_bars --workers 6    # ~7 分钟；已存在的天会跳过，删掉 bars_* 才会重算
```

路径可用环境变量改：`ASTOCK_RAW`（默认 `/Volumes/XY/A股数据`）、`ASTOCK_OUT`（默认 `/Volumes/YF/astock_v2_data`）、`ASTOCK_PATCH_2026`。

## 已做的核对

- 2026-01-05—2026-07-24 共 134 个 `1d_price` 文件是融资融券数据；用 `/Volumes/XY/stock_research_derived/clean_daily/y2026/daily_panel.parquet` 补。该面板在所有能对上的日子（2025 全年、2026-07-27—09-11）与 `1d_price` 逐值一致。
- 新面板与 v1 面板（2021—2025）对比：合格标记、`y_raw_5`、`d_ret_5`、`s_bp`、`m_vol_20` 等完全一致；只有 000029.SZ（2016—2020 长期停牌）的 beta 因窗口起点不同略有差别。
- 1 分钟 bar 每股每天都是 241 根（2025 年起科创/创业板另有 30 根盘后 bar，已丢弃）；与 2026-06-12 逐笔按分钟汇总的成交量逐项相符。
- 逐笔：清洗后的 `20260612.parquet` = HF 原始行数 − 非 A 股 − 撤单，抽查 4 只股票逐行一致；夸克版与 HF 版内容相同。

## 输出数据说明

见 `/Volumes/YF/astock_v2_data/README.md`（随数据一起上传）。
