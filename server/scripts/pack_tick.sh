#!/bin/bash
# Pack the tick-model results for the cloud drive: predictions (CSV), backtest outputs, permutation results,
# a slim market panel (prices / tradability / labels, 2023-09 on), run dirs without the duplicated pred CSVs, code.
#   bash scripts/pack_tick.sh tick_nom x4_nom        # -> $ROOT/pack_tick/astock_tick_results_<date>.tar.xz + SHA256SUMS
cd "$(dirname "$0")/.." || exit 1
ROOT=${ROOT:-/root/autodl-tmp}; OUT=${OUT:-$ROOT/pack_tick}
EXPS=("$@"); [ ${#EXPS[@]} -gt 0 ] || EXPS=(tick_nom x4_nom)
NAME=astock_tick_results_$(date +%Y%m%d); ST=$OUT/$NAME
set -e
rm -rf "$ST"; mkdir -p "$ST"/{preds,eval,market,runs}
echo "$(date '+%T') evaluate (${EXPS[*]})"
python -m astock2.evaluate --exp "${EXPS[@]}" --mode warm --folds F24 F25 F26 --per-seed --out "$ST/eval/warm_F24_F26" | tail -n 12
python -m astock2.evaluate --exp "${EXPS[@]}" --mode cold --folds F24 --per-seed --out "$ST/eval/cold_F24" | tail -n 12
echo "$(date '+%T') copy predictions / permutation / runs"
python -m astock2.collect --exp "${EXPS[@]}" > /dev/null
for e in "${EXPS[@]}"; do
  for m in cold warm; do [ -d "$ROOT/exports/${e}__$m" ] && cp -al "$ROOT/exports/${e}__$m" "$ST/preds/"; done
  rsync -a --exclude 'pred_*.csv' "$ROOT/runs/$e" "$ST/runs/"
done
cp "$ROOT/exports/summary.csv" "$ST/preds/"
[ -d "$ROOT/exports/explain_tick" ] && cp -al "$ROOT/exports/explain_tick" "$ST/"
tar -czf "$ST/code_astock_v2.tar.gz" --exclude=logs --exclude=__pycache__ -C "$ROOT" astock_v2_code
echo "$(date '+%T') market panel"
python - "$ROOT/astock_v2_data" "$ST/market" <<'EOF'
import shutil, sys
from pathlib import Path
import polars as pl
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cols = ["date", "code", "sid", "di", "open", "high", "low", "close", "pre_close", "vol", "amount", "adj_factor",
        "rec_missing", "traded", "listing_age", "valid_days_60", "eligible", "exclusion_reason", "hist_amt_20",
        "y_raw_5", "y_cs_5", "end_5", "label_reason_5", "y_raw_20", "y_cs_20", "end_20", "label_reason_20",
        "d_close_limit_up", "d_close_limit_down", "d_one_price", "s_log_mv", "s_log_cmv", "s_turnover", "s_ep", "s_bp",
        "s_is_sh", "s_is_chinext", "s_is_star", "x_beta_60"]
cal = pl.read_csv(src / "meta/calendar.csv", schema_overrides={"date": pl.Utf8}).rename({"date": "d"})
df = (pl.scan_parquet(src / "daily/panel.parquet").select(cols).filter(pl.col("date") >= "20230901").collect()
      .join(cal.rename({"di": "end_5", "d": "end_date_5"}), on="end_5", how="left")
      .join(cal.rename({"di": "end_20", "d": "end_date_20"}), on="end_20", how="left").sort(["date", "code"]))
df.write_parquet(dst / "market_daily_20230901_20260918.parquet", compression="zstd")
for f in ("meta/calendar.csv", "meta/stocks.csv", "daily/features.json"):
    shutil.copy(src / f, dst)
print(f"  market panel {df.shape}, {df['date'].min()}..{df['date'].max()}")
EOF
cat > "$ST/说明.md" <<'EOF'
# 逐笔模型结果包（tick_nom = 逐笔+日频，x4_nom = 去掉 4 个订单特征的逐笔+日频）

配方同分钟模型：IC 损失、EMA 0.995、去掉市场级日特征（m_）。种子 0、1。

## 冷启动 / 热启动（和分钟模型比较时注意）
- cold：只有 F24（训练 2017-02..2023-09，验证 2023-10..12，测试 2024 全年），完整冷启动训练。
- warm：F24 = 上面冷启动模型本身；F25、F26 在前一折模型上只用新数据微调 4 个 epoch（学习率 ×0.5），不是全量重训。
- 分钟模型的 F24/F25/F26 都是冷启动。所以 2024 年可以直接比；2025、2026 年两者训练方式不同。

## preds/  —  预测（CSV，和分钟模型导出格式相同）
- `<exp>__<mode>/pred_test.csv`：exp, mode, fold, seed, date, code, score_5, y_raw_5, y_cs_5, y_raw_20, y_cs_20
  - score_5：第 t 日收盘后的打分，越大预期 y_raw_5 越高；只在同一天同一种子内可比，多种子请先按日转成百分位再平均。
  - y_raw_5：t+1 开盘买入 → t+5 收盘的收益；y_raw_20 同理到 t+20；y_cs_*：当日截面 rank-gauss。标签无效时为空。
- `pred_val.csv` 同格式（各折验证期）；`metrics.csv` 逐 epoch 训练曲线；`summary.csv` 每个 run 的汇总。

## eval/  —  现成的回测（astock2/evaluate.py，说明见文件开头的注释）
- `warm_F24_F26/`：2024-01..2026-09-18 三年连续；`cold_F24/`：仅 2024。
- signal 名 `<exp>[2s]` = 两种子百分位平均，`<exp>[s0]`/`[s1]` = 单种子。
- eval_summary（按年 / 全期）、eval_daily（日 rank IC、十分位收益）、eval_port_daily（Top50 缓冲 150、5 个错开子账户、含费用的日收益和净值）、eval_holdings（每期持仓）。

## market/  —  自己构建组合用的行情面板（2023-09-01..2026-09-18，所有股票）
- `market_daily_*.parquet`：未复权 open/high/low/close/pre_close、vol、amount、adj_factor（复权价 = 价格 × adj_factor）、
  traded（当日有成交）、eligible（候选池）、exclusion_reason、标签 y_raw_5/y_raw_20 及其结束日 end_date_5/end_date_20、
  d_close_limit_up/down（收盘涨停/跌停）、d_one_price（一字板）、s_log_mv/s_log_cmv（总/流通市值对数）、s_turnover、s_ep、s_bp、板块标记、x_beta_60。
- 日收益可用 close / pre_close − 1（pre_close 已处理除权）。calendar.csv、stocks.csv、features.json 为原始元数据。
- 完整面板（2016 起、72 个特征原值）在已上传的 astock_v2_data/daily/panel.parquet。

## explain_tick/  —  permutation importance（tick_nom）
- `perm_tick_nom_<fold>_s<seed>.parquet`：date, code, y_raw_5，以及各打乱方案下的打分（base = 未打乱）。
- `tick_perm_summary_tick_nom.csv`：各方案的 IC 下降和 HAC t。

## runs/、code_astock_v2.tar.gz
- runs/<exp>/<mode>/<fold>/s<seed>/：模型权重 ckpt_*.pt、config、训练日志、summary.json（预测 CSV 已在 preds/，这里不重复）。
- code：生成这些结果的代码。
EOF
echo "$(date '+%T') compress"
mkdir -p "$OUT"
tar -C "$OUT" -cf - "$NAME" | xz -T32 -6 > "$OUT/$NAME.tar.xz.tmp"
mv "$OUT/$NAME.tar.xz.tmp" "$OUT/$NAME.tar.xz"
(cd "$OUT" && sha256sum "$NAME.tar.xz" > "$NAME.SHA256")
echo "$(date '+%T') staged $(du -sh "$ST" | cut -f1), archive $(du -h "$OUT/$NAME.tar.xz" | cut -f1): $OUT/$NAME.tar.xz"
rm -rf "$ST"
