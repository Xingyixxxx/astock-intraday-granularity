# data — 不进 git

```
data/
  raw/                         analysis.prepare 从训练结果包抽出来的文件（约 8 GB）
    exports_pack3/exports/       评估导出：eval_summary / eval_daily / eval_port_daily / eval_holdings，explain/（置换与 SHAP）
    tick/astock_tick_results_20261205/
      preds/                     逐笔模型的检验期预测
      eval/                      逐笔模型的评估导出
      market/                    2023-09-01 至 2026-09-18 的行情面板、交易日历、股票清单（本地回测的价格来源）
    runs/runs/<模型>/cold/<折>/s<种子>/
      pred_test.csv              检验期每日每股得分（F24–F26）
      summary.json, metrics.csv  训练摘要与逐 epoch 指标
  derived/                     analysis 自动生成的缓存（得分矩阵 score_*.npy、行情数组 market_arrays.npz）
```

## 来源

| 文件 | 来自 | 获取方式 |
|---|---|---|
| `raw/` 全部 | GPU 服务器上 `scripts/pack_results.sh`、`scripts/pack_tick.sh` 打的结果包（`raw_result/pack*/`，约 17 GB，附 SHA256SUMS） | 向项目组索取，然后运行 `uv run python -m analysis.prepare --raw-result <目录>` |
| 训练用数据（不在这里） | `data_prep/` 从原始日线、1 分钟和逐笔数据生成，约 28 GB + 逐笔 1.2 TB | 见 `data_prep/README.md` 与 `server/README.md` §1 |

原始行情数据来自第三方、体积大，仓库只包含代码和由代码生成的表图。
