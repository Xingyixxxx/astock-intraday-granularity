# analysis — 本地结果再分析（CPU）

只读训练导出的预测与评估表，不重新训练。运行前先 `uv run python -m analysis.prepare --raw-result <目录>`。

| 模块 | 回答的问题 | 表（`results/tables/`） | 图（`results/figures/`） |
|---|---|---|---|
| `common.py` | 共享：路径、模型清单、本地行情数组（`LocalMarket`，与 `evaluate.Market` 同口径）、种子平均得分、HAC t、多重比较校正、作图样式 | — | — |
| `a01_predictability` | 各模型 IC；配对差及 Holm/BH 校正；5 日 vs 20 日 | `a01_ic_summary`、`a01_pairwise`、`a01_horizon` | `a01_ic_forest`、`a01_cum_ic` |
| `a02_deciles` | 十分组收益；两端变化的不对称；最极端 1%/2% | `a02_deciles`、`a02_asymmetry`、`a02_tails` | `a02_deciles_years`、`a02_response_curve` |
| `a03_factors` | 风格暴露；中性化 IC；Fama-MacBeth；按市值分组的 IC | `a03_exposure`、`a03_neutral_ic`、`a03_fama_macbeth`、`a03_ic_by_size` | `a03_exposure`、`a03_neutral_ic`、`a03_ic_by_size` |
| `a04_portfolio` | 集中度前沿（剔除最低 10% … Top50）；同规则配对；滑点敏感性；持仓画像 | `a04_frontier`、`a04_paired_books`、`a04_cost_sensitivity`、`a04_holdings_profile` | `a04_frontier`、`a04_cost` |
| `a05_signal` | 得分持续性与换手；事后平滑；模型间相关；等权集成 | `a05_persistence`、`a05_smoothing`、`a05_signal_corr`、`a05_ensembles` | `a05_persistence`、`a05_smoothing`、`a05_signal_corr` |
| `a06_regimes` | 滚动 IC；按市场状态分组；事件窗口 | `a06_regime_ic`、`a06_events`、`a06_rolling_ic` | `a06_rolling_ic`、`a06_regime_ic` |
| `a07_explain` | 49 根 5 分钟 bar 的置换 vs SHAP；按 SHAP 分量排序的十分组 | `a07_slot_profile`、`a07_shap_deciles`、`a07_score_shape` | `a07_slot_profile`、`a07_shap_deciles` |

约定：

- 模型得分 = 每个种子当天的截面百分位，再对种子取平均（与 `evaluate.py` 的 `实验[3s]` 相同）。
- HAC t 一律 Newey-West，lag 5（5 日标签重叠）。
- 组合：5 个错开的子账户，t+1 开盘买（开盘涨停不可买），持有到 t+5 收盘；费用见 `docs/03_further_analysis.md` §0。
- 图的配色固定对应模型（`common.MCOLOR`），标题写结论；图注写口径。
- 缓存在 `data/derived/`（得分矩阵、行情数组），删掉即可重建。
