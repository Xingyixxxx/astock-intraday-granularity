# 日内数据越细，A 股收益排序越准吗？

**A-share intraday granularity × causal Transformer**：在同一个"未来 5 日截面收益排序"任务里，比较日线、5 分钟、1 分钟和逐笔成交四种输入，并检验排序上的改善能否变成扣费后的组合收益。

高级大数据金融课程期末项目。

## 主要结论

| | 结果 | 出处 |
|---|---|---|
| 预测力 | 13 个模型在 2024-01 至 2026-09 的 654 个检验日上 Rank IC 都显著为正（0.080–0.095，t > 6.4） | `results/tables/a01_ic_summary` |
| 日内增量 | 5 分钟相对同结构日线模型：原始 IC +0.0095（t = 2.2，多重比较后不显著）；**剥离 9 个风格特征后 +0.015（t = 5.4），三年都为正** | `a01_pairwise`、`a03_neutral_ic` |
| 越细越好？ | 否。1 分钟比 5 分钟差（中性化后 t = −3.6）；逐笔 2024 年与 5 分钟持平 | `a01_pairwise`、`a03_neutral_ic` |
| 改善在哪 | 几乎都在识别最差的一成股票：最低组 −25bp（t = 6.3）、最高组 +7bp（t = 1.7） | `a02_asymmetry` |
| 组合 | Top50 扣费后看不出差别（换手是日线模型的 2–3 倍）；**剔除最低 10% 后等权：年化净超额 3.9%（t = 4.3），比日线模型多 1.4pp（t = 6.1）** | `a04_frontier`、`a04_paired_books` |
| 信息在哪 | 信号日最后 5 分钟（含收盘集合竞价）；小盘股；高波动、大盘上涨的时段 | `a07_slot_profile`、`a03_ic_by_size`、`a06_regime_ic` |

详细结果：[docs/02_experiment_record.md](docs/02_experiment_record.md)（训练实验）、[docs/03_further_analysis.md](docs/03_further_analysis.md)（本地再分析，含全部图）。汇报框架：[docs/04_report_framework.md](docs/04_report_framework.md)。

![](results/figures/a04_frontier.png)

## 仓库结构

```
data_prep/           ① 数据准备（本机 CPU）：日线面板、1/5 分钟 bar、逐笔清洗
  build_daily.py       日线 → meta/、daily/（特征、标签、候选池）
  build_bars.py        1 分钟原始 → bars_1m/、bars_5m/（5 分钟单列 09:30 开盘竞价，共 49 格）
  tick_clean/          逐笔原始 parquet 清洗（实验室 Windows 机器上跑）
server/              ② 训练与评估（Linux + NVIDIA GPU）
  astock2/             模型、训练、评估、解释（evaluate.py / explain.py / tick_perm.py …）
  configs/             base.yaml + exp/*.yaml（每个实验一份）
  jobs/dev, jobs/test  开发折与检验折每轮实验的命令行
  scripts/, tools/     队列、进度、打包；汇总表与配对 IC 检验
analysis/            ③ 本地结果再分析（CPU，读训练导出的预测）
  common.py            复用 server/astock2/evaluate.py 的回测与统计函数
  a01 … a07            预测力 / 十分组 / 风格因子 / 组合 / 信号性质 / 市场状态 / 可解释性
  prepare.py           从结果压缩包抽取需要的文件到 data/raw/
  run_all.py           按顺序运行全部分析
results/             analysis 的输出：figures/*.png、tables/*.csv + *.md
docs/                01 研究设计 · 02 实验结果记录 · 03 进一步分析 · 04 汇报框架
data/                不进 git，见 data/README.md
```

数据流：`data_prep` → 训练数据（约 28 GB + 逐笔 1.2 TB）→ `server` 在 GPU 上训练、评估，导出预测与评估表（`raw_result/` 压缩包，约 17 GB）→ `analysis` 在本机重算全部表图。

## 环境（uv）

```bash
uv sync                      # Python 3.12 + numpy / polars / matplotlib / scipy（数据准备与分析够用）
uv sync --extra train        # 需要在本机跑训练代码时再装 torch、lightgbm
```

GPU 服务器上用镜像自带的 CUDA 版 PyTorch，按 `server/README.md` 的 `scripts/setup.sh` 安装，不要用 uv 装 torch。

## 复现分析（不需要 GPU）

```bash
# 1. 从训练结果包抽取预测、评估表和行情面板（约 8 GB，raw_result/ 的结构见 analysis/prepare.py）
uv run python -m analysis.prepare --raw-result /path/to/raw_result

# 2. 运行全部分析，输出到 results/（约 5 分钟；首次运行会在 data/derived/ 建缓存，稍慢）
uv run python -m analysis.run_all
uv run python -m analysis.run_all a04        # 只跑某一个模块
```

本地回测与服务器端 `evaluate.py` 逐项一致（`i5_nom[3s]` 的 IC、ICIR、HAC t、Top50 超额与换手都能复现），校验方法见 `docs/03_further_analysis.md` §0。

## 复现训练（需要 GPU 和原始数据）

见 [server/README.md](server/README.md)：数据目录放置、`scripts/setup.sh` 自检、bar 缓存、逐笔转换、按 `jobs/test/*.txt` 排队训练、`python -m astock2.evaluate` 导出评估。每个 run 的训练耗时见 `docs/02_experiment_record.md` 附录 C；逐笔模型另需约 1.8 TB 磁盘（清洗后 parquet 1.24 TB + 紧凑格式约 0.53 TB）。

## 数据说明

原始行情（日线、1 分钟、逐笔）来自第三方数据源，体积大，不随仓库分发。`data/README.md` 列出了分析需要的文件和各自来源。

## 注意事项

- 2024–2026 是严格检验期，但 2024、2025 年在期中阶段已被看过；`docs/03` 的再分析全部是看过检验期之后做的探索性分析。
- 组合基准为可买候选股等权、不扣费；没有模拟冲击成本、最低佣金与容量。
- 逐笔模型只有 2 个种子，且只有 2024 年是冷启动。
