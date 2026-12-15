# server — 训练代码（CUDA；AutoDL 布局，换机器见 §9）

这个文件夹就是夸克上的"代码文件夹"，整个上传即可。研究设计见 `docs/01_research_design.md`。

## 1. 三个夸克文件夹 → AutoDL 目录

| 夸克文件夹 | 放到 | 内容 | 大小 |
|---|---|---|---|
| `astock_v2_data/`（YF 盘） | `/root/autodl-tmp/astock_v2_data/` | `meta/`、`daily/`、`bars_5m/`、`bars_1m/` | 约 28 GB |
| `tick_clean_out/` | `/root/autodl-tmp/tick_clean_out/` | 清洗后逐笔 `YYYY/YYYYMMDD.parquet` | 全部约 1.24 TB |
| `server/`（本文件夹） | `/root/autodl-tmp/astock_v2_code/` | 代码 | < 1 MB |

路径都在 `configs/base.yaml` 的 `paths:` 里，换位置只改这一处。运行时会生成：

```
/root/autodl-tmp/tick_compact/   逐笔紧凑格式（约 0.53 TB）+ tick_ref.npz
/root/autodl-tmp/tick_stats/     每股每日逐笔统计（小）
/root/autodl-tmp/runs/           每个 run 的日志、状态、检查点、预测 CSV
/root/autodl-tmp/exports/        汇总后要下载回本地的 CSV
```

**逐笔要下载哪些年**：开发折 F21—F23 用到 2017—2023（约 843 亿笔，parquet 约 0.63 TB，紧凑格式约 0.27 TB）；严格检验折 F24—F26 还需要 2024—2026-09（约 815 亿笔）。建议先下 2017—2023，跑完开发折再下 2024—2026。2026-09-21 之后的逐笔用不到（没有 bar 和标签）。

## 2. 环境（一次）

AutoDL 选 PyTorch 镜像（torch 已带 CUDA，不要再用 pip 装 torch）：

```bash
cd /root/autodl-tmp/astock_v2_code
bash scripts/setup.sh
```

它会装 `polars / pyarrow / pyyaml`，打印 GPU 信息，并运行 `python -m astock2.selfcheck --bench`：

- 两项正确性检查（同一股票日的编码不受分块影响；梯度缓存与直接反传一致）必须显示 OK；
- benchmark 给出本卡的 5m / 1m / 逐笔吞吐和每笔显存（bytes/trade），可据此估计耗时；逐笔的 `train.grad_chunk` 取约 `0.5 × 显存 / bytes_per_trade`。

## 3. 逐笔转换（CPU，可与 bar 训练同时进行）

```bash
# 按年转换；断了重跑同一命令会跳过已完成的天
bash scripts/launch.sh tickprep_a python -m astock2.tick_prep convert --years 2017 2018 2019 2020 2021 --workers 6
bash scripts/launch.sh tickprep_b python -m astock2.tick_prep convert --years 2022 2023 --workers 4
python -m astock2.tick_prep check          # 每年：日历天数 / 已转换 / 源文件，检查有没有漏
python -m astock2.tick_prep build-ref      # 全部转换完后运行一次（几分钟），生成 tick_ref.npz
```

- 内存（5090 机器 2026-12 实测）：1.5 亿笔的一天单进程峰值约 11 GB（不含页缓存），2017—2019 年小得多。90 GB 内存下，2017—2021 用 `--workers 6`，2022 年以后用 `--workers 4`。`--batch-rows` 调小可再降内存。
- 速度：服务器实测每进程约 145 万笔/秒（2025 年一天约 80 秒，2026 年一天约 105 秒）；25 核配额下 5—6 个进程，全部约 5—6 小时。
- 磁盘：parquet 1.24 TB + 紧凑 0.53 TB 同时放会接近 2 TB。加 `--delete-source` 会在每天转换成功后删除该天的源 parquet（母本仍在夸克）。
- 每天的结果记在 `tick_compact/tick_prep_manifest.csv`（status = ok / error，error 会写原因）。
- 新增了逐笔数据后要重新 `build-ref`。

## 4. 跑实验

所有长任务都用 `scripts/launch.sh` 启动：`nohup` 后台运行，**SSH 断开、本机合盖都不影响**；日志追加到 `logs/<名字>.log`。

```bash
cd /root/autodl-tmp/astock_v2_code

# 第 1 轮：日线基准 + 5m + 1m 两种切法（F21—F23，种子 0，冷启动），按顺序排队
bash scripts/launch.sh round1 bash scripts/queue.sh d_only i5 i1_patch i1_tok

# 单个实验
bash scripts/launch.sh i5 python -m astock2.run --exp i5
bash scripts/launch.sh i5w python -m astock2.run --exp i5 --mode warm          # 热启动链
bash scripts/launch.sh tick python -m astock2.run --exp tick
bash scripts/launch.sh i5s python -m astock2.run --exp i5 --seeds 0 1 2
bash scripts/launch.sh i5lr python -m astock2.run --exp i5 --set train.lr=5e-4 --name i5_lr5e-4

# 锁定之后才跑严格检验折
bash scripts/launch.sh final_i5 python -m astock2.run --exp i5 --folds F24 F25 F26 --allow-test --seeds 0 1 2
```

- `--exp` 取 `configs/exp/` 里的文件名；`--set a.b=c` 覆盖任意配置；`--name` 改 run 目录名（改了超参时一定要改名，否则会跳过/续跑旧目录）。
- run 目录：`runs/<name>/<cold|warm>/<折>/s<种子>/`。已有 `DONE` 的跳过；有 `ckpt_last.pt` 的从检查点续跑。所以**实例重启、进程被杀之后，重新执行同一条命令即可续上**。
- 停止：`bash scripts/stop.sh <名字>`（发 SIGTERM，训练在下一个交易日边界存检查点再退出；队列不会再开下一个实验）。
- 热启动 `--mode warm`：F21 直接复用冷启动结果（若已跑完），之后每折从上一折最优模型出发，学习率减半，训练 `warm.epochs` 轮。

## 5. 看进度（尤其是逐笔这种长任务）

| 想看什么 | 命令 |
|---|---|
| 所有 run 一张表 | `python -m astock2.status` |
| 每分钟自动刷新 | `python -m astock2.status --watch 60`（放在 tmux 里：`tmux new -s mon`，Ctrl-b d 离开，`tmux attach -t mon` 回来） |
| 某实验 + 最近日志 | `python -m astock2.status --exp tick --tail 20` |
| 实时日志 | `tail -f logs/tick.log`（或 run 目录里的 `train.log`） |
| 每个 epoch 的验证结果 | `cat runs/tick/cold/F21/s0/metrics.csv` |
| GPU | `nvidia-smi` / `watch -n 5 nvidia-smi` |

状态表的列：`ep`（第几个 epoch / 上限）、`ep%`（本 epoch 进度）、`d/s`（每秒处理的交易日数）、`eta_ep`（本 epoch 剩余）、`eta_max`（按最多 epoch 估的剩余上限，早停会提前结束）、`loss`、`valIC`（最近一次验证 Rank IC）、`best@ep`、`testIC`（跑完才有）、`gpuGB`、`upd`（status.json 距今几分钟）。

怎么判断出问题：

- `state` 显示 `STALE?`：进程还在但 15 分钟没更新（可能卡住），看 `tail logs/<名字>.log` 和 `nvidia-smi` 利用率；
- `DEAD?`：进程已不在但没有 `DONE`（被杀或实例关机）→ 重新执行原命令续跑；
- `failed`：报错，表里会显示错误，完整 traceback 在 `train.log`；
- 逐笔每天的进度也会在日志里每 60 秒打一行（`ep 1/15 37.2% | 0.41 days/s | eta epoch 21m`）。

## 6. 结果与下载

```bash
python -m astock2.collect            # 或 --exp i5 tick
```

生成 `exports/summary.csv`（每个 run 一行：验证/检验 Rank IC、ICIR、epoch 数、训练分钟）和 `exports/<实验>__<mode>/pred_test.csv、pred_val.csv、metrics.csv`（所有折和种子合在一起，带 exp/mode/fold/seed 列）。只把 `exports/` 下载回本地即可（每个实验每折几十 MB）。

预测 CSV 列：`date, code, score_5[, score_20], y_raw_5, y_cs_5, y_raw_20, y_cs_20`；每个合格股票日一行；标签无效时为空。

## 7. 常用参数（`configs/base.yaml`）

| 参数 | 默认 | 说明 |
|---|---|---|
| `data.window` | 20 | 跨日窗口 |
| `data.targets` | `[y_cs_5]` | 训练目标，第一个用于早停；`[y_cs_5, y_cs_20]` 为双头 |
| `train.dates_per_step` | 4（逐笔 2） | 每步累积几个交易日的整截面 |
| `train.chunk_days` | 60 | 打乱单位；块开始前重算前 19 天的日表示 |
| `train.grad_chunk` | 2e7 | 带梯度一次前向的最大 token 数（bar：股票数×bar 数）/ 笔数（逐笔）。32 GB 显卡把逐笔调到约 8e6 |
| `train.infer_chunk` | 6e7（逐笔 1e7） | 无梯度前向的同一上限；显存不够时调小 |
| `train.load_workers` | 1（逐笔 3） | 同时读几个交易日的文件；逐笔单线程读一天约 3 秒，3 个线程约 1 秒，与 GPU 速度相当 |
| `train.hist_grad` | false | true = 对 20 天日内表示全部反传（只用于 bar 的消融） |
| `train.epochs / patience` | 15 / 3 | 按验证 Rank IC 早停 |
| `warm.epochs / lr_mult / data` | 4 / 0.5 / all | 热启动 |
| `data.bars_in_ram` | true | 1 分钟 bar 全部年份约 40 GB 内存；不够时设 false |
| `model.intra.arch` / `model.cross.arch` | transformer | v1 结构：日内 `cnn` / `tcn`，跨日 `gru` |
| `train.ema` | 无 | 定下来的配方用 0.995（权重滑动平均，验证/预测用它） |

## 8. 代码结构

```
astock2/
  config.py      YAML 继承 + --set 覆盖
  data.py        日线稠密数组（放显存）、bar 每日文件（放内存）、逐笔每日文件（后台线程预读）
  models.py      BarEncoder / TickEncoder / 日内 Transformer / 跨日 Transformer
  train.py       按交易日整截面训练、日表示缓存、梯度缓存、早停、检查点、预测 CSV、status.json
  run.py         折 × 种子循环；冷/热启动；跳过已完成、续跑未完成
  status.py      进度表        collect.py   汇总导出
  tick_prep.py   逐笔 parquet → 紧凑格式 + 每股统计 + tick_ref.npz
  selfcheck.py   正确性自检与吞吐测试
  evaluate.py    HAC t、扣费 Top-K 回测    baselines.py   Ridge / LightGBM    barcache.py   bar 共享内存缓存
  explain.py     5m 模型的解释：按时段/通道/滞后的置换 IC 下降 + 期望梯度（SHAP）
configs/base.yaml, configs/exp/*.yaml
scripts/setup.sh, launch.sh, stop.sh, queue.sh, pqueue.sh（并行队列）, progress.sh（进度）, pack_results.sh（打包结果）
tools/show.py, icdiff.py（汇总表、配对 IC 差 HAC 检验）
jobs/dev/*.txt   开发折（F21–F23）各轮命令：r1_minute、r2_recipe_ablation（原 r2–r2g 合并去重）、base_dev
jobs/test/*.txt  检验折（F24–F26）各轮命令：r3、r4t、r5、base_test（pqueue 读）
```

本机（Mac，CPU）冒烟测试：建一个 paths 文件指向本机数据，`ASTOCK_PATHS=/path/to/paths.yaml python -m astock2.run --exp i5 --set 'folds.FS={role: dev, train: ["20200102","20200331"], val: ["20200401","20200430"], test: ["20200506","20200529"]}' 'run.folds=[FS]' train.epochs=1`。

## 9. 换到另一台机器（有逐笔的那台）

需要 Linux + NVIDIA 显卡（脚本用 bash 和 `/dev/shm`；Windows 用 WSL2）。

1. **数据**：`astock_v2_data/`（夸克文件夹 1）和 `tick_clean_out/` 放到同一个数据目录，例如 `/data`。已有结果：`results_*.tar.xz` 也放到 `/data`，`sha256sum -c SHA256SUMS` 校验后逐个 `tar -xJf results_i5_nom.tar.xz`，得到 `/data/runs/<实验>/...` 和 `/data/exports/`。
2. **路径**：`cp configs/paths_example.yaml configs/paths_lab.yaml` 改成实际目录，之后每个终端先 `export ASTOCK_PATHS=configs/paths_lab.yaml`（或直接改 `base.yaml` 的 `paths:`）。
3. **环境**：先装 CUDA 版 PyTorch，再 `bash scripts/setup.sh`，自检必须全部 OK。
4. **bar 缓存**：`python -m astock2.barcache --res 1m 5m`（1m 36 GB + 5m 7 GB，写到 `bar_cache`；内存不够就指到 SSD 目录）。
5. **逐笔**：按 §3 转换，再 `--exp tick`。
6. **定下来的配方**：IC 损失（默认）+ `--set train.ema=0.995 data.drop_features=[m_]`。检验年的原命令：`jobs/test/r3.txt`（日度 / 5m / 1m patch）、`jobs/test/r5.txt`（1m token）、`jobs/test/r4t.txt`（v1 结构）、`jobs/test/base_test.txt`（Ridge / LightGBM）。排队 `bash scripts/launch.sh 名字 bash scripts/pqueue.sh 3 jobs/test/X.txt`，进度 `RUNS=/data/runs bash scripts/progress.sh`。
7. **评估**（11 个模型约 2 分钟）：`python -m astock2.evaluate --folds F24 F25 F26 --exp i5_nom d_only_nom ... --per-seed`，输出到 `exports/`（列的定义见 `astock2/evaluate.py` 开头）：
   - `eval_summary_<折>.csv`：每个信号 × 年份/全期的 IC、ICIR、HAC t、三种组合的年化/Sharpe/回撤/超额/换手；
   - `eval_daily_<折>.parquet`：每个信号日的 rank IC、股票数、十分组未来 5 日收益 `ret_q01..q10`、多空 `ret_ls`；
   - `eval_port_daily_<折>.parquet`：每个组合（top50 / top50b150 / topq10）每天的毛/净/基准收益、费用、超额、净值、换手、可买股票数、涨停买不进的数量；
   - `eval_holdings_<折>.parquet`：每个调仓日买入的股票、排名、是否沿用上一期持仓；
   - 信号名 `实验[3s]` = 3 个种子平均，`实验[s0]` = 单个种子（只有 IC 和 top50b150）；再用 `python tools/show.py`、`python tools/icdiff.py` 看表和配对检验。
8. **解释（SHAP）**（i5_nom 三折约 50 分钟）：`python -m astock2.explain --exp i5_nom --folds F24 F25 F26`，输出到 `exports/explain/`：每折的置换结果 `perm_*.parquet`（每组 × 每天的 IC）、SHAP 日汇总 `shap_day_*.npz`（[天, 种子, 滞后, 时段, 通道]）、抽样个股的 SHAP `shap_stock_*.parquet`，以及汇总表 `explain_summary_*.csv`、`shap_summary_*.csv`（只重出汇总加 `--report`）。方法和列的定义见 `astock2/explain.py` 开头。
