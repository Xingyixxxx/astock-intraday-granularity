#!/bin/bash
# One-time setup (needs a CUDA build of PyTorch already installed). Usage: bash scripts/setup.sh
set -e
cd "$(dirname "$0")/.."
# AutoDL's default mirror (aliyun) has no polars wheels; fall back to the Tsinghua mirror
pip install -r requirements.txt || pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name() if torch.cuda.is_available() else '-')"
python -m astock2.selfcheck --bench
df -h .
