"""Progress of every run under runs_root (reads the status.json files the trainers keep updating).

    python -m astock2.status                 # one table
    python -m astock2.status --watch 60      # refresh every 60 s (Ctrl-C to quit; safe to close)
    python -m astock2.status --exp tick --tail 20   # also print the last 20 log lines of running runs
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from astock2 import config

STALE_MIN = 15


def _gpu() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        return " | ".join(f"GPU{i}: util {u.strip()}% mem {int(m) / 1024:.1f}/{int(t) / 1024:.0f} GB {tc.strip()}C"
                          for i, (u, m, t, tc) in enumerate(x.split(",") for x in out.splitlines()))
    except Exception:
        return "nvidia-smi not available"


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def table(root: Path, exp: str | None, tail: int) -> str:
    rows = []
    for p in sorted(root.glob("*/*/*/s*/status.json")):
        try:
            s = json.loads(p.read_text())
        except Exception:
            continue
        if exp and s.get("exp") != exp:
            continue
        st = s.get("state", "?")
        age = (time.time() - s.get("updated_ts", 0)) / 60
        if st in ("running", "predicting", "init"):
            if not _alive(s.get("pid", -1)):
                st = "DEAD?" if (p.parent / "DONE").exists() is False else st
            elif age > STALE_MIN:
                st = "STALE?"
        if (p.parent / "DONE").exists():
            st = "done"
        rows.append((s, st, age, p.parent))
    if not rows:
        return f"no runs under {root}"
    hdr = f"{'exp/mode':22s} {'fold':4s} {'seed':>4s} {'state':9s} {'ep':>5s} {'ep%':>6s} {'d/s':>6s} {'eta_ep':>7s} {'eta_max':>8s} " \
          f"{'loss':>7s} {'valIC':>7s} {'best@ep':>10s} {'testIC':>7s} {'gpuGB':>6s} {'upd':>6s}"
    lines = [hdr, "-" * len(hdr)]
    for s, st, age, _ in rows:
        f = lambda k, fmt="{:.4f}": (fmt.format(s[k]) if isinstance(s.get(k), (int, float)) else "-")  # noqa: E731
        best = f"{s['best_val_rank_ic']:.4f}@{s.get('best_epoch', '?')}" if isinstance(s.get("best_val_rank_ic"), (int, float)) and s["best_val_rank_ic"] > -1e9 else "-"
        ep = f"{s.get('epoch', '-')}/{s.get('max_epochs', '-')}"
        lines.append(f"{(s['exp'] + '/' + s.get('mode', '')):22.22s} {s['fold']:4s} {s['seed']:>4} {st:9s} {ep:>5s} "
                     f"{f('epoch_progress', '{:.1%}'):>6s} {f('days_per_sec', '{:.2f}'):>6s} {str(s.get('eta_epoch', '-')):>7s} "
                     f"{str(s.get('eta_run_max', '-')):>8s} {f('train_loss'):>7s} {f('val_rank_ic'):>7s} {best:>10s} "
                     f"{f('test_rank_ic'):>7s} {f('gpu_mem_gb', '{:.1f}'):>6s} {age:5.1f}m")
        if s.get("error"):
            lines.append(f"    error: {s['error']}")
    out = "\n".join(lines)
    if tail:
        for _s, st, _, d in rows:
            if st not in ("done",):
                lf = d / "train.log"
                if lf.exists():
                    out += f"\n\n--- {d} (last {tail} lines) ---\n" + "".join(lf.read_text(errors="ignore").splitlines(True)[-tail:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--exp")
    ap.add_argument("--watch", type=int, default=0)
    ap.add_argument("--tail", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root) if a.root else Path(config.load("i5")["paths"]["runs_root"])
    while True:
        txt = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {_gpu()}\n" + table(root, a.exp, a.tail)
        if a.watch:
            os.system("clear")
        print(txt, flush=True)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
