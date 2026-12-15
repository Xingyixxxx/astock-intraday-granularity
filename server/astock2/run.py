"""Run one experiment over folds x seeds (resumable: finished runs are skipped, unfinished ones resume).

    python -m astock2.run --exp i5                          # dev folds F21-F23, seed 0, cold start
    python -m astock2.run --exp i5 --seeds 0 1 2
    python -m astock2.run --exp i5 --mode warm              # F21 cold (reused from the cold run if finished), then warm chain
    python -m astock2.run --exp i5 --folds F24 F25 F26 --allow-test   # strict test folds, once choices are frozen
    python -m astock2.run --exp i5 --set train.lr=5e-4 --name i5_lr5e4

Run directory: <runs_root>/<name>/<mode>/<fold>/s<seed>/
"""

from __future__ import annotations

import argparse
import shutil
import time
import traceback
from pathlib import Path

import torch
import yaml

from astock2 import config
from astock2.data import DailyStore, device_auto
from astock2.train import Trainer, make_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="configs/exp/<exp>.yaml or a path")
    ap.add_argument("--folds", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--mode", choices=["cold", "warm"], default="cold")
    ap.add_argument("--allow-test", action="store_true", help="allow strict test folds (role: test)")
    ap.add_argument("--name", help="run-directory name (default: exp name)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    a = ap.parse_args()

    cfg = config.load(a.exp, a.set)
    if a.name:
        cfg["name"] = a.name
    cfg["_mode"] = a.mode
    folds = a.folds or cfg["run"]["folds"]
    for f in folds:
        if f not in cfg["folds"]:
            raise SystemExit(f"unknown fold {f}")
        if cfg["folds"][f]["role"] == "test" and not a.allow_test:
            raise SystemExit(f"{f} is a strict test fold; pass --allow-test once the model choices are frozen")
    folds = sorted(folds, key=lambda f: cfg["folds"][f]["train"][1])
    seeds = a.seeds if a.seeds is not None and len(a.seeds) else cfg["run"]["seeds"]
    dev = device_auto(cfg["run"]["device"])
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    exp_dir = Path(cfg["paths"]["runs_root"]) / cfg["name"] / a.mode
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    print(f"[{time.strftime('%H:%M:%S')}] {cfg['name']} ({a.mode}) folds={folds} seeds={seeds} device={dev} -> {exp_dir}", flush=True)

    t0 = time.time()
    daily = DailyStore(cfg["paths"]["data_root"], dev, drop=cfg["data"].get("drop_features"))
    store = make_store(cfg, daily)
    print(f"  daily arrays: D={daily.D} S={daily.S} F={daily.F} ({time.time() - t0:.0f}s)", flush=True)
    if store is not None and hasattr(store, "ensure"):
        lo = min(daily.first_on_or_after(cfg["folds"][f]["train"][0]) for f in folds) - cfg["data"]["window"]
        hi = max(daily.last_on_or_before(cfg["folds"][f]["test"][1]) for f in folds)
        store.ensure(range(max(lo, 0), hi + 1))

    for seed in seeds:
        prev_best, prev_end = None, None
        for i, fold in enumerate(folds):
            rd = exp_dir / fold / f"s{seed}"
            if (rd / "DONE").exists():
                print(f"  skip {fold} s{seed}: DONE", flush=True)
                prev_best, prev_end = rd / "ckpt_best.pt", cfg["folds"][fold]["train"][1]
                continue
            warm = a.mode == "warm" and prev_best is not None
            if a.mode == "warm" and i == 0:
                cold = Path(cfg["paths"]["runs_root"]) / cfg["name"] / "cold" / fold / f"s{seed}"
                if (cold / "DONE").exists():  # the chain starts from the finished cold run: no retraining
                    rd.mkdir(parents=True, exist_ok=True)
                    for fn in ("ckpt_best.pt", "pred_val.csv", "pred_test.csv", "summary.json", "metrics.csv"):
                        if (cold / fn).exists():
                            shutil.copy2(cold / fn, rd / fn)
                    (rd / "DONE").write_text(f"copied from {cold}")
                    print(f"  {fold} s{seed}: reused cold run {cold}", flush=True)
                    prev_best, prev_end = rd / "ckpt_best.pt", cfg["folds"][fold]["train"][1]
                    continue
            init = torch.load(prev_best, map_location=dev, weights_only=True) if warm else None
            tr = Trainer(cfg, fold, seed, rd, daily, store, init_state=init, warm=warm, prev_train_end=prev_end)
            try:
                tr.fit()
            except SystemExit:
                raise
            except BaseException as e:
                tr.status.update(force=True, state="failed", error=repr(e)[:500])
                tr.status.log("FAILED:\n" + traceback.format_exc())
                raise
            prev_best, prev_end = rd / "ckpt_best.pt", cfg["folds"][fold]["train"][1]
            del tr
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    print(f"[{time.strftime('%H:%M:%S')}] all done ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
