"""Gather finished runs into small CSVs to download and analyse locally.

    python -m astock2.collect                 # every experiment under runs_root
    python -m astock2.collect --exp i5 tick

Writes <export_root>/:
    summary.csv                         one row per finished run (val/test rank IC, ICIR, epochs, seconds)
    <exp>__<mode>/pred_test.csv         all folds and seeds, columns: exp, mode, fold, seed, date, code, score_*, labels
    <exp>__<mode>/pred_val.csv
    <exp>__<mode>/metrics.csv           per-epoch training curves
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from astock2 import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*")
    ap.add_argument("--root")
    ap.add_argument("--out")
    a = ap.parse_args()
    p = config.load("i5")["paths"]
    root = Path(a.root or p["runs_root"])
    out = Path(a.out or p["export_root"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    groups: dict[tuple, list[Path]] = {}
    for done in sorted(root.glob("*/*/*/s*/DONE")):
        rd = done.parent
        exp, mode, fold, seed = rd.parts[-4], rd.parts[-3], rd.parts[-2], int(rd.parts[-1][1:])
        if a.exp and exp not in a.exp:
            continue
        groups.setdefault((exp, mode), []).append(rd)
        sp = rd / "summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            rows.append(dict(exp=exp, mode=mode, fold=fold, seed=seed, best_epoch=s.get("best_epoch"),
                             epochs_run=s.get("epochs_run"), train_min=round(s.get("train_seconds", 0) / 60, 1),
                             val_rank_ic=s["val"]["rank_ic"], val_icir=s["val"]["rank_icir"],
                             test_rank_ic=s["test"]["rank_ic"], test_ic=s["test"]["ic"], test_icir=s["test"]["rank_icir"],
                             test_t_naive=s["test"]["rank_ic_t_naive"], test_pos_ratio=s["test"]["rank_ic_pos_ratio"],
                             test_top_decile_minus_mean=s["test"].get("top_decile_minus_mean"), test_days=s["test"]["days"]))
    if rows:
        pl.DataFrame(rows).sort(["exp", "mode", "fold", "seed"]).write_csv(out / "summary.csv", float_precision=5)
        print(pl.DataFrame(rows).group_by(["exp", "mode", "fold"]).agg(
            pl.len().alias("seeds"), pl.col("val_rank_ic").mean(), pl.col("test_rank_ic").mean()).sort(["exp", "mode", "fold"]))
    for (exp, mode), rds in groups.items():
        g = out / f"{exp}__{mode}"
        g.mkdir(exist_ok=True)
        for name in ("pred_test", "pred_val", "metrics"):
            frames = []
            for rd in rds:
                f = rd / f"{name}.csv"
                if f.exists():
                    df = pl.read_csv(f, schema_overrides={"date": pl.Utf8, "code": pl.Utf8} if name != "metrics" else None)
                    frames.append(df.select(pl.lit(exp).alias("exp"), pl.lit(mode).alias("mode"), pl.lit(rd.parts[-2]).alias("fold"),
                                            pl.lit(int(rd.parts[-1][1:])).alias("seed"), pl.all()))
            if frames:
                pl.concat(frames, how="diagonal_relaxed").write_csv(g / f"{name}.csv", float_precision=6)
        print(f"  {g}: {len(rds)} runs")
    print(f"exports in {out}")


if __name__ == "__main__":
    main()
