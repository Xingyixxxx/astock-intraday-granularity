"""Unpack the parts of the server result archives that the local analysis needs into data/raw/.

    uv run python -m analysis.prepare --raw-result /path/to/raw_result

`raw_result/` is the folder of archives downloaded from the GPU server (about 17 GB, not in git):

    pack/      results_{d_only_nom,i5_nom,i1p_nom,i1t_nom,lgb_d,ridge_d}.tar.xz, results_exports.tar.xz
    pack2/     results_{d_gru,h_ct,h_tt,h_cg,h_tg}.tar.xz, results_exports.tar.xz
    pack3/     results_exports.tar.xz              (superset of the earlier exports, adds explain/)
    pack_tick/ astock_tick_results_20261205.tar.xz (tick model predictions, evaluation, market panel)

Only test-fold predictions (F24-F26) and the small run summaries are extracted; model weights (*.pt), validation
predictions and the large tick permutation dumps are skipped. Result: about 8 GB under data/raw/ (6 GB of it are the
F24-F26 test predictions, 87 pred_test.csv files).
"""

from __future__ import annotations

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analysis.common import ROOT

RAW = ROOT / "data" / "raw"
RUN_ARCHIVES = ["pack/results_i5_nom", "pack/results_d_only_nom", "pack/results_i1p_nom", "pack/results_i1t_nom",
                "pack/results_lgb_d", "pack/results_ridge_d", "pack2/results_d_gru", "pack2/results_h_ct",
                "pack2/results_h_tt", "pack2/results_h_cg", "pack2/results_h_tg"]


def keep_run(name: str) -> bool:
    if name.endswith((".pt", "pred_val.csv")):
        return False
    if any(f"/{f}/" in name for f in ("F24", "F25", "F26")):
        return True
    return name.endswith(("summary.json", "metrics.csv", "config.yaml"))


def keep_tick(name: str) -> bool:
    return not name.endswith(".pt") and "/explain_tick/perm_" not in name


def keep_all(name: str) -> bool:
    return True


def extract(archive: Path, dest: Path, rule: str) -> str:
    keep = {"run": keep_run, "tick": keep_tick, "all": keep_all}[rule]
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(archive, "r|xz") as tf:          # streaming: one pass over the archive
        for m in tf:
            if (m.isfile() or m.isdir()) and keep(m.name):
                tf.extract(m, dest, filter="data")
                n += m.isfile()
    return f"{archive.name}: {n} files -> {dest.relative_to(ROOT)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = ROOT.parent / "期末报告" / "raw_result"
    ap.add_argument("--raw-result", type=Path, default=default, help=f"folder with pack*/ archives (default: {default})")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    rr = a.raw_result
    jobs = [(rr / "pack3" / "results_exports.tar.xz", RAW / "exports_pack3", "all"),
            (rr / "pack_tick" / "astock_tick_results_20261205.tar.xz", RAW / "tick", "tick")]
    jobs += [(rr / f"{f}.tar.xz", RAW / "runs", "run") for f in RUN_ARCHIVES]
    missing = [str(j[0]) for j in jobs if not j[0].exists()]
    if missing:
        raise SystemExit("missing archives:\n  " + "\n  ".join(missing))
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(extract, *zip(*jobs)):
            print(" ", msg)
    print("done. Next: uv run python -m analysis.run_all")


if __name__ == "__main__":
    main()
