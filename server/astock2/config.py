"""YAML configs with `inherit:` chains, deep merge and `--set a.b=c` overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]          # server/
CONFIG_DIR = ROOT / "configs"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        p = (path.parent / parent) if not os.path.isabs(parent) else Path(parent)
        if not p.exists():
            p = CONFIG_DIR / parent
        cfg = _merge(_resolve(p), cfg)
    return cfg


def _parse_value(s: str):
    try:
        v = yaml.safe_load(s)
    except yaml.YAMLError:
        return s
    if isinstance(v, str):  # YAML 1.1 reads "5e-4" (no dot) as a string
        try:
            return float(v)
        except ValueError:
            pass
    return v


def load(exp: str | Path, overrides: list[str] | None = None) -> dict:
    p = Path(exp)
    if not p.exists():
        p = CONFIG_DIR / "exp" / (str(exp) if str(exp).endswith(".yaml") else f"{exp}.yaml")
    cfg = _resolve(p)
    cfg.setdefault("name", p.stem)
    paths_file = os.environ.get("ASTOCK_PATHS")
    if paths_file:  # machine-specific paths, see configs/paths_example.yaml
        pf = _resolve(Path(paths_file))
        if "bar_cache" in pf:
            cfg.setdefault("data", {})["bar_cache"] = pf.pop("bar_cache")
        cfg = _merge(cfg, {"paths": pf})
    for o in overrides or []:
        key, _, val = o.partition("=")
        node = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = _parse_value(val)
    return cfg
