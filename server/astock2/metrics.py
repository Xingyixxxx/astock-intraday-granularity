"""Quick in-run metrics (the full analysis — HAC t, decile backtests, factor regressions — is done locally)."""

from __future__ import annotations

import numpy as np
import torch


def _rank(x: torch.Tensor) -> torch.Tensor:
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return r


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = (a.square().sum() * b.square().sum()).sqrt()
    return float((a * b).sum() / den) if den > 0 else float("nan")


def day_ic(score: torch.Tensor, y: torch.Tensor, min_n: int = 30) -> tuple[float, float]:
    ok = torch.isfinite(score) & torch.isfinite(y)
    if int(ok.sum()) < min_n:
        return float("nan"), float("nan")
    s, t = score[ok].double(), y[ok].double()
    return corr(s, t), corr(_rank(s), _rank(t))


def summarize(ics: list[float], ric: list[float], top: list[float] | None = None) -> dict:
    ic, ri = np.array(ics, float), np.array(ric, float)
    ic, ri = ic[np.isfinite(ic)], ri[np.isfinite(ri)]
    out = {"days": int(len(ri)),
           "ic": float(ic.mean()) if len(ic) else float("nan"),
           "rank_ic": float(ri.mean()) if len(ri) else float("nan"),
           "rank_ic_std": float(ri.std(ddof=1)) if len(ri) > 1 else float("nan")}
    out["rank_icir"] = out["rank_ic"] / out["rank_ic_std"] if out["rank_ic_std"] and out["rank_ic_std"] > 0 else float("nan")
    out["rank_ic_t_naive"] = out["rank_icir"] * np.sqrt(len(ri)) if len(ri) else float("nan")
    out["rank_ic_pos_ratio"] = float((ri > 0).mean()) if len(ri) else float("nan")
    if top:
        tp = np.array(top, float)
        tp = tp[np.isfinite(tp)]
        out["top_decile_minus_mean"] = float(tp.mean()) if len(tp) else float("nan")
    return out


def top_spread(score: torch.Tensor, y: torch.Tensor, q: float = 0.1) -> float:
    ok = torch.isfinite(score) & torch.isfinite(y)
    if int(ok.sum()) < 50:
        return float("nan")
    s, t = score[ok], y[ok]
    k = max(1, int(q * s.numel()))
    return float(t[s.topk(k).indices].mean() - t.mean())
