"""Synthetic self-checks and a throughput benchmark (no data files needed). Run on the server before long jobs:

    python -m astock2.selfcheck            # correctness: segment isolation, gradient caching == direct backprop
    python -m astock2.selfcheck --bench    # fwd+bwd throughput of the bar5 / bar1 / tick encoders on this GPU
"""

from __future__ import annotations

import argparse
import contextlib
import time

import torch

from astock2 import config
from astock2.data import TickDay, device_auto
from astock2.models import BarEncoder, Model, TickEncoder


def fake_tick_day(n_seg: int, mean_trades: int, dev, gen=None) -> TickDay:
    g = gen or torch.Generator().manual_seed(0)
    counts = torch.randint(max(1, mean_trades // 4), mean_trades * 2, (n_seg,), generator=g)
    ss = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    n = int(ss[-1])
    slot = torch.cat([torch.sort(torch.randint(0, 241, (int(c),), generator=g)).values for c in counts]).to(torch.uint8)
    cols = dict(slot=slot, dt=torch.randint(0, 200, (n,), generator=g).to(torch.uint8),
                dp=torch.randint(-3, 4, (n,), generator=g).to(torch.int8),
                prel=torch.randint(-500, 500, (n,), generator=g).to(torch.int16),
                lamt=torch.randint(60, 160, (n,), generator=g).to(torch.uint8),
                side=torch.randint(0, 16, (n,), generator=g).to(torch.uint8),
                aggr=torch.randint(60, 200, (n,), generator=g).to(torch.uint8),
                pas=torch.randint(60, 200, (n,), generator=g).to(torch.uint8))
    ref = torch.tensor([9.0, 13.0, 13.0]).repeat(n_seg, 1)
    return TickDay(torch.arange(n_seg).to(dev), ss.to(dev), {k: v.to(dev) for k, v in cols.items()}, n, ref.to(dev))


# The tick encoder casts features to float32 internally and CUDA index_add is atomic (summation order varies),
# so on GPU the double-precision checks only agree to float32 round-off. Real leakage would be orders larger.
def _tol(dev, cpu_tol: float) -> float:
    return cpu_tol if dev.type == "cpu" else 1e-5


def check_isolation(dev) -> None:
    cfg = config.load("tick")
    tol = _tol(dev, 1e-9)
    for mixer in ("conv", "attn"):
        cfg["model"]["tick"]["mixer"] = mixer
        enc = TickEncoder(64, cfg["model"]["intra"], cfg["model"]["tick"]).to(dev).double()
        day = fake_tick_day(8, 300, dev)
        day.ref = day.ref.double()
        with torch.no_grad():
            a = enc(day, 0, 8)
            b = enc(day, 3, 8)
        err = (a[3:] - b).abs().max().item()
        print(f"  segment isolation ({mixer}): max |z_full - z_sub| = {err:.2e}  {'OK' if err < tol else 'FAIL'}")
        assert err < tol


def check_gradcache(dev) -> None:
    """Loss on z from a chunked no-grad pass + re-forward with dL/dz must equal direct backprop."""
    cfg = config.load("tick")
    torch.manual_seed(0)
    m = Model(cfg, 10).to(dev).double()
    m.eval()  # no dropout in either path
    day = fake_tick_day(12, 200, dev)
    day.ref = day.ref.double()
    W = cfg["data"]["window"]
    Xd = torch.randn(12, W, 10, dtype=torch.float64, device=dev)
    ing = torch.ones(12, W, dtype=torch.bool, device=dev)
    has = torch.ones(12, W, dtype=torch.bool, device=dev)
    hist = torch.randn(12, W - 1, 64, dtype=torch.float64, device=dev)
    y = torch.randn(12, dtype=torch.float64, device=dev)

    def loss_of(z):
        s = m.cross(torch.cat([hist, z.unsqueeze(1)], 1), has, Xd, ing)[:, 0].double()
        s, t = s - s.mean(), y - y.mean()
        return 1 - (s * t).sum() / (s.square().sum() * t.square().sum()).sqrt()

    m.zero_grad()
    loss_of(m.intra(day, 0, 12)).backward()
    g_direct = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    m.zero_grad()
    with torch.no_grad():
        z = torch.cat([m.intra(day, a, b) for a, b in ((0, 5), (5, 12))])
    z.requires_grad_(True)
    loss_of(z).backward()
    for a, b in ((0, 4), (4, 9), (9, 12)):
        m.intra(day, a, b).backward(z.grad[a:b])
    g_cache = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    # Some biases have an exactly-zero true gradient (softmax pooling and the Pearson loss are shift invariant);
    # their grads are pure round-off, so scale each parameter by at least 1e-4 of the largest gradient.
    floor = 1e-4 * max(x.abs().max().item() for x in g_direct)
    err = max((x - y_).abs().max().item() / max(x.abs().max().item(), floor) for x, y_ in zip(g_direct, g_cache))
    tol = _tol(dev, 1e-8)
    print(f"  gradient caching vs direct: max relative grad diff = {err:.2e}  {'OK' if err < tol else 'FAIL'}")
    assert err < tol and len(g_direct) == len(g_cache)


def bench(dev) -> None:
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
    cfg = config.load("i5")
    for res, kind, n in (("5m", "tok", 4096), ("1m", "patch", 4096), ("1m", "tok", 2048)):
        enc = BarEncoder(res, kind, 64, cfg["model"]["intra"]).to(dev)
        X = torch.randn(n, 241 if res == "1m" else 49, 7, device=dev).half()
        opt = torch.optim.AdamW(enc.parameters())
        for i in range(8):
            if i == 3:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
            with amp:
                z = enc(X)
            z.float().square().mean().backward()
            opt.step()
            opt.zero_grad()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"  bars {res}/{kind}: {5 * n / (time.time() - t0):,.0f} stock-days/s (fwd+bwd)")
    tc = config.load("tick")
    enc = TickEncoder(64, tc["model"]["intra"], tc["model"]["tick"]).to(dev)
    day = fake_tick_day(400 if dev.type == "cuda" else 40, 30000 if dev.type == "cuda" else 3000, dev)
    opt = torch.optim.AdamW(enc.parameters())
    for i in range(6):
        if i == 2:
            if dev.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
        with amp:
            z = enc(day, 0, int(day.seg_sid.numel()))
        z.float().square().mean().backward()
        opt.step()
        opt.zero_grad()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    el = (time.time() - t0) / 4
    mem = torch.cuda.max_memory_allocated() / day.n if dev.type == "cuda" else float("nan")
    print(f"  tick encoder: {day.n / el / 1e6:,.1f} M trades/s (fwd+bwd), {day.n / 1e6:.1f} M trades/pass, ~{mem:,.0f} bytes/trade")


def check_v1_arch(dev) -> None:
    """v1 encoders (cnn / tcn intraday, gru cross-day): no mixing across stocks; tcn ignores bars after the last
    valid one; a stock without any valid bar still gets a finite z."""
    from astock2.models import CrossDay
    tol = _tol(dev, 1e-9)
    g = torch.Generator().manual_seed(0)
    X = torch.randn(6, 49, 7, generator=g).double()
    X[..., 6] = 1.0
    X[1, 40:, 6] = 0.0          # stock 1: last 9 bars missing
    X[2, :, 6] = 0.0            # stock 2: no valid bar
    X = X.to(dev)
    for arch in ("cnn", "tcn"):
        enc = BarEncoder("5m", "tok", 64, {"arch": arch}).to(dev).double()
        with torch.no_grad():
            a, b = enc(X), enc(X[3:])
            X2 = X.clone()
            X2[1, 45:, :6] += 5.0   # change bars after the last valid one
            c = enc(X2)
        err = (a[3:] - b).abs().max().item()
        ok = err < tol and torch.isfinite(a).all().item()
        print(f"  {arch} intraday: batch isolation {err:.2e}, finite {torch.isfinite(a).all().item()}  {'OK' if ok else 'FAIL'}")
        assert ok
        if arch == "tcn":
            e2 = (a[1] - c[1]).abs().max().item()
            print(f"  tcn: bars after the last valid bar change z by {e2:.2e}  {'OK' if e2 < tol else 'FAIL'}")
            assert e2 < tol
    cc = {"arch": "gru", "layers": 1, "heads": 4, "causal": True, "dropout": 0.0}
    cd = CrossDay(64, 10, 64, 20, cc, 1).to(dev).double().eval()
    Z = torch.randn(5, 20, 64, generator=g).double().to(dev)
    has = torch.ones(5, 20, dtype=torch.bool, device=dev)
    Xd = torch.randn(5, 20, 10, generator=g).double().to(dev)
    ing = torch.ones(5, 20, dtype=torch.bool, device=dev)
    ing[0, :5] = False
    with torch.no_grad():
        err = (cd(Z, has, Xd, ing)[2:] - cd(Z[2:], has[2:], Xd[2:], ing[2:])).abs().max().item()
    print(f"  gru cross-day: batch isolation {err:.2e}  {'OK' if err < tol else 'FAIL'}")
    assert err < tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = device_auto(a.device)
    print(f"device {dev}, torch {torch.__version__}" + (f", {torch.cuda.get_device_name()}" if dev.type == "cuda" else ""))
    check_isolation(dev)
    check_gradcache(dev)
    check_v1_arch(dev)
    if a.bench:
        bench(dev)
    print("selfcheck passed")


if __name__ == "__main__":
    main()
