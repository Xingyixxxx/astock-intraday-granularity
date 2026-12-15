"""Day-major trainer for one (experiment, fold, seed).

Training scheme (same for every intraday granularity, so granularity is the only variable):
- one training "day" = all eligible stocks of one trading date t (the whole cross-section, ~4-5k stocks);
  loss = 1 - Pearson(score, y_cs) over that cross-section (rank-gauss target => close to a rank-IC loss);
  `dates_per_step` days are accumulated into one optimizer step.
- the intraday encoder runs once per stock-day; its output z(i, t) is written into a device-side cache
  [D, S, d]. The cross-day Transformer for (i, t) reads z(i, t-W+1 .. t-1) from the cache (no gradient)
  and z(i, t) from the current pass (with gradient). `train.hist_grad: true` (bars only) instead
  recomputes the whole window with gradient — exact backprop, ~W times the intraday cost; used as an ablation.
- dates are processed in chunks of `chunk_days` consecutive trading days, chunk order shuffled per epoch;
  before each chunk the W-1 preceding days are re-encoded without gradient, so history embeddings are at most
  one chunk stale.
- tick days that do not fit in one pass use exact gradient caching: forward without grad (chunked), backward
  of the cross-day loss to get dL/dz, then re-forward each chunk with grad and backpropagate dL/dz.

Outputs in the run directory: train.log, status.json, metrics.csv, ckpt_last.pt, ckpt_best.pt,
pred_val.csv, pred_test.csv, summary.json, DONE.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import socket
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from astock2 import metrics
from astock2.data import BarStore, DailyStore, DayLoader, TickStore
from astock2.models import Model, cosine_lambda

_STOP = {"flag": False}


def _on_term(signum, frame):  # AutoDL shutdown / kill: checkpoint at the next day boundary, then exit
    _STOP["flag"] = True


signal.signal(signal.SIGTERM, _on_term)


class Status:
    def __init__(self, run_dir: Path, base: dict, every: float = 20.0):
        self.path = run_dir / "status.json"
        self.logf = open(run_dir / "train.log", "a", buffering=1, encoding="utf-8")
        self.data = dict(base, pid=os.getpid(), host=socket.gethostname(), started_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.every, self.t_last = every, 0.0

    def update(self, force: bool = False, **kw):
        self.data.update(kw)
        now = time.time()
        if force or now - self.t_last >= self.every:
            self.data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.data["updated_ts"] = now
            if torch.cuda.is_available():
                self.data["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False))
            os.replace(tmp, self.path)
            self.t_last = now

    def log(self, msg: str):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")


def _fmt(sec: float) -> str:
    if not math.isfinite(sec):
        return "?"
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


class Trainer:
    def __init__(self, cfg: dict, fold: str, seed: int, run_dir: Path, daily: DailyStore, store,
                 init_state: dict | None = None, warm: bool = False, prev_train_end: str | None = None):
        self.cfg, self.fold, self.seed, self.run_dir = cfg, fold, seed, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.daily, self.store = daily, store
        self.dev = daily.device
        dc, tc, mc = cfg["data"], cfg["train"], cfg["model"]
        self.dc, self.tc = dc, tc
        self.W = dc["window"]
        self.targets = dc["targets"]
        self.weights = dc.get("target_weights") or [1.0] * len(self.targets)
        self.hz = [int(t.rsplit("_", 1)[1]) for t in self.targets]
        self.h0 = self.hz[0]
        self.eval_label = f"y_raw_{self.h0}"
        f = cfg["folds"][fold]
        D = daily
        self.tr0, self.tr1 = D.first_on_or_after(f["train"][0]), D.last_on_or_before(f["train"][1])
        self.v0, self.v1 = D.first_on_or_after(f["val"][0]), D.last_on_or_before(f["val"][1])
        self.te0, self.te1 = D.first_on_or_after(f["test"][0]), D.last_on_or_before(f["test"][1])
        if prev_train_end and warm and cfg["warm"].get("data", "all") == "new":
            self.tr0 = max(self.tr0, D.last_on_or_before(prev_train_end) + 1)
        maxh = max(self.hz)
        # training rows: eligible, every target valid, label window ends before the validation segment (purge)
        sl = slice(self.tr0, self.tr1 + 1)
        m = D.eligible[sl] & (D.end[maxh][sl] >= 0) & (D.end[maxh][sl] < self.v0)
        for t in self.targets:
            m &= torch.isfinite(D.y[t][sl])
        self.train_mask = torch.zeros(D.D, D.S, dtype=torch.bool, device=self.dev)
        self.train_mask[sl] = m
        cnt = m.sum(1).cpu().numpy()
        self.train_days = [self.tr0 + i for i in np.flatnonzero(cnt >= tc["min_stocks"])]
        # validation rows used for early stopping: label ends before the test segment
        self.val_days = list(range(self.v0, self.v1 + 1))
        self.test_days = list(range(self.te0, self.te1 + 1))
        if not self.train_days:
            raise RuntimeError(f"{fold}: no training days")

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.model = Model(cfg, D.F).to(self.dev)
        if init_state is not None:
            self.model.load_state_dict(init_state)
        self.intra = self.model.intra
        self.warm = warm
        lr = tc["lr"] * (cfg["warm"]["lr_mult"] if warm else 1.0)
        self.epochs = cfg["warm"]["epochs"] if warm else tc["epochs"]
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=tc["weight_decay"], betas=(0.9, 0.98))
        self.dps = tc["dates_per_step"]
        self.steps_per_epoch = math.ceil(len(self.train_days) / self.dps)
        warmup = 0 if warm else tc["warmup_steps"]
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, cosine_lambda(self.epochs * self.steps_per_epoch, warmup))
        self._use_amp = self.dev.type == "cuda" and tc["amp"] == "bf16"
        # train.ema > 0: exponential moving average of the weights, used for validation, checkpoints and predictions
        self.ema_decay = float(tc.get("ema") or 0.0)
        self.ema = [p.detach().clone() for p in self.model.parameters()] if self.ema_decay > 0 else None
        if self.intra is not None:
            cdt = torch.float16 if self.dev.type == "mps" else torch.bfloat16
            self.cache = torch.zeros(D.D, D.S, mc["d"], dtype=cdt, device=self.dev)
            self.ok = torch.zeros(D.D, D.S, dtype=torch.bool, device=self.dev)
        self.pos_buf = torch.full((D.S,), -1, dtype=torch.long, device=self.dev)
        self.is_tick = dc["intraday"] == "tick"
        self.L_tok = getattr(self.intra, "L_tok", 241)
        self.status = Status(self.run_dir, dict(exp=cfg["name"], mode=cfg.get("_mode", "cold"), fold=fold, seed=seed,
                                                intraday=dc["intraday"], targets=self.targets, state="init"))
        self.hist: list[dict] = []
        self.best, self.best_epoch, self.bad = -float("inf"), 0, 0
        self.epoch, self.chunk_k, self.step = 0, 0, 0
        self.stats = {"trades": 0, "stock_days": 0}

    def amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self._use_amp else contextlib.nullcontext()

    # ------------------------------------------------------------------------------------------- encoding

    def _sid(self, day):
        return day.seg_sid if self.is_tick else day.sid

    def _cost(self, day) -> int:
        return day.n if self.is_tick else int(day.sid.numel()) * self.L_tok

    def _ranges(self, day, budget: int):
        if self.is_tick:
            ss = day.seg_start.cpu().numpy()
            out, s0 = [], 0
            n_seg = len(ss) - 1
            while s0 < n_seg:
                s1 = int(np.searchsorted(ss, ss[s0] + budget, side="right")) - 1
                s1 = min(max(s1, s0 + 1), n_seg)
                out.append((s0, s1))
                s0 = s1
            return out
        n = int(day.sid.numel())
        per = max(1, budget // self.L_tok)
        return [(i, min(n, i + per)) for i in range(0, n, per)]

    def _enc(self, day, a: int, b: int):
        return self.intra(day, a, b) if self.is_tick else self.intra(day.X[a:b])

    def encode(self, day, grad: bool, budget: int):
        with torch.set_grad_enabled(grad), self.amp():
            zs = [self._enc(day, a, b) for a, b in self._ranges(day, budget)]
        if self.is_tick:
            self.stats["trades"] += day.n
        self.stats["stock_days"] += int(self._sid(day).numel())
        return torch.cat(zs).float()

    def write_cache(self, d: int, day, z):
        sid = self._sid(day)
        self.cache[d, sid] = z.detach().to(self.cache.dtype)
        self.ok[d, sid] = True

    # ------------------------------------------------------------------------------------------- windows

    def _days(self, d: int, n_days: int):
        days = torch.arange(d - n_days + 1, d + 1, device=self.dev)
        return days.clamp_min(0), days >= 0

    def window_daily(self, d: int, tsid):
        dc_, valid = self._days(d, self.W)
        Xd = self.daily.X[dc_[:, None], tsid[None, :]].permute(1, 0, 2)
        ing = (self.daily.in_grid[dc_[:, None], tsid[None, :]] & valid[:, None]).T
        return Xd, ing

    def window_z_cached(self, d: int, tsid, n_days: int):
        dc_, valid = self._days(d, n_days)
        Z = self.cache[dc_[:, None], tsid[None, :]].permute(1, 0, 2).float()
        has = (self.ok[dc_[:, None], tsid[None, :]] & valid[:, None]).T
        return Z, has

    def window_z_histgrad(self, d: int, tsid):
        """Recompute z for t-W+1..t-1 with gradient (bars only; bars must be in RAM)."""
        n = tsid.numel()
        Z = torch.zeros(n, self.W - 1, self.cfg["model"]["d"], device=self.dev)
        has = torch.zeros(n, self.W - 1, dtype=torch.bool, device=self.dev)
        Xs, where = [], []
        for k, w in enumerate(range(d - self.W + 1, d)):
            if w < 0:
                continue
            day = self.store.to_device(self.store.load_host(w), self.dev)
            if day is None:
                continue
            self.pos_buf[day.sid] = torch.arange(day.sid.numel(), device=self.dev)
            p = self.pos_buf[tsid]
            self.pos_buf[day.sid] = -1
            pres = torch.nonzero(p >= 0).squeeze(1)
            Xs.append(day.X[p[pres]])
            where.append((k, pres))
        if Xs:
            with self.amp():
                z = self.intra(torch.cat(Xs)).float()
            o = 0
            for k, pres in where:
                Z[pres, k] = z[o:o + pres.numel()]
                has[pres, k] = True
                o += pres.numel()
        return Z, has

    # ------------------------------------------------------------------------------------------- loss

    def loss(self, score, Y):
        tot = 0.0
        for j, w in enumerate(self.weights):
            ok = torch.isfinite(Y[:, j])
            s, y = score[ok, j], Y[ok, j]
            if self.tc["loss"] in ("ic", "ic_list", "ic_port", "ic_top"):
                yr = y
                s, y = s - s.mean(), y - y.mean()
                l_ = 1 - (s * y).sum() / ((s.square().sum() * y.square().sum()).sqrt() + 1e-8)
                if self.tc["loss"] == "ic_top":  # + IC inside the model's own top-q names (selection detached)
                    k = max(int(s.numel() * float(self.tc.get("top_frac", 0.2))), 10)
                    ix = torch.topk(s.detach(), k).indices
                    st, yt = s[ix] - s[ix].mean(), yr[ix] - yr[ix].mean()
                    l_ = l_ + float(self.tc.get("top_weight", 1.0)) * (
                        1 - (st * yt).sum() / ((st.square().sum() * yt.square().sum()).sqrt() + 1e-8))
                if self.tc["loss"] == "ic_port":  # + soft top-k long portfolio: maximise softmax(beta*z)-weighted y
                    b = float(self.tc.get("port_beta", 2.0))  # beta 2 on z-scored s -> ~1.8% effective names
                    p = torch.softmax(b * s / (s.std() + 1e-8), 0)
                    l_ = l_ - float(self.tc.get("port_weight", 1.0)) * (p * yr).sum()
                if self.tc["loss"] == "ic_list":  # + listwise KL to softmax(beta*y): weight on ranking the top names
                    b = float(self.tc.get("list_beta", 2.0))
                    q = torch.softmax(b * yr, 0)
                    logp = torch.log_softmax(b * s / (s.std() + 1e-8), 0)
                    l_ = l_ + float(self.tc.get("list_weight", 1.0)) * (q * (torch.log(q + 1e-12) - logp)).sum()
            elif self.tc["loss"] == "mse":
                l_ = (s - y).square().mean()
            else:
                raise ValueError(self.tc["loss"])
            tot = tot + w * l_
        return tot / sum(self.weights)

    # ------------------------------------------------------------------------------------------- steps

    def encode_hist(self, d: int, day) -> None:
        if day is None or self.intra is None:
            return
        with torch.no_grad():
            z = self.encode(day, False, self.tc["infer_chunk"])
        self.write_cache(d, day, z)

    def train_day(self, d: int, day, scale: float) -> float | None:
        tsid = torch.nonzero(self.train_mask[d]).squeeze(1)
        Y = torch.stack([self.daily.y[t][d, tsid] for t in self.targets], -1)
        Z = has = None
        gc = False
        if self.intra is not None:
            n = tsid.numel()
            z_cur = torch.zeros(n, self.cfg["model"]["d"], device=self.dev)
            has_cur = torch.zeros(n, dtype=torch.bool, device=self.dev)
            if day is not None:
                gc = self._cost(day) > self.tc["grad_chunk"]
                if gc:
                    with torch.no_grad():
                        z_all = self.encode(day, False, self.tc["infer_chunk"])
                    z_src = z_all.requires_grad_(True)
                else:
                    z_src = self.encode(day, True, 1 << 62)
                self.write_cache(d, day, z_src)
                sid = self._sid(day)
                self.pos_buf[sid] = torch.arange(sid.numel(), device=self.dev)
                p = self.pos_buf[tsid]
                self.pos_buf[sid] = -1
                has_cur = p >= 0
                z_cur = z_src[p.clamp_min(0)]
            if self.tc["hist_grad"]:
                Zh, hh = self.window_z_histgrad(d, tsid)
            else:
                Zh, hh = self.window_z_cached(d - 1, tsid, self.W - 1)
            Z = torch.cat([Zh, z_cur.unsqueeze(1)], 1)
            has = torch.cat([hh, has_cur.unsqueeze(1)], 1)
        Xd, ing = self.window_daily(d, tsid)
        with self.amp():
            score = self.model.cross(Z, has, Xd, ing)
        loss = self.loss(score, Y)
        total = loss
        aux = getattr(self.model.cross, "aux", None)
        if aux and self.model.cross.aux_weight > 0:  # late fusion: each tower must also rank on its own
            total = loss + self.model.cross.aux_weight * sum(self.loss(a, Y) for a in aux)
        (total * scale).backward()
        if gc:
            g = z_src.grad
            sid = self._sid(day)
            with self.amp():
                for a, b in self._ranges(day, self.tc["grad_chunk"]):
                    gg = g[a:b]
                    if not torch.any(gg != 0):
                        continue
                    self._enc(day, a, b).float().backward(gg)
        return float(loss.detach())

    def opt_step(self):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc["grad_clip"])
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        if self.ema is not None:
            d = min(self.ema_decay, (1 + self.step) / (10 + self.step))
            with torch.no_grad():
                for e, p in zip(self.ema, self.model.parameters()):
                    e.lerp_(p.detach(), 1 - d)

    @contextlib.contextmanager
    def ema_weights(self):
        """Temporarily load the EMA weights (no-op without EMA)."""
        if self.ema is None:
            yield
            return
        backup = [p.detach().clone() for p in self.model.parameters()]
        with torch.no_grad():
            for p, e in zip(self.model.parameters(), self.ema):
                p.copy_(e)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.model.parameters(), backup):
                    p.copy_(b)

    # ------------------------------------------------------------------------------------------- predict

    @torch.no_grad()
    def predict(self, days: list[int], phase: str):
        """Chronological pass (fresh history) -> list of (d, tsid, scores[n, n_targets])."""
        self.model.eval()
        days = [d for d in days if d >= 0]
        if not days:
            return []
        lo = max(0, min(days) - self.W + 1)
        seq = list(range(lo, max(days) + 1))
        want = set(days)
        outs = []
        it = DayLoader(self.store, seq, self.tc["prefetch"], self.tc.get("load_workers", 1)) if self.intra is not None else ((d, None) for d in seq)
        t0 = time.time()
        for k, (d, host) in enumerate(it):
            if self.intra is not None:
                self.encode_hist(d, self.store.to_device(host, self.dev))
            if d in want:
                tsid = torch.nonzero(self.daily.eligible[d]).squeeze(1)
                if tsid.numel() == 0:
                    continue
                Z, has = self.window_z_cached(d, tsid, self.W) if self.intra is not None else (None, None)
                Xd, ing = self.window_daily(d, tsid)
                with self.amp():
                    s = self.model.cross(Z, has, Xd, ing)
                outs.append((d, tsid, s.float()))
            self.status.update(phase=phase, phase_progress=round((k + 1) / len(seq), 4))
        self.status.log(f"  {phase}: {len(days)} days in {time.time() - t0:.0f}s")
        self.model.train()
        return outs

    def evaluate(self, outs, last_valid: int | None) -> dict:
        y = self.daily.y[self.eval_label]
        end = self.daily.end[self.h0]
        ics, rics, tops = [], [], []
        for d, tsid, s in outs:
            yy = y[d, tsid].clone()
            if last_valid is not None:  # purge: labels must end before `last_valid` (start of next segment)
                e = end[d, tsid]
                yy[(e < 0) | (e >= last_valid)] = float("nan")
            ic, ric = metrics.day_ic(s[:, 0], yy)
            ics.append(ic)
            rics.append(ric)
            tops.append(metrics.top_spread(s[:, 0], yy))
        return metrics.summarize(ics, rics, tops)

    def write_preds(self, outs, path: Path) -> None:
        if not outs:
            return
        dates = np.array(self.daily.dates)
        codes = np.array(self.daily.codes)
        dd = np.concatenate([np.full(t.numel(), d) for d, t, _ in outs])
        ss = torch.cat([t for _, t, _ in outs]).cpu().numpy()
        sc = torch.cat([s for _, _, s in outs]).cpu().numpy()
        cols = {"date": dates[dd], "code": codes[ss]}
        for j, t in enumerate(self.targets):
            cols["score_" + t.replace("y_cs_", "")] = sc[:, j].astype(np.float32)
        lab = [f"y_{k}_{h}" for h in sorted({int(x.rsplit('_', 1)[1]) for x in self.daily.y}) for k in ("raw", "cs")]
        for k in lab:
            cols[k] = self.daily.y[k][torch.from_numpy(dd).to(self.dev), torch.from_numpy(ss).to(self.dev)].cpu().numpy()
        pl.DataFrame(cols).write_csv(path, float_precision=6)

    # ------------------------------------------------------------------------------------------- checkpoint

    def save(self, name: str = "ckpt_last.pt") -> None:
        ck = dict(model=self.model.state_dict(), opt=self.opt.state_dict(), sched=self.sched.state_dict(),
                  epoch=self.epoch, chunk_k=self.chunk_k, step=self.step, best=self.best, best_epoch=self.best_epoch,
                  bad=self.bad, hist=self.hist, torch_rng=torch.get_rng_state(), stats=self.stats, ema=self.ema,
                  cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        tmp = self.run_dir / (name + ".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, self.run_dir / name)

    def try_resume(self) -> bool:
        p = self.run_dir / "ckpt_last.pt"
        if not p.exists():
            return False
        ck = torch.load(p, map_location=self.dev, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.epoch, self.chunk_k, self.step = ck["epoch"], ck["chunk_k"], ck["step"]
        self.best, self.best_epoch, self.bad, self.hist = ck["best"], ck["best_epoch"], ck["bad"], ck["hist"]
        self.stats = ck.get("stats", self.stats)
        if self.ema is not None and ck.get("ema") is not None:
            self.ema = [t.to(self.dev) for t in ck["ema"]]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        self.status.log(f"resumed from {p.name}: epoch {self.epoch + 1}, chunk {self.chunk_k}, best {self.best:.4f}")
        return True

    # ------------------------------------------------------------------------------------------- main loop

    def _events(self, ep: int):
        rng = np.random.default_rng(self.seed * 1000 + ep)
        cal = list(range(self.train_days[0], self.train_days[-1] + 1))
        tset = set(self.train_days)
        C = self.tc["chunk_days"]
        chunks = [cal[i:i + C] for i in range(0, len(cal), C)]
        order = rng.permutation(len(chunks))
        ev = []
        for ci in order:
            ch = chunks[ci]
            e = [] if self.intra is None else [("h", d) for d in range(max(0, ch[0] - self.W + 1), ch[0])]
            e += [("t" if d in tset else "h", d) for d in ch if (d in tset or self.intra is not None)]
            ev.append(e)
        return ev

    def fit(self) -> None:
        self.try_resume()
        st = self.status
        npar = self.model.n_params()
        st.log(f"== {self.cfg['name']} {self.fold} seed {self.seed} warm={self.warm} | train {self.daily.dates[self.train_days[0]]}.."
               f"{self.daily.dates[self.train_days[-1]]} ({len(self.train_days)} days) | val {self.daily.dates[self.v0]}..{self.daily.dates[self.v1]}"
               f" | test {self.daily.dates[self.te0]}..{self.daily.dates[self.te1]} | params {npar} | device {self.dev}")
        mpath = self.run_dir / "metrics.csv"
        t_run = time.time()
        epoch_secs = []
        while self.epoch < self.epochs:
            ep = self.epoch
            chunks = self._events(ep)
            n_train_total = sum(1 for ch in chunks for k, _ in ch if k == "t")
            n_train_done = sum(1 for ch in chunks[:self.chunk_k] for k, _ in ch if k == "t")
            seq = [x for ch in chunks[self.chunk_k:] for x in ch]
            bounds = np.cumsum([len(ch) for ch in chunks[self.chunk_k:]])
            loader = DayLoader(self.store, [d for _, d in seq], self.tc["prefetch"], self.tc.get("load_workers", 1)) if self.intra is not None else None
            it = iter(loader) if loader is not None else ((d, None) for _, d in seq)
            t_ep, t_ck, t_log = time.time(), time.time(), 0.0
            losses, acc = [], 0
            bi = 0
            st.update(force=True, state="running", phase="train", epoch=ep + 1, max_epochs=self.epochs,
                      train_days_epoch=n_train_total)
            for j, ((kind, d), (d2, host)) in enumerate(zip(seq, it)):
                assert d == d2
                day = self.store.to_device(host, self.dev) if self.intra is not None else None
                if kind == "h":
                    self.encode_hist(d, day)
                else:
                    lv = self.train_day(d, day, 1.0 / self.dps)
                    acc += 1
                    n_train_done += 1
                    if lv is not None:
                        losses.append(lv)
                    if acc == self.dps:
                        self.opt_step()
                        acc = 0
                if j + 1 == bounds[bi]:  # chunk boundary
                    self.chunk_k += 1
                    bi += 1
                    if time.time() - t_ck > 60 * self.tc["ckpt_minutes"]:
                        self.save()
                        t_ck = time.time()
                now = time.time()
                el = now - t_ep
                frac = n_train_done / max(n_train_total, 1)
                rate = (j + 1) / max(el, 1e-6)
                eta_ep = (len(seq) - j - 1) / rate
                ep_est = el / max(frac, 1e-6) if not epoch_secs else float(np.mean(epoch_secs))
                st.update(phase="train", epoch_progress=round(frac, 4), days_per_sec=round(rate, 3),
                          trades_per_sec=round(self.stats["trades"] / max(now - t_run, 1e-6)),
                          eta_epoch=_fmt(eta_ep), eta_run_max=_fmt(eta_ep + ep_est * (self.epochs - ep - 1)),
                          train_loss=round(float(np.mean(losses[-200:])), 5) if losses else None,
                          lr=self.sched.get_last_lr()[0], step=self.step)
                if now - t_log > self.tc["log_seconds"]:
                    t_log = now
                    st.log(f"[{self.fold} s{self.seed} ep{ep + 1}/{self.epochs} {100 * frac:5.1f}%] step {self.step} "
                           f"loss {np.mean(losses[-200:]) if losses else float('nan'):.4f} | {rate:.2f} days/s | "
                           f"eta epoch {_fmt(eta_ep)} | best val {self.best:.4f}@{self.best_epoch}")
                if _STOP["flag"]:
                    self.chunk_k = bi  # restart the unfinished chunk on resume
                    self.save()
                    st.update(force=True, state="stopped")
                    st.log("SIGTERM: checkpoint saved, exiting")
                    raise SystemExit(143)
            if acc:
                self.opt_step()
            if loader is not None:
                loader.close()
            ep_sec = time.time() - t_ep
            epoch_secs.append(ep_sec)
            with self.ema_weights():
                outs = self.predict(self.val_days, "val")
                vm = self.evaluate(outs, self.te0)
                if math.isfinite(vm["rank_ic"]) and vm["rank_ic"] > self.best:
                    torch.save(self.model.state_dict(), self.run_dir / "ckpt_best.pt")
            rec = dict(epoch=ep + 1, train_loss=float(np.mean(losses)) if losses else float("nan"),
                       val_rank_ic=vm["rank_ic"], val_ic=vm["ic"], val_rank_icir=vm["rank_icir"],
                       val_top_spread=vm.get("top_decile_minus_mean"), epoch_sec=round(ep_sec, 1), lr=self.sched.get_last_lr()[0])
            self.hist.append(rec)
            pl.DataFrame(self.hist).write_csv(mpath)
            improved = math.isfinite(vm["rank_ic"]) and vm["rank_ic"] > self.best
            if improved:
                self.best, self.best_epoch, self.bad = vm["rank_ic"], ep + 1, 0
            else:
                self.bad += 1
            st.log(f"epoch {ep + 1}: loss {rec['train_loss']:.4f} | val rankIC {vm['rank_ic']:.4f} IC {vm['ic']:.4f} "
                   f"ICIR {vm['rank_icir']:.3f} | {_fmt(ep_sec)}{'  *best*' if improved else ''}")
            self.epoch, self.chunk_k = ep + 1, 0
            st.update(force=True, val_rank_ic=vm["rank_ic"], best_val_rank_ic=self.best, best_epoch=self.best_epoch)
            self.save()
            stop = self.bad >= self.tc["patience"] and self.epoch >= self.tc["min_epochs"]
            if stop:
                st.log(f"early stop after epoch {self.epoch} (best {self.best_epoch})")
                break
        self.finish()

    def finish(self) -> None:
        st = self.status
        bp = self.run_dir / "ckpt_best.pt"
        if bp.exists():
            self.model.load_state_dict(torch.load(bp, map_location=self.dev, weights_only=True))
        st.update(force=True, state="predicting")
        val = self.predict(self.val_days, "pred_val")
        test = self.predict(self.test_days, "pred_test")
        self.write_preds(val, self.run_dir / "pred_val.csv")
        self.write_preds(test, self.run_dir / "pred_test.csv")
        summ = dict(exp=self.cfg["name"], mode=self.cfg.get("_mode", "cold"), fold=self.fold, seed=self.seed,
                    best_epoch=self.best_epoch, epochs_run=len(self.hist),
                    val=self.evaluate(val, self.te0), test=self.evaluate(test, None),
                    params=self.model.n_params(), stats=self.stats,
                    train_seconds=sum(h["epoch_sec"] for h in self.hist))
        (self.run_dir / "summary.json").write_text(json.dumps(summ, indent=1))
        (self.run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        st.update(force=True, state="done", phase="done", test_rank_ic=summ["test"]["rank_ic"])
        st.log(f"done: val rankIC {summ['val']['rank_ic']:.4f} | test rankIC {summ['test']['rank_ic']:.4f} "
               f"(ICIR {summ['test']['rank_icir']:.3f}, {summ['test']['days']} days)")


def make_store(cfg: dict, daily: DailyStore):
    kind = cfg["data"]["intraday"]
    p = cfg["paths"]
    if kind == "none":
        return None
    if kind in ("bar5", "bar1"):
        return BarStore(p["data_root"], "5m" if kind == "bar5" else "1m", daily.dates, cfg["data"]["bars_in_ram"],
                        cfg["data"]["io_threads"], cfg["data"].get("bar_cache"))
    if kind == "tick":
        return TickStore(p["tick_root"], daily.dates, daily.S)
    raise ValueError(kind)
