"""Models: intraday encoders (bars / ticks) -> day embedding z; cross-day Transformer over a W-day window -> scores.

Intraday inputs (one day of one stock):
    bar5      49 tokens  (1 auction bar + 48 five-minute bars)
    bar1/tok  241 tokens (1 auction bar + 240 one-minute bars)
    bar1/patch 49 tokens (auction bar + 48 patches of 5 one-minute bars, 35 values -> linear)
    tick      every trade -> trade MLP -> causal conv (or block-local attention) along the trade stream
              -> attention pooling per minute -> 241 minute tokens
All variants then share the same intraday Transformer (causal, last token -> z).
Day token = Linear([z, has_z, daily features, in_grid]); cross-day Transformer over the window; head on
[last position, mean of valid positions] -> one score per target.

The intraday encoders have no dropout, so a re-forward (gradient caching) reproduces the first pass exactly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_MIN = 241


class Block(nn.Module):
    """Pre-LN Transformer block on scaled_dot_product_attention (flash / mem-efficient kernels on CUDA)."""

    def __init__(self, d: int, heads: int, ff_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d))
        self.drop = dropout

    def forward(self, x, attn_mask=None, is_causal=False):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal and attn_mask is None,
                                           dropout_p=self.drop if self.training else 0.0)
        a = self.proj(a.transpose(1, 2).reshape(B, L, d))
        x = x + F.dropout(a, self.drop, self.training)
        return x + F.dropout(self.ff(self.ln2(x)), self.drop, self.training)


class IntraTransformer(nn.Module):
    def __init__(self, L: int, d: int, layers: int, heads: int, causal: bool, pool: str):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln_in, self.ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.causal, self.pool = causal, pool
        if pool == "attn":
            self.pool_w = nn.Linear(d, 1)

    def forward(self, tok):  # [N, L, d] -> [N, d]
        x = self.ln_in(tok) + self.pos
        for b in self.blocks:
            x = b(x, is_causal=self.causal)
        x = self.ln(x)
        if self.pool == "last":
            return x[:, -1]
        if self.pool == "mean":
            return x.mean(1)
        w = torch.softmax(self.pool_w(x).squeeze(-1).float(), dim=1).to(x.dtype)
        return (w.unsqueeze(-1) * x).sum(1)


def _intra(cfg: dict, L: int, d: int) -> IntraTransformer:
    return IntraTransformer(L, d, cfg["layers"], cfg["heads"], cfg["causal"], cfg["pool"])


class IntraConv(nn.Module):
    """v1 intraday conv encoders (model.intra.arch), re-implemented on the v2 bars [N, L, 7] (channel 6 = bar mask):
    cnn: 3 conv layers, kernel 3, dilation 1/2/4, same padding, GELU, width 32; masked mean + max pooling (v1 H-C*)
    tcn: 4 residual blocks, dilation 1/2/4/8, two causal convs (kernel 3) each, width 32; output at the last valid
         bar (v1 H-T*). Both project to d. No dropout (gradient caching re-forwards the encoder)."""

    def __init__(self, arch: str, d: int, h: int = 32):
        super().__init__()
        self.arch = arch
        if arch == "cnn":
            self.convs = nn.ModuleList([nn.Conv1d(7 if i == 0 else h, h, 3, padding=dl, dilation=dl)
                                        for i, dl in enumerate((1, 2, 4))])
            self.out = nn.Linear(2 * h, d)
        elif arch == "tcn":
            self.blocks = nn.ModuleList()
            for i, dl in enumerate((1, 2, 4, 8)):
                cin = 7 if i == 0 else h
                self.blocks.append(nn.ModuleList([nn.Conv1d(cin, h, 3, dilation=dl), nn.Conv1d(h, h, 3, dilation=dl),
                                                  nn.Conv1d(cin, h, 1) if cin != h else nn.Identity()]))
            self.out = nn.Linear(h, d)
        else:
            raise ValueError(arch)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):  # prepped bars [N, L, 7] -> [N, d]
        m = x[..., 6] > 0.5
        h = x.transpose(1, 2)
        if self.arch == "cnn":
            for c in self.convs:
                h = F.gelu(c(h))
            h = h.transpose(1, 2)
            mf = m.unsqueeze(-1).to(h.dtype)
            mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
            mx = h.masked_fill(~m.unsqueeze(-1), -1e4).amax(1)
            mx = torch.where(m.any(1, keepdim=True), mx, torch.zeros_like(mx))
            return self.ln(self.out(torch.cat([mean, mx], -1)))
        for c1, c2, res in self.blocks:
            pad = (2 * c1.dilation[0], 0)  # left padding only: causal
            y = F.gelu(c1(F.pad(h, pad)))
            y = F.gelu(c2(F.pad(y, pad)))
            h = F.gelu(y + res(h))
        h = h.transpose(1, 2)
        L = h.shape[1]
        last = (m.float() * torch.arange(1, L + 1, device=h.device)).argmax(1)  # last valid bar (0 if none)
        return self.ln(self.out(h[torch.arange(h.shape[0], device=h.device), last]))


class BarEncoder(nn.Module):
    """X float16 [N, L_in, 7] (ret, hi, lo, oc, vshare, vrel, mask; returns in %) -> z [N, d]."""

    def __init__(self, res: str, kind: str, d: int, intra_cfg: dict, ret_scale: float | None = None):
        super().__init__()
        self.L_in = 241 if res == "1m" else 49
        self.patch = kind == "patch"
        if self.patch and res != "1m":
            raise ValueError("patch tokens are defined for 1m bars only")
        self.ret_scale = ret_scale or (0.2 if res == "1m" else 0.5)
        self.conv = None
        if intra_cfg.get("arch", "transformer") != "transformer":
            if self.patch:
                raise ValueError("conv intraday encoders take the raw bar sequence (kind: tok)")
            self.conv = IntraConv(intra_cfg["arch"], d)
        elif self.patch:
            self.emb0, self.embp = nn.Linear(7, d), nn.Linear(35, d)
            self.L_tok = 49
        else:
            self.emb = nn.Linear(7, d)
            self.L_tok = self.L_in
        if self.conv is None:
            self.tf = _intra(intra_cfg, self.L_tok, d)

    def prep(self, X):
        x = X.float() if X.dtype in (torch.float16, torch.bfloat16) else X  # float64 only in selfcheck
        return torch.cat([torch.asinh(x[..., :4] / self.ret_scale), x[..., 4:5] * self.L_in, x[..., 5:7]], -1)

    def forward(self, X):
        x = self.prep(X)
        if self.conv is not None:
            return self.conv(x)
        if self.patch:
            N = x.shape[0]
            tok = torch.cat([self.emb0(x[:, :1]), self.embp(x[:, 1:].reshape(N, 48, 35))], 1)
        else:
            tok = self.emb(x)
        return self.tf(tok)


TICK_FEATURES = ["dt", "dp", "prel", "lamt", "buy", "sell", "auction", "aggr_first", "pass_first", "aggr", "pass"]
ORDER_FEATURES = ["aggr_first", "pass_first", "aggr", "pass"]


class TickEncoder(nn.Module):
    """All trades of a set of stock-days (flat packed, sorted by stock then time) -> z per stock-day."""

    def __init__(self, d: int, intra_cfg: dict, tcfg: dict):
        super().__init__()
        dt = tcfg["d_trade"]
        self.dt = dt
        self.inp = nn.Sequential(nn.Linear(len(TICK_FEATURES), dt), nn.GELU(), nn.Linear(dt, dt))
        mask = torch.ones(len(TICK_FEATURES))
        for f in tcfg.get("drop_features", []) or []:
            names = ORDER_FEATURES if f == "order" else [f]
            for n in names:
                mask[TICK_FEATURES.index(n)] = 0.0
        self.register_buffer("feat_mask", mask, persistent=False)
        self.mixer = tcfg["mixer"]
        self.kernel = tcfg["kernel"]
        self.dils = list(tcfg["dilations"])
        if self.mixer == "conv":
            self.conv_ln = nn.ModuleList([nn.LayerNorm(dt) for _ in self.dils])
            self.conv = nn.ModuleList([nn.Linear(dt * self.kernel, dt) for _ in self.dils])
        else:
            self.win = tcfg["attn_window"]
            self.attn = nn.ModuleList([Block(dt, 2) for _ in self.dils])
        self.pool_s, self.pool_v = nn.Linear(dt, 1), nn.Linear(dt, dt)
        self.min_proj = nn.Linear(dt + 1, d)
        self.empty = nn.Parameter(torch.zeros(d))
        self.tf = _intra(intra_cfg, N_MIN, d)

    def features(self, c: dict, a: int, b: int, seg_local, ref):
        sl = slice(a, b)
        side = c["side"][sl].long()
        s2 = side & 3
        auction = (s2 == 3).float()
        r = ref[seg_local]  # [n, 3]
        lamt = c["lamt"][sl].float() / 13 + 2
        aggr = (c["aggr"][sl].float() / 13 + 2 - r[:, 1]) * (1 - auction)
        pas = (c["pas"][sl].float() / 13 + 2 - r[:, 2]) * (1 - auction)
        dp = c["dp"][sl].float()
        f = torch.stack([
            c["dt"][sl].float() / 16 / 8,
            torch.sign(dp) * torch.log1p(dp.abs()),
            torch.asinh(c["prel"][sl].float() / 100),
            lamt - r[:, 0],
            (s2 == 1).float(), (s2 == 2).float(), auction,
            ((side >> 2) & 1).float(), ((side >> 3) & 1).float(),
            aggr / 2, pas / 2,
        ], -1)
        return torch.nan_to_num(f, 0.0, 0.0, 0.0) * self.feat_mask

    @staticmethod
    def _shift(h, s, pos):
        if s == 0:
            return h
        hs = torch.cat([h.new_zeros(min(s, h.shape[0]), h.shape[1]), h[:-s]], 0)[: h.shape[0]]
        return hs * (pos >= s).unsqueeze(-1).to(hs.dtype)

    def forward(self, day, s0: int, s1: int):
        """Encode segments [s0, s1) of a TickDay -> z [s1 - s0, d]."""
        ss = day.seg_start
        a, b = int(ss[s0]), int(ss[s1])
        n_seg = s1 - s0
        counts = ss[s0 + 1:s1 + 1] - ss[s0:s1]
        seg_local = torch.repeat_interleave(torch.arange(n_seg, device=ss.device), counts)
        pos = torch.arange(b - a, device=ss.device) - (ss[s0:s1] - a)[seg_local]
        h = self.inp(self.features(day.cols, a, b, seg_local, day.ref[s0:s1]))
        if self.mixer == "conv":
            for ln, lin, dil in zip(self.conv_ln, self.conv, self.dils):
                x = ln(h)
                h = h + F.gelu(lin(torch.cat([self._shift(x, k * dil, pos) for k in range(self.kernel)], -1)))
        else:
            # blocks of W trades aligned inside each stock-day (independent of how the day is chunked)
            W = self.win
            padc = (counts + W - 1) // W * W
            off = torch.cumsum(padc, 0) - padc
            idx = off[seg_local] + pos
            n_pad = int(padc.sum())
            hp = h.new_zeros(n_pad, self.dt)
            hp[idx] = h
            vp = torch.zeros(n_pad, dtype=torch.bool, device=h.device)
            vp[idx] = True
            hp, vp = hp.view(-1, W, self.dt), vp.view(-1, W)
            causal = torch.ones(W, W, dtype=torch.bool, device=h.device).tril()
            m = (causal & vp[:, None, :]) | torch.eye(W, dtype=torch.bool, device=h.device)
            for blk in self.attn:
                hp = blk(hp, attn_mask=m.unsqueeze(1))
            h = hp.reshape(-1, self.dt)[idx]
        G = n_seg * N_MIN
        g = seg_local * N_MIN + day.cols["slot"][a:b].long()
        sc = self.pool_s(h).squeeze(-1).float()
        gmax = torch.full((G,), -1e30, device=h.device).scatter_reduce(0, g, sc, "amax", include_self=True)
        e = torch.exp(sc - gmax[g])
        den = torch.zeros(G, device=h.device).index_add(0, g, e)
        num = torch.zeros(G, self.dt, device=h.device).index_add(0, g, self.pool_v(h).float() * e.unsqueeze(-1))
        cnt = torch.zeros(G, device=h.device).index_add(0, g, torch.ones_like(e))
        m = num / den.clamp_min(1e-20).unsqueeze(-1)
        tok = self.min_proj(torch.cat([m, torch.log1p(cnt).unsqueeze(-1) / 5], -1).to(h.dtype))
        tok = torch.where((cnt > 0).unsqueeze(-1), tok, self.empty.to(tok.dtype))
        return self.tf(tok.view(n_seg, N_MIN, -1))


class CrossDay(nn.Module):
    def __init__(self, d_z: int, n_feat: int, d: int, W: int, cfg: dict, n_out: int):
        super().__init__()
        self.d_z = d_z
        self.use_daily = n_feat > 0
        d_in = n_feat + 1 + (d_z + 1 if d_z else 0)
        self.inp = nn.Linear(d_in, d)
        # cross.arch: transformer (v2) | gru (v1: one GRU layer over the window, hidden d; run in fp32)
        self.arch = cfg.get("arch", "transformer")
        if self.arch == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        else:
            self.pos = nn.Parameter(torch.randn(W, d) * 0.02)
            self.blocks = nn.ModuleList([Block(d, cfg["heads"], dropout=cfg["dropout"]) for _ in range(cfg["layers"])])
        self.ln = nn.LayerNorm(d)
        self.causal = cfg["causal"]
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(d, n_out))
        # wide & deep: a linear term on today's daily features added to the score (cross.linear_skip)
        self.skip = nn.Linear(n_feat, n_out) if cfg.get("linear_skip") and n_feat else None
        if d_z:
            self.missing = nn.Parameter(torch.zeros(d_z))

    def forward(self, Z, has_z, Xd, in_grid):
        """Z [n, W, d_z] | None, has_z [n, W] bool, Xd [n, W, F], in_grid [n, W] bool -> [n, n_out]."""
        n, W = in_grid.shape
        parts = []
        if self.d_z:
            Z = torch.where(has_z.unsqueeze(-1), Z.to(self.missing.dtype), self.missing)
            parts += [Z, has_z.float().unsqueeze(-1)]
        if self.use_daily:
            parts.append(Xd.float())
        parts.append(in_grid.float().unsqueeze(-1))
        valid = in_grid.clone()
        valid[:, -1] = True
        if self.arch == "gru":  # every window row goes through the recursion; in_grid is one of its inputs (v1)
            x = self.inp(torch.cat(parts, -1))
            with torch.autocast(device_type=x.device.type, enabled=False):
                x, _ = self.gru(x.to(self.inp.weight.dtype))
        else:
            x = self.inp(torch.cat(parts, -1)) + self.pos[-W:]
            m = valid[:, None, None, :].expand(n, 1, W, W)
            if self.causal:
                m = m & torch.ones(W, W, dtype=torch.bool, device=x.device).tril()
            m = m | torch.eye(W, dtype=torch.bool, device=x.device)
            for b in self.blocks:
                x = b(x, attn_mask=m)
        x = self.ln(x)
        vf = valid.unsqueeze(-1).to(x.dtype)
        mean = (x * vf).sum(1) / vf.sum(1)
        # head in fp32: a bf16 output has ~3 significant digits, so ~70% of a day's scores would be tied
        h = torch.cat([x[:, -1], mean], -1).to(self.head[0].weight.dtype)
        with torch.autocast(device_type=h.device.type, enabled=False):
            out = self.head(h)
            if self.skip is not None:
                out = out + self.skip(Xd[:, -1].to(h.dtype))
            return out


class DualCross(nn.Module):
    """Late fusion: a daily-feature tower and an intraday tower (z only), score = sum of the two. The trainer adds
    `aux_weight` x the loss of each tower alone (self.aux), so the intraday tower must carry a signal of its own."""

    def __init__(self, d_z: int, n_feat: int, d: int, W: int, cfg: dict, n_out: int):
        super().__init__()
        self.d_z = d_z
        self.daily = CrossDay(0, n_feat, d, W, cfg, n_out)
        self.intra = CrossDay(d_z, 0, d, W, cfg, n_out)
        self.aux_weight = float(cfg.get("aux_weight", 0.5))
        self.aux: list[torch.Tensor] = []

    def forward(self, Z, has_z, Xd, in_grid):
        sd = self.daily(None, None, Xd, in_grid)
        si = self.intra(Z, has_z, Xd, in_grid)
        self.aux = [sd, si]
        return sd + si


class Model(nn.Module):
    def __init__(self, cfg: dict, n_feat: int):
        super().__init__()
        mc, dc = cfg["model"], cfg["data"]
        d = mc["d"]
        kind = dc["intraday"]
        self.kind = kind
        if kind == "none":
            self.intra = None
        elif kind in ("bar5", "bar1"):
            self.intra = BarEncoder("5m" if kind == "bar5" else "1m", mc["intra"]["kind"], d, mc["intra"],
                                    mc["intra"].get("ret_scale"))
        elif kind == "tick":
            self.intra = TickEncoder(d, mc["intra"], mc["tick"])
        else:
            raise ValueError(kind)
        cc = mc["cross"]
        n_out = len(dc["targets"])
        d_z = d if self.intra is not None else 0
        if cc.get("fusion", "early") == "dual" and d_z:
            self.cross = DualCross(d_z, n_feat, d, dc["window"], cc, n_out)
        else:
            self.cross = CrossDay(d_z, n_feat if cc.get("use_daily", True) else 0, d, dc["window"], cc, n_out)

    def n_params(self) -> dict:
        f = lambda m: sum(p.numel() for p in m.parameters()) if m is not None else 0  # noqa: E731
        return {"intra": f(self.intra), "cross": f(self.cross)}


def cosine_lambda(total: int, warmup: int, floor: float = 0.05):
    def f(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        p = min(1.0, (step - warmup) / max(total - warmup, 1))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return f
