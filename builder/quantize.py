"""Quantiser of the "band" format: one layer in, one packed layer out.

Steps: rotate the inputs; input statistics per expert, shrunk to the layer's; sort the neurons by
importance; choose a rate for every band so that the summed damage is smallest for the bit budget;
code gate and up block by block with error feedback; re-fit down to what gate and up became; code down.

The trellis coder itself is ExLlamaV3's (encoder/), as are the codebook and the bit packing.
"""
import ctypes
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from band_moe import format as fmt      # noqa: E402

DEV = "cuda"
RATES = [0, 1, 1.5, 2, 2.5, 3, 4, 5]
SHRINK, DAMP, MAX_TOKENS = 4096, .01, 8192      # input statistics
SHRINK_DOWN, DAMP_DOWN, REFIT_DOWN = 64, .01, .1    # the same for down, and how freely down may move


# ---- trellis coder ---------------------------------------------------------------------------------------------

_lib, _scratch, _gains = None, None, None


def encode(x, k2):
    """x [n,256] float32 -> codebook values, 16-bit windows (int16)."""
    global _lib, _scratch
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(HERE, "encoder", "libencoder.so"))
        _lib.band_encode.restype = ctypes.c_long
        _lib.band_encode.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_long]
    x = x.contiguous()
    need = _lib.band_encode(None, None, None, 0, k2, None, 0)
    if need < 0:
        raise RuntimeError(f"encoder query {need}")
    if _scratch is None or _scratch.numel() < need:
        _scratch = torch.empty(need, dtype=torch.uint8, device=DEV)
    out, win = torch.empty_like(x), torch.empty(x.shape, dtype=torch.int16, device=DEV)
    r = _lib.band_encode(x.data_ptr(), out.data_ptr(), win.data_ptr(), len(x), k2, _scratch.data_ptr(), _scratch.numel())
    if r < 0:
        raise RuntimeError(f"encoder {r}")
    return out, win


def gains():
    """Per rate: input gain, output gain and the error left, measured once on Gaussian tiles."""
    global _gains
    if _gains is None:
        g = torch.Generator(device=DEV).manual_seed(1)
        x = torch.randn(4096, 256, device=DEV, generator=g)
        _gains = {0: (1, 0, 1.)}
        for rate in RATES[1:]:
            best = None
            for gi in [.6, .7, .8, .85, .9, .95, 1., 1.05, 1.1, 1.2, 1.3]:
                o = encode(x * gi, int(2 * rate))[0]
                go = float((o * x).sum() / (o * o).sum())
                d = float((x - go * o).square().mean())
                if best is None or d < best[2]:
                    best = (gi, go, d)
            _gains[rate] = best
    return _gains


def pack(win, k2):
    """Windows [n,256] -> ExLlamaV3's packed tiles, int16 [n, 8*K2]."""
    from exllamav3.modules.quant.exl3_lib.quantize import pack_trellis
    rate = k2 // 2 if k2 % 2 == 0 else k2 / 2
    return pack_trellis(win.reshape(-1, 1, 256).to(torch.int16), {"K": rate, "mul1": True}).reshape(len(win), -1)


# ---- bit allocation --------------------------------------------------------------------------------------------

def allocate(importance, budget):
    """importance [E,3,4] of the gate / up / down bands (down in stored column order). Picks the rate of every band
    that minimises  sum importance * error(rate)  at an average of `budget` bits. A band of neurons is either coded in
    all three matrices or dropped from all three."""
    d = torch.tensor([gains()[r][2] for r in RATES], device=DEV, dtype=torch.float64)
    r = torch.tensor(RATES, device=DEV, dtype=torch.float64)
    used = r > 0
    v = importance.double().clone()
    v[:, 2] = v[:, 2].flip(1)

    def pick(log_price):
        price = 2. ** log_price
        cost, i = (v[..., None] * d[used] + price * r[used]).min(-1)
        rate = r[used][i]
        drop = v.amax(1) < cost.sum(1)
        return torch.where(drop[:, None, :], torch.zeros_like(rate), rate)
    lo, hi = -80., 40.
    for _ in range(60):
        m = (lo + hi) / 2
        if float(pick(m).mean()) > budget:
            lo = m
        else:
            hi = m
    k = pick(hi)
    k[:, 2] = k[:, 2].flip(1)
    return k.float()


# ---- linear algebra --------------------------------------------------------------------------------------------

def cholesky(a, nb=128):
    """Batched blocked Cholesky (lower), overwrites a."""
    n = a.shape[1]
    eye = torch.eye(nb, device=a.device)
    for k in range(0, n, nb):
        e = min(k + nb, n)
        d = torch.linalg.cholesky(a[:, k:e, k:e].contiguous())
        a[:, k:e, k:e] = d
        if e < n:
            li = torch.linalg.solve_triangular(d, eye[:e - k, :e - k].expand(len(a), -1, -1), upper=False)
            p = torch.bmm(a[:, e:, k:e], li.mT)
            a[:, e:, k:e] = p
            a[:, e:, e:].baddbmm_(p, p.mT, alpha=-1)
            a[:, k:e, e:] = 0
    return a


def upper_factor(h):
    """U upper triangular with h = U U^T."""
    return cholesky(h.flip(-1, -2)).flip(-1, -2)


def input_statistics(data):
    """Per expert: weighted X'X shrunk to the layer's, the tokens used, and how much the expert is used."""
    cal = data.cal
    h = torch.empty(256, 2048, 2048, device=DEV)
    xs, use, trace = [], [], data.pooled.trace()
    for e in range(256):
        x, w = cal.expert(e)
        use.append(cal.usage(e))
        if len(w) > MAX_TOKENS:
            g = torch.Generator(device=DEV).manual_seed(e)
            i = torch.randperm(len(w), device=DEV, generator=g)[:MAX_TOKENS]
            x, w = x[i], w[i]
        if len(w) < 32:             # hardly ever used: borrow pooled tokens at low weight
            extra = cal.sample(256)
            x = torch.cat([x, extra])
            w = torch.cat([w, torch.full((len(extra),), .05, device=DEV)])
        xs.append((x, w))
        n, ww = len(w), w ** 2
        nw = ww / ww.mean()
        torch.addmm(data.pooled, (x * nw[:, None]).T, x, beta=float(SHRINK * (x.square().sum() / n / trace)), out=h[e])
        h[e] /= n + SHRINK
    h.diagonal(dim1=1, dim2=2).add_(DAMP * h.diagonal(dim1=1, dim2=2).mean(1)[:, None])
    return h, xs, torch.tensor(use, device=DEV)


def neuron_statistics(hs, xs):
    out = []
    for h, (_, w) in zip(hs, xs):
        ww = (w ** 2 / (w ** 2).mean())[:, None]
        n = len(h)
        h2 = (h * ww).T @ h / n
        dg = h2.diagonal().clone()
        m = dg.mean()
        h2 = n * h2
        h2.diagonal().add_(SHRINK_DOWN * dg)
        h2 /= n + SHRINK_DOWN
        h2.diagonal().add_(DAMP_DOWN * m + 1e-12)
        out.append(h2)
    return torch.stack(out)


def row_costs(x, w, gate, up, down):
    """How much an error in each gate / up row costs at the expert's output."""
    g, u = x @ gate.T, x @ up.T
    s = torch.sigmoid(g)
    slope = s + g * s * (1 - s)
    dn = down.square().sum(0)
    ww = (w ** 2 / (w ** 2).mean())[:, None]
    return ((slope * u).square() * ww).mean(0) * dn, (F.silu(g).square() * ww).mean(0) * dn


# ---- coding with error feedback -------------------------------------------------------------------------------

def sweep(w, u, k2, halves, by_column):
    """Code w [E,R,C] in blocks of 16 columns; the error of earlier blocks is fed back through u.
    by_column False: k2 [E,R/128], one rate per row band; True: k2 [E,C/128], one rate per column band.
    Returns coded values (times the rate gain), block scales [E,halves,C/16], row scales [E,R], windows per (K2, band)."""
    E, R, C = w.shape
    nb = C // 16
    err, out = torch.zeros_like(w), torch.zeros_like(w)
    row = w.square().mean(2, keepdim=True).sqrt().clamp_min(1e-12)
    block_scale = torch.zeros(E, halves, nb, device=DEV)
    tiles, wins = {}, {}
    for q in range(k2.shape[1] if by_column else 1):
        for rate in fmt.K2_VALUES[1:]:
            m = (k2[:, q:q + 1] == rate).expand(E, R // 16) if by_column else (k2 == rate).repeat_interleave(8, 1)
            i = m.reshape(-1).nonzero().squeeze(1)
            if len(i):
                tiles.setdefault(q, []).append((rate, i))
                wins[rate, q] = (i, torch.empty(8 if by_column else nb, len(i), 256, dtype=torch.int16, device=DEV))
    d = u.reshape(E, nb, 16, nb, 16).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).reshape(E * nb, 16, 16)
    eye = torch.eye(16, device=DEV).expand(E * nb, 16, 16)
    di = torch.linalg.solve_triangular(d, eye, upper=True).reshape(E, nb, 16, 16)
    for B in range(0, C, 128):
        v = (u[:, :B + 128, B:B + 128].reshape(E, B + 128, 8, 16).permute(0, 2, 1, 3) @ di[:, B // 16:B // 16 + 8]
             ).permute(0, 2, 1, 3).reshape(E, B + 128, 128)
        t0 = w[:, :, B:B + 128].clone()
        if B:
            t0.baddbmm_(err[:, :, :B], v[:, :B])
        for j in range(8):
            b = B + 16 * j
            n = b // 16
            t = t0[:, :, 16 * j:16 * j + 16]
            if j:
                t = torch.baddbmm(t, err[:, :, B:b], v[:, B:b, 16 * j:16 * j + 16])
            z = (t / row).reshape(E, halves, -1)
            sc = z.square().mean(2, keepdim=True).sqrt().clamp_min(1e-12)
            tl = (z / sc).reshape(-1, 256)
            o = torch.zeros_like(tl)
            q = n // 8 if by_column else 0
            for rate, i in tiles.get(q, ()):
                gi, go, _ = gains()[rate / 2]
                value, win = encode(tl[i] * gi, rate)
                o[i] = value * go
                wins[rate, q][1][n % 8 if by_column else n] = win
            out[:, :, b:b + 16] = o.reshape(E, R, 16)
            block_scale[:, :, n] = sc[..., 0]
            err[:, :, b:b + 16] = w[:, :, b:b + 16] - (o.reshape(E, halves, -1) * sc).reshape(E, R, 16) * row
    return out, block_scale, row.squeeze(2), wins


def store(trellis, offset, wins, base, by_column):
    """Write windows into the file layout. trellis: rows of 8,192 int16; a unit with rate K2 owns K2 rows."""
    for (rate, q), (i, win) in wins.items():
        if by_column:
            e = i.reshape(-1, 128)[:, 0] // 128
            unit = e * 12 + base + q
            x = win.reshape(8, len(e), 128, 256).permute(1, 2, 0, 3)
        else:
            a = i.reshape(-1, 8)[:, 0] // 8
            unit = (a // 8) * 12 + base + a % 8
            x = win.reshape(win.shape[0], len(unit), 8, 256).permute(1, 2, 0, 3)
        for s in range(0, len(unit), 128):
            p = pack(x[s:s + 128].reshape(-1, 256), rate).reshape(-1, rate, 8192)
            r = offset.reshape(-1)[unit[s:s + 128]][:, None] + torch.arange(rate, device=DEV)
            trellis[r.reshape(-1)] = p.reshape(-1, 8192).to(torch.int16)


def log_scales(x, used):
    """x [E,n] > 0 -> 8-bit log2 codes and, per expert, lo and step. Entries outside `used` get code 0."""
    v = x.float().clamp_min(1e-30).log2()
    hi = torch.where(used, v, torch.full_like(v, -1e9)).amax(1, keepdim=True)
    hi = torch.where(hi < -1e8, torch.zeros_like(hi), hi)
    lo = torch.where(used, v, torch.full_like(v, 1e9)).amin(1, keepdim=True)
    lo = torch.maximum(torch.minimum(lo, hi), hi - 14.)
    step = ((hi - lo) / 255).clamp_min(1e-9)
    q = ((v - lo) / step).round().clamp(0, 255)
    return torch.where(used, q, torch.zeros_like(q)).to(torch.uint8), lo.squeeze(1), step.squeeze(1)


def best_row_gain(coded, target, h):
    hq = torch.bmm(coded, h)
    return ((hq * target).sum(2, keepdim=True) / (hq * coded).sum(2, keepdim=True).clamp_min(1e-20)).clamp(.5, 3)


def quantize_layer(data, bits, rotation):
    """-> packed layer (dict of tensors), coded weights and original weights (both in the stored domain)."""
    E, C, table = 256, 2048, gains()
    gate, up, down = (data.weights[n].to(DEV).float() for n in ("gate", "up", "down"))
    gate, up = gate @ rotation, up @ rotation
    h, xs, use = input_statistics(data)

    cost_g, cost_u = map(torch.stack, zip(*[row_costs(x, w, gate[i], up[i], down[i]) for i, (x, w) in enumerate(xs)]))
    importance = cost_g * gate.square().sum(2) + cost_u * up.square().sum(2)
    perm = importance.argsort(1, descending=True)
    gate = gate.gather(1, perm[:, :, None].expand_as(gate))
    up = up.gather(1, perm[:, :, None].expand_as(up))
    down = down.gather(2, perm[:, None, :].expand_as(down))
    cost_g, cost_u = cost_g.gather(1, perm), cost_u.gather(1, perm)
    hs = [F.silu(x @ gate[i].T) * (x @ up[i].T) for i, (x, _) in enumerate(xs)]
    hd = neuron_statistics(hs, xs)
    u, ud = upper_factor(h), upper_factor(hd.flip(-1, -2))

    # rate of every band
    dg, dd = u.diagonal(dim1=1, dim2=2).square(), ud.diagonal(dim1=1, dim2=2).square()
    rows = lambda m, a: ((m.square() @ dg[:, :, None]).squeeze(2) * a).reshape(E, 4, 128).sum(2) / 256
    cols = (down.flip(-1).square().sum(1) * dd).reshape(E, 4, 128).sum(2) / 256
    weights = E * 3 * 512 * C
    side = (E * (2 * C / 16 + 32) * 8 + E * (1024 + 2048) * 8 + E * 36) / weights
    bands = torch.stack([rows(gate, cost_g), rows(up, cost_u), cols], 1) * (use / use.mean())[:, None, None]
    k2 = (allocate(bands.contiguous(), bits - side) * 2).round().long().reshape(E, 12)
    offset = (k2.reshape(-1).cumsum(0) - k2.reshape(-1)).reshape(E, 12)
    trellis = torch.zeros(int(k2.sum()), 8192, dtype=torch.int16, device=DEV)

    layer, rng = {"k2": k2.to(torch.uint8)}, []
    wide = lambda x: x.repeat_interleave(16, 1)[:, None, :]

    def put_scales(n, cs, rs, cs_used, rs_used):
        for name, x, m in (("cs_" + n, cs, cs_used), ("rs_" + n, rs, rs_used)):
            layer[name], lo, step = log_scales(x, m)
            rng.append(torch.stack([lo, step], 1))
        f = lambda j, name: torch.exp2(rng[j][:, 0:1].float() + rng[j][:, 1:2].float() * layer[name].float())
        return f(-2, "cs_" + n), f(-1, "rs_" + n)

    # gate and up
    coded, sc, sv, wins = sweep(torch.cat([gate, up], 1), u, k2[:, :8], 2, False)
    store(trellis, offset, wins, 0, False)
    del wins, u
    new = []
    for i, (n, w) in enumerate((("g", gate), ("u", up))):
        o, s = coded[:, 512 * i:512 * i + 512], sv[:, 512 * i:512 * i + 512]
        gain = best_row_gain(o * wide(sc[:, i]) * s[:, :, None], w, h).squeeze(2)
        kb = k2[:, 4 * i:4 * i + 4] > 0
        cs, rs = put_scales(n, sc[:, i], s * gain, kb.any(1, keepdim=True).expand(E, 128), kb.repeat_interleave(128, 1))
        new.append(o * wide(cs) * rs[:, :, None])
    del coded, h
    new_gate, new_up = new

    # down: first move it to undo what it can of the gate / up error (ridge towards the original), then code it
    hq = [F.silu(x @ new_gate[i].T) * (x @ new_up[i].T) for i, (x, _) in enumerate(xs)]
    hqs = neuron_statistics(hq, xs)
    S = torch.empty(E, 512, 512, device=DEV)
    Y, lam = torch.empty_like(S), torch.empty(E, device=DEV)
    for i, (x, w) in enumerate(xs):
        ww, n = (w ** 2 / (w ** 2).mean())[:, None], len(x)
        S[i], Y[i] = (hq[i] * ww).T @ hq[i] / n, (hs[i] * ww).T @ hq[i] / n
        lam[i] = REFIT_DOWN * (1 + 256 / n)
    mean = S.diagonal(dim1=1, dim2=2).mean(1)
    dead = mean == 0
    a = S.clone()
    a.diagonal(dim1=1, dim2=2).add_((lam * mean + dead)[:, None])
    step = torch.cholesky_solve(torch.bmm(down, Y - S).mT, torch.linalg.cholesky(a)).mT
    target = (down + step * (~dead)[:, None, None]).flip(-1)        # stored column order: least important neuron first
    del hs, hq
    hqs = hqs.flip(-1, -2)
    coded, sc, sv, wins = sweep(target, upper_factor(hqs), k2[:, 8:], 1, True)
    store(trellis, offset, wins, 8, True)
    del wins
    gain = best_row_gain(coded * wide(sc[:, 0]) * sv[:, :, None], target, hqs).squeeze(2)
    kb = k2[:, 8:] > 0
    cs, rs = put_scales("d", sc[:, 0], sv * gain, kb.repeat_interleave(8, 1), kb.any(1, keepdim=True).expand(E, 2048))
    new_down = coded * wide(cs) * rs[:, :, None]

    go = torch.zeros(11, device=DEV)
    for r in RATES[1:]:
        go[int(2 * r)] = table[r][1]
    layer.update(rng=torch.stack(rng, 1).float(), trellis=trellis.reshape(-1).view(torch.uint8), go=go,
                 perm=perm.to(torch.int16))
    return layer, (new_gate, new_up, new_down), (gate, up, down.flip(-1))


def check(layer, coded, every=16):
    """The packed bits, read back by the reference decoder, must equal the coded weights exactly."""
    ex = list(range(0, 256, every))
    return all(torch.equal(a, b[ex]) for a, b in zip(fmt.decode(layer, ex), coded))


def held_out_error(data, coded, original):
    """Squared error of the layer's expert output relative to its size, on tokens not used for tuning."""
    out = []
    for src, mask in data.held_out:
        err, ref = torch.zeros_like(src.x), torch.zeros_like(src.x)
        for e in range(256):
            t, p = src.tokens[e]
            keep = mask[t]
            t, p = t[keep], p[keep]
            if len(t):
                w = src.w[t, p][:, None]
                y = fmt.expert_forward(src.x[t], *(m[e] for m in original))
                err.index_add_(0, t, (fmt.expert_forward(src.x[t], *(m[e] for m in coded)) - y) * w)
                ref.index_add_(0, t, y * w)
        out.append(float(err[mask].square().sum() / ref[mask].square().sum()))
    return out
