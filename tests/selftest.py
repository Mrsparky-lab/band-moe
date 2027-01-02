"""Self-test of the format and the GPU kernels. Takes seconds and needs no model.

    python tests/selftest.py                    the decoder against a slow, independent one and stored values;
                                                then, on a machine with a GPU, every kernel against the decoder
    python tests/selftest.py --pack MODEL/band-1.5bit  the same kernel checks on every layer of a downloaded model (minutes)
"""
import argparse
import os
import struct
import sys

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from band_moe import format as fmt      # noqa: E402

failures = 0


def report(name, value, limit):
    global failures
    ok = value <= limit
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.1e} (limit {limit:g})", flush=True)


def relative(a, b):
    a, b = a.float(), b.float()
    return float(((a - b).square().sum() / b.square().sum().clamp_min(1e-30)) ** .5)


def half(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def slow_weight(layer, expert, unit, tile, pos):
    """One weight, straight from FORMAT.md, with Python integers only. -> value before the column and row scales"""
    k2 = int(layer["k2"][expert, unit])
    if k2 == 0:
        return 0.0
    before = layer["k2"].reshape(-1)[:expert * 12 + unit].tolist()
    start = sum(before) * 16384 + tile * 16 * k2
    raw = bytes(layer["trellis"][start:start + 16 * k2].tolist())
    ring = "".join(f"{w:032b}" for w in struct.unpack(f"<{len(raw) // 4}I", raw))
    n = len(ring)
    assert n == 128 * k2
    end = (pos // 2) * k2 + (k2 if pos % 2 else k2 // 2)
    window = int("".join(ring[(end - 16 + i) % n] for i in range(16)), 2)
    s = sum(((window * 0x83DCD12D) % 2**32).to_bytes(4, "little"))
    return half(struct.unpack("<H", struct.pack("<e", (1024 + s) * half(0x1EEE) + half(0xC931)))[0]) * float(layer["go"][k2])


def place(unit, tile, pos):
    """(matrix, row, column) of a weight in the stored matrices."""
    band = unit % 4
    if unit < 8:
        return unit // 4, (band * 8 + tile // 128) * 16 + pos // 16, (tile % 128) * 16 + pos % 16
    return 2, (tile // 8) * 16 + pos // 16, (band * 8 + tile % 8) * 16 + pos % 16


def synthetic(experts=3):
    """Random bits are a valid pack: every rate occurs."""
    g = torch.Generator().manual_seed(7)
    k2 = torch.tensor(fmt.K2_VALUES)[torch.arange(experts * 12) % 8][torch.randperm(experts * 12, generator=g)]
    k2 = k2.reshape(experts, 12).to(torch.uint8)
    layer = {"k2": k2, "trellis": torch.randint(0, 256, (int(k2.long().sum()) * 16384,), dtype=torch.uint8, generator=g)}
    for name, n in zip(fmt.SCALE_NAMES, (128, 512, 128, 512, 32, 2048)):
        layer[name] = torch.randint(0, 256, (experts, n), dtype=torch.uint8, generator=g)
    lo = -3 - torch.rand(experts, 6, generator=g)
    layer["rng"] = torch.stack([lo, torch.full_like(lo, .01)], -1)
    layer["go"] = torch.tensor([0, 0, 1.01, 1.02, 1.03, 1.04, 1.05, 0, 1.06, 0, 1.07])
    return layer


def check_decoder(layer, name, count=40):
    experts = layer["k2"].shape[0]
    decoded = fmt.decode(layer, list(range(experts)))
    s = fmt.scales(layer, torch.arange(experts))
    g = torch.Generator().manual_seed(1)
    worst = 0.0
    for e in range(experts):
        for unit in range(12):
            for tile, pos in zip(torch.randint(0, 1024, (count,), generator=g).tolist(), torch.randint(0, 256, (count,), generator=g).tolist()):
                m, r, c = place(unit, tile, pos)
                k = "gud"[m]
                want = slow_weight(layer, e, unit, tile, pos) * float(s["cs_" + k][e, c // 16]) * float(s["rs_" + k][e, r])
                worst = max(worst, abs(float(decoded[m][e, r, c]) - want) / max(abs(want), 1e-9))
    report(f"{name}: decoder against the slow one, {experts * 12 * count} weights", worst, 1e-5)
    return decoded


def check_kernels(layer, name, experts, tokens=(1, 8, 9, 200)):
    from band_moe import kernels
    gpu = kernels.Layer(layer)
    layer = {k: v.cuda() for k, v in layer.items()}
    gate, up, down = fmt.decode(layer, experts)
    w = gpu.dense(experts)
    n = len(experts)
    report(f"{name}: unpack kernel", max(relative(w[:, 0].view(n, 512, 2048), gate), relative(w[:, 1].view(n, 512, 2048), up),
                                         relative(w[:, 2].view(n, 2048, 512), down)), 2e-3)
    g = torch.Generator(device="cuda").manual_seed(3)
    for m in tokens:
        x = torch.randn(m, 2048, device="cuda", generator=g).half()
        pick = torch.randint(0, n, (m, 8), device="cuda", generator=g)
        sel = torch.tensor(experts, device="cuda")[pick]
        weight = torch.softmax(torch.randn(m, 8, device="cuda", generator=g), -1).half()
        y = torch.stack([fmt.expert_forward(x.float() @ fmt.rotation("cuda"), gate[i], up[i], down[i]) for i in range(n)], 1)
        want = (y[torch.arange(m, device="cuda")[:, None], pick] * weight.float()[:, :, None]).sum(1)
        if m <= 8:
            got = gpu.generate(x, sel, weight, torch.empty(m, 2048, device="cuda"))
            report(f"{name}: writing path, {m} tokens", relative(got, want), 3e-3)
        report(f"{name}: prompt path, {m} tokens", relative(gpu.prompt(x, sel, weight), want), 3e-3)


def check_plan():
    """Where the experts go, for a card with so many GiB free. Needs no card."""
    from band_moe.split import plan
    two, one = [200 << 20] * 40, [151 << 20] * 40
    gib = 1 << 30
    cases = [(plan(two, "all", 0, 40960, True) is None, "all"), (plan(two, "auto", 15 * gib, 40960, True) is None, "16 GB card"),
             (plan(one, "auto", int(11.87 * gib), 8192, True) is None, "1.5 bits on 12 GB"),
             (plan(two, "auto", int(11.87 * gib), 40960, True) is not None, "2 bits on 12 GB"),
             (plan(two, "5", 0, 40960, True)[0] == 5 * gib, "a number"), (plan(two, "9", 0, 40960, True) is None, "a number above the total")]
    for wanted, free in (("0.5", 0), ("auto", 4 * gib)):
        try:
            plan(two, wanted, free, 40960, True)
            cases.append((False, "too little memory"))
        except RuntimeError:
            cases.append((True, "too little memory"))
    report("split: choices that are wrong", float(sum(not ok for ok, _ in cases)), 0)


def check_space():
    """Thousands of random fetches: entries never overlap, and what a step needs is always there. Needs no card."""
    from band_moe.split import Space
    space = Space(1000, "cpu")

    class Fake:
        def __init__(self):
            self.on_card = {}
    space.layers = {n: Fake() for n in range(3)}
    g = torch.Generator().manual_seed(5)
    wrong = 0
    for _ in range(3000):
        n = int(torch.randint(0, 3, (1,), generator=g))
        need = set(torch.randint(0, 40, (8,), generator=g).tolist())
        keep = {(n, e) for e in need}
        for e in need:
            layer = space.layers[n]
            if e not in layer.on_card:
                layer.on_card[e] = space.place(20 + 2 * e, (n, e), keep)
        wrong += any(e not in space.layers[n].on_card for e in need)
        at = 0
        for start, size, key, _ in space.entries:
            wrong += start != at or (key is not None and space.layers[key[0]].on_card.get(key[1]) is None)
            at += size
        wrong += at != 1000 or sum(len(x.on_card) for x in space.layers.values()) != sum(x[2] is not None for x in space.entries)
    report("split: mistakes in 3000 random steps", float(wrong), 0)


def check_dropped_bands(tensors, name, repeats=300):
    """Matrix quarters with 0 bits: they may only clear their own places. In version 0.1 they also cleared the 128 places after
    them, which now and then wiped results of the next quarter and wrote past the end of the scratch memory."""
    from band_moe import kernels
    n = tensors["k2"].shape[0]
    extra = {k: torch.cat([v, v[:1]]) for k, v in tensors.items() if v.shape[:1] == (n,)}       # one more expert, all at 0 bits
    extra["k2"][n] = 0
    layer = kernels.Layer({**tensors, **extra})
    zero = torch.nonzero((extra["k2"][:, 8:12] == 0).any(1)).squeeze(1).cuda()
    g = torch.Generator(device="cuda").manual_seed(5)
    m, size = 8, 8 * 8 * 4 * 2048
    x = torch.randn(m, 2048, device="cuda", generator=g).half()
    sel = zero[torch.randint(0, len(zero), (m, 8), device="cuda", generator=g)]
    sel[-1, -1] = n
    weight = torch.softmax(torch.randn(m, 8, device="cuda", generator=g), -1).half()
    scratch = kernels._shared(8, 8)
    before, scratch["pb"] = scratch["pb"], torch.full((size + 4096,), 7.0, device="cuda")
    first, different = None, 0
    for _ in range(repeats):
        out = layer.generate(x, sel, weight, torch.empty(m, 2048, device="cuda"))
        first = out.clone() if first is None else first
        different += not torch.equal(out, first)
    report(f"{name}: places written outside the scratch memory", float((scratch["pb"][size:] != 7).sum()), 0)
    report(f"{name}: {repeats} times the same input, different results", float(different), 0)
    scratch["pb"] = before


def check_split(tensors, name, share=.4, rounds=6, tokens=(1, 8, 200)):
    """A layer whose experts only partly fit on the card must give exactly the same numbers as one that fits."""
    from band_moe import kernels, split
    full = kernels.Layer(tensors)
    sizes = (tensors["k2"].long().sum(1) * split.UNIT).tolist()
    store = split.Store(max(int(sum(sizes) * share), 64 * max(sizes) if len(sizes) > 64 else 2 * max(sizes)) // 4096 * 4096, sum(sizes))
    part = split.Layer(tensors, store, 0)
    store.fill()
    g = torch.Generator(device="cuda").manual_seed(11)
    different = 0
    for _ in range(rounds):
        for m in tokens:
            x = torch.randn(m, 2048, device="cuda", generator=g).half()
            pool = torch.randint(0, len(sizes), (1 if len(sizes) < 64 else 24,), device="cuda", generator=g)
            sel = pool[torch.randint(0, len(pool), (m, 8), device="cuda", generator=g)] if m <= 8 else \
                torch.randint(0, len(sizes), (m, 8), device="cuda", generator=g)
            weight = torch.softmax(torch.randn(m, 8, device="cuda", generator=g), -1).half()
            if m <= 8:
                a, b = (layer.generate(x, sel, weight, torch.empty(m, 2048, device="cuda")).clone() for layer in (full, part))
                different += not torch.equal(a, b)
            different += not torch.equal(full.prompt(x, sel, weight).clone(), part.prompt(x, sel, weight))
    report(f"{name}: results that differ when split, {store.counts['fetched']} experts fetched", float(different), 0)
    if not store.counts["fetched"]:
        report(f"{name}: nothing was fetched, so the split was not tested", 1, 0)


ap = argparse.ArgumentParser()
ap.add_argument("--pack", help="band folder of a downloaded model")
ap.add_argument("--cpu", action="store_true", help="skip the GPU checks")
a = ap.parse_args()
if a.pack:
    layers = fmt.layers_in(a.pack)
    report("layers missing", float(len(set(range(40)) - set(layers))), 0)
    for n in layers:
        check_kernels(load_file(fmt.layer_file(a.pack, n)), f"layer {n}", list(range(n % 16, 256, 16)), (8, 200))
        check_split(load_file(fmt.layer_file(a.pack, n)), f"layer {n}", tokens=(1, 8, 200, 1024))
        check_dropped_bands(load_file(fmt.layer_file(a.pack, n)), f"layer {n}")
else:
    made = synthetic()
    real = load_file(os.path.join(HERE, "sample.safetensors"))      # two real experts of layer 20
    expected = {k: real.pop("expected_" + k) for k in ("gate", "up", "down")}
    check_decoder(made, "synthetic")
    decoded = check_decoder(real, "sample")
    for k, d in zip(("gate", "up", "down"), decoded):
        report(f"sample: {k} against stored values", relative(d.reshape(2, -1)[:, ::4099], expected[k]), 1e-6)
    check_plan()
    check_space()
    if a.cpu:
        print("GPU checks skipped")
    elif not torch.cuda.is_available():
        print("no CUDA device: GPU checks skipped")
    else:
        check_kernels(made, "synthetic", [0, 1, 2])
        check_kernels(real, "sample", [0, 1])
        check_split(made, "synthetic")
        check_dropped_bands(made, "synthetic")
        check_dropped_bands(real, "sample")
print("SELFTEST OK" if not failures else f"SELFTEST FAILED ({failures})")
sys.exit(bool(failures))
