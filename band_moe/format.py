"""The "band" format, version 1: constants and a plain PyTorch decoder.

FORMAT.md is the written specification. This module is the reference code for it: slow,
independent of ExLlamaV3, and runs on a CPU. The GPU kernels in csrc/ are tested against it.
"""
import os
import re

import torch

VERSION = 1
EXPERTS, NEURONS, HIDDEN = 256, 512, 2048   # fixed by Qwen4-35B-A3B; the kernels assume NEURONS and HIDDEN
UNITS = 12                                  # per expert: 4 bands each of gate, up and down
K2_VALUES = [0, 2, 3, 4, 5, 6, 8, 10]       # allowed rates, in half bits per weight

MUL = 0x83DCD12D                            # ExLlamaV3's "mul1" codebook
CB_SCALE = 0.006767272949                   # fp16 bit pattern 0x1EEE
CB_BIAS = -10.3828125                       # fp16 bit pattern 0xC931

# The 2,048 input signs of the shared rotation, one bit each, least significant bit of the first
# byte first; 1 means +1, 0 means -1. (torch.randint(0, 2, (2048,)) with a CPU generator, seed 0.)
SIGN_BITS = bytes.fromhex(
    "f627685e6dfa7a59c158fa4d965850df9b303dba3455514122650c8af3587adc33f651232f5c7efe87fbc352e10a975b"
    "b39ff29d1d8173752901b4f30a5f354ea29a0a6bc130fd9f2795a03c3d39162bc13fbcdc7da25ad4f679a92d240a675b"
    "c38c1223650e82cf3f9e3e842f9f9cb17a3cb01432d53506422ce2344045a30b62b51245ae4f1903ff806a8b4973323c"
    "8936b885afcf3c304cb34cdcbcf9d47e86216ecde24bf1a6ea5715bddabf624bef7c29fda4bdd250ca5f52326d1176df"
    "f0c54050fae5566d9afa23ec2ba5b238fa70a2724521cdbfcc039ef02a806f1baec690b5ec162200ecf6fa28ea7f69e1"
    "02e766f8f42e5947abe923a295fae449"
)


def signs(device="cpu"):
    """[2048] float32 of +1 / -1."""
    b = torch.tensor(list(SIGN_BITS), dtype=torch.uint8)
    bits = (b[:, None] >> torch.arange(8, dtype=torch.uint8)) & 1
    return (bits.reshape(-1).float() * 2 - 1).to(device)


def hadamard(n, device="cpu"):
    """Sylvester Hadamard matrix (natural order), not normalised."""
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def rotation(device="cpu"):
    """T, so that x_rotated = x @ T."""
    return signs(device)[:, None] * hadamard(HIDDEN, device) / HIDDEN**0.5


def layer_file(directory, layer):
    """Path of one layer in a pack folder, or None. Accepts layer-00.safetensors and the builder's L0.st."""
    for name in (f"layer-{layer:02d}.safetensors", f"L{layer}.st"):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None


def layers_in(directory):
    found = []
    for name in os.listdir(directory):
        m = re.fullmatch(r"layer-(\d+)\.safetensors|L(\d+)\.st", name)
        if m:
            found.append(int(m.group(1) or m.group(2)))
    return sorted(found)


def offsets(k2):
    """Byte offset of every unit in the trellis tensor. k2 [E,12] -> int64 [E,12]."""
    size = k2.long().reshape(-1) * 16384        # 1,024 tiles x 32 bytes x K2 / 2
    return (torch.cumsum(size, 0) - size).reshape(k2.shape)


def windows(words, k2):
    """words [n, 4*K2] int64 holding uint32 values -> [n,256] 16-bit windows, one per weight."""
    ring = 128 * k2
    i = torch.arange(256, device=words.device)
    end = (i >> 1) * k2 + torch.where((i & 1) == 1, k2, k2 >> 1)
    start = (end - 16) % ring
    w, o = start >> 5, start & 31
    first, second = words[:, w], words[:, (w + 1) % (4 * k2)]
    return (((first << o) & 0xFFFFFFFF) | (second >> (32 - o))) >> 16


def codebook(window):
    """16-bit window -> value, rounded to fp16 as ExLlamaV3 does."""
    x = (window * MUL) & 0xFFFFFFFF
    s = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
    return ((s.float() + 1024.0) * CB_SCALE + CB_BIAS).half().float()


SCALE_NAMES = ("cs_g", "rs_g", "cs_u", "rs_u", "cs_d", "rs_d")     # order of the second axis of "rng"


def scales(layer, experts):
    r = layer["rng"][experts]
    return {name: torch.exp2(r[:, j, 0:1] + r[:, j, 1:2] * layer[name][experts].float())
            for j, name in enumerate(SCALE_NAMES)}


def decode(layer, experts):
    """Packed layer -> float32 matrices in the stored domain: gate [n,512,2048], up [n,512,2048], down [n,2048,512].

    Stored domain: gate and up take the rotated input; neurons are in stored order; column c of
    down belongs to stored neuron 511 - c.
    """
    dev = layer["trellis"].device
    ex = torch.as_tensor(experts, device=dev)
    n = len(ex)
    off, k2 = offsets(layer["k2"])[ex], layer["k2"][ex].long()
    s, tr = scales(layer, ex), layer["trellis"].view(torch.int32)
    v = torch.zeros(n, UNITS, 1024, 256, device=dev)
    for rate in K2_VALUES[1:]:
        for i, u in (k2 == rate).nonzero().tolist():
            a = int(off[i, u]) // 4
            words = (tr[a:a + 4096 * rate].long() & 0xFFFFFFFF).reshape(1024, 4 * rate)
            v[i, u] = codebook(windows(words, rate)) * layer["go"][rate]
    gate, up = (v[:, p:p + 4].reshape(n, 32, 128, 16, 16).permute(0, 1, 3, 2, 4).reshape(n, 512, 2048) for p in (0, 4))
    down = v[:, 8:12].reshape(n, 4, 128, 8, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(n, 2048, 512)
    col = lambda x: x.repeat_interleave(16, 1)[:, None, :]
    return (gate * col(s["cs_g"]) * s["rs_g"][:, :, None],
            up * col(s["cs_u"]) * s["rs_u"][:, :, None],
            down * col(s["cs_d"]) * s["rs_d"][:, :, None])


def restore(layer, experts):
    """Packed layer -> ordinary weights of the original model: neuron order and rotation undone (needs "perm")."""
    gate, up, down = decode(layer, experts)
    back = layer["perm"][torch.as_tensor(experts, device=gate.device)].long().argsort(1)
    t = rotation(gate.device).T
    gate, up = ((x @ t).gather(1, back[:, :, None].expand_as(x)) for x in (gate, up))
    return gate, up, down.flip(-1).gather(2, back[:, None, :].expand_as(down))


def expert_forward(x, gate, up, down):
    """One expert on rotated input x [m,2048], with stored-domain matrices from decode()."""
    h = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    return h.flip(-1) @ down.T


def bits_per_weight(layer):
    """(all, side information only), counting every stored bit except "perm"; the rate map counts as 3 bits a unit."""
    weights = layer["k2"].shape[0] * 3 * NEURONS * HIDDEN
    side = 8 * sum(layer[k].numel() for k in SCALE_NAMES) + 32 * (layer["rng"].numel() + layer["go"].numel()) + 3 * layer["k2"].numel()
    return (8 * layer["trellis"].numel() + side) / weights, side / weights
