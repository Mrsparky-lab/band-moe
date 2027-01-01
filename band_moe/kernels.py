"""ctypes front end of csrc/band_moe.cu (libband.so). Single GPU: everything runs on cuda:0."""
import ctypes
import os

import torch

from . import format as fmt

P, I = ctypes.c_void_p, ctypes.c_int
_LIB_PATH = os.environ.get("BAND_MOE_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "libband.so"))

# Windows needs no C++ compiler: NVIDIA's run-time compiler, part of PyTorch, builds the kernels at the first use.
# BAND_MOE_RUNTIME=1 does the same on Linux, to test that path.
RUNTIME_COMPILER = os.name == "nt" or os.environ.get("BAND_MOE_RUNTIME") == "1"


class _Layer(ctypes.Structure):
    _fields_ = [("tr", P), ("off", P), ("k2", P), ("cs", P * 3), ("rs", P * 3), ("rng", P), ("go", ctypes.c_float * 11)]


class _Call(ctypes.Structure):
    _fields_ = [(n, P) for n in ("x", "sgn", "sel", "rw", "add", "zg", "out", "xr", "pa", "pb")] + [("m", I), ("topk", I)]


class _Prompt(ctypes.Structure):
    _fields_ = [(n, P) for n in ("xr", "tok", "rw", "chunk", "gu", "h", "d", "inv", "add", "zg", "out")] + \
               [(n, I) for n in ("rows", "m", "topk", "nchunk")]


_lib = None


def lib():
    global _lib
    if _lib is None:
        if RUNTIME_COMPILER:
            from .runtime import Library
            _lib = Library()
            return _lib
        if not os.path.exists(_LIB_PATH):
            raise RuntimeError(f"{_LIB_PATH} is missing: run band_moe/csrc/build.sh first")
        _lib = ctypes.CDLL(_LIB_PATH)
        _lib.band_decode.argtypes = [P, P, P]
        _lib.band_rotate.argtypes = [P, P, P, I, P]
        _lib.band_dense.argtypes = [P, P, I, P, P]
        _lib.band_prompt.argtypes = [P, P, P]
    return _lib


def _check(code):
    if code:
        raise RuntimeError(f"band kernel error {code}")


def _stream():
    return torch.cuda.current_stream().cuda_stream


def _ptr(t):
    return None if t is None else t.data_ptr()


_scratch = {}


def _shared(m=8, topk=8):
    """Signs and scratch memory, shared by all layers."""
    if "sgn" not in _scratch or _scratch["slots"] < m * topk:
        s = m * topk
        _scratch.update(
            slots=s,
            sgn=fmt.signs("cuda"),
            xr=torch.empty(m, 2048, device="cuda"),
            pa=torch.empty(s * 2 * 4 * 8, 128, device="cuda"),
            pb=torch.empty(s * 4, 2048, device="cuda"))
    return _scratch


_buffers = {}


def _buffer(name, shape, dtype):
    n = 1
    for v in shape:
        n *= v
    b = _buffers.get(name)
    if b is None or b.numel() < n or b.dtype != dtype:
        b = _buffers[name] = torch.empty(n, dtype=dtype, device="cuda")
    return b[:n].view(shape)


class Layer:
    """One packed layer on the GPU."""

    def __init__(self, tensors):
        self.t = {k: (v.cuda() if k != "go" else v.detach().cpu().clone()) for k, v in tensors.items() if k != "perm"}
        self.off = fmt.offsets(self.t["k2"])
        p = lambda k: self.t[k].data_ptr()
        self.c = _Layer(p("trellis"), self.off.data_ptr(), p("k2"),
                        (P * 3)(p("cs_g"), p("cs_u"), p("cs_d")), (P * 3)(p("rs_g"), p("rs_u"), p("rs_d")),
                        p("rng"), (ctypes.c_float * 11)(*self.t["go"].tolist()))

    def generate(self, x, sel, weight, out, add=None, gate=None):
        """Few tokens (writing). x [m,2048] fp16, sel [m,k] int64, weight [m,k] fp16, out [m,2048] float32.
        add / gate: optional shared expert output and its gate logit, float32. All contiguous."""
        m, k = sel.shape
        s = _shared(max(m, 8), k)
        c = _Call(_ptr(x), _ptr(s["sgn"]), _ptr(sel), _ptr(weight), _ptr(add), _ptr(gate), _ptr(out),
                  _ptr(s["xr"]), _ptr(s["pa"]), _ptr(s["pb"]), m, k)
        _check(lib().band_decode(ctypes.addressof(self.c), ctypes.addressof(c), _stream()))
        return out

    def prompt(self, x, sel, weight, add=None, gate=None):
        """Many tokens (reading a prompt). Same inputs, returns [m,2048] float32. Each tile is unpacked once
        per up to 64 tokens of the same expert; unpacked weights never leave on-chip memory."""
        m, k = sel.shape
        n, flat = m * k, sel.reshape(-1)
        order = flat.argsort(stable=True)
        token = (order // k).int()
        w = weight.reshape(-1)[order].half().contiguous()
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(n, device=order.device)
        inverse = inverse.int()
        chunks, first = [], 0
        for expert, count in enumerate(torch.bincount(flat, minlength=self.t["k2"].shape[0]).tolist()):
            for a in range(0, count, 64):
                chunks += [expert, first + a, min(64, count - a)]
            first += count
        chunk = torch.tensor(chunks, dtype=torch.int32).cuda()
        xr = _buffer("xr", (m, 2048), torch.half)
        _check(lib().band_rotate(_ptr(x), _ptr(_shared()["sgn"]), _ptr(xr), m, _stream()))
        out = torch.empty(m, 2048, device="cuda")
        b = _Prompt(_ptr(xr), _ptr(token), _ptr(w), _ptr(chunk),
                    _ptr(_buffer("gu", (n, 2, 512), torch.float)), _ptr(_buffer("h", (n, 512), torch.half)),
                    _ptr(_buffer("d", (n, 2048), torch.float)),
                    _ptr(inverse), _ptr(add), _ptr(gate), _ptr(out), n, m, k, len(chunks) // 3)
        _check(lib().band_prompt(ctypes.addressof(self.c), ctypes.addressof(b), _stream()))
        return out

    def dense(self, experts):
        """Unpack whole experts to fp16 (used by the tests): [n,3,512*2048], stored domain."""
        ex = torch.as_tensor(experts, dtype=torch.int32, device="cuda")
        w = torch.empty(len(ex), 3, 512 * 2048, dtype=torch.half, device="cuda")
        _check(lib().band_dense(ctypes.addressof(self.c), _ptr(ex), len(ex), _ptr(w), _stream()))
        return w
