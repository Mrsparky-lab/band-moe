"""Compiles csrc/band_moe.cu with NVIDIA's run-time compiler (NVRTC) and starts the kernels through the graphics driver.

Used on Windows, where PyTorch brings the compiler along, so nobody has to install a C++ compiler or the CUDA toolkit.
`Library` has the same four functions as libband.so: the launches below repeat the ones at the end of band_moe.cu.

    python -m band_moe.runtime 8.6       only compile, for RTX 30 cards; needs no card
"""
import ctypes
import glob
import os
import sys

import torch

from .kernels import _Call, _Prompt

P, I = ctypes.c_void_p, ctypes.c_int
WINDOWS = os.name == "nt"
KERNELS = ("kR", "kA", "kB", "kO", "kD", "kRh", "kPA", "kPH", "kPB", "kPG")
KS, NS, H = 8, 16, 2048       # as in band_moe.cu


def _nvidia(*parts):
    """First match in NVIDIA's pip packages (site-packages/nvidia/cu13), or None."""
    site = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    return next(iter(sorted(glob.glob(os.path.join(glob.escape(site), "nvidia", "cu*", *parts)))), None)


def _compiler():
    if WINDOWS:
        found = glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.abspath(torch.__file__))), "lib", "nvrtc64_*.dll"))
        path = found[0] if found else None
    else:
        path = _nvidia("lib", "libnvrtc.so.*")
    if path is None:
        raise RuntimeError("NVIDIA's run-time compiler was not found next to PyTorch: is this the CUDA build of PyTorch?")
    lib = ctypes.CDLL(path)
    for name, *types in (("nvrtcCreateProgram", P, ctypes.c_char_p, ctypes.c_char_p, I, P, P),
                         ("nvrtcAddNameExpression", P, ctypes.c_char_p), ("nvrtcCompileProgram", P, I, P),
                         ("nvrtcGetProgramLogSize", P, P), ("nvrtcGetProgramLog", P, P), ("nvrtcGetCUBINSize", P, P),
                         ("nvrtcGetCUBIN", P, P), ("nvrtcGetLoweredName", P, ctypes.c_char_p, P), ("nvrtcDestroyProgram", P)):
        getattr(lib, name).argtypes = types
    lib.nvrtcGetErrorString.restype = ctypes.c_char_p
    return lib


def _read(path):
    with open(path, encoding="utf-8") as f:     # also turns Windows line ends into plain ones
        return f.read().encode()


def compile_kernels(arch):
    """arch: for example "86". -> machine code for that card, {kernel: its name in there}"""
    rtc = _compiler()

    def check(code):
        if code:
            raise RuntimeError(f"run-time compiler: {rtc.nvrtcGetErrorString(code).decode()}")

    # the headers go in as text, because the compiler may not understand every character in a Windows path
    names = ("cuda_fp16.h", "cuda_fp16.hpp")
    paths = [_nvidia("include", n) for n in names]
    if None in paths:
        raise RuntimeError("cuda_fp16.h is missing: pip install nvidia-cuda-runtime, the version in requirements-windows.txt")
    source = _read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "band_moe.cu"))
    texts = (ctypes.c_char_p * len(names))(*map(_read, paths))
    include = (ctypes.c_char_p * len(names))(*(n.encode() for n in names))
    program, size = P(), ctypes.c_size_t()
    check(rtc.nvrtcCreateProgram(ctypes.byref(program), source, b"band_moe.cu", len(names), texts, include))
    try:
        for k in KERNELS:
            check(rtc.nvrtcAddNameExpression(program, k.encode()))
        options = (ctypes.c_char_p * 2)(f"-arch=sm_{arch}".encode(), b"-std=c++17")
        code = rtc.nvrtcCompileProgram(program, len(options), options)
        if code:
            check(rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)))
            log = ctypes.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(program, log))
            print(log.value.decode(errors="replace"), file=sys.stderr)
            check(code)
        check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, binary))
        lowered = {}
        for k in KERNELS:
            name = ctypes.c_char_p()
            check(rtc.nvrtcGetLoweredName(program, k.encode(), ctypes.byref(name)))
            lowered[k] = name.value
        return binary, lowered
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))


class Library:
    """The functions of libband.so. Each returns 0, or the driver's error code."""

    def __init__(self):
        torch.cuda.init()
        major, minor = torch.cuda.get_device_capability(0)
        if major < 8:
            raise RuntimeError(f"needs an NVIDIA card with architecture 8.0 (RTX 30 / A100) or newer, found {major}.{minor}")
        self.cu = ctypes.CDLL("nvcuda.dll" if WINDOWS else "libcuda.so.1")
        self.cu.cuLaunchKernel.argtypes = [P, I, I, I, I, I, I, I, P, P, P]
        self.cu.cuModuleGetFunction.argtypes = [P, P, ctypes.c_char_p]
        self.cu.cuModuleLoadData.argtypes = [P, P]
        self.cu.cuCtxSetCurrent.argtypes = [P]
        self.cu.cuCtxGetCurrent.argtypes = [P]
        self.context, device = P(), I()      # the context PyTorch uses too
        self._need(self.cu.cuDeviceGet(ctypes.byref(device), 0))
        self._need(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.context), device))
        self._enter()
        binary, names = compile_kernels(f"{major}{minor}")
        self.module, self.f = P(), {}
        self._need(self.cu.cuModuleLoadData(ctypes.byref(self.module), binary))
        for k, name in names.items():
            self.f[k] = P()
            self._need(self.cu.cuModuleGetFunction(ctypes.byref(self.f[k]), self.module, name))

    def _need(self, code):
        if code:
            raise RuntimeError(f"graphics driver error {code} while preparing the band kernels")

    def _enter(self):
        """A thread that has not used the card yet has no context."""
        now = P()
        self._need(self.cu.cuCtxGetCurrent(ctypes.byref(now)))
        if now.value != self.context.value:
            self._need(self.cu.cuCtxSetCurrent(self.context))

    def _start(self, stream, launches):
        """launches: (kernel, blocks x, blocks y, threads, addresses of the arguments)"""
        self._enter()
        for name, x, y, threads, args in launches:
            code = self.cu.cuLaunchKernel(self.f[name], x, y, 1, threads, 1, 1, 0, stream, (P * len(args))(*args), None)
            if code:
                print(f"band_moe: driver error {code} in {name}", file=sys.stderr)
                return code
        return 0

    def band_decode(self, layer, call, stream):
        c = _Call.from_address(call)
        slots = c.m * c.topk
        both = (layer, call)
        return self._start(stream, (("kR", c.m, 1, 512, (call,)), ("kA", slots * 2 * 4 * KS, 1, 256, both),
                                    ("kB", slots * 4 * NS, 1, 256, both), ("kO", H // 256, c.m, 256, both)))

    def band_dense(self, layer, experts, n, out, stream):
        a, b = P(experts), P(out)
        return self._start(stream, (("kD", n * 12 * 8, 1, 256, (layer, ctypes.addressof(a), ctypes.addressof(b))),))

    def band_rotate(self, x, signs, out, m, stream):
        values = [P(x), P(signs), P(out)]
        return self._start(stream, (("kRh", m, 1, 512, [ctypes.addressof(v) for v in values]),))

    def band_prompt(self, layer, call, stream):
        c = _Prompt.from_address(call)
        both = (layer, call)
        launches = [("kPA", c.nchunk * 8, 1, 256, both), ("kPH", c.nchunk, 1, 256, both), ("kPB", c.nchunk * 16, 1, 256, both)]
        parts = []      # keeps the copies alive until the launches are done
        for m in range(0, c.m, 32768):
            q = _Prompt.from_buffer_copy(c)
            q.inv += 4 * m * c.topk
            q.out += 4 * m * H
            if q.add:
                q.add += 4 * m * H
            if q.zg:
                q.zg += 4 * m
            parts.append(q)
            launches.append(("kPG", H // 256, min(c.m - m, 32768), 256, (ctypes.addressof(q),)))
        return self._start(stream, launches)


if __name__ == "__main__":
    for version in sys.argv[1:]:
        code, _ = compile_kernels(version.replace(".", ""))
        print(f"KERNELS OK for architecture {version}: {len(code)} bytes")
