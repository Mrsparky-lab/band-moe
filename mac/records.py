"""Band layer (numpy dict, see FORMAT.md) -> the fixed-size expert records our llama.cpp patch reads."""
import ast
import os

import numpy as np

RECORD = np.dtype([("off", "<u4", 12), ("rng", "<f4", 12), ("go", "<f4", 11), ("k2", "u1", 12), ("cs", "u1", (2, 128)),
                   ("cs_d", "u1", 32), ("rs", "u1", (2, 512)), ("rs_d", "u1", 2048)])
assert RECORD.itemsize == 3512


def records(layer):
    """-> int8 [experts, 3512]. off counts 32-bit words in the layer's trellis."""
    n = len(layer["k2"])
    r = np.zeros(n, RECORD)
    size = layer["k2"].astype(np.int64).reshape(-1) * 4096
    r["off"] = (np.cumsum(size) - size).reshape(n, 12)
    r["rng"], r["go"], r["k2"] = layer["rng"].reshape(n, 12), layer["go"][None], layer["k2"]
    r["cs"][:, 0], r["cs"][:, 1], r["cs_d"] = layer["cs_g"], layer["cs_u"], layer["cs_d"]
    r["rs"][:, 0], r["rs"][:, 1], r["rs_d"] = layer["rs_g"], layer["rs_u"], layer["rs_d"]
    return np.frombuffer(r.tobytes(), np.int8).reshape(n, 3512)


def signs():
    """The 2,048 input signs from band_moe/format.py, without importing PyTorch."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "band_moe", "format.py")
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SIGN_BITS":
            raw = bytes.fromhex(ast.literal_eval(node.value.args[0]))
            return np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").astype(np.float32) * 2 - 1
    raise RuntimeError("SIGN_BITS not found")
