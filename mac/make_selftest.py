"""Writes selftest.gguf from tests/sample.safetensors. For developers: needs PyTorch and llama.cpp's gguf package.

    PYTHONPATH=llama.cpp/gguf-py python make_selftest.py"""
import os
import sys

import gguf
import numpy as np
import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from band_moe import format as fmt      # noqa: E402
from records import records, signs      # noqa: E402

TOKENS, K = 72, 8
layer = {k: v for k, v in load_file(os.path.join(HERE, "..", "tests", "sample.safetensors")).items() if not k.startswith("expected_")}
assert np.array_equal(signs(), fmt.signs().numpy())
g = torch.Generator().manual_seed(5)
x = (torch.randn(TOKENS, 2048, generator=g) * 8).round() / 8
sel = torch.randint(0, 2, (TOKENS, K), generator=g)
weight = torch.softmax(torch.randn(TOKENS, K, generator=g), -1)
gate, up, down = (m.double() for m in fmt.decode(layer, [0, 1]))
xr = x.double() @ fmt.rotation().double()
y = torch.stack([fmt.expert_forward(xr, gate[e], up[e], down[e]) for e in (0, 1)], 1)
out = (y[torch.arange(TOKENS)[:, None], sel] * weight.double()[:, :, None]).sum(1).float()
w = gguf.GGUFWriter(os.path.join(HERE, "selftest.gguf"), "band-selftest")
w.add_tensor("trellis", layer["trellis"].numpy().view(np.int32))
w.add_tensor("side", records({k: v.numpy() for k, v in layer.items()}))
w.add_tensor("sign", signs())
w.add_tensor("x", x.numpy())
w.add_tensor("sel", sel.int().numpy())
w.add_tensor("weight", weight.numpy())
w.add_tensor("out", out.numpy())
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
