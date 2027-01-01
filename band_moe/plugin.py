"""ExLlamaV3 plug-in: replaces the routed experts of Qwen4-35B-A3B with experts in the band format.

    import band_moe
    band_moe.install()                          # before the model is created; on a small card: install(experts_on_card=5.9)
    model = exllamav3.Model.from_config(...)    # as usual

The experts are found by themselves in a subfolder band-1.5bit, band-2bit, ... of the model folder. With more than one
of them, choose: band_moe.install("2bit"), or BAND_MOE_EXPERTS=2bit. A path to any other pack folder works too. Everything else (routing, shared expert, attention,
cache, sampling) stays ExLlamaV3's. Tested with ExLlamaV3 1.7.6 only.
"""
import os
import re

import torch

from . import format as fmt
from . import kernels, split

MAX_FEW = 8         # up to this many tokens use the writing path, more use the prompt path; read when a layer is loaded
_experts = None
_split = {"wanted": "all", "context": 40960, "guess_ahead": True}
_installed = False


def pack_directory(model_dir, experts=None):
    """Folder with the experts to use, or None if the model has none in the band format."""
    experts = experts or _experts or os.environ.get("BAND_MOE_EXPERTS")
    if experts:
        for path in (os.path.join(model_dir, f"band-{experts}"), os.path.expanduser(experts)):
            if os.path.isdir(path) and fmt.layers_in(path):
                return path
        raise FileNotFoundError(f"no experts called {experts!r} in {model_dir}, and no such pack folder")
    found = [d for d in sorted(os.listdir(model_dir)) if d.startswith("band-") and os.path.isdir(os.path.join(model_dir, d))
             and fmt.layers_in(os.path.join(model_dir, d))]
    if len(found) > 1:
        raise RuntimeError(f"{model_dir} holds {' and '.join(found)}: choose one, for example install({found[0][5:]!r})")
    return os.path.join(model_dir, found[0]) if found else None


def packed_bytes(directory):
    """Bytes of packed weights per layer."""
    from safetensors import safe_open
    sizes = []
    for n in fmt.layers_in(directory):
        with safe_open(fmt.layer_file(directory, n), "pt") as f:
            sizes.append(f.get_slice("trellis").get_shape()[0])
    return sizes


def store_of(model):
    """The split.Store of a loaded model, or None if all its experts are on the card."""
    return getattr(model.config, "band_store", None)


def install(experts=None, experts_on_card=None, context=40960, guess_ahead=True):
    """experts_on_card: "all" (default), GiB of card memory for the experts, or "auto" to use what is free. The rest then waits in
    system memory. context and guess_ahead only help "auto" to leave enough room for them."""
    global _experts, _installed
    _experts = experts or _experts
    if experts_on_card is not None:
        _split.update(wanted=experts_on_card, context=context, guess_ahead=guess_ahead)
    if _installed:
        return
    _installed = True

    from importlib.metadata import version
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from safetensors.torch import load_file
    if version("exllamav3").split("+")[0] != "1.7.6":
        print(f" !! band_moe was tested with ExLlamaV3 1.7.6, this is {version('exllamav3')}")

    base_init, base_load, base_unload, base_forward = (
        BlockSparseMLP.__init__, BlockSparseMLP.load_local, BlockSparseMLP.unload, BlockSparseMLP.forward)

    def __init__(self, config, key, *args, **kwargs):
        base_init(self, config, key, *args, **kwargs)
        self.band_file = None
        m = re.search(r"language_model\.layers\.(\d+)\.mlp$", key)
        if not m or "mtp" in key:
            return
        directory = pack_directory(config.directory)
        if directory is None:
            return
        self.band_file = fmt.layer_file(directory, int(m.group(1)))
        if self.band_file is None:
            raise FileNotFoundError(f"{directory} has no file for layer {m.group(1)}")
        # never load the EXL3 experts (the released model folder does not even contain them)
        kept = [x for x in self.modules if ".mlp.experts." not in (x.key or "")]
        if len(self.modules) - len(kept) != 3 * fmt.EXPERTS:
            raise RuntimeError(f"{key}: not the expert layout of Qwen4-35B-A3B, or an untested ExLlamaV3 version")
        self.modules = kept

    def load_local(self, **kwargs):
        if self.band_file is None:
            return base_load(self, **kwargs)
        if torch.device(self.device) != torch.device("cuda:0"):
            raise RuntimeError("band_moe runs on one GPU only (cuda:0)")
        config, number = self.config, int(re.search(r"layers\.(\d+)\.mlp$", self.key).group(1))
        if not hasattr(config, "band_store"):       # first layer: decide where the experts go
            free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
            sizes = split.plan(packed_bytes(os.path.dirname(self.band_file)), _split["wanted"], free, _split["context"], _split["guess_ahead"])
            config.band_store = split.Store(*sizes) if sizes else None
        store = config.band_store
        if store is None:
            self.band = kernels.Layer(load_file(self.band_file))
        else:
            self.band = split.Layer(load_file(self.band_file), store, number)
            if len(store.space.layers) == len(fmt.layers_in(os.path.dirname(self.band_file))):
                store.fill()
        self.band_out = torch.empty(MAX_FEW, 2048, device="cuda")
        self.bc, self.support_quant_paths, self.is_quantized = None, False, False

    def unload(self):
        self.band = self.band_out = None
        if self.band_file is not None and hasattr(self.config, "band_store"):
            del self.config.band_store
        return base_unload(self)

    def forward(self, x, params, out_dtype=None):
        if self.band_file is None:
            return base_forward(self, x, params, out_dtype)
        y = x.reshape(-1, 2048)
        m = y.shape[0]
        sel, weight = self.routing_fn(m, self.routing_cfg, y, params)
        shared = self.shared_experts.forward(x, params).float().contiguous()
        gate = self.shared_gate.forward(x, params).float().contiguous()
        args = (y.contiguous(), sel.contiguous(), weight.contiguous())
        if m <= len(self.band_out):
            out = self.band.generate(*args, self.band_out[:m], shared, gate)
        else:
            out = self.band.prompt(*args, shared, gate)
        out = out.view(x.shape)
        return out if out_dtype is None else out.to(out_dtype)

    BlockSparseMLP.__init__ = __init__
    BlockSparseMLP.load_local = load_local
    BlockSparseMLP.unload = unload
    BlockSparseMLP.forward = forward
