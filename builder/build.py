"""Build a pack: python builder/build.py --model QWEN4_BF16_DIR --recipe builder/recipes/band15W.json --out PACK_DIR

Resumable: a layer that is already in PACK_DIR is skipped. About 45 seconds a layer and 49 GiB of
GPU memory on a DGX Spark; the quantiser works on a whole layer at once and does not fit smaller cards."""
import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

import quantize as Q
from calibration import LayerData

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="folder of Qwen/Qwen4-35B-A3B (BF16 safetensors)")
ap.add_argument("--recipe", required=True)
ap.add_argument("--calibration", default=".", help="folder that holds the recorded activations named in the recipe")
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="0-39")
a = ap.parse_args()

recipe = json.load(open(a.recipe))
sources = [{**s, "dir": os.path.join(a.calibration, s["dir"])} for s in recipe["sources"]]
layers = []
for part in a.layers.split(","):
    lo, _, hi = part.partition("-")
    layers += range(int(lo), int(hi or lo) + 1)
os.makedirs(a.out, exist_ok=True)
rotation = Q.fmt.rotation(Q.DEV)
for n in layers:
    path = os.path.join(a.out, f"layer-{n:02d}.safetensors")
    if os.path.exists(path):
        continue
    t = time.time()
    data = LayerData(a.model, n, sources, recipe["mix"], rotation)
    layer, coded, original = Q.quantize_layer(data, recipe["bits_per_layer"][n], rotation)
    if not Q.check(layer, coded):
        raise RuntimeError(f"layer {n}: the packed bits do not decode to the coded weights")
    bits, side = Q.fmt.bits_per_weight(layer)
    error = Q.held_out_error(data, coded, original)
    save_file({k: v.contiguous().cpu() for k, v in layer.items()}, path + ".tmp", metadata={"format": "band", "version": "1"})
    os.replace(path + ".tmp", path)
    print(json.dumps({"layer": n, "bits": round(bits, 4), "side": round(side, 4),
                      "held_out_error": [round(e, 5) for e in error], "seconds": round(time.time() - t, 1)}), flush=True)
    del data, layer, coded, original
    torch.cuda.empty_cache()
