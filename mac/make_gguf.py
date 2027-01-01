"""Makes the Mac model file from a band pack. Only needed to make new files; the released ones are ready to use.

    python mac/make_gguf.py --pack MODEL/band-2bit --out Qwen4-35B-A3B-band-2bit-00001-of-00002.gguf [--shared Q8_0.gguf]

The experts come from the pack; everything else, at 8 bits, from unsloth's Q8_0 GGUF. Without --shared only the 3.1 GB that are
needed are downloaded from it. The word table is unsloth's file UD-IQ2_XXS/...-00002-of-00002.gguf, unchanged: put it next to
the new file under the same name with 00002."""
import argparse
import os
import re
import sys
import tempfile
import urllib.request

import numpy as np
from safetensors.numpy import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "llama.cpp", "gguf-py")]
import gguf                             # noqa: E402
from records import records, signs      # noqa: E402

COMMIT = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
URL = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{COMMIT}/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
SIZE, HEADER = 38232743776, 64 << 20
EXPERTS = re.compile(r"blk\.\d+\.ffn_(gate|up|down|gate_up)_exps|blk\.40\.")      # blk.40 is the MTP head, not used here


def fetch(f, start, length):
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError("the server ignored the byte range")
        f.seek(start)
        while block := r.read(1 << 22):
            f.write(block)
            length -= len(block)
    if length:
        raise RuntimeError("incomplete download")


def shared_file(folder):
    """A sparse copy of the public file that holds its header and the tensors we need."""
    path = os.path.join(folder, "shared.gguf")
    with open(path, "wb") as f:
        f.truncate(SIZE)
        fetch(f, 0, HEADER)
    need = sorted((int(t.data_offset), int(t.n_bytes)) for t in gguf.GGUFReader(path).tensors if not EXPERTS.match(t.name))
    runs = []
    for start, length in need:
        if runs and start - sum(runs[-1]) < 1 << 20:
            runs[-1][1] = start + length - runs[-1][0]
        else:
            runs.append([start, length])
    with open(path, "r+b") as f:
        for i, (start, length) in enumerate(runs):
            fetch(f, start, length)
            print(f"\rdownloading the shared weights: {i + 1} of {len(runs)} pieces", end="", file=sys.stderr)
    print(file=sys.stderr)
    return path


ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shared", help="local copy of unsloth's Q8_0 GGUF, first part")
a = ap.parse_args()
if not a.out.endswith("-00001-of-00002.gguf"):
    sys.exit("--out must end in -00001-of-00002.gguf")

with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.out))) as tmp:
    base = gguf.GGUFReader(a.shared or shared_file(tmp))
    keep = [t for t in base.tensors if not EXPERTS.match(t.name)]
    w = gguf.GGUFWriter(a.out + ".tmp", base.fields["general.architecture"].contents())
    for key, field in base.fields.items():
        if key.startswith(("GGUF.", "split.", "quantize.")) or key in ("general.architecture", "general.name", "general.file_type"):
            continue
        kind = field.types[0]
        w.add_key_value(key, field.contents(), kind, field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
    w.add_name("Qwen4-35B-A3B, experts in the band format")
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", len(keep) + 3 * 40 + 1)
    for t in keep:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
    layers = [os.path.join(a.pack, f"layer-{n:02d}.safetensors") for n in range(40)]
    words = []
    for n, path in enumerate(layers):
        words.append(load_file(path)["trellis"].nbytes // 4)
        w.add_tensor_info(f"blk.{n}.ffn_band.trellis", (words[n],), np.dtype(np.int32), words[n] * 4)
        w.add_tensor_info(f"blk.{n}.ffn_band.side", (256, 3512), np.dtype(np.int8), 256 * 3512)
        w.add_tensor_info(f"blk.{n}.ffn_band.sign", (2048,), np.dtype(np.float32), 8192)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in keep:
        w.write_tensor_data(np.asarray(t.data))
    for path in layers:
        layer = load_file(path)
        w.write_tensor_data(layer["trellis"].view(np.int32))
        w.write_tensor_data(records(layer))
        w.write_tensor_data(signs())
    w.close()
    os.replace(a.out + ".tmp", a.out)
print(f"wrote {a.out}, {os.path.getsize(a.out) / 1e9:.2f} GB: {len(keep)} shared tensors and 40 layers of experts")
