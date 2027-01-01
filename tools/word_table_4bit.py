"""Swap the model's 20.8 GB word table (n-gram embedding, 8 bits) for a 10.6 GB one at 4 bits:

    python tools/word_table_4bit.py model              fetch the 4-bit table, check it, put it in place
    python tools/word_table_4bit.py model --keep       the same, but keep the 8-bit one as ngram_embedding-8bit.safetensors

The 4-bit file is not ours. It was made by Mia-AiLab for their own EXL3 version of the same model, Apache 2.0:
https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB. We fetch one fixed version of it and compare its checksum.
If you have not downloaded the model yet, leave our table out: hf download ... --exclude "ngram_embedding.safetensors"

Instead of their file you can make your own from the original model (41 GB for the table alone) with ExLlamaV3:
    python third_party/exllamav3/util/convert_ngram.py -i ORIGINAL_MODEL -o model/ngram_embedding.safetensors -ngb 4 -d 0
"""
import argparse
import hashlib
import json
import os
import struct
import sys

REPO, REVISION, NAME = "Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB", "197e5d7b1bab34a7eccf071c507049b6544d4e54", "ngram_embedding.safetensors"
SIZE, SHA256 = 10560262040, "5d22d2e0b3000ca2e34f549eae0272a694dceb6b70fe0e222cb0d6c5e668d1e3"


def header(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def small_tensors(path):
    """Everything except the rows and the offsets that go with them: these decide which row belongs to which words."""
    h, base = header(path)
    with open(path, "rb") as f:
        out = {}
        for k, v in h.items():
            if k != "__metadata__" and not k.endswith(("trellis", "head_bias")):
                f.seek(base + v["data_offsets"][0])
                out[k] = f.read(v["data_offsets"][1] - v["data_offsets"][0])
    return out


def bits(path):
    h, _ = header(path)
    width = next(v["shape"][1] for k, v in h.items() if k.endswith("trellis"))
    return (width - 1) * 16 // 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--keep", action="store_true", help="keep the 8-bit table beside it")
    a = ap.parse_args()
    table = os.path.join(a.model, NAME)
    if os.path.exists(table) and bits(table) == 4:
        print("the table here already has 4 bits")
        return
    from huggingface_hub import hf_hub_download
    folder = os.path.join(a.model, "word-table-4bit")
    new = hf_hub_download(REPO, NAME, revision=REVISION, local_dir=folder)
    digest = hashlib.sha256()
    with open(new, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    if os.path.getsize(new) != SIZE or digest.hexdigest() != SHA256:
        sys.exit(f"{new} is not the file we tested: delete it and try again")
    if os.path.exists(table):
        if small_tensors(table) != small_tensors(new):
            sys.exit("this table belongs to another model; nothing was changed")
        if a.keep:
            os.replace(table, os.path.join(os.path.dirname(os.path.abspath(a.model)), "ngram_embedding-8bit.safetensors"))
    os.replace(new, table)
    print(f"done: {table} now has {bits(table)} bits. You can delete the empty folder {folder}")


if __name__ == "__main__":
    main()
