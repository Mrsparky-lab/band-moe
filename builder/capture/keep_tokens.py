"""Keep only marked tokens of a recording: python keep_tokens.py RAW_DIR MASK.npy OUT_DIR

MASK has one value per token, 1 = keep. We used it for the "notes" source, where the model reads whole conversations
in 4,096-token contexts but only its thinking notes count. Appends, so several recordings can go into one folder."""
import os
import sys

import numpy as np

raw, mask, out = sys.argv[1:]
mask = np.load(mask).astype(bool)
os.makedirs(out, exist_ok=True)
for n in range(40):
    ids = np.fromfile(f"{raw}/L{n}.ids", dtype=np.int32).reshape(-1, 8)
    x = np.fromfile(f"{raw}/L{n}.x", dtype=np.float16).reshape(-1, 2048)
    assert len(ids) == len(x) == len(mask), (n, len(ids), len(x), len(mask))
    for data, ending in ((ids, "ids"), (x, "x")):
        with open(f"{out}/L{n}.{ending}", "ab") as f:
            data[mask].tofile(f)
print("kept", int(mask.sum()), "of", len(mask))
