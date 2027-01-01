"""Speed and memory: python examples/bench.py MODEL_DIR [--context 8192]

Plain speed: 512 random tokens in, 128 out, the mean of 3 runs after a warm-up, guess-ahead off.
Guess-ahead depends on the text, so time that with your own prompts."""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from band_moe.load import load      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--experts", help="1.5bit or 2bit; only needed when both were downloaded")
ap.add_argument("--experts-on-card", default="auto", help="GiB of card memory for the experts, auto or all; the rest waits in system memory")
ap.add_argument("--context", type=int, default=8192)
a = ap.parse_args()
generator, tokenizer, _ = load(a.model, a.experts, a.context, guess_ahead=False, experts_on_card=a.experts_on_card)
import torch        # noqa: E402
from exllamav3 import Job       # noqa: E402
from exllamav3.generator.sampler import ArgmaxSampler       # noqa: E402

torch.manual_seed(0)
read, write = [], []
for i in range(4):
    ids = torch.randint(1000, 100000, (1, 512))
    generator.enqueue(Job(input_ids=ids, max_new_tokens=128, sampler=ArgmaxSampler()))
    while generator.num_remaining_jobs():
        for r in generator.iterate():
            if r.get("eos") and i:
                read.append(512 / r["time_prefill"])
                write.append(r["new_tokens"] / r["time_generate"])
mem = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
mine = [x.split(",")[1].strip() for x in mem.splitlines() if x.split(",")[0].strip() == str(os.getpid())]
mine = f"{int(mine[0]) / 1024:.2f} GiB" if mine and mine[0].isdigit() else "unknown"      # Windows and WSL do not tell
print(f"writing {sum(write) / 3:.1f} tokens/s, reading {sum(read) / 3:.0f} tokens/s, context {a.context}, "
      f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB in PyTorch, {mine} for the process")
