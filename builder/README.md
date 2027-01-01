# Building a pack

You need this only to make new packs, not to run the released one. It has run on one machine, a DGX Spark with 128 GB.

1. **Original weights:** `hf download Qwen/Qwen4-35B-A3B --local-dir qwen4-bf16`
2. **Recorded activations.** The quantiser needs the inputs that reach every expert layer on ordinary text. We recorded them with
   a 4-bit GGUF of the same model (`unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL) in llama.cpp at commit `836b3d2`:

   ```
   python builder/capture/imatrix_dump_patch.py llama.cpp/tools/imatrix/imatrix.cpp     # then build llama-imatrix
   mkdir -p calibration/wiki-code
   BAND_DUMP_DIR=calibration/wiki-code llama-imatrix -m MODEL.gguf -f wiki-code.txt -c 512 -b 512 -ub 512 --chunks 240 -ngl 99 \
       --parse-special -o /dev/null
   ```

   Expect about 4 KB a token and layer: 20 GB for 125,000 tokens. `capture/keep_tokens.py` keeps only chosen tokens.
3. **Encoder:** `builder/encoder/build.sh third_party/exllamav3`
4. **Build:** `python builder/build.py --model qwen4-bf16 --calibration calibration --recipe builder/recipes/band15W.json --out pack`. About 45 seconds a layer and 49 GiB of GPU
   memory. Rebuilding a layer from the same recordings gave us exactly the same file, bit for bit (checked for one layer of each build).

`recipes/band15W.json` and `recipes/band2W.json` are the recipes of the released builds: which kinds of text, how often each counts, and the bit budget of
each layer (1.05 bits in the first layers, up to 1.85 in layer 28; 0.5 more everywhere for the 2-bit build). The budgets were measured: we raised one group of 8 layers
from 1.5 to 2.0 bits at a time and looked at how much the model's damage fell.

**Our text is not included.** What it was made of:

| source | counts | text |
|---|---|---|
| wiki-code | 3 | half WikiText-103, training part, and half source code of the Python standard library |
| broad | 1 | ExLlamaV3's own calibration files: web, technical, multilingual, code, short stories |
| chats | 2 | questions from OASST1 and MBPP's training part, answered by the 16-bit Qwen4-35B-A3B |
| languages | 2 | Swift, Kotlin, TypeScript and Rust tasks, answered by the 16-bit model; the tasks are its own, MBPP's training part and its Swift version from MultiPL-E |
| notes | 1 | only the thinking notes of the 16-bit model |

With other text you get another pack. Quality depends on it: in our tests, adding the "notes" source cut the damage to thinking
text by 35%.
