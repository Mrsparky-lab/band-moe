# band-moe: Qwen4-35B-A3B with 1.5-bit or 2-bit experts

A file format for the experts of a mixture-of-experts model, a fast CUDA reader that plugs into
[ExLlamaV3](https://github.com/turboderp-org/exllamav3), and the tool that builds the files.

Instead of squeezing every expert equally, it gives each quarter of each expert matrix its own rate, from 0 to 5 bits. Experts
and neurons that are used more get more.

**Models:** [huggingface.co/MrSparkyllm/Qwen4-35B-A3B-band](https://huggingface.co/MrSparkyllm/Qwen4-35B-A3B-band)

This is version 0.1 of a hobby project. The work is done with the assistance of Claude, which runs a lot of the experiments.
**[Help is welcome](CONTRIBUTING.md)**, and that page also lists the known issues.

## Which one to take

| your card | take | GPU memory | download |
|---|---|---|---|
| 16 GB or more | **2 bits** | 11.3 GiB plus context | 32 GB |
| 12 GB | **1.5 bits** | 9.4 GiB plus context | 30 GB |
| 32 GB or more | neither: a 4-bit file is better on first tries | | |

The 1.5-bit build is for small memory and makes more mistakes: see the results. At 2 bits,
[turboderp's EXL3 files](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) are a good alternative, and they need no extra reader.

## What you need

- Linux and an NVIDIA card of the RTX 30 series or newer. Tested: RTX 3060 12 GB (x86) and DGX Spark (ARM). Nothing else yet.
- GPU memory of the 1.5-bit build on the 3060: 9.6 GiB with 8k tokens of context, 10.2 with 32k, 10.9 with 64k. 96k does not fit in 12 GB.
  With guess-ahead and 40k of context it takes 11.0 GiB, so the card is nearly full then.
  The 2-bit build takes 1.9 GiB more: 11.6 GiB with 8k on the Spark. We have not tried it on a 12 GB card; EXL3 files of that size did not fit on ours.
- **30 to 32 GB of disk.** 20.8 GB of that is the model's word table (its n-gram embedding), which stays on the SSD and is read as needed.
  Use an SSD.
- An NVIDIA driver of version 580 or newer, Python 3.12 to 3.14, git and a C++ compiler. On Ubuntu:
  `sudo apt install git build-essential python3-dev python3-venv`. The installer fetches NVIDIA's compiler itself.

## Install and run

```
git clone https://github.com/Mrsparky-lab/band-moe && cd band-moe
./install.sh                          # 5 to 11 minutes here: makes .venv, compiles ExLlamaV3 1.7.6 and our kernels, runs the self-test
source .venv/bin/activate
hf download MrSparkyllm/Qwen4-35B-A3B-band --exclude "band-1.5bit/*" --local-dir model      # the 2-bit build
# for the 1.5-bit build, exclude "band-2bit/*" instead

python examples/chat.py model                       # chat in the terminal
python examples/server.py model --port 8080         # OpenAI-style server on this machine only
```

In your own ExLlamaV3 code, two lines are enough: `import band_moe; band_moe.install()` before you create the model. The
experts are found by themselves. If you downloaded both builds, choose: `band_moe.install("2bit")`, or `--experts 2bit` in the examples.

Guess-ahead (speculative decoding with the model's own MTP head) is on in the examples. `--no-guess-ahead` turns it off.

To check an installation: `python tests/selftest.py` takes seconds, `python tests/selftest.py --pack model/band-2bit` checks the downloaded
experts, and `tests/humaneval.py` repeats our small coding test.

**Careful with the coding test:** its `grade` step runs code written by the model on your machine, with a 15-second limit but no sandbox. Use a
container or a spare account. It runs nothing until you add `--run-generated-code`.

## Results

Measured by us, 30 December 2026 to 1 January 2027. "EXL3" is turboderp's `2.17bpw_h3_ng8` file, whose experts measure 2.04 bits.

| | **our 1.5 bits** | **our 2 bits** | EXL3 | 4-bit | runs |
|---|---|---|---|---|---|
| bits per expert weight, everything counted | 1.50 | 2.00 | 2.04 | 5.31 | |
| size of the experts | 6.0 GB | 8.1 GB | 8.2 GB | 21.4 GB | |
| HumanEval, 164 problems, thinking off | 152 | 154 | 150 | 151 | 1 |
| MBPP, 500 problems, thinking off | 359 | 376 | 366 | 371 (hosted) | 1 |
| MBPP, 500 problems, thinking low | 427 | 439 | 433 | not run | 1 |
| 17 private app tasks, first try | 5.6 | 7.8 | 4.8 | 9.0 (hosted) | 9, 9, 9, 5 |
| the same after two repair rounds and a fresh start | 13.3 | 15.2 | 13.2 | 15.8 (hosted) | 6, 6, 6, 5 |
| **the same, and also passing tests the model never saw** (provisional, fewer rounds) | **12.0** | **13.7** | **10.3** | **13.8** (hosted) | 3, 3, 3, 5 |
| drift from the 4-bit model on code / on Wikipedia (KL, lower is better) | 0.149 / 0.385 | 0.101 / 0.250 | 0.157 / 0.268 | 0 | 1 |

With a cheaper repair method, the 2-bit build solved 16, 16 and 15 of the 17 app tasks on the visible tests (15.7 on average) with about 30% less text. That
is three runs, so promising rather than proven.

**How to read this**

- **The repaired scores are too high, for every build.** While repairing, the model sees the results of the same tests that score it, and those tests miss
  some mistakes. So Claude wrote a second set from the task descriptions alone, which the model never sees: about one in six
  solved tasks fails them. The row with hidden tests is the
  honest one. It is provisional: it rests on three rounds for all but the 4-bit model, which were lucky ones for the 1.5-bit build and EXL3, and a fuller
  count is under way.
  Thanks to u/Standard_Curve6932 on Reddit, whose question led to this.
- **The 1.5-bit build is for small memory.** With repairs it is about 2.5 tasks behind the 4-bit model on the visible tests (95% range 0.9 to 4.2).
  With the hidden tests it is 1.8 behind, a gap that could still be luck (-0.3 to 4.0).
- **If 2 bits fit, use 2 bits.** On first tries the 2-bit build solved 2.2 more of the 17 tasks than the 1.5-bit one (0.7 to 3.8). With repairs and hidden tests it
  looks level with the 4-bit model, but that is not proven: the range is about 2.5 tasks either way. With thinking on, two 2-bit builds of ours solved 4 in
  100 more problems than three 1.5-bit builds (2.3 to 6.2).
- **Against EXL3.** The 2-bit build, at nearly the same size, solved 3.0 more of the app tasks on the first try (1.6 to 4.4) and 2.0 more with
  repairs (0.2 to 3.8). With hidden tests it is 3.3 ahead, just short of certain (0.0 to 6.7). On the coding problems no difference is larger than chance can explain. The same goes for everything the 1.5-bit
  build solved against EXL3. On Wikipedia text that build is clearly further from the 4-bit model than EXL3, and what you gain is 2 GB of memory.
- **HumanEval is too easy** to separate these builds. We list it because everyone knows it.
- **The app tasks** are 17 small programs of our own. They are private, so nobody can rerun them. Single runs of the same model differ by up to 6 tasks.
  All app runs had thinking on low and guess-ahead on.
- **The coding problems and the drift were measured in llama.cpp with 8-bit weights outside the experts.** The download has turboderp's smaller
  versions of those parts. The app tasks and the Spark speeds below were measured with the files in the download.
  HumanEval repeated with the released files and this reader on the Spark: 1.5 bits 150 of 164 with guess-ahead and 147 without; 2 bits 150 with guess-ahead.
- MBPP's training part was used for tuning. Three of its 500 test problems also have a twin there.
- **Two things flatter our builds a little.** We chose the 1.5-bit one from several variants partly by these scores (HumanEval and half of the MBPP problems with thinking). And
  the bit budget of each layer was set with the same code and Wikipedia texts the drift is measured on.
- "Hosted" is a 4-bit version on a paid service, not the same file as the 4-bit model we measured drift against.

**Speed, tokens a second**

| machine | | 1.5 bits | 2 bits | EXL3 |
|---|---|---|---|---|
| DGX Spark | writing | 72 | 70 | **76** |
| | reading a 512-token prompt | 1,618 | 1,554 | **1,777** |
| | GPU memory | **9.4 GiB** | 11.3 GiB | 11.2 GiB |
| RTX 3060 12 GB | writing | **88** | not tried | 85 |
| | writing with guess-ahead: code / prose / mixed | 169 / 106 / 134 | not tried | **193 / 115 / 144** |

On the 3060, EXL3 does not fit completely: 64 of the 256 experts per layer ran on the processor (a Ryzen 7 9800X3D). Even so it is faster
with guess-ahead on. Writing speeds on the 3060 are for the same 24 prompts in both engines, 500 tokens each at most; yours will vary. The first run after a
restart is slower (56 against 135 tokens a second for one answer), because the word table still has to come from the SSD.

## How it works

[FORMAT.md](FORMAT.md) describes the files fully enough to write another reader. In short: every expert matrix is rotated, its neurons
are sorted by importance, and each group of 128 neurons gets one of eight rates. The bits are a trellis code, the same kind EXL3
uses. The kernels decode 16 x 16 weights at a time in on-chip memory and never write unpacked experts to GPU memory.

Most ingredients are not ours. The trellis code comes from [QTIP](https://arxiv.org/abs/2406.11235) and, in this form, from ExLlamaV3; giving important experts
more bits has been done before. We found no earlier example of a separate rate for each quarter of an expert matrix, but our search was limited.

- `band_moe/` the decoder, the GPU kernels and the ExLlamaV3 plug-in
- `builder/` makes the files ([how](builder/README.md)); needs a much bigger GPU than running them
- `examples/`, `tests/`

## Later

1. **A reader for Apple chips.** It works here inside llama.cpp on one MacBook, but is not ready to share.
2. **Moving bits:** experts in current use are swapped for 2-bit copies from system memory while it writes. It helps on first tries; once repairs are
   allowed it gave us nothing extra (13.7 of 17 tasks on the visible tests, the same as plain 1.5 bits), so it is not urgent.

## Credits and licence

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, Apache 2.0.
- [turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3): everything in the model except the routed experts is his EXL3 version, Apache 2.0. ExLlamaV3, the engine, is his
  too, MIT.

Our code is Apache 2.0. See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
