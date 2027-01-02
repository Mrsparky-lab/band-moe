# band-moe: Qwen4-35B-A3B with 1.5-bit or 2-bit experts

[![installs and CPU checks](https://github.com/Mrsparky-lab/band-moe/actions/workflows/checks.yml/badge.svg?branch=main&event=push)](CONTRIBUTING.md#automatic-checks)

A file format for the experts of a mixture-of-experts model, fast readers for NVIDIA cards (in
[ExLlamaV3](https://github.com/turboderp-org/exllamav3)) and for Macs (in llama.cpp), and the tool that builds the files.

Instead of squeezing every expert equally, it gives each quarter of each expert matrix its own rate, from 0 to 5 bits. Experts
and neurons that are used more get more.

**Models:** [for NVIDIA cards](https://huggingface.co/MrSparkyllm/Qwen4-35B-A3B-band) and [for Macs](https://huggingface.co/MrSparkyllm/Qwen4-35B-A3B-band-GGUF)

This is version 0.2 of a hobby project ([what's new](CHANGELOG.md)). The work is done with the assistance of Claude, which runs a lot of the experiments.
**[Help is welcome](CONTRIBUTING.md)**, and that page also lists the known issues.
[What's next, and what we already tried](ROADMAP.md) is worth a look before you start on something.

## Which one to take

| your card or Mac | take | memory it uses | download |
|---|---|---|---|
| NVIDIA, 32 GB or more | neither: a 4-bit file, which did best on first tries | | |
| NVIDIA, 16 GB or more | **2 bits** | 11.3 GiB plus context | 22 GB |
| NVIDIA, 12 GB, and 16 GB of system memory or more | **2 bits**, [partly in system memory](#2-bits-on-a-12-gb-card) | fills the card | 22 GB |
| NVIDIA, 12 GB, and less system memory | **1.5 bits** | 9.4 GiB plus context | 20 GB |
| Mac with Apple silicon, 24 GB or more | **2 bits**, [Mac version](mac/README.md) | 13.6 GB with 32k of context | 24 GB |

We have tried it on an RTX 3060 12 GB, a DGX Spark and a MacBook M5 Max with 48 GB. The other rows are worked out from those.
The 1.5-bit build is for small memory and makes more mistakes: see the results. At 2 bits,
[turboderp's EXL3 files](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) are a good alternative, and they need no extra reader.

## What you need

- Linux and an NVIDIA card of the RTX 30 series or newer. Tested: RTX 3060 12 GB (x86) and DGX Spark (ARM). Nothing else yet.
  **On a Mac with Apple silicon, follow [mac/README.md](mac/README.md) instead.** It has its own files and installer.
  For Windows there are [instructions](WINDOWS.md), not yet tried with a graphics card.
- GPU memory of the 1.5-bit build on the 3060: 9.6 GiB with 8k tokens of context, 10.2 with 32k, 10.9 with 64k. At 96k a part
  of it has to wait in [system memory](#2-bits-on-a-12-gb-card).
  With guess-ahead and 40k of context it takes 11.0 GiB, so the card is nearly full then.
  The 2-bit build takes 1.9 GiB more: 11.6 GiB with 8k on the Spark. On a 12 GB card a part of it waits in system memory, see below.
- **20 to 22 GB of disk.** 10.6 GB of that is the model's word table (its n-gram embedding), which stays on the SSD and is read as needed.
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
python examples/server.py model --parallel 8        # several requests side by side, for test runs; all experts must fit on the card
```

In your own ExLlamaV3 code, two lines are enough: `import band_moe; band_moe.install()` before you create the model. The
experts are found by themselves. If you downloaded both builds, choose: `band_moe.install("2bit")`, or `--experts 2bit` in the examples.

Guess-ahead (speculative decoding with the model's own MTP head) is on in the examples. `--no-guess-ahead` turns it off.

**Several requests at once.** With `--parallel`, the requests share `--context`. Each reserves room for its prompt and its longest possible answer, and waits if that
isn't free. So set `max_tokens` in your requests: eight answers of up to 4,000 tokens fit in the normal 40,960, but only one of 24,000. When graphics memory is short,
the server lowers the number by itself and says so.

**A bigger word table, if you want it.** Since version 0.2 the download has a 4-bit word table, half the size of the 8-bit one before. To use the 8-bit table
(20.8 GB), fetch it over the other after the download:

```
hf download turboderp/Qwen4-35B-A3B-exl3 ngram_embedding.safetensors --revision 0fcc8bf5c263e5f2aceaee4057814d970ea4914f --local-dir model
```

Have you still got version 0.1? `python tools/word_table_4bit.py model` swaps your table for the smaller one.

To check an installation: `python tests/selftest.py` takes seconds, `python tests/selftest.py --pack model/band-2bit` checks the downloaded
experts, and `tests/humaneval.py` repeats our small coding test.

**Careful with the coding test:** its `grade` step runs code written by the model on your machine, with a 15-second limit but no sandbox. Use a
container or a spare account. It runs nothing until you add `--run-generated-code`.

## 2 bits on a 12 GB card

The 2-bit build does not fit whole on a 12 GB card, but each word needs only a few of the experts. So the ones in use stay on the card and the rest waits in
system memory. This happens by itself when the card is too small: nothing to set.

**The answers are the same as with everything on the card,** because the same bits reach the same kernels. We checked this on an RTX 3060: all 40 layers
gave bit for bit equal results, and so did 8,176 words of text with all experts, 5.9 GiB or 3 GiB of them on the card. HumanEval: 151 of 164 with guess-ahead, 150 without.

| RTX 3060 12 GB, 2 bits | tokens a second |
|---|---|
| writing | 77 to 81 (1.5 bits: 88) |
| writing with guess-ahead: code / prose / mixed | 147 / 97 / 112 (1.5 bits: 169 / 106 / 134) |
| reading a long prompt | 1,700 to 1,900 |
| longest context tried | 128k, with and without guess-ahead: 75 writing without it |

- **System memory:** about 10 GB for this program, so 16 GB is the least we'd try. Ours has 121 GB.
- **PCIe:** our card has a 4.0 x16 slot. We imitated slower ones by making every copy take longer: at a quarter of the speed it wrote 73 to 80 tokens a second
  without guess-ahead and 95 to 132 with it, at an eighth 67 to 78 without.
- **Changing the topic** costs little: 76 tokens a second or more in the first 100 words after a switch, without guess-ahead.
- **To set it yourself:** `--experts-on-card 5` keeps 5 GiB of experts on the card, `--experts-on-card all` never splits. In your own code:
  `band_moe.install("2bit", experts_on_card=5)`; there the default is `all`. If loading fails for lack of memory, give a smaller number or a shorter `--context`.
- With less on the card it still works: with 3 GiB our process took 8.0 GiB in all and wrote 68 to 75 tokens a second. We have not tried a real 8 GB card.

## Results

Measured by us, 30 December 2026 to 1 January 2027. "EXL3" is turboderp's `2.17bpw_h3_ng8` file, whose experts measure 2.04 bits.

| | **our 1.5 bits** | **our 2 bits** | EXL3 | 4-bit | runs |
|---|---|---|---|---|---|
| bits per expert weight, everything counted | 1.50 | 2.00 | 2.04 | 5.31 | |
| size of the experts | 6.0 GB | 8.1 GB | 8.2 GB | 21.4 GB | |
| HumanEval, 164 problems, thinking off | 152 | 154 | 150 | 151 | 1 |
| MBPP, 500 problems, thinking off | 359 | 376 | 366 | 371 (hosted) | 1 |
| MBPP, 500 problems, thinking low, normal settings | 424 | **440.5** | 425 | not run | 2 |
| the same: answers that never finished, lower is better | 48 | **37** | 47.5 | not run | 2 |
| MBPP, 500 problems, thinking low, greedy settings | 427 | 439 | 433 | not run | 1 |
| 17 private app tasks, first try | 5.6 | 7.8 | 4.8 | 9.0 (hosted) | 9, 9, 9, 5 |
| **also passing hidden tests** | **5.0** | **7.2** | **4.0** | **8.6** (hosted) | 9, 9, 9, 5 |
| the 17 tasks after two repair rounds and a fresh start | 13.3 | 15.2 | 13.2 | 15.8 (hosted) | 6, 6, 6, 5 |
| **also passing hidden tests** | **11.8** | **13.5** | **10.0** | **13.8** (hosted) | 6, 6, 6, 5 |
| drift from the 4-bit model on code / on Wikipedia (KL, lower is better) | 0.149 / 0.385 | 0.101 / 0.250 | 0.157 / 0.268 | 0 | 1 |

With a cheaper repair method and about 30% less text, the 2-bit build solved 15.7 of the 17 tasks, or 14.3 with the hidden tests (three rounds). Don't set that
against the 4-bit model's 13.8: it never had that method.

**How to read this**

- **The rows with hidden tests are the honest ones.** While repairing, the model sees the results of the same tests that score it, and those tests miss
  some mistakes. So Claude wrote a second set from the task descriptions alone, which the model never sees. Of 705 solved answers, 84% pass those too.
  Scores with repairs drop by 1.5 to 3.2 tasks, the 4-bit model's as well. Thanks to u/Standard_Curve6932 on Reddit, whose question led to this.
- **If 2 bits fit, use 2 bits.** With hidden tests, the 2-bit build is about level with the 4-bit model once repairs are allowed: 0.3 behind (95% range: 1.8
  behind to 1.3 ahead). On the first try it is 1.4 behind (3.5 behind to 0.8 ahead), which is not settled.
- **The 1.5-bit build is for small memory.** It is clearly behind the 4-bit model: by 3.6 tasks on the first try (1.6 to 5.5) and by 2.0 with repairs (0.2 to 3.9).
  The 2-bit build is 2.2 ahead of it on the first try (0.6 to 4.0); with repairs 1.7, which could still be luck (-0.5 to 4.2). On the 500
  problems at normal settings it solved 16.5 more (5 to 28) and left 11 fewer answers unfinished (3 to 19.5).
- **Against EXL3.** At nearly the same size, the 2-bit build is clearly ahead on the app tasks: by 3.2 on the first try (1.7 to 4.8) and by 3.5 with repairs (1.2
  to 5.7), hidden tests included. The 1.5-bit build is 1.0 and 1.8 ahead, which could be luck (-0.2 to 2.1 and -1.0 to 4.7). On the 500 public
  problems with thinking at normal settings, the 2-bit build solved 15.5 more than EXL3 (4 to 27), and the 1.5-bit build was level with EXL3 (12.5 behind to 10.5 ahead). On the other coding tests no difference between our builds and
  EXL3 is larger than chance can explain. On Wikipedia text the 1.5-bit build is clearly further from the 4-bit model than EXL3.
- **These are only 17 tasks.** The ranges come from resampling them and are not corrected for the many comparisons we made. The 4-bit model ran on a
  paid service, ours on our own machines. Claude wrote both the hidden tests and much of this project, and both sets of tests may miss the same mistakes.
- **HumanEval is too easy** to separate these builds. We list it because everyone knows it.
- **Normal settings** are temperature 1.0, top-p 0.95 and top-k 20, as in the app tasks. All other coding scores are greedy: always the likeliest token. Greedy settings
  can send a model round in circles. At normal settings, 1 of 1,000 answers was an endless loop with our 1.5 bits and none with the other two.
- **The app tasks** are 17 small programs of our own. They are private, so nobody can rerun them. Single runs of the same model differ by up to 6 tasks.
  All app runs had thinking on low and guess-ahead on.
- **The coding problems and the drift were measured in llama.cpp with 8-bit weights outside the experts.** The download has turboderp's smaller
  versions of those parts. The app tasks and the Spark speeds below were measured with the files in the download.
  HumanEval repeated with the released files and this reader on the Spark: 1.5 bits 150 of 164 with guess-ahead and 147 without; 2 bits 150 with guess-ahead.
- **All app-task scores were made with the 8-bit word table.** The 4-bit one that we ship now moves the model a little further from the 4-bit original. On text
  / code / thinking notes the drift changed by -0.2 / +1.9 / -0.5% at 1.5 bits and by +1.3 / +3.4 / -0.8% at 2 bits; on average +0.4 and +1.3%. Speed is the same.
  HumanEval with the small table: on the RTX 3060 148 of 164 at 1.5 bits and 152 at 2 bits, on the Spark 146 and 150. With the 8-bit table it was 150 and 150 to 151, a difference
  that single runs can't settle. So we compared the two tables on the 500 MBPP problems at 1.5 bits, three times each, on a MacBook: on average 422.3 solved with the small table
  and 421.7 with the 8-bit one. The difference is +0.7, with a 95% range of -8.7 to +10.0. By the rule we set beforehand that is no loss that matters, which for us meant 10 problems or more.
- **Our NVIDIA kernel had a mistake until 2 January 2027** ([details](CONTRIBUTING.md#known-issues)). Our scores on the app tasks were made before that. We repeated
  the 500 MBPP problems at normal settings with the fixed kernel: 440.5 after 439 at 2 bits and 424 after 430.5 at 1.5 bits, both within luck. EXL3, the 4-bit model and the llama.cpp scores are not affected.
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
| | 16 requests at once, all together | **403** | not tried | not tried |
| RTX 3060 12 GB | writing | **88** | 79 | 85 |
| | writing with guess-ahead: code / prose / mixed | 169 / 106 / 134 | 147 / 97 / 112 | **193 / 115 / 144** |
| | 8 requests at once, all together | **224** | does not work yet | not tried |

On the 3060, our 2-bit build keeps part of its experts [in system memory](#2-bits-on-a-12-gb-card). EXL3 does not fit completely either: 64 of the 256 experts per layer ran on the processor (a Ryzen 7 9800X3D). Even so it is faster
with guess-ahead on. The speeds for several requests at once are with guess-ahead, for
256 (Spark) and 64 (3060) short questions; one at a time it was 138 and about 144. Writing speeds on the 3060 are for the same 24 prompts in both engines, 500 tokens each at most; yours will vary. The first run after a
restart is slower (56 against 135 tokens a second for one answer), because the word table still has to come from the SSD.

## How it works

[FORMAT.md](FORMAT.md) describes the files fully enough to write another reader. In short: every expert matrix is rotated, its neurons
are sorted by importance, and each group of 128 neurons gets one of eight rates. The bits are a trellis code, the same kind EXL3
uses. The kernels decode 16 x 16 weights at a time in on-chip memory and never write unpacked experts to GPU memory.

Most ingredients are not ours. The trellis code comes from [QTIP](https://arxiv.org/abs/2406.11235) and, in this form, from ExLlamaV3; giving important experts
more bits has been done before. We found no earlier example of a separate rate for each quarter of an expert matrix, but our search was limited.

- `band_moe/` the decoder, the GPU kernels and the ExLlamaV3 plug-in
- `builder/` makes the files ([how](builder/README.md)); needs a much bigger GPU than running them
- `mac/` the version for Apple chips: a patch for llama.cpp, with its own installer
- `tools/` swaps the word table of version 0.1 for the smaller one
- `examples/`, `tests/`

## Later

- **Moving bits:** experts in current use are swapped for 2-bit copies from system memory while it writes. It helps on first tries; once repairs are
   allowed it gave us nothing extra (11.7 of 17 tasks with hidden tests, against 11.0 for plain 1.5 bits with the same method: not a clear difference), so it is not urgent.

## Credits and licence

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, Apache 2.0.
- [turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3): everything in the model except the routed experts and the word table is his EXL3 version, Apache 2.0. ExLlamaV3, the engine, is his
  too, MIT.
- [Mia-AiLab](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB): the 4-bit word table, Apache 2.0.

Our code is Apache 2.0. See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
