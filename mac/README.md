# On a Mac with Apple silicon

The same two builds, 1.5 and 2 bits, in [llama.cpp](https://github.com/ggml-org/llama.cpp) with our Metal kernels. It is a small patch on one fixed
llama.cpp release (b13809). Ordinary llama.cpp, LM Studio, Ollama and MLX cannot read these files.

## Which one to take

| your Mac's memory | take | memory it needs |
|---|---|---|
| 24 GB or more | **2 bits** | 13.6 GB with 32k tokens of conversation |
| 16 GB | **1.5 bits**, if it fits at all: nobody has tried | 10.0 GB at the least: 8k tokens, no guess-ahead |

| memory in GB, for a conversation of up to | 8k tokens | 32k | 128k |
|---|---|---|---|
| 1.5 bits, no guess-ahead | 10.0 | 10.6 | 13.1 |
| 1.5 bits | 10.9 | 11.5 | 14.1 |
| 2 bits, no guess-ahead | 12.0 | 12.6 | 15.2 |
| 2 bits | 12.9 | 13.6 | 16.1 |

We measured this on a Mac with 48 GB; smaller ones are untested. macOS only lets the graphics part use a share of the memory, usually two thirds to three
quarters. So 24 GB should be comfortable and 16 GB is very tight: there, close other programs and start with
`GUESS=off CONTEXT=8192 ./mac/server.sh model-mac`. The 1.5-bit build makes more mistakes, see [the results](../README.md#results). With 48 GB or more, an ordinary
4-bit file is an option too.

## Install and run

You need Apple's command line tools (`xcode-select --install`). Everything else goes into this folder.

```
git clone https://github.com/Mrsparky-lab/band-moe && cd band-moe
./mac/install.sh                      # under a minute on our Mac: builds llama.cpp with our kernels, then runs the self-test
mac/.venv/bin/hf download MrSparkyllm/Qwen4-35B-A3B-band-GGUF --include "2bit/*" --include "helper/*" --local-dir model-mac      # or "1.5bit/*"
./mac/server.sh model-mac             # leave this running
```

Then open `http://127.0.0.1:8080` in a browser for a chat page, or run `python3 mac/chat.py` in a second terminal. OpenAI-style programs use
`http://127.0.0.1:8080/v1`. Only this Mac can reach it.

`CONTEXT=65536 ./mac/server.sh model-mac` allows longer conversations, `GUESS=off` turns guess-ahead off. Anything after the folder goes to
`llama-server`.

## Results on a MacBook Pro M5 Max (40-core GPU, 48 GB)

| | 1.5 bits | 2 bits |
|---|---|---|
| writing, tokens a second | 89 | 88 |
| writing with guess-ahead: code / prose / mixed | **214 / 92 / 136** | **198 / 91 / 135** |
| reading a 4,000-token prompt, tokens a second | 1,450 | 1,350 |
| HumanEval, 164 problems, thinking off, greedy, guess-ahead on | 151 | 153 |
| 40 of those, guess-ahead on / off | 37 / 36 | 39 / 39 |

Single runs. Speeds are for 24 prompts of up to 500 tokens, after a few minutes' rest and with the fans on full.

**A hot MacBook is much slower.** After hours of constant work ours dropped to 65 tokens a second at 1.5 bits and 54 at 2 bits, without guess-ahead. It recovers
after a few minutes' rest.

## The files

| file | size | what | from |
|---|---|---|---|
| `2bit/Qwen4-35B-A3B-band-2bit-00001-of-00002.gguf` | 11.15 GB | experts at 2 bits (8.06 GB) and all other weights at 8 bits | experts: ours; the rest: [unsloth's Q8_0 file](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| `1.5bit/Qwen4-35B-A3B-band-1.5bit-00001-of-00002.gguf` | 9.13 GB | the same with experts at 1.5 bits (6.04 GB) | the same |
| `...-00002-of-00002.gguf` in each folder | 11.52 GB | the word table, stays on the SSD | unsloth's `UD-IQ2_XXS` file, part 2, unchanged |
| `helper/dflash2-Qwen4-35B-A3B-bf16.gguf` | 0.80 GB | the guess-ahead helper | [incoai's DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), a fine-tune of [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), converted by us |

That makes a download of 23.5 GB for 2 bits or 21.5 GB for 1.5 bits. Everything is Apache 2.0.

The weights outside the experts are at 8 bits here, a little larger than in the version for NVIDIA cards, and answers can differ slightly.
`mac/make_gguf.py` makes the model file from a `band` folder of the NVIDIA version. It downloads only the 3.1 GB it needs of unsloth's file.

## Known limits

- **Tested on one Mac,** the one above. It needs Apple silicon; older chips should work but nobody has tried.
- **Tied to llama.cpp b13809.** The patch may not apply to other releases.
- **The experts run on the GPU only.** They can't be moved to the processor.
- **Ordinary files are faster in llama.cpp.** unsloth's 2-bit file (UD-IQ2_XXS) wrote 104 tokens a second here without guess-ahead and read prompts nearly twice as fast.
- **Guess-ahead can change an answer slightly,** because the sums round differently. On 40 problems it made no real difference: 37 with it and 36 without at 1.5 bits, 39 both ways at 2 bits.

Have another Mac? [Tell us what you see](https://github.com/Mrsparky-lab/band-moe/issues/new/choose): the model, its memory, the self-test and the tokens a second.
