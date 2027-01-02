# Known issues, and how you can help

Help is welcome, even if it's just your numbers.

## Known issues

- **Fixed on 2 January 2027: a mistake in the NVIDIA kernel for writing.** Where a quarter of an expert has 0 bits, it cleared 128 places too many. Now and then that
  wiped a small part of one layer's result, and it could write past the end of its own memory. In a test made to provoke it, 1 result in 54,000 was wrong on an RTX 3060
  and 1 in 700 on a DGX Spark. **If you installed before that date, run `git pull` and then `band_moe/csrc/build.sh`** with the environment active. Our scores on the app tasks
  were made with the mistake in. Repeating 500 public problems with the fix made no measurable difference.
- **Linux for NVIDIA cards** ([Windows](WINDOWS.md) installs, but nobody has run the model there yet), RTX 30 series or newer. We have run it on two kinds of machine: a DGX Spark, and one ordinary x86 PC with an RTX 3060 12 GB (Ubuntu 26.04, Python 3.14). On that PC the 1.5-bit build passed the self-test and gave the same score on 40 coding problems as on the Spark (36).
- **Only one Mac tried,** an M5 Max with 48 GB. It needs Apple silicon. See [mac/README.md](mac/README.md) for the limits there.
- **Very new Linux versions clash with CUDA 13.0** (glibc 2.42 or later). The installer adapts two lines in its own copy of an NVIDIA header. If you use your own CUDA instead, with `NVCC=...`, you may have to do the same.
- **Tied to ExLlamaV3 1.7.6.** We replace one of its internal classes, so other versions may break it.
- **One model.** The sizes of Qwen4-35B-A3B are fixed in the kernels.
- **One GPU.** Experts that don't fit on it wait in system memory. `--parallel` doesn't work together with that yet.
- **The 1.5-bit build is weaker than more bits.** On 17 private app tasks, hidden tests included, the first try works for 5.0 on average, against 7.2 at 2 bits and 8.6 with a hosted 4-bit model.
- **Our app scores with repairs are too high on the tests used for repairing,** because those miss some mistakes. With tests the model never saw, 11.8, 13.5 and 13.8 of 17 are left (1.5, 2 and 4 bits). Quote those. A Reddit reader, u/Standard_Curve6932, put us on to this.
- **Plain prose suffers most.** On Wikipedia text the 1.5-bit build drifts further from the 4-bit model than 2-bit EXL3 does (0.385 against 0.268, lower is better).
- **We lose about 1.1 ms a token in how we plug into the engine** (Spark, estimated from saved speed runs). Our expert kernel alone is faster than EXL3's (34 against 41 microseconds a layer), yet the whole model is 6% slower.
- **The 2-bit build has run on a DGX Spark and on one 12 GB card,** not on a 16 GB one. The 12 GB card was tried on one machine only, with a fast slot (PCIe 4.0 x16) and plenty of system memory. Reports from cards with 8 or 10 GB, slower slots or 16 GB of system memory are very welcome.
- **With guess-ahead on, EXL3 is faster than our 1.5 bits on the RTX 3060:** 193 against 169 tokens a second on code, 115 against 106 on prose.
- **With guess-ahead on, the same question can give a different answer each time,** even without random sampling. On an RTX 3060, two runs of 12 questions gave different wording in all 12. Without guess-ahead all 12 were identical.
- **It sometimes reasons out loud** before its code although thinking is off: 21 of 500 answers. The 4-bit model did so in 46.
- **Images are untested.** The vision part is in the download, unchanged.
- **The builder needs a big GPU** and has only run on a DGX Spark. Our tuning text is not included.

## Where we'd like help

Each of these has an [open task](https://github.com/Mrsparky-lab/band-moe/issues) you can pick up. [ROADMAP.md](ROADMAP.md) lists what we already tried.

- **Windows.** The installer works, but nobody has tried it [with a graphics card](WINDOWS.md) yet. A short report script tells us how far it got.
- **Other cards.** Run `python tests/selftest.py`, then tell us your tokens a second.
- **Speed inside the engine:** the 1.1 ms above.
- **Other Macs.** Ours is an M5 Max with 48 GB. We'd love to hear from smaller ones, above all with 16 or 24 GB: follow [mac/README.md](mac/README.md) and tell us the model, its memory and the tokens a second.
- **An AMD reader.** [FORMAT.md](FORMAT.md) has everything needed.
- **Independent scores,** on any test. Good or bad, we'd like to see them.
- **Better tuning text,** above all for prose.

## How to send it

- **Have an idea?** Post it in [the ideas discussion](https://github.com/Mrsparky-lab/band-moe/discussions/10). You don't need to have tested it.
- **Found a problem or have results?** [Open an issue](https://github.com/Mrsparky-lab/band-moe/issues/new/choose).
- **Have a fix?** Send a pull request. Keep it small, and run `python tests/selftest.py` first.
- **Please don't post** passwords, keys, public IP addresses or full system logs.

This is a hobby project, so replies may take a few days. Anything you send in is shared under the repo's Apache 2.0 licence.

## Automatic checks

When code changes, GitHub installs it on fresh machines: Ubuntu 24.04 and 26.04, Ubuntu on ARM, and Windows. It compiles our kernels for RTX 30, 40 and 50, and runs the
parts of the self-test that need no graphics card. **These machines have no graphics card, so a green badge does not mean that the model runs on yours.** On Linux the
automatic check leaves ExLlamaV3 out, because compiling it takes too long; we start that one by hand.

The checks on your first pull request wait for our approval, so they may take a while to start.
