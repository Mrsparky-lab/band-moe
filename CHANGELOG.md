# Changes

## 0.2 (not released yet)

- **Runs on Macs with Apple silicon.** It has its own installer and files: see [mac/README.md](mac/README.md).
- **The 2-bit build now runs on 12 GB cards.** Experts that don't fit wait in system memory, about 10 GB of it. This happens by itself and the
  answers stay the same. We measured 79 tokens a second on an RTX 3060.
- **The download is 10 GB smaller:** 20 GB for 1.5 bits, 22 GB for 2 bits. The word table is now at 4 bits. The 8-bit table remains an option.
- **The example server can answer several requests at once:** `--parallel 8`. That helps test runs, not one person chatting.

## 0.1 (1 January 2027)

First release: the format, a reader for NVIDIA cards on Linux, the builder, and Qwen4-35B-A3B at 1.5 and 2 bits.
