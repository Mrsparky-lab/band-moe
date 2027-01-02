# Changes

## 0.2 (not released yet)

- **Runs on Macs with Apple silicon.** It has its own installer and files: see [mac/README.md](mac/README.md).
- **The 2-bit build now runs on 12 GB cards.** Experts that don't fit wait in system memory, about 10 GB of it. This happens by itself and the
  answers stay the same. We measured 79 tokens a second on an RTX 3060.
- **The download is 10 GB smaller:** 20 GB for 1.5 bits, 22 GB for 2 bits. The word table is now at 4 bits. The 8-bit table remains an option.
- **The example server can answer several requests at once:** `--parallel 8`, or 16 with more than 20 GB of graphics memory. That helps test runs, not one person chatting. Requests that don't fit wait their
  turn, and the server stops with a message if the card ever gets stuck.
- **Fixed: a mistake in the NVIDIA kernel for writing.** Where a quarter of an expert has 0 bits, it cleared 128 places too many. Now and then that wiped a small
  part of one layer's result, and it could write past the end of its own memory. In a test made to provoke it, 1 result in 54,000 was wrong on an RTX 3060 and
  1 in 700 on a DGX Spark. Everyone should update. Our version 0.1 scores were made with the mistake in. The Mac version never had it.

## 0.1 (1 January 2027)

First release: the format, a reader for NVIDIA cards on Linux, the builder, and Qwen4-35B-A3B at 1.5 and 2 bits.
