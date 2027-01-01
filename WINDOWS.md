# Windows: installs, but not tried with a card yet

**Nobody has run the model on Windows yet, and we have no Windows PC.** The installer (way A) has passed on GitHub's Windows Server 2025 machines, which have no
graphics card. WSL2 (way B) is untested. The rest comes from documentation and from tests on Linux.
If you try it, good or bad, please tell us in [the open task](https://github.com/Mrsparky-lab/band-moe/issues/3).

There are two ways. Both need an **RTX 30, 40 or 50 card with at least 12 GB** and an [NVIDIA driver](https://www.nvidia.com/drivers) of version
580 or newer.

| | A. Windows itself | B. Linux inside Windows (WSL2) |
|---|---|---|
| install | Python and one script, no compiler | WSL, then the Linux script, which compiles for a while |
| administrator rights, restart | no | yes, once |
| free disk space | 45 GB | 55 GB |
| what we know | the same versions and our new way of starting the kernels work on an RTX 3060 under Linux | the same code as on Linux, where it works |

**12 GB cards:** take the 1.5-bit build and start with `--context 8192`, as below. On Linux that takes 10.4 GiB. Windows itself uses some of the card's memory too. When the card is full,
Windows may quietly use the much slower system memory instead of stopping, so a very slow answer usually means it did not fit.

## A. Windows itself

1. Install [Python 3.12, 3.13 or 3.14](https://www.python.org/downloads/windows/), 64-bit, not the one from the Microsoft Store. Install
   [Git](https://git-scm.com/download/win) too, or use the green "Code" button, "Download ZIP".
2. Open PowerShell (not as administrator). Use a short folder name, because Windows has trouble with long paths:

```
cd C:\
git clone https://github.com/Mrsparky-lab/band-moe
cd band-moe
powershell -ExecutionPolicy Bypass -File install.ps1
```

   It downloads about 2.5 GB. The end should look like this (`synthetic` and `sample` lines in between, all with PASS):

```
PASS  sample: prompt path, 200 tokens: ...
SELFTEST OK
INSTALLED. WINDOWS.md has the next step: the model download.
```

3. Download the 1.5-bit build (30 GB) and ask it something:

```
.venv\Scripts\hf download MrSparkyllm/Qwen4-35B-A3B-band --exclude "band-2bit/*" --local-dir model
.venv\Scripts\python examples\chat.py model --context 8192 --once "Write a Python function that reverses a string."
```

   It should print short notes, an answer with a Python function, and a last line with the speed, like `[90 tokens/s]` (an RTX 3060 on Linux). Without `--once "..."` you can chat. For the
   2-bit build on a card with 16 GB or more, exclude `"band-1.5bit/*"` instead.
   The server from the README works the same way: `.venv\Scripts\python examples\server.py model --port 8080`.

To remove it, delete the folder.

## B. Linux inside Windows (WSL2)

1. In PowerShell **as administrator**, then restart the PC:

```
wsl --install
```

   Already have WSL? Run `wsl --update` instead. Needs Windows 11, or Windows 10 version 21H2 or later.
2. Open "Ubuntu" from the Start menu and choose a user name and password. **Do not install an NVIDIA driver in there:** the Windows driver is used.
   `nvidia-smi` should show your card.
3. In the same window:

```
cd ~
sudo apt update && sudo apt install -y git build-essential python3-dev python3-venv
git clone https://github.com/Mrsparky-lab/band-moe && cd band-moe
./install.sh
source .venv/bin/activate
hf download MrSparkyllm/Qwen4-35B-A3B-band --exclude "band-2bit/*" --local-dir model
python examples/chat.py model --context 8192 --once "Write a Python function that reverses a string."
```

Stay in the Linux home folder (`cd ~`). Folders under `/mnt/c` are on the Windows drive and slow from Linux.

**If it stops:**

- *Killed, or the window closes while compiling:* out of memory. WSL gets half of the PC's memory. Try `MAX_JOBS=1 ./install.sh`, or put
  `[wsl2]` and `memory=12GB` on two lines in the file `.wslconfig` in your Windows user folder, then run `wsl --shutdown`.
- *Out of GPU memory although it should fit:* try `EXL3_EXPANDABLE_SEGMENTS=0` in front of the command.
- *The disk stays full after deleting:* the Linux disk file does not shrink by itself. `wsl --unregister Ubuntu` removes **all** of that Linux, with
  every file in it.

## Tell us how it went

Also when it failed. This prints a short report to paste into the [open task](https://github.com/Mrsparky-lab/band-moe/issues/3):

```
python tests\report.py --speed                 # A; if python is not found, use py
python3 tests/report.py --speed                # B
```

It shows the card, driver, system version, memory, speed and how far the installation got. It contains no names, folders or addresses, and sends nothing.
Please look at it before you post it. If an error message appeared, add its last lines, and take your user name out first.

## Why we think it can work

- **ExLlamaV3 1.7.6** has [ready-made Windows packages](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.6). It also has its own Windows code
  for reading the 21 GB word table from the SSD, so that part needs nothing from us. It keeps 256 MB of the table in memory there, so speed may depend
  more on your SSD than on Linux. `EXL3_NGRAM_CACHE_MB=2048` makes that larger.
- **Our kernels** are compiled by NVIDIA's run-time compiler, which is part of PyTorch for Windows, each time the program starts. That takes about a second. `band_moe/runtime.py`
  does this. On an RTX 3060 under Linux it gave bit for bit the same results as the normal build, at the same speed.
- **Different versions:** the Windows install uses PyTorch 2.13.0 with CUDA 13.2, because that package of ExLlamaV3 exists. All our results come from 2.14.1 with CUDA 13.0. On the RTX 3060 under Linux, both wrote 88 tokens a second and solved the
  same 36 of 40 coding problems. The wording of answers differs, because small rounding differences decide close calls.
- **WSL2** runs Linux programs for NVIDIA cards [without changes](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). It limits how much memory can be
  locked for the card. As far as we can see in the code, only small buffers are locked, so that should not matter.
