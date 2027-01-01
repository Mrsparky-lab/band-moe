# What's next, and what we already tried

The goal is the best 1.5-bit version of Qwen4-35B-A3B we can make, and an easy way to run it on ordinary machines.
Want to take something on? Look at the [open tasks](https://github.com/Mrsparky-lab/band-moe/issues) and leave a comment, so two people don't do the same job.

**Ideas are welcome, odd ones too:** compression, training, layers or anything else. Post them in [the ideas discussion](https://github.com/Mrsparky-lab/band-moe/discussions/10).
If we try yours, we'll post the result there with credit to you.

## Being worked on

- **A better 1.5-bit build.** First in line: tuning only the scales, taught by the original model. After that, finding out which layers cause wrong answers.
- **More Macs.** The [Mac version](mac/README.md) is out, tested on one MacBook. Next: reports from smaller ones, and faster reading of long prompts.
- **Windows.** An installer and steps are [prepared](WINDOWS.md), for Windows itself and for WSL2. The Windows installer passes on a machine without a graphics card. Nobody has run the model there yet, and we have no Windows PC. We need testers.
- **Public app tasks.** Our 17 app tasks are private, so nobody can check those scores. We're writing a new set that anyone can run.

## Later

- Languages other than English. Tell us which one you'd like tested.
- An AMD version.
- Less delay between our kernels and the engine.
- A build between 1.5 and 2 bits, if it turns out to be useful.

## What did not work for us

These are our own results on this model. They may turn out differently on another one.

| idea | what happened |
|---|---|
| 1 bit per expert weight | clearly worse: 137 of 164 on HumanEval, against 149 for the 1.5-bit build of that day and 151 for 4-bit. Parked |
| repairing the 1-bit build with a short training run | it drifted about 15% less from the 4-bit model, but coding did not improve (134 of 164) |
| tuning the 1.5-bit build on thinking notes only | 24% more drift on ordinary chats. The released build uses mixed text, and we now always check chats too |
| fewer than 8 bits for the small mixing layers (hyper-connections) | 6, 5 and 4 bits all failed our check, so they stay at 8 |
| a special group of experts for thinking | there isn't one: thinking and ordinary answers use nearly the same experts |
| moving bits (swapping busy experts for sharper copies from system memory) | better first tries, but no clear gain once repairs are allowed |
| grouping experts to train them faster | no real gain: 26.7 against 27.5 seconds a step |

## What helped

| idea | what happened |
|---|---|
| a separate rate for each quarter of an expert matrix | the basis of this format, see [FORMAT.md](FORMAT.md) |
| showing the model its compiler and test output | 1.5 bits went from 5.0 to 11.8 of 17 app tasks, hidden tests included |
| starting again from scratch after two failed repairs | about 2 more tasks of 17 than four repairs in a row (three runs, visible tests only) |
| keeping only the experts in use on the card | the 2-bit build now runs on a 12 GB card at about 79 tokens a second, with exactly the same results |
| a word table of 4 bits instead of 8 | 10 GB less to download, 0.4 to 1.3% more drift |
| guess-ahead with the model's own head | on an RTX 3060, 169 tokens a second on code, against 88 without it |
| better thinking notes | given the 4-bit model's notes, an early 1.5-bit build solved 8.3 of 17 on the first try, against about 3.5 with its own (visible tests only). So thinking is its weakest spot |
