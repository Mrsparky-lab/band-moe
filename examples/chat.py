"""Chat in the terminal: python examples/chat.py MODEL_DIR [--thinking off|low|high] [--once "question"]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from band_moe.load import load, prompt_ids      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--experts", help="1.5bit or 2bit; only needed when both were downloaded")
ap.add_argument("--experts-on-card", default="auto", help="GiB of card memory for the experts, auto or all; the rest waits in system memory")
ap.add_argument("--thinking", default="low")
ap.add_argument("--context", type=int, default=32768)
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--no-guess-ahead", action="store_true")
ap.add_argument("--once", help="ask one question, answer greedily and stop")
a = ap.parse_args()
if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8")        # else some answers stop the program when written to a file

generator, tokenizer, stops = load(a.model, a.experts, a.context, not a.no_guess_ahead,
                                experts_on_card=a.experts_on_card)
from exllamav3 import Job       # noqa: E402
from exllamav3.generator.sampler import ArgmaxSampler, CustomSampler, SS_Sample, SS_Temperature, SS_TopK, SS_TopP     # noqa: E402

messages = []
while True:
    try:
        question = a.once or input("\n> ")
    except (EOFError, KeyboardInterrupt):
        break
    messages.append({"role": "user", "content": question})
    text, ids = prompt_ids(tokenizer, messages, a.thinking)
    room = a.context - ids.shape[-1] - 16
    if room < 1:
        print("The conversation is longer than --context; start again.")
        break
    sampler = ArgmaxSampler() if a.once else CustomSampler([SS_TopK(20), SS_TopP(.95), SS_Temperature(1.0), SS_Sample()])
    generator.enqueue(Job(input_ids=ids, max_new_tokens=min(a.max_tokens, room), sampler=sampler, stop_conditions=stops,
                          decode_special_tokens=True))
    answer, last = "", {}
    while generator.num_remaining_jobs():
        for r in generator.iterate():
            if r.get("stage") == "streaming":
                piece = r.get("text", "")
                answer += piece
                print(piece.replace("</think>", "\n\n"), end="", flush=True)     # thinking notes first, then the answer
                if r.get("eos"):
                    last = r
    if last.get("time_generate"):
        print(f"\n[{last['new_tokens'] / last['time_generate']:.0f} tokens/s]", file=sys.stderr)
    messages.append({"role": "assistant", "content": answer.split("</think>")[-1].strip()})
    if a.once:
        break
