"""HumanEval with thinking off, greedy, in two steps:

    python tests/humaneval.py write MODEL_DIR answers.jsonl [--all]            needs the GPU, runs no model code
    python tests/humaneval.py write http://127.0.0.1:8080 answers.jsonl        the same through a running server (Mac)
    python tests/humaneval.py grade answers.jsonl --run-generated-code         needs no GPU

WARNING: grading RUNS CODE WRITTEN BY THE MODEL on your machine. Each program gets its own process and 15 seconds, but
there is NO sandbox: it can read, change and delete what you can. Use a container or a spare account. The default is our 40-problem subset (every fourth problem). Both steps
download the problems from OpenAI's repository (MIT)."""
import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
ASK = ("Complete the following Python function. Reply with the complete function (including the signature and any needed "
       "imports) in a single ```python code block, no explanation.\n\n")


def load_problems(path):
    data = open(path, "rb").read() if path else urllib.request.urlopen(URL, timeout=60).read()
    return [json.loads(x) for x in (gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data).splitlines()]


def through_server(url):
    """-> function: messages -> answer, tokens. For mac/server.sh or any OpenAI-style server."""
    def ask(messages):
        body = {"messages": messages, "temperature": 0, "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(request, timeout=1800).read())
        return r["choices"][0]["message"]["content"] or "", r["usage"]["completion_tokens"]
    return ask


def through_exllamav3(a):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from band_moe.load import load, prompt_ids
    generator, tokenizer, stops = load(a.model, a.experts, 8192, not a.no_guess_ahead, experts_on_card=a.experts_on_card)
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler

    def ask(messages):
        _, ids = prompt_ids(tokenizer, messages, "off")
        generator.enqueue(Job(input_ids=ids, max_new_tokens=2048, sampler=ArgmaxSampler(), stop_conditions=stops,
                              decode_special_tokens=True))
        answer, tokens = "", 0
        while generator.num_remaining_jobs():
            for r in generator.iterate():
                if r.get("stage") == "streaming":
                    answer += r.get("text", "")
                    tokens += int(r["token_ids"].numel()) if r.get("token_ids") is not None else 0
        return answer, tokens
    return ask


def write(a):
    ask = through_server(a.model.rstrip("/")) if a.model.startswith("http") else through_exllamav3(a)
    problems = load_problems(a.problems)
    if not a.all:
        problems = problems[:160:4]
    tokens, start = 0, time.time()
    with open(a.answers, "w") as f:
        for p in problems:
            answer, n = ask([{"role": "system", "content": "You are a careful Python programmer."},
                             {"role": "user", "content": ASK + p["prompt"]}])
            tokens += n
            f.write(json.dumps({"task_id": p["task_id"], "answer": answer.split("</think>")[-1]}) + "\n")
            f.flush()
    print(f"WROTE {len(problems)} answers, {tokens} tokens in {time.time() - start:.0f} s")


def program(p, answer):
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", answer, re.S)
    code = max(blocks, key=len) if blocks else answer
    if "def " + p["entry_point"] not in code:
        code = p["prompt"] + code
    imports = "\n".join(x for x in p["prompt"].splitlines() if x.startswith(("import ", "from ")))
    return f"{imports}\n{code}\n\n{p['test']}\n\ncheck({p['entry_point']})\n"


def grade(a):
    if not a.run_generated_code:
        sys.exit("Grading runs code written by the model on this machine, with a 15 second limit but no sandbox. "
                 "Use a container or a spare account, then add --run-generated-code.")
    problems = {p["task_id"]: p for p in load_problems(a.problems)}
    rows = [json.loads(x) for x in open(a.answers)]
    failed = []
    for r in rows:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "answer.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(program(problems[r["task_id"]], r["answer"]))
            try:
                ok = subprocess.run([sys.executable, "-I", path], capture_output=True, timeout=15, cwd=d).returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        if not ok:
            failed.append(r["task_id"])
    print(f"HUMANEVAL {len(rows) - len(failed)}/{len(rows)}, failed: {' '.join(failed) or 'none'}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(required=True)
w = sub.add_parser("write")
w.add_argument("model")
w.add_argument("answers")
w.add_argument("--experts", help="1.5bit or 2bit; only needed when both were downloaded")
w.add_argument("--experts-on-card", default="auto", help="GiB of card memory for the experts, auto or all; the rest waits in system memory")
w.add_argument("--all", action="store_true")
w.add_argument("--no-guess-ahead", action="store_true")
w.set_defaults(run=write)
g = sub.add_parser("grade")
g.add_argument("answers")
g.add_argument("--run-generated-code", action="store_true", help="yes, run the model's programs on this machine, without a sandbox")
g.set_defaults(run=grade)
for x in (w, g):
    x.add_argument("--problems", help="local copy of HumanEval.jsonl or .jsonl.gz")
a = ap.parse_args()
a.run(a)
