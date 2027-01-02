"""Local OpenAI-style server: python examples/server.py MODEL_DIR [--port 8080]

POST /v1/chat/completions (streaming or not), GET /v1/models, GET /health. Text only.
--parallel N answers up to N requests side by side. They share --context: each one reserves its prompt and its whole answer
limit in there, and what does not fit waits its turn. So long answers run fewer at a time. When graphics memory is short, the
server lowers N by itself. A request without a limit may write --context / N tokens.
Thinking: "reasoning_effort": "none" | "low" | "high", or "chat_template_kwargs". The notes come back as
reasoning_content. Sampling defaults: temperature 1.0, top_p 0.95, top_k 20, min_p 0.05. Set APIKEY to require a key.
No tool calls: for more than local use, take a real server."""
import argparse
import contextlib
import hmac
import json
import os
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from band_moe.load import load      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--experts", help="1.5bit or 2bit; only needed when both were downloaded")
ap.add_argument("--experts-on-card", default="auto", help="GiB of card memory for the experts, auto or all; the rest waits in system memory")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--context", type=int, default=40960)
ap.add_argument("--max-tokens", type=int, default=24000, help="limit when a request sets none (with --parallel at most context / N)")
ap.add_argument("--no-guess-ahead", action="store_true")
ap.add_argument("--parallel", type=int, default=1, help="requests answered side by side")
ap.add_argument("--name", default="qwen4-35b-a3b-band")
a = ap.parse_args()

generator, tokenizer, STOPS = load(a.model, a.experts, a.context, not a.no_guess_ahead, parallel=a.parallel,
                                   experts_on_card=a.experts_on_card)
import torch        # noqa: E402
from exllamav3 import Job       # noqa: E402
from exllamav3.generator.sampler import (ArgmaxSampler, CustomSampler, SS_MinP, SS_Sample, SS_Temperature, SS_TopK,     # noqa: E402
                                         SS_TopP)

KEY = os.environ.get("APIKEY", "")
TEXT = threading.Lock()
INBOX = queue.Queue()
END = "</think>"
STALLED = 180       # seconds without a step before the server gives up
PER_ANSWER, SPARE = 40 << 20, 400 << 20       # graphics memory for one more answer, and for reading prompts; measured on 12 GB


def how_many():
    """Answers that fit side by side in the graphics memory that is left after loading."""
    if a.parallel == 1:
        return 1
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    fit = max(1, int((free - SPARE) // PER_ANSWER))
    print(f"graphics memory left: {free / 2**30:.2f} GiB, room for {fit} answers at once", flush=True)
    if fit < a.parallel:
        print(f"--parallel {a.parallel} lowered to {fit}. A shorter --context or --no-guess-ahead leaves room for more.", flush=True)
    return min(fit, a.parallel)


class Places:
    """Lets requests start in the order they came, as long as a place and enough of the shared context are free."""

    def __init__(self, places):
        self.places, self.free, self.line, self.changed = places, a.context, [], threading.Condition()

    @contextlib.contextmanager
    def take(self, tokens):
        tokens, me = min((tokens // 256 + 2) * 256, a.context), object()       # the cache is handed out in pages of 256
        with self.changed:
            self.line.append(me)
            self.changed.wait_for(lambda: self.line[0] is me and self.places > 0 and self.free >= tokens)
            self.line.pop(0)
            self.places, self.free = self.places - 1, self.free - tokens
            self.changed.notify_all()
        try:
            yield
        finally:
            with self.changed:
                self.places, self.free = self.places + 1, self.free + tokens
                self.changed.notify_all()


def watchdog():
    """A card that runs out of memory can leave the engine hanging. Then it is better to stop than to keep everyone waiting."""
    while True:
        time.sleep(5)
        if BUSY["since"] and time.time() - BUSY["since"] > STALLED:
            print(f"FAILED, server stops: no progress for {STALLED} seconds, usually out of graphics memory", file=sys.stderr, flush=True)
            os._exit(1)


BUSY = {"since": None}      # when the step that is running now began


def engine():
    """The only thread that touches the generator; passes every piece on to the request it belongs to."""
    live = {}
    try:
        while True:
            while not live or not INBOX.empty():
                if not live:
                    torch.cuda.empty_cache()
                action, job, pieces = INBOX.get()
                if action == "start":
                    live[job] = pieces
                    generator.enqueue(job)
                elif live.pop(job, None):
                    generator.cancel(job)
            BUSY["since"] = time.time()
            results = generator.iterate()
            BUSY["since"] = None
            for r in results:
                pieces = live.get(r["job"])
                if pieces and (r.get("eos") or r.get("stage") == "streaming"):
                    pieces.put(r)
                    if r.get("eos"):
                        del live[r["job"]]
    except BaseException as e:      # the generator cannot be trusted any more
        print("FAILED, server stops:", repr(e), file=sys.stderr, flush=True)
        os._exit(1)


def pieces_of(job):
    pieces = queue.Queue()
    INBOX.put(("start", job, pieces))
    last = False
    try:
        while not last:
            r = pieces.get()
            last = bool(r.get("eos"))
            yield r
    finally:
        if not last:        # the reader left early
            INBOX.put(("cancel", job, None))


def sampler(body):
    get = lambda k, default: default if body.get(k) is None else body[k]
    temperature = float(get("temperature", 1.0))
    if temperature <= 0:
        return ArgmaxSampler()
    steps = []
    if int(get("top_k", 20)) > 0:
        steps.append(SS_TopK(int(get("top_k", 20))))
    if float(get("top_p", .95)) < 1:
        steps.append(SS_TopP(float(get("top_p", .95))))
    if float(get("min_p", .05)) > 0:
        steps.append(SS_MinP(float(get("min_p", .05))))
    if temperature != 1:
        steps.append(SS_Temperature(temperature))
    return CustomSampler(steps + [SS_Sample()])


def plain(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            if any(p.get("type") != "text" for p in c):
                raise ValueError("this server takes text only")
            c = "".join(p["text"] for p in c)
        out.append({"role": m["role"], "content": c or ""})
    return out


def template_options(body):
    options = dict(body.get("chat_template_kwargs") or {})
    effort = body.get("reasoning_effort")
    if effort in ("none", "off"):
        options.setdefault("enable_thinking", False)
    elif effort is not None:
        options.setdefault("reasoning_effort", effort)
    return options


def generate(body, emit):
    """Calls emit(field, text) for every piece; returns finish reason and token counts."""
    with TEXT:
        text = tokenizer.hf_render_chat_template(plain(body["messages"]), add_generation_prompt=True, **template_options(body))
        ids = tokenizer.encode(text, encode_special_tokens=True, add_bos=False)
    prompt_tokens = int(ids.shape[-1])
    room = a.context - prompt_tokens - 16
    if room < 1:
        raise ValueError(f"conversation too long: {prompt_tokens} tokens, limit {a.context}")
    limit = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or min(a.max_tokens, a.context // a.parallel)), room)
    thinking = text.rstrip().endswith("<think>")
    pending, tokens, note_tokens, last = "", 0, 0, None
    job = Job(input_ids=ids, max_new_tokens=limit, sampler=sampler(body), stop_conditions=STOPS, decode_special_tokens=True)
    with PLACES.take(prompt_tokens + limit + 16), contextlib.closing(pieces_of(job)) as results:
        for r in results:
            piece = r.get("text", "") or ""
            n = int(r["token_ids"].numel()) if r.get("token_ids") is not None else 0
            tokens += n
            if thinking:
                note_tokens += n
                pending += piece
                if END in pending:
                    notes, answer = pending.split(END, 1)
                    thinking, pending = False, ""
                    emit("reasoning_content", notes)
                    emit("content", answer.lstrip("\n"))
                else:       # hold back what could be the start of the end marker
                    hold = max((i for i in range(1, len(END)) if pending.endswith(END[:i])), default=0)
                    emit("reasoning_content", pending[:len(pending) - hold])
                    pending = pending[len(pending) - hold:]
            else:
                emit("content", piece)
            if r.get("eos"):
                last = r
        reason = {"max_new_tokens": "length", "stop_token": "stop", "stop_string": "stop"}.get((last or {}).get("eos_reason"))
        if reason is None:      # never pass a failure off as a finished answer
            raise RuntimeError(f"generation failed after {tokens} tokens, usually out of GPU memory")
        if thinking:
            emit("reasoning_content", pending)
    return reason, {"prompt_tokens": prompt_tokens, "completion_tokens": tokens, "total_tokens": prompt_tokens + tokens,
                    "completion_tokens_details": {"reasoning_tokens": note_tokens}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def fail(self, code, message):
        self.reply(code, {"error": {"message": message}})

    def allowed(self):
        if KEY and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), b"Bearer " + KEY.encode()):
            self.close_connection = True
            self.fail(401, "key required")
            return False
        return True

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        elif self.allowed():
            if self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [{"id": a.name, "object": "model", "owned_by": "local"}]})
            else:
                self.fail(404, "not found")

    def do_POST(self):
        if not self.allowed():
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except Exception:
            return self.fail(400, "bad request")
        if self.path != "/v1/chat/completions":
            return self.fail(404, "not found")
        head = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": a.name}
        started = False

        def send(data):
            nonlocal started
            if not started:
                started = True
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            self.wfile.write(b"data: " + data + b"\n\n")
            self.wfile.flush()

        def chunk(delta, finish=None, **more):
            choices = [] if more else [{"index": 0, "delta": delta, "finish_reason": finish}]
            send(json.dumps({**head, "object": "chat.completion.chunk", "choices": choices, **more}).encode())

        try:
            if body.get("stream"):
                finish, usage = generate(body, lambda field, text: text and chunk({field: text}))
                chunk({}, finish)
                chunk({}, usage=usage)
                send(b"[DONE]")
            else:
                parts = {"content": "", "reasoning_content": ""}
                finish, usage = generate(body, lambda field, text: parts.__setitem__(field, parts[field] + text))
                message = {"role": "assistant", **parts}
                self.reply(200, {**head, "object": "chat.completion", "usage": usage,
                                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (KeyError, TypeError, ValueError) as e:
            if not started:
                self.fail(400, str(e))
        except RuntimeError as e:
            print("FAILED:", e, file=sys.stderr, flush=True)
            if not started:
                self.fail(500, str(e))


tokenizer.hf_render_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True)   # loads transformers once
PLACES = Places(how_many())
threading.Thread(target=engine, daemon=True).start()
threading.Thread(target=watchdog, daemon=True).start()
print(f"serving {a.name} on http://{a.host}:{a.port}/v1", flush=True)
ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
