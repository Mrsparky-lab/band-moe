"""Chat in the terminal with the server that mac/server.sh starts (or any OpenAI-style server). Standard library only.

    python3 mac/chat.py [--url http://127.0.0.1:8080] [--thinking off|low|high] [--once "question"]"""
import argparse
import json
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--thinking", default="low")
ap.add_argument("--once", help="ask one question, answer greedily and stop")
a = ap.parse_args()
messages = []
while True:
    try:
        question = a.once or input("\n> ")
    except (EOFError, KeyboardInterrupt):
        break
    messages.append({"role": "user", "content": question})
    options = {"enable_thinking": False} if a.thinking == "off" else {"reasoning_effort": a.thinking}
    body = {"messages": messages, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": options}
    if a.once:
        body["temperature"] = 0
    request = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    answer, thinking, tokens, start = "", False, 0, None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            tokens = (event.get("usage") or {}).get("completion_tokens", tokens)
            delta = event["choices"][0]["delta"] if event.get("choices") else {}
            for field in ("reasoning_content", "content"):
                text = delta.get(field) or ""
                if text:
                    start = start or time.time()
                    if thinking and field == "content":
                        print("\n")
                    thinking = field == "reasoning_content"
                    print(text, end="", flush=True)
                    answer += text if field == "content" else ""
    if start:
        print(f"\n[{tokens / max(time.time() - start, .001):.0f} tokens/s]", file=sys.stderr)
    messages.append({"role": "assistant", "content": answer})
    if a.once:
        break
