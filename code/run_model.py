#!/usr/bin/env python3
"""Send the 400 prepared questions to one model through an OpenAI-compatible server.

The study used LM Studio with one model loaded, one request at a time and a context length of
16,384 tokens. Each question is sent once at temperature 0. Only failed requests are retried.
Interrupted runs resume where they stopped.

Example:
  python code/run_model.py --model <identifier> --name my-model --max-tokens 8192

In the study the output limit was 8,192 tokens if either of two questions (116F72 and 116F73) gave a
reasoning trace, and 2,048 otherwise. Use --probe to see which applies.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.request

from common import PREPARED, ROOT, read_json, read_jsonl
from prepare_data import build_messages, worked_examples

THINK_MARK = re.compile(r"<(?:\w+:)?think>|<\|channel\|>")


def request(base_url, payload, retry, timeout=1800):
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(1, retry["max_attempts"] + 1):
        try:
            r = urllib.request.Request(f"{base_url}/chat/completions", data=body,
                                       headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=timeout) as f:
                reply = json.load(f)
            choice = reply["choices"][0]
            return dict(content=choice["message"].get("content"),
                        reasoning=choice["message"].get("reasoning_content") or choice["message"].get("reasoning"),
                        finish_reason=choice.get("finish_reason"), usage=reply.get("usage"))
        except (urllib.error.URLError, TimeoutError, ValueError, LookupError, TypeError) as e:
            error = f"{type(e).__name__}: {e}"
            if attempt < retry["max_attempts"]:
                time.sleep(retry["backoff_seconds"][attempt - 1])
    raise SystemExit(f"Request failed {retry['max_attempts']} times: {error}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model identifier on the server")
    ap.add_argument("--name", help="name of the output file")
    ap.add_argument("--max-tokens", type=int, choices=(2048, 8192))
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--probe", action="store_true", help="only report which output limit applies")
    args = ap.parse_args()
    if not args.probe and not (args.name and args.max_tokens):
        ap.error("--name and --max-tokens are required")
    settings = read_json("data/settings.json")
    examples = worked_examples(settings)
    questions = {q["problem_id"]: q for q in read_jsonl(PREPARED)}

    def ask(q, limit):
        return request(args.base_url, dict(model=args.model, messages=build_messages(q, settings, examples),
                                           temperature=settings["temperature"], max_tokens=limit, stream=False),
                       settings["retry"])

    if args.probe:
        trace = False
        for p in settings["output_limit_tokens"]["probe_questions"]:
            r = ask(questions[p], 8192)
            tokens = ((r["usage"] or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            trace |= bool((r["reasoning"] or "").strip()) or tokens > 0 or bool(THINK_MARK.search(r["content"] or ""))
        print("reasoning trace found: use --max-tokens 8192" if trace else "no reasoning trace: use --max-tokens 2048")
        return
    out = ROOT / "responses" / f"{args.name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {r["problem_id"] for r in read_jsonl(out)} if out.exists() else set()
    with out.open("a", encoding="utf-8") as f:
        for p, q in questions.items():
            if p not in done:
                f.write(json.dumps(dict(problem_id=p, max_tokens=args.max_tokens, **ask(q, args.max_tokens)), ensure_ascii=False) + "\n")
                f.flush()
    print(f"{out.relative_to(ROOT)}: complete")


if __name__ == "__main__":
    main()
