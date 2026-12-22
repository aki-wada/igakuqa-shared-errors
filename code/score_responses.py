#!/usr/bin/env python3
"""Score the output of run_model.py.

Example: python code/score_responses.py my-model
"""
import csv
import sys
from collections import Counter

from answer_parser import score
from common import PREPARED, ROOT, read_jsonl

FIELDS = ["config_id", "problem_id", "status", "finish_reason", "parse_rule", "answer", "correct"]


def main(name):
    questions = {q["problem_id"]: q for q in read_jsonl(PREPARED)}
    responses = {r["problem_id"]: r for r in read_jsonl(ROOT / "responses" / f"{name}.jsonl")}
    missing = sorted(set(questions) - set(responses))
    if missing:
        raise SystemExit(f"{len(missing)} questions have no response, for example {missing[:5]}")
    rows = [dict(config_id=name, problem_id=p, finish_reason=responses[p]["finish_reason"],
                 **score(q, responses[p]["content"], responses[p]["finish_reason"])) for p, q in questions.items()]
    out = ROOT / "responses" / f"{name}_scored.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['correct'] for r in rows)} of {len(rows)} correct;", dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    main(sys.argv[1])
