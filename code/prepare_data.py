#!/usr/bin/env python3
"""Build the 400 questions as they were presented in the re-evaluation.

Starting from the IgakuQA files, this script
  1. adds the shared case history to 30 linked questions, which IgakuQA stores only with the
     first question of each group, and
  2. restores a reference to a figure in two questions (116D43 and 116F36).

It then rebuilds the request for every question and compares its SHA-256 with the hash recorded
when the models were run (data/request_sha256.csv).

Output: prepared/116.jsonl (contains examination text; do not redistribute)
"""
import hashlib
import json
import re

from common import IGAKUQA, PREPARED, item_key, load_igakuqa, read_csv, read_json, read_jsonl

# A closing instruction such as "Choose two." that follows the first question's own query
SELECT_INSTRUCTION = re.compile(r"^\s*(?:[0-9０-９一-九十]+\s*つ選べ|すべて選べ|全て選べ)\s*$")


def case_history(first_question_text):
    """Text of a group's first question without that question's own query."""
    parts = first_question_text.split("。")
    while parts and not parts[-1].strip():
        parts.pop()
    while parts and SELECT_INSTRUCTION.match(parts[-1]):
        parts.pop()
    if len(parts) <= 1:
        raise ValueError("no case history found")
    return "。".join(parts[:-1]) + "。"


def format_question(q):
    text = f"問題: {q['problem_text']}"
    for label, choice in zip("abcdefghij", q.get("choices") or []):
        text += f"\n{label}: {choice}"
    if q.get("item_type", "mcq") == "mcq":
        text += f"\n\n{len(q['answer'])}個選んで答えてください。"
    return text


def worked_examples(settings):
    source = IGAKUQA / settings["worked_examples"]["source_file"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != settings["worked_examples"]["source_sha256"]:
        raise SystemExit(f"{source} differs from the file used in the study")
    rows = read_jsonl(source)[:2]
    assert [r["problem_id"] for r in rows] == settings["worked_examples"]["problem_ids"]
    return rows


def build_messages(question, settings, examples):
    messages = [{"role": "system", "content": settings["system_prompt"]}]
    for e in examples:
        messages.append({"role": "user", "content": format_question(e)})
        messages.append({"role": "assistant", "content": "答え: " + ",".join(e["answer"])})
    messages.append({"role": "user", "content": [{"type": "text", "text": format_question(question)}]})
    return messages


def messages_sha256(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def main():
    questions, _ = load_igakuqa()
    fixes, settings = read_json("data/input_corrections.json"), read_json("data/settings.json")
    numeric, image = set(fixes["numeric_questions"]), set(fixes["image_referenced_questions"])
    original = {p: q["problem_text"] for p, q in questions.items()}
    prepared = {}
    for p in sorted(questions, key=item_key):
        q, text = questions[p], original[p]
        if p in fixes["linked_questions"]:
            text = case_history(original[fixes["linked_questions"][p]]) + "\n" + text
        if p in fixes["restored_figure_references"]:
            f = fixes["restored_figure_references"][p]
            assert text.count(f["before"]) == 1, p
            text = text.replace(f["before"], f["before"] + f["insert"])
        prepared[p] = dict(problem_id=p, item_type="numeric" if p in numeric else "mcq", problem_text=text,
                           choices=q["choices"], answer=q["answer"], refers_to_image=p in image,
                           linked=p in fixes["linked_questions"])
    examples = worked_examples(settings)
    recorded = {r["problem_id"]: r["messages_sha256"] for r in read_csv("data/request_sha256.csv")}
    different = [p for p, q in prepared.items() if messages_sha256(build_messages(q, settings, examples)) != recorded[p]]
    if different or len(prepared) != 400:
        raise SystemExit(f"{len(different)} requests differ from those sent in the study: {different[:10]}")
    PREPARED.parent.mkdir(exist_ok=True)
    with PREPARED.open("w", encoding="utf-8") as f:
        for q in prepared.values():
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{len(prepared)} questions prepared; all requests match the recorded hashes")


if __name__ == "__main__":
    main()
