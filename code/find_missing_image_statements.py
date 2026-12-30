#!/usr/bin/env python3
"""Find statements that an image is missing, in the responses to questions that refer to an image (Supplementary S6.9).

This needs the complete responses, one file responses/<config_id>.jsonl per configuration in the format of run_model.py.
The responses of the study are not in this repository. Its recorded output is results/reevaluation/missing_image_statements.csv,
which contains no response text.

Example: python code/find_missing_image_statements.py my-model other-model > statements.csv
"""
import csv
import re
import sys

from common import ROOT, item_key, read_json, read_jsonl

IMAGE = r"(images?|pictures?|figures?|photos?|photographs?)"
GIVEN = r"(provided|given|shown|available|included|visible|displayed|attached|here|present)"
STATEMENT = re.compile("|".join([
    rf"\b(no|without|missing|absent)( the| an| any| actual)? {IMAGE}",
    rf"\b{IMAGE}[^.\n]{{0,40}}(not {GIVEN}|is missing|unavailable|n't {GIVEN})",
    rf"(can't|cannot|can not|don't|do not|unable to|not able to)( actually)? (see|view|have|access)([^.\n]{{0,25}}{IMAGE}| them\b)",
    rf"\bnone (are|is)( \w+)? {GIVEN}", r"image if any, but none", r"\(though not (visible|shown|provided)",
    rf"(isn't|aren't) {GIVEN} here", r"without seeing",
    r"(画像|写真|図|別冊)[^。\n]{0,30}((提示|示|与えら|添付)(さ|れ|)(れて|て)い(ない|ません)|提示がない|ない(ため|ので|が|場合|から|。)|見えない|見えません|見ていない|見ることができ(ない|ません)|(直接)?(確認|参照)(することが)?でき(ない|ません))",
    r"(画像|写真)[^。\n]{0,15}(ありません|なし|未提示)|本問ではテキストのみ",
    r"(没有|无法|未)[^。\n]{0,12}(图|影像|照片)|(图|图像|图片|影像)[^。\n]{0,12}(没有|无法|未提供|未给出)"]), re.I)
FIELDS = ["config_id", "problem_id", "final_answer_characters", "final_answer_statement", "reasoning_returned", "reasoning_statement"]


def main(names):
    images = sorted(read_json("data/input_corrections.json")["image_referenced_questions"], key=item_key)
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(FIELDS)
    for name in names:
        responses = {r["problem_id"]: r for r in read_jsonl(ROOT / "responses" / f"{name}.jsonl")}
        for p in images:
            final, reasoning = responses[p]["content"] or "", responses[p]["reasoning"] or ""
            w.writerow([name, p, len(final.strip()), int(bool(STATEMENT.search(final))), int(bool(reasoning)), int(bool(STATEMENT.search(reasoning)))])


if __name__ == "__main__":
    main(sys.argv[1:])
