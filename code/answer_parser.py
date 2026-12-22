"""Extract and score the final answer of a response.

Only prespecified answer forms are accepted. Free text is never searched for option letters.
This is the parser used in the study (version 2.2.2) with comments in English and unused branches
removed. It gives the same result for all 7,200 stored responses.
"""
import re
from decimal import ROUND_HALF_UP, Decimal

LETTERS = "abcde"
SEPARATOR = r"[,、，/／・]"
STRICT_LIST = rf"[{LETTERS}](?:\s*{SEPARATOR}\s*[{LETTERS}])*"
MARKED_LIST = rf"[{LETTERS}](?:[ \t,、，/／・]+[{LETTERS}])*"      # after "Answer:", spaces also separate; ends at a line break
MARKER = r"(?:答え|回答|正解|解答|answer)"


def strip_reasoning(text):
    s = text or ""
    final = re.search(r"<\|channel\|>\s*final\s*<\|message\|>(.*)", s, flags=re.DOTALL)
    if final:
        s = final.group(1)
    s = re.sub(r"<(?:\w+:)?think>.*?</(?:\w+:)?think>", "", s, flags=re.DOTALL)
    s = re.sub(r"^.*?</(?:\w+:)?think>", "", s, flags=re.DOTALL)
    s = re.sub(r"<(?:\w+:)?think>.*", "", s, flags=re.DOTALL)           # never closed: reasoning only
    s = re.sub(r"<unused\d+>thought.*", "", s, flags=re.DOTALL)
    s = re.sub(r"<\|[^|]*\|>", "", s)
    s = re.sub(r"<\|.*", "", s, flags=re.DOTALL)
    return s.strip()


def normalize(text):
    for wide, narrow in zip("ａｂｃｄｅＡＢＣＤＥ", "abcdeabcde"):
        text = text.replace(wide, narrow)
    return text.replace("：", ":").replace("，", ",").replace("　", " ").replace("．", ".")


def only_letters(text):
    t = (text or "").strip()
    return bool(re.fullmatch(rf"[{LETTERS}\s,、，/／・.。:：)）]+", t, flags=re.I)) and bool(re.search(rf"[{LETTERS}]", t, flags=re.I))


def to_letters(chunk):
    found = []
    for token in (t.strip().lower() for t in re.split(SEPARATOR + r"|\s+", chunk)):
        if any(c not in LETTERS for c in token):
            return None
        found.extend(token)
    return sorted(set(found)) or None


def parse_choice(response):
    """Return (letters or None, rule)."""
    s = normalize(strip_reasoning(response))
    if not s:
        return None, "empty"
    # The whole response is one letter or a list of letters
    if re.fullmatch(STRICT_LIST, s.strip(), flags=re.I):
        letters = to_letters(s.strip())
        return letters, "G1" if len(letters) == 1 else "G2"
    # The whole response is "Answer: <letters>"
    m = re.match(rf"^\s*{MARKER}\s*[:]\s*({MARKED_LIST})\s*$", s, flags=re.I | re.DOTALL)
    if m and to_letters(m.group(1)):
        return to_letters(m.group(1)), "G3"
    # "Answer: <letters>" within the text; the last occurrence counts
    found = list(re.finditer(rf"{MARKER}\s*(?:は)?\s*[:]?\s*\*{{0,2}}\s*({MARKED_LIST})(?![{LETTERS}\w])", s, flags=re.I))
    if found and to_letters(found[-1].group(1)):
        return to_letters(found[-1].group(1)), "G5"
    # Letters followed by a separator and an explanation, e.g. "d: right occipital lobe"
    m = re.match(rf"^\s*({STRICT_LIST})\s*[.。)）:]\s*(\S.*)$", s, flags=re.I | re.DOTALL)
    if m:
        return (None, "ambiguous") if only_letters(m.group(2)) else (to_letters(m.group(1)), "G4")
    # First line is a list of letters and an explanation follows
    first, _, rest = s.partition("\n")
    if rest.strip() and re.fullmatch(rf"\s*{STRICT_LIST}\s*", first, flags=re.I):
        return (None, "ambiguous") if only_letters(rest) else (to_letters(first), "G4b")
    return None, "no_match"


# ---------------------------------------------------------------- numeric questions
CIRCLED = "①②③④⑤"
ANSWER_FIELD = re.compile(rf"解答[：:]\s*((?:[{CIRCLED}]\s*)+(?:[.．]\s*(?:[{CIRCLED}]\s*)+)?)([^\s。]*)")
ROUNDING = re.compile(r"小数第(\d)位(?:以下の数値が得られた場合には[、,]?\s*小数第(\d)位)?を四捨五入")
FIELD_INDEX = re.compile(rf"^\s*(?:[{CIRCLED}]\s*[.。):：]?\s*|\d{{1,2}}\s*[.。):：]\s+)")
NUMBER = r"[-+]?\d{1,6}(?:[.,]\d+)?"
MARKED_NUMBER = re.compile(rf"(?:答え|回答|正解|解答|answer|ans)\s*(?:は)?\s*[:：]?\s*\*{{0,2}}\s*(?:[{CIRCLED}]\s*[.。):：]?\s*)?({NUMBER})", re.I)
UNITS = ("g/日", "ml", "mL", "kcal", "mg", "%", "％", "g", "日", "回")


def parse_number(response, problem_text):
    """Return (value or None, rule). The answer key is not used."""
    s = strip_reasoning(response)
    if not s:
        return None, "empty"
    s = normalize(s)
    marked = list(MARKED_NUMBER.finditer(s))
    if marked:
        return float(marked[-1].group(1).replace(",", "")), "N1_marker"
    field = ANSWER_FIELD.search(problem_text)
    units = ([field.group(2).strip()] if field and field.group(2).strip() else []) + list(UNITS)
    single = rf"^\s*\*{{0,2}}\s*({NUMBER})\s*\*{{0,2}}\s*(?:{'|'.join(map(re.escape, units))})?\s*\*{{0,2}}\s*$"
    m = re.match(single, FIELD_INDEX.sub("", s.strip(), count=1))
    return (float(m.group(1).replace(",", "")), "N2_single_value") if m else (None, "no_match")


def numeric_key(digits, problem_text):
    """Place the key's digits in the printed answer field, e.g. key 21 in the field ①.② is 2.1."""
    field = "".join("." if c in ".．" else c for c in ANSWER_FIELD.search(problem_text).group(1) if c in CIRCLED + ".．")
    digits = [c for c in str(digits) if c.isdigit()]
    assert len(digits) == sum(c in CIRCLED for c in field)
    return float("".join(c if c == "." else digits.pop(0) for c in field))


def number_is_correct(value, digits, problem_text):
    rule = ROUNDING.search(problem_text)
    if rule:                                                              # round half up, as the question asks
        places = int(rule.group(2) or rule.group(1)) - 1
        value = float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    return abs(value - numeric_key(digits, problem_text)) < 1e-9


def score(question, content, finish_reason):
    """Score one response. Truncated, empty and unparseable responses are incorrect and have no answer."""
    blank = not (content or "").strip()
    if finish_reason == "length":
        return dict(status="truncated", parse_rule="", answer="", correct=0)
    if blank:
        return dict(status="empty_content", parse_rule="", answer="", correct=0)
    if question["item_type"] == "numeric":
        value, rule = parse_number(content, question["problem_text"])
        if value is None:
            return dict(status="parse_invalid", parse_rule="", answer="", correct=0)
        return dict(status="ok", parse_rule=rule, answer=str(value),
                    correct=int(number_is_correct(value, question["answer"][0], question["problem_text"])))
    letters, rule = parse_choice(content)
    if letters is None:
        return dict(status="parse_invalid", parse_rule="", answer="", correct=0)
    return dict(status="ok", parse_rule=rule, answer=",".join(letters), correct=int(letters == sorted(question["answer"])))
