#!/usr/bin/env python3
"""Reproduce the numbers and data tables of the paper from the scored answers.

Input : results/, data/ and the IgakuQA files (answer key, examinee statistics and flags)
Output: tables/*.csv and results/analysis.json
"""
import csv
import json
import math
import re
import unicodedata
from collections import Counter
from itertools import combinations

import numpy as np
from scipy import stats

from common import ROOT, item_key, kappa, load_igakuqa, r4, read_csv, read_json, round_half_up as rhu, wilson

B = 10000                                           # bootstrap resamples
SEED_CONFIGURATIONS, SEED_QUESTIONS, SEED_CHANCE = 20260904, 42, 42
LEVELS = (("Very easy (90–100%)", 90, 100.1), ("Easy (80 to <90%)", 80, 90), ("Moderate (60 to <80%)", 60, 80),
          ("Hard (40 to <60%)", 40, 60), ("Very hard (<40%)", 0, 40))


class Study:
    """All data needed for the analysis. Arrays are configurations x questions."""

    def __init__(self):
        questions, metadata = load_igakuqa()
        fixes = read_json("data/input_corrections.json")
        self.linked, self.image = fixes["linked_questions"], set(fixes["image_referenced_questions"])
        self.numeric = set(fixes["numeric_questions"])
        self.all_items = sorted(questions, key=item_key)
        self.key = {p: sorted(a.lower() for a in q["answer"]) for p, q in questions.items()}
        self.multiple = {p for p in questions if len(self.key[p]) > 1}
        self.n_options = {p: len(q["choices"]) for p, q in questions.items()}
        self.examinee = {p: float(m["human_accuracy"]) for p, m in metadata.items() if m.get("human_accuracy")}
        self.fractions = {p: [float(x) if x else 0.0 for x in m.get("breakdown") or []] for p, m in metadata.items()}
        # Two flags are stored irregularly: a full-width letter (116C67) and the joined label "ade" (116F38)
        self.flags_as_stored = {p: {f.lower() for f in m["kinki"]} for p, m in metadata.items() if m.get("kinki")}
        self.flags = {p: set(unicodedata.normalize("NFKC", "".join(m["kinki"])).lower()) & set("abcde")
                      for p, m in metadata.items() if m.get("kinki")}
        self.items = sorted(self.examinee)                          # 395 questions with examinee accuracy
        self.config = {r["config_id"]: r for r in read_csv("data/configurations_reevaluated.csv")}
        self.cohort = sorted(self.config)
        self.answers = {c: {} for c in self.cohort}
        for r in read_csv("results/reevaluation/scored_answers.csv"):
            self.answers[r["config_id"]][r["problem_id"]] = r
        assert all(len(a) == 400 for a in self.answers.values())
        self.original = {}
        for r in read_csv("results/original_screen/item_results.csv"):
            self.original.setdefault(r["config_id"], {})[r["problem_id"]] = r
        self.correct = np.array([[self.is_correct(c, p) for p in self.items] for c in self.cohort])
        self.h = np.array([self.examinee[p] for p in self.items])

    def is_correct(self, c, p):
        return self.answers[c][p]["correct"] == "1"

    def total(self, c):
        return sum(self.is_correct(c, p) for p in self.all_items)

    def label(self, c):
        return self.config[c]["configuration"], self.config[c]["format"]

    def wrong_answers(self, p, first_letter=False):
        """Identifiable wrong answers to one question, over the configurations."""
        found = []
        for c in self.cohort:
            r = self.answers[c][p]
            if r["correct"] == "1" or not r["answer"]:
                continue
            answer = r["answer"].split(",")[0] if first_letter else r["answer"]
            if not (first_letter and answer in self.key[p]):
                found.append(answer)
        return found

    def shared_errors(self, items=None, first_letter=False, strict=False):
        """Questions with at least nine identifiable wrong answers, and those with a shared error."""
        eligible, shared, half = [], [], len(self.cohort) / 2
        for p in items or self.items:
            wrong = self.wrong_answers(p, first_letter)
            if len(wrong) > half or (len(wrong) == half and not strict):
                eligible.append(p)
                share = Counter(wrong).most_common(1)[0][1] / len(wrong)
                if share > 0.5 or (share == 0.5 and not strict):
                    shared.append(p)
        return eligible, shared


# ---------------------------------------------------------------- agreement
def agreement(correct, examinee_correct, weights=None):
    """κ and Jaccard index of errors for all pairs. Row and column 0 are the examinee aggregate."""
    x = np.vstack([examinee_correct, correct]).astype(float)
    w = np.ones(x.shape[1]) if weights is None else weights.astype(float)
    n, both = w.sum(), (x * w) @ x.T
    p = np.diag(both) / n
    observed = (2 * both - np.diag(both)[:, None] - np.diag(both)[None, :]) / n + 1
    expected = np.outer(p, p) + np.outer(1 - p, 1 - p)
    errors = ((1 - x) * w) @ (1 - x).T
    e = np.diag(errors)
    return (observed - expected) / (1 - expected), errors / (e[:, None] + e[None, :] - errors)


def summary(k, j):
    """Mean with aggregate, mean of pairs, difference and ratio, for κ and then Jaccard."""
    upper = np.triu_indices(len(k) - 1, 1)
    out = []
    for m in (k, j):
        a, b = m[0, 1:].mean(), m[1:, 1:][upper].mean()
        out += [a, b, b - a, b / a]
    return np.array(out)


def interval(values):
    return [r4(np.percentile(values, 2.5)), r4(np.percentile(values, 97.5))]


def bootstrap_questions(correct, examinee_correct):
    rng, n = np.random.default_rng(SEED_QUESTIONS), correct.shape[1]
    draws = [summary(*agreement(correct, examinee_correct, np.bincount(rng.integers(0, n, n), minlength=n))) for _ in range(B)]
    return [interval(v) for v in np.array(draws).T]


def bootstrap_configurations(correct, examinee_correct):
    """Pairs formed by two copies of the same configuration are excluded."""
    k, j = agreement(correct, examinee_correct)
    n = len(correct)
    rng, (u, v), draws = np.random.default_rng(SEED_CONFIGURATIONS), np.triu_indices(n, 1), []
    for _ in range(B):
        d = rng.integers(0, n, n)
        keep = d[u] != d[v]
        row = []
        for m in (k, j):
            a, b = m[0, 1:][d].mean(), m[1:, 1:][d[u][keep], d[v][keep]].mean()
            row += [a, b, b - a, b / a]
        draws.append(row)
    return [interval(v) for v in np.array(draws).T]


def jackknife(correct, examinee_correct):
    n = len(correct)
    full = summary(*agreement(correct, examinee_correct))
    left_out = np.array([summary(*agreement(np.delete(correct, i, 0), examinee_correct)) for i in range(n)])
    se = np.sqrt((n - 1) / n * ((left_out - left_out.mean(0)) ** 2).sum(0))
    return [[r4(a - 1.96 * s), r4(a + 1.96 * s)] for a, s in zip(full, se)]


# ---------------------------------------------------------------- shared errors expected by chance
def chance_of_shared_error(n_wrong, n_incorrect_options):
    """Probability that at least half of n independent, uniformly distributed wrong answers coincide."""
    need = -(-n_wrong // 2)
    ways = [1] + [0] * n_wrong                                       # arrangements in which no option reaches `need`
    for _ in range(n_incorrect_options):
        ways = [sum(math.comb(m, c) * ways[m - c] for c in range(min(m, need - 1) + 1)) for m in range(n_wrong + 1)]
    return 1 - ways[n_wrong] / n_incorrect_options ** n_wrong


def single_choice_analysis(s, drop_multiple_letters=False):
    rows = []
    for p in s.items:
        if p in s.multiple or p in s.numeric:
            continue
        wrong = [w for w in s.wrong_answers(p) if not (drop_multiple_letters and "," in w)]
        if len(wrong) < len(s.cohort) / 2:
            continue
        top, n = Counter(wrong).most_common(1)[0]
        examinees = {o: f for o, f in zip("abcdef", s.fractions[p]) if o not in s.key[p]}
        examinee_top = max(examinees, key=examinees.get)
        rows.append(dict(problem_id=p, n_wrong=len(wrong), top=top, n_top=n, shared=n / len(wrong) >= 0.5,
                         by_chance=chance_of_shared_error(len(wrong), s.n_options[p] - 1), examinee_top=examinee_top,
                         examinee_top_share=examinees[examinee_top] / sum(examinees.values()),
                         several_letters=sum("," in w for w in wrong)))
    return rows


# ---------------------------------------------------------------- tables
def write_table(name, header, rows):
    (ROOT / "tables").mkdir(exist_ok=True)
    with (ROOT / "tables" / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def exact_interval(k, n=400):
    return f"{100 * stats.beta.ppf(0.025, k, n - k + 1):.1f}–{100 * stats.beta.ppf(0.975, k + 1, n - k):.1f}"


def percent(k, n):
    return f"{100 * k / n:.1f}%" if n else "—"


def with_wilson(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} ({lo:.1f}–{hi:.1f})"


def rng(ci, digits=3):
    return f"{rhu(ci[0], digits)} to {rhu(ci[1], digits)}"


def main():
    s = Study()
    H, M, n = s.h >= 50, s.correct, len(s.cohort)
    by_score = sorted(read_order(s), key=lambda c: -s.total(c))
    out = {}

    # Table 1
    write_table("table1_panel_a", ["Configuration", "Architecture", "Format", "Output limit, tokens", "Correct, n/400", "Accuracy, % (95% CI)", "Original screen, %"],
                [[*s.label(c)[:1], s.config[c]["architecture"], s.label(c)[1], f"{int(s.config[c]['output_limit_tokens']):,}", s.total(c),
                  f"{s.total(c) / 4:.2f} ({exact_interval(s.total(c))})", f"{int(s.config[c]['original_screen_correct']) / 4:.2f}"] for c in by_score])
    rows = []
    for r in read_csv("data/configurations_original_only.csv"):
        k = sum(x["correct"] == "1" for x in s.original[r["config_id"]].values())
        rows.append([r["configuration"], r["architecture"], r["format_as_recorded"], k, f"{k / 4:.2f} ({exact_interval(k)})", r["prompt"].replace("_", " ").replace("japanese", "Japanese")])
    write_table("table1_panel_b", ["Configuration", "Architecture", "Format as recorded", "Correct, n/400", "Accuracy, % (95% CI)", "Prompt"], rows)
    totals = [s.total(c) / 4 for c in s.cohort]
    out["accuracy"] = dict(mean_400=r4(np.mean(totals)), min_400=min(totals), max_400=max(totals), mean_395=r4(100 * M.mean()), examinees_395=r4(s.h.mean()))

    # Table 2 and Table S12
    eligible, shared = s.shared_errors()
    groups = [("Overall", lambda p: True), ("Single choice", lambda p: p not in s.multiple and p not in s.numeric), ("Multiple choice", lambda p: p in s.multiple),
              ("Numeric", lambda p: p in s.numeric), ("Image referenced", lambda p: p in s.image), ("No image referenced", lambda p: p not in s.image),
              ("Flagged option present", lambda p: p in s.flags), ("No flagged option", lambda p: p not in s.flags)]
    rows = []
    for name, f in groups:
        a, b = sum(map(f, eligible)), sum(map(f, shared))
        rows.append([name, sum(map(f, s.items)), a, b, percent(b, a)])
    write_table("table2", ["Question type", "Questions", "Questions with ≥9 identifiable wrong answers", "Shared errors", "Share of eligible questions"], rows)
    unlinked = [p for p in s.items if p not in s.linked]
    single = single_choice_analysis(s)
    rows = []
    for name, (e, sh) in {"Primary definition": (eligible, shared), "First selected letter only (original rule)": s.shared_errors(first_letter=True),
                          "More than half at both steps": s.shared_errors(strict=True), "Linked questions excluded": s.shared_errors(unlinked),
                          "Image-referenced questions excluded": s.shared_errors([p for p in s.items if p not in s.image]),
                          "Single-choice questions only": (single, [r for r in single if r["shared"]])}.items():
        rows.append([name, len(sh), len(e), with_wilson(len(sh), len(e))])
    write_table("tableS12", ["Definition", "Shared", "Eligible", "% (95% CI)"], rows)
    out["same_wrong_answer_from_nine_or_more"] = sum(Counter(s.wrong_answers(p)).most_common(1)[0][1] >= 9 for p in eligible)

    # Chance and examinee options
    p_chance = np.array([r["by_chance"] for r in single])
    n_shared = sum(r["shared"] for r in single)
    simulated = (np.random.default_rng(SEED_CHANCE).random((100000, len(single))) < p_chance).sum(1)
    restricted = single_choice_analysis(s, drop_multiple_letters=True)
    same = [r["top"] == r["examinee_top"] for r in single]
    out["single_choice"] = dict(eligible=len(single), shared=n_shared, expected_by_chance=r4(p_chance.sum()), simulations_reaching_observed=int((simulated >= n_shared).sum()),
                                examinee_one_option_at_least_half=sum(r["examinee_top_share"] >= 0.5 for r in single), same_top_option=sum(same),
                                same_top_option_among_shared=sum(a and r["shared"] for a, r in zip(same, single)), responses_with_several_letters=sum(r["several_letters"] for r in single),
                                without_those_responses=dict(eligible=len(restricted), shared=sum(r["shared"] for r in restricted), expected_by_chance=r4(sum(r["by_chance"] for r in restricted))))

    # Table S2
    rows, count = [], Counter()
    for c in by_score:
        st = Counter(r["status"] for r in s.answers[c].values())
        linked = sum(s.is_correct(c, p) for p in s.linked)
        count.update(st, linked=linked)
        rows.append([*s.label(c), f"{float(s.config[c]['size_gb']):.1f}", f"{int(s.config[c]['output_limit_tokens']):,}", st["ok"], st["truncated"], st["empty_content"], st["parse_invalid"], linked])
    rows.append(["All", "", "", "", f"{count['ok']:,}", count["truncated"], count["empty_content"], count["parse_invalid"], count["linked"]])
    write_table("tableS2", ["Configuration", "Format", "Size, GB", "Output limit", "Usable", "Truncated", "Empty", "Unparseable", "Linked questions correct, n/30"], rows)

    # Tables S4 and S5
    rows = []
    for sec in "ABCDEF":
        ps = [p for p in s.all_items if p[3] == sec]
        h = [s.examinee[p] for p in ps if p in s.examinee]
        rows.append([sec, len(ps), sum(p not in s.multiple for p in ps), sum(p in s.multiple for p in ps), sum(p in s.image for p in ps), len(h), f"{np.mean(h):.1f}"])
    rows.append(["All", *[sum(r[i] for r in rows) for i in range(1, 6)], f"{s.h.mean():.1f}"])
    write_table("tableS4", ["Section", "Questions", "One answer", "More than one answer", "Refers to an image", "With examinee accuracy", "Mean examinee accuracy, %"], rows)
    model, rows = 100 * M.mean(0), []
    for name, lo, hi in LEVELS:
        i = (s.h >= lo) & (s.h < hi)
        rho = stats.spearmanr(s.h[i], model[i])[0]
        z, half = math.atanh(rho), 1.96 / math.sqrt(i.sum() - 3)
        ps = {p for p, x in zip(s.items, i) if x}
        ci = [r4(math.tanh(z - half)), r4(math.tanh(z + half))]
        rows.append([name, int(i.sum()), f"{r4(s.h[i].mean()):.1f}", f"{r4(model[i].mean()):.1f}", f"{rhu(r4(rho), 2)} ({rng(ci, 2)})", f"{len(ps & set(shared))}/{len(ps & set(eligible))}"])
    write_table("tableS5", ["Examinee accuracy", "Questions", "Examinee mean, %", "Model mean, %", "Spearman ρ (95% CI)", "Shared errors / eligible questions"], rows)

    # Tables S6 and S7
    def flagged(answers, flags):
        return {c: [p for p in sorted(flags) if set(re.split(",", a[p])) & flags[p]] for c, a in answers.items()}
    new = {c: {p: r["answer"] for p, r in s.answers[c].items()} for c in s.cohort}
    old = {c: {p: r["selected_options"] for p, r in s.original[c].items()} for c in s.cohort}
    hits = flagged(new, s.flags)
    write_table("tableS6", ["Configuration", "Format", "Questions", "Question identifiers"],
                [[*s.label(c), len(hits[c]), ", ".join(hits[c])] for c in sorted(by_score, key=lambda c: -len(hits[c])) if hits[c]])
    rows = []
    for name, flags in (("Original count, irregular labels missed", s.flags_as_stored), ("Labels normalized", s.flags),
                        ("Labels normalized, 116F38 excluded", {p: f for p, f in s.flags.items() if p != "116F38"})):
        k = [sum(map(len, flagged(a, flags).values())) for a in (old, new)]
        rows.append([name, *[f"{x}/{n * len(flags)} ({percent(x, n * len(flags))})" for x in k]])
    write_table("tableS7", ["Counting rule", "Original screen", "Re-evaluation"], rows)
    out["pneumothorax_and_116C67"] = {p: dict(original_selected_flagged=sum(p in x for x in flagged(old, s.flags).values()), reevaluation_correct=sum(s.is_correct(c, p) for c in s.cohort),
                                              reevaluation_selected_flagged=sum(p in x for x in hits.values())) for p in ("116E44", "116C67")}

    # Table S9
    point = [r4(x) for x in summary(*agreement(M, H))]
    jk, bc, bq = jackknife(M, H), bootstrap_configurations(M, H), bootstrap_questions(M, H)
    rows = []
    for i, (name, digits) in enumerate((("Mean κ, model and examinee aggregate", 3), ("Mean κ, model pairs", 3), ("Difference in κ", 3), ("Ratio of κ", 2),
                                        ("Mean Jaccard index, model and examinee aggregate", 3), ("Mean Jaccard index, model pairs", 3), ("Difference in Jaccard index", 3), ("Ratio of Jaccard index", 2))):
        rows.append([name, rhu(point[i], digits), rng(jk[i]) if i % 4 == 2 else "", *([rng(bc[i], digits), rng(bq[i], digits)] if i % 4 > 1 else ["", ""])])
    write_table("tableS9", ["Quantity", "Estimate", "Jackknife over configurations", "Bootstrap over configurations", "Bootstrap over questions"], rows)

    # Table S10
    n_errors = int(round((~M).sum(1).mean()))
    matched = np.ones(len(s.items), bool)
    matched[np.argsort(s.h, kind="stable")[:n_errors]] = False
    rows = []
    for name, correct in [(f"≥{t}% correct" + (" (primary)" if t == 50 else ""), s.h >= t) for t in (50, 60, 70, 75, 80)] + [("Number of errors matched to models", matched)]:
        v = [r4(x) for x in summary(*agreement(M, correct))]
        rows.append([name, int((~correct).sum()), rhu(v[0], 3), rhu(v[2], 3), rng(bootstrap_configurations(M, correct)[2]), rng(bootstrap_questions(M, correct)[2])])
    write_table("tableS10", ["Definition", "Aggregate errors", "Mean κ with aggregate", "Difference in κ", "95% CI, configurations", "95% CI, questions"], rows)
    others = [kappa((M.sum(0) - M[i]) > (n - 1) / 2, M[i]) for i in range(n)]
    out["kappa_with_majority_of_other_configurations"] = r4(np.mean(others))

    # Table S11
    def difference(keep, items=None):
        i = [k for k, c in enumerate(s.cohort) if keep(c)]
        q = [k for k, p in enumerate(s.items) if items is None or p in items]
        return [len(i), len(q), rhu(r4(summary(*agreement(M[np.ix_(i, q)], H[q]))[2]), 3)]
    rows = [["All configurations (primary)", *difference(lambda c: True)]]
    for f in sorted({c["family"] for c in s.config.values()}):
        rows.append([f"Without {f}", *difference(lambda c: s.config[c]["family"] != f)])
    acc395 = {c: 100 * M[i].mean() for i, c in enumerate(s.cohort)}
    rows += [["Without all Qwen-related configurations", *difference(lambda c: "qwen" not in c)],
             ["Accuracy on 400 questions within 3 points of examinees", *difference(lambda c: abs(s.total(c) / 4 - s.h.mean()) <= 3)],
             ["Accuracy on 395 questions within 3 points of examinees", *difference(lambda c: abs(acc395[c] - s.h.mean()) <= 3)],
             ["Without the linked questions", *difference(lambda c: True, set(unlinked))]]
    write_table("tableS11", ["Analysis", "Configurations", "Questions", "Difference in κ"], rows)

    # Table S13
    tops, rows = {r["problem_id"]: r["examinee_top"] for r in single}, []
    for p in sorted(eligible, key=item_key):
        wrong = Counter(s.wrong_answers(p))
        top, k = wrong.most_common(1)[0]
        key = "325" if p == "116C75" else ", ".join(s.key[p])
        rows.append([p, f"{s.examinee[p]:.1f}", key, sum(s.is_correct(c, p) for c in s.cohort), sum(wrong.values()), f"{top.replace(',', ', ').replace('.0', '')} ({k})", "Yes" if p in shared else "No",
                     tops.get(p, "–"), "Yes" if p in s.image else "No", "Yes" if p in s.linked else "No"])
    write_table("tableS13", ["Question", "Examinees correct, %", "Answer key", "Models correct", "Models wrong", "Most common wrong answer (n)", "Shared", "Examinees’ most common wrong option", "Image", "Linked"], rows)

    # Table S14
    k = M.sum(0)
    write_table("tableS14", ["", "More than 9 of 18 configurations correct", "Exactly 9 correct", "Fewer than 9 correct"],
                [[name, int((h & (k > 9)).sum()), int((h & (k == 9)).sum()), int((h & (k < 9)).sum())] for name, h in (("At least 50% of examinees correct", H), ("Fewer than 50% of examinees correct", ~H))])
    out["direction"] = dict(examinees_75_or_more_models_below_half=int(((s.h >= 75) & (k < 9)).sum()), examinees_below_half_models_75_or_more=int(((s.h < 50) & (k >= 0.75 * n)).sum()))

    (ROOT / "results" / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def read_order(s):
    """Order of data/configurations_reevaluated.csv, which breaks ties in the tables."""
    return list(s.config)


if __name__ == "__main__":
    main()
