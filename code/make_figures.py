#!/usr/bin/env python3
"""Draw Figures 1 to 3 of the paper into figures/ (PDF and PNG)."""
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch, Patch

from analyze import LEVELS, Study
from common import ROOT, read_csv

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42, "axes.edgecolor": "#b5b5b5",
                     "axes.linewidth": 0.8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure1():
    screened = Counter(r["evaluation"] for r in read_csv("data/configurations_screened.csv"))
    n_section_a, n_below, n_re = screened["Section A"], screened["All 400"], screened["Re-evaluated"]
    fig, ax = plt.subplots(figsize=(7, 6.6))
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def box(x, y, w, h, title, body, face="#ffffff", edge="#9a9a9a"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=face, ec=edge, lw=1))
        ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=8.5, color="#444444", linespacing=1.35)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#7a7a7a", lw=1.2, shrinkA=0, shrinkB=0))
    box(4, 84, 56, 14, f"Screen on Section A ({n_section_a + n_below + n_re} configurations)", "75 questions, up to five prompts\nOriginal procedure")
    box(4, 62, 56, 14, f"Full examination ({n_below + n_re} configurations)", "400 questions, one prompt per configuration\nOriginal procedure")
    box(4, 36, 56, 18, f"Re-evaluation ({n_re} configurations at ≥78%)",
        "400 questions, one common text-only prompt\nCase histories restored for 30 linked questions\nCohort fixed before re-evaluation", "#eaf2fc", BLUE)
    box(4, 10, 56, 18, "Item-level analysis (395 questions)",
        "Questions with examinee accuracy data\nShared wrong answers among models\nAgreement between models and with examinees", "#eaf2fc", BLUE)
    box(70, 64, 28, 10, f"Not advanced (n = {n_section_a})", "Section A only")
    box(70, 40, 28, 10, f"Below 78% (n = {n_below})", "Not re-evaluated")
    for top, bottom in ((84, 76), (62, 54), (36, 28)):
        arrow((32, top), (32, bottom))
    for y, end in ((80, 74), (58, 50)):
        ax.plot([32, 84], [y, y], color="#7a7a7a", lw=1.2)
        arrow((84, y), (84, end))
    save(fig, "figure1_study_flow")


def figure_difficulty(s):
    model = 100 * s.correct.mean(0)
    fig, ax = plt.subplots(figsize=(7, 4.1))
    ticks = []
    for i, (name, lo, hi) in enumerate(LEVELS):
        inside = (s.h >= lo) & (s.h < hi)
        ticks.append(name.replace(" (", "\n").replace(")", "").replace(" to <", "–<") + f"\nn = {inside.sum()}")
        for values, dx, c in ((s.h[inside], -0.19, ORANGE), (model[inside], 0.19, BLUE)):
            ax.boxplot([values], positions=[i + dx], widths=0.3, patch_artist=True, manage_ticks=False, boxprops=dict(facecolor=to_rgba(c, 0.25), edgecolor=c, lw=1.1),
                       medianprops=dict(color=c, lw=2), whiskerprops=dict(color=c, lw=1.1), capprops=dict(color=c, lw=1.1),
                       flierprops=dict(marker="o", ms=3, mfc=c, mec="none", alpha=0.45))
            ax.plot(i + dx, np.mean(values), "D", ms=5, mfc="white", mec=c, mew=1.3, zorder=5)
    ax.set_xticks(range(5), ticks)
    ax.set(ylim=(-3, 103), ylabel="Correct on each question (%)", xlabel="Question difficulty, defined by examinee accuracy")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    handles = [Patch(fc=to_rgba(c, 0.25), ec=c) for c in (ORANGE, BLUE)] + [plt.Line2D([], [], ls="", marker="D", ms=5, mfc="white", mec=MUTED)]
    ax.legend(handles, ["Examinees", "Language models (18 configurations)", "Mean"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
    save(fig, "figure3_difficulty")


def figure_shared_errors(s):
    eligible, shared = s.shared_errors()
    rows = []
    for p in eligible:
        wrong = s.wrong_answers(p)
        top, correct = Counter(wrong).most_common(1)[0][1], sum(s.is_correct(c, p) for c in s.cohort)
        rows.append((p, top, len(wrong) - top, correct, len(s.cohort) - correct - len(wrong), p in shared))
    rows.sort(key=lambda r: (r[5], r[1], r[1] + r[2], r[0]))                      # from bottom to top
    fig, ax = plt.subplots(figsize=(7, 7.6))
    ys = [i + (0.9 if r[5] else 0) for i, r in enumerate(rows)]
    parts = (("Most common wrong answer", 1, BLUE), ("Other wrong answers", 2, "#a8cbf3"), ("No identifiable answer", 4, "#8c8c8c"), ("Correct answer", 3, "#e4e4e4"))
    for y, r in zip(ys, rows):
        x = 0
        for _, j, c in parts:
            if r[j]:
                ax.barh(y, r[j], left=x, height=0.76, color=c, edgecolor="white", lw=1)
                x += r[j]
        ax.text(r[1] / 2, y, str(r[1]), ha="center", va="center_baseline", color="white", fontsize=7.5, fontweight="bold")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=7.5)
    ax.set(xlim=(0, 18), xlabel="Configurations (n = 18)", ylabel="Question", ylim=(-0.7, ys[-1] + 0.7))
    ax.set_xticks(range(0, 19, 3))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    n0 = len(eligible) - len(shared)
    for a, b, text in ((ys[n0], ys[-1], f"Shared error\n{len(shared)} questions"), (ys[0], ys[n0 - 1], f"Not shared\n{n0} questions")):
        ax.plot([18.35, 18.35], [a - 0.38, b + 0.38], color="#9a9a9a", lw=1, clip_on=False)
        ax.text(18.65, (a + b) / 2, text, va="center", fontsize=8.5, clip_on=False)
    ax.legend([Patch(color=c) for *_, c in parts], [p[0] for p in parts], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8, handlelength=1.1, columnspacing=1.2)
    save(fig, "figure2_shared_errors")


if __name__ == "__main__":
    study = Study()
    figure1()
    figure_shared_errors(study)
    figure_difficulty(study)
    print("figures/ written")
