"""
Generate a one-page SVG visualization summarizing rule-based vs LLM classifier deltas.
"""

import csv
import html
import os
import textwrap
from collections import Counter


DIR = os.path.dirname(__file__)
INPUT_CSV = os.path.join(DIR, "comparison_results.csv")
OUTPUT_SVG = os.path.join(DIR, "email_summary_visual.svg")

CATEGORIES = [
    "purchase_intent",
    "customer_support_issue",
    "product_feedback",
    "brand_controversy",
    "creator_partnership",
    "positive_or_other",
]

CATEGORY_LABELS = {
    "purchase_intent": "Purchase Intent",
    "customer_support_issue": "Customer Support",
    "product_feedback": "Product Feedback",
    "brand_controversy": "Brand Controversy",
    "creator_partnership": "Creator Partnership",
    "positive_or_other": "Positive / Other",
}

COLORS = {
    "bg": "#FFFFFF",
    "text": "#0F172A",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "panel": "#F8FAFC",
    "accent": "#F97316",
    "rule": "#94A3B8",
    "llm": "#2563EB",
    "good": "#059669",
    "warn": "#DC2626",
    "highlight": "#FFF7ED",
}


def esc(text: str) -> str:
    return html.escape(str(text), quote=False)


def wrap_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(str(text), width=width) or [""]


def load_rows():
    with open(INPUT_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_highlight_example(rows):
    for row in rows:
        if row.get("id") == "864":
            return row
    raise ValueError("Highlight example id=864 not found")


def draw_multiline_text(lines: list[str], x: int, y: int, line_height: int, size: int, color: str, weight: str = "normal") -> str:
    parts = []
    for idx, line in enumerate(lines):
        dy = y + idx * line_height
        parts.append(
            f'<text x="{x}" y="{dy}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">{esc(line)}</text>'
        )
    return "\n".join(parts)


def main():
    rows = load_rows()
    total = len(rows)
    primary_agree = sum(row["primary_match"] == "Yes" for row in rows)
    disagreements = total - primary_agree
    agreement_pct = primary_agree / total * 100 if total else 0

    rule_counts = Counter(row["rule_category"] for row in rows)
    llm_counts = Counter(row["llm_primary"] for row in rows)
    transitions = Counter(
        (row["rule_category"], row["llm_primary"])
        for row in rows
        if row["primary_match"] == "No"
    )
    top_transitions = transitions.most_common(5)
    example = get_highlight_example(rows)

    width = 1400
    height = 1080
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{COLORS["bg"]}"/>',
        f'<text x="60" y="70" font-family="Arial, Helvetica, sans-serif" font-size="34" font-weight="bold" fill="{COLORS["text"]}">Rhode Instagram Comments: Rule-Based vs LLM Classifier</text>',
    ]

    subtitle = (
        "Key finding: the LLM closes the gap on ambiguous, unstructured comments by surfacing implied intent "
        "and negative sentiment that a keyword script often misses or collapses into Positive / Other."
    )
    parts.append(draw_multiline_text(wrap_lines(subtitle, 115), 60, 108, 22, 18, COLORS["muted"]))

    cards = [
        ("Comments", f"{total:,}"),
        ("Primary agreement", f"{agreement_pct:.1f}%"),
        ("Disagreements to review", f"{disagreements:,}"),
        ("Largest delta", "+169 Purchase Intent"),
    ]
    card_x = [60, 385, 710, 1035]
    for x, (label, value) in zip(card_x, cards):
        parts.append(f'<rect x="{x}" y="150" width="280" height="110" rx="16" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>')
        parts.append(f'<text x="{x+22}" y="205" font-family="Arial, Helvetica, sans-serif" font-size="30" font-weight="bold" fill="{COLORS["text"]}">{esc(value)}</text>')
        parts.append(f'<text x="{x+22}" y="235" font-family="Arial, Helvetica, sans-serif" font-size="15" fill="{COLORS["muted"]}">{esc(label)}</text>')

    left_x = 60
    top_y = 310
    parts.append(f'<rect x="{left_x}" y="{top_y}" width="650" height="360" rx="16" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>')
    parts.append(f'<text x="{left_x+24}" y="{top_y+36}" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="bold" fill="{COLORS["text"]}">Category Distribution Shift</text>')
    parts.append(f'<rect x="{left_x+400}" y="{top_y+20}" width="14" height="14" fill="{COLORS["rule"]}"/>')
    parts.append(f'<text x="{left_x+420}" y="{top_y+32}" font-family="Arial, Helvetica, sans-serif" font-size="14" fill="{COLORS["muted"]}">Rule-based</text>')
    parts.append(f'<rect x="{left_x+510}" y="{top_y+20}" width="14" height="14" fill="{COLORS["llm"]}"/>')
    parts.append(f'<text x="{left_x+530}" y="{top_y+32}" font-family="Arial, Helvetica, sans-serif" font-size="14" fill="{COLORS["muted"]}">LLM</text>')

    max_count = max(max(rule_counts.values()), max(llm_counts.values()))
    chart_x = left_x + 24
    label_w = 185
    bar_x = chart_x + label_w
    max_bar_w = 380
    row_y = top_y + 78
    row_gap = 44
    bar_h = 12
    for i, cat in enumerate(CATEGORIES):
        y = row_y + i * row_gap
        rule_val = rule_counts.get(cat, 0)
        llm_val = llm_counts.get(cat, 0)
        delta = llm_val - rule_val
        rule_w = int(rule_val / max_count * max_bar_w)
        llm_w = int(llm_val / max_count * max_bar_w)
        parts.append(f'<text x="{chart_x}" y="{y+10}" font-family="Arial, Helvetica, sans-serif" font-size="15" fill="{COLORS["text"]}">{esc(CATEGORY_LABELS[cat])}</text>')
        parts.append(f'<rect x="{bar_x}" y="{y}" width="{rule_w}" height="{bar_h}" rx="6" fill="{COLORS["rule"]}"/>')
        parts.append(f'<rect x="{bar_x}" y="{y+16}" width="{llm_w}" height="{bar_h}" rx="6" fill="{COLORS["llm"]}"/>')
        parts.append(f'<text x="{bar_x+max_bar_w+18}" y="{y+10}" font-family="Arial, Helvetica, sans-serif" font-size="14" fill="{COLORS["muted"]}">{rule_val}</text>')
        parts.append(f'<text x="{bar_x+max_bar_w+18}" y="{y+26}" font-family="Arial, Helvetica, sans-serif" font-size="14" fill="{COLORS["muted"]}">{llm_val}</text>')
        delta_text = f"{'+' if delta > 0 else ''}{delta}"
        delta_color = COLORS["accent"] if delta > 0 else COLORS["warn"]
        parts.append(f'<text x="{bar_x+max_bar_w+70}" y="{y+19}" font-family="Arial, Helvetica, sans-serif" font-size="15" font-weight="bold" fill="{delta_color}">{delta_text}</text>')

    right_x = 740
    parts.append(f'<rect x="{right_x}" y="{top_y}" width="600" height="360" rx="16" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>')
    parts.append(f'<text x="{right_x+24}" y="{top_y+36}" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="bold" fill="{COLORS["text"]}">Most Common Disagreement Flows</text>')
    flow_y = top_y + 80
    for (rule_cat, llm_cat), count in top_transitions:
        flow_line = f"{CATEGORY_LABELS.get(rule_cat, rule_cat)} -> {CATEGORY_LABELS.get(llm_cat, llm_cat)}: {count}"
        parts.append(f'<text x="{right_x+24}" y="{flow_y}" font-family="Arial, Helvetica, sans-serif" font-size="17" fill="{COLORS["text"]}">{esc(flow_line)}</text>')
        flow_y += 34

    interpretation = (
        "Interpretation: the biggest shift is from Positive / Other into more actionable categories, especially purchase intent "
        "and product feedback. This suggests the LLM is better at recovering signal from short, messy comments that do not "
        "contain obvious keywords."
    )
    parts.append(draw_multiline_text(wrap_lines(interpretation, 60), right_x + 24, top_y + 250, 24, 16, COLORS["muted"]))

    ex_y = 710
    parts.append(f'<rect x="60" y="{ex_y}" width="1280" height="300" rx="16" fill="{COLORS["highlight"]}" stroke="#FDBA74"/>')
    parts.append(f'<text x="84" y="{ex_y+38}" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="bold" fill="{COLORS["text"]}">Illustrative Example: Comment 864</text>')
    comment_lines = wrap_lines(f'Comment: "{example["comment"]}"', 120)
    parts.append(draw_multiline_text(comment_lines, 84, ex_y + 78, 24, 17, COLORS["text"]))
    parts.append(f'<text x="84" y="{ex_y+170}" font-family="Arial, Helvetica, sans-serif" font-size="18" font-weight="bold" fill="{COLORS["warn"]}">Rule-based: {esc(CATEGORY_LABELS.get(example["rule_category"], example["rule_category"]))} ({esc(example["rule_routing"])})</text>')
    parts.append(f'<text x="84" y="{ex_y+205}" font-family="Arial, Helvetica, sans-serif" font-size="18" font-weight="bold" fill="{COLORS["good"]}">LLM: {esc(CATEGORY_LABELS.get(example["llm_primary"], example["llm_primary"]))} ({esc(example["llm_routing"])})</text>')
    reason_lines = wrap_lines(f'Why the LLM was better: {example["llm_reasoning"]}', 120)
    parts.append(draw_multiline_text(reason_lines, 84, ex_y + 242, 22, 16, COLORS["muted"]))

    parts.append("</svg>")

    with open(OUTPUT_SVG, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

    print(f"Wrote {OUTPUT_SVG}")


if __name__ == "__main__":
    main()
