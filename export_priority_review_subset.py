"""
Export a smaller, high-signal disagreement review file.

Strategy:
- keep only disagreement rows
- group by rule -> LLM transition
- sort each group by LLM confidence descending
- sample in round-robin order across transitions so the file covers both
  common and diverse disagreement patterns
"""

import csv
import os
from collections import defaultdict


DIR = os.path.dirname(__file__)
INPUT_CSV = os.path.join(DIR, "comparison_results.csv")
OUTPUT_CSV = os.path.join(DIR, "review_priority_subset.csv")
SAMPLE_SIZE = 50


def confidence(row: dict) -> float:
    try:
        return float(row.get("llm_confidence") or 0)
    except ValueError:
        return 0.0


def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Missing {INPUT_CSV} - run compare_classifiers.py first")
        return

    with open(INPUT_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    disagreements = [row for row in rows if row.get("primary_match") == "No"]
    if not disagreements:
        print("No disagreement rows found.")
        return

    grouped = defaultdict(list)
    for row in disagreements:
        key = (row.get("rule_category", ""), row.get("llm_primary", ""))
        grouped[key].append(row)

    # Highest-confidence examples first within each disagreement type.
    ordered_groups = []
    for key, group_rows in grouped.items():
        ordered = sorted(group_rows, key=confidence, reverse=True)
        ordered_groups.append((key, ordered))

    # Larger groups first so common disagreement patterns are represented.
    ordered_groups.sort(key=lambda item: len(item[1]), reverse=True)

    selected = []
    seen_ids = set()

    while len(selected) < min(SAMPLE_SIZE, len(disagreements)):
        picked_any = False
        for _, group_rows in ordered_groups:
            while group_rows and group_rows[0].get("id") in seen_ids:
                group_rows.pop(0)
            if not group_rows:
                continue
            row = group_rows.pop(0)
            rid = row.get("id")
            if rid in seen_ids:
                continue
            selected.append(row)
            seen_ids.add(rid)
            picked_any = True
            if len(selected) >= SAMPLE_SIZE:
                break
        if not picked_any:
            break

    fieldnames = [
        "id",
        "comment",
        "source",
        "rule_category",
        "rule_routing",
        "llm_primary",
        "llm_labels",
        "llm_routing",
        "llm_confidence",
        "llm_reasoning",
        "human_verdict",
        "human_notes",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fieldnames}
            for row in selected
        )

    print(f"Exported {len(selected)} priority disagreement rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
