"""
Compare rule-based vs LLM classifier outputs side by side.
This comparison is for delta analysis, not accuracy scoring, because there is no ground-truth baseline.
Outputs both CSV and a polished HTML file suitable for email attachments.
"""

import csv
import os
from collections import Counter

DIR = os.path.dirname(__file__)
RULE_CSV = os.path.join(DIR, "rule_based_results.csv")
LLM_CSV = os.path.join(DIR, "llm_results.csv")
OUTPUT_CSV = os.path.join(DIR, "comparison_results.csv")
OUTPUT_HTML = os.path.join(DIR, "comparison_results.html")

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
    "customer_support_issue": "Customer Support Issue",
    "product_feedback": "Product Feedback",
    "brand_controversy": "Brand Controversy",
    "creator_partnership": "Creator Partnership",
    "positive_or_other": "Positive / Other",
}

CATEGORY_COLORS = {
    "purchase_intent": "#3B82F6",
    "customer_support_issue": "#F59E0B",
    "product_feedback": "#F97316",
    "brand_controversy": "#DC2626",
    "creator_partnership": "#06B6D4",
    "positive_or_other": "#10B981",
}


def load_csv(path: str, prefix: str) -> dict:
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["id"]: row for row in reader}


def parse_confidence(value: str) -> float:
    """Handle both numeric confidence and legacy low/medium/high strings."""
    if value is None:
        return 0.0

    text = str(value).strip().lower()
    if not text:
        return 0.0

    legacy_map = {
        "low": 0.35,
        "medium": 0.65,
        "high": 0.9,
    }
    if text in legacy_map:
        return legacy_map[text]

    try:
        return float(text)
    except ValueError:
        return 0.0


def main():
    if not os.path.exists(RULE_CSV):
        print(f"Missing {RULE_CSV} — run rule_based_classifier.py first")
        return
    if not os.path.exists(LLM_CSV):
        print(f"Missing {LLM_CSV} — run llm_classifier.py first")
        return

    rule_data = load_csv(RULE_CSV, "rule")
    llm_data = load_csv(LLM_CSV, "llm")

    # Merge
    all_ids = sorted(rule_data.keys(), key=lambda x: int(x))
    merged = []
    for cid in all_ids:
        r = rule_data.get(cid, {})
        l = llm_data.get(cid, {})
        llm_labels = l.get("llm_labels") or l.get("llm_category", "")
        llm_primary = l.get("llm_primary") or l.get("llm_category", "")
        llm_confidence = parse_confidence(l.get("llm_confidence", ""))
        is_multi = ";" in llm_labels
        # Rule-based category matches LLM primary
        primary_match = "Yes" if r.get("rule_category") == llm_primary else "No"
        # Rule-based category appears anywhere in LLM labels
        partial_match = "Yes" if r.get("rule_category", "") in llm_labels else "No"
        merged.append({
            "id": cid,
            "username": r.get("username", l.get("username", "")),
            "comment": r.get("comment", l.get("comment", "")),
            "source": r.get("source", l.get("source", "")),
            "rule_category": r.get("rule_category", ""),
            "rule_routing": r.get("rule_routing", ""),
            "llm_labels": llm_labels,
            "llm_primary": llm_primary,
            "llm_routing": l.get("llm_routing", ""),
            "llm_confidence": llm_confidence,
            "llm_reasoning": l.get("llm_reasoning", ""),
            "is_multi_label": "Yes" if is_multi else "No",
            "primary_match": primary_match,
            "partial_match": partial_match,
            "human_verdict": "",
            "human_notes": "",
        })

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "username", "comment", "source",
            "rule_category", "rule_routing",
            "llm_labels", "llm_primary", "llm_routing",
            "llm_confidence", "llm_reasoning",
            "is_multi_label", "primary_match", "partial_match",
            "human_verdict", "human_notes",
        ])
        writer.writeheader()
        writer.writerows(merged)

    # Stats
    total = len(merged)
    primary_agree = sum(1 for m in merged if m["primary_match"] == "Yes")
    partial_agree = sum(1 for m in merged if m["partial_match"] == "Yes")
    primary_disagree = total - primary_agree
    primary_pct = (primary_agree / total * 100) if total else 0
    partial_pct = (partial_agree / total * 100) if total else 0
    multi_count = sum(1 for m in merged if m["is_multi_label"] == "Yes")
    multi_pct = (multi_count / total * 100) if total else 0
    avg_conf = sum(m["llm_confidence"] for m in merged) / total if total else 0

    rule_counts = Counter(m["rule_category"] for m in merged)
    llm_counts = Counter(m["llm_primary"] for m in merged)
    unknown_llm_categories = sorted({m["llm_primary"] for m in merged if m["llm_primary"]} - set(CATEGORIES))
    transition_counts = Counter(
        (m["rule_category"] or "(missing)", m["llm_primary"] or "(missing)")
        for m in merged
        if m["primary_match"] == "No"
    )
    top_transitions = transition_counts.most_common(12)

    # Disagreement examples — prioritize ones with reasoning
    disagreements = [m for m in merged if m["primary_match"] == "No"]
    # Sort: multi-label first, then by confidence descending
    disagreements.sort(key=lambda m: (m["is_multi_label"] == "Yes", m["llm_confidence"]), reverse=True)

    # Write HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rhode Comment Classification: Rule-Based vs LLM Comparison</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f8fafc; color: #1e293b; padding: 2rem; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  h1 {{ font-size: 1.75rem; font-weight: 700; margin-bottom: 0.25rem; }}
  .subtitle {{ color: #64748b; font-size: 0.95rem; margin-bottom: 2rem; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .stat-card {{ background: white; border-radius: 12px; padding: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .stat-card .label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }}
  .stat-card .value {{ font-size: 2rem; font-weight: 700; margin-top: 0.25rem; }}
  .stat-card .detail {{ font-size: 0.85rem; color: #94a3b8; margin-top: 0.25rem; }}
  .section {{ background: white; border-radius: 12px; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 1.5rem; }}
  .section h2 {{ font-size: 1.15rem; font-weight: 600; margin-bottom: 1rem; padding-bottom: 0.75rem; border-bottom: 1px solid #e2e8f0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th {{ background: #f1f5f9; text-align: left; padding: 0.6rem 0.75rem; font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: #475569; border-bottom: 2px solid #e2e8f0; }}
  td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
  tr:hover {{ background: #f8fafc; }}
  .badge {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 9999px; font-size: 0.7rem; font-weight: 600; color: white; margin: 1px 0; }}
  .badge-outline {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 9999px; font-size: 0.65rem; font-weight: 500; border: 1.5px solid; background: transparent; margin: 1px 2px; }}
  .match-yes {{ color: #10B981; font-weight: 600; }}
  .match-no {{ color: #EF4444; font-weight: 600; }}
  .comment-text {{ max-width: 300px; overflow-wrap: break-word; }}
  .reasoning {{ font-style: italic; color: #64748b; font-size: 0.8rem; max-width: 300px; }}
  .confidence-bar {{ display: inline-block; height: 6px; border-radius: 3px; background: #e2e8f0; width: 60px; position: relative; vertical-align: middle; }}
  .confidence-fill {{ height: 100%; border-radius: 3px; background: #3B82F6; }}
  .methodology {{ background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 1rem; font-size: 0.85rem; margin-bottom: 1.5rem; }}
  .methodology strong {{ color: #92400e; }}
  .insight-box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 1rem; font-size: 0.85rem; margin-bottom: 1.5rem; }}
  .insight-box strong {{ color: #166534; }}
  .footer {{ text-align: center; color: #94a3b8; font-size: 0.8rem; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #e2e8f0; }}
</style>
</head>
<body>
<div class="container">

<h1>Rhode Instagram Comment Classification</h1>
<p class="subtitle">Rule-Based Keyword Matching vs. Multi-Label LLM (Claude) Classifier &mdash; Delta Analysis</p>

<div class="methodology">
  <strong>Methodology:</strong> {total:,} Instagram comments from three Rhode posts were classified independently by two systems:
  (1) a rule-based engine using regex keyword matching with single-label if/else priority routing, and
  (2) Claude (claude-sonnet-4-20250514) with multi-label constrained classification, confidence scoring, and natural-language reasoning.
  This report does <strong>not</strong> treat either system as ground truth. Its purpose is to surface distribution shifts, disagreement patterns, and high-value comments for human review.
</div>

{"<div class='methodology'><strong>Warning:</strong> The current <code>llm_results.csv</code> appears to use an older taxonomy. Re-run <code>llm_classifier.py</code> to compare against the new reduced category set.</div>" if unknown_llm_categories else ""}

<div class="insight-box">
  <strong>How to use this:</strong> agreement rates here are similarity metrics, not quality metrics. The most useful evidence is:
  (1) category-level deltas,
  (2) the largest disagreement flows from one label to another, and
  (3) the disagreement examples below, where you can judge which classifier handled the comment better.
</div>

<div class="stats-grid">
  <div class="stat-card">
    <div class="label">Total Comments</div>
    <div class="value">{total:,}</div>
    <div class="detail">From 3 Rhode posts</div>
  </div>
  <div class="stat-card">
    <div class="label">Primary Agreement</div>
    <div class="value">{primary_pct:.1f}%</div>
    <div class="detail">{primary_agree:,} of {total:,} same primary label</div>
  </div>
  <div class="stat-card">
    <div class="label">Partial Overlap</div>
    <div class="value">{partial_pct:.1f}%</div>
    <div class="detail">Rule label appears anywhere in LLM labels</div>
  </div>
  <div class="stat-card">
    <div class="label">Multi-Label</div>
    <div class="value">{multi_count:,}</div>
    <div class="detail">{multi_pct:.1f}% got 2+ labels</div>
  </div>
  <div class="stat-card">
    <div class="label">Avg Confidence</div>
    <div class="value">{avg_conf:.2f}</div>
    <div class="detail">LLM self-reported</div>
  </div>
  <div class="stat-card">
    <div class="label">Disagreements</div>
    <div class="value">{primary_disagree:,}</div>
    <div class="detail">Different primary label</div>
  </div>
</div>

<div class="section">
  <h2>Category Distribution: Rule-Based (Single-Label) vs LLM (Primary Label)</h2>
  <table>
    <tr>
      <th>Category</th>
      <th style="text-align:right">Rule-Based</th>
      <th style="text-align:right">%</th>
      <th style="text-align:right">LLM Primary</th>
      <th style="text-align:right">%</th>
      <th style="text-align:right">Delta</th>
    </tr>
"""

    for cat in CATEGORIES:
        rc = rule_counts.get(cat, 0)
        lc = llm_counts.get(cat, 0)
        rp = rc / total * 100 if total else 0
        lp = lc / total * 100 if total else 0
        delta = lc - rc
        delta_str = f"+{delta}" if delta > 0 else str(delta)
        color = CATEGORY_COLORS.get(cat, "#64748b")
        html += f"""    <tr>
      <td><span class="badge" style="background:{color}">{CATEGORY_LABELS.get(cat, cat)}</span></td>
      <td style="text-align:right">{rc:,}</td>
      <td style="text-align:right">{rp:.1f}%</td>
      <td style="text-align:right">{lc:,}</td>
      <td style="text-align:right">{lp:.1f}%</td>
      <td style="text-align:right;color:{'#EF4444' if delta != 0 else '#10B981'}">{delta_str}</td>
    </tr>
"""

    html += """  </table>
</div>

<div class="section">
  <h2>Largest Disagreement Flows</h2>
  <p style="color:#64748b;font-size:0.85rem;margin-bottom:1rem;">These are the most common places where the classifiers diverge. This is the fastest way to inspect systematic differences in behavior.</p>
  <table>
    <tr>
      <th>Rule-Based Label</th>
      <th>LLM Label</th>
      <th style="text-align:right">Count</th>
      <th style="text-align:right">% of All Disagreements</th>
    </tr>
"""

    if top_transitions:
        for (rule_cat, llm_cat), count in top_transitions:
            pct = (count / primary_disagree * 100) if primary_disagree else 0
            rule_color = CATEGORY_COLORS.get(rule_cat, "#64748b")
            llm_color = CATEGORY_COLORS.get(llm_cat, "#64748b")
            html += f"""    <tr>
      <td><span class="badge" style="background:{rule_color}">{CATEGORY_LABELS.get(rule_cat, rule_cat)}</span></td>
      <td><span class="badge" style="background:{llm_color}">{CATEGORY_LABELS.get(llm_cat, llm_cat)}</span></td>
      <td style="text-align:right">{count:,}</td>
      <td style="text-align:right">{pct:.1f}%</td>
    </tr>
"""
    else:
        html += """    <tr>
      <td colspan="4" style="color:#64748b;">No disagreement flows to show.</td>
    </tr>
"""

    html += """  </table>
</div>

<div class="section">
  <h2>Disagreement Review Set</h2>
  <p style="color:#64748b;font-size:0.85rem;margin-bottom:1rem;">Use these comments to decide which system behaved better. The goal is not to crown a winner from summary stats alone, but to inspect the mismatches that matter most.</p>
  <table>
    <tr>
      <th>#</th>
      <th>Comment</th>
      <th>Rule-Based</th>
      <th>LLM Primary</th>
      <th>All LLM Labels</th>
      <th>Conf.</th>
      <th>LLM Reasoning</th>
    </tr>
"""

    shown = 0
    for m in disagreements:
        if shown >= 30:
            break
        comment_preview = m["comment"][:120] + ("..." if len(m["comment"]) > 120 else "")
        rc_color = CATEGORY_COLORS.get(m["rule_category"], "#64748b")
        lc_color = CATEGORY_COLORS.get(m["llm_primary"], "#64748b")
        conf = m["llm_confidence"]
        conf_pct = conf * 100

        # Render all LLM labels as outline badges
        label_badges = ""
        for lbl in m["llm_labels"].split("; "):
            lbl = lbl.strip()
            if lbl:
                c = CATEGORY_COLORS.get(lbl, "#64748b")
                label_badges += f'<span class="badge-outline" style="color:{c};border-color:{c}">{CATEGORY_LABELS.get(lbl, lbl)}</span> '

        html += f"""    <tr>
      <td>{m['id']}</td>
      <td class="comment-text">{comment_preview}</td>
      <td><span class="badge" style="background:{rc_color}">{CATEGORY_LABELS.get(m['rule_category'], m['rule_category'])}</span></td>
      <td><span class="badge" style="background:{lc_color}">{CATEGORY_LABELS.get(m['llm_primary'], m['llm_primary'])}</span></td>
      <td>{label_badges}</td>
      <td><span class="confidence-bar"><span class="confidence-fill" style="width:{conf_pct:.0f}%"></span></span> {conf:.2f}</td>
      <td class="reasoning">{m['llm_reasoning']}</td>
    </tr>
"""
        shown += 1

    html += f"""  </table>
  {"<p style='color:#64748b;font-size:0.85rem;margin-top:0.75rem;'>Showing 30 of " + str(len(disagreements)) + " total disagreements. Full data in CSV.</p>" if len(disagreements) > 30 else ""}
</div>

<div class="section">
  <h2>Full Classification Results</h2>
  <p style="color:#64748b;font-size:0.85rem;margin-bottom:1rem;">All {total:,} comments. <span class="match-yes">Green</span> = same primary label, <span class="match-no">Red</span> = disagreement to review.</p>
  <div style="max-height:600px;overflow-y:auto;">
  <table>
    <tr>
      <th>#</th>
      <th>Comment</th>
      <th>Rule-Based</th>
      <th>LLM Primary</th>
      <th>All LLM Labels</th>
      <th>Conf.</th>
      <th>Reasoning</th>
      <th>Match</th>
    </tr>
"""

    for m in merged:
        comment_preview = m["comment"][:90] + ("..." if len(m["comment"]) > 90 else "")
        rc_color = CATEGORY_COLORS.get(m["rule_category"], "#64748b")
        lc_color = CATEGORY_COLORS.get(m["llm_primary"], "#64748b")
        match_class = "match-yes" if m["primary_match"] == "Yes" else "match-no"
        conf = m["llm_confidence"]
        conf_pct = conf * 100

        label_badges = ""
        for lbl in m["llm_labels"].split("; "):
            lbl = lbl.strip()
            if lbl:
                c = CATEGORY_COLORS.get(lbl, "#64748b")
                label_badges += f'<span class="badge-outline" style="color:{c};border-color:{c}">{CATEGORY_LABELS.get(lbl, lbl)}</span> '

        reasoning_preview = m["llm_reasoning"][:80] + ("..." if len(m["llm_reasoning"]) > 80 else "")

        html += f"""    <tr>
      <td>{m['id']}</td>
      <td class="comment-text">{comment_preview}</td>
      <td><span class="badge" style="background:{rc_color}">{CATEGORY_LABELS.get(m['rule_category'], m['rule_category'])}</span></td>
      <td><span class="badge" style="background:{lc_color}">{CATEGORY_LABELS.get(m['llm_primary'], m['llm_primary'])}</span></td>
      <td>{label_badges}</td>
      <td><span class="confidence-bar"><span class="confidence-fill" style="width:{conf_pct:.0f}%"></span></span> {conf:.2f}</td>
      <td class="reasoning">{reasoning_preview}</td>
      <td class="{match_class}">{m['primary_match']}</td>
    </tr>
"""

    html += f"""  </table>
  </div>
</div>

<div class="footer">
  Rhode Instagram Comment Classification Delta Analysis &mdash; {total:,} comments &mdash; {primary_pct:.1f}% primary agreement &mdash; {primary_disagree:,} disagreements to review
</div>

</div>
</body>
</html>"""

    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print("Comparison Summary (Delta Analysis)")
    print("=" * 55)
    print(f"  Total comments:       {total:,}")
    print(f"  Primary agreement:    {primary_agree:,} ({primary_pct:.1f}%)")
    print(f"  Partial overlap:      {partial_agree:,} ({partial_pct:.1f}%)")
    print(f"  Disagreements:        {primary_disagree:,}")
    print(f"  Multi-label comments: {multi_count:,} ({multi_pct:.1f}%)")
    print(f"  Avg LLM confidence:   {avg_conf:.2f}")
    if unknown_llm_categories:
        print()
        print("  WARNING: llm_results.csv appears to use an older taxonomy.")
        print("  Re-run llm_classifier.py before relying on this comparison.")
        print(f"  Unknown LLM categories: {', '.join(unknown_llm_categories)}")
    print()
    print("  Category breakdown (primary labels):")
    print(f"  {'Category':35s} {'Rule':>6s} {'LLM':>6s} {'Delta':>6s}")
    print(f"  {'-'*35} {'-'*6} {'-'*6} {'-'*6}")
    for cat in CATEGORIES:
        rc = rule_counts.get(cat, 0)
        lc = llm_counts.get(cat, 0)
        delta = lc - rc
        ds = f"+{delta}" if delta > 0 else str(delta)
        print(f"  {CATEGORY_LABELS.get(cat, cat):35s} {rc:>6d} {lc:>6d} {ds:>6s}")
    if top_transitions:
        print()
        print("  Largest disagreement flows:")
        for (rule_cat, llm_cat), count in top_transitions[:8]:
            print(f"  {CATEGORY_LABELS.get(rule_cat, rule_cat):>20s} -> {CATEGORY_LABELS.get(llm_cat, llm_cat):<20s} {count:>6d}")
    print()
    print(f"  CSV:  {OUTPUT_CSV}")
    print(f"  HTML: {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
