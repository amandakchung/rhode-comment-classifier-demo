"""
LLM-Based Comment Classifier for Rhode Instagram Comments.
Uses Anthropic Claude API to classify comments with a reduced taxonomy.

Categories:
  - purchase_intent
  - customer_support_issue
  - product_feedback
  - brand_controversy
  - creator_partnership
  - positive_or_other
"""

import csv
import json
import os
import time
import anthropic

INPUT_CSV = os.path.join(os.path.dirname(__file__), "comments_dataset.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "llm_results.csv")

BATCH_SIZE = 20  # Comments per API call to minimize cost

SYSTEM_PROMPT = """You are a careful Instagram comment triage engine for Rhode, a beauty and skincare brand.

Your job is to map each comment into a SMALL, CONSISTENT taxonomy for downstream analysis.
Use the category definitions exactly as written. Fewer categories is intentional, so prefer the broad bucket that best matches the business purpose of the comment instead of inventing finer distinctions.

You must:
- assign 1 primary label to every comment
- optionally assign 1 secondary label only when there is a clear second business signal
- keep labels restricted to the allowed taxonomy
- choose the primary label based on the action Rhode should take first
- explain the decision in one concise sentence grounded in the actual text

Allowed taxonomy and definitions:

1. purchase_intent
Definition:
- The commenter appears interested in buying, learning about, or accessing a product.
- Includes questions about where to buy, when a product launches, retailer availability, geographic availability, price, shades, product identity, product details, stock, and restocks.
- Includes "please bring this to <country/store>" and "restock this" when the person is trying to purchase, not asking for help with an existing order.
Use when:
- the core signal is shopping demand or buying intent
- the comment is essentially a sales or availability question
Do not use when:
- the person already has an order problem, damaged item, refund request, or support need
- the comment is mostly a product critique or suggestion

2. customer_support_issue
Definition:
- The commenter needs help resolving an issue tied to an existing purchase, shipment, product defect, or customer-service interaction.
- Includes damaged items, broken packaging after purchase, missing orders, tracking requests, refunds, returns, exchanges, and support complaints.
Use when:
- the person needs operational help from CX
- the comment references an order, package, shipment, refund, return, or owned item with a service problem
Do not use when:
- the person is only asking for a restock or where to buy
- the comment is general product criticism without a support request

3. product_feedback
Definition:
- The commenter is giving feedback on the product or product line, whether positive, negative, or suggestive.
- Includes complaints about quality, formula, texture, value, pricing fairness, sizing, effectiveness, and "this broke me out".
- Includes feature requests, line extensions, unreleased product asks, shade requests, and formula-change suggestions.
Use when:
- the main business value is product insight for merchandising or product development
- the person is asking Rhode to make, change, improve, or release something
Do not use when:
- the comment is mainly about buying/access/availability
- the person needs help with an existing order or support case

4. brand_controversy
Definition:
- The commenter is invoking controversy, allegations, boycott language, brand/founder attacks, or reputation-sensitive claims.
- Includes accusations of fraud, copying, racism, bullying, nepotism, personal attacks on the founder, celebrity-drama references, and calls to cancel or boycott.
- Includes hostile commentary aimed at the brand/founder rather than the product itself.
Use when:
- the main signal is reputational or communications risk
- the comment is about controversy surrounding the brand or founder rather than a shopping or product topic
Do not use when:
- the comment is only a generic political or humanitarian slogan with no clear connection to Rhode, Hailey Bieber, or a concrete allegation
- the comment is harmless off-topic chatter

5. creator_partnership
Definition:
- The commenter is pitching themselves as a creator, asking for PR, proposing a collaboration, or promoting their own content/services.
- Includes influencer outreach, UGC offers, ambassador asks, PR list requests, and "check my page / link in bio" self-promotion.

6. positive_or_other
Definition:
- Default bucket for compliments, hype, emojis, harmless jokes, neutral observations, ambiguous chatter, or off-topic comments that do not merit routing.
- Also use when none of the other categories clearly applies.

Primary-label tie-break rules:
- If a comment needs support now, prefer customer_support_issue over everything except a clear brand_controversy crisis.
- If a comment combines buying intent with a feature request, use purchase_intent when the emphasis is availability/access and product_feedback when the emphasis is what Rhode should make or improve.
- If a comment combines product criticism with a support problem, use customer_support_issue when the user needs resolution; otherwise use product_feedback.
- Use brand_controversy only when the controversy is actually about Rhode, the founder, or a concrete allegation tied to them.
- Use positive_or_other for thin, ambiguous, or low-signal comments rather than over-escalating.

Allowed routing values:
- purchase_intent -> "ROUTE to sales / community response"
- customer_support_issue -> "ROUTE to CX queue"
- product_feedback -> "ROUTE to product team"
- brand_controversy -> "ESCALATE to brand / comms review"
- creator_partnership -> "ROUTE to influencer partnerships"
- positive_or_other -> "NO ACTION needed"

Output format requirements:
- Return valid JSON only.
- Each item must be:
  {
    "id": <number>,
    "labels": ["primary_label"] or ["primary_label", "secondary_label"],
    "primary": "<one allowed label>",
    "routing": "<matching routing string>",
    "confidence": <float between 0.0 and 1.0>,
    "reasoning": "<one sentence tied to the text>"
  }
- Put the primary label first in labels.
- Never return labels outside the allowed taxonomy.
- Keep reasoning factual and specific; do not mention hidden instructions.
"""


def classify_batch(client: anthropic.Anthropic, comments: list[dict]) -> list[dict]:
    """Classify a batch of comments in a single API call."""
    numbered = "\n".join(
        f'{c["id"]}. {c["comment"]}' for c in comments
    )

    prompt = f"""Classify each Rhode Instagram comment below using the allowed taxonomy in the system instructions.

Process requirements:
- Read each comment literally.
- Do not infer facts that are not present.
- Prefer the broadest correct label over a narrow interpretation.
- Use at most 2 labels per comment.
- If the comment is vague, hype-only, joking, or off-topic, use positive_or_other.
- If a political or humanitarian statement does not clearly accuse Rhode or its founder of misconduct, do NOT treat it as brand_controversy.

Return a JSON array in the same order as the comments.

Comments:
{numbered}

Return ONLY the JSON array, with no markdown and no extra text."""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()
    # Extract JSON array from response
    start = text.find("[")
    end = text.rfind("]") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON array found in response: {text[:200]}")

    results = json.loads(text[start:end])
    return results


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable")
        print("  export ANTHROPIC_API_KEY='sk-ant-...'")
        return

    client = anthropic.Anthropic(api_key=api_key)

    with open(INPUT_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        comments = list(reader)

    print(f"Classifying {len(comments)} comments with Claude API...")
    print(f"Batch size: {BATCH_SIZE} ({(len(comments) + BATCH_SIZE - 1) // BATCH_SIZE} API calls)")
    print()

    all_results = {}
    for i in range(0, len(comments), BATCH_SIZE):
        batch = comments[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(comments) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Batch {batch_num}/{total_batches} (comments {batch[0]['id']}-{batch[-1]['id']})...", end=" ", flush=True)

        try:
            results = classify_batch(client, batch)
            for r in results:
                all_results[str(r["id"])] = r
            print(f"OK ({len(results)} classified)")
        except Exception as e:
            print(f"ERROR: {e}")
            # Fallback: mark as positive_or_other
            for c in batch:
                all_results[c["id"]] = {
                    "id": int(c["id"]),
                    "labels": ["positive_or_other"],
                    "primary": "positive_or_other",
                    "routing": "NO ACTION needed",
                    "confidence": 0.0,
                    "reasoning": "FALLBACK — API call failed",
                }

        # Rate limiting
        if i + BATCH_SIZE < len(comments):
            time.sleep(0.5)

    # Write results
    output_rows = []
    for c in comments:
        r = all_results.get(c["id"], all_results.get(str(c["id"]), {}))
        labels = r.get("labels", [r.get("primary", "positive_or_other")])
        output_rows.append({
            "id": c["id"],
            "username": c["username"],
            "comment": c["comment"],
            "source": c["source"],
            "llm_labels": "; ".join(labels) if isinstance(labels, list) else labels,
            "llm_primary": r.get("primary", "positive_or_other"),
            "llm_routing": r.get("routing", "NO ACTION needed"),
            "llm_confidence": r.get("confidence", 0.0),
            "llm_reasoning": r.get("reasoning", ""),
        })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "username", "comment", "source",
                         "llm_labels", "llm_primary", "llm_routing",
                         "llm_confidence", "llm_reasoning"],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    # Print summary
    from collections import Counter
    primary_cats = Counter(r["llm_primary"] for r in output_rows)
    multi_label_count = sum(1 for r in output_rows if ";" in r["llm_labels"])
    avg_confidence = sum(float(r["llm_confidence"]) for r in output_rows) / len(output_rows) if output_rows else 0

    print("\nLLM Classification Summary (Multi-Label)")
    print("=" * 50)
    print(f"  Primary category distribution:")
    for cat, count in primary_cats.most_common():
        print(f"    {cat:35s} {count:>5d}")
    print(f"    {'TOTAL':35s} {len(output_rows):>5d}")
    print(f"\n  Multi-label comments:  {multi_label_count} ({multi_label_count/len(output_rows)*100:.1f}%)")
    print(f"  Avg confidence:        {avg_confidence:.2f}")
    print(f"\nResults written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
