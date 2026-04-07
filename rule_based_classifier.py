"""
Rule-Based Comment Classifier for Rhode Instagram Comments.
Uses keyword matching and a reduced taxonomy aligned to the LLM prompt.

Categories:
  - purchase_intent
  - customer_support_issue
  - product_feedback
  - brand_controversy
  - creator_partnership
  - positive_or_other
"""

import csv
import re
import os

INPUT_CSV = os.path.join(os.path.dirname(__file__), "comments_dataset.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "rule_based_results.csv")

# ---------------------------------------------------------------------------
# Keyword / pattern banks
# ---------------------------------------------------------------------------

PURCHASE_INTENT_PATTERNS = [
    r"\b(where|how)\s+(can|do|to)\s+(i|we)\s*(buy|get|order|find|purchase)\b",
    r"\b(available|availability)\s+(in|at)\b",
    r"\b(ship|shipping)\s+(to|in)\b",
    r"\bwhen\s+(is|are|will|does)\s+(it|this|the|rhode)\b",
    r"\b(restock|re-stock)\b",
    r"\bwhat\s+(shade|color|shades|lip\s*liner|lip\s*color|brand)\b",
    r"\b(which|what)\s+(product|shade|color|fragrance|scent)\b",
    r"\b(sephora|ulta|target)\b",
    r"\bwhen\s+(in|at)\b",
    r"\bcome\s+to\b",
    r"\bneed\s+(this|these|it)\s+(in|at)\b",
    r"\b(price|cost|how much)\b",
    r"\bis\s+(that|this)\s+(a|an)\b.*\?",
    r"\bwhat\s+(is|are)\s+(the|those)\b",
    r"\bwho\s+makes\b",
    r"\bdoes\s+(it|this|anyone|rhode)\b.*\?",
    r"\bcan\s+(we|i|you)\s+(get|have|buy)\b",
    # Geographic availability requests
    r"\b(ship|deliver|launch|release|available|availability|sephora|ulta|come)\b.*\b(brazil|brasil|mexico|méxico|india|europe|france|sweden|scandinavia|italy|korea|japan|israel|peru|uk|australia)\b",
    r"\b(brazil|brasil|mexico|méxico|india|europe|france|sweden|scandinavia|italy|korea|japan|israel|peru|uk|australia)\b.*\b(please|when|ship|deliver|launch|release|available|sephora|ulta)\b",
    r"\bwhen\s+(in|at|for)\s+\w+\s*(please|\?|🙏)",
    r"\b(please|pls)\b.*\b(ship|deliver|launch|release)\b.*\b(to|in)\b",
]

CUSTOMER_SUPPORT_PATTERNS = [
    r"\b(waiting|waited)\s+(for|on)\s+(my|the|an)\s+(order|shipment|package)\b",
    r"\b(never\s+received|didn.t\s+receive|hasn.t\s+arrived)\b",
    r"\b(refund|return|exchange|broken|damaged)\b",
    r"\b(customer\s+service|support\s+team|help\s+me)\b",
    r"\b(order\s+number|tracking)\b",
    r"\b(my|the)\s+(order|package|shipment)\b.*\b(lost|missing|late|delayed)\b",
    r"\b(case|packaging|bottle|cap|applicator)\b.*\b(broke|broken|damaged)\b",
]

PRODUCT_FEEDBACK_PATTERNS = [
    r"\b(broke\s+out|break\s+out|breakout|acne\s+worse)\b",
    r"\b(doesn.t\s+work|didn.t\s+work|not\s+work)\b",
    r"\b(overpriced|over\s*priced|too\s+expensive|rip\s*off|ripoff)\b",
    r"\b(decreasing|shrink|smaller)\s+(the\s+)?(size|bottle|product)\b",
    r"\b(same\s+price)\b.*\b(small|less|decrease)\b",
    r"\b(sucks|terrible|worst|awful|horrible|trash|garbage)\b",
    r"\b(never\s+buy|won.t\s+buy|wouldn.t\s+buy|stopped\s+buying)\b",
    r"\b(disappointed|disappointing|waste\s+of\s+money)\b",
    r"\bcan.t\s+sell\b",
    r"\b(cheap|flimsy|sticky|greasy)\b.*\b(product|formula|texture)\b",
    r"\bkeeping\s+(them\s+)?at\s+the\s+same\s+price\b",
    r"\b(please|pls)\s+(make|create|release|drop|launch|do)\b",
    r"\b(we\s+need|i\s+need|give\s+us|need\s+a)\s+(a\s+)?(bronzer|eyeshadow|brush|merch|hoodie|perfume|mist|mask|palette|lip\s*liner)\b",
    r"\b(wish|hoping|hope)\s+(you|rhode|hailey|she)\s+(would|could|will)\s+(make|create|release)\b",
    r"\b(when\s+(are|is)\s+(the\s+)?(bronzer|eyeshadow|brush|palette|merch))\b",
    r"\b(bronzer|eyeshadow|brush|palette|face\s*mask|sleeping\s*mask|hoodies?|merch)\b.*\b(please|pls|when|coming|need|want)\b",
    r"\b(please|pls)\b.*\b(bronzer|eyeshadow|brush|palette|face\s*mask|sleeping\s*mask|hoodies?|merch|mist|perfume)\b",
    r"\b(new\s+(shade|product|scent|color|line))\b",
    r"\b(you\s+should\s+(make|create|do|release|launch))\b",
    r"\b(can\s+you\s+make|idea\s+for)\b",
    r"\b(waiting\s+for\s+(the\s+)?(bronzer|eyeshadow|brush|palette))\b",
    r"\bwhere.s\s+the\s+(bronzer|eyeshadow|palette)\b",
    r"\b(still\s+waiting\s+for)\s+(bronzer|eyeshadow|pocket)\b",
    r"\b(glazing\s+milk)\s+(as\s+a\s+)?mist\b",
    r"\b(without\s+coconut)\b",
    r"\b(acne\s+prone)\b.*\b(version|formula|without)\b",
]

BRAND_CONTROVERSY_PATTERNS = [
    r"\b(fake|phony|fraud|scam|problematic)\b",
    r"\b(toxic\s+positivity)\b",
    r"\b(nepo\s*baby|nepotism)\b",
    r"\b(boycott|cancel|cancelled)\b",
    r"\b(diddy|p\s*diddy|sean\s+combs)\b",
    r"\b(racist|racism|appropriat)\b",
    r"\b(stealing|stole|copied|copycat)\b",
    r"\b(lawsuit|sued|suing)\b",
    r"\b(selena|jelena|justin)\b.*\b(hate|bully|mean|beef|drama)\b",
    r"\b(bully|bullied|bullying)\b.*\b(hailey|bieber)\b",
    r"\b(hailey|bieber)\b.*\b(bully|bullied|bullying)\b",
    r"\b(hate\s+(her|hailey|you))\b",
    r"\b(witch|ugly|plastic\s+surgery|fake\s+face|fake\s+lips)\b",
    r"\b(giant\s+face|wide\s+face|wide\s+jaw)\b",
    r"\b(eau\s*d.nepo)\b",
    r"\b(try\s*ing\s+to\s*o?\s+hard)\b",
]

CREATOR_PARTNERSHIP_PATTERNS = [
    r"\b(collab(orate|oration)?\s+with|partner\s+with|work\s+with|work\s+together)\b",
    r"\b(pr\s+list|send\s+pr|pr\s+package)\b",
    r"\b(ugc|content\s+creator|influencer)\b",
    r"\b(dm\s+me|check\s+(my|out\s+my)|link\s+in\s+bio)\b",
    r"\b(share\s+my\s+(latest|blog|post))\b",
    r"\b(i.m\s+a\s+creator|i\s+create\s+content)\b",
]
def classify_rule_based(comment: str) -> tuple[str, str]:
    """
    Returns (category, routing_decision).
    Checks patterns in priority order (highest-risk first).
    """
    text = comment.lower().strip()

    # 1. Brand controversy (highest priority)
    for pat in BRAND_CONTROVERSY_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return "brand_controversy", "ESCALATE to brand / comms review"

    # 2. Customer support issue
    for pat in CUSTOMER_SUPPORT_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return "customer_support_issue", "ROUTE to CX queue"

    # 3. Product feedback
    for pat in PRODUCT_FEEDBACK_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return "product_feedback", "ROUTE to product team"

    # 4. Creator partnership
    for pat in CREATOR_PARTNERSHIP_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return "creator_partnership", "ROUTE to influencer partnerships"

    # 5. Purchase intent
    for pat in PURCHASE_INTENT_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return "purchase_intent", "ROUTE to sales / community response"

    # 6. Default: positive or other
    return "positive_or_other", "NO ACTION needed"


def main():
    with open(INPUT_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        comments = list(reader)

    results = []
    for row in comments:
        category, routing = classify_rule_based(row["comment"])
        results.append({
            "id": row["id"],
            "username": row["username"],
            "comment": row["comment"],
            "source": row["source"],
            "rule_category": category,
            "rule_routing": routing,
        })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "username", "comment", "source", "rule_category", "rule_routing"],
        )
        writer.writeheader()
        writer.writerows(results)

    # Print summary
    from collections import Counter
    cats = Counter(r["rule_category"] for r in results)
    print("Rule-Based Classification Summary")
    print("=" * 50)
    for cat, count in cats.most_common():
        print(f"  {cat:35s} {count:>5d}")
    print(f"  {'TOTAL':35s} {len(results):>5d}")
    print(f"\nResults written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
