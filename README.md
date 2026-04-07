# Rhode Comment Classifier Demo

Small demo comparing a rule-based classifier vs. an LLM-based classifier on comments pulled from a few posts on Rhode's Instagram account.

## Recommended files to share

- `rule_based_classifier.py`
- `llm_classifier.py`
- `compare_classifiers.py`
- `comments_dataset.csv`
- `review_priority_subset.csv`
- `email_summary_visual.svg`
- `README.md`

## Local-only files and folders

These should stay local and are ignored by `.gitignore`:

- `.langdetect_tmp/`
- `.mplconfig/`
- `.env`

## API key setup

Do not hardcode API keys in the repository.

Use an environment variable instead:

```bash
export ANTHROPIC_API_KEY="your-key-here"
python3 llm_classifier.py
```

## What the demo shows

- The rule-based classifier works for explicit keyword matches.
- The LLM classifier does better on ambiguous, short, and unstructured comments.
- The comparison output is meant for delta analysis, not ground-truth accuracy scoring.

## Main outputs

- `rule_based_results.csv`
- `llm_results.csv`
- `comparison_results.csv`
- `review_subset.csv`
- `review_priority_subset.csv`
- `email_summary_visual.svg`
