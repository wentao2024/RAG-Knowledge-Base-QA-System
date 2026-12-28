"""
Evaluation utility functions — no external dependencies, easy to unit-test.
"""
import re


def extract_score(text: str) -> float:
    """Extract a 0-1 numeric score from LLM output."""
    text = text.strip()
    match = re.search(r"(\d+\.?\d*)", text)
    if match:
        score = float(match.group(1))
        return min(max(score, 0.0), 1.0)
    return 0.5
