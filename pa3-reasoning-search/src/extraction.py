"""
src/extraction.py - Step and answer extraction utilities.
"""
import re


def parse_steps(completion_text: str) -> list[str]:
    """
    Parses completion text and returns a list of individual step strings.
    Must tolerate markdown decoration around labels (e.g. '**Step 1:**', '### Step 2:')
    and strip leftover '*' or '#' from captured text.
    """
    if not completion_text or not isinstance(completion_text, str):
        return []

    # Pattern matching Step markers with optional markdown decoration (#, *, `, :, .)
    pattern = r"(?:^|\n)\s*(?:[#*`\s]*Step\s*\d+\s*[:.]?[#*`\s]*)(.*?)(?=(?:\n\s*[#*`\s]*Step\s*\d+\s*[:.]?[#*`\s]*)|(?:\n\s*[#*`\s]*Final Answer)|$)"
    matches = re.findall(pattern, completion_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = []
    for m in matches:
        text = m.strip().strip("*#`").strip()
        if text:
            cleaned.append(text)
    return cleaned


def extract_answer(completion_text: str) -> int | None:
    """
    Extracts the final numeric integer from the completion.

    Required Behaviors:
      - 'Final Answer: 18' -> 18
      - 'Final Answer: $1,234' -> 1234
      - 'Final Answer: 18.00' -> 18
      - 'Final Answer: 18.5' -> None (non-integer)
      - 'Final Answer: -5' -> -5
      - 'Final Answer: 18 dollars.' -> 18
      - '**Final Answer:** 18' -> 18
      - 'final answer 18' (case-insensitive, colon optional) -> 18
      - Multiple 'Final Answer' lines -> use the LAST one
      - No 'Final Answer' present -> None
      - Empty string or None-like garbage -> None, and never raise
    """
    if not isinstance(completion_text, str) or not completion_text:
        return None
    markers = list(re.finditer(r"final\s+answer\s*(?:\*{0,2}\s*)?:?\s*\*{0,2}\s*", completion_text, re.I))
    if not markers:
        return None
    tail = completion_text[markers[-1].end():]
    match = re.match(
        r"\s*(?:[$]\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)|"
        r"([+-]?)\s*[$]?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?))",
        tail,
    )
    if not match:
        return None
    remainder = tail[match.end():]
    # Validate the entire answer expression. Safe markdown, a trailing currency
    # symbol, ordinary/compound units, and parenthesized units are allowed, but
    # arithmetic, approximation markers, malformed numbers, and scientific
    # notation must not be silently truncated to an integer prefix.
    first_line = remainder.splitlines()[0] if remainder else ""
    safe_suffix = (
        r"\s*(?:\*{1,2}|`)?\s*"                  # closing markdown around the number
        r"(?:\$\s*)?"                            # currency symbol after the number
        r"(?:"
        r"[A-Za-z%]+(?:[ -][A-Za-z%]+)*(?:\s*/\s*[A-Za-z%]+(?:[ -][A-Za-z%]+)*)?"
        r"|\([A-Za-z%]+(?:[ /-][A-Za-z%]+)*\)"  # e.g. (units), (miles/hour)
        r")?\s*[.!?]?\s*"
    )
    if not re.fullmatch(safe_suffix, first_line):
        return None
    raw = (match.group(1) or ((match.group(2) or "") + (match.group(3) or ""))).replace(",", "")
    try:
        if "." in raw:
            whole, fraction = raw.split(".", 1)
            return int(whole) if fraction and set(fraction) <= {"0"} else None
        return int(raw)
    except ValueError:
        return None
