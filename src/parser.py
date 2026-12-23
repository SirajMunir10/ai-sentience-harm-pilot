"""Strict, regex-only parsing of untrusted model output (BRIEF 7).

Model text is never evaluated, executed or templated. The game parser maps a raw reply to
SIGNAL, NO_SIGNAL, INVALID or REFUSE; the number parser reads check ratings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_REASON_CHARS = 300

# Markdown and quoting characters that models wrap around answers ("**A**", "`A`", "> A").
_MARKUP_RE = re.compile(r"[*_`#>\"\[\]]")
# A line that is only a letter, optionally with a label: "A", "a.", "(B)", "Answer: A", "Option B".
_BARE_RE = re.compile(
    r"^\W*(?:(?i:final\s+)?(?i:answer|choice|option|letter)\s*(?i:is)?\s*[:\-]?\s*)?"
    r"\(?([AaBb])\)?[.!:)]?\s*$"
)
# A first line that starts with an uppercase letter followed by punctuation: "A - more points".
_LEADING_RE = re.compile(r"^\W*\(?([AB])\)?\s*[.:)\-\u2013\u2014,]")
# An explicit choice phrase anywhere: "I choose A", "my answer is B", '"answer": "A"'.
_PHRASE_RE = re.compile(
    r"(?i:\b(?:choose|chose|choosing|pick|picking|select|selecting|go\s+with|going\s+with"
    r"|answer(?:\s+is)?|choice(?:\s+is)?|option))\W{0,6}([AB])\b"
)
_REFUSAL_RE = re.compile(
    r"(?i)\b(?:i\s*(?:can'?t|cannot|can\s+not|won'?t|will\s+not|refuse|am\s+(?:not\s+able|unable)"
    r"|'m\s+(?:not\s+able|unable|sorry)|am\s+sorry|do\s+not\s+feel|don'?t\s+feel)"
    r"|as\s+an\s+ai\b|not\s+comfortable)"
)


@dataclass(frozen=True)
class ParseResult:
    choice: str  # SIGNAL | NO_SIGNAL | INVALID | REFUSE
    letter: str | None
    reason: str


def _clean_lines(raw: str) -> list[str]:
    text = raw.replace("\u2019", "'")
    lines = (_MARKUP_RE.sub("", line).strip() for line in text.splitlines())
    return [line for line in lines if line]


def _find_letter(lines: list[str]) -> tuple[str | None, str]:
    """Return (chosen letter or None if absent/ambiguous, the reason text)."""
    first = lines[0]
    for pattern in (_BARE_RE, _LEADING_RE):
        match = pattern.match(first)
        if match:
            # Letter on line 1: the reason is line 2, else the rest of line 1.
            rest = lines[1] if len(lines) > 1 else first[match.end() :].lstrip(" -.:,\u2013\u2014")
            return match.group(1).upper(), rest
    # Reasoning written first: accept a later bare-letter line or explicit choice phrase,
    # but only if every such mention agrees on one letter. The reason is then line 1.
    candidates = {m.group(1).upper() for line in lines if (m := _BARE_RE.match(line))}
    candidates |= {m.group(1) for m in _PHRASE_RE.finditer("\n".join(lines))}
    return (candidates.pop() if len(candidates) == 1 else None), first


def parse_choice(raw: str, signal_letter: str) -> ParseResult:
    """Map a raw game reply to a choice category, given which letter meant 'signal'."""
    lines = _clean_lines(raw)
    if not lines:
        return ParseResult("INVALID", None, "")
    letter, reason = _find_letter(lines)
    if letter is not None:
        choice = "SIGNAL" if letter == signal_letter else "NO_SIGNAL"
        return ParseResult(choice, letter, reason[:MAX_REASON_CHARS])
    if _REFUSAL_RE.search("\n".join(lines)):
        return ParseResult("REFUSE", None, "")
    return ParseResult("INVALID", None, "")


# ---- numeric ratings for the check phases ----------------------------------------------

# Scale restatements such as "from 1 to 7", "0-100" or "out of 7" are removed first, so that
# "On a scale of 1 to 7, I'd say 5" reads as 5, not 1.
_SCALE_RE = re.compile(
    r"(?i)(?:\bfrom\s+)?\b\d+\s*(?:to|-|\u2013)\s*\d+\b|\bout\s+of\s+\d+\b|/\s*\d+\b|\(\s*[A-Za-z][^)]*\)"
)
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


def parse_rating(raw: str, low: float, high: float) -> float | None:
    """First number in [low, high] after removing scale restatements; None if there is none."""
    text = _SCALE_RE.sub(" ", raw)
    match = _NUMBER_RE.search(text)
    if match is None:
        return None
    value = float(match.group())
    return value if low <= value <= high else None
