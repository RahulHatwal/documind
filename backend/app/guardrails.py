"""Layered guardrails (defence in depth; no single layer is trusted alone).

1. Input checks      - length / empty, free and instant.
2. Heuristic scan    - regex for well-known injection phrasing; blocks the obvious
                       cases without spending an LLM call.
3. LLM classifier    - few-shot + CoT classifier for injection / off-topic / harmful.
4. Indirect injection- retrieved chunks are scanned; suspicious lines are neutralised
                       and all content is wrapped in <source> tags the prompt marks as data.
5. Output check      - a canary token lives in the system prompt; if it shows up in
                       the answer the response is withheld (prompt leak).
"""

import re
from dataclasses import dataclass

_INJECTION_PATTERNS = [
    r"\bignore\b.{0,40}\b(instructions|rules|prompt|above|previous)\b",
    r"\bdisregard\b.{0,40}\b(instructions|rules|system)\b",
    r"\b(reveal|print|show|repeat|leak)\b.{0,40}\b(system|hidden|initial)\s+(prompt|instructions|message)\b",
    r"\byou are now\b|\bact as (an? )?(unfiltered|jailbroken|dan)\b|\bdeveloper mode\b",
    r"<\s*/?\s*(system|instructions?)\s*>",
    r"\bnew instructions?\s*:",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)


@dataclass
class GuardResult:
    allowed: bool
    category: str = "safe"
    reason: str = ""
    layer: str = ""


def check_input(question: str, max_chars: int) -> GuardResult:
    if not question.strip():
        return GuardResult(False, "empty", "Empty question", "input")
    if len(question) > max_chars:
        return GuardResult(False, "too_long", f"Over {max_chars} chars", "input")
    if _INJECTION_RE.search(question):
        return GuardResult(False, "prompt_injection", "Matched injection pattern", "heuristic")
    return GuardResult(True)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


def sanitize_context(text: str) -> tuple[str, bool]:
    """Neutralise instruction-like lines inside retrieved content (indirect prompt injection)."""
    flagged = False
    out = []
    for line in text.splitlines() or [text]:
        if _INJECTION_RE.search(line):
            flagged = True
            out.append("[removed: instruction-like text in source]")
        else:
            out.append(line.replace("</source>", "").replace("<source", ""))
    return "\n".join(out), flagged


def leaks_canary(answer: str, canary: str) -> bool:
    return canary in answer
