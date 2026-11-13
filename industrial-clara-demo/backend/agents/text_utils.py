"""
Shared text post-processing helpers for CLARA agents.

Small edge models (0.5B) running on Foundry Local sometimes degenerate into
repetition: repeating a step with an incrementing number, restating the same
sentence inside a paragraph, or echoing the same bullet block until they hit the
token limit. These helpers deterministically bound and clean that output so the
demo never shows a runaway wall of repeated text (and so the backend never
spends 2+ minutes generating one looping answer).
"""
from __future__ import annotations

import re
from typing import List

_STEP_RE = re.compile(r"^\s*(?:\*\*\s*)?step\s+\d+\s*[:.)\-]\s*(.*)$", re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _norm(s: str) -> str:
    """Lowercase + collapse non-alphanumerics for loose equality comparison."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _dedup_sentences(line: str) -> str:
    """Drop repeated sentences within a single line (in-paragraph loop guard)."""
    parts = _SENT_SPLIT.split(line)
    if len(parts) < 3:
        return line
    seen = set()
    kept: List[str] = []
    for p in parts:
        n = _norm(p)
        if n and n in seen:
            break  # paragraph started repeating itself -> stop here
        if n:
            seen.add(n)
        kept.append(p)
    return " ".join(kept).strip()


def collapse_repetition(text: str, max_steps: int = 12) -> str:
    """
    Bound and de-loop model output:
      * remove repeated sentences inside a paragraph,
      * stop emitting once a numbered-step body exactly repeats,
      * cap the number of numbered steps (runaway-loop guard),
      * skip repeated bullet/prose lines,
      * renumber surviving steps sequentially.
    Distinct, legitimate content is preserved.
    """
    if not text:
        return text

    out: List[str] = []
    seen_cores = set()
    step_no = 0

    for raw in text.splitlines():
        line = _dedup_sentences(raw.rstrip())
        stripped = line.strip()
        if not stripped:
            out.append(line)
            continue

        m = _STEP_RE.match(stripped)
        if m:
            body = re.sub(r"\*\*\s*$", "", m.group(1)).strip()
            core = _norm(body)
            if core and core in seen_cores:
                break  # tight step loop -> stop
            if step_no >= max_steps:
                break  # too many steps -> almost certainly looping
            if core:
                seen_cores.add(core)
            step_no += 1
            out.append(f"Step {step_no}: {body}")
            continue

        core = _norm(stripped)
        if core and core in seen_cores:
            continue  # repeated bullet/prose line -> skip
        if core:
            seen_cores.add(core)
        out.append(line)

    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)
