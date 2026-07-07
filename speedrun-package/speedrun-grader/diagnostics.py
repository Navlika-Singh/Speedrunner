"""
Cheap, model-agnostic heuristic to flag likely degenerate looping in a long
generation, so a human (or later, an automated give-up policy) can tell
"genuinely long chain-of-thought" apart from "stuck repeating itself"
without having to read the whole transcript.

Approach: word 8-grams over the tail of the text. Genuine reasoning
constantly introduces new numbers/sub-steps, so 8-grams rarely repeat.
Looping/repetition produces the same phrase over and over, so the
unique-8-gram fraction collapses toward 0.

This is a diagnostic signal only -- not used to make any submission
decision in the baseline.
"""


import re

_HEDGE_PHRASES = [
    "wait,", "wait ", "hmm", "let me reconsider", "hold on", "actually,",
    "let me recheck", "i made an error", "that's wrong", "let me redo",
    "on second thought", "let me double check", "let me double-check",
]


def hedge_marker_count(text: str) -> int:
    """
    Cheap secondary triage signal: count backtracking/uncertainty phrases
    in a chain-of-thought. NOT a reliable per-problem correctness signal on
    its own (models backtrack on both hard-and-eventually-right and
    hard-and-still-wrong problems) -- used only as a tiebreaker after the
    primary triage signal (did it converge to a boxed answer within the
    triage token budget at all), to nudge "converged but visibly
    struggled" problems slightly later than "converged cleanly" ones.
    """
    t = text.lower()
    return sum(t.count(p) for p in _HEDGE_PHRASES)


def repetition_score(text: str, tail_chars: int = 6000, n: int = 8) -> float:
    """
    Returns a score in [0, 1]: 0 = no repeated n-grams in the tail
    (healthy), closer to 1 = heavily repetitive (likely looping).
    """
    tail = text[-tail_chars:] if len(text) > tail_chars else text
    words = tail.split()
    if len(words) < n + 5:
        return 0.0  # too short to judge

    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    unique = len(set(grams))
    total = len(grams)
    return round(1.0 - (unique / total), 3)


def diagnose(text: str) -> str:
    score = repetition_score(text)
    if score > 0.5:
        return f"LIKELY LOOPING (repetition_score={score})"
    elif score > 0.2:
        return f"some repetition (repetition_score={score})"
    else:
        return f"looks diverse (repetition_score={score})"