"""
Pull a final candidate answer string out of raw model output.

Kept deliberately separate from the solver loop so extraction logic can be
improved/tested independently, and so it's obviously the same code path for
every model (no per-problem or per-model special-casing).
"""
import re

_BOXED_RE = re.compile(r"\\boxed\{")


def _extract_last_boxed(text: str) -> str | None:
    """Find the last \\boxed{...}, handling nested braces."""
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start:i - 1].strip()


_PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def extract_python_code(raw_text: str) -> str | None:
    """
    Return the LAST fenced ```python ... ``` block in the text (the system
    prompt for the single-shot program-of-thought variant asks for exactly
    one, as the final step, so "last" is the intended one if the model
    happens to show scratch code earlier too).
    """
    matches = _PYTHON_BLOCK_RE.findall(raw_text)
    return matches[-1].strip() if matches else None


_ANSWER_LINE_RE = re.compile(r"ANSWER:\s*(-?\d+)")


def extract_answer_from_stdout(stdout: str) -> str | None:
    """Pull the integer out of the program's own 'ANSWER: <int>' print line
    (the format the program-of-thought system prompt asks the generated
    code to print), taking the LAST such line in case of scratch prints."""
    matches = _ANSWER_LINE_RE.findall(stdout)
    return matches[-1] if matches else None


_FINAL_ANSWER_RE = re.compile(
    r"(?:final answer|answer is|answer:)\s*[:\-]?\s*\$?\\?\(?([\-\d/.,\\a-zA-Z^{} ]+?)\)?\$?\s*\.?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_candidate(raw_text: str) -> str | None:
    """
    Strategy, in order:
      1. Last \\boxed{...} in the (post-thinking) text -- standard for
         AIME-style CoT models.
      2. A trailing "final answer is X" / "answer: X" line.
      3. None (caller decides how to treat a missing extraction --
         typically: don't submit, or submit as a wasted low-confidence
         guess only if truly nothing else to do).

    Only looks at text *after* a </think> tag if present, since chain-of-
    thought models often float scratch \\boxed{} guesses mid-reasoning that
    get corrected later.
    """
    text = raw_text
    if "</think>" in text:
        text = text.split("</think>")[-1]

    boxed = _extract_last_boxed(text)
    if boxed:
        return _clean(boxed)

    m = None
    for m in _FINAL_ANSWER_RE.finditer(text):
        pass  # take the last match
    if m:
        return _clean(m.group(1))

    return None


def _clean(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = s.rstrip(".")
    return s