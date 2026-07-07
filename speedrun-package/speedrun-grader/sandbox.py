"""
Minimal Python executor for tool-integrated reasoning.

Scope note: this runs on a trusted, single-tenant research box executing
code the *model itself* generated to help solve a math problem -- it is
not a defense against an adversarial user. Its job is to stop *accidental*
damage from a generated snippet (infinite loop, runaway memory, giant
stdout, stray file writes into the working tree) from derailing a run or a
grader-timing measurement, via a subprocess with a wall-clock timeout and
a throwaway scratch directory. It is not a hard security sandbox (no
seccomp/container/network isolation) -- worth flagging explicitly rather
than implying more protection than it provides.
"""
import subprocess
import sys
import tempfile
import os
import textwrap

DEFAULT_TIMEOUT_S = 10
MAX_OUTPUT_CHARS = 4000

# Pre-import common math tooling so the model doesn't have to spend tokens
# on import boilerplate every call. sympy is optional (best-effort).
_PRELUDE = textwrap.dedent("""
    import math, itertools, functools, collections
    from fractions import Fraction
    try:
        import sympy
        from sympy import symbols, solve, simplify, factorial, binomial, Rational, sqrt, Eq, nsolve
    except ImportError:
        pass
""")


def run_python(code: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    """
    Execute `code` in a fresh subprocess (python -I: isolated mode, ignores
    PYTHONPATH/site dirs/user site-packages for a bit more predictability).
    Returns {"stdout": str, "stderr": str, "timed_out": bool, "returncode": int|None}.
    stdout/stderr are truncated to MAX_OUTPUT_CHARS to keep a runaway
    `print()` loop from blowing up the conversation's token budget.
    """
    full_code = _PRELUDE + "\n" + code
    with tempfile.TemporaryDirectory() as scratch:
        script_path = os.path.join(scratch, "snippet.py")
        with open(script_path, "w") as f:
            f.write(full_code)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=scratch,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            stdout, stderr, rc, timed_out = proc.stdout, proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout or ""
            stderr = (e.stderr or "") + f"\n[killed: exceeded {timeout_s}s timeout]"
            rc, timed_out = None, True

    def trunc(s: str) -> str:
        return s if len(s) <= MAX_OUTPUT_CHARS else s[:MAX_OUTPUT_CHARS] + "\n...[truncated]"

    return {"stdout": trunc(stdout), "stderr": trunc(stderr), "timed_out": timed_out, "returncode": rc}