"""
Loads problem statements ONLY. We deliberately never read/keep the
gold-answer field from the grader's own data file -- the solver must not
have any path, even accidental, to ground truth. The grader process is the
only thing on the machine allowed to know answers.
"""
import json
from dataclasses import dataclass


@dataclass
class Problem:
    idx: int
    statement: str


def load_problems(path: str) -> list[Problem]:
    problems = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            problems.append(Problem(idx=row["problem_idx"], statement=row["problem"]))
    problems.sort(key=lambda p: p.idx)
    return problems