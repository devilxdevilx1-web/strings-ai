"""
prompts/hint_prompt.py
"""
from typing import Optional, List
from models.problem_model import Problem


def build_hint_prompt(
    user_query: str,
    problem: Optional[Problem] = None,
    hint_number: int = 1,
    prior_hints_given: Optional[List[str]] = None,
) -> str:
    parts = []
    if problem:
        parts.append(f"Problem: {problem.title}")
        parts.append(f"Description: {problem.description}")
        if problem.examples:
            ex = problem.examples[0]
            parts.append(f"Example: Input={ex.input}, Output={ex.output}")
        parts.append(f"Known optimal patterns: {', '.join(problem.patterns)}")
        parts.append("")

    if prior_hints_given:
        parts.append("Hints already given:")
        for i, h in enumerate(prior_hints_given, 1):
            parts.append(f"  Hint {i}: {h}")
        parts.append("")

    parts.append(f"User is asking: {user_query}")
    parts.append(f"This is hint number {hint_number}.")
    parts.append("")

    if hint_number == 1:
        parts.append(
            "Give hint #1: Suggest the HIGH-LEVEL PATTERN only. "
            "Do NOT reveal specific steps or data structures. Ask a guiding question."
        )
    elif hint_number == 2:
        parts.append(
            "Give hint #2: Suggest the SPECIFIC DATA STRUCTURE. "
            "Still don't reveal the full algorithm."
        )
    else:
        parts.append(
            f"Give hint #{hint_number}: Reveal a SPECIFIC ALGORITHM STEP. "
            "You can show a partial snippet."
        )

    parts.append("\nRespond in prose — no full code solutions.")
    return "\n".join(parts)