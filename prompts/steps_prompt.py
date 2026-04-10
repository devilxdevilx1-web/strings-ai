"""
prompts/steps_prompt.py
"""
from typing import Optional, List
from models.problem_model import Problem


def build_steps_prompt(
    user_query: str,
    problem: Optional[Problem] = None,
    detected_patterns: Optional[List[str]] = None,
) -> str:
    parts = []

    if problem:
        parts.append("=== PROBLEM CONTEXT ===")
        parts.append(f"Title: {problem.title} [{problem.difficulty}]")
        parts.append(f"Description: {problem.description}")
        if problem.examples:
            ex = problem.examples[0]
            parts.append(f"Example: Input={ex.input} → Output={ex.output}")
        parts.append(f"Optimal approach: {problem.optimal_approach}")
        parts.append(f"Complexity: {problem.time_complexity} time, {problem.space_complexity} space")
        parts.append("")

    if detected_patterns:
        parts.append(f"Relevant patterns: {', '.join(detected_patterns)}")
        parts.append("")

    parts.append(f"User request: {user_query}")
    parts.append("")
    parts.append("=== YOUR TASK ===")
    parts.append("Provide a complete STEP-BY-STEP solution walkthrough:")
    parts.append("")
    parts.append("1. **Intuition** (2-3 sentences): What is the key insight?")
    parts.append("2. **Pattern**: Name the pattern(s) and why they apply.")
    parts.append("3. **Algorithm Steps** (numbered): Walk through each logical step.")
    parts.append("4. **Dry Run**: Trace through the first example showing variable values.")
    parts.append("5. **Complete Code**: Full Python solution with inline comments.")
    parts.append("6. **Complexity Analysis**: Time and space with justification.")
    parts.append("7. **Edge Cases**: List 2-3 edge cases to consider.")

    return "\n".join(parts)