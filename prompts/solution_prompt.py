"""
prompts/solution_prompt.py
"""
from typing import Optional, List
from models.problem_model import Problem


def build_solution_prompt(
    user_query: str,
    problem: Optional[Problem] = None,
    detected_patterns: Optional[List[str]] = None,
) -> str:
    parts = []

    if problem:
        parts.append("=== PROBLEM ===")
        parts.append(f"Title: {problem.title} [{problem.difficulty}]")
        parts.append(f"Description: {problem.description}")
        if problem.examples:
            ex = problem.examples[0]
            parts.append(f"Example: Input={ex.input} → Output={ex.output}")
        if problem.constraints:
            parts.append(f"Constraints: {'; '.join(problem.constraints[:3])}")
        if problem.hints:
            parts.append("Key insights:")
            for h in problem.hints:
                parts.append(f"  - {h}")
        parts.append("")

    if detected_patterns:
        parts.append(f"Detected patterns: {', '.join(detected_patterns)}")
        parts.append("")

    parts.append(f"User request: {user_query}")
    parts.append("")
    parts.append("=== YOUR TASK ===")
    parts.append("Provide the COMPLETE OPTIMAL SOLUTION:")
    parts.append("")
    parts.append("1. **Problem restatement** (1 sentence)")
    parts.append("2. **Pattern Used** and WHY it applies")
    parts.append("3. **Intuition**: Key insight in 2-3 sentences")
    parts.append("4. **Full Python Code**: Optimal solution with inline comments")
    parts.append("5. **Time Complexity**: O(?) with justification")
    parts.append("6. **Space Complexity**: O(?) with justification")
    parts.append("7. **Why it works**: Brief correctness explanation")
    parts.append("8. **Alternative approaches**: 1-2 alternatives with trade-offs")
    parts.append("9. **Follow-up problems**: 1-2 harder related problems")

    return "\n".join(parts)


def build_pattern_explanation_prompt(
    pattern_name: str,
    user_query: str,
    pattern_info_str: Optional[str] = None,
) -> str:
    parts = [f"User wants to understand: {user_query}", ""]

    if pattern_info_str:
        parts.append("=== PATTERN REFERENCE DATA ===")
        parts.append(pattern_info_str)
        parts.append("")

    parts.append(f"=== EXPLAIN THE '{pattern_name.upper()}' PATTERN ===")
    parts.append("")
    parts.append("1. **What is it?** — Core concept in plain English")
    parts.append("2. **The mental model** — An analogy or visual metaphor")
    parts.append("3. **When to use it** — What signals suggest this pattern?")
    parts.append("4. **General template** — Canonical Python code skeleton")
    parts.append("5. **Worked example** — Apply the pattern step by step")
    parts.append("6. **Common pitfalls** — Mistakes beginners make")
    parts.append("7. **Classic problems** — 3 problems that use this pattern")

    return "\n".join(parts)


def build_code_analysis_prompt(
    user_code: str,
    user_query: str,
    problem: Optional[Problem] = None,
) -> str:
    parts = []

    if problem:
        parts.append(f"=== PROBLEM CONTEXT: {problem.title} ===")
        parts.append(f"Description: {problem.description}")
        if problem.examples:
            ex = problem.examples[0]
            parts.append(f"Example: Input={ex.input} → Output={ex.output}")
        parts.append(
            f"Optimal: {problem.time_complexity} time, {problem.space_complexity} space"
        )
        parts.append("")

    parts.append("=== USER'S CODE ===")
    parts.append("```python")
    parts.append(user_code)
    parts.append("```")
    parts.append("")
    if user_query:
        parts.append(f"User says: {user_query}")
        parts.append("")
    parts.append("=== YOUR TASK ===")
    parts.append("Perform a thorough code review:")
    parts.append("1. **Correctness**: Does it produce correct output? Any bugs?")
    parts.append("2. **Time Complexity**: What does the user's code run at?")
    parts.append("3. **Space Complexity**: Ditto for space")
    parts.append("4. **Inefficiencies**: Specific suboptimal lines/patterns")
    parts.append("5. **Edge cases missed**: What inputs would break this?")
    parts.append("6. **Code quality**: Variable names, readability, style")
    parts.append("7. **Improved version**: Show improved code with comments if needed")

    return "\n".join(parts)