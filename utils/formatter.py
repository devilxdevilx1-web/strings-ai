"""
utils/formatter.py
==================
Response formatting utilities for the STRINGS AI system.
"""

from typing import List, Optional, Dict, Any
from models.problem_model import Problem, PatternInfo, SolverResponse


# ─── Top-level functions called by pipeline.py ────────────────────────────────

def format_response(response: SolverResponse) -> str:
    """Convert a SolverResponse into display-ready markdown."""
    if response is None:
        return "⚠️ No response generated."

    mode_icons = {
        "hint":     "💡",
        "steps":    "🪜",
        "solution": "✅",
        "analyze":  "🔍",
        "teach":    "📘",
    }
    icon = mode_icons.get(response.mode, "🤖")
    mode_label = response.mode.replace("_", " ").title()

    parts = [f"### {icon} {mode_label}\n", response.content]

    if response.code_snippet:
        parts.append(f"\n```python\n{response.code_snippet}\n```")

    if response.time_complexity or response.space_complexity:
        parts.append(
            f"\n**Complexity:** Time `{response.time_complexity}` | "
            f"Space `{response.space_complexity}`"
        )

    if response.related_problems:
        parts.append("\n**Related Problems:** " + ", ".join(response.related_problems))

    return "\n\n".join(parts)


def format_error_response(error_msg: str) -> str:
    """Format an error into a user-friendly markdown message."""
    return (
        "### ⚠️ Something went wrong\n\n"
        f"```\n{error_msg}\n```\n\n"
        "Please check that Ollama is running (`ollama serve`) and try again."
    )


def format_pattern_card(pattern):
    """
    Safely formats pattern data (supports both dict and object).
    """

    def get(key, default=None):
        if isinstance(pattern, dict):
            return pattern.get(key, default)
        return getattr(pattern, key, default)

    name = get("name", "Unknown Pattern")
    description = get("description", "")
    when_to_use_list = get("when_to_use", []) or []
    signals_list = get("signals", []) or []
    keywords_list = get("keywords", []) or []

    when_to_use = "\n".join(f"- {w}" for w in when_to_use_list)
    signals = ", ".join(signals_list[:6])
    keywords = ", ".join(keywords_list[:6])

    return f"""
## 🎯 {name}

{description}

### 🧠 When to use:
{when_to_use if when_to_use else "Not specified"}

### ⚡ Signals:
{signals if signals else "Not specified"}

### 🔑 Keywords:
{keywords if keywords else "Not specified"}
"""


# ─── ResponseFormatter class (used by UI) ─────────────────────────────────────

class ResponseFormatter:
    """Formats AI responses and data objects into markdown for Streamlit."""

    DIFFICULTY_COLORS = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}

    PATTERN_ICONS = {
        "sliding_window":        "🪟",
        "hashing":               "🗂️",
        "two_pointers":          "👆👆",
        "trie":                  "🌳",
        "dynamic_programming":   "🧩",
        "unknown":               "❓",
    }

    @classmethod
    def format_response(cls, response: SolverResponse) -> str:
        return format_response(response)

    @classmethod
    def format_problem_card(cls, problem: Problem) -> str:
        diff_icon = cls.DIFFICULTY_COLORS.get(
            problem.difficulty.lower() if isinstance(problem.difficulty, str)
            else problem.difficulty.value.lower(), "⚪"
        )
        examples = ""
        for i, ex in enumerate(problem.examples[:2], 1):
            examples += f"\n**Example {i}:**\n```\nInput: {ex.input}\nOutput: {ex.output}"
            if ex.explanation:
                examples += f"\nExplanation: {ex.explanation}"
            examples += "\n```"

        pattern_tags = " ".join(f"`{p}`" for p in problem.patterns)
        return (
            f"### 📋 {problem.id}: {problem.title}\n\n"
            f"{diff_icon} **{problem.difficulty}** | Patterns: {pattern_tags}\n\n"
            f"**Description:** {problem.description}\n"
            f"{examples}\n\n"
            f"**Time:** `{problem.time_complexity}` | **Space:** `{problem.space_complexity}`\n\n"
            f"**Tags:** {' '.join(f'`{t}`' for t in problem.tags)}"
        )

    @classmethod
    def format_pattern_card(cls, pattern: PatternInfo) -> str:
        return format_pattern_card(pattern)

    @classmethod
    def format_hint(cls, hints: List[str], reveal_count: int = 1) -> str:
        to_show = hints[:reveal_count]
        remaining = len(hints) - reveal_count
        parts = ["### 💡 Hints\n"]
        for i, hint in enumerate(to_show, 1):
            parts.append(f"**Hint {i}:** {hint}")
        if remaining > 0:
            parts.append(f"\n_💭 {remaining} more hint(s) available — ask for more!_")
        return "\n\n".join(parts)

    @classmethod
    def format_complexity_analysis(cls, complexity: Dict[str, Any]) -> str:
        lines = ["### 📊 Complexity Analysis\n"]
        if "time" in complexity:
            lines.append(f"**Time Complexity:** `{complexity['time']}`")
        if "space" in complexity:
            lines.append(f"**Space Complexity:** `{complexity['space']}`")
        if "notes" in complexity:
            lines.append(f"\n**Notes:** {complexity['notes']}")
        if complexity.get("issues"):
            lines.append("\n**⚠️ Issues Found:**")
            for issue in complexity["issues"]:
                lines.append(f"- {issue}")
        if complexity.get("suggestions"):
            lines.append("\n**✅ Suggestions:**")
            for s in complexity["suggestions"]:
                lines.append(f"- {s}")
        return "\n".join(lines)

    @classmethod
    def format_session_stats(cls, stats: Dict[str, Any]) -> str:
        return (
            f"**📊 Session Stats**\n\n"
            f"- Messages: {stats.get('message_count', 0)}\n"
            f"- Queries: {stats.get('query_count', 0)}\n"
            f"- Patterns Studied: {len(stats.get('patterns_seen', []))}\n"
            f"- Level: **{stats.get('skill_level', 'beginner').title()}**"
        )

    @classmethod
    def format_welcome(cls) -> str:
        return (
            "## 🧵 Welcome to STRINGS AI\n\n"
            "Your **fully offline** AI tutor for string algorithm problems.\n\n"
            "**What I can do:**\n"
            "- 🔍 Detect patterns (Sliding Window, Hashing, DP, Trie, Two Pointers)\n"
            "- 💡 Give progressive hints\n"
            "- 🪜 Walk through solutions step-by-step\n"
            "- ✅ Show full optimal solutions\n"
            "- 🔬 Analyze your code\n\n"
            "---\n"
            "_Running fully offline using Ollama._"
        )

    @staticmethod
    def _score_bar(score: int, max_score: int = 10) -> str:
        filled = int((score / max_score) * 10)
        return f"{'█' * filled}{'░' * (10 - filled)}"