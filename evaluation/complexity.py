"""
evaluation/complexity.py
------------------------
Complexity classification and explanation utilities for STRINGS AI.
Maps pattern names to typical complexities and provides
educational complexity breakdowns.
"""

from typing import Dict, Tuple, Optional


# ---------------------------------------------------------------------------
# Complexity registry: pattern → (time, space, explanation)
# ---------------------------------------------------------------------------

PATTERN_COMPLEXITY: Dict[str, Tuple[str, str, str]] = {
    "Sliding Window": (
        "O(n)",
        "O(k)",
        "Each element is added/removed from the window at most once. "
        "k is the constraint size (e.g., number of distinct chars)."
    ),
    "Hashing": (
        "O(n)",
        "O(k)",
        "Single pass to build frequency map. "
        "k is the number of unique characters (at most 26 for lowercase)."
    ),
    "Two Pointers": (
        "O(n)",
        "O(1)",
        "Two pointers together scan the string once. "
        "No extra data structures needed."
    ),
    "Dynamic Programming": (
        "O(n²)",
        "O(n²)",
        "Typically fills an n×n table for two-string DP problems. "
        "Can be reduced to O(n) space with rolling array optimization."
    ),
    "Trie": (
        "O(m)",
        "O(ALPHA × m × n)",
        "Each insert/search is O(m) where m is word length. "
        "Total space depends on alphabet size, word length, and word count."
    ),
    "KMP": (
        "O(n + m)",
        "O(m)",
        "O(m) to build the failure function, O(n) to scan the text. "
        "m is pattern length, n is text length."
    ),
    "Backtracking": (
        "O(n × 2ⁿ)",
        "O(n)",
        "Explores all 2ⁿ possible partitions in worst case. "
        "Space is O(n) for the recursion stack."
    ),
    "Rolling Hash": (
        "O(n + m)",
        "O(1)",
        "Rolling hash updates in O(1) per step. "
        "Worst case O(n×m) if many hash collisions occur."
    ),
    "General": (
        "Depends on approach",
        "Depends on approach",
        "Analyze your specific solution."
    )
}


# ---------------------------------------------------------------------------
# Complexity helper class
# ---------------------------------------------------------------------------

class ComplexityAnalyzer:
    """
    Provides complexity information based on detected patterns
    and code structure.
    """

    def get_pattern_complexity(
        self,
        pattern_name: str
    ) -> Tuple[str, str, str]:
        """
        Get typical complexity for a given pattern.

        Args:
            pattern_name: Algorithmic pattern name.

        Returns:
            Tuple of (time, space, explanation).
        """
        return PATTERN_COMPLEXITY.get(
            pattern_name,
            PATTERN_COMPLEXITY["General"]
        )

    def explain_complexity(self, time: str, space: str, pattern: str = "") -> str:
        """
        Generate a human-readable complexity explanation.

        Args:
            time: Time complexity string (e.g., "O(n)").
            space: Space complexity string.
            pattern: Optional pattern name for context.

        Returns:
            Formatted explanation string.
        """
        lines = [
            f"**Time Complexity:** `{time}`",
            f"**Space Complexity:** `{space}`"
        ]

        if pattern and pattern in PATTERN_COMPLEXITY:
            _, _, explanation = PATTERN_COMPLEXITY[pattern]
            lines.append(f"\n**Why:** {explanation}")

        # General complexity notes
        notes = self._get_complexity_notes(time)
        if notes:
            lines.append(f"\n**Note:** {notes}")

        return "\n".join(lines)

    def _get_complexity_notes(self, time: str) -> str:
        """Return contextual notes for common complexity classes."""
        notes = {
            "O(1)": "Constant time — ideal!",
            "O(log n)": "Logarithmic — very efficient.",
            "O(n)": "Linear — optimal for most string problems.",
            "O(n log n)": "Common for sorting-based solutions.",
            "O(n²)": "Quadratic — acceptable for n ≤ 10³, too slow for n ≥ 10⁴.",
            "O(m*n)": "Common for two-string DP. Acceptable for m, n ≤ 10³.",
            "O(2ⁿ)": "Exponential — only feasible for very small inputs (n ≤ 20).",
        }
        # Normalize for lookup
        t = time.replace(" ", "").replace("×", "*")
        for key, note in notes.items():
            if key.replace(" ", "") in t or t in key.replace(" ", ""):
                return note
        return ""

    def compare_complexities(
        self,
        approach_a: str,
        approach_b: str,
        time_a: str,
        time_b: str
    ) -> str:
        """
        Compare two approaches and explain which is better.

        Args:
            approach_a: Name of first approach.
            approach_b: Name of second approach.
            time_a: Time complexity of approach A.
            time_b: Time complexity of approach B.

        Returns:
            Comparison explanation string.
        """
        return (
            f"**{approach_a}** — Time: `{time_a}`\n"
            f"**{approach_b}** — Time: `{time_b}`\n\n"
            f"For most string problems, `{approach_b}` would be preferred "
            f"if it achieves a lower complexity class."
        )


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def get_complexity_for_pattern(pattern: str) -> Tuple[str, str]:
    """Quick lookup: return (time, space) for a pattern."""
    time, space, _ = PATTERN_COMPLEXITY.get(pattern, ("N/A", "N/A", ""))
    return time, space


def format_complexity_line(time: str, space: str) -> str:
    """Return a one-line formatted complexity string."""
    return f"Time: `{time}` | Space: `{space}`"