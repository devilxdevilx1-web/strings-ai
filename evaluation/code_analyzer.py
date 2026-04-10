"""
evaluation/code_analyzer.py
----------------------------
Static analysis of user-submitted Python code for string problems.
Detects inefficiencies, anti-patterns, and missing edge cases
BEFORE sending to the LLM for deeper analysis.
"""

import re
import ast
from typing import List, Dict, Optional, Tuple
from utils.helpers import count_lines, extract_function_names, detect_complexity_hints
from utils.logger import app_logger


# ---------------------------------------------------------------------------
# Issue and finding data structures
# ---------------------------------------------------------------------------

class Issue:
    """Represents a single code quality issue found during analysis."""

    SEVERITY_ERROR   = "error"
    SEVERITY_WARNING = "warning"
    SEVERITY_INFO    = "info"

    def __init__(self, severity: str, category: str, message: str, line: Optional[int] = None):
        self.severity = severity
        self.category = category
        self.message = message
        self.line = line

    def __str__(self) -> str:
        loc = f" (line {self.line})" if self.line else ""
        return f"[{self.severity.upper()}] {self.category}{loc}: {self.message}"


class AnalysisReport:
    """Full static analysis report for a code submission."""

    def __init__(self, code: str):
        self.code = code
        self.issues: List[Issue] = []
        self.function_names: List[str] = []
        self.line_count: int = count_lines(code)
        self.estimated_complexity: str = ""
        self.is_syntactically_valid: bool = True
        self.syntax_error: Optional[str] = None

    def add_issue(self, issue: Issue) -> None:
        self.issues.append(issue)

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == Issue.SEVERITY_ERROR]

    @property
    def warnings(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == Issue.SEVERITY_WARNING]

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    def to_dict(self) -> Dict:
        return {
            "line_count": self.line_count,
            "is_valid": self.is_syntactically_valid,
            "syntax_error": self.syntax_error,
            "errors": [str(i) for i in self.errors],
            "warnings": [str(i) for i in self.warnings],
            "complexity_hint": self.estimated_complexity,
            "functions": self.function_names
        }

    def to_summary_text(self) -> str:
        """Return a human-readable summary for LLM context injection."""
        lines = [f"Static Analysis Summary ({self.line_count} lines):"]
        if not self.is_syntactically_valid:
            lines.append(f"  ❌ Syntax Error: {self.syntax_error}")
        else:
            lines.append(f"  ✅ Syntax: Valid")
        lines.append(f"  🕐 Estimated Complexity: {self.estimated_complexity}")
        if self.errors:
            lines.append(f"  ❌ Errors ({len(self.errors)}):")
            for e in self.errors[:3]:
                lines.append(f"    - {e.message}")
        if self.warnings:
            lines.append(f"  ⚠️  Warnings ({len(self.warnings)}):")
            for w in self.warnings[:3]:
                lines.append(f"    - {w.message}")
        if not self.issues:
            lines.append("  ✅ No static issues found")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Analyzer class
# ---------------------------------------------------------------------------

class CodeAnalyzer:
    """
    Static analyzer for Python string problem solutions.

    Checks:
    1. Syntax validity (AST parse)
    2. Complexity anti-patterns (nested loops, repeated string concat)
    3. String-specific issues (not using built-ins efficiently)
    4. Missing edge case handling
    5. Variable naming quality
    """

    def analyze(self, code: str) -> AnalysisReport:
        """
        Run full static analysis on the code.

        Args:
            code: Python code string.

        Returns:
            AnalysisReport with all findings.
        """
        report = AnalysisReport(code)

        # 1. Syntax check
        self._check_syntax(code, report)

        # 2. Complexity anti-patterns
        self._check_complexity(code, report)

        # 3. String-specific anti-patterns
        self._check_string_patterns(code, report)

        # 4. Edge case handling
        self._check_edge_cases(code, report)

        # 5. Function and structure
        report.function_names = extract_function_names(code)
        report.estimated_complexity = detect_complexity_hints(code)

        app_logger.debug(
            f"Code analysis done | lines={report.line_count} | "
            f"issues={len(report.issues)}"
        )
        return report

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_syntax(self, code: str, report: AnalysisReport) -> None:
        """Attempt to parse code as AST; record syntax errors."""
        try:
            ast.parse(code)
            report.is_syntactically_valid = True
        except SyntaxError as e:
            report.is_syntactically_valid = False
            report.syntax_error = f"{e.msg} at line {e.lineno}"
            report.add_issue(Issue(
                Issue.SEVERITY_ERROR,
                "Syntax",
                f"{e.msg} at line {e.lineno}",
                e.lineno
            ))

    def _check_complexity(self, code: str, report: AnalysisReport) -> None:
        """Detect common O(n^2) or worse patterns."""
        lines = code.splitlines()

        # Check for string concatenation in loop (O(n^2))
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if re.search(r"\bresult\s*\+=\s*['\"]", stripped) or \
               re.search(r"\bans\s*\+=\s*['\"]", stripped) or \
               re.search(r"\bs\s*\+=\s*['\"]", stripped):
                if any(
                    "for " in lines[j] or "while " in lines[j]
                    for j in range(max(0, i-5), i)
                ):
                    report.add_issue(Issue(
                        Issue.SEVERITY_WARNING,
                        "Performance",
                        "String concatenation in loop is O(n²). "
                        "Use a list and ''.join() instead.",
                        i
                    ))

        # Check for slicing inside loop (possible O(n^2))
        for i, line in enumerate(lines, 1):
            if re.search(r"\[.*:.*\]", line) and any(
                "for " in lines[j] for j in range(max(0, i-3), i)
            ):
                report.add_issue(Issue(
                    Issue.SEVERITY_INFO,
                    "Performance",
                    "String slicing inside a loop may indicate O(n²) behavior. "
                    "Consider if this can be avoided.",
                    i
                ))
                break  # Only report once

    def _check_string_patterns(self, code: str, report: AnalysisReport) -> None:
        """Detect string-specific anti-patterns."""

        # Using list index instead of enumerate
        if re.search(r"for\s+\w+\s+in\s+range\(len\(", code):
            report.add_issue(Issue(
                Issue.SEVERITY_INFO,
                "Style",
                "Consider using 'enumerate(s)' instead of 'range(len(s))' "
                "for cleaner string iteration."
            ))

        # Manual character frequency instead of Counter
        if re.search(r"\[\s*ord\s*\(", code) and "Counter" not in code:
            report.add_issue(Issue(
                Issue.SEVERITY_INFO,
                "Style",
                "Consider using 'collections.Counter' instead of manual "
                "ord()-based frequency arrays for clarity."
            ))

        # Sorting when hashing would suffice (anagram check)
        if re.search(r"sorted\(.*\)\s*==\s*sorted\(", code):
            report.add_issue(Issue(
                Issue.SEVERITY_INFO,
                "Performance",
                "Sorting for anagram check is O(n log n). "
                "Using Counter comparison is O(n)."
            ))

        # Naive substring check
        if re.search(r"\.find\(|\.index\(", code):
            report.add_issue(Issue(
                Issue.SEVERITY_INFO,
                "Performance",
                "Built-in .find()/.index() uses O(n*m) search. "
                "For repeated pattern matching, consider KMP."
            ))

    def _check_edge_cases(self, code: str, report: AnalysisReport) -> None:
        """Check for common missing edge case handling."""

        # Empty string check
        if "def " in code and 'if not s' not in code and 'if len(s) == 0' not in code:
            report.add_issue(Issue(
                Issue.SEVERITY_INFO,
                "Edge Cases",
                "Consider explicitly handling empty string input (if not s: return ...)."
            ))

        # No return statement in function
        if "def " in code and "return" not in code:
            report.add_issue(Issue(
                Issue.SEVERITY_WARNING,
                "Correctness",
                "Function has no return statement. Ensure the result is returned."
            ))