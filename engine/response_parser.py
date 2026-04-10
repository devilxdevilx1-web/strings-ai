"""
engine/response_parser.py
=========================
Parses raw LLM text into SolverResponse objects.
"""

import re
from typing import List, Optional
from models.problem_model import SolverResponse
from utils.helpers import extract_code_blocks
from utils.logger import get_logger

logger = get_logger(__name__)

PATTERN_KEYWORDS = {
    "sliding_window":      ["sliding window", "window", "expand", "shrink window"],
    "hashing":             ["hashmap", "hash map", "dictionary", "counter", "frequency"],
    "two_pointers":        ["two pointer", "two-pointer", "left pointer", "right pointer"],
    "trie":                ["trie", "prefix tree", "trienode"],
    "dynamic_programming": ["dynamic programming", "dp[", "memoization", "subproblem"],
}


class ResponseParser:

    def parse(
        self,
        raw_response: str,
        mode: str,
        problem_title: str = "",
        detected_patterns: Optional[List[str]] = None,
        known_time_complexity: str = "",
        known_space_complexity: str = "",
        related_problems: Optional[List[str]] = None,
    ) -> SolverResponse:
        if not raw_response or not raw_response.strip():
            return self._fallback(mode)

        cleaned = self._clean(raw_response)
        code_blocks = extract_code_blocks(cleaned)
        code_snippet = code_blocks[0] if code_blocks else None

        # Extract complexity from response if not provided
        time_c = known_time_complexity or self._extract_complexity(cleaned, "time")
        space_c = known_space_complexity or self._extract_complexity(cleaned, "space")

        return SolverResponse(
            mode=mode,
            problem_title=problem_title or "String Problem",
            detected_patterns=detected_patterns or [],
            content=cleaned,
            code_snippet=code_snippet,
            time_complexity=time_c,
            space_complexity=space_c,
            related_problems=related_problems or [],
        )

    def parse_analysis(self, raw_response: str, user_code: str) -> SolverResponse:
        return self.parse(raw_response, mode="analyze", problem_title="Code Analysis")

    def parse_error(self, error: Exception, mode: str) -> SolverResponse:
        return SolverResponse(
            mode=mode,
            problem_title="Error",
            detected_patterns=[],
            content=(
                "⚠️ Could not connect to Ollama.\n\n"
                "Make sure Ollama is running:\n"
                "```bash\nollama serve\n```\n"
                "Then pull a model:\n"
                "```bash\nollama pull mistral\n```"
            ),
            error=str(error),
        )

    # ── Private ────────────────────────────────────────────────────────────

    def _clean(self, text: str) -> str:
        preambles = [
            r"^Sure!?\s*", r"^Of course!?\s*", r"^Great(question)?!?\s*",
            r"^Certainly!?\s*", r"^Absolutely!?\s*", r"^Happy to help!?\s*",
        ]
        for p in preambles:
            text = re.sub(p, "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return "\n".join(line.rstrip() for line in text.split("\n")).strip()

    def _extract_complexity(self, text: str, kind: str) -> str:
        label = "Time" if kind == "time" else "Space"
        m = re.search(rf"{label}\s+Complexity[:\s]+([O|o]\([^\)]+\))", text)
        if m:
            return m.group(1)
        m = re.search(r"O\([^\)]+\)", text)
        return m.group(0) if m else ""

    def _fallback(self, mode: str) -> SolverResponse:
        return SolverResponse(
            mode=mode,
            problem_title="No Response",
            detected_patterns=[],
            content=(
                "I couldn't generate a response. "
                "Check that Ollama is running (`ollama serve`) "
                "and a model is loaded (`ollama pull mistral`)."
            ),
            error="Empty LLM response",
        )