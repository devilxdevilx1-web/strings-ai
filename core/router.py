"""
core/router.py
--------------
Intent router that determines what the user wants to do
and routes the request to the appropriate Solver method.

Intents recognized:
- SOLVE_HINT: "give me a hint"
- SOLVE_STEPS: "explain step by step"
- SOLVE_FULL: "show me the solution"
- ANALYZE_CODE: "analyze my code" / "review this code"
- TEACH_CONCEPT: "teach me about X" / "explain sliding window"
- GENERAL_CHAT: fallback conversational query
"""

import re
from typing import Tuple, Optional
from utils.helpers import normalize_query
from utils.logger import pipeline_logger


# ---------------------------------------------------------------------------
# Intent constants
# ---------------------------------------------------------------------------

class Intent:
    SOLVE_HINT    = "hint"
    SOLVE_STEPS   = "steps"
    SOLVE_FULL    = "solution"
    ANALYZE_CODE  = "analyze"
    TEACH_CONCEPT = "teach"
    GENERAL_CHAT  = "chat"


# ---------------------------------------------------------------------------
# Keyword/regex rules for each intent
# ---------------------------------------------------------------------------

INTENT_RULES = {
    Intent.SOLVE_HINT: [
        r"\bhint\b", r"\bnudge\b", r"\bclue\b",
        r"don'?t.*give.*solution", r"just.*hint",
        r"point.*right.*direction", r"help.*think"
    ],
    Intent.SOLVE_FULL: [
        r"\bsolution\b", r"\bfull.*code\b", r"\bcomplete.*code\b",
        r"\bshow.*code\b", r"\bgive.*answer\b", r"\bsolve.*for.*me\b",
        r"\bfinal.*answer\b", r"\bworking.*code\b"
    ],
    Intent.ANALYZE_CODE: [
        r"\banalyze\b", r"\breview.*code\b", r"\bcheck.*code\b",
        r"\bmy.*code\b", r"\bwhat.*wrong.*code\b", r"\bimprove.*code\b",
        r"\bfix.*code\b", r"\boptimize.*code\b", r"\btime.*complex.*my\b"
    ],
    Intent.TEACH_CONCEPT: [
        r"\bteach\b", r"\bexplain.*pattern\b", r"\bhow.*does.*work\b",
        r"\bwhat.*is.*sliding\b", r"\bwhat.*is.*trie\b",
        r"\bwhat.*is.*dp\b", r"\blearn.*about\b",
        r"\bexplain.*concept\b", r"\bwhat.*is.*kmp\b",
        r"\bwhat.*is.*two.*pointer\b", r"\bintroduce.*me\b"
    ],
    Intent.SOLVE_STEPS: [
        r"\bstep.*by.*step\b", r"\bwalk.*through\b", r"\bexplain.*approach\b",
        r"\bhow.*to.*solve\b", r"\bapproach\b", r"\balgorithm\b",
        r"\bstrategy\b", r"\bmethod\b", r"\bhow.*would.*you\b"
    ]
}

# Topics that trigger TEACH intent even without explicit "teach" keyword
TEACHABLE_TOPICS = [
    "sliding window", "two pointers", "trie", "dynamic programming",
    "kmp", "knuth morris pratt", "rabin karp", "rolling hash",
    "backtracking", "hashing", "prefix tree", "suffix array",
    "manacher", "z algorithm", "edit distance", "lcs", "lps"
]


# ---------------------------------------------------------------------------
# Router class
# ---------------------------------------------------------------------------

class Router:
    """
    Classifies user input into intents and extracts relevant metadata.
    Works alongside the mode selector in the UI — the UI mode takes
    precedence, but Router can also infer intent from the query text.
    """

    def route(
        self,
        query: str,
        ui_mode: Optional[str] = None
    ) -> Tuple[str, Optional[str]]:
        """
        Determine the intent and any extracted topic for the query.

        Args:
            query: Raw user input string.
            ui_mode: Mode explicitly selected in the UI (overrides inference).

        Returns:
            Tuple of (intent_string, topic_or_None).
            topic is set for TEACH intent (e.g., "Sliding Window").
        """
        normalized = normalize_query(query)

        # UI mode always wins if explicitly set
        if ui_mode and ui_mode in (
            Intent.SOLVE_HINT, Intent.SOLVE_STEPS,
            Intent.SOLVE_FULL, Intent.ANALYZE_CODE
        ):
            pipeline_logger.debug(f"Router: UI mode override → {ui_mode}")
            return ui_mode, None

        # Check for code in the query (strong signal for ANALYZE)
        if self._contains_code(query):
            pipeline_logger.debug("Router: code detected → ANALYZE")
            return Intent.ANALYZE_CODE, None

        # Check TEACH intent (teachable topic mentioned)
        topic = self._extract_teach_topic(normalized)
        if topic:
            pipeline_logger.debug(f"Router: teachable topic → TEACH | topic={topic}")
            return Intent.TEACH_CONCEPT, topic

        # Score each intent by rule matches
        scores = {}
        for intent, rules in INTENT_RULES.items():
            match_count = sum(
                1 for rule in rules if re.search(rule, normalized, re.IGNORECASE)
            )
            if match_count > 0:
                scores[intent] = match_count

        if scores:
            best_intent = max(scores, key=scores.get)
            pipeline_logger.debug(f"Router: rule match → {best_intent} | scores={scores}")
            return best_intent, None

        # Default: step-by-step (most educational default)
        pipeline_logger.debug("Router: no match → default STEPS")
        return Intent.SOLVE_STEPS, None

    def _contains_code(self, query: str) -> bool:
        """
        Heuristic: does the query contain a code snippet?
        Looks for code block markers or common Python patterns.
        """
        code_signals = [
            "```", "def ", "class ", "for i in", "while ",
            "return ", "    if ", "    for ", "print("
        ]
        return any(sig in query for sig in code_signals)

    def _extract_teach_topic(self, normalized_query: str) -> Optional[str]:
        """
        Extract a teachable topic from the query if present.

        Returns:
            Canonical topic name (e.g., "Sliding Window"), or None.
        """
        topic_map = {
            "sliding window": "Sliding Window",
            "two pointer": "Two Pointers",
            "two pointers": "Two Pointers",
            "trie": "Trie",
            "prefix tree": "Trie",
            "dynamic programming": "Dynamic Programming",
            "dp ": "Dynamic Programming",
            "kmp": "KMP",
            "knuth morris pratt": "KMP",
            "rabin karp": "Hashing",
            "rolling hash": "Hashing",
            "hashing": "Hashing",
            "backtracking": "Backtracking",
            "lcs": "Dynamic Programming",
            "edit distance": "Dynamic Programming",
            "palindrome": "Dynamic Programming"
        }
        for keyword, topic in topic_map.items():
            if keyword in normalized_query:
                return topic
        return None