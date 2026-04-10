"""
core/problem_classifier.py
==========================
Classifies user queries against the known problem database (problems.json).
Uses keyword overlap scoring to find the best matching problem.
Also classifies the intent of the query (asking for solution, hint, etc.)

This module works entirely offline with no LLM calls.
"""

import re
from typing import List, Optional, Tuple, Dict
from models.problem_model import Problem, ResponseMode
from models.user_model import UserSession
from utils.helpers import load_json, extract_keywords, keyword_overlap_score
from utils.logger import get_logger

logger = get_logger(__name__)


# ─── Intent Classification Signals ───────────────────────────────────────────

# Keywords that suggest the user wants a hint (not full solution)
HINT_SIGNALS = [
    "hint", "nudge", "clue", "point me", "help me start",
    "i'm stuck", "im stuck", "don't give", "dont give",
    "don't tell", "just hint", "small hint", "another hint",
    "help me think",
]

# Keywords suggesting step-by-step walkthrough
STEP_SIGNALS = [
    "step by step", "step-by-step", "walk me through", "explain how",
    "walkthrough", "how do i", "how to solve", "how would i",
    "explain the approach", "break it down", "breakdown",
]

# Keywords suggesting they want full solution
SOLUTION_SIGNALS = [
    "solution", "solve", "show me", "full solution", "complete solution",
    "answer", "code for", "implement", "write the code", "optimal solution",
    "best solution", "how to implement",
]

# Keywords suggesting code analysis
ANALYZE_SIGNALS = [
    "analyze", "review my", "check my code", "is my code",
    "what's wrong", "whats wrong", "debug", "improve my",
    "my solution", "my code", "i wrote", "i tried",
    "```", "def ", "class ", "return ",  # Code presence signals
]

# Keywords suggesting pattern explanation
PATTERN_SIGNALS = [
    "what is", "explain", "tell me about", "how does", "pattern",
    "technique", "approach", "algorithm", "concept", "method",
    "when to use", "what does", "what are",
]


class ProblemClassifier:
    """
    Matches user queries to known problems and classifies query intent.

    Two main functions:
    1. find_problem(query) → Optional[Problem] — fuzzy problem matching
    2. classify_intent(query) → ResponseMode — what the user wants to do

    Used early in the pipeline before LLM calls.
    """

    def __init__(
        self,
        problems_json_path: str = "data/problems.json",
        similarity_threshold: float = 0.2
    ) -> None:
        """
        Initialize the classifier and load the problem database.

        Args:
            problems_json_path: Path to problems.json.
            similarity_threshold: Minimum overlap score to consider a match.
        """
        self.similarity_threshold = similarity_threshold
        self.problems: List[Problem] = []

        try:
            raw_problems = load_json(problems_json_path)
            data = raw_problems if isinstance(raw_problems, list) else raw_problems.get("problems", [])
            self.problems = [Problem.from_dict(p) for p in data]
            logger.info("ProblemClassifier loaded %d problems", len(self.problems))
        except Exception as e:
            logger.error("Failed to load problems: %s", e)

    def find_problem(self, query: str) -> Optional[Problem]:
        """
        Find the best matching known problem for the user's query.

        Uses multi-pass matching:
        1. Exact title substring match (highest priority)
        2. Problem ID match (e.g., "P001")
        3. Keyword overlap scoring (fuzzy match)

        Args:
            query: User's raw query text.

        Returns:
            The best matching Problem, or None if no good match found.
        """
        if not self.problems:
            return None

        query_lower = query.lower()

        # Pass 1: Exact problem title match
        for problem in self.problems:
            if problem.title.lower() in query_lower:
                logger.debug("Exact title match: %s", problem.title)
                return problem

        # Pass 2: Problem ID match (e.g., "P001" or "problem 1")
        id_match = re.search(r"\bP(\d{3})\b", query, re.IGNORECASE)
        if id_match:
            target_id = f"P{id_match.group(1).zfill(3)}"
            for problem in self.problems:
                if problem.id == target_id:
                    logger.debug("ID match: %s", target_id)
                    return problem

        # Pass 3: Keyword overlap scoring
        best_match, best_score = self._fuzzy_match(query)
        if best_score >= self.similarity_threshold:
            logger.debug(
                "Fuzzy match: %s (score=%.2f)", best_match.title, best_score
            )
            return best_match

        logger.debug("No problem match found for: %s", query[:50])
        return None

    def classify_intent(
        self,
        query: str,
        has_code: bool = False
    ) -> ResponseMode:
        """
        Classify what the user wants to do based on their query.

        Args:
            query: Raw user query text.
            has_code: Whether code was detected in the query.

        Returns:
            ResponseMode: The inferred intent.
        """
        query_lower = query.lower()

        # Code presence → analyze mode
        if has_code or self._matches_any(query_lower, ANALYZE_SIGNALS):
            return ResponseMode.ANALYZE_CODE

        # Hint request
        if self._matches_any(query_lower, HINT_SIGNALS):
            return ResponseMode.HINT

        # Step-by-step request
        if self._matches_any(query_lower, STEP_SIGNALS):
            return ResponseMode.STEP_BY_STEP

        # Full solution request
        if self._matches_any(query_lower, SOLUTION_SIGNALS):
            return ResponseMode.FULL_SOLUTION

        # Pattern explanation (if no specific problem is mentioned)
        if self._matches_any(query_lower, PATTERN_SIGNALS):
            # Check if it's about a pattern (not a problem)
            pattern_words = [
                "sliding window", "hashing", "two pointer",
                "trie", "dynamic programming", "dp", "pattern",
                "algorithm", "technique"
            ]
            if any(pw in query_lower for pw in pattern_words):
                return ResponseMode.EXPLAIN_PATTERN

        # Default: full solution
        return ResponseMode.FULL_SOLUTION

    def detect_user_code(self, query: str) -> Optional[str]:
        """
        Extract user-submitted code from the query if present.

        Looks for:
        - Fenced code blocks (```...```)
        - Inline code blocks (indented with 4 spaces)
        - Common Python function signatures

        Args:
            query: Raw user query.

        Returns:
            Extracted code string, or None if no code found.
        """
        # Fenced code block
        fenced_pattern = r"```(?:python)?\s*\n?(.*?)```"
        match = re.search(fenced_pattern, query, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Python function definition
        func_pattern = r"(def\s+\w+\s*\(.*?(?:\n(?:    |\t).+)+)"
        match = re.search(func_pattern, query, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Lines starting with 4 spaces (code block)
        indented_lines = [
            line[4:] for line in query.split("\n")
            if line.startswith("    ")
        ]
        if len(indented_lines) >= 2:
            return "\n".join(indented_lines)

        return None

    def get_problems_by_pattern(self, pattern: str) -> List[Problem]:
        """
        Get all problems that use a specific pattern.

        Args:
            pattern: Pattern key (e.g., "sliding_window").

        Returns:
            List of matching Problems.
        """
        return [
            p for p in self.problems
            if pattern in p.patterns
        ]

    def get_problems_by_difficulty(self, difficulty: str) -> List[Problem]:
        """
        Get all problems at a specific difficulty level.

        Args:
            difficulty: "easy", "medium", or "hard".

        Returns:
            List of matching Problems.
        """
        return [
            p for p in self.problems
            if p.difficulty.value == difficulty.lower()
        ]

    def list_all_problems(self) -> List[Tuple[str, str, str]]:
        """
        Get a summary list of all problems.

        Returns:
            List of (id, title, difficulty) tuples.
        """
        return [
            (p.id, p.title, p.difficulty.value)
            for p in self.problems
        ]

    def get_by_pattern(self, pattern_name: str) -> List[Problem]:
        """
        Return problems matching a given pattern.
        """
        if not self.problems:
            return []

        results: List[Problem] = []
        for problem in self.problems:
            try:
                if hasattr(problem, "patterns"):
                    patterns = problem.patterns or []
                elif isinstance(problem, dict):
                    patterns = problem.get("patterns", []) or []
                else:
                    patterns = []

                if isinstance(patterns, str):
                    patterns = [patterns]

                if pattern_name in patterns:
                    results.append(problem)
            except Exception:
                continue

        return results

    # ── Private Methods ────────────────────────────────────────────────────────

    def _fuzzy_match(self, query: str) -> Tuple[Optional[Problem], float]:
        """
        Score all problems against the query and return the best match.

        Uses keyword overlap between query words and problem metadata
        (title words + tag words + description words).

        Args:
            query: User query.

        Returns:
            Tuple of (best_problem, best_score).
        """
        query_keywords = set(extract_keywords(query))
        if not query_keywords:
            return None, 0.0

        best_problem: Optional[Problem] = None
        best_score = 0.0

        for problem in self.problems:
            # Collect problem keywords from multiple fields
            problem_keywords = set(
                extract_keywords(problem.title) +
                extract_keywords(problem.description) +
                list(problem.tags) +
                list(problem.patterns)
            )

            score = keyword_overlap_score(
                list(query_keywords),
                list(problem_keywords)
            )

            if score > best_score:
                best_score = score
                best_problem = problem

        return best_problem, best_score

    @staticmethod
    def _matches_any(text: str, signals: List[str]) -> bool:
        """
        Check if any signal phrase appears in text.

        Args:
            text: Lowercase text to search.
            signals: List of signal phrases.

        Returns:
            bool: True if any signal found.
        """
        return any(signal in text for signal in signals)