"""
core/pattern_detector.py
========================
Detects which algorithmic patterns are relevant to a user's query.
Uses a multi-layer approach:
  1. Direct keyword matching (fast)
  2. Regex-based signal detection (medium)
  3. Semantic scoring using pattern signal words (more nuanced)

Returns ranked list of patterns with confidence scores.
Does NOT call the LLM — this is pure heuristic detection.
"""

import re
from typing import List, Dict, Tuple, Optional
from models.problem_model import Pattern, PatternInfo
from utils.helpers import load_json, normalize_pattern_name, extract_keywords
from utils.logger import get_logger

logger = get_logger(__name__)

# ─── Pattern Signal Database ──────────────────────────────────────────────────

# Each pattern maps to keyword signals that appear in problem descriptions
PATTERN_SIGNALS: Dict[str, List[str]] = {
    Pattern.SLIDING_WINDOW: [
        "sliding window", "window", "subarray", "substring", "contiguous",
        "longest substring", "shortest substring", "maximum sum subarray",
        "minimum window", "at most k", "at most", "no repeating",
        "without repeating", "consecutive", "fixed size window",
        "variable size", "expand", "shrink",
    ],
    Pattern.HASHING: [
        "anagram", "frequency", "count", "occurrences", "duplicate",
        "group", "hashmap", "hash table", "dictionary", "lookup",
        "check if", "two sum", "contains", "majority element",
        "first unique", "character count", "encode", "decode",
    ],
    Pattern.TWO_POINTERS: [
        "two pointer", "palindrome", "reverse", "sorted", "in-place",
        "pair", "triplet", "opposite ends", "from both ends",
        "left and right", "merge", "partition", "compare characters",
        "valid palindrome", "three sum",
    ],
    Pattern.TRIE: [
        "trie", "prefix tree", "prefix", "autocomplete", "word search",
        "starts with", "dictionary", "multiple words", "word list",
        "wildcard", "pattern matching", "suggest", "word break",
        "insert word", "search word",
    ],
    Pattern.DYNAMIC_PROGRAMMING: [
        "dp", "dynamic programming", "memoization", "number of ways",
        "minimum edits", "edit distance", "longest common", "lcs",
        "palindrome partition", "decode", "distinct subsequences",
        "interleaving", "wildcard matching", "regex matching",
        "word break", "maximum profit", "climbing stairs",
        "can we achieve", "count distinct",
    ],
}

# Patterns that are often combined (e.g., sliding window + hashing)
PATTERN_COMBINATIONS: List[Tuple[str, str]] = [
    (Pattern.SLIDING_WINDOW, Pattern.HASHING),
    (Pattern.SLIDING_WINDOW, Pattern.TWO_POINTERS),
    (Pattern.TRIE, Pattern.DYNAMIC_PROGRAMMING),
    (Pattern.TWO_POINTERS, Pattern.HASHING),
]

# Known problem title → pattern mapping for fast exact matching
KNOWN_PROBLEM_PATTERNS: Dict[str, List[str]] = {
    "longest substring without repeating": [Pattern.SLIDING_WINDOW, Pattern.HASHING],
    "minimum window substring": [Pattern.SLIDING_WINDOW, Pattern.HASHING],
    "longest palindromic substring": [Pattern.DYNAMIC_PROGRAMMING, Pattern.TWO_POINTERS],
    "valid anagram": [Pattern.HASHING],
    "group anagrams": [Pattern.HASHING],
    "implement trie": [Pattern.TRIE],
    "word search": [Pattern.TRIE, Pattern.DYNAMIC_PROGRAMMING],
    "word break": [Pattern.DYNAMIC_PROGRAMMING, Pattern.TRIE],
    "edit distance": [Pattern.DYNAMIC_PROGRAMMING],
    "longest common prefix": [Pattern.TWO_POINTERS, Pattern.TRIE],
    "palindrome partitioning": [Pattern.DYNAMIC_PROGRAMMING],
    "find all anagrams": [Pattern.SLIDING_WINDOW, Pattern.HASHING],
    "wildcard matching": [Pattern.DYNAMIC_PROGRAMMING],
    "regular expression matching": [Pattern.DYNAMIC_PROGRAMMING],
    "decode ways": [Pattern.DYNAMIC_PROGRAMMING],
    "longest repeating character replacement": [Pattern.SLIDING_WINDOW],
    "reverse words": [Pattern.TWO_POINTERS],
    "add binary": [Pattern.TWO_POINTERS],
}


class PatternDetector:
    """
    Multi-layer pattern detector for string algorithm problems.

    Works without calling an LLM — fast, deterministic, always offline.
    Can be used as a pre-filter before LLM calls to inject relevant
    pattern context into prompts.

    Usage:
        detector = PatternDetector()
        patterns = detector.detect("find longest substring without repeating chars")
        # Returns: [("sliding_window", 0.9), ("hashing", 0.7)]
    """

    def __init__(self, patterns_json_path: str = "data/patterns.json") -> None:
        """
        Initialize the pattern detector.

        Args:
            patterns_json_path: Path to the patterns.json knowledge file.
        """
        self.pattern_data: Dict[str, PatternInfo] = {}
        try:
            raw = load_json(patterns_json_path)
            self.pattern_data = {
                k: PatternInfo.from_dict(v) for k, v in raw.items()
            }
            logger.info("PatternDetector loaded %d patterns", len(self.pattern_data))
        except Exception as e:
            logger.warning("Could not load patterns.json: %s", e)

    def detect(
        self,
        text: str,
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Detect relevant algorithmic patterns in the input text.
        Returns patterns sorted by confidence (highest first).

        Args:
            text: User query or problem description.
            top_k: Maximum number of patterns to return.

        Returns:
            List of (pattern_name, confidence_score) tuples, sorted descending.
            confidence_score is in [0.0, 1.0].

        Example:
            >>> detector.detect("find longest substring without repeating")
            [("sliding_window", 0.95), ("hashing", 0.7)]
        """
        text_lower = text.lower()
        scores: Dict[str, float] = {p.value: 0.0 for p in Pattern if p != Pattern.UNKNOWN}

        # Layer 1: Exact known problem title matching (highest priority)
        exact_match = self._try_exact_match(text_lower)
        if exact_match:
            for pattern in exact_match:
                scores[pattern] = min(1.0, scores.get(pattern, 0.0) + 0.9)
            logger.debug("Exact match found: %s → %s", text_lower[:40], exact_match)

        # Layer 2: Direct keyword signals
        keyword_scores = self._score_by_keywords(text_lower)
        for pattern, score in keyword_scores.items():
            scores[pattern] = min(1.0, scores.get(pattern, 0.0) + score)

        # Layer 3: Regex-based structural patterns
        regex_scores = self._score_by_regex(text)
        for pattern, score in regex_scores.items():
            scores[pattern] = min(1.0, scores.get(pattern, 0.0) + score)

        # Layer 4: Pattern co-occurrence boosting
        scores = self._apply_combination_boost(scores)

        # Filter and sort
        results = [
            (pattern, score)
            for pattern, score in scores.items()
            if score > 0.1  # Only return patterns with meaningful signal
        ]
        results.sort(key=lambda x: x[1], reverse=True)

        top_results = results[:top_k]

        logger.debug(
            "Pattern detection results for '%s...': %s",
            text[:30],
            [(p, f"{s:.2f}") for p, s in top_results]
        )

        return top_results

    def detect_top(self, text: str) -> Optional[str]:
        """
        Return just the single highest-confidence pattern name.

        Args:
            text: User query or problem description.

        Returns:
            str or None: Top pattern name, or None if none detected.
        """
        results = self.detect(text, top_k=1)
        if results:
            return results[0][0]
        return None

    def detect_names(self, text: str, top_k: int = 3) -> List[str]:
        """
        Return just the pattern names without scores.

        Args:
            text: User query.
            top_k: Max patterns to return.

        Returns:
            List of pattern name strings.
        """
        return [name for name, _ in self.detect(text, top_k=top_k)]

    def get_pattern_info(self, pattern_name: str) -> Optional[PatternInfo]:
        """
        Look up pattern metadata from the knowledge base.

        Args:
            pattern_name: Pattern key (e.g., "sliding_window").

        Returns:
            PatternInfo or None if not found.
        """
        normalized = normalize_pattern_name(pattern_name)
        return self.pattern_data.get(normalized)

    def explain_detection(self, text: str) -> Dict[str, Dict]:
        """
        Explain WHY each pattern was detected (for debugging/transparency).

        Args:
            text: User query.

        Returns:
            Dict mapping pattern names to explanation dicts.
        """
        text_lower = text.lower()
        explanations = {}

        for pattern_key, signals in PATTERN_SIGNALS.items():
            matched_signals = [s for s in signals if s in text_lower]
            if matched_signals:
                explanations[pattern_key] = {
                    "matched_keywords": matched_signals,
                    "count": len(matched_signals),
                }

        return explanations

    def get_all_pattern_names(self):
        """
        Return list of all pattern names.
        """
        return [
            "Sliding Window",
            "Hashing",
            "Two Pointers",
            "Dynamic Programming",
            "Trie",
            "KMP",
            "Backtracking"
        ]

    def get_pattern_by_name(self, name: str):
        """
        Return basic pattern info.
        """
        patterns = {
            "Sliding Window": {
                "name": "Sliding Window",
                "description": "Used for substring problems with contiguous ranges.",
            },
            "Hashing": {
                "name": "Hashing",
                "description": "Used for counting, frequency, and lookup problems.",
            },
            "Two Pointers": {
                "name": "Two Pointers",
                "description": "Used for sorted arrays or palindrome checks.",
            },
        }
        return patterns.get(name)

    # ── Private Methods ────────────────────────────────────────────────────────

    def _try_exact_match(self, text_lower: str) -> Optional[List[str]]:
        """
        Try to match known problem titles in the text.

        Args:
            text_lower: Lowercase user text.

        Returns:
            List of pattern keys if matched, else None.
        """
        for title, patterns in KNOWN_PROBLEM_PATTERNS.items():
            # Check if the known title is a substring of the user's query
            if title in text_lower:
                return patterns
        return None

    def _score_by_keywords(self, text_lower: str) -> Dict[str, float]:
        """
        Score patterns based on keyword presence in text.

        Args:
            text_lower: Lowercase text.

        Returns:
            Dict of pattern → score.
        """
        scores: Dict[str, float] = {}

        for pattern_key, signals in PATTERN_SIGNALS.items():
            # Count how many signals are present
            hits = sum(1 for signal in signals if signal in text_lower)
            if hits > 0:
                # Score increases with more hits, diminishing returns
                score = min(0.8, hits * 0.2)
                scores[pattern_key] = score

        return scores

    def _score_by_regex(self, text: str) -> Dict[str, float]:
        """
        Score patterns using regex for structural signals.

        Args:
            text: Original text (preserves case for some patterns).

        Returns:
            Dict of pattern → score.
        """
        scores: Dict[str, float] = {}
        text_lower = text.lower()

        # Sliding window specific signals
        if re.search(r"\b(longest|shortest|maximum|minimum)\s+\w+\s+(substring|subarray|window)\b", text_lower):
            scores[Pattern.SLIDING_WINDOW] = scores.get(Pattern.SLIDING_WINDOW, 0) + 0.4

        # DP specific: "number of ways", "count distinct"
        if re.search(r"\b(number of ways|count distinct|how many ways)\b", text_lower):
            scores[Pattern.DYNAMIC_PROGRAMMING] = scores.get(Pattern.DYNAMIC_PROGRAMMING, 0) + 0.4

        # Trie specific: multiple words or prefix
        if re.search(r"\b(prefix|starts with|word list|dictionary search)\b", text_lower):
            scores[Pattern.TRIE] = scores.get(Pattern.TRIE, 0) + 0.3

        # Two pointer: palindrome
        if re.search(r"\bpalindrome\b", text_lower):
            scores[Pattern.TWO_POINTERS] = scores.get(Pattern.TWO_POINTERS, 0) + 0.3
            scores[Pattern.DYNAMIC_PROGRAMMING] = scores.get(Pattern.DYNAMIC_PROGRAMMING, 0) + 0.2

        # Hashing: anagram-related
        if re.search(r"\banagram\b", text_lower):
            scores[Pattern.HASHING] = scores.get(Pattern.HASHING, 0) + 0.5

        return scores

    def _apply_combination_boost(
        self,
        scores: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Apply a small boost to patterns that commonly appear together.
        If sliding_window is detected, hashing gets a small boost too.

        Args:
            scores: Current pattern scores.

        Returns:
            Updated scores with co-occurrence boosts.
        """
        BOOST_AMOUNT = 0.1

        for p1, p2 in PATTERN_COMBINATIONS:
            if scores.get(p1, 0) > 0.3 and scores.get(p2, 0) > 0:
                scores[p2] = min(1.0, scores[p2] + BOOST_AMOUNT)
            if scores.get(p2, 0) > 0.3 and scores.get(p1, 0) > 0:
                scores[p1] = min(1.0, scores[p1] + BOOST_AMOUNT)

        return scores