"""
models/problem_model.py
-----------------------
Dataclasses and enums for representing string problems,
patterns, and AI responses throughout the STRINGS AI system.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


# ─── Enums ────────────────────────────────────────────────────────────────────

class Pattern(str, Enum):
    SLIDING_WINDOW      = "sliding_window"
    HASHING             = "hashing"
    TWO_POINTERS        = "two_pointers"
    TRIE                = "trie"
    DYNAMIC_PROGRAMMING = "dynamic_programming"
    KMP                 = "kmp"
    BACKTRACKING        = "backtracking"
    UNKNOWN             = "unknown"


class ResponseMode(str, Enum):
    HINT            = "hint"
    STEP_BY_STEP    = "steps"
    FULL_SOLUTION   = "solution"
    ANALYZE_CODE    = "analyze"
    EXPLAIN_PATTERN = "teach"


class Difficulty(str, Enum):
    EASY   = "Easy"
    MEDIUM = "Medium"
    HARD   = "Hard"


# ─── Problem Models ───────────────────────────────────────────────────────────

@dataclass
class Example:
    input: str
    output: str
    explanation: str = ""


@dataclass
class Problem:
    id: str
    title: str
    difficulty: str                    # Easy / Medium / Hard
    patterns: List[str]
    tags: List[str]
    description: str
    examples: List[Example]
    constraints: List[str]
    hints: List[str]
    optimal_approach: str
    time_complexity: str
    space_complexity: str
    leetcode_id: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Problem":
        examples = [
            Example(
                input=e.get("input", ""),
                output=str(e.get("output", "")),
                explanation=e.get("explanation", "")
            )
            for e in data.get("examples", [])
        ]
        return cls(
            id=data.get("id", ""),
            title=data.get("title", ""),
            difficulty=data.get("difficulty", "Medium"),
            patterns=data.get("patterns", []),
            tags=data.get("tags", []),
            description=data.get("description", ""),
            examples=examples,
            constraints=data.get("constraints", []),
            hints=data.get("hints", []),
            optimal_approach=data.get("optimal_approach", ""),
            time_complexity=data.get("time_complexity", ""),
            space_complexity=data.get("space_complexity", ""),
            leetcode_id=data.get("leetcode_id")
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "difficulty": self.difficulty,
            "patterns": self.patterns,
            "tags": self.tags,
            "description": self.description,
            "examples": [
                {"input": e.input, "output": e.output, "explanation": e.explanation}
                for e in self.examples
            ],
            "constraints": self.constraints,
            "hints": self.hints,
            "optimal_approach": self.optimal_approach,
            "time_complexity": self.time_complexity,
            "space_complexity": self.space_complexity,
            "leetcode_id": self.leetcode_id
        }

    def get_formatted_description(self) -> str:
        lines = [f"**{self.title}** [{self.difficulty}]", "", self.description, "", "**Examples:**"]
        for i, ex in enumerate(self.examples, 1):
            lines.append(f"  Example {i}: Input: {ex.input} → Output: {ex.output}")
            if ex.explanation:
                lines.append(f"    Explanation: {ex.explanation}")
        if self.constraints:
            lines.append("\n**Constraints:**")
            for c in self.constraints:
                lines.append(f"  • {c}")
        return "\n".join(lines)

    # Alias used by problem_classifier
    def get_by_pattern(self, pattern: str) -> bool:
        return pattern in self.patterns


# ─── Pattern Models ───────────────────────────────────────────────────────────

@dataclass
class PatternInfo:
    """
    Represents an algorithmic pattern with metadata.
    Maps to entries in data/patterns.json.
    """
    name: str
    id: str = ""
    description: str = ""
    when_to_use: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    regex_signals: List[str] = field(default_factory=list)
    time_complexity: str = ""
    space_complexity: str = ""
    template_code: str = ""
    common_mistakes: List[str] = field(default_factory=list)
    variants: List[Dict[str, str]] = field(default_factory=list)
    # aliases used by formatter / UI
    signals: List[str] = field(default_factory=list)
    pitfalls: List[str] = field(default_factory=list)
    template: str = ""
    complexity: str = ""

    def __post_init__(self):
        # Keep aliases in sync with canonical fields
        if not self.signals:
            self.signals = self.keywords
        if not self.pitfalls:
            self.pitfalls = self.common_mistakes
        if not self.template:
            self.template = self.template_code
        if not self.complexity:
            self.complexity = self.time_complexity

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatternInfo":
        obj = cls(
            name=data.get("name", ""),
            id=data.get("id", ""),
            description=data.get("description", ""),
            when_to_use=data.get("when_to_use", []),
            keywords=data.get("keywords", []),
            regex_signals=data.get("regex_signals", []),
            time_complexity=data.get("time_complexity", ""),
            space_complexity=data.get("space_complexity", ""),
            template_code=data.get("template_code", ""),
            common_mistakes=data.get("common_mistakes", []),
            variants=data.get("variants", []),
            signals=data.get("signals", data.get("keywords", [])),
            pitfalls=data.get("pitfalls", data.get("common_mistakes", [])),
            template=data.get("template", data.get("template_code", "")),
            complexity=data.get("complexity", data.get("time_complexity", "")),
        )
        return obj


# ─── Response / Result Models ─────────────────────────────────────────────────

@dataclass
class AIResponse:
    """Raw response from the LLM layer."""
    mode: ResponseMode
    content: str
    follow_up_suggestions: List[str] = field(default_factory=list)
    detected_patterns: List[str] = field(default_factory=list)
    problem_title: str = ""
    code_snippet: Optional[str] = None
    error: Optional[str] = None

    @property
    def has_error(self) -> bool:
        return self.error is not None


@dataclass
class SolverResponse:
    """Structured response returned from the Solver and used by Pipeline."""
    mode: str
    problem_title: str
    detected_patterns: List[str]
    content: str
    code_snippet: Optional[str] = None
    time_complexity: str = ""
    space_complexity: str = ""
    related_problems: List[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def has_error(self) -> bool:
        return self.error is not None


@dataclass
class DetectionResult:
    primary_pattern: str
    all_patterns: List[str]
    confidence_scores: Dict[str, float]
    matched_keywords: List[str]
    explanation: str = ""

    def get_top_patterns(self, n: int = 3) -> List[str]:
        sorted_patterns = sorted(
            self.confidence_scores.items(), key=lambda x: x[1], reverse=True
        )
        return [p for p, _ in sorted_patterns[:n]]


@dataclass
class ClassificationResult:
    matched_problem: Optional[Problem]
    similarity_score: float
    alternative_problems: List[Problem]
    is_known_problem: bool
    query_summary: str = ""