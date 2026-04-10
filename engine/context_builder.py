"""
engine/context_builder.py
=========================
Builds the context (messages + system prompt) sent to the LLM.
"""

from typing import List, Dict, Optional, Any
from models.problem_model import Problem, PatternInfo, ResponseMode
from models.user_model import SessionState
from prompts.hint_prompt import build_hint_prompt
from prompts.steps_prompt import build_steps_prompt
from prompts.solution_prompt import (
    build_solution_prompt,
    build_pattern_explanation_prompt,
    build_code_analysis_prompt,
)
from prompts.system_prompts import get_system_prompt
from utils.logger import get_logger

logger = get_logger(__name__)


class ContextBuilder:
    """Assembles the full LLM context for each request."""

    def __init__(self, session: SessionState, max_history: int = 8) -> None:
        self.session = session
        self.max_history = max_history

    # ── Public builders ────────────────────────────────────────────────────

    def build_hint_context(
        self,
        query: str,
        patterns: List[str],
        problem: Optional[Problem],
        hint_number: int = 1,
    ) -> Dict[str, Any]:
        user_msg = build_hint_prompt(
            user_query=query,
            problem=problem,
            hint_number=hint_number,
        )
        return self._wrap(user_msg, ResponseMode.HINT)

    def build_steps_context(
        self,
        query: str,
        patterns: List[str],
        problem: Optional[Problem],
    ) -> Dict[str, Any]:
        user_msg = build_steps_prompt(
            user_query=query,
            problem=problem,
            detected_patterns=patterns,
        )
        return self._wrap(user_msg, ResponseMode.STEP_BY_STEP)

    def build_solution_context(
        self,
        query: str,
        patterns: List[str],
        problem: Optional[Problem],
        user_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        user_msg = build_solution_prompt(
            user_query=query,
            problem=problem,
            detected_patterns=patterns,
        )
        return self._wrap(user_msg, ResponseMode.FULL_SOLUTION)

    def build_analysis_context(
        self,
        user_code: str,
        problem_description: str = "",
        problem: Optional[Problem] = None,
    ) -> Dict[str, Any]:
        user_msg = build_code_analysis_prompt(
            user_code=user_code,
            user_query=problem_description,
            problem=problem,
        )
        return self._wrap(user_msg, ResponseMode.ANALYZE_CODE)

    def build_teach_context(
        self,
        topic: str,
        query: str = "",
    ) -> Dict[str, Any]:
        user_msg = build_pattern_explanation_prompt(
            pattern_name=topic,
            user_query=query or f"Teach me about {topic}",
        )
        return self._wrap(user_msg, ResponseMode.EXPLAIN_PATTERN)

    # ── Private ────────────────────────────────────────────────────────────

    def _wrap(self, user_message: str, mode: ResponseMode) -> Dict[str, Any]:
        """Combine history + new user message + system prompt."""
        history = self.session.get_api_messages(self.max_history)
        messages = list(history) + [{"role": "user", "content": user_message}]
        return {
            "messages": messages,
            "system_prompt": get_system_prompt(mode),
            "user_message": user_message,
        }