"""
memory/session_memory.py
------------------------
Manages conversation history and session context for STRINGS AI.
"""

from typing import Optional, List, Dict, Any
from models.user_model import SessionState, UserProfile, Message
from utils.logger import app_logger


class SessionMemory:
    """
    In-memory conversation manager for STRINGS AI.
    All data lives in Python memory for the duration of the Streamlit session.
    """

    def __init__(self, skill_level: str = "intermediate", preferred_mode: str = "steps"):
        self._state = SessionState(
            profile=UserProfile(
                skill_level=skill_level,
                preferred_mode=preferred_mode
            )
        )
        app_logger.info(
            f"New session started | id={self._state.profile.session_id} | level={skill_level}"
        )

    # ── State access ───────────────────────────────────────────────────────

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def profile(self) -> UserProfile:
        return self._state.profile

    # ── Message management ─────────────────────────────────────────────────

    def add_user_message(self, content: str) -> None:
        self._state.add_user_message(content)

    def add_assistant_message(self, content: str, metadata: Dict = None) -> None:
        self._state.add_assistant_message(content, metadata or {})

    def get_history(self, n: int = 20) -> List[Message]:
        return self._state.get_recent_messages(n)

    def get_api_history(self, n: int = 10) -> List[Dict[str, str]]:
        return self._state.get_api_messages(n)

    def clear_history(self) -> None:
        self._state.clear_history()
        app_logger.info("Conversation history cleared")

    # ── Profile management ─────────────────────────────────────────────────

    def set_skill_level(self, level: str) -> None:
        valid = {"beginner", "intermediate", "advanced"}
        if level not in valid:
            raise ValueError(f"Invalid skill level: {level}. Must be one of {valid}")
        self._state.profile.skill_level = level
        app_logger.info(f"Skill level updated to: {level}")

    def set_preferred_mode(self, mode: str) -> None:
        valid = {"hint", "steps", "solution", "analyze"}
        if mode not in valid:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {valid}")
        self._state.profile.preferred_mode = mode
        self._state.current_mode = mode

    # ── Context helpers ────────────────────────────────────────────────────

    def get_context_summary(self) -> str:
        return self._state.get_context_summary()

    def get_session_stats(self) -> Dict[str, Any]:
        return {
            "session_id": self._state.profile.session_id,
            "message_count": len(self._state.messages),
            "query_count": self._state.profile.total_queries,
            "problems_solved": len(self._state.profile.problems_solved),
            "patterns_seen": self._state.profile.patterns_seen,
            "skill_level": self._state.profile.skill_level,
            "preferred_mode": self._state.profile.preferred_mode,
        }

    def get_patterns_studied(self) -> List[str]:
        return list(self._state.profile.patterns_seen)

    def has_seen_pattern(self, pattern: str) -> bool:
        return pattern in self._state.profile.patterns_seen

    def mark_problem_solved(self, problem_id: str) -> None:
        if problem_id not in self._state.profile.problems_solved:
            self._state.profile.problems_solved.append(problem_id)