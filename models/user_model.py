"""
models/user_model.py
====================
Data models for tracking user state, session, and learning progress.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime
import uuid


@dataclass
class ChatMessage:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    mode: Optional[str] = None
    patterns_mentioned: List[str] = field(default_factory=list)
    problem_id: Optional[str] = None

    def to_llm_format(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}

    def __str__(self) -> str:
        role_label = "You" if self.role == "user" else "STRINGS AI"
        return f"[{role_label}]: {self.content}"


# Alias used by session_memory and other modules
Message = ChatMessage


@dataclass
class UserProgress:
    problems_viewed: List[str] = field(default_factory=list)
    patterns_studied: List[str] = field(default_factory=list)
    hints_requested: int = 0
    solutions_requested: int = 0
    code_analyses: int = 0
    step_by_step_requested: int = 0

    @property
    def total_interactions(self) -> int:
        return (
            self.hints_requested + self.solutions_requested
            + self.code_analyses + self.step_by_step_requested
        )

    @property
    def estimated_level(self) -> str:
        if self.total_interactions == 0:
            return "beginner"
        hint_ratio = self.hints_requested / max(self.total_interactions, 1)
        if hint_ratio > 0.6:
            return "advanced"
        elif hint_ratio > 0.3:
            return "intermediate"
        return "beginner"


@dataclass
class UserSession:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    chat_history: List[ChatMessage] = field(default_factory=list)
    progress: UserProgress = field(default_factory=UserProgress)
    current_problem_id: Optional[str] = None
    current_patterns: List[str] = field(default_factory=list)
    user_name: str = "Learner"

    def add_message(self, role: str, content: str, **kwargs) -> ChatMessage:
        msg = ChatMessage(role=role, content=content, **kwargs)
        self.chat_history.append(msg)
        return msg

    def get_recent_history(self, n: int = 10) -> List[Dict[str, str]]:
        recent = self.chat_history[-n:] if len(self.chat_history) > n else self.chat_history
        return [msg.to_llm_format() for msg in recent]

    def get_history_summary(self) -> str:
        if not self.chat_history:
            return "No prior conversation."
        topics = list(set(p for msg in self.chat_history for p in msg.patterns_mentioned))
        problems = list(set(msg.problem_id for msg in self.chat_history if msg.problem_id))
        parts = [f"Session has {len(self.chat_history)} messages."]
        if topics:
            parts.append(f"Topics covered: {', '.join(topics)}.")
        if problems:
            parts.append(f"Problems discussed: {', '.join(problems)}.")
        parts.append(f"User level: {self.progress.estimated_level}.")
        return " ".join(parts)

    def update_progress(self, mode: str, problem_id: Optional[str] = None,
                        patterns: Optional[List[str]] = None) -> None:
        if mode == "hint":
            self.progress.hints_requested += 1
        elif mode == "full_solution":
            self.progress.solutions_requested += 1
        elif mode == "analyze_code":
            self.progress.code_analyses += 1
        elif mode == "step_by_step":
            self.progress.step_by_step_requested += 1
        if problem_id and problem_id not in self.progress.problems_viewed:
            self.progress.problems_viewed.append(problem_id)
        if patterns:
            for p in patterns:
                if p not in self.progress.patterns_studied:
                    self.progress.patterns_studied.append(p)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "chat_history": [
                {"role": m.role, "content": m.content, "timestamp": m.timestamp}
                for m in self.chat_history
            ],
            "progress": {
                "problems_viewed": self.progress.problems_viewed,
                "patterns_studied": self.progress.patterns_studied,
                "hints_requested": self.progress.hints_requested,
                "solutions_requested": self.progress.solutions_requested,
            }
        }


@dataclass
class UserProfile:
    """Unified profile used both as persistent store and lightweight session carrier."""
    name: str = "Learner"
    preferred_language: str = "python"
    total_sessions: int = 0
    all_problems_viewed: List[str] = field(default_factory=list)
    all_patterns_studied: List[str] = field(default_factory=list)
    preferences: Dict[str, Any] = field(default_factory=dict)
    # Fields used by SessionMemory
    skill_level: str = "intermediate"
    preferred_mode: str = "steps"
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    total_queries: int = 0
    problems_solved: List[str] = field(default_factory=list)
    patterns_seen: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserProfile":
        return cls(
            name=data.get("name", "Learner"),
            preferred_language=data.get("preferred_language", "python"),
            total_sessions=data.get("total_sessions", 0),
            all_problems_viewed=data.get("all_problems_viewed", []),
            all_patterns_studied=data.get("all_patterns_studied", []),
            preferences=data.get("preferences", {}),
            skill_level=data.get("skill_level", "intermediate"),
            preferred_mode=data.get("preferred_mode", "steps"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "preferred_language": self.preferred_language,
            "total_sessions": self.total_sessions,
            "all_problems_viewed": self.all_problems_viewed,
            "all_patterns_studied": self.all_patterns_studied,
            "preferences": self.preferences,
            "skill_level": self.skill_level,
            "preferred_mode": self.preferred_mode,
        }

    def merge_session(self, session: UserSession) -> None:
        self.total_sessions += 1
        for pid in session.progress.problems_viewed:
            if pid not in self.all_problems_viewed:
                self.all_problems_viewed.append(pid)
        for pattern in session.progress.patterns_studied:
            if pattern not in self.all_patterns_studied:
                self.all_patterns_studied.append(pattern)


@dataclass
class SessionState:
    """
    Lightweight session state used by SessionMemory and Pipeline.
    Wraps profile + message history + convenience methods.
    """
    profile: UserProfile = field(default_factory=UserProfile)
    messages: List[ChatMessage] = field(default_factory=list)
    total_queries: int = 0
    problems_asked: List[str] = field(default_factory=list)
    current_mode: str = "steps"

    # Aliases
    @property
    def history(self) -> List[ChatMessage]:
        return self.messages

    def add_user_message(self, content: str) -> None:
        self.messages.append(ChatMessage(role="user", content=content))
        self.total_queries += 1
        self.profile.total_queries += 1

    def add_assistant_message(self, content: str, metadata: Dict = None) -> None:
        self.messages.append(ChatMessage(role="assistant", content=content))

    def get_recent_messages(self, n: int = 20) -> List[ChatMessage]:
        return self.messages[-n:]

    def get_api_messages(self, n: int = 10) -> List[Dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in self.messages[-n:]]

    def get_context_summary(self) -> str:
        if not self.messages:
            return "No prior conversation."
        return f"Session has {len(self.messages)} messages. Level: {self.profile.skill_level}."

    def clear_history(self) -> None:
        self.messages.clear()


@dataclass
class QueryRecord:
    """Record of a single query for logging/analytics."""
    query: str
    intent: str
    patterns: List[str] = field(default_factory=list)
    problem_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    response_length: int = 0
    mode: str = "steps"