"""
core/solver.py
--------------
Main solver — orchestrates pattern detection, problem matching,
context building, LLM call, and response parsing.
"""

from typing import Optional, List
from models.problem_model import SolverResponse
from models.user_model import SessionState, QueryRecord
from core.pattern_detector import PatternDetector
from core.problem_classifier import ProblemClassifier
from engine.context_builder import ContextBuilder
from engine.response_parser import ResponseParser
from utils.logger import pipeline_logger, log_error

try:
    from engine.llm_engine import LLMEngine, get_engine
    _ENGINE_AVAILABLE = True
except ImportError:
    _ENGINE_AVAILABLE = False


class Solver:
    """
    Handles a complete user interaction end-to-end.
    Routes to the correct mode: hint / steps / solution / analysis / teach.
    """

    def __init__(self, session: SessionState):
        self.session = session
        self.detector = PatternDetector()
        self.classifier = ProblemClassifier()
        self.parser = ResponseParser()
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            if _ENGINE_AVAILABLE:
                self._engine = get_engine()
            else:
                self._engine = _StubEngine()
        return self._engine

    # ── Main entry points ──────────────────────────────────────────────────

    def solve(
        self,
        query: str,
        mode: str = "steps",
        user_code: Optional[str] = None,
    ) -> SolverResponse:
        pipeline_logger.info(f"Solver.solve | mode={mode} | query='{query[:60]}'")
        try:
            patterns = self.detector.detect_names(query, top_k=3)
            problem = self.classifier.find_problem(query)
            related = []
            if problem:
                related_objs = self._get_related(problem, n=3)
                related = [p.title for p in related_objs]

            ctx = ContextBuilder(self.session)

            if mode == "hint":
                context = ctx.build_hint_context(query, patterns, problem)
            elif mode == "solution":
                context = ctx.build_solution_context(query, patterns, problem, user_code)
            else:
                context = ctx.build_steps_context(query, patterns, problem)

            raw = self.engine.chat(
                messages=context["messages"],
                system_prompt=context["system_prompt"],
            )

            title = problem.title if problem else _short_title(query)
            time_c = problem.time_complexity if problem else ""
            space_c = problem.space_complexity if problem else ""

            response = self.parser.parse(
                raw_response=raw,
                mode=mode,
                problem_title=title,
                detected_patterns=patterns,
                known_time_complexity=time_c,
                known_space_complexity=space_c,
                related_problems=related,
            )

            self.session.add_user_message(query)
            self.session.add_assistant_message(raw)
            self._log_query(query, mode, patterns, problem)
            return response

        except Exception as e:
            log_error("Solver.solve", e)
            return self.parser.parse_error(e, mode)

    def analyze_code(
        self,
        user_code: str,
        problem_description: str = "",
    ) -> SolverResponse:
        pipeline_logger.info("Solver.analyze_code called")
        try:
            ctx = ContextBuilder(self.session)
            context = ctx.build_analysis_context(user_code, problem_description)
            raw = self.engine.chat(
                messages=context["messages"],
                system_prompt=context["system_prompt"],
            )
            response = self.parser.parse_analysis(raw, user_code)
            self.session.add_user_message(f"[Code Analysis]\n```python\n{user_code}\n```")
            self.session.add_assistant_message(raw)
            return response
        except Exception as e:
            log_error("Solver.analyze_code", e)
            return self.parser.parse_error(e, "analyze")

    def teach_concept(self, topic: str, query: str = "") -> SolverResponse:
        pipeline_logger.info(f"Solver.teach_concept | topic={topic}")
        try:
            ctx = ContextBuilder(self.session)
            context = ctx.build_teach_context(topic, query)
            raw = self.engine.chat(
                messages=context["messages"],
                system_prompt=context["system_prompt"],
            )
            response = self.parser.parse(
                raw_response=raw,
                mode="steps",
                problem_title=f"Learn: {topic}",
                detected_patterns=[topic],
            )
            self.session.add_user_message(query or f"Teach me about {topic}")
            self.session.add_assistant_message(raw)
            return response
        except Exception as e:
            log_error("Solver.teach_concept", e)
            return self.parser.parse_error(e, "steps")

    # ── Helpers ────────────────────────────────────────────────────────────

    def _get_related(self, problem, n: int = 3):
        """Get related problems by shared patterns."""
        results = []
        for pat in problem.patterns:
            for p in self.classifier.get_by_pattern(pat):
                if p.id != problem.id and p not in results:
                    results.append(p)
                    if len(results) >= n:
                        return results
        return results

    def _log_query(self, query: str, mode: str, patterns: list, problem) -> None:
        try:
            record = QueryRecord(
                query=query,
                intent=mode,
                patterns=patterns,
                problem_id=problem.id if problem else None,
                mode=mode,
            )
            self.session.profile.total_queries += 1
        except Exception:
            pass


# ── Stub engine (shown when llm_engine not importable) ─────────────────────────

class _StubEngine:
    """Fallback when LLM engine is unavailable — returns a friendly message."""

    def chat(self, messages, system_prompt="", **kwargs) -> str:
        return (
            "⚠️ **Ollama is not running.**\n\n"
            "Start it with:\n```bash\nollama serve\n```\n"
            "Then pull a model:\n```bash\nollama pull mistral\n```"
        )

    def is_available(self) -> bool:
        return False


def _short_title(query: str, max_len: int = 50) -> str:
    q = query.strip().rstrip("?").strip()
    return q[:max_len] + "..." if len(q) > max_len else q