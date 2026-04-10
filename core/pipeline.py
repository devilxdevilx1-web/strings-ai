"""
core/pipeline.py
----------------
End-to-end request pipeline for STRINGS AI.
Orchestrates: Router → PatternDetector → ProblemClassifier → Solver → Formatter

This is the single entry point called by the UI for every user interaction.
"""

from typing import Optional
from models.user_model import SessionState
from models.problem_model import SolverResponse
from core.router import Router, Intent
from core.solver import Solver
from utils.formatter import format_response
from utils.logger import pipeline_logger, log_query, log_error


class Pipeline:
    """
    Full request-response pipeline for STRINGS AI.

    Usage:
        pipeline = Pipeline(session)
        result = pipeline.run(query="longest substring without repeating", mode="steps")
        print(result.formatted_text)
    """

    def __init__(self, session: SessionState):
        """
        Initialize pipeline with a user session.

        Args:
            session: Active user session (preserves conversation history).
        """
        self.session = session
        self.router = Router()
        self.solver = Solver(session)
        pipeline_logger.info("Pipeline initialized")

    def run(
        self,
        query: str,
        mode: Optional[str] = None,
        user_code: Optional[str] = None
    ) -> "PipelineResult":
        """
        Execute the full pipeline for a user query.

        Steps:
        1. Route intent (using UI mode or query inference)
        2. Dispatch to correct solver method
        3. Format response for display

        Args:
            query: User's question or request text.
            mode: UI-selected mode ("hint", "steps", "solution", "analyze").
                  If None, Router infers it from the query.
            user_code: Code submitted by user (if any).

        Returns:
            PipelineResult with solver response and formatted text.
        """
        pipeline_logger.info(f"Pipeline.run | mode={mode} | query='{query[:60]}'")

        try:
            # Step 1: Route the query
            inferred_intent, topic = self.router.route(query, ui_mode=mode)
            log_query(query, inferred_intent, [])
            pipeline_logger.debug(f"Routed to intent: {inferred_intent} | topic: {topic}")

            # Step 2: Dispatch
            if inferred_intent == Intent.ANALYZE_CODE:
                response = self.solver.analyze_code(
                    user_code=user_code or query,
                    problem_description=""
                )

            elif inferred_intent == Intent.TEACH_CONCEPT and topic:
                response = self.solver.teach_concept(topic=topic, query=query)

            else:
                # hint / steps / solution
                response = self.solver.solve(
                    query=query,
                    mode=inferred_intent,
                    user_code=user_code
                )

            # Step 3: Format
            formatted = format_response(response)

            return PipelineResult(
                response=response,
                formatted_text=formatted,
                intent=inferred_intent,
                topic=topic
            )

        except Exception as e:
            log_error("Pipeline.run", e)
            from utils.formatter import format_error_response
            error_text = format_error_response(str(e))
            return PipelineResult(
                response=None,
                formatted_text=error_text,
                intent=mode or "steps",
                topic=None,
                error=str(e)
            )

    def check_connection(self) -> bool:
        """
        Check if the Ollama LLM backend is reachable.

        Returns:
            True if connected, False otherwise.
        """
        try:
            return self.solver.engine.is_available()
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

class PipelineResult:
    """
    Container for the full pipeline output.
    Holds the structured response and the formatted Markdown text.
    """

    def __init__(
        self,
        response: Optional[SolverResponse],
        formatted_text: str,
        intent: str,
        topic: Optional[str] = None,
        error: Optional[str] = None
    ):
        self.response = response
        self.formatted_text = formatted_text
        self.intent = intent
        self.topic = topic
        self.error = error

    @property
    def has_error(self) -> bool:
        return self.error is not None

    @property
    def detected_patterns(self):
        if self.response:
            return self.response.detected_patterns
        return []

    @property
    def problem_title(self):
        if self.response:
            return self.response.problem_title
        return "Unknown"