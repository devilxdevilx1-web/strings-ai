"""
app.py
------
Main Streamlit application for STRINGS AI.
Entry point: streamlit run app.py

Architecture:
- Session state is managed in st.session_state
- Pipeline handles all AI processing
- UI components handle rendering
"""

import streamlit as st
import sys
import os
()

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.layout import configure_page, inject_custom_css, render_sidebar, render_main_tabs
from ui.components import (
    render_chat_message, render_thinking_spinner,
    render_response_metadata, render_welcome_screen
)
from memory.session_memory import SessionMemory
from core.pipeline import Pipeline
from core.problem_classifier import ProblemClassifier
from core.pattern_detector import PatternDetector
from utils.formatter import format_pattern_card


# ---------------------------------------------------------------------------
# Page setup (must be first Streamlit call)
# ---------------------------------------------------------------------------

configure_page()
inject_custom_css()


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    """Initialize all session state variables on first load."""
    if "memory" not in st.session_state:
        st.session_state.memory = SessionMemory(
            skill_level="intermediate",
            preferred_mode="steps"
        )
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = Pipeline(st.session_state.memory.state)
    if "chat_messages" not in st.session_state:
        # List of (role, content, metadata) tuples for display
        st.session_state.chat_messages = []
    if "current_mode" not in st.session_state:
        st.session_state.current_mode = "steps"
    if "current_skill" not in st.session_state:
        st.session_state.current_skill = "intermediate"


init_session_state()

# Convenience references
memory: SessionMemory = st.session_state.memory
pipeline: Pipeline = st.session_state.pipeline


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

is_connected = pipeline.check_connection()
stats = memory.get_session_stats()

sidebar_settings = render_sidebar(
    is_connected=is_connected,
    current_mode=st.session_state.current_mode,
    current_skill=st.session_state.current_skill,
    session_stats=stats
)

# Apply sidebar settings
selected_mode = sidebar_settings["mode"]
selected_skill = sidebar_settings["skill_level"]

# Update session state if settings changed
if selected_mode != st.session_state.current_mode:
    st.session_state.current_mode = selected_mode
    memory.set_preferred_mode(selected_mode)

if selected_skill != st.session_state.current_skill:
    st.session_state.current_skill = selected_skill
    memory.set_skill_level(selected_skill)

# Handle clear history
if sidebar_settings["clear_history"]:
    st.session_state.chat_messages = []
    memory.clear_history()
    st.rerun()
from ui.layout import render_main_header

render_main_header()


# ---------------------------------------------------------------------------
# Main content tabs
# ---------------------------------------------------------------------------

chat_tab, problems_tab, patterns_tab = render_main_tabs()

# ===========================================================================
# TAB 1: Chat
# ===========================================================================

with chat_tab:

    # Show welcome screen if no messages
    if not st.session_state.chat_messages:
        render_welcome_screen()

    # Display conversation history
    for msg in st.session_state.chat_messages:
        role = msg["role"]
        content = msg["content"]
        render_chat_message(role, content)

        # Show metadata under assistant messages
        if role == "assistant" and msg.get("metadata"):
            meta = msg["metadata"]
            render_response_metadata(
                patterns=meta.get("patterns", []),
                problem_title=meta.get("problem_title", ""),
                intent=meta.get("intent", "")
            )

    # -----------------------------------------------------------------------
    # Code input area for analyze mode
    # -----------------------------------------------------------------------
    user_code = None
    if selected_mode == "analyze":
        with st.expander("📝 Paste Your Code Here", expanded=True):
            code_input = st.text_area(
                "Your Python code:",
                height=220,
                placeholder="def solution(s: str) -> int:\n    # your code here\n    pass",
                key="code_textarea",
                label_visibility="collapsed"
            )
            user_code = code_input.strip() if code_input.strip() else None
            if user_code:
                st.caption(f"📏 {len(user_code.splitlines())} lines of code ready for analysis")

    # -----------------------------------------------------------------------
    # Chat input
    # -----------------------------------------------------------------------
    mode_placeholders = {
        "hint":     "Ask for a hint on any string problem...",
        "steps":    "Ask how to solve any string problem...",
        "solution": "Ask for a complete solution...",
        "analyze":  "Describe the problem your code solves (optional)..."
    }

    user_query = st.chat_input(
        placeholder=mode_placeholders.get(selected_mode, "Ask about any string problem...")
    )

    # -----------------------------------------------------------------------
    # Process user input
    # -----------------------------------------------------------------------
    if user_query:
        if not is_connected:
            st.error(
                "⚠️ **Ollama is not running.**\n\n"
                "Start it with: `ollama serve`\n\n"
                "Then pull a model: `ollama pull mistral`"
            )
            st.stop()

        # Add user message to display
        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_query
        })
        render_chat_message("user", user_query)

        # Run pipeline
        with render_thinking_spinner():
            result = pipeline.run(
                query=user_query,
                mode=selected_mode,
                user_code=user_code
            )

        # Display assistant response
        render_chat_message("assistant", result.formatted_text)
        render_response_metadata(
            patterns=result.detected_patterns,
            problem_title=result.problem_title,
            intent=result.intent
        )

        # Store in session state for history
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": result.formatted_text,
            "metadata": {
                "patterns": result.detected_patterns,
                "problem_title": result.problem_title,
                "intent": result.intent
            }
        })

        st.rerun()


# ===========================================================================
# TAB 2: Problem Browser
# ===========================================================================

with problems_tab:
    st.markdown("## 📚 Problem Browser")
    st.markdown("Browse all 35 string problems in the knowledge base.")

    # Filters
    col1, col2, col3 = st.columns(3)

    with col1:
        difficulty_filter = st.selectbox(
            "Difficulty",
            ["All", "Easy", "Medium", "Hard"],
            key="diff_filter"
        )
    with col2:
        all_patterns = ["All", "Sliding Window", "Hashing", "Two Pointers",
                        "Dynamic Programming", "Trie", "KMP", "Backtracking"]
        pattern_filter = st.selectbox(
            "Pattern",
            all_patterns,
            key="pattern_filter"
        )
    with col3:
        search_text = st.text_input("🔍 Search", placeholder="e.g. anagram", key="search_filter")

    # Load and filter problems
    classifier = ProblemClassifier()
    filtered_problems = classifier.problems

    if difficulty_filter != "All":
        filtered_problems = [p for p in filtered_problems if p.difficulty == difficulty_filter]
    if pattern_filter != "All":
        filtered_problems = [p for p in filtered_problems if pattern_filter in p.patterns]
    if search_text:
        search_lower = search_text.lower()
        filtered_problems = [
            p for p in filtered_problems
            if search_lower in p.title.lower() or search_lower in p.description.lower()
        ]

    st.markdown(f"**Showing {len(filtered_problems)} problems**")
    st.markdown("---")

    # Render problem cards
    for problem in filtered_problems:
        diff_colors = {"Easy": "🟢", "Medium": "🟡", "Hard": "🔴"}
        diff_icon = diff_colors.get(problem.difficulty, "⚪")

        with st.expander(
            f"{diff_icon} **{problem.title}** — {problem.difficulty} | "
            f"{' | '.join(problem.patterns[:2])}"
        ):
            col_a, col_b = st.columns([3, 1])

            with col_a:
                st.markdown(f"**Description:** {problem.description}")
                if problem.examples:
                    ex = problem.examples[0]
                    st.markdown(
                        f"**Example:** `Input: {ex.input}` → `Output: {ex.output}`"
                    )
                st.markdown(f"**Optimal Approach:** `{problem.optimal_approach}`")
                st.markdown(
                    f"**Complexity:** Time `{problem.time_complexity}` | "
                    f"Space `{problem.space_complexity}`"
                )

            with col_b:
                st.markdown(f"**Patterns:**")
                for p in problem.patterns:
                    st.markdown(f"- `{p}`")
                if problem.leetcode_id:
                    st.markdown(
                        f"[🔗 LeetCode #{problem.leetcode_id}]"
                        f"(https://leetcode.com/problems/{''.join(problem.title.lower().split()[:3])})"
                    )

            # "Ask about this" button
            if st.button(
                f"💬 Ask STRINGS about this",
                key=f"ask_{problem.id}",
                type="secondary"
            ):
                query = f"Explain how to solve: {problem.title}"
                st.session_state.chat_messages.append({"role": "user", "content": query})
                st.session_state["auto_query"] = query
                st.switch_page("app.py") if hasattr(st, "switch_page") else None


# ===========================================================================
# TAB 3: Pattern Reference
# ===========================================================================

with patterns_tab:
    st.markdown("## 🎯 Pattern Reference Guide")
    st.markdown(
        "Deep-dive into every algorithmic pattern used in string problems. "
        "Click a pattern to expand the full reference card."
    )

    detector = PatternDetector()

    # Pattern selector
    pattern_names = detector.get_all_pattern_names()
    selected_pattern_name = st.selectbox(
        "Select a pattern to study:",
        pattern_names,
        key="pattern_select"
    )

    if selected_pattern_name:
        pattern_info = detector.get_pattern_by_name(selected_pattern_name)
        if pattern_info:
            # Render full pattern card
            st.markdown(format_pattern_card(pattern_info))

            st.markdown("---")
            st.markdown("### 📋 Classic Problems Using This Pattern")

            classifier_ref = ProblemClassifier()
            pattern_problems = classifier_ref.get_by_pattern(selected_pattern_name)
            if pattern_problems:
                for pp in pattern_problems[:6]:
                    diff_icon = {"Easy": "🟢", "Medium": "🟡", "Hard": "🔴"}.get(pp.difficulty, "⚪")
                    st.markdown(
                        f"{diff_icon} **{pp.title}** — "
                        f"Time `{pp.time_complexity}` | Space `{pp.space_complexity}`"
                    )
            else:
                st.info("No problems tagged with this pattern in the database.")

            # "Teach me" button
            st.markdown("---")
            if st.button(
                f"📖 Ask STRINGS to teach me {selected_pattern_name}",
                type="primary",
                use_container_width=True
            ):
                teach_query = f"Teach me about the {selected_pattern_name} pattern in detail"
                st.session_state.chat_messages.append({
                    "role": "user",
                    "content": teach_query
                })
                # Force a rerun to pick it up in chat tab
                st.session_state["pending_query"] = teach_query
                st.info("✅ Question added! Switch to the 💬 Chat tab to see the answer.")


                # ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

from ui.layout import render_main_header

render_main_header()

chat_tab, problems_tab, patterns_tab = render_main_tabs()