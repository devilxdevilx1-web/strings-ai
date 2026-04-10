"""
ui/layout.py
------------
Page layout configuration and sidebar structure for STRINGS AI.
Handles Streamlit page setup, sidebar rendering, and theme settings.
"""

import streamlit as st
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

def configure_page() -> None:
    """
    Configure Streamlit page settings.
    Must be called as the FIRST Streamlit command in app.py.
    """
    st.set_page_config(
        page_title="STRINGS — AI String Solver",
        page_icon="🧵",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "Get Help": None,
            "Report a bug": None,
            "About": (
                "**STRINGS** — Elite AI String Problem Solver\n\n"
                "Fully offline, powered by Ollama local LLM.\n"
                "No API keys. No internet required."
            )
        }
    )


# ---------------------------------------------------------------------------
# Custom CSS injection
# ---------------------------------------------------------------------------

def inject_custom_css() -> None:
    """
    Inject custom CSS for improved aesthetics.
    Improves code block styling, chat bubbles, and typography.
    """
    st.markdown("""
    <style>
        /* Main content area */
        .main .block-container {
            padding-top: 1rem;
            padding-bottom: 2rem;
        }

        /* Code blocks */
        .stMarkdown pre {
            background-color: #1e1e2e;
            border: 1px solid #313244;
            border-radius: 8px;
            padding: 1rem;
        }

        /* Chat messages */
        .stChatMessage {
            border-radius: 12px;
            margin-bottom: 0.5rem;
        }

        /* Sidebar styling */
        .css-1d391kg {
            background-color: #0f0f1a;
        }

        /* Metric labels */
        .stMetric label {
            font-size: 0.8rem;
        }

        /* App title */
        h1 {
            background: linear-gradient(90deg, #7c3aed, #2563eb);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2rem !important;
        }

        /* Expander */
        .streamlit-expanderHeader {
            font-weight: 600;
        }
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar layout
# ---------------------------------------------------------------------------

def render_sidebar(
    is_connected: bool,
    current_mode: str,
    current_skill: str,
    session_stats: Dict
) -> Dict:
    """
    Render the full sidebar and return selected settings.

    Args:
        is_connected: Ollama connection status.
        current_mode: Currently active response mode.
        current_skill: Currently set skill level.
        session_stats: Dict from SessionMemory.get_session_stats().

    Returns:
        Dict with keys: mode, skill_level, clear_history.
    """
    from ui.components import (
        render_connection_status,
        render_mode_selector,
        render_skill_selector,
        render_session_stats,
        render_pattern_quick_ref
    )

    # App branding
    st.sidebar.markdown("# 🧵 STRINGS")
    st.sidebar.markdown("*Elite AI String Problem Solver*")
    st.sidebar.markdown("*Fully Offline • Powered by Ollama*")

    # Connection status
    render_connection_status(is_connected)

    # Mode selector
    selected_mode = render_mode_selector(current_mode)

    # Skill level
    selected_skill = render_skill_selector(current_skill)

    # Session stats
    render_session_stats(session_stats)

    # Pattern quick reference
    render_pattern_quick_ref()

    # Clear history button
    st.sidebar.markdown("---")
    clear_history = st.sidebar.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
        type="secondary"
    )

    # Model info
    st.sidebar.markdown("---")
    st.sidebar.caption("💻 Running 100% offline via Ollama")
    st.sidebar.caption("No data leaves your machine")

    return {
        "mode": selected_mode,
        "skill_level": selected_skill,
        "clear_history": clear_history
    }


# ---------------------------------------------------------------------------
# Main area header
# ---------------------------------------------------------------------------

def render_main_header() -> None:
    """Render the main content area header."""
    col1, col2 = st.columns([5, 1])
    with col1:
        st.title("🧵 STRINGS")
        st.caption("Elite AI String Problem Solver — Fully Offline, No APIs Required")
    with col2:
        st.markdown("")  # spacing


# ---------------------------------------------------------------------------
# Tab layout for multi-view
# ---------------------------------------------------------------------------

def render_main_tabs():
    """
    Create the main content tabs (standardized name used across app).

    Returns:
        Tuple of (chat_tab, problems_tab, patterns_tab)
    """
    chat_tab, problems_tab, patterns_tab = st.tabs([
        "💬 Chat",
        "📚 Problem Browser",
        "🎯 Pattern Reference"
    ])
    return chat_tab, problems_tab, patterns_tab


# Backward compatibility (if any file uses old name)
def create_main_tabs():
    return render_main_tabs()