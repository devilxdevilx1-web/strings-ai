"""
ui/components.py
----------------
Reusable Streamlit UI components for STRINGS AI.
Each function renders a specific piece of the interface.
"""

import streamlit as st
from typing import List, Optional, Dict


# ---------------------------------------------------------------------------
# Connection status
# ---------------------------------------------------------------------------

def render_connection_status(is_connected: bool) -> None:
    """
    Render a colored connection status badge in the sidebar.

    Args:
        is_connected: True if Ollama is reachable.
    """
    if is_connected:
        st.sidebar.success("🟢 Ollama Connected", icon="✅")
    else:
        st.sidebar.error("🔴 Ollama Offline", icon="⚠️")
        st.sidebar.markdown(
            "**To start Ollama:**\n"
            "```bash\nollama serve\n```\n"
            "Then in another terminal:\n"
            "```bash\nollama pull mistral\n```"
        )


# ---------------------------------------------------------------------------
# Mode selector
# ---------------------------------------------------------------------------

def render_mode_selector(current_mode: str = "steps") -> str:
    """
    Render the response mode radio selector in the sidebar.

    Args:
        current_mode: Currently active mode.

    Returns:
        Selected mode string.
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Response Mode")

    mode_options = {
        "💡 Hint": "hint",
        "📋 Step-by-Step": "steps",
        "✅ Full Solution": "solution",
        "🔍 Analyze My Code": "analyze"
    }

    # Find the display label for the current mode
    reverse_map = {v: k for k, v in mode_options.items()}
    default_label = reverse_map.get(current_mode, "📋 Step-by-Step")

    selected_label = st.sidebar.radio(
        label="How should STRINGS respond?",
        options=list(mode_options.keys()),
        index=list(mode_options.keys()).index(default_label),
        label_visibility="collapsed"
    )

    selected_mode = mode_options[selected_label]

    # Mode description tooltips
    descriptions = {
        "hint": "🤔 Just a nudge in the right direction",
        "steps": "📚 Full approach breakdown with examples",
        "solution": "💻 Complete code with explanation",
        "analyze": "🔬 Paste your code for review"
    }
    st.sidebar.caption(descriptions.get(selected_mode, ""))

    return selected_mode


# ---------------------------------------------------------------------------
# Skill level selector
# ---------------------------------------------------------------------------

def render_skill_selector(current_level: str = "intermediate") -> str:
    """
    Render the skill level selector in the sidebar.

    Args:
        current_level: Current skill level.

    Returns:
        Selected skill level string.
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧑‍💻 My Skill Level")

    levels = ["beginner", "intermediate", "advanced"]
    idx = levels.index(current_level) if current_level in levels else 1

    level_labels = {
        "beginner": "🌱 Beginner",
        "intermediate": "⚡ Intermediate",
        "advanced": "🔥 Advanced"
    }

    selected = st.sidebar.select_slider(
        "Skill Level",
        options=levels,
        value=current_level,
        format_func=lambda x: level_labels[x],
        label_visibility="collapsed"
    )
    return selected


# ---------------------------------------------------------------------------
# Session stats panel
# ---------------------------------------------------------------------------

def render_session_stats(stats: Dict) -> None:
    """
    Render a mini session statistics panel in the sidebar.

    Args:
        stats: Dict from SessionMemory.get_session_stats().
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Session Stats")

    col1, col2 = st.sidebar.columns(2)
    col1.metric("Queries", stats.get("query_count", 0))
    col2.metric("Solved", stats.get("problems_solved", 0))

    patterns = stats.get("patterns_seen", [])
    if patterns:
        st.sidebar.markdown(
            f"**Patterns explored:** {', '.join(patterns[:4])}"
            + ("..." if len(patterns) > 4 else "")
        )


# ---------------------------------------------------------------------------
# Pattern reference quick cards
# ---------------------------------------------------------------------------

def render_pattern_quick_ref() -> None:
    """Render collapsible pattern quick-reference cards in the sidebar."""
    st.sidebar.markdown("---")
    with st.sidebar.expander("📚 Pattern Quick Reference"):
        patterns = {
            "🪟 Sliding Window": "Longest/shortest substring with condition. O(n)",
            "🔤 Hashing": "Frequency count, anagram detection. O(n)",
            "👆👆 Two Pointers": "Palindrome check, reverse string. O(n)",
            "🧮 DP": "Edit distance, palindromes, decode ways. O(n²)",
            "🌲 Trie": "Prefix search, word break, word search. O(m)",
            "🔍 KMP": "Pattern matching, repeated patterns. O(n+m)",
        }
        for name, desc in patterns.items():
            st.markdown(f"**{name}**  \n{desc}")
            st.markdown("---")


# ---------------------------------------------------------------------------
# Chat input area
# ---------------------------------------------------------------------------

def render_chat_input(mode: str = "steps") -> tuple:
    """
    Render the main chat input area.
    Returns (user_query, user_code, submitted).

    Args:
        mode: Current mode (affects placeholder and code area visibility).

    Returns:
        Tuple of (query_string, code_string_or_None, submit_bool).
    """
    placeholders = {
        "hint":     "e.g. 'Give me a hint for longest substring without repeating characters'",
        "steps":    "e.g. 'How do I solve minimum window substring?'",
        "solution": "e.g. 'Show me the full solution for group anagrams'",
        "analyze":  "Describe the problem (optional)..."
    }

    user_query = st.chat_input(
        placeholder=placeholders.get(mode, "Ask about any string problem...")
    )

    user_code = None
    if mode == "analyze":
        user_code_input = st.text_area(
            "📝 Paste Your Code Here",
            height=200,
            placeholder="def longest_substring(s: str) -> int:\n    # your code here\n    pass",
            key="code_input"
        )
        user_code = user_code_input if user_code_input.strip() else None

    return user_query, user_code


# ---------------------------------------------------------------------------
# Chat message rendering
# ---------------------------------------------------------------------------

def render_chat_message(role: str, content: str) -> None:
    """
    Render a single chat message bubble.

    Args:
        role: "user" or "assistant".
        content: Message content (supports Markdown).
    """
    with st.chat_message(role, avatar="🧑" if role == "user" else "🧠"):
        st.markdown(content)


def render_thinking_spinner() -> "contextmanager":
    """Return a spinner context manager for LLM processing."""
    return st.spinner("🧠 STRINGS is thinking...")


# ---------------------------------------------------------------------------
# Response metadata badges
# ---------------------------------------------------------------------------

def render_response_metadata(
    patterns: List[str],
    problem_title: str = "",
    intent: str = ""
) -> None:
    """
    Render small metadata badges below the assistant response.

    Args:
        patterns: Detected pattern names.
        problem_title: Matched problem title.
        intent: Routing intent used.
    """
    cols = st.columns([2, 2, 1])

    if problem_title:
        cols[0].caption(f"📌 Problem: **{problem_title}**")

    if patterns:
        badges = " ".join(f"`{p}`" for p in patterns)
        cols[1].caption(f"🎯 Patterns: {badges}")

    if intent:
        mode_icons = {
            "hint": "💡", "steps": "📋",
            "solution": "✅", "analyze": "🔍", "teach": "📖"
        }
        icon = mode_icons.get(intent, "🤖")
        cols[2].caption(f"{icon} `{intent}`")


# ---------------------------------------------------------------------------
# Welcome / empty state
# ---------------------------------------------------------------------------

def render_welcome_screen() -> None:
    """Render the initial welcome screen when no messages exist."""
    st.markdown("""
    ## Welcome to **STRINGS** 🧵
    ### Elite AI String Problem Solver — Fully Offline

    I'm your expert tutor for **string algorithm problems**. I can help you:

    | 💡 | 📋 | ✅ | 🔍 |
    |---|---|---|---|
    | Get hints | Learn step-by-step | See full solutions | Analyze your code |

    ---

    ### 🚀 Try asking:
    - *"How do I solve longest substring without repeating characters?"*
    - *"Teach me the sliding window pattern"*
    - *"Give me a hint for minimum window substring"*
    - *"Show me the solution for group anagrams"*

    ---
    👈 **Select your mode and skill level** in the sidebar to customize your experience.
    """)