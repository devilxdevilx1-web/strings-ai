"""
utils/helpers.py
================
General-purpose helper functions used across the STRINGS AI codebase.
"""

import re
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from functools import wraps


# ─── File I/O ─────────────────────────────────────────────────────────────────

def load_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


# ─── String Helpers ───────────────────────────────────────────────────────────

def extract_code_blocks(text: str) -> List[str]:
    pattern = r"```(?:\w+)?\n?(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    return [m.strip() for m in matches if m.strip()]


def extract_first_code_block(text: str) -> Optional[str]:
    blocks = extract_code_blocks(text)
    return blocks[0] if blocks else None


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def truncate(text: str, max_len: int = 200, suffix: str = "...") -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len - len(suffix)] + suffix


def normalize_pattern_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[\s\-]+", "_", name)
    return name.strip("_")


def normalize_query(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace for intent matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ─── Keyword Extraction ───────────────────────────────────────────────────────

def extract_keywords(text: str) -> List[str]:
    STOP_WORDS = {
        "the", "a", "an", "is", "it", "in", "on", "at", "to", "for",
        "of", "and", "or", "i", "my", "how", "what", "why", "when",
        "can", "do", "does", "this", "that", "with", "me", "please",
        "help", "explain", "tell", "show", "give", "get", "find", "want"
    }
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    return [w for w in words if w not in STOP_WORDS]


# ─── Similarity Helpers ───────────────────────────────────────────────────────

def jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def keyword_overlap_score(query_keywords: List[str], target_keywords: List[str]) -> float:
    return jaccard_similarity(set(query_keywords), set(target_keywords))


# ─── Timing Decorator ─────────────────────────────────────────────────────────

def timed(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[TIMER] {func.__name__} took {elapsed:.2f}s")
        return result
    return wrapper


# ─── Formatting Helpers ───────────────────────────────────────────────────────

def wrap_in_markdown_code(code: str, language: str = "python") -> str:
    return f"```{language}\n{code}\n```"


def bullet_list(items: List[str], indent: int = 0) -> str:
    prefix = " " * indent
    return "\n".join(f"{prefix}- {item}" for item in items)


def numbered_list(items: List[str]) -> str:
    return "\n".join(f"{i + 1}. {item}" for i, item in enumerate(items))


def section(title: str, content: str, level: int = 2) -> str:
    hashes = "#" * level
    return f"{hashes} {title}\n\n{content}"