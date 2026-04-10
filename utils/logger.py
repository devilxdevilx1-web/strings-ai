"""
utils/logger.py
===============
Centralized logging configuration for the STRINGS AI system.
"""

import logging
import os
from datetime import datetime
from pathlib import Path


# ─── Log Directory ────────────────────────────────────────────────────────────

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
_LOG_FILE = LOG_DIR / f"strings_ai_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


# ─── Custom Formatter ─────────────────────────────────────────────────────────

class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG:    "\033[36m",
        logging.INFO:     "\033[32m",
        logging.WARNING:  "\033[33m",
        logging.ERROR:    "\033[31m",
        logging.CRITICAL: "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, "")
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


# ─── Logger Factory ───────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(ColorFormatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    ))

    file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


# ─── Pre-built loggers (imported by other modules) ────────────────────────────

logger          = get_logger("strings_ai.root")
app_logger      = get_logger("strings_ai.app")
pipeline_logger = get_logger("strings_ai.pipeline")


# ─── Utility log functions ────────────────────────────────────────────────────

def log_pipeline_step(step: str, data: str = "", level: str = "info") -> None:
    msg = f"[PIPELINE] {step.upper()}"
    if data:
        msg += f" → {data}"
    getattr(pipeline_logger, level, pipeline_logger.info)(msg)


def log_llm_call(model: str, prompt_length: int, response_length: int) -> None:
    pipeline_logger.debug(
        f"[LLM] model={model} | prompt={prompt_length} chars | response={response_length} chars"
    )


def log_query(query: str, intent: str, patterns: list) -> None:
    pipeline_logger.info(
        f"[QUERY] intent={intent} | patterns={patterns} | q='{query[:60]}'"
    )


def log_error(location: str, error: Exception) -> None:
    pipeline_logger.error(
        f"[ERROR] {location} → {type(error).__name__}: {error}"
    )