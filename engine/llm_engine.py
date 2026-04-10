"""
engine/llm_engine.py
====================
Abstraction layer for the Ollama local LLM.
Handles all HTTP communication with the Ollama API running at localhost.
Provides both streaming and non-streaming interfaces.
This module knows NOTHING about string problems — it's a pure LLM client.

Prerequisites:
    - Ollama installed: https://ollama.ai
    - A model pulled: `ollama pull mistral` or `ollama pull llama3`
    - Ollama running: `ollama serve`
"""

import json
import requests
from typing import Generator, List, Dict, Optional, Any
from utils.logger import get_logger, log_llm_call
from utils.helpers import timed

logger = get_logger(__name__)


# ─── Configuration ────────────────────────────────────────────────────────────

DEFAULT_MODEL = "mistral"          # Change to "llama3" or "llama3.1" if preferred
OLLAMA_BASE_URL = "http://localhost:11434"
CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
GENERATE_ENDPOINT = f"{OLLAMA_BASE_URL}/api/generate"
MODELS_ENDPOINT = f"{OLLAMA_BASE_URL}/api/tags"

DEFAULT_OPTIONS = {
    "temperature": 0.3,      # Low temperature for more deterministic, focused answers
    "top_p": 0.9,
    "num_predict": 2048,     # Max tokens to generate
    "stop": [],
}


# ─── Main LLM Engine Class ────────────────────────────────────────────────────

class LLMEngine:
    """
    Client for the Ollama local LLM server.

    Provides:
    - Chat (multi-turn conversation with system/user/assistant roles)
    - Generate (single-turn completion)
    - Model listing and availability checks
    - Streaming and non-streaming responses

    Raises:
        OllamaConnectionError: If Ollama server is not reachable.
        OllamaModelError: If the requested model is not available.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        options: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Initialize the LLM engine.

        Args:
            model: Ollama model name to use (e.g., "mistral", "llama3").
            base_url: Ollama server base URL.
            options: Model generation options (temperature, etc.).
        """
        self.model = model
        self.base_url = base_url
        self.chat_endpoint = f"{base_url}/api/chat"
        self.generate_endpoint = f"{base_url}/api/generate"
        self.models_endpoint = f"{base_url}/api/tags"
        self.options = {**DEFAULT_OPTIONS, **(options or {})}

        logger.info(f"LLMEngine initialized: model={model}, url={base_url}")

    def is_available(self) -> bool:
        """
        Check if the Ollama server is running and reachable.

        Returns:
            bool: True if server is up, False otherwise.
        """
        try:
            response = requests.get(self.models_endpoint, timeout=3)
            return response.status_code == 200
        except requests.exceptions.ConnectionError:
            logger.warning("Ollama server not reachable at %s", self.base_url)
            return False
        except Exception as e:
            logger.error("Unexpected error checking Ollama: %s", e)
            return False

    def list_models(self) -> List[str]:
        """
        List all locally available Ollama models.

        Returns:
            List of model names (e.g., ["mistral:latest", "llama3:latest"]).
        """
        try:
            response = requests.get(self.models_endpoint, timeout=5)
            response.raise_for_status()
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error("Failed to list models: %s", e)
            return []

    def model_exists(self, model_name: Optional[str] = None) -> bool:
        """
        Check if a specific model is available locally.

        Args:
            model_name: Model to check (defaults to self.model).

        Returns:
            bool: True if model is available.
        """
        target = model_name or self.model
        available = self.list_models()
        # Check both "mistral" and "mistral:latest" formats
        return any(
            target in m or m.split(":")[0] == target
            for m in available
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        stream: bool = False
    ) -> str:
        """
        Send a multi-turn chat request to Ollama.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
                      Roles: "user", "assistant" (system handled separately)
            system_prompt: Optional system message to prepend.
            stream: If True, stream tokens (for UI display).

        Returns:
            str: The assistant's response text.

        Raises:
            OllamaConnectionError: If server is unavailable.
        """
        # Build message list with optional system prompt
        all_messages = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(messages)

        payload = {
            "model": self.model,
            "messages": all_messages,
            "stream": stream,
            "options": self.options,
        }

        logger.debug(
            "Sending chat request: model=%s, messages=%d",
            self.model, len(all_messages)
        )

        try:
            if stream:
                return self._stream_chat(payload)
            else:
                return self._blocking_chat(payload)

        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama. Is it running?")
            raise OllamaConnectionError(
                "Cannot connect to Ollama server. "
                "Please ensure Ollama is running: `ollama serve`"
            )
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out")
            raise OllamaConnectionError(
                "Ollama request timed out. The model may be loading or overloaded."
            )

    def _blocking_chat(self, payload: Dict[str, Any]) -> str:
        """
        Send a blocking (non-streaming) chat request.

        Args:
            payload: Request payload dict.

        Returns:
            str: Complete response text.
        """
        payload["stream"] = False
        response = requests.post(
            self.chat_endpoint,
            json=payload,
            timeout=120  # 2 minutes for complex responses
        )
        response.raise_for_status()
        data = response.json()

        content = data["message"]["content"]
        log_llm_call(
            model=self.model,
            prompt_length=sum(len(m["content"]) for m in payload["messages"]),
            response_length=len(content)
        )
        return content

    def _stream_chat(self, payload: Dict[str, Any]) -> Generator[str, None, None]:
        """
        Send a streaming chat request, yielding tokens as they arrive.

        Args:
            payload: Request payload dict.

        Yields:
            str: Individual response tokens/chunks.
        """
        payload["stream"] = True
        with requests.post(
            self.chat_endpoint,
            json=payload,
            stream=True,
            timeout=120
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        if token := chunk.get("message", {}).get("content", ""):
                            yield token
                        if chunk.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue

    def chat_stream_to_string(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None
    ) -> Generator[str, None, None]:
        """
        Convenience method: stream chat response as a generator.
        Used by Streamlit's st.write_stream().

        Args:
            messages: Conversation messages.
            system_prompt: System message.

        Yields:
            str: Response chunks for streaming display.
        """
        yield from self.chat(messages, system_prompt=system_prompt, stream=True)

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None
    ) -> str:
        """
        Single-turn text generation (no conversation history).
        Useful for classification, extraction, and analysis tasks.

        Args:
            prompt: The input prompt.
            system: Optional system message.

        Returns:
            str: Generated text.
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {**self.options, "temperature": 0.1},  # Lower for classification
        }
        if system:
            payload["system"] = system

        try:
            response = requests.post(
                self.generate_endpoint,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")

        except requests.exceptions.ConnectionError:
            raise OllamaConnectionError("Ollama server not running.")
        except Exception as e:
            logger.error("Generate request failed: %s", e)
            return ""

    def get_status(self) -> Dict[str, Any]:
        """
        Get full status information about the Ollama server and model.

        Returns:
            dict: Status information including availability, models, and config.
        """
        available = self.is_available()
        models = self.list_models() if available else []
        model_ready = self.model_exists() if available else False

        return {
            "server_running": available,
            "current_model": self.model,
            "model_available": model_ready,
            "available_models": models,
            "base_url": self.base_url,
            "options": self.options,
        }


# ─── Custom Exceptions ────────────────────────────────────────────────────────

class OllamaConnectionError(Exception):
    """Raised when the Ollama server is not reachable."""
    pass


class OllamaModelError(Exception):
    """Raised when the requested model is not available."""
    pass


# ─── Singleton Factory ────────────────────────────────────────────────────────

_engine_instance: Optional[LLMEngine] = None


def get_engine(model: str = DEFAULT_MODEL) -> LLMEngine:
    """
    Get or create the singleton LLMEngine instance.
    Ensures only one engine is created per process.

    Args:
        model: Model name to use.

    Returns:
        LLMEngine: The shared engine instance.
    """
    global _engine_instance
    if _engine_instance is None or _engine_instance.model != model:
        _engine_instance = LLMEngine(model=model)
    return _engine_instance