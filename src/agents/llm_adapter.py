
"""Provider-independent LLM adapter using the Python standard library."""

from __future__ import annotations

import json
import logging
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class LLMTimeoutError(TimeoutError):
    """The LLM request exceeded its configured timeout."""


class LLMConnectionError(RuntimeError):
    """The configured LLM endpoint could not be reached."""


class LLMHTTPError(RuntimeError):
    """The configured LLM endpoint returned an HTTP error."""


class LLMConfigurationError(RuntimeError):
    """The configured LLM provider is missing required settings."""


class LLMEmptyResponseError(RuntimeError):
    """The LLM returned no text."""


class LLMMalformedResponseError(RuntimeError):
    """The LLM returned malformed JSON or unsupported content."""


class LLMAdapter:
    """Generate answers using an OpenAI-compatible API or Ollama."""

    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        self.model = os.getenv("LLM_MODEL", "llama3.2:1b")
        self.api_key = os.getenv("LLM_API_KEY", "")
        try:
            self.timeout = float(os.getenv("LLM_TIMEOUT", "30"))
        except ValueError as exc:
            raise ValueError("LLM_TIMEOUT must be a number.") from exc
        if self.timeout <= 0:
            raise ValueError("LLM_TIMEOUT must be greater than zero.")

        if self.provider == "ollama":
            self.base_url = os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434"
            ).rstrip("/")
        else:
            self.base_url = os.getenv(
                "LLM_BASE_URL", "https://api.openai.com/v1"
            ).rstrip("/")
        self.last_request_time_ms = 0.0
        self.last_error_type: str | None = None

    def __call__(self, prompt: str) -> str:
        import time

        request_start = time.perf_counter()
        self.last_error_type = None
        if self.provider == "ollama":
            url = f"{self.base_url}/api/chat"
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a source-grounded answer assistant. "
                            "Use only supplied sources. Never invent citations."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "num_predict": 180,
                },
            }
            headers = {"Content-Type": "application/json"}
        else:
            if not self.api_key:
                self.last_error_type = "configuration_error"
                raise LLMConfigurationError(
                    "The configured LLM provider is missing credentials."
                )

            url = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            self.last_error_type = "http_error"
            logger.warning("LLM request failed with HTTP status %s", exc.code)
            raise LLMHTTPError(
                f"Ollama returned HTTP {exc.code}."
                if self.provider == "ollama"
                else f"LLM provider returned HTTP {exc.code}."
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                self.last_error_type = "timeout"
                logger.warning("LLM request timed out after %.1f seconds", self.timeout)
                raise LLMTimeoutError(
                    f"LLM request timed out after {self.timeout:g} seconds."
                ) from exc
            self.last_error_type = "connection_error"
            logger.warning("LLM endpoint connection failed")
            raise LLMConnectionError(
                "Ollama is unavailable. Check that the local Ollama service is running."
                if self.provider == "ollama"
                else "The configured LLM provider is unavailable."
            ) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.last_error_type = "malformed_response"
            logger.warning("LLM returned malformed response JSON")
            raise LLMMalformedResponseError(
                "LLM returned an invalid response."
            ) from exc

        if not isinstance(result, dict):
            self.last_error_type = "malformed_response"
            logger.warning("LLM returned a non-object response")
            raise LLMMalformedResponseError("LLM returned an invalid response.")

        if self.provider == "ollama":
            message = result.get("message")
            answer = message.get("content", "") if isinstance(message, dict) else ""
        else:
            choices = result.get("choices", [])
            answer = (
                choices[0].get("message", {}).get("content", "")
                if choices else ""
            )

        if not isinstance(answer, str) or not answer.strip():
            self.last_error_type = "empty_response"
            logger.warning("LLM returned an empty answer")
            raise LLMEmptyResponseError("LLM returned an empty answer.")

        self.last_request_time_ms = (time.perf_counter() - request_start) * 1000.0
        return answer.strip()
