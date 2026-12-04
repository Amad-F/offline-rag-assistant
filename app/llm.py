"""Talking to the local model through Ollama."""

import time
from collections.abc import Iterator

from . import config

OPTIONS = {"temperature": 0.1, "num_ctx": 4096}


class LLMError(RuntimeError):
    pass


def _client():
    import ollama

    return ollama.Client(host=config.OLLAMA_HOST)


def _unreachable(exc: Exception) -> LLMError:
    return LLMError(f"Could not reach the local model '{config.LLM_MODEL}' at {config.OLLAMA_HOST}: {exc}")


def complete(messages: list[dict], attempts: int = 3) -> str:
    """Whole answer in one go. Retries a couple of times because Ollama can be slow to load a model."""
    for attempt in range(1, attempts + 1):
        try:
            response = _client().chat(model=config.LLM_MODEL, messages=messages, options=OPTIONS)
            return response["message"]["content"].strip()
        except Exception as exc:
            if attempt == attempts:
                raise _unreachable(exc) from exc
            time.sleep(2 * attempt)
    raise LLMError("unreachable")


def stream(messages: list[dict], attempts: int = 3) -> Iterator[str]:
    """Yield the answer piece by piece as the model generates it.

    On a CPU the full answer can take 20-30 seconds, but the first words arrive in a couple,
    so streaming makes the assistant feel far more responsive. Retries only happen before
    the first piece arrives; once text has been sent we can't take it back.
    """
    for attempt in range(1, attempts + 1):
        try:
            parts = iter(_client().chat(model=config.LLM_MODEL, messages=messages, options=OPTIONS, stream=True))
            first = next(parts, None)
            break
        except Exception as exc:
            if attempt == attempts:
                raise _unreachable(exc) from exc
            time.sleep(2 * attempt)

    if first is None:
        return
    yield first["message"]["content"]
    try:
        for part in parts:
            text = part["message"]["content"]
            if text:
                yield text
    except Exception as exc:
        raise LLMError(f"The local model stopped part-way through the answer: {exc}") from exc
