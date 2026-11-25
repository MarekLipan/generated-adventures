"""The text model (Gemini or an OpenAI-compatible server), the game master's chair,
and the API retry policy."""

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic_ai import Agent, NativeOutput, Tool
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.settings import ModelSettings

from . import chair, game_log
from .config import settings

logger = logging.getLogger(__name__)


def get_text_model():
    """Build the pydantic-ai text model for the configured LLM_PROVIDER.

    - "gemini": Google Gemini (GoogleModel + GoogleProvider), model LLM_MODEL.
    - "ollama"/"openai-compatible": any OpenAI-compatible endpoint via LLM_BASE_URL.

    Centralizing this lets every generation call switch providers from config with
    no code change, and keeps the model id (e.g. gemini-3.1-flash-lite) in one place.
    """
    provider = settings.LLM_PROVIDER.lower()
    if provider == "gemini":
        return GoogleModel(
            settings.LLM_MODEL,
            provider=GoogleProvider(api_key=settings.GOOGLE_API_KEY),
        )

    # OpenAI-compatible local servers (Ollama, llama.cpp, LM Studio).
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(
        settings.LLM_MODEL,
        provider=OpenAIProvider(
            base_url=settings.LLM_BASE_URL, api_key=settings.LLM_API_KEY
        ),
    )


# Whose job a text call is. The game master knows the plot; a player (an AI
# companion) never does, so a player's call never reaches the game master's chair.
Role = Literal["game master", "player"]


def text_agent(output_type, tools: Sequence[Callable | Tool] = (), *, role: Role):
    """Build a text Agent with NATIVE structured output for one role's job.

    In a game whose game master is an agent, the game master's jobs go to the
    game master's chair (see core/chair.py); every other job goes to the
    configured model.

    The reply is the provider's native JSON-schema response (NativeOutput), not an
    output tool, so the final answer works the same way on every backend. ``tools``
    are functions the model may call before it answers; pydantic-ai runs them and
    sends the results back, echoing Gemini 3's thought signatures as it must.

    Replies are capped at MAX_OUTPUT_TOKENS, and an invalid reply is not sent back
    for correction: call_with_retries asks again from scratch instead.
    """
    if role == "game master" and chair.GAME_MASTER.runs(game_log.current_game()):
        # An agent takes as long as it needs; the chair notices if it leaves.
        model = LoggedModel(chair.GAME_MASTER.model(output_type, tools), timeout=None)
    else:
        model = LoggedModel(get_text_model(), timeout=REQUEST_TIMEOUT)
    return Agent(
        model=model,
        output_type=NativeOutput(output_type),
        tools=list(tools),
        model_settings=ModelSettings(max_tokens=MAX_OUTPUT_TOKENS),
        retries={"output": 0},
    )


class LoggedModel(WrapperModel):
    """Writes every request and reply of the wrapped model to the game log, and
    cuts off a request that takes longer than ``timeout`` seconds.

    Wrapping the model rather than the agent catches every call, including
    pydantic-ai's own validation retries and our plot fix-up follow-ups.
    """

    def __init__(self, wrapped, timeout: float | None):
        super().__init__(wrapped)
        self.timeout = timeout

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        output = model_request_parameters.output_object
        title = f"Text model: {self.model_name}" + (
            f" → {output.name}" if output and output.name else ""
        )
        sections = _render_request(messages)
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(
                self.wrapped.request(
                    messages, model_settings, model_request_parameters
                ),
                self.timeout,
            )
        except Exception as e:
            sections["error"] = f"{type(e).__name__}: {e}"
            game_log.record(title, sections)
            raise
        sections["reply"] = "\n\n".join(_render_part(p) for p in response.parts)
        sections["took"] = f"{time.monotonic() - started:.1f}s, {response.usage}"
        game_log.record(title, sections)
        return response


def _render_request(messages: list[ModelMessage]) -> dict[str, object]:
    """The messages new in this call; earlier turns were logged by earlier calls."""
    last_reply = max(
        (i for i, m in enumerate(messages) if isinstance(m, ModelResponse)),
        default=-1,
    )
    sections: dict[str, object] = {}
    if last_reply >= 0:
        sections["continues"] = (
            f"a conversation of {last_reply + 1} earlier message(s), logged above"
        )
    for message in messages[last_reply + 1 :]:
        for part in message.parts:
            name = part.part_kind
            while name in sections:
                name += "+"
            sections[name] = _render_part(part)
    return sections


def _render_part(part) -> str:
    content = getattr(part, "content", None)
    if isinstance(content, str):
        return game_log.pretty(content)
    if content is None and hasattr(part, "args"):  # a tool call
        return f"{part.tool_name}({part.args})"
    return game_log.pretty(str(content))


# --- Limits and retries ----------------------------------------------------------------

# A scene reply is 900-1,400 tokens and a plot graph about 4,000, but Gemini
# Flash-Lite sometimes repeats one phrase until its own 65k-token limit, which takes
# about two minutes. This cap ends such a reply after about 30 seconds.
MAX_OUTPUT_TOKENS = 16_384

# A busy or rate-limited API: wait, then try again, backing off. Each status with
# what it means, for the error the player sees when the retries run out.
BUSY_STATUSES = {
    429: "has hit its rate limit or used up its daily quota",
    500: "had an internal error",
    503: "is overloaded",
}
MAX_RETRIES = 5
RETRY_DELAY = 3  # seconds
RETRY_BACKOFF = 2

# An unusable reply (cut off, or not matching the schema) or a request that hangs:
# ask again at once. A fresh request does better than sending the broken reply
# back for correction.
MAX_ATTEMPTS = 3
# Per model request. A scene takes under 10 s and a capped runaway reply about
# 35 s, but a request can also stall for minutes with nothing coming back.
REQUEST_TIMEOUT = 90  # seconds


class GenerationError(RuntimeError):
    """The text model kept returning replies the game can't use."""


class ModelUnavailableError(RuntimeError):
    """The text model's API kept turning requests away: busy, rate-limited or out of
    quota. Nothing is wrong with the game; trying again later helps."""


async def call_with_retries(func: Callable, *args, **kwargs) -> Any:
    """Call an agent, retrying a busy API and asking again after an unusable reply
    or a request that took longer than REQUEST_TIMEOUT (see LoggedModel)."""
    delay = RETRY_DELAY
    busy = 0
    unusable = 0
    started = time.monotonic()
    while True:
        try:
            return await func(*args, **kwargs)
        except ModelHTTPError as e:
            status = e.status_code
            if status not in BUSY_STATUSES:
                logger.error(f"API error {status}: {e}")
                raise
            busy += 1
            if busy >= MAX_RETRIES:
                waited = _duration(time.monotonic() - started)
                message = (
                    f"{settings.LLM_MODEL} {BUSY_STATUSES[status]} (HTTP {status}): "
                    f"gave up after {busy + unusable} tries over {waited}."
                )
                logger.error(f"{message} Last reply: {e}")
                raise ModelUnavailableError(message) from e
            logger.warning(
                f"API error {status} ({busy}/{MAX_RETRIES}), retrying in {delay}s"
            )
            await asyncio.sleep(delay)
            delay *= RETRY_BACKOFF
        except (UnexpectedModelBehavior, TimeoutError) as e:
            unusable += 1
            problem = (
                f"no reply within {REQUEST_TIMEOUT}s"
                if isinstance(e, TimeoutError)
                else str(e)
            )
            # LoggedModel logged the request; this says what happens next.
            game_log.record(
                "Text model: no usable reply",
                {"attempt": f"{unusable} of {MAX_ATTEMPTS}", "problem": problem},
            )
            if unusable >= MAX_ATTEMPTS:
                raise GenerationError(
                    f"The text model returned no usable reply {unusable} times "
                    f"in a row (the last: {problem})."
                ) from e
            logger.warning(
                f"Unusable reply ({unusable}/{MAX_ATTEMPTS}), asking again: {problem}"
            )


def _duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"
