"""The game master's chair: an outside agent, such as Claude, can take the game
master's place.

Every text-model call is a job for a role. While an agent sits in the game
master's chair, the game master's jobs come here instead of going to the model:
preparing the adventure, reading actions, writing scenes, answering the players'
questions, recaps. The agent gets the same prompt the model would, answers with
the same structured reply, and the game checks that reply as it checks the
model's: the schema, the plot rules, and a rewrite when a scene breaks them.
Players' jobs (AI companions) never come here, so the plot stays with the game
master.

The agent picks up jobs over MCP (webapp/mcp_gm.py). It sits down by asking for
work and stays seated while it keeps coming back. One that hasn't been back for
LEASE seconds has left: a job it hadn't finished fails, and the next job goes to
the model again.

A job's tools (the game master's dice) run here when the agent calls them, and
their results go straight back to it, so a job is one request and one reply.
"""

import asyncio
import inspect
import itertools
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError, validate_call
from pydantic_ai import Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from . import game_log

# An agent that hasn't asked for work or answered for this long has left.
LEASE = 300  # seconds
# How often a waiting job checks that its agent is still there.
CHECK_EVERY = 1.0  # seconds
# How long next_job waits for work before telling the agent to ask again.
MAX_WAIT = 30  # seconds


class ChairEmptied(RuntimeError):
    """The agent in the chair left before it finished a job."""


@dataclass
class Job:
    id: int
    game_id: str | None
    output_type: type
    request: str  # what the agent reads: the prompt, or what's new since its job
    continues: int | None  # the job whose answer this one follows up on
    tools: dict[str, Callable]
    tool_notes: list[str]
    reply: asyncio.Future[str]
    taken: bool = False

    def brief(self) -> str:
        """The job as the agent reads it."""
        schema = TypeAdapter(self.output_type).json_schema()
        head = f"Job {self.id}" + (f" (game {self.game_id})" if self.game_id else "")
        if self.continues:
            head += f", following up on your answer to job {self.continues}"
        parts = [
            f"{head}: reply with a {self.output_type.__name__}.",
            self.request,
            f"Answer with answer(job={self.id}, reply=<JSON>), the JSON matching "
            f"this schema:\n{json.dumps(schema, separators=(',', ':'))}",
        ]
        if self.tool_notes:
            parts.append(
                "Before answering you may call these, with "
                f"use_tool(job={self.id}, tool=<name>, arguments={{...}}):\n"
                + "\n".join(self.tool_notes)
            )
        return "\n\n".join(parts)


class Chair:
    """One role's chair: the jobs waiting for the agent in it."""

    def __init__(self, role: str):
        self.role = role
        self._jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)
        self._seen: float | None = None

    # --- The agent's side ---

    def occupied(self) -> bool:
        return self._seen is not None and time.monotonic() - self._seen < LEASE

    async def next_job(self, wait: float = MAX_WAIT) -> Job | None:
        """Sit down (or stay seated) and take the oldest job nobody has taken,
        waiting up to ``wait`` seconds for one."""
        until = time.monotonic() + min(wait, MAX_WAIT)
        while True:
            self._seen = time.monotonic()
            job = next((j for j in self._jobs.values() if not j.taken), None)
            if job is not None:
                job.taken = True
                return job
            if time.monotonic() >= until:
                return None
            await asyncio.sleep(min(CHECK_EVERY, until - time.monotonic()))

    async def use_tool(self, job_id: int, tool: str, arguments: dict) -> str:
        """Run one of a job's tools for the agent and return its result."""
        job = self._job(job_id)
        fn = job.tools.get(tool)
        if fn is None:
            offered = ", ".join(job.tools) or "none"
            raise ValueError(f"Job {job_id} has no tool {tool!r}; it offers: {offered}")
        try:
            result = validate_call(fn)(**arguments)
        except ValidationError as e:
            raise ValueError(_problems(e)) from None
        if inspect.isawaitable(result):
            result = await result
        return str(result)

    def answer(self, job_id: int, reply: str) -> None:
        """Hand in a job's reply; raises ValueError, with what to fix, if the
        reply doesn't match the job's schema."""
        job = self._job(job_id)
        try:
            TypeAdapter(job.output_type).validate_json(reply)
        except ValidationError as e:
            raise ValueError(_problems(e)) from None
        del self._jobs[job_id]
        job.reply.set_result(reply)

    def leave(self) -> None:
        """Stand up. Jobs not yet answered fail; the next ones go to the model."""
        self._seen = None
        for job in list(self._jobs.values()):
            self._fail(job)

    def _job(self, job_id: int) -> Job:
        self._seen = time.monotonic()
        job = self._jobs.get(job_id)
        if job is None or not job.taken:
            raise ValueError(f"No job {job_id} waiting for your answer")
        return job

    def _fail(self, job: Job) -> None:
        self._jobs.pop(job.id, None)
        if not job.reply.done():
            job.reply.set_exception(
                ChairEmptied(
                    f"The {self.role} at the chair left before finishing job {job.id}."
                )
            )

    # --- The game's side ---

    def model(self, output_type: type, tools: Sequence[Callable | Tool] = ()):
        """A pydantic-ai model whose replies come from the agent in this chair."""

        async def ask_the_agent(messages: list[ModelMessage], info: AgentInfo):
            job = self._post(messages, info, output_type, tools)
            try:
                while True:
                    try:
                        reply = await asyncio.wait_for(
                            asyncio.shield(job.reply), CHECK_EVERY
                        )
                        break
                    except TimeoutError:
                        if not self.occupied():
                            self._fail(job)
            finally:
                self._jobs.pop(job.id, None)  # answered, failed or given up on
            return ModelResponse(
                parts=[TextPart(reply)],
                model_name=self.model_name,
                provider_response_id=str(job.id),
            )

        return FunctionModel(
            ask_the_agent,
            model_name=self.model_name,
            profile=ModelProfile(supports_json_schema_output=True),
        )

    @property
    def model_name(self) -> str:
        return f"the agent in the {self.role}'s chair"

    def _post(self, messages, info: AgentInfo, output_type, tools) -> Job:
        offered = {t.name for t in info.function_tools}
        callables = {_tool_name(t): _tool_function(t) for t in tools}
        continues, request = _render(messages, self.model_name)
        job = Job(
            id=next(self._ids),
            game_id=game_log.current_game(),
            output_type=output_type,
            request=request,
            continues=continues,
            tools={n: f for n, f in callables.items() if n in offered},
            tool_notes=[
                f"- {t.name}{_signature(t.parameters_json_schema)}: {t.description}"
                for t in info.function_tools
            ],
            reply=asyncio.get_running_loop().create_future(),
        )
        self._jobs[job.id] = job
        return job


def _render(messages: list[ModelMessage], agent: str) -> tuple[int | None, str]:
    """The job's request: everything after the agent's own last answer, or the
    whole conversation when the agent hasn't answered in it."""
    answers = [
        m for m in messages if isinstance(m, ModelResponse) and m.model_name == agent
    ]
    continues = None
    if answers:
        continues = int(answers[-1].provider_response_id or 0) or None
        messages = messages[messages.index(answers[-1]) + 1 :]
    lines = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, TextPart):
                lines.append(f"(An earlier reply)\n{part.content}")
            elif isinstance(part, SystemPromptPart | UserPromptPart):
                lines.append(str(part.content).strip())
    return continues, "\n\n".join(lines)


def _problems(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'reply'}: {e['msg']}"
        for e in error.errors()[:10]
    )


def _tool_name(tool: Callable | Tool) -> str:
    return tool.name if isinstance(tool, Tool) else tool.__name__


def _tool_function(tool: Callable | Tool) -> Callable:
    return tool.function if isinstance(tool, Tool) else tool


def _signature(schema: dict) -> str:
    props = schema.get("properties", {})
    return (
        "("
        + ", ".join(
            f"{name}: {'|'.join(p['enum']) if 'enum' in p else p.get('type', 'any')}"
            for name, p in props.items()
        )
        + ")"
    )


GAME_MASTER = Chair("game master")
