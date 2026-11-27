"""The game master's chair: an outside agent, such as Claude, runs the game.

Every text-model call is a job for a role. In a game whose game master is an
agent (Game.game_master), the game master's jobs come here instead of going to
the model: preparing the adventure, reading actions, writing scenes, answering
the players' questions, recaps. The agent gets the same prompt the model would,
answers with the same structured reply, and the game checks that reply as it
checks the model's: the schema, the plot rules, and a rewrite when a scene
breaks them. Players' jobs never come here, so the plot stays with the game
master.

Agents pick up jobs over MCP (webapp/mcp_gm.py). A job waits until an agent
takes it, as long as that takes: the game has no other game master. A job whose
agent goes quiet for LEASE seconds, or leaves, goes back in the queue for the
next agent.

In a game whose game master is Claude, summoned by the game, each job also
summons Claude for it (``Chair.summon``, a run of Claude Code: see
core/claude_code.py), which takes that job, answers it and stops. A follow-up
job resumes the conversation of the run whose answer it follows up on, so the
run has the prompt it answered; any other job starts a new one. A run that
stops without answering is summoned again, SUMMON_TRIES times in all, and then
the job fails with what went wrong. When the game stops waiting for a job, its
run is stopped too.

A closed game (nobody has it open: see webapp/services/game_flow.py) summons
nobody: its jobs wait, and next_job for it says so at once. A run already
writing finishes its job. When the game is open again, its waiting jobs
summon Claude.

A job's tools (the game master's dice) run here when the agent calls them, and
their results go straight back to it, so a job is one request and one reply.
"""

import asyncio
import inspect
import itertools
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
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

# A job its agent hasn't touched for this long goes back in the queue.
LEASE = 300  # seconds
# How often a waiting job checks on its agent.
CHECK_EVERY = 1.0  # seconds
# How long next_job may wait for work before telling the agent to ask again.
MAX_WAIT = 300  # seconds
# How often a job summons Claude before it fails.
SUMMON_TRIES = 3

# Summons Claude with a prompt, in a new conversation (its id) or resuming one
# (resume=True); returns what the run said when it stopped.
Summon = Callable[[str, str, bool], Awaitable[str]]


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
    touched: float = 0.0  # when its agent last took it or worked on it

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
    """One role's chair: the games it runs, and the jobs waiting for an agent."""

    def __init__(self, role: str):
        self.role = role
        self.games: set[str] = set()  # games whose game master is an agent
        self.summoned: set[str] = set()  # of those, games that summon Claude
        self.summon: Summon | None = None  # set by the app when it starts
        self.closed: set[str] = set()  # games nobody has open
        self._jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)
        self._conversations: dict[int, str] = {}  # job -> its run's conversation
        self._runs: set[asyncio.Task[None]] = set()  # runs still going
        self._run_of: dict[int, asyncio.Task[None]] = {}  # job -> its run

    def runs(self, game_id: str | None) -> bool:
        """Whether this game's jobs come to the chair."""
        return game_id is not None and game_id in self.games

    def close(self, game_id: str) -> None:
        """Nobody has the game open: its jobs summon nobody."""
        self.closed.add(game_id)

    def open(self, game_id: str) -> None:
        """The game is open again: its waiting jobs summon Claude."""
        self.closed.discard(game_id)
        for job in list(self._jobs.values()):
            if job.game_id == game_id and not job.taken:
                self._summon_for(job)

    # --- The agent's side ---

    async def next_job(
        self, game_id: str | None = None, wait: float = MAX_WAIT, job_id: int = 0
    ) -> Job | None:
        """Take the oldest job nobody has taken (of one game, if given), or job
        ``job_id``, waiting up to ``wait`` seconds for one."""
        if job_id:
            wanted = self._jobs.get(job_id)
            if wanted is None or wanted.taken:
                raise ValueError(f"Job {job_id} isn't waiting for an agent")
        until = time.monotonic() + min(wait, MAX_WAIT)
        while True:
            if game_id in self.closed:
                return None
            job = next(
                (
                    j
                    for j in self._jobs.values()
                    if not j.taken
                    and game_id in (None, j.game_id)
                    and job_id in (0, j.id)
                ),
                None,
            )
            if job is not None:
                job.taken, job.touched = True, time.monotonic()
                return job
            if time.monotonic() >= until:
                return None
            await asyncio.sleep(min(CHECK_EVERY, until - time.monotonic()))

    def brief(self, job_id: int) -> str:
        """A job the agent took, to read again."""
        return self._job(job_id).brief()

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
        """Stand up: every job taken and not answered goes back in the queue."""
        for job in self._jobs.values():
            job.taken = False

    def _job(self, job_id: int) -> Job:
        job = self._jobs.get(job_id)
        if job is None or not job.taken:
            raise ValueError(f"No job {job_id} waiting for your answer")
        job.touched = time.monotonic()
        return job

    # --- The game's side ---

    def model(self, output_type: type, tools: Sequence[Callable | Tool] = ()):
        """A pydantic-ai model whose replies come from the agent in this chair."""

        async def ask_the_agent(messages: list[ModelMessage], info: AgentInfo):
            job = self._post(messages, info, output_type, tools)
            self._summon_for(job)
            try:
                while True:
                    try:
                        reply = await asyncio.wait_for(
                            asyncio.shield(job.reply), CHECK_EVERY
                        )
                        break
                    except TimeoutError:
                        if job.taken and time.monotonic() - job.touched > LEASE:
                            job.taken = False  # its agent went quiet: requeue
            finally:
                self._jobs.pop(job.id, None)  # answered, failed or given up on
                run = self._run_of.pop(job.id, None)
                if run is not None and not job.reply.done():
                    run.cancel()  # a run that answered finishes on its own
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

    def _summon_for(self, job: Job) -> None:
        """Summon Claude for a job of a game that summons it, unless the game is
        closed or a run is on it already."""
        game = job.game_id
        if self.summon is None or game not in self.summoned or game in self.closed:
            return
        if job.id in self._run_of:
            return
        run = asyncio.create_task(self._summon(job, self.summon))
        self._run_of[job.id] = run
        self._runs.add(run)
        run.add_done_callback(self._runs.discard)

    async def _summon(self, job: Job, summon: Summon) -> None:
        """Summon Claude for ``job`` until it answers, or fail the job."""
        followed = self._conversations.pop(job.continues or 0, None)
        prompt = (
            f"Job {job.id} is waiting for you in the {self.role}'s chair. Take it "
            f"with next_job(job={job.id}), do it as it says, and hand in your "
            "reply with answer. Once your reply is accepted, you're done: stop."
        )
        said = ""
        for _ in range(SUMMON_TRIES):
            conversation = followed or str(uuid.uuid4())
            self._conversations[job.id] = conversation
            try:
                said = await summon(prompt, conversation, followed is not None)
            except (OSError, RuntimeError) as e:
                said = str(e)
            if job.reply.done():
                return
            job.taken = False  # back in the queue for the next run
        if not job.reply.done():
            job.reply.set_exception(
                RuntimeError(f"Claude didn't answer job {job.id}: {said}")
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
