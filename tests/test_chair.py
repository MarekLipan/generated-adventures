"""The game master's chair: in a game whose game master is an agent, the game
master's jobs go to the agent, and the game checks its answers as it checks the
model's. The `gm_chair`, `table` and `no_rendering` fixtures are in
tests/conftest.py."""

import asyncio
import re

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import chair, game, game_log, llm, persistence
from generated_adventures.core.models import GeneratedScene, PromptType

GAME = "g-agent"


class Answer(BaseModel):
    answer: str


@pytest.fixture
def agent_game(gm_chair):
    """A game id whose game master is an agent; its calls run inside it."""
    gm_chair.games.add(GAME)
    with game_log.for_game(GAME):
        yield gm_chair


@pytest.fixture
def summoned(agent_game):
    """Claude is summoned for the game's jobs. Call it with what a run does with
    its job's id; returns the runs: (prompt, conversation, resumed)."""
    agent_game.summoned.add(GAME)
    runs: list[tuple[str, str, bool]] = []

    def summon_with(act):
        async def summon(prompt: str, conversation: str, resume: bool) -> str:
            runs.append((prompt, conversation, resume))
            found = re.search(r"next_job\(job=(\d+)\)", prompt)
            assert found
            return await act(int(found.group(1)))

        agent_game.summon = summon
        return runs

    return summon_with


async def take(seat: chair.Chair) -> chair.Job:
    job = await seat.next_job(wait=1)
    assert job is not None
    return job


async def test_a_game_with_the_built_in_game_master_uses_the_model(
    agent_game, fake_llm
):
    fake_llm(lambda: ModelResponse(parts=[TextPart('{"answer": "from the model"}')]))

    with game_log.for_game("another game"):
        result = await llm.text_agent(Answer, role="game master").run("Is it dark?")

    assert result.output.answer == "from the model"


async def test_the_agent_gets_the_prompt_and_its_answer_is_checked(agent_game):
    run = asyncio.create_task(
        llm.text_agent(Answer, role="game master").run("Is the lighthouse dark?")
    )
    job = await take(agent_game)

    assert job.game_id == GAME
    assert "Is the lighthouse dark?" in job.brief()
    assert '"answer"' in job.brief()  # the schema to answer with
    with pytest.raises(ValueError, match="answer: Field required"):
        agent_game.answer(job.id, '{"reply": "Yes."}')
    agent_game.answer(job.id, '{"answer": "Dark as pitch."}')

    assert (await run).output.answer == "Dark as pitch."


async def test_a_players_job_never_reaches_the_chair(agent_game):
    with pytest.raises(RuntimeError, match="called the real text model"):
        llm.text_agent(Answer, role="player")


async def test_a_follow_up_shows_only_what_is_new(agent_game):
    agent = llm.text_agent(Answer, role="game master")
    first = asyncio.create_task(agent.run("Write the plot."))
    job = await take(agent_game)
    agent_game.answer(job.id, '{"answer": "A plot."}')
    done = await first

    again = asyncio.create_task(
        agent.run("Fix these problems: a clue.", message_history=done.all_messages())
    )
    follow_up = await take(agent_game)
    agent_game.answer(follow_up.id, '{"answer": "A fixed plot."}')

    assert follow_up.continues == job.id
    assert follow_up.request == "Fix these problems: a clue."
    assert (await again).output.answer == "A fixed plot."


async def test_a_job_whose_agent_goes_quiet_goes_to_the_next_agent(
    agent_game, monkeypatch
):
    monkeypatch.setattr(chair, "CHECK_EVERY", 0.01)
    run = asyncio.create_task(
        llm.text_agent(Answer, role="game master").run("Is the gate open?")
    )
    first = await take(agent_game)
    monkeypatch.setattr(chair, "LEASE", 0)  # its agent hasn't been back

    second = await take(agent_game)  # back in the queue for another agent
    monkeypatch.setattr(chair, "LEASE", 300)
    agent_game.answer(second.id, '{"answer": "Barred shut."}')

    assert second.id == first.id
    assert (await run).output.answer == "Barred shut."


async def test_claude_is_summoned_for_a_job_and_resumes_for_its_follow_up(
    agent_game, summoned
):
    async def answers(job_id: int) -> str:
        job = await agent_game.next_job(job_id=job_id)
        assert job is not None
        agent_game.answer(job.id, Answer(answer=f"Reply {job.id}.").model_dump_json())
        return "Done."

    runs = summoned(answers)
    agent = llm.text_agent(Answer, role="game master")
    plot = await agent.run("Write the plot.")
    fixed = await agent.run("Fix a clue.", message_history=plot.all_messages())
    other = await agent.run("Is the gate open?")

    assert [r.output.answer for r in (plot, fixed, other)] == [
        "Reply 1.",
        "Reply 2.",
        "Reply 3.",
    ]
    (_, first, resumed_first), (_, second, resumed), (_, third, _) = runs
    assert not resumed_first and resumed and second == first  # the same run's
    assert third != first  # a new job starts a new conversation


async def test_a_run_that_answered_finishes_on_its_own(agent_game, summoned):
    finished = asyncio.Event()

    async def answers_then_wraps_up(job_id: int) -> str:
        await agent_game.next_job(job_id=job_id)
        agent_game.answer(job_id, Answer(answer="Yes.").model_dump_json())
        await asyncio.sleep(0.05)  # Claude saves its conversation and stops
        finished.set()
        return "Done."

    summoned(answers_then_wraps_up)
    await llm.text_agent(Answer, role="game master").run("Is it dark?")

    await asyncio.wait_for(finished.wait(), 1)


async def test_a_run_that_stops_without_answering_is_summoned_again(
    agent_game, summoned
):
    async def gives_up(job_id: int) -> str:
        await agent_game.next_job(job_id=job_id)
        if len(runs) == 1:
            raise RuntimeError("Claude stopped with an error: overloaded")
        return "I could not decide."

    runs = summoned(gives_up)
    with pytest.raises(RuntimeError, match="answer job 1: I could not decide"):
        await llm.text_agent(Answer, role="game master").run("Is it dark?")

    assert len(runs) == chair.SUMMON_TRIES
    assert len({conversation for _, conversation, _ in runs}) == chair.SUMMON_TRIES


async def test_a_closed_game_summons_nobody_until_it_opens(agent_game, summoned):
    async def answers(job_id: int) -> str:
        await agent_game.next_job(job_id=job_id)
        agent_game.answer(job_id, Answer(answer="Yes.").model_dump_json())
        return "Done."

    runs = summoned(answers)
    agent_game.close(GAME)
    call = asyncio.create_task(
        llm.text_agent(Answer, role="game master").run("Is it dark?")
    )
    await asyncio.sleep(0.05)
    assert not runs
    assert await agent_game.next_job(GAME, wait=5) is None  # at once: closed

    agent_game.open(GAME)
    assert (await call).output.answer == "Yes."
    assert len(runs) == 1


async def test_a_run_stops_when_the_game_stops_waiting(agent_game, summoned):
    stopped = asyncio.Event()

    async def works_on(job_id: int) -> str:
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return ""

    runs = summoned(works_on)
    call = asyncio.create_task(
        llm.text_agent(Answer, role="game master").run("Write the scene.")
    )
    while not runs:
        await asyncio.sleep(0.01)
    call.cancel()

    await asyncio.wait_for(stopped.wait(), 1)


async def test_a_game_set_up_with_an_agent_game_master_uses_the_chair(
    gm_chair, monkeypatch
):
    saved = {}
    monkeypatch.setattr(persistence, "save_game", lambda g: saved.update({g.id: g}))
    monkeypatch.setattr(persistence, "load_game", saved.get)
    agent_run = game.create_new_game(players=0, ai_companions=2, game_master="agent")
    claude_run = game.create_new_game(players=1, game_master="claude")
    built_in = game.create_new_game(players=1)
    games = (agent_run, claude_run, built_in)

    restarted = chair.Chair("game master")  # the app started again
    for seat in (gm_chair, restarted):
        monkeypatch.setattr(chair, "GAME_MASTER", seat)
        for game_id in games:
            game.games.pop(game_id, None)
            game.load_game(game_id)
        assert [seat.runs(g) for g in games] == [True, True, False]
        assert seat.summoned == {claude_run}
    for game_id in games:
        game.games.pop(game_id)


async def test_a_scene_from_the_chair_rolls_dice_and_is_held_to_the_plot(
    table, gm_chair, no_rendering
):
    """A whole turn with an agent as the game master: it rolls its own dice and
    rewrites a scene that gave away a locked secret."""
    gm_chair.games.add(table.id)
    locked = next(
        n.name
        for n in table.world_graph.nodes.values()
        if n.type == "secret" and "bribe" in n.name.lower()
    )
    scene = GeneratedScene(
        scene_text="Joss shrugs and lets you in.",
        visual_description="A dock at night.",
        prompt=PromptType(type="action", prompt_text="What now?"),
    )
    with game_log.for_game(table.id):
        turn = asyncio.create_task(
            game.advance_scene(table.id, "Mira asks Joss for help.")
        )

    job = await take(gm_chair)
    assert "Mira asks Joss for help." in job.request
    assert "reaction_roll" in job.brief()
    rolled = await gm_chair.use_tool(job.id, "reaction_roll", {"character": "Joss"})
    with pytest.raises(ValueError, match="difficulty"):
        await gm_chair.use_tool(job.id, "hidden_check", {"what": "x", "difficulty": 3})
    leak = scene.model_copy(update={"secrets_revealed": [locked]})
    gm_chair.answer(job.id, leak.model_dump_json())

    rewrite = await take(gm_chair)
    assert rewrite.continues == job.id and locked in rewrite.request
    gm_chair.answer(rewrite.id, scene.model_dump_json())
    played = await turn

    assert played is not None and played.text == scene.scene_text
    assert played.gm_rolls == [rolled]
    assert played.graph_log and played.graph_log.retried_for
