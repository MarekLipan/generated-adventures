"""The game master's chair: while an agent sits in it, the game master's jobs go
to the agent, and the game checks its answers as it checks the model's. The
`gm_chair`, `table` and `no_rendering` fixtures are in tests/conftest.py."""

import asyncio

import pytest
from pydantic import BaseModel

from generated_adventures.core import chair, game, llm
from generated_adventures.core.models import GeneratedScene, PromptType


class Answer(BaseModel):
    answer: str


async def sit_down(seat: chair.Chair) -> None:
    assert await seat.next_job(wait=0) is None  # no work yet, but seated now


async def take(seat: chair.Chair) -> chair.Job:
    job = await seat.next_job(wait=1)
    assert job is not None
    return job


async def test_an_empty_chair_leaves_the_job_to_the_model(gm_chair, fake_llm):
    from pydantic_ai.messages import ModelResponse, TextPart

    fake_llm(lambda: ModelResponse(parts=[TextPart('{"answer": "from the model"}')]))

    result = await llm.text_agent(Answer, role="game master").run("Is it dark?")

    assert result.output.answer == "from the model"


async def test_the_agent_gets_the_prompt_and_its_answer_is_checked(gm_chair):
    await sit_down(gm_chair)
    run = asyncio.create_task(
        llm.text_agent(Answer, role="game master").run("Is the lighthouse dark?")
    )
    job = await take(gm_chair)

    assert "Is the lighthouse dark?" in job.brief()
    assert '"answer"' in job.brief()  # the schema to answer with
    with pytest.raises(ValueError, match="answer: Field required"):
        gm_chair.answer(job.id, '{"reply": "Yes."}')
    gm_chair.answer(job.id, '{"answer": "Dark as pitch."}')

    assert (await run).output.answer == "Dark as pitch."


async def test_a_players_job_never_reaches_the_chair(gm_chair):
    await sit_down(gm_chair)
    with pytest.raises(RuntimeError, match="called the real text model"):
        llm.text_agent(Answer, role="player")


async def test_a_follow_up_shows_only_what_is_new(gm_chair):
    await sit_down(gm_chair)
    agent = llm.text_agent(Answer, role="game master")
    first = asyncio.create_task(agent.run("Write the plot."))
    job = await take(gm_chair)
    gm_chair.answer(job.id, '{"answer": "A plot."}')
    done = await first

    again = asyncio.create_task(
        agent.run("Fix these problems: a clue.", message_history=done.all_messages())
    )
    follow_up = await take(gm_chair)
    gm_chair.answer(follow_up.id, '{"answer": "A fixed plot."}')

    assert follow_up.continues == job.id
    assert follow_up.request == "Fix these problems: a clue."
    assert (await again).output.answer == "A fixed plot."


async def test_an_agent_that_leaves_fails_its_job_and_the_model_takes_over(
    gm_chair, monkeypatch
):
    monkeypatch.setattr(chair, "CHECK_EVERY", 0.01)
    await sit_down(gm_chair)
    run = asyncio.create_task(
        llm.call_with_retries(llm.text_agent(Answer, role="game master").run, "Hi?")
    )
    await take(gm_chair)
    monkeypatch.setattr(chair, "LEASE", 0)  # it hasn't been back for too long

    with pytest.raises(chair.ChairEmptied, match="left before finishing job 1"):
        await run
    assert not gm_chair.occupied()


async def test_a_scene_from_the_chair_rolls_dice_and_is_held_to_the_plot(
    table, gm_chair, no_rendering
):
    """A whole turn with an agent as the game master: it rolls its own dice and
    rewrites a scene that gave away a locked secret."""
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
    await sit_down(gm_chair)
    turn = asyncio.create_task(game.advance_scene(table.id, "Mira asks Joss for help."))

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
