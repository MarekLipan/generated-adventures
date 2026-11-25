"""The game master's chair: in a game whose game master is an agent, the game
master's jobs go to the agent, and the game checks its answers as it checks the
model's. The `gm_chair`, `table` and `no_rendering` fixtures are in
tests/conftest.py."""

import asyncio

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


async def test_a_game_set_up_with_an_agent_game_master_uses_the_chair(
    gm_chair, monkeypatch
):
    saved = {}
    monkeypatch.setattr(persistence, "save_game", lambda g: saved.update({g.id: g}))
    monkeypatch.setattr(persistence, "load_game", saved.get)
    agent_run = game.create_new_game(players=0, ai_companions=2, game_master="agent")
    built_in = game.create_new_game(players=1)
    assert gm_chair.runs(agent_run) and not gm_chair.runs(built_in)

    restarted = chair.Chair("game master")  # the app started again
    monkeypatch.setattr(chair, "GAME_MASTER", restarted)
    for game_id in (agent_run, built_in):
        game.games.pop(game_id)
        game.load_game(game_id)

    assert restarted.runs(agent_run) and not restarted.runs(built_in)
    for game_id in (agent_run, built_in):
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
