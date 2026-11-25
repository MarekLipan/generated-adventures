"""Text calls: the output cap, retries, and a failed turn that leaves the game as it was.

A runaway Gemini reply (one phrase repeated until the token limit) used to take two
model calls of about two minutes each, then raise, and left the player's action
recorded without its scene.
"""

import pytest
from eval_fixture import build_fixture
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, TextPart

from generated_adventures.core import game, llm, persistence
from generated_adventures.core.generation import scenes
from generated_adventures.core.generation.gm import GMAnswer
from generated_adventures.core.knowledge.actions import ActionReading
from generated_adventures.core.models import GeneratedScene, PromptType


def _flaky(failures: list[Exception], result="done"):
    """An async callable that raises the given errors in turn, then returns."""
    calls = []

    async def call(*args, **kwargs):
        calls.append(args)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return result

    return call, calls


async def test_an_unusable_reply_is_asked_again_from_scratch():
    call, calls = _flaky([UnexpectedModelBehavior("cut off")] * 2)
    assert await llm.call_with_retries(call, "prompt") == "done"
    assert calls == [("prompt",)] * 3  # the same request, not a correction


async def test_unusable_replies_give_up_with_a_clear_error():
    call, calls = _flaky([UnexpectedModelBehavior("cut off")] * llm.MAX_ATTEMPTS)
    with pytest.raises(llm.GenerationError, match="no usable reply 3 times"):
        await llm.call_with_retries(call, "prompt")
    assert len(calls) == llm.MAX_ATTEMPTS


async def test_a_hung_request_is_cut_off_and_asked_again(monkeypatch):
    import asyncio

    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.profiles import ModelProfile

    monkeypatch.setattr(llm, "REQUEST_TIMEOUT", 0.05)
    calls = []

    async def hangs_once(messages, info):
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(10)
        return ModelResponse(parts=[TextPart('{"answer": "done"}')])

    model = FunctionModel(
        hangs_once, profile=ModelProfile(supports_json_schema_output=True)
    )
    monkeypatch.setattr(llm, "get_text_model", lambda: model)
    agent = llm.text_agent(GMAnswer, role="game master")

    result = await llm.call_with_retries(agent.run, "Is the bridge safe?")

    assert result.output.answer == "done"
    assert len(calls) == 2


async def test_a_busy_api_is_retried_but_a_bad_request_is_not(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_DELAY", 0)
    busy = ModelHTTPError(429, "gemini-test", {"message": "slow down"})
    call, calls = _flaky([busy, busy])
    assert await llm.call_with_retries(call) == "done"
    assert len(calls) == 3

    bad = ModelHTTPError(400, "gemini-test", {"message": "bad"})
    call, calls = _flaky([bad])
    with pytest.raises(ModelHTTPError):
        await llm.call_with_retries(call)
    assert len(calls) == 1


async def test_an_api_that_stays_busy_says_so_and_counts_every_try(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_DELAY", 0)
    monkeypatch.setattr(llm.settings, "LLM_MODEL", "gemini-test")
    overloaded: Exception = ModelHTTPError(503, "gemini-test", {"message": "busy"})
    hung: Exception = UnexpectedModelBehavior("nothing usable")
    # Like the outage of 2026-11-24: five 503s, and one try with nothing usable.
    call, calls = _flaky([overloaded] * 3 + [hung] + [overloaded] * 2)
    with pytest.raises(llm.ModelUnavailableError) as raised:
        await llm.call_with_retries(call)
    assert len(calls) == 6
    assert str(raised.value).startswith(
        "gemini-test is overloaded (HTTP 503): gave up after 6 tries over"
    )


def test_the_error_panel_tells_a_busy_api_from_bad_replies_and_bugs():
    from generated_adventures.webapp.services import game_flow

    busy = game_flow.failure_hint(llm.ModelUnavailableError("overloaded"))
    unusable = game_flow.failure_hint(llm.GenerationError("no usable reply"))
    assert busy is not None and "wait a few minutes" in busy
    assert unusable is not None and "replies the game can't use" in unusable
    assert game_flow.failure_hint(KeyError("value")) is None


async def test_agent_caps_the_reply_and_does_not_send_it_back(monkeypatch):
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.profiles import ModelProfile

    seen = []

    def broken(messages, info):
        seen.append(info.model_settings)
        return ModelResponse(parts=[TextPart('{"scene_text": "and hope, and hope')])

    model = FunctionModel(
        broken, profile=ModelProfile(supports_json_schema_output=True)
    )
    monkeypatch.setattr(llm, "get_text_model", lambda: model)

    with pytest.raises(UnexpectedModelBehavior):
        await llm.text_agent(GeneratedScene, role="game master").run(
            "Next scene, please."
        )
    assert len(seen) == 1  # no correction round with the broken reply
    assert seen[0]["max_tokens"] == llm.MAX_OUTPUT_TOKENS


@pytest.fixture
def fixture_game(monkeypatch):
    """The evaluation save, in memory, with saving and the action reader switched off."""
    scenario, saved = build_fixture()
    monkeypatch.setitem(game.games, saved.id, saved)
    monkeypatch.setattr(game, "get_scenario_from_game", lambda game_id: scenario)
    monkeypatch.setattr(persistence, "save_game", lambda g: None)

    async def read(action, catalog):
        return ActionReading()

    monkeypatch.setattr(game, "read_action", read)
    return saved


async def test_a_failed_turn_leaves_the_game_unchanged(fixture_game, monkeypatch):
    async def fails(**kwargs):
        raise llm.GenerationError("unusable reply 3 times in a row")

    monkeypatch.setattr(scenes, "generate_next_scene", fails)
    before = fixture_game.model_dump()

    with pytest.raises(llm.GenerationError):
        await game.advance_scene(fixture_game.id, "We ask Joss about the lantern.")
    assert fixture_game.model_dump() == before


async def test_a_turn_records_its_action_with_its_scene(fixture_game, monkeypatch):
    seen = {}

    async def succeeds(**kwargs):
        seen.update(kwargs)
        scene = scenes._make_scene(
            7, "Joss lights the lantern.", PromptType(type="action", prompt_text="?")
        )
        return scene, kwargs["characters"], kwargs["existing_assets"], {}

    monkeypatch.setattr(scenes, "generate_next_scene", succeeds)
    action = "We ask Joss about the lantern."

    await game.advance_scene(fixture_game.id, action)

    assert fixture_game.player_actions[-1] == action
    assert len(fixture_game.player_actions) == len(fixture_game.scenes) - 1
    assert seen["conversation_history"][-1]["player_action"] == action


async def test_every_unusable_attempt_is_written_to_the_game_log(isolated_logs):
    call, _ = _flaky([UnexpectedModelBehavior("cut off")])
    await llm.call_with_retries(call)
    log = (isolated_logs / "no-game.log").read_text(encoding="utf-8")
    assert "Text model: no usable reply" in log
    assert "1 of 3" in log
