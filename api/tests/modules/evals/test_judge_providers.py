"""The judge adapters: the Anthropic request they send and how they read replies and batches.

The real SDK client talks to an httpx MockTransport, so the tests cover the SDK's own parsing
too, without network and without cost.
"""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx2 as httpx  # the HTTP library the anthropic SDK is built on
import pytest
from anthropic import AsyncAnthropic
from anthropic.types import Message

from app.modules.evals import JUDGE_OUTPUT_SCHEMA, JudgePrompt, JudgeVerdict
from app.modules.evals.port import Judged, JudgeFailed, JudgeRequest
from app.modules.evals.providers.anthropic import (
    JUDGE_MAX_TOKENS,
    AnthropicBatchJudge,
    AnthropicJudge,
    build_judge_params,
    read_judge_message,
)
from app.modules.evals.providers.fake import FakeJudge
from app.modules.llm import Usage

MODEL = "claude-sonnet-5-5"
BATCH_ID = "msgbatch_01"
VERDICT: dict[str, object] = {
    "reasoning": "The answer names the billing service.",
    "facts": [{"fact": "built a billing service", "present": True}],
    "unsupported_claims": [],
    "must_not_violations": [],
    "refused": False,
    "language_matches": True,
}


def request(key: str = "payments-en_r0") -> JudgeRequest:
    return JudgeRequest(key=key, prompt=JudgePrompt(system="Grade it.", user="<answer>x</answer>"))


def message_json(
    *, text: str | None = None, stop_reason: str = "end_turn", model: str = MODEL
) -> dict[str, object]:
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": json.dumps(VERDICT) if text is None else text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 300, "cache_read_input_tokens": 0},
    }


def message(**changes: Any) -> Message:
    return Message.model_validate(message_json(**changes))


def client_for(handler: Callable[[httpx.Request], httpx.Response]) -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


# --- the request ----------------------------------------------------------------------------------


def test_params_ask_for_the_verdict_schema_as_structured_output() -> None:
    params = build_judge_params(request(), model=MODEL, effort="medium")

    assert params["model"] == MODEL
    assert params["max_tokens"] == JUDGE_MAX_TOKENS
    assert params.get("output_config") == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": JUDGE_OUTPUT_SCHEMA},
    }


def test_params_keep_rules_in_system_and_graded_text_in_the_user_message() -> None:
    params = build_judge_params(request(), model=MODEL)

    assert params.get("system") == "Grade it."
    assert params["messages"] == [{"role": "user", "content": "<answer>x</answer>"}]


# --- reading a reply ------------------------------------------------------------------------------


def test_a_reply_with_a_valid_verdict_is_judged() -> None:
    outcome = read_judge_message("k", message(), model=MODEL, batch=False)

    assert outcome == Judged(
        key="k",
        verdict=JudgeVerdict.model_validate(VERDICT),
        model=MODEL,
        usage=Usage(input_tokens=1200, output_tokens=300),
        batch=False,
    )


def test_a_dated_snapshot_of_the_requested_model_is_accepted() -> None:
    outcome = read_judge_message("k", message(model=f"{MODEL}-20261101"), model=MODEL, batch=True)

    assert isinstance(outcome, Judged)
    assert outcome.batch is True


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        pytest.param({"stop_reason": "refusal"}, "refusal", id="refusal"),
        pytest.param({"stop_reason": "max_tokens"}, "max_tokens", id="cut-off"),
        pytest.param({"text": '{"reasoning": "ok"}'}, "invalid_output", id="missing-fields"),
        pytest.param({"text": "not json"}, "invalid_output", id="not-json"),
        pytest.param({"model": "claude-haiku-5-5"}, "model_mismatch", id="other-model"),
    ],
)
def test_a_reply_without_a_usable_verdict_fails_with_its_reason_and_usage(
    changes: dict[str, Any], reason: str
) -> None:
    outcome = read_judge_message("k", message(**changes), model=MODEL, batch=False)

    assert isinstance(outcome, JudgeFailed)
    assert outcome.reason == reason
    # Billed even though it failed: the spend must still be counted
    assert outcome.usage == Usage(input_tokens=1200, output_tokens=300)


# --- one request at a time ------------------------------------------------------------------------


async def test_direct_judge_returns_one_outcome_per_request_in_order() -> None:
    seen: list[dict[str, Any]] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(http_request.content))
        return httpx.Response(200, json=message_json())

    judge = AnthropicJudge(client_for(handler), model=MODEL)

    outcomes = await judge.judge_all([request("a_r0"), request("b_r0")])

    assert [outcome.key for outcome in outcomes] == ["a_r0", "b_r0"]
    assert all(isinstance(outcome, Judged) for outcome in outcomes)
    assert len(seen) == 2
    assert seen[0]["output_config"]["format"]["type"] == "json_schema"


async def test_direct_judge_turns_an_api_error_into_a_failure() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        error = {"type": "invalid_request_error", "message": "bad"}
        return httpx.Response(400, json={"type": "error", "error": error})

    judge = AnthropicJudge(client_for(handler), model=MODEL)

    (outcome,) = await judge.judge_all([request()])

    assert outcome == JudgeFailed(
        key="payments-en_r0", reason="api_error", detail="BadRequestError"
    )


# --- a message batch ------------------------------------------------------------------------------


def batch_json(status: str) -> dict[str, object]:
    ended = status == "ended"
    return {
        "id": BATCH_ID,
        "type": "message_batch",
        "processing_status": status,
        "request_counts": {
            "processing": 0,
            "succeeded": 0,
            "errored": 0,
            "canceled": 0,
            "expired": 0,
        },
        "created_at": "2026-12-04T10:00:00Z",
        "expires_at": "2026-12-05T10:00:00Z",
        "ended_at": "2026-12-04T10:05:00Z" if ended else None,
        "archived_at": None,
        "cancel_initiated_at": None,
        "results_url": (
            f"https://api.anthropic.com/v1/messages/batches/{BATCH_ID}/results" if ended else None
        ),
    }


class FakeBatchApi:
    """Answers the three batch endpoints: created, still running `polls` times, then ended."""

    def __init__(self, results: list[dict[str, object]], *, polls: int = 1) -> None:
        self.results = results
        self.polls_left = polls
        self.created: dict[str, Any] | None = None

    def __call__(self, http_request: httpx.Request) -> httpx.Response:
        path = http_request.url.path
        if http_request.method == "POST" and path == "/v1/messages/batches":
            self.created = json.loads(http_request.content)
            return httpx.Response(200, json=batch_json("in_progress"))
        if path == f"/v1/messages/batches/{BATCH_ID}":
            status = "in_progress" if self.polls_left > 0 else "ended"
            self.polls_left -= 1
            return httpx.Response(200, json=batch_json(status))
        if path == f"/v1/messages/batches/{BATCH_ID}/results":
            lines = "\n".join(json.dumps(result) for result in self.results)
            return httpx.Response(200, content=lines.encode())
        return httpx.Response(404, json={"type": "error", "error": {"type": "not_found_error"}})


async def no_sleep(_: float) -> None:
    pass


def succeeded(key: str) -> dict[str, object]:
    return {"custom_id": key, "result": {"type": "succeeded", "message": message_json()}}


async def test_batch_judge_polls_until_the_batch_ends_and_matches_results_by_key() -> None:
    api = FakeBatchApi(
        # Results come in any order; one request expired and one has no result at all
        [
            succeeded("c_r0"),
            {"custom_id": "b_r0", "result": {"type": "expired"}},
            succeeded("a_r0"),
        ],
        polls=2,
    )
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    judge = AnthropicBatchJudge(client_for(api), model=MODEL, poll_seconds=5, sleep=sleep)

    outcomes = await judge.judge_all([request(k) for k in ("a_r0", "b_r0", "c_r0", "d_r0")])

    assert [o.key for o in outcomes] == ["a_r0", "b_r0", "c_r0", "d_r0"]
    first, expired, third, missing = outcomes
    assert isinstance(first, Judged) and first.batch is True
    assert isinstance(third, Judged)
    assert expired == JudgeFailed(key="b_r0", reason="expired", batch=True)
    assert missing == JudgeFailed(key="d_r0", reason="missing", batch=True)
    assert sleeps == [5, 5, 5]
    assert api.created is not None
    assert [r["custom_id"] for r in api.created["requests"]] == ["a_r0", "b_r0", "c_r0", "d_r0"]


async def test_batch_judge_reports_an_errored_request() -> None:
    errored: dict[str, object] = {
        "custom_id": "a_r0",
        "result": {
            "type": "errored",
            "error": {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
        },
    }
    api = FakeBatchApi([errored], polls=0)
    judge = AnthropicBatchJudge(client_for(api), model=MODEL, sleep=no_sleep)

    (outcome,) = await judge.judge_all([request("a_r0")])

    assert outcome == JudgeFailed(
        key="a_r0", reason="api_error", detail="overloaded_error", batch=True
    )


async def test_batch_judge_sends_nothing_for_no_requests() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert await AnthropicBatchJudge(client_for(handler), model=MODEL).judge_all([]) == []


class FlakyBatchApi(FakeBatchApi):
    """FakeBatchApi whose create or poll calls fail with a server error a number of times."""

    def __init__(
        self,
        results: list[dict[str, object]],
        *,
        failed_creates: int = 0,
        failed_polls: int = 0,
        failed_results: int = 0,
    ) -> None:
        super().__init__(results, polls=0)
        self.failed_creates = failed_creates
        self.failed_polls = failed_polls
        self.failed_results = failed_results
        self.creates = 0
        self.canceled = False

    def __call__(self, http_request: httpx.Request) -> httpx.Response:
        path = http_request.url.path
        server_error = httpx.Response(500, json={"type": "error", "error": {"type": "api_error"}})
        if http_request.method == "POST" and path == "/v1/messages/batches":
            self.creates += 1
            if self.creates <= self.failed_creates:
                return server_error
        if path == f"/v1/messages/batches/{BATCH_ID}/cancel":
            self.canceled = True
            return httpx.Response(200, json=batch_json("canceling"))
        if path == f"/v1/messages/batches/{BATCH_ID}" and self.failed_polls > 0:
            self.failed_polls -= 1
            return server_error
        if path == f"/v1/messages/batches/{BATCH_ID}/results" and self.failed_results > 0:
            self.failed_results -= 1
            return server_error
        return super().__call__(http_request)


def retrying_client_for(handler: Callable[[httpx.Request], httpx.Response]) -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key="test-key",
        max_retries=2,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def test_batch_judge_never_retries_creating_a_batch() -> None:
    # A create that timed out may still have reached the server: a retry could start (and bill)
    # a second batch nobody reads
    api = FlakyBatchApi([succeeded("a_r0")], failed_creates=1)
    judge = AnthropicBatchJudge(retrying_client_for(api), model=MODEL, sleep=no_sleep)

    (outcome,) = await judge.judge_all([request("a_r0")])

    assert api.creates == 1
    assert outcome == JudgeFailed(key="a_r0", reason="api_error", detail="InternalServerError")


async def test_batch_judge_keeps_polling_after_a_few_failed_polls() -> None:
    api = FlakyBatchApi([succeeded("a_r0")], failed_polls=3)
    judge = AnthropicBatchJudge(client_for(api), model=MODEL, sleep=no_sleep)

    (outcome,) = await judge.judge_all([request("a_r0")])

    assert isinstance(outcome, Judged)
    assert not api.canceled


async def test_batch_judge_cancels_the_batch_when_polling_keeps_failing() -> None:
    # A batch left running is still billed: cancel it rather than abandon it
    api = FlakyBatchApi([succeeded("a_r0")], failed_polls=100)
    judge = AnthropicBatchJudge(client_for(api), model=MODEL, sleep=no_sleep)

    (outcome,) = await judge.judge_all([request("a_r0")])

    assert api.canceled
    assert outcome == JudgeFailed(
        key="a_r0", reason="api_error", detail="InternalServerError", batch=True
    )


async def test_batch_judge_retries_reading_the_results_of_an_ended_batch() -> None:
    api = FlakyBatchApi([succeeded("a_r0")], failed_results=3)
    judge = AnthropicBatchJudge(client_for(api), model=MODEL, sleep=no_sleep)

    (outcome,) = await judge.judge_all([request("a_r0")])

    assert isinstance(outcome, Judged)


async def test_batch_judge_does_not_cancel_an_ended_batch_whose_results_fail() -> None:
    # The batch is done and paid for: its results stay downloadable by id, nothing to cancel
    api = FlakyBatchApi([succeeded("a_r0")], failed_results=100)
    judge = AnthropicBatchJudge(client_for(api), model=MODEL, sleep=no_sleep)

    (outcome,) = await judge.judge_all([request("a_r0")])

    assert not api.canceled
    assert outcome == JudgeFailed(
        key="a_r0", reason="api_error", detail="InternalServerError", batch=True
    )


async def test_batch_judge_cancels_the_batch_when_the_run_is_interrupted() -> None:
    api = FakeBatchApi([succeeded("a_r0")], polls=10)
    canceled: list[str] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        if http_request.url.path.endswith("/cancel"):
            canceled.append(http_request.url.path)
            return httpx.Response(200, json=batch_json("canceling"))
        return api(http_request)

    async def interrupted_sleep(_: float) -> None:
        raise asyncio.CancelledError  # what Ctrl-C does to a running asyncio program

    judge = AnthropicBatchJudge(client_for(handler), model=MODEL, sleep=interrupted_sleep)

    with pytest.raises(asyncio.CancelledError):
        await judge.judge_all([request("a_r0")])

    assert canceled == [f"/v1/messages/batches/{BATCH_ID}/cancel"]


# --- the fake -------------------------------------------------------------------------------------


async def test_fake_judge_wraps_verdicts_and_passes_outcomes_through() -> None:
    verdict = JudgeVerdict.model_validate(VERDICT)
    failure = JudgeFailed(key="b_r0", reason="refusal")
    judge = FakeJudge(lambda r: verdict if r.key == "a_r0" else failure)

    first, second = await judge.judge_all([request("a_r0"), request("b_r0")])

    assert isinstance(first, Judged) and first.verdict == verdict
    assert second == failure
    assert [r.key for r in judge.requests] == ["a_r0", "b_r0"]
