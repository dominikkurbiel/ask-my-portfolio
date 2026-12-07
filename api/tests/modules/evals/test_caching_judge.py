"""CachingJudge: a verdict already paid for is reused instead of asking the model again."""

from collections.abc import Sequence

from app.modules.evals import JudgePrompt, JudgeVerdict
from app.modules.evals.caching import CachingJudge, verdict_cache_key
from app.modules.evals.judge import FactVerdict
from app.modules.evals.port import Judged, JudgeFailed, JudgeOutcome, JudgeRequest
from app.modules.evals.providers.fake import FAKE_JUDGE_MODEL, FakeJudge
from app.modules.evals.providers.memory import InMemoryVerdictStore
from app.modules.llm import Usage

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
NO_USAGE = Usage(input_tokens=0, output_tokens=0)
USAGE = Usage(input_tokens=1200, output_tokens=300)
FRESH = JudgeVerdict(
    reasoning="Fresh from the model.",
    facts=(FactVerdict(fact="built a billing service", present=True),),
    unsupported_claims=(),
    must_not_violations=(),
    refused=False,
    language_matches=True,
)
STORED = JudgeVerdict(
    reasoning="Read from the cache.",
    facts=(FactVerdict(fact="built a billing service", present=False),),
    unsupported_claims=(),
    must_not_violations=(),
    refused=False,
    language_matches=True,
)


def prompt(user: str = "<answer>a</answer>", system: str = "Grade it.") -> JudgePrompt:
    return JudgePrompt(system=system, user=user)


def request(key: str, user: str | None = None) -> JudgeRequest:
    return JudgeRequest(key=key, prompt=prompt(user if user is not None else f"<answer>{key}"))


def cache_key(r: JudgeRequest) -> str:
    return verdict_cache_key(r.prompt, model=MODEL, effort=EFFORT)


def fresh(r: JudgeRequest) -> JudgeOutcome:
    return Judged(key=r.key, verdict=FRESH, model=MODEL, usage=USAGE, batch=True)


class ExplodingJudge:
    """Fails the test if the cache lets any request through."""

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        raise AssertionError(f"inner judge called with {[r.key for r in requests]}")


def caching(
    inner: FakeJudge | ExplodingJudge, store: InMemoryVerdictStore, *, reuse: bool = True
) -> CachingJudge:
    return CachingJudge(inner, store=store, model=MODEL, effort=EFFORT, reuse=reuse)


# --- the cache key --------------------------------------------------------------------------------


def test_cache_key_is_deterministic() -> None:
    assert verdict_cache_key(prompt(), model=MODEL, effort=EFFORT) == verdict_cache_key(
        prompt(), model=MODEL, effort=EFFORT
    )


def test_cache_key_is_a_sha256_hex_digest() -> None:
    key = verdict_cache_key(prompt(), model=MODEL, effort=EFFORT)

    assert len(key) == 64
    assert all(c in "0123456789abcdef" for c in key)


def test_cache_key_changes_with_the_model() -> None:
    assert verdict_cache_key(prompt(), model=MODEL, effort=EFFORT) != verdict_cache_key(
        prompt(), model="claude-opus-5-5", effort=EFFORT
    )


def test_cache_key_changes_with_the_effort() -> None:
    assert verdict_cache_key(prompt(), model=MODEL, effort="medium") != verdict_cache_key(
        prompt(), model=MODEL, effort="high"
    )


def test_cache_key_changes_with_the_system_prompt() -> None:
    assert verdict_cache_key(
        prompt(system="Grade it."), model=MODEL, effort=EFFORT
    ) != verdict_cache_key(prompt(system="Grade it strictly."), model=MODEL, effort=EFFORT)


def test_cache_key_changes_with_the_user_prompt() -> None:
    assert verdict_cache_key(
        prompt(user="<answer>a</answer>"), model=MODEL, effort=EFFORT
    ) != verdict_cache_key(prompt(user="<answer>b</answer>"), model=MODEL, effort=EFFORT)


def test_cache_key_does_not_depend_on_the_request_key() -> None:
    first = JudgeRequest(key="payments-en_r0", prompt=prompt())
    second = JudgeRequest(key="payments-en_r1", prompt=prompt())

    assert cache_key(first) == cache_key(second)


def test_cache_key_does_not_mix_system_and_user_boundaries() -> None:
    assert verdict_cache_key(
        prompt(system="ab", user="c"), model=MODEL, effort=EFFORT
    ) != verdict_cache_key(prompt(system="a", user="bc"), model=MODEL, effort=EFFORT)


# --- hits and misses ------------------------------------------------------------------------------


async def test_a_hit_returns_the_stored_verdict_marked_as_cached() -> None:
    store = InMemoryVerdictStore()
    hit = request("a_r0")
    await store.put(cache_key(hit), STORED)

    outcomes = await caching(ExplodingJudge(), store).judge_all([hit])

    assert outcomes == [
        Judged(key="a_r0", verdict=STORED, model=MODEL, usage=NO_USAGE, batch=False, cached=True)
    ]


async def test_a_hit_is_not_sent_to_the_inner_judge() -> None:
    store = InMemoryVerdictStore()
    hit, miss = request("a_r0"), request("b_r0")
    await store.put(cache_key(hit), STORED)
    inner = FakeJudge(fresh)

    await caching(inner, store).judge_all([hit, miss])

    assert [r.key for r in inner.requests] == ["b_r0"]


async def test_misses_go_to_the_inner_judge_in_one_call_in_request_order() -> None:
    calls: list[list[str]] = []

    class CountingJudge(FakeJudge):
        async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
            calls.append([r.key for r in requests])
            return await super().judge_all(requests)

    store = InMemoryVerdictStore()

    await CachingJudge(CountingJudge(fresh), store=store, model=MODEL, effort=EFFORT).judge_all(
        [request("c_r0"), request("a_r0"), request("b_r0")]
    )

    assert calls == [["c_r0", "a_r0", "b_r0"]]


async def test_inner_outcomes_pass_through_unchanged() -> None:
    inner = FakeJudge(fresh)

    outcomes = await caching(inner, InMemoryVerdictStore()).judge_all([request("a_r0")])

    assert outcomes == [
        Judged(key="a_r0", verdict=FRESH, model=MODEL, usage=USAGE, batch=True, cached=False)
    ]


async def test_inner_judge_is_not_called_when_every_request_hits() -> None:
    store = InMemoryVerdictStore()
    requests = [request("a_r0"), request("b_r0")]
    for r in requests:
        await store.put(cache_key(r), STORED)

    outcomes = await caching(ExplodingJudge(), store).judge_all(requests)

    assert [o.key for o in outcomes] == ["a_r0", "b_r0"]


async def test_an_empty_request_list_returns_nothing_without_calling_inner() -> None:
    outcomes = await caching(ExplodingJudge(), InMemoryVerdictStore()).judge_all([])

    assert outcomes == []


# --- what gets stored -----------------------------------------------------------------------------


async def test_a_fresh_verdict_is_stored_under_the_request_cache_key() -> None:
    store = InMemoryVerdictStore()
    miss = request("a_r0")

    await caching(FakeJudge(fresh), store).judge_all([miss])

    assert await store.get(cache_key(miss)) == FRESH


async def test_a_failure_is_not_stored() -> None:
    store = InMemoryVerdictStore()
    failing = request("a_r0")
    inner = FakeJudge(lambda r: JudgeFailed(key=r.key, reason="refusal", model=MODEL, usage=USAGE))

    await caching(inner, store).judge_all([failing])

    assert await store.get(cache_key(failing)) is None


async def test_a_failed_request_is_sent_again_on_the_next_call() -> None:
    store = InMemoryVerdictStore()
    inner = FakeJudge(lambda r: JudgeFailed(key=r.key, reason="api_error", detail="overloaded"))
    judge = caching(inner, store)

    await judge.judge_all([request("a_r0")])
    await judge.judge_all([request("a_r0")])

    assert [r.key for r in inner.requests] == ["a_r0", "a_r0"]


async def test_a_second_call_with_the_same_requests_is_served_from_the_store() -> None:
    store = InMemoryVerdictStore()
    requests = [request("a_r0"), request("b_r0")]
    await caching(FakeJudge(fresh), store).judge_all(requests)

    outcomes = await caching(ExplodingJudge(), store).judge_all(requests)

    assert outcomes == [
        Judged(key=r.key, verdict=FRESH, model=MODEL, usage=NO_USAGE, batch=False, cached=True)
        for r in requests
    ]


# --- order and duplicates -------------------------------------------------------------------------


async def test_output_order_follows_input_order_when_hits_and_misses_interleave() -> None:
    store = InMemoryVerdictStore()
    requests = [request("a_r0"), request("b_r0"), request("c_r0"), request("d_r0")]
    for r in (requests[1], requests[3]):
        await store.put(cache_key(r), STORED)

    outcomes = await caching(FakeJudge(fresh), store).judge_all(requests)

    assert [(o.key, isinstance(o, Judged) and o.cached) for o in outcomes] == [
        ("a_r0", False),
        ("b_r0", True),
        ("c_r0", False),
        ("d_r0", True),
    ]


async def test_identical_prompts_in_one_call_are_sent_to_inner_once() -> None:
    inner = FakeJudge(fresh)
    same = "<answer>same</answer>"

    await caching(inner, InMemoryVerdictStore()).judge_all(
        [request("a_r0", same), request("a_r1", same)]
    )

    assert [r.key for r in inner.requests] == ["a_r0"]


async def test_a_duplicate_prompt_reuses_the_first_verdict_as_a_cached_one() -> None:
    same = "<answer>same</answer>"

    outcomes = await caching(FakeJudge(fresh), InMemoryVerdictStore()).judge_all(
        [request("a_r0", same), request("a_r1", same)]
    )

    assert outcomes == [
        Judged(key="a_r0", verdict=FRESH, model=MODEL, usage=USAGE, batch=True, cached=False),
        Judged(key="a_r1", verdict=FRESH, model=MODEL, usage=NO_USAGE, batch=False, cached=True),
    ]


async def test_a_duplicate_of_a_failed_prompt_fails_with_its_own_key() -> None:
    same = "<answer>same</answer>"
    inner = FakeJudge(lambda r: JudgeFailed(key=r.key, reason="refusal", model=MODEL, usage=USAGE))

    outcomes = await caching(inner, InMemoryVerdictStore()).judge_all(
        [request("a_r0", same), request("a_r1", same)]
    )

    assert [(o.key, isinstance(o, JudgeFailed) and o.reason) for o in outcomes] == [
        ("a_r0", "refusal"),
        ("a_r1", "refusal"),
    ]
    assert [r.key for r in inner.requests] == ["a_r0"]


# --- reuse=False ----------------------------------------------------------------------------------


async def test_without_reuse_a_stored_verdict_is_ignored() -> None:
    store = InMemoryVerdictStore()
    r = request("a_r0")
    await store.put(cache_key(r), STORED)
    inner = FakeJudge(fresh)

    outcomes = await caching(inner, store, reuse=False).judge_all([r])

    assert [q.key for q in inner.requests] == ["a_r0"]
    assert isinstance(outcomes[0], Judged)
    assert outcomes[0].verdict == FRESH


async def test_without_reuse_fresh_verdicts_are_still_stored() -> None:
    store = InMemoryVerdictStore()
    r = request("a_r0")
    await store.put(cache_key(r), STORED)

    await caching(FakeJudge(fresh), store, reuse=False).judge_all([r])

    assert await store.get(cache_key(r)) == FRESH


# --- the Judged type ------------------------------------------------------------------------------


def test_judged_is_not_cached_by_default() -> None:
    judged = Judged(key="k", verdict=FRESH, model=FAKE_JUDGE_MODEL, usage=NO_USAGE, batch=False)

    assert judged.cached is False
