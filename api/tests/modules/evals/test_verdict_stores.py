"""The verdict stores behind CachingJudge: in memory for tests, a JSONL file for real runs."""

import json
import logging
from pathlib import Path

import pytest

from app.modules.evals import JudgeVerdict
from app.modules.evals.judge import FactVerdict
from app.modules.evals.port import VerdictStore
from app.modules.evals.providers.jsonl import JsonlVerdictStore
from app.modules.evals.providers.memory import InMemoryVerdictStore


def verdict(reasoning: str = "Names the billing service.", fact: str = "billing") -> JudgeVerdict:
    return JudgeVerdict(
        reasoning=reasoning,
        facts=(FactVerdict(fact=fact, present=True),),
        unsupported_claims=(),
        must_not_violations=(),
        refused=False,
        language_matches=True,
    )


def line(key: str, value: JudgeVerdict) -> str:
    return json.dumps({"key": key, "verdict": value.model_dump(mode="json")})


def test_both_stores_satisfy_the_port(tmp_path: Path) -> None:
    stores: list[VerdictStore] = [InMemoryVerdictStore(), JsonlVerdictStore(tmp_path / "v.jsonl")]

    assert len(stores) == 2


# --- in memory ------------------------------------------------------------------------------------


async def test_memory_store_returns_none_for_a_missing_key() -> None:
    assert await InMemoryVerdictStore().get("missing") is None


async def test_memory_store_returns_a_put_verdict() -> None:
    store = InMemoryVerdictStore()

    await store.put("k", verdict())

    assert await store.get("k") == verdict()


async def test_memory_store_put_again_replaces_the_verdict() -> None:
    store = InMemoryVerdictStore()
    await store.put("k", verdict("first"))

    await store.put("k", verdict("second"))

    assert await store.get("k") == verdict("second")


# --- JSONL file -----------------------------------------------------------------------------------


async def test_jsonl_store_with_a_missing_file_is_empty(tmp_path: Path) -> None:
    store = JsonlVerdictStore(tmp_path / "no" / "such" / "dir" / "verdicts.jsonl")

    assert await store.get("k") is None


def test_jsonl_store_constructor_creates_nothing(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "verdicts.jsonl"

    JsonlVerdictStore(path)

    assert not path.parent.exists()


async def test_jsonl_store_put_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "nested" / "verdicts.jsonl"

    await JsonlVerdictStore(path).put("k", verdict())

    assert path.is_file()


async def test_jsonl_store_put_appends_one_json_line(tmp_path: Path) -> None:
    path = tmp_path / "verdicts.jsonl"
    store = JsonlVerdictStore(path)

    await store.put("a", verdict("first"))
    await store.put("b", verdict("second"))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(text)["key"] for text in lines] == ["a", "b"]
    assert JudgeVerdict.model_validate(json.loads(lines[1])["verdict"]) == verdict("second")


async def test_jsonl_store_returns_a_put_verdict(tmp_path: Path) -> None:
    store = JsonlVerdictStore(tmp_path / "verdicts.jsonl")

    await store.put("k", verdict())

    assert await store.get("k") == verdict()


async def test_jsonl_store_verdicts_survive_a_new_store_on_the_same_path(tmp_path: Path) -> None:
    path = tmp_path / "verdicts.jsonl"
    await JsonlVerdictStore(path).put("k", verdict())

    loaded = await JsonlVerdictStore(path).get("k")

    assert loaded == verdict()


async def test_jsonl_store_keeps_the_last_verdict_put_under_a_key(tmp_path: Path) -> None:
    path = tmp_path / "verdicts.jsonl"
    first = JsonlVerdictStore(path)
    await first.put("k", verdict("first"))
    await first.put("k", verdict("second"))

    loaded = await JsonlVerdictStore(path).get("k")

    assert loaded == verdict("second")


@pytest.mark.parametrize(
    "bad_line",
    [
        pytest.param("not json at all", id="not-json"),
        pytest.param('["a", "list"]', id="not-an-object"),
        pytest.param(json.dumps({"verdict": verdict().model_dump(mode="json")}), id="no-key"),
        pytest.param(json.dumps({"key": "bad"}), id="no-verdict"),
        pytest.param(
            json.dumps({"key": "bad", "verdict": {"reasoning": "old schema", "facts": []}}),
            id="invalid-verdict",
        ),
    ],
)
async def test_jsonl_store_skips_a_bad_line_and_loads_the_rest(
    tmp_path: Path, bad_line: str
) -> None:
    path = tmp_path / "verdicts.jsonl"
    path.write_text(
        "\n".join([line("a", verdict("first")), bad_line, line("b", verdict("second"))]) + "\n",
        encoding="utf-8",
    )
    store = JsonlVerdictStore(path)

    loaded = [await store.get("a"), await store.get("b")]

    assert loaded == [verdict("first"), verdict("second")]


async def test_jsonl_store_warns_about_a_bad_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "verdicts.jsonl"
    path.write_text("not json\n" + line("a", verdict()) + "\n", encoding="utf-8")
    caplog.set_level(logging.WARNING)

    await JsonlVerdictStore(path).get("a")

    assert any(record.levelno == logging.WARNING for record in caplog.records)


async def test_jsonl_store_round_trips_polish_characters(tmp_path: Path) -> None:
    path = tmp_path / "verdicts.jsonl"
    polish = verdict("Odpowiedź zawiera fakt: zażółć gęślą jaźń.", fact="Łódź, Kraków")
    await JsonlVerdictStore(path).put("k", polish)

    loaded = await JsonlVerdictStore(path).get("k")

    assert loaded == polish
