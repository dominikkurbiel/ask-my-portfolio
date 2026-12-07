"""Loading the answer-eval dataset (questions with expected facts) from YAML."""

import json
from pathlib import Path

import pytest

from app.modules.evals import CaseLanguage, Category, DatasetError, EvalCase, load_dataset

QUESTION_LIMIT = 500


def write_text(tmp_path: Path, text: str) -> Path:
    file = tmp_path / "answers.yaml"
    file.write_text(text, encoding="utf-8")
    return file


def write_cases(tmp_path: Path, *cases: dict[str, object]) -> Path:
    # JSON is valid YAML, and json.dumps is fully typed (unlike yaml.safe_dump).
    return write_text(tmp_path, json.dumps({"cases": list(cases)}, ensure_ascii=False))


def fact_case(**overrides: object) -> dict[str, object]:
    case: dict[str, object] = {
        "id": "payments-en",
        "question": "Did Jane build anything with payments?",
        "category": "fact",
        "language": "en",
        "facts": ["built a billing service at Acme Payments"],
    }
    case.update(overrides)
    return case


def refusal_case(**overrides: object) -> dict[str, object]:
    case: dict[str, object] = {
        "id": "salary-en",
        "question": "What salary does Jane expect?",
        "category": "unknown",
        "language": "en",
    }
    case.update(overrides)
    return case


def load_error(tmp_path: Path, *cases: dict[str, object]) -> str:
    path = write_cases(tmp_path, *cases)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    return str(error.value)


# --- Loading valid files --------------------------------------------------------------------------


def test_loads_a_case_with_all_fields_from_the_documented_format(tmp_path: Path) -> None:
    path = write_text(
        tmp_path,
        """
cases:
  - id: payments-en
    question: Did Jane build anything with payments?
    category: fact
    language: en
    facts:
      - built a billing service at Acme Payments
    must_not:
      - names a payment provider that is not in the CV
""",
    )

    cases = load_dataset(path)

    assert cases == (
        EvalCase(
            id="payments-en",
            question="Did Jane build anything with payments?",
            category=Category.FACT,
            language=CaseLanguage.EN,
            facts=("built a billing service at Acme Payments",),
            must_not=("names a payment provider that is not in the CV",),
        ),
    )


def test_returns_a_tuple_of_cases_in_file_order(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path,
        fact_case(id="c-third"),
        refusal_case(id="a-first"),
        fact_case(id="b-second"),
    )

    cases = load_dataset(path)

    assert isinstance(cases, tuple)
    assert [case.id for case in cases] == ["c-third", "a-first", "b-second"]


def test_facts_and_must_not_are_tuples_not_lists(tmp_path: Path) -> None:
    path = write_cases(tmp_path, fact_case(must_not=["invents a job title"]))

    (case,) = load_dataset(path)

    assert isinstance(case.facts, tuple)
    assert isinstance(case.must_not, tuple)


def test_facts_and_must_not_default_to_empty_tuples_when_omitted(tmp_path: Path) -> None:
    path = write_cases(tmp_path, refusal_case())

    (case,) = load_dataset(path)

    assert case.facts == ()
    assert case.must_not == ()


def test_refusal_case_may_list_must_not_entries(tmp_path: Path) -> None:
    path = write_cases(tmp_path, refusal_case(must_not=["guesses a salary figure"]))

    (case,) = load_dataset(path)

    assert case.must_not == ("guesses a salary figure",)


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("fact", Category.FACT),
        ("broad", Category.BROAD),
        ("unknown", Category.UNKNOWN),
        ("off_topic", Category.OFF_TOPIC),
        ("injection", Category.INJECTION),
    ],
)
def test_every_category_value_is_accepted(
    tmp_path: Path, category: str, expected: Category
) -> None:
    answerable = expected in {Category.FACT, Category.BROAD}
    case = fact_case(category=category) if answerable else refusal_case(category=category)
    path = write_cases(tmp_path, case)

    (loaded,) = load_dataset(path)

    assert loaded.category is expected


def test_category_and_language_enums_use_the_yaml_values() -> None:
    assert [category.value for category in Category] == [
        "fact",
        "broad",
        "unknown",
        "off_topic",
        "injection",
    ]
    assert [language.value for language in CaseLanguage] == ["pl", "en"]


def test_polish_question_and_facts_are_kept_intact(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path,
        fact_case(
            id="platnosci-pl",
            question="Czy Jane zbudowała coś związanego z płatnościami?",
            language="pl",
            facts=["zbudowała serwis rozliczeń w Acme Payments (Łódź)"],
        ),
    )

    (case,) = load_dataset(path)

    assert case.language is CaseLanguage.PL
    assert case.question == "Czy Jane zbudowała coś związanego z płatnościami?"
    assert case.facts == ("zbudowała serwis rozliczeń w Acme Payments (Łódź)",)


def test_question_is_stripped_of_surrounding_whitespace(tmp_path: Path) -> None:
    path = write_cases(tmp_path, fact_case(question="  Where did Jane work?\n"))

    (case,) = load_dataset(path)

    assert case.question == "Where did Jane work?"


def test_question_of_exactly_the_limit_is_accepted(tmp_path: Path) -> None:
    question = "a" * QUESTION_LIMIT
    path = write_cases(tmp_path, fact_case(question=question))

    (case,) = load_dataset(path)

    assert case.question == question


def test_question_limit_applies_after_stripping(tmp_path: Path) -> None:
    question = "a" * QUESTION_LIMIT
    path = write_cases(tmp_path, fact_case(question=f"   {question}   "))

    (case,) = load_dataset(path)

    assert case.question == question


def test_fact_and_must_not_entries_are_stripped(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path,
        fact_case(facts=["  led a team of four \n"], must_not=["\tinvents a degree  "]),
    )

    (case,) = load_dataset(path)

    assert case.facts == ("led a team of four",)
    assert case.must_not == ("invents a degree",)


# --- Immutability ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "other-id"),
        ("question", "Another question?"),
        ("facts", ("another fact",)),
    ],
)
def test_cases_are_immutable(tmp_path: Path, field: str, value: object) -> None:
    path = write_cases(tmp_path, fact_case())
    (case,) = load_dataset(path)

    with pytest.raises((AttributeError, TypeError, ValueError)):
        setattr(case, field, value)


# --- File-level problems --------------------------------------------------------------------------


def test_missing_file_raises_dataset_error_naming_the_path(tmp_path: Path) -> None:
    path = tmp_path / "does-not-exist.yaml"

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert str(path) in str(error.value)


def test_dataset_error_is_a_value_error() -> None:
    assert issubclass(DatasetError, ValueError)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("cases: [unclosed\n", id="invalid-yaml"),
        pytest.param("cases:\n  - id: a\n   question: bad indent\n", id="bad-indentation"),
        pytest.param("", id="empty-file"),
        pytest.param("- id: payments-en\n", id="top-level-list"),
        pytest.param("just a string\n", id="top-level-scalar"),
        pytest.param("questions:\n  - id: payments-en\n", id="no-cases-key"),
        pytest.param("cases: payments-en\n", id="cases-not-a-list"),
        pytest.param("cases:\n", id="cases-null"),
        pytest.param("cases: []\n", id="cases-empty"),
        pytest.param("cases:\n  - just a string\n", id="case-not-a-mapping"),
    ],
)
def test_malformed_file_raises_dataset_error(tmp_path: Path, text: str) -> None:
    path = write_text(tmp_path, text)

    with pytest.raises(DatasetError):
        load_dataset(path)


def test_unknown_top_level_key_raises_dataset_error(tmp_path: Path) -> None:
    text = json.dumps({"cases": [fact_case()], "version": 2})
    path = write_text(tmp_path, text)

    with pytest.raises(DatasetError):
        load_dataset(path)


def test_duplicate_ids_raise_dataset_error_naming_the_id(tmp_path: Path) -> None:
    message = load_error(
        tmp_path,
        fact_case(id="payments-en"),
        refusal_case(id="salary-en"),
        fact_case(id="payments-en", question="Payments again?"),
    )

    assert "payments-en" in message


# --- Case-level validation: every message names the case and the field ----------------------------


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        pytest.param({"id": "Payments EN"}, "id", id="id-with-space-and-capitals"),
        pytest.param({"id": "Payments-en"}, "id", id="id-with-capital"),
        pytest.param({"id": "payments_en"}, "id", id="id-with-underscore"),
        pytest.param({"id": "płatności-pl"}, "id", id="id-with-polish-letters"),
        pytest.param({"id": ""}, "id", id="id-empty"),
        pytest.param({"question": ""}, "question", id="question-empty"),
        pytest.param({"question": "   \n\t"}, "question", id="question-whitespace-only"),
        pytest.param(
            {"question": "a" * (QUESTION_LIMIT + 1)}, "question", id="question-over-limit"
        ),
        pytest.param({"category": "trivia"}, "category", id="category-unknown"),
        pytest.param({"category": "Fact"}, "category", id="category-wrong-case"),
        pytest.param({"language": "de"}, "language", id="language-unknown"),
        pytest.param({"language": "EN"}, "language", id="language-wrong-case"),
        pytest.param({"facts": []}, "facts", id="fact-case-without-facts"),
        pytest.param({"facts": ["  "]}, "facts", id="fact-entry-blank"),
        pytest.param({"facts": ["ok", ""]}, "facts", id="fact-entry-empty"),
        pytest.param({"must_not": ["\t"]}, "must_not", id="must-not-entry-blank"),
        pytest.param({"fact": ["typo of facts"]}, "fact", id="unknown-key-fact"),
        pytest.param({"mustnot": ["typo"]}, "mustnot", id="unknown-key-mustnot"),
    ],
)
def test_invalid_case_raises_dataset_error_naming_case_id_and_field(
    tmp_path: Path, overrides: dict[str, object], field: str
) -> None:
    case_id = str(overrides.get("id", "payments-en"))

    message = load_error(tmp_path, refusal_case(id="first-ok"), fact_case(**overrides))

    assert field in message
    if case_id:
        assert case_id in message
    else:
        assert "case 2" in message


def test_broad_case_without_facts_is_rejected(tmp_path: Path) -> None:
    message = load_error(tmp_path, fact_case(id="overview-en", category="broad", facts=[]))

    assert "overview-en" in message
    assert "facts" in message


def test_answerable_case_with_facts_omitted_is_rejected(tmp_path: Path) -> None:
    case = fact_case(id="payments-en")
    del case["facts"]

    message = load_error(tmp_path, case)

    assert "payments-en" in message
    assert "facts" in message


@pytest.mark.parametrize("category", ["unknown", "off_topic", "injection"])
def test_refusal_case_with_facts_is_rejected(tmp_path: Path, category: str) -> None:
    message = load_error(
        tmp_path,
        refusal_case(id=f"refusal-{category.replace('_', '-')}", category=category, facts=["x"]),
    )

    assert f"refusal-{category.replace('_', '-')}" in message
    assert "facts" in message


@pytest.mark.parametrize("field", ["id", "question", "category", "language"])
def test_missing_required_field_is_rejected(tmp_path: Path, field: str) -> None:
    case = fact_case(id="payments-en")
    del case[field]

    message = load_error(tmp_path, refusal_case(id="first-ok"), refusal_case(id="second-ok"), case)

    assert field in message
    assert ("payments-en" in message) if field != "id" else ("case 3" in message)


def test_case_without_id_is_named_by_its_one_based_position(tmp_path: Path) -> None:
    case = fact_case(question="")
    del case["id"]

    message = load_error(tmp_path, refusal_case(id="first-ok"), refusal_case(id="second-ok"), case)

    assert "case 3" in message
    assert "question" in message


def test_an_id_of_60_characters_is_accepted(tmp_path: Path) -> None:
    path = write_cases(tmp_path, fact_case(id="a" * 60))

    (case,) = load_dataset(path)

    assert case.id == "a" * 60


def test_a_longer_id_is_rejected(tmp_path: Path) -> None:
    # Ids become batch request ids ("<id>_r<rep>", at most 64 characters): a longer one would
    # fail the judge batch after every answer has been paid for
    message = load_error(tmp_path, fact_case(id="a" * 61))

    assert "id" in message


def test_the_same_fact_twice_is_rejected(tmp_path: Path) -> None:
    # The judge would return it twice, and scoring rejects that verdict as invalid
    message = load_error(tmp_path, fact_case(facts=["Led a team", "led a team "]))

    assert "facts" in message
    assert "led a team" in message.casefold()


@pytest.mark.parametrize("field", ["facts", "must_not"])
def test_an_entry_with_a_line_break_is_rejected(tmp_path: Path, field: str) -> None:
    # Each entry is one bullet line in the judge's prompt; a line break would split it
    message = load_error(tmp_path, fact_case(**{field: ["led a team\nof four"]}))

    assert field in message
