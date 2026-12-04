from decimal import Decimal

import pytest

from app.modules.llm import (
    DEFAULT_MODEL,
    MODELS,
    ModelInfo,
    Prices,
    Usage,
    cost_usd,
    get_model,
)

HAIKU = "claude-haiku-5-5"
OPUS = "claude-opus-5-5"
SONNET = "claude-sonnet-5-5"
MILLION = 1_000_000


# Registry


def test_registry_contains_exactly_haiku_sonnet_and_opus() -> None:
    model_ids = set(MODELS)

    assert model_ids == {HAIKU, SONNET, OPUS}


def test_default_model_is_haiku() -> None:
    assert DEFAULT_MODEL == HAIKU


def test_default_model_is_registered() -> None:
    assert DEFAULT_MODEL in MODELS


@pytest.mark.parametrize("model_id", [HAIKU, SONNET, OPUS])
def test_model_info_id_matches_its_registry_key(model_id: str) -> None:
    info = MODELS[model_id]

    assert info.id == model_id


@pytest.mark.parametrize("model_id", [HAIKU, SONNET, OPUS])
def test_get_model_returns_registered_model(model_id: str) -> None:
    info = get_model(model_id)

    assert isinstance(info, ModelInfo)
    assert info is MODELS[model_id]


@pytest.mark.parametrize("model_id", [HAIKU, SONNET, OPUS])
def test_model_has_non_empty_label(model_id: str) -> None:
    info = get_model(model_id)

    assert info.label.strip() != ""


@pytest.mark.parametrize("model_id", [HAIKU, SONNET, OPUS])
def test_registered_models_are_called_through_the_anthropic_provider(model_id: str) -> None:
    assert get_model(model_id).provider == "anthropic"


def test_get_model_with_unknown_id_raises_value_error_naming_the_id() -> None:
    with pytest.raises(ValueError, match="gpt-unknown-1"):
        get_model("gpt-unknown-1")


def test_get_model_with_empty_id_raises_value_error() -> None:
    with pytest.raises(ValueError):
        get_model("")


# Prices


def test_haiku_normal_prices() -> None:
    info = get_model(HAIKU)

    assert info.prices == Prices(
        input=Decimal("0.10"),
        output=Decimal("0.50"),
        cache_read=Decimal("0.01"),
        cache_write_5m=Decimal("0.125"),
        cache_write_1h=Decimal("0.20"),
    )


def test_haiku_long_prompt_threshold_is_100k_tokens() -> None:
    info = get_model(HAIKU)

    assert info.long_prompt_threshold == 100_000


def test_haiku_long_prompt_prices() -> None:
    info = get_model(HAIKU)

    assert info.long_prompt_prices == Prices(
        input=Decimal("0.50"),
        output=Decimal("2.50"),
        cache_read=Decimal("0.05"),
        cache_write_5m=Decimal("0.625"),
        cache_write_1h=Decimal("1.00"),
    )


def test_opus_prices() -> None:
    info = get_model(OPUS)

    assert info.prices == Prices(
        input=Decimal("4.00"),
        output=Decimal("20.00"),
        cache_read=Decimal("0.20"),
        cache_write_5m=Decimal("5.00"),
        cache_write_1h=Decimal("8.00"),
    )


def test_sonnet_prices() -> None:
    info = get_model(SONNET)

    assert info.prices == Prices(
        input=Decimal("2.00"),
        output=Decimal("10.00"),
        cache_read=Decimal("0.10"),
        cache_write_5m=Decimal("2.50"),
        cache_write_1h=Decimal("4.00"),
    )


def test_sonnet_has_no_long_prompt_pricing() -> None:
    info = get_model(SONNET)

    assert info.long_prompt_prices is None
    assert info.long_prompt_threshold is None


def test_typical_answer_on_sonnet_costs_twenty_times_haiku() -> None:
    usage = Usage(input_tokens=3000, output_tokens=300)

    assert cost_usd(SONNET, usage) == Decimal("0.009")
    assert cost_usd(HAIKU, usage) == Decimal("0.00045")


def test_opus_has_no_long_prompt_pricing() -> None:
    info = get_model(OPUS)

    assert info.long_prompt_prices is None
    assert info.long_prompt_threshold is None


@pytest.mark.parametrize("model_id", [HAIKU, SONNET, OPUS])
def test_all_prices_are_decimals(model_id: str) -> None:
    prices = get_model(model_id).prices

    values = [
        prices.input,
        prices.output,
        prices.cache_read,
        prices.cache_write_5m,
        prices.cache_write_1h,
    ]

    assert all(isinstance(value, Decimal) for value in values)


# Cost: each token type priced by its own rate


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (Usage(input_tokens=MILLION, output_tokens=0), Decimal("0.10")),
        (Usage(input_tokens=0, output_tokens=MILLION), Decimal("0.50")),
        (
            Usage(input_tokens=0, output_tokens=0, cache_read_input_tokens=MILLION),
            Decimal("0.01"),
        ),
        (
            Usage(input_tokens=0, output_tokens=0, cache_write_5m_input_tokens=MILLION),
            Decimal("0.125"),
        ),
        (
            Usage(input_tokens=0, output_tokens=0, cache_write_1h_input_tokens=MILLION),
            Decimal("0.20"),
        ),
    ],
    ids=["input", "output", "cache_read", "cache_write_5m", "cache_write_1h"],
)
def test_million_tokens_of_one_type_cost_exactly_that_types_price(
    usage: Usage, expected: Decimal
) -> None:
    # Output-only usage stays far below the long-prompt threshold, but the four
    # prompt-side cases are 1M prompt tokens, so they would hit Haiku's long tier.
    # Use Opus-style reasoning only for output; for prompt-side types compare against
    # the long-tier rate when the prompt exceeds the threshold.
    info = get_model(HAIKU)
    threshold = info.long_prompt_threshold
    assert threshold is not None
    if usage.prompt_tokens > threshold:
        long_prices = info.long_prompt_prices
        assert long_prices is not None
        expected = {
            Decimal("0.10"): long_prices.input,
            Decimal("0.01"): long_prices.cache_read,
            Decimal("0.125"): long_prices.cache_write_5m,
            Decimal("0.20"): long_prices.cache_write_1h,
        }[expected]

    cost = cost_usd(HAIKU, usage)

    assert cost == expected


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (Usage(input_tokens=MILLION, output_tokens=0), Decimal("4.00")),
        (Usage(input_tokens=0, output_tokens=MILLION), Decimal("20.00")),
        (
            Usage(input_tokens=0, output_tokens=0, cache_read_input_tokens=MILLION),
            Decimal("0.20"),
        ),
        (
            Usage(input_tokens=0, output_tokens=0, cache_write_5m_input_tokens=MILLION),
            Decimal("5.00"),
        ),
        (
            Usage(input_tokens=0, output_tokens=0, cache_write_1h_input_tokens=MILLION),
            Decimal("8.00"),
        ),
    ],
    ids=["input", "output", "cache_read", "cache_write_5m", "cache_write_1h"],
)
def test_opus_million_tokens_of_one_type_cost_exactly_that_types_price(
    usage: Usage, expected: Decimal
) -> None:
    cost = cost_usd(OPUS, usage)

    assert cost == expected


def test_mixed_haiku_usage_costs_exact_sum_of_parts() -> None:
    usage = Usage(input_tokens=2400, output_tokens=300, cache_read_input_tokens=1800)

    cost = cost_usd(HAIKU, usage)

    assert cost == Decimal("0.000408")


def test_mixed_haiku_usage_with_all_five_types_below_threshold() -> None:
    usage = Usage(
        input_tokens=1000,
        output_tokens=1000,
        cache_read_input_tokens=1000,
        cache_write_5m_input_tokens=1000,
        cache_write_1h_input_tokens=1000,
    )

    cost = cost_usd(HAIKU, usage)

    # 0.0001 + 0.0005 + 0.00001 + 0.000125 + 0.0002
    assert cost == Decimal("0.000935")


# Exact Decimal arithmetic


def test_cost_is_a_decimal_not_a_float() -> None:
    usage = Usage(input_tokens=2400, output_tokens=300)

    cost = cost_usd(HAIKU, usage)

    assert isinstance(cost, Decimal)


def test_summing_many_tiny_costs_is_exact() -> None:
    usage = Usage(input_tokens=1, output_tokens=0)

    total = sum((cost_usd(HAIKU, usage) for _ in range(10)), Decimal(0))

    assert isinstance(total, Decimal)
    assert total == Decimal("0.000001")


def test_single_token_cost_is_exact() -> None:
    usage = Usage(input_tokens=1, output_tokens=0)

    cost = cost_usd(HAIKU, usage)

    assert cost == Decimal("0.0000001")


def test_zero_usage_costs_zero() -> None:
    usage = Usage(input_tokens=0, output_tokens=0)

    cost = cost_usd(HAIKU, usage)

    assert isinstance(cost, Decimal)
    assert cost == Decimal(0)


def test_zero_usage_costs_zero_for_opus() -> None:
    usage = Usage(input_tokens=0, output_tokens=0)

    cost = cost_usd(OPUS, usage)

    assert cost == Decimal(0)


# Long-prompt tier (Haiku)


def test_prompt_at_exactly_threshold_uses_normal_prices() -> None:
    usage = Usage(input_tokens=100_000, output_tokens=0)

    cost = cost_usd(HAIKU, usage)

    assert cost == Decimal("0.01")


def test_prompt_one_token_above_threshold_uses_long_prices() -> None:
    usage = Usage(input_tokens=100_001, output_tokens=0)

    cost = cost_usd(HAIKU, usage)

    assert cost == Decimal("0.0500005")


def test_long_prompt_prices_every_token_type_at_long_rates() -> None:
    usage = Usage(
        input_tokens=100_001,
        output_tokens=1000,
        cache_read_input_tokens=1000,
        cache_write_5m_input_tokens=1000,
        cache_write_1h_input_tokens=1000,
    )

    cost = cost_usd(HAIKU, usage)

    # 0.0500005 + 0.0025 + 0.00005 + 0.000625 + 0.001
    assert cost == Decimal("0.0541755")


def test_cache_read_tokens_count_towards_threshold() -> None:
    usage = Usage(input_tokens=90_000, output_tokens=0, cache_read_input_tokens=20_000)

    cost = cost_usd(HAIKU, usage)

    # long: 90_000 * 0.50 + 20_000 * 0.05 per million
    assert cost == Decimal("0.046")


def test_cache_write_tokens_count_towards_threshold() -> None:
    usage = Usage(
        input_tokens=99_000,
        output_tokens=0,
        cache_write_5m_input_tokens=500,
        cache_write_1h_input_tokens=1000,
    )

    cost = cost_usd(HAIKU, usage)

    # long: 99_000 * 0.50 + 500 * 0.625 + 1000 * 1.00 per million
    assert cost == Decimal("0.0508125")


def test_output_tokens_do_not_count_towards_threshold() -> None:
    usage = Usage(input_tokens=100_000, output_tokens=50_000)

    cost = cost_usd(HAIKU, usage)

    # normal: 100_000 * 0.10 + 50_000 * 0.50 per million
    assert cost == Decimal("0.035")


# Opus has no tier


def test_opus_huge_prompt_uses_normal_prices() -> None:
    usage = Usage(input_tokens=500_000, output_tokens=1000)

    cost = cost_usd(OPUS, usage)

    # 500_000 * 4.00 + 1000 * 20.00 per million
    assert cost == Decimal("2.02")


def test_opus_huge_prompt_with_cache_uses_normal_prices() -> None:
    usage = Usage(
        input_tokens=200_000,
        output_tokens=0,
        cache_read_input_tokens=300_000,
    )

    cost = cost_usd(OPUS, usage)

    # 200_000 * 4.00 + 300_000 * 0.20 per million
    assert cost == Decimal("0.86")


# Usage.prompt_tokens


def test_prompt_tokens_sums_input_cache_read_and_both_cache_writes() -> None:
    usage = Usage(
        input_tokens=1,
        output_tokens=1000,
        cache_read_input_tokens=20,
        cache_write_5m_input_tokens=300,
        cache_write_1h_input_tokens=4000,
    )

    prompt_tokens = usage.prompt_tokens

    assert prompt_tokens == 4321


def test_prompt_tokens_excludes_output() -> None:
    usage = Usage(input_tokens=0, output_tokens=5000)

    prompt_tokens = usage.prompt_tokens

    assert prompt_tokens == 0


def test_usage_cache_fields_default_to_zero() -> None:
    usage = Usage(input_tokens=10, output_tokens=5)

    assert usage.cache_read_input_tokens == 0
    assert usage.cache_write_5m_input_tokens == 0
    assert usage.cache_write_1h_input_tokens == 0
    assert usage.prompt_tokens == 10


# Validation


@pytest.mark.parametrize(
    "field",
    [
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_write_5m_input_tokens",
        "cache_write_1h_input_tokens",
    ],
)
def test_usage_rejects_negative_token_count(field: str) -> None:
    counts = {"input_tokens": 0, "output_tokens": 0, field: -1}

    with pytest.raises(ValueError):
        Usage(**counts)


def test_cost_with_unknown_model_raises_value_error() -> None:
    usage = Usage(input_tokens=10, output_tokens=10)

    with pytest.raises(ValueError, match="claude-unknown"):
        cost_usd("claude-unknown", usage)


# Request options per model


def test_haiku_answers_without_thinking_at_low_effort() -> None:
    # "disabled" alone didn't stop Haiku 5.5 from thinking; low effort did
    info = get_model(HAIKU)

    assert info.thinking == {"type": "disabled"}
    assert info.effort == "low"


@pytest.mark.parametrize("model_id", [SONNET, OPUS])
def test_thinking_models_answer_with_low_effort(model_id: str) -> None:
    info = get_model(model_id)

    assert info.thinking is None
    assert info.effort == "low"


def test_a_batch_costs_half_of_every_kind_of_token() -> None:
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_write_5m_input_tokens=1_000_000,
        cache_write_1h_input_tokens=1_000_000,
    )

    assert cost_usd("claude-sonnet-5-5", usage, batch=True) == cost_usd(
        "claude-sonnet-5-5", usage
    ) * Decimal("0.5")
