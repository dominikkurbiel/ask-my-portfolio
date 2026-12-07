"""Keyset cursor for the admin request list: an opaque, URL-safe, base64url-encoded JSON object."""

import base64
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.modules.admin import InvalidCursorError, RequestCursor, decode_cursor, encode_cursor

CREATED_AT = datetime(2026, 12, 7, 14, 30, 15, 123456, tzinfo=UTC)
TAMPER_ID = 424242

# Mutates the decoded JSON object in place; gets the object, the id key and the time key.
type Change = Callable[[dict[str, object], str, str], None]


def _b64(raw: str) -> str:
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def _tampered(change: Change) -> str:
    """Decode a real cursor, change its JSON object and encode it back.

    Assumes the spec'd format: the cursor is a base64url (no padding) encoded JSON object. Field
    names are the implementation's choice, so the id field is the one holding TAMPER_ID and the
    time field is the other one.
    """
    text = encode_cursor(RequestCursor(created_at=CREATED_AT, id=TAMPER_ID))
    payload: object = json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))
    assert isinstance(payload, dict)
    fields: dict[str, object] = {str(k): v for k, v in payload.items()}  # pyright: ignore[reportUnknownVariableType]
    id_key = next(k for k, v in fields.items() if v == TAMPER_ID)
    time_key = next(k for k in fields if k != id_key)
    change(fields, id_key, time_key)
    return _b64(json.dumps(fields))


# RequestCursor value object


def test_cursor_is_frozen() -> None:
    cursor = RequestCursor(created_at=CREATED_AT, id=1)
    field = "id"

    with pytest.raises((AttributeError, ValueError)):
        setattr(cursor, field, 2)


def test_cursors_with_same_values_are_equal() -> None:
    assert RequestCursor(created_at=CREATED_AT, id=7) == RequestCursor(created_at=CREATED_AT, id=7)


def test_cursors_with_different_ids_are_not_equal() -> None:
    assert RequestCursor(created_at=CREATED_AT, id=7) != RequestCursor(created_at=CREATED_AT, id=8)


# Round trip


def test_decoding_an_encoded_cursor_gives_it_back() -> None:
    cursor = RequestCursor(created_at=CREATED_AT, id=1234)

    decoded = decode_cursor(encode_cursor(cursor))

    assert decoded == cursor


def test_round_trip_keeps_microseconds() -> None:
    cursor = RequestCursor(created_at=datetime(2026, 1, 2, 3, 4, 5, 999999, tzinfo=UTC), id=1)

    decoded = decode_cursor(encode_cursor(cursor))

    assert decoded.created_at.microsecond == 999999
    assert decoded.created_at == cursor.created_at


def test_round_trip_keeps_the_instant_of_a_non_utc_time() -> None:
    warsaw_winter = timezone(timedelta(hours=1))
    created_at = datetime(2026, 12, 7, 15, 30, 15, 123456, tzinfo=warsaw_winter)
    cursor = RequestCursor(created_at=created_at, id=5)

    decoded = decode_cursor(encode_cursor(cursor))

    assert decoded.created_at.tzinfo is not None
    assert decoded.created_at == created_at  # aware datetimes compare as instants
    assert decoded.id == 5


def test_round_trip_keeps_a_large_id() -> None:
    cursor = RequestCursor(created_at=CREATED_AT, id=2**62)

    assert decode_cursor(encode_cursor(cursor)) == cursor


# Encoded form


@pytest.mark.parametrize("id_", [0, 1, 99, 2**40])
def test_encoded_cursor_is_url_safe_without_padding(id_: int) -> None:
    text = encode_cursor(RequestCursor(created_at=CREATED_AT, id=id_))

    assert re.fullmatch(r"[A-Za-z0-9_-]+", text)


def test_cursors_differing_by_id_encode_differently() -> None:
    first = encode_cursor(RequestCursor(created_at=CREATED_AT, id=1))
    second = encode_cursor(RequestCursor(created_at=CREATED_AT, id=2))

    assert first != second


def test_cursors_differing_by_a_microsecond_encode_differently() -> None:
    later = CREATED_AT + timedelta(microseconds=1)

    first = encode_cursor(RequestCursor(created_at=CREATED_AT, id=1))
    second = encode_cursor(RequestCursor(created_at=later, id=1))

    assert first != second


def test_encoding_a_naive_time_is_rejected() -> None:
    cursor = RequestCursor(created_at=datetime(2026, 12, 7, 14, 30), id=1)

    with pytest.raises(ValueError):
        encode_cursor(cursor)


# Decoding rejects malformed input


def test_invalid_cursor_error_is_a_value_error() -> None:
    assert issubclass(InvalidCursorError, ValueError)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("!!!", id="not-base64"),
        pytest.param(_b64("hello, żółć"), id="not-json"),
        pytest.param(_b64("[1, 2]"), id="json-list"),
        pytest.param(_b64("42"), id="json-number"),
        pytest.param(_b64('"text"'), id="json-string"),
        pytest.param(_b64("null"), id="json-null"),
    ],
)
def test_decoding_garbage_raises_invalid_cursor(text: str) -> None:
    with pytest.raises(InvalidCursorError):
        decode_cursor(text)


def test_decoding_input_longer_than_200_characters_raises_invalid_cursor() -> None:
    with pytest.raises(InvalidCursorError):
        decode_cursor("A" * 201)


def test_decoding_a_well_formed_but_over_long_cursor_raises_invalid_cursor() -> None:
    text = _tampered(lambda fields, _id, _time: fields.update({"padding": "x" * 300}))

    assert len(text) > 200
    with pytest.raises(InvalidCursorError):
        decode_cursor(text)


def test_tamper_helper_without_changes_decodes_fine() -> None:
    text = _tampered(lambda _fields, _id, _time: None)

    assert decode_cursor(text) == RequestCursor(created_at=CREATED_AT, id=TAMPER_ID)


def _drop_id(fields: dict[str, object], id_key: str, _time_key: str) -> None:
    del fields[id_key]


def _drop_time(fields: dict[str, object], _id_key: str, time_key: str) -> None:
    del fields[time_key]


def test_decoding_without_the_id_raises_invalid_cursor() -> None:
    text = _tampered(_drop_id)

    with pytest.raises(InvalidCursorError):
        decode_cursor(text)


def test_decoding_without_the_time_raises_invalid_cursor() -> None:
    text = _tampered(_drop_time)

    with pytest.raises(InvalidCursorError):
        decode_cursor(text)


@pytest.mark.parametrize(
    "bad_id",
    [
        pytest.param("424242", id="string"),
        pytest.param(4.5, id="float"),
        pytest.param(True, id="bool"),
        pytest.param(-1, id="negative"),
        pytest.param(None, id="null"),
    ],
)
def test_decoding_a_wrong_id_raises_invalid_cursor(bad_id: object) -> None:
    text = _tampered(lambda fields, id_key, _time: fields.update({id_key: bad_id}))

    with pytest.raises(InvalidCursorError):
        decode_cursor(text)


@pytest.mark.parametrize(
    "bad_time",
    [
        pytest.param("yesterday", id="not-iso"),
        pytest.param("2026-13-45T25:61:00+00:00", id="impossible-date"),
        pytest.param("", id="empty"),
        pytest.param(1765117815, id="number"),
        pytest.param(None, id="null"),
        pytest.param("2026-12-07T14:30:15.123456", id="naive"),
    ],
)
def test_decoding_a_wrong_time_raises_invalid_cursor(bad_time: object) -> None:
    text = _tampered(lambda fields, _id, time_key: fields.update({time_key: bad_time}))

    with pytest.raises(InvalidCursorError):
        decode_cursor(text)
