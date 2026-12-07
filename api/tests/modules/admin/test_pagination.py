"""Keyset pagination: the query fetches `limit + 1` rows, newest first, to see if more exist."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from app.modules.admin import (
    DEFAULT_PAGE_SIZE,
    MAX_PAGE_SIZE,
    Page,
    RequestCursor,
    encode_cursor,
    paginate,
)

NEWEST = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


@dataclass(frozen=True)
class Row:
    id: int
    created_at: datetime


def cursor_of(row: Row) -> RequestCursor:
    return RequestCursor(created_at=row.created_at, id=row.id)


def rows_newest_first(count: int) -> list[Row]:
    """`count` rows ordered by (created_at DESC, id DESC), like the admin query returns them."""
    return [Row(id=count - i, created_at=NEWEST - timedelta(minutes=i)) for i in range(count)]


# Constants


def test_default_page_size_is_25() -> None:
    assert DEFAULT_PAGE_SIZE == 25


def test_max_page_size_is_100() -> None:
    assert MAX_PAGE_SIZE == 100


# Page value object


def test_page_is_frozen() -> None:
    page = Page(items=(1, 2), next_cursor=None)
    field = "next_cursor"

    with pytest.raises((AttributeError, ValueError)):
        setattr(page, field, "abc")


def test_pages_with_same_values_are_equal() -> None:
    assert Page(items=(1,), next_cursor="abc") == Page(items=(1,), next_cursor="abc")


# paginate


def test_fewer_rows_than_limit_returns_all_without_cursor() -> None:
    rows = rows_newest_first(3)

    page = paginate(rows, 5, cursor_of)

    assert page.items == tuple(rows)
    assert page.next_cursor is None


def test_exactly_limit_rows_returns_all_without_cursor() -> None:
    rows = rows_newest_first(5)

    page = paginate(rows, 5, cursor_of)

    assert page.items == tuple(rows)
    assert page.next_cursor is None


def test_limit_plus_one_rows_drops_the_extra_row() -> None:
    rows = rows_newest_first(6)

    page = paginate(rows, 5, cursor_of)

    assert page.items == tuple(rows[:5])


def test_limit_plus_one_rows_points_the_cursor_at_the_last_returned_row() -> None:
    rows = rows_newest_first(6)

    page = paginate(rows, 5, cursor_of)

    assert page.next_cursor == encode_cursor(cursor_of(rows[4]))
    assert page.next_cursor != encode_cursor(cursor_of(rows[5]))


def test_empty_rows_give_an_empty_page() -> None:
    page = paginate([], 5, cursor_of)

    assert page.items == ()
    assert page.next_cursor is None


def test_limit_of_one_with_two_rows_returns_one_row_and_a_cursor() -> None:
    rows = rows_newest_first(2)

    page = paginate(rows, 1, cursor_of)

    assert page.items == (rows[0],)
    assert page.next_cursor == encode_cursor(cursor_of(rows[0]))


def test_order_of_rows_is_preserved() -> None:
    same_time = [Row(id=i, created_at=NEWEST) for i in (9, 7, 4, 2)]

    page = paginate(same_time, 3, cursor_of)

    assert [row.id for row in page.items] == [9, 7, 4]


def test_items_are_a_tuple() -> None:
    page = paginate(rows_newest_first(2), 5, cursor_of)

    assert isinstance(page.items, tuple)


def test_paginate_accepts_a_tuple_of_rows() -> None:
    rows = tuple(rows_newest_first(3))

    page = paginate(rows, 2, cursor_of)

    assert page.items == rows[:2]


@pytest.mark.parametrize("limit", [0, -1, -25])
def test_limit_below_one_is_rejected(limit: int) -> None:
    with pytest.raises(ValueError):
        paginate(rows_newest_first(3), limit, cursor_of)
