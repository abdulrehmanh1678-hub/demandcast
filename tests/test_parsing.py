import pandas as pd
import pytest

from demandcast.errors import InputError
from demandcast.parsing import parse_dates, parse_numbers


def dates(*text, **options):
    return [None if pd.isna(day) else str(day) for day in parse_dates(pd.Series(text), **options)]


def numbers(*text):
    return [None if pd.isna(value) else value for value in parse_numbers(pd.Series(text))]


def test_iso_dates_with_and_without_a_time():
    assert dates("2025-03-04", "2025-03-04 17:05", "2025-03-04T17:05:09") == [
        "2025-03-04 00:00:00", "2025-03-04 17:05:00", "2025-03-04 17:05:09"
    ]  # fmt: skip


@pytest.mark.parametrize("zone", ["Z", "+05:00", " -0500", " UTC"])
def test_a_late_order_stays_on_the_shops_own_day(zone):
    assert dates(f"2025-03-04T23:30:00{zone}") == ["2025-03-04 23:30:00"]


def test_the_year_at_the_end_is_not_taken_for_a_time_zone():
    assert dates("25-01-2025", "26-01-2025") == ["2025-01-25 00:00:00", "2025-01-26 00:00:00"]


def test_one_day_above_twelve_settles_the_whole_column():
    assert dates("03/04/2025", "13/04/2025")[0] == "2025-04-03 00:00:00"
    assert dates("03/04/2025", "04/13/2025")[0] == "2025-03-04 00:00:00"


def test_dates_that_could_be_either_are_refused_rather_than_guessed():
    with pytest.raises(InputError, match=r'"03/04/2025" could be read day first or month first.*--day-first'):
        dates("03/04/2025", "05/06/2025")


def test_the_choice_can_be_made_by_hand():
    assert dates("03/04/2025", day_first=True) == ["2025-04-03 00:00:00"]
    assert dates("03/04/2025", day_first=False) == ["2025-03-04 00:00:00"]


def test_an_impossible_month_is_not_quietly_swapped():
    assert dates("03/04/2025", "04/13/2025", day_first=True) == ["2025-04-03 00:00:00", None]


def test_month_names_and_rubbish():
    assert dates("4 March 2025", "Mar 5, 2025", "soon", "") == [
        "2025-03-04 00:00:00",
        "2025-03-05 00:00:00",
        None,
        None,
    ]


def test_amounts_in_many_dresses():
    assert numbers("$1,234.50", "Rs. 900", "(12.00)", "-3", "- $4.50", "7.5-", "€0.99") == [
        1234.5, 900, -12, -3, -4.5, -7.5, 0.99
    ]  # fmt: skip


def test_a_decimal_comma_is_recognized_from_the_column():
    assert numbers("1.234,50 €", "9,99", "1.000") == [1234.5, 9.99, 1000]


def test_thousands_without_decimals():
    assert numbers("1,234", "12,000", "5") == [1234, 12000, 5]


def test_cells_without_a_number():
    assert numbers("", "free", "n/a", "refer to invoice 12") == [None, None, None, None]
