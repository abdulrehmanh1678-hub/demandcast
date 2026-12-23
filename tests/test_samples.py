import numpy as np
import pandas as pd
import pytest

from demandcast.samples import SHOPS, events_table, expected_shape, sample_files, simulate


def test_the_same_seed_gives_the_same_shop():
    first, second, other = (simulate(SHOPS["cafe"], seed) for seed in (3, 3, 4))
    pd.testing.assert_frame_equal(first, second)
    assert len(first) != len(other)
    assert sample_files().orders == sample_files().orders


@pytest.mark.parametrize("key", list(SHOPS))
def test_every_shop_does_what_it_says(key):
    shop = SHOPS[key]
    frame = simulate(shop, 5)
    customers = frame.groupby(frame["order_date"].dt.normalize())["order_id"].nunique()
    index = pd.date_range(end="2026-11-14", periods=shop.days)
    customers = customers.reindex(index, fill_value=0)
    shape = expected_shape(shop, index)
    assert customers[shape == 0].sum() == 0
    assert customers.sum() == pytest.approx(shape.sum() * shop.customers, rel=0.15)
    assert np.corrcoef(customers, shape)[0, 1] > 0.5
    assert not frame.duplicated(["order_id", "product"]).any()


def test_events_cover_the_run_up():
    table = events_table(SHOPS["clothing"])
    fitr = table[table["event"] == "Eid al-Fitr run-up"].iloc[-1]
    assert (fitr["start"], fitr["end"]) == ("2026-03-02", "2026-03-19")
    assert table["start"].is_monotonic_increasing
