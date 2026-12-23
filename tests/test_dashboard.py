from pathlib import Path

import pytest

import demandcast

testing = pytest.importorskip("streamlit.testing.v1")
SCRIPT = Path(demandcast.__file__).with_name("dashboard.py")


@pytest.fixture(scope="module")
def app():
    app = testing.AppTest.from_file(str(SCRIPT), default_timeout=120).run()
    assert not app.exception
    return app


def test_it_opens_on_an_invented_shop_with_a_forecast(app):
    assert "invented homeware shop" in app.info[0].value
    assert app.subheader[0].value.startswith("Expect about ")
    assert [metric.label for metric in app.metric] == ["Next 28 days", "Likely range", "Usually off by"]
    assert not app.error


def test_a_shop_with_little_history(app):
    app.sidebar.selectbox[0].select("New café").run()
    assert not app.exception
    text = " ".join(item.value for item in app.markdown)
    assert "less than a year of sales" in text
    app.number_input[0].set_value(90).run()
    assert not app.exception
    assert "Not tested" in [metric.value for metric in app.metric] or "Not enough history" in app.warning[0].value


def test_a_wrong_column_is_explained_and_not_a_crash(app):
    app.sidebar.selectbox(key="column_date").select("product").run()
    assert not app.exception
    assert app.error
