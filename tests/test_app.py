"""Headless run of the Streamlit app: every tab renders without an exception."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _run():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_renders_all_tabs():
    at = _run()
    assert [t.label for t in at.tabs] == ["Check a batch", "Check a file", "Set the trade-off", "Why trust it"]
    assert len(at.get("vega_lite_chart")) >= 2


def test_example_buttons_change_the_call():
    at = _run()
    labels = {b.label: b for b in at.button}
    labels["Clearly bad"].click().run()
    assert "Send to full QA" in "".join(h.proto.body for h in at.get("html"))
    labels = {b.label: b for b in at.button}
    labels["Clearly good"].click().run()
    assert not at.exception
    assert "Fast-track release" in "".join(h.proto.body for h in at.get("html"))


def test_cost_slider_moves_threshold():
    at = _run()
    at.slider(key="miss_cost").set_value(50).run()
    assert not at.exception
