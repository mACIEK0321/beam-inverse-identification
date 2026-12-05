"""Exercise the Streamlit pages as a user changes the inputs."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
pytest.importorskip("plotly")
APP = Path(__file__).resolve().parents[1] / "app.py"
HAS_MODEL = (APP.parent / "artifacts/load_identifier/best.pt").is_file()


def test_calculator_page_interactions():
    view = AppTest.from_file(str(APP), default_timeout=60).run()
    view.switch_page("app_pages/calculator.py").run()
    assert not view.exception and not view.warning
    assert view.title[0].value == "Kalkulator belki"
    count = next(r for r in view.radio if r.label == "Liczba sił")
    count.set_value(1).run()
    sliders = {s.label: s for s in view.slider}
    sliders["F1 [N]"].set_value(100.0).run()
    view.slider(key="w_x0").set_value(560.0).run()
    assert not view.exception and view.metric[2].value == "56.00 N·m"
    next(r for r in view.radio if r.label == "Wielkość").set_value("Moment").run()
    assert any("0.0 mm" in caption.value for caption in view.caption)
    view.sidebar.number_input(key="w_h2").set_value(54.0).run()
    assert any("OOD" in warning.value for warning in view.warning)


@pytest.mark.skipif(not HAS_MODEL, reason="trained baseline model not available")
def test_ai_pages_render_and_share_the_scenario():
    view = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not view.exception and view.title[0].value == "Modele AI"
    view.switch_page("app_pages/inverse.py").run()
    assert not view.exception
    view.slider(key="w_F0").set_value(200.0).run()
    view.switch_page("app_pages/virtual_sensing.py").run()
    assert not view.exception and view.slider(key="w_F0").value == 200.0
    view.switch_page("app_pages/diagnostics.py").run()
    assert not view.exception
