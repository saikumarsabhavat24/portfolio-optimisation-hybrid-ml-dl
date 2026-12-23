from streamlit.testing.v1 import AppTest

from src.data_collection import ROOT


def test_dashboard_start_and_navigation():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert not app.exception
    assert "Portfolio Optimisation" in app.title[0].value
    assert len(app.radio(key="page").options) == 12
    for page in ["Stock Data", "Data Analysis", "Jarque-Bera Test", "Technical Indicators"]:
        app.radio(key="page").set_value(page).run()
        assert app.title[0].value == page
        assert not app.exception
