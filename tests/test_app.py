from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import REPORTS_DIR


def test_streamlit_app_runs():
    if not (REPORTS_DIR / "credit_metrics.json").exists():
        return

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=60)
    assert not at.exception

    radios = [r for r in at.radio if "Input Mode" in r.label]
    assert len(radios) == 1
    radios[0].set_value("Enter Custom Numbers").run(timeout=60)
    assert not at.exception
