"""UI smoke tests for Stage 2 Streamlit pages using AppTest."""

from pathlib import Path
from streamlit.testing.v1 import AppTest


ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = ROOT_DIR / "app.py"
EXPLORER_PATH = ROOT_DIR / "pages" / "3_Data_Explorer.py"


def test_home_page_loads_and_loads_sample_dataset():
    """Home page renders cleanly and loads the synthetic sample dataset on click."""
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()

    assert not at.exception
    assert at.session_state["df"] is not None
    assert at.session_state["filename"] == "sample_sales.csv"
    assert at.session_state["profile"]["total_rows"] == 165

    # Verify navigating to Data Explorer preserves session_state without re-uploading
    at.switch_page("pages/3_Data_Explorer.py").run()
    assert not at.exception
    assert at.session_state["df"] is not None
    assert len(at.dataframe) >= 2


def test_data_explorer_page_renders_with_empty_and_loaded_state():
    """Data Explorer renders cleanly both before and after loading the sample dataset."""
    at = AppTest.from_file(EXPLORER_PATH, default_timeout=10).run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()

    assert not at.exception
    assert at.session_state["df"] is not None
    assert len(at.dataframe) >= 2
