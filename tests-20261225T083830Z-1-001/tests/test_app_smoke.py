"""End-to-end Streamlit AppTest smoke tests across all six ESTATELY pages."""

from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _click_button_by_label(at: AppTest, text: str) -> None:
    matches = [b for b in at.button if text in b.label]
    assert matches, f"Button containing '{text}' not found. Available: {[b.label for b in at.button]}"
    matches[0].click().run()


def test_all_six_pages_hero_ctas_filters_and_session_persistence(monkeypatch):
    monkeypatch.chdir(APP_PATH.parent)
    if str(APP_PATH.parent) not in sys.path:
        sys.path.insert(0, str(APP_PATH.parent))

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "Home Dashboard"

    # Hero CTA -> Price Prediction
    _click_button_by_label(at, "Estimate House Price")
    assert not at.exception
    assert at.session_state["active_page"] == "Price Prediction"

    # Submit valuation form
    _click_button_by_label(at, "Calculate Estimated Price")
    assert not at.exception
    assert at.session_state["latest_prediction"] is not None
    assert at.session_state["property_inputs"] is not None
    assert len(at.session_state["prediction_history"]) == 1

    # Navigate across all remaining pages and ensure history is preserved without duplicates
    _click_button_by_label(at, "Home Dashboard")
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 1

    _click_button_by_label(at, "Property Explorer")
    assert not at.exception
    assert at.session_state["active_page"] == "Property Explorer"

    # Narrow filter to zero matches and verify clean empty state (no crash)
    price_slider = [s for s in at.slider if "Price Range" in s.label][0]
    price_slider.set_value((34900, 34950)).run()
    assert not at.exception

    _click_button_by_label(at, "Market Insights")
    assert not at.exception
    cat_box = [sb for sb in at.selectbox if "Compare Historical Prices" in sb.label][0]
    cat_box.set_value("KitchenQual").run()
    assert not at.exception

    _click_button_by_label(at, "Model Performance")
    assert not at.exception
    model_select = [sb for sb in at.selectbox if "Select Model to Inspect" in sb.label][0]
    model_select.set_value("Ridge Regression").run()
    assert not at.exception

    _click_button_by_label(at, "About Project")
    assert not at.exception

    # Return to Price Prediction and test two-step Clear Prediction History confirmation
    _click_button_by_label(at, "Price Prediction")
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 1
    _click_button_by_label(at, "Clear Prediction History")
    assert not at.exception
    _click_button_by_label(at, "Confirm Clear History")
    assert not at.exception
    assert at.session_state["prediction_history"] == []
    assert at.session_state["latest_prediction"] is None
