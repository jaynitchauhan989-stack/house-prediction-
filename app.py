"""ESTATELY — Smart House Price Prediction System (Streamlit Entrypoint)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    ALL_MODELS_PATH,
    CURRENCY_SYMBOL,
    EVALUATION_RESULTS_PATH,
    TRAIN_CSV_PATH,
)
from src.data_loader import load_housing_dataset
from src.pages.about import render_about_project
from src.pages.explorer import render_property_explorer
from src.pages.home import render_home_dashboard
from src.pages.insights import render_market_insights
from src.pages.models import render_model_performance
from src.pages.predict import render_prediction_page
from src.predictor import load_all_models, load_evaluation_results
from src.ui_components import (
    load_custom_css,
    render_sidebar_branding,
    render_sidebar_nav_group,
)

st.set_page_config(
    page_title="ESTATELY — Smart House Price Prediction System",
    page_icon=":material/home_work:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVIGATION_SECTIONS = [
    ("OVERVIEW", [("Home Dashboard", ":material/home:")]),
    (
        "PROPERTY TOOLS",
        [
            ("Price Prediction", ":material/calculate:"),
            ("Property Explorer", ":material/travel_explore:"),
        ],
    ),
    (
        "ANALYTICS",
        [
            ("Market Insights", ":material/insights:"),
            ("Model Performance", ":material/monitoring:"),
        ],
    ),
    ("INFORMATION", [("About Project", ":material/info:")]),
]


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> tuple[pd.DataFrame, str]:
    """Load and cache the actual historical dataset CSV."""
    return load_housing_dataset(TRAIN_CSV_PATH)


@st.cache_data(show_spinner=False)
def get_cached_evaluation() -> dict[str, Any]:
    """Load and cache saved ML evaluation metrics and schema metadata."""
    return load_evaluation_results(EVALUATION_RESULTS_PATH)


@st.cache_resource(show_spinner=False)
def get_cached_models() -> dict[str, Any]:
    """Load and cache all persisted Joblib ML pipelines."""
    return load_all_models(ALL_MODELS_PATH)


def init_session_state(default_model: str) -> None:
    """Initialize global session keys preserved across all six pages."""
    defaults: dict[str, Any] = {
        "active_page": "Home Dashboard",
        "latest_prediction": None,
        "prediction_history": [],
        "property_inputs": None,
        "selected_prediction_model": default_model,
        "confirm_clear_history": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar(eval_data: dict[str, Any]) -> str:
    """Render grouped ESTATELY sidebar navigation and live session summary."""
    with st.sidebar:
        render_sidebar_branding()

        active_page = st.session_state["active_page"]
        for group_label, items in NAVIGATION_SECTIONS:
            render_sidebar_nav_group(group_label)
            for page_name, icon in items:
                is_active = active_page == page_name
                if st.button(
                    page_name,
                    key=f"nav_{page_name}",
                    icon=icon,
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    if not is_active:
                        st.session_state["active_page"] = page_name
                        st.rerun()

        latest = st.session_state.get("latest_prediction")
        if latest is not None:
            inp = latest["inputs"]
            st.markdown(
                f"""
                <div class="est-sidebar-card">
                    <div class="est-eyebrow" style="margin-bottom:0.15rem;">Latest Valuation</div>
                    <div class="est-sidebar-price">{CURRENCY_SYMBOL}{latest['predicted_price']:,.0f}</div>
                    <div>{inp['Neighborhood']} · {int(inp['GrLivArea']):,} sq ft · {int(inp['BedroomAbvGr'])} bd</div>
                    <div style="color:#77827B;margin-top:0.2rem;">{latest['model_used']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            best_name = eval_data["best_model_name"]
            best_test = eval_data["models"][best_name]["test_metrics"]
            st.markdown(
                f"""
                <div class="est-sidebar-card">
                    <div class="est-eyebrow" style="margin-bottom:0.15rem;">Active ML Engine</div>
                    <div style="font-weight:700;color:#163D32;">{best_name}</div>
                    <div style="color:#77827B;margin-top:0.2rem;">
                        Test R² {best_test['r2']:.4f} · MAE ±${best_test['mae']:,.0f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return st.session_state["active_page"]


def main() -> None:
    load_custom_css()

    try:
        df, _ = get_cached_dataset()
        eval_data = get_cached_evaluation()
        all_models = get_cached_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    init_session_state(default_model=eval_data["best_model_name"])
    active_page = render_sidebar(eval_data)

    if active_page == "Home Dashboard":
        render_home_dashboard(df, eval_data)
    elif active_page == "Price Prediction":
        render_prediction_page(df, eval_data, all_models)
    elif active_page == "Property Explorer":
        render_property_explorer(df)
    elif active_page == "Market Insights":
        render_market_insights(df, eval_data)
    elif active_page == "Model Performance":
        render_model_performance(eval_data)
    else:
        render_about_project(eval_data)


if __name__ == "__main__":
    main()
