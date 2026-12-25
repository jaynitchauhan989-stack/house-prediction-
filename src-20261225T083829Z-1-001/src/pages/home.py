"""Page 1: Premium Home Dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import CURRENCY_SYMBOL
from src.ui_charts import (
    plot_average_price_by_group,
    plot_neighborhood_boxplot,
    plot_price_distribution,
    plot_size_vs_price_scatter,
)
from src.ui_components import (
    HERO_ASSET_PATH,
    render_chart_caption,
    render_empty_state,
    render_kpi_card,
    render_metric_badges,
    render_section_heading,
)


def render_home_dashboard(df: pd.DataFrame, eval_data: dict[str, Any]) -> None:
    """Render Page 1 — ESTATELY Home Dashboard."""
    summary = eval_data["dataset_summary"]
    price_stats = summary["price_stats"]
    best_name = eval_data["best_model_name"]
    best_test = eval_data["models"][best_name]["test_metrics"]

    # Hero Section
    with st.container(border=True):
        hero_left, hero_right = st.columns([1.25, 1.0], gap="large")
        with hero_left:
            st.markdown('<div class="est-eyebrow">ESTATELY · SMART PROPERTY INTELLIGENCE</div>', unsafe_allow_html=True)
            st.markdown('<h1 class="est-hero-title">Discover the Value of Your Property</h1>', unsafe_allow_html=True)
            st.markdown(
                '<p class="est-hero-subtitle">'
                'Intelligent house price estimation powered by Machine Learning and real housing data. '
                'Explore 1,460 verified historical sales and generate instant valuations backed by a '
                'leakage-free Gradient Boosting pipeline.'
                '</p>',
                unsafe_allow_html=True,
            )
            render_metric_badges(
                [
                    ("Dataset", f"{summary['raw_rows']:,} Verified Sales"),
                    ("Winning Model", best_name),
                    ("Test R²", f"{best_test['r2']:.4f}"),
                    ("Held-Out MAE", f"±{CURRENCY_SYMBOL}{best_test['mae']:,.0f}"),
                ]
            )
            st.write("")
            btn_col1, btn_col2, _ = st.columns([1.15, 1.15, 0.5])
            with btn_col1:
                if st.button("Estimate House Price", type="primary", icon=":material/calculate:", use_container_width=True):
                    st.session_state["active_page"] = "Price Prediction"
                    st.rerun()
            with btn_col2:
                if st.button("Explore Market Data", type="secondary", icon=":material/travel_explore:", use_container_width=True):
                    st.session_state["active_page"] = "Property Explorer"
                    st.rerun()
        with hero_right:
            if HERO_ASSET_PATH.exists():
                st.image(str(HERO_ASSET_PATH), use_container_width=True)

    # Property Market Overview KPIs
    render_section_heading(
        "PROPERTY MARKET OVERVIEW",
        "Historical Sales Benchmark",
        f"Verified residential property statistics from Ames, Iowa ({summary['raw_rows']:,} records, USD).",
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Properties", f"{summary['raw_rows']:,}", f"{summary['modeling_feature_count']} ML features")
    with k2:
        render_kpi_card("Average Sale Price", f"{CURRENCY_SYMBOL}{price_stats['mean']:,.0f}", f"Std Dev: ${price_stats['std']:,.0f}")
    with k3:
        render_kpi_card("Median Sale Price", f"{CURRENCY_SYMBOL}{price_stats['median']:,.0f}", f"50th percentile", highlight=True)
    with k4:
        render_kpi_card("Minimum Sale Price", f"{CURRENCY_SYMBOL}{price_stats['min']:,.0f}", "Entry market floor")
    with k5:
        render_kpi_card("Highest Sale Price", f"{CURRENCY_SYMBOL}{price_stats['max']:,.0f}", "Top recorded transaction")

    # Analytics Overview Grid
    render_section_heading(
        "MARKET SNAPSHOT",
        "Core Price Patterns",
        "Distribution, bedroom structure, living area scaling, and neighborhood positioning.",
    )
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.plotly_chart(plot_price_distribution(df), use_container_width=True)
        render_chart_caption(
            "Historical sale prices cluster around $130,000–$214,000 with a right-skewed luxury tail up to $755,000."
        )
    with c_right:
        st.plotly_chart(
            plot_average_price_by_group(
                df,
                "BedroomAbvGr",
                "Average Sale Price by Bedroom Count",
                "Bedrooms Above Grade",
            ),
            use_container_width=True,
        )
        render_chart_caption(
            "Average prices rise from 1 to 4 bedrooms, while small sample sizes above 5 bedrooms exhibit wider variation."
        )

    c_left2, c_right2 = st.columns(2, gap="medium")
    with c_left2:
        st.plotly_chart(plot_size_vs_price_scatter(df), use_container_width=True)
        render_chart_caption(
            "Above-grade square footage (GrLivArea) scales strongly with sale price, especially alongside high build quality."
        )
    with c_right2:
        top_12_neighborhoods = df["Neighborhood"].value_counts().head(12).index
        st.plotly_chart(
            plot_neighborhood_boxplot(df[df["Neighborhood"].isin(top_12_neighborhoods)]),
            use_container_width=True,
        )
        render_chart_caption(
            "Top 12 highest-volume Ames neighborhoods ordered by median price (view all 25 locations in Property Explorer)."
        )

    # Latest Prediction Summary Section
    render_section_heading(
        "RECENT SESSION VALUATION",
        "Latest Estimated Property Value",
        "Persists seamlessly across all pages during your session.",
    )
    latest = st.session_state.get("latest_prediction")
    if latest is None:
        render_empty_state(
            "No Property Estimate Calculated Yet",
            "Generate your first Machine Learning property valuation to view price positioning, comparable historical homes, and downloadable reports here.",
        )
        _, mid_col, _ = st.columns([1.2, 1.0, 1.2])
        with mid_col:
            if st.button("Start Property Valuation", type="primary", icon=":material/arrow_forward:", use_container_width=True):
                st.session_state["active_page"] = "Price Prediction"
                st.rerun()
    else:
        inp = latest["inputs"]
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            render_kpi_card("Estimated Price", f"{CURRENCY_SYMBOL}{latest['predicted_price']:,.0f}", "Historical ML estimate", highlight=True)
        with p2:
            render_kpi_card("Property Size", f"{int(inp['GrLivArea']):,} sq ft", f"Lot: {int(inp['LotArea']):,} sq ft")
        with p3:
            render_kpi_card("Bedrooms", f"{int(inp['BedroomAbvGr'])}", f"{int(inp['FullBath'])} full / {int(inp['HalfBath'])} half bath")
        with p4:
            render_kpi_card("Model Used", latest["model_used"], f"MAE ±${latest['model_mae']:,.0f}")
        with p5:
            render_kpi_card("Prediction Date", latest["timestamp"].split(" ")[0], latest["timestamp"].split(" ")[1])

        _, act_col, _ = st.columns([1.4, 1.0, 1.4])
        with act_col:
            if st.button("Open Full Valuation Report", type="secondary", icon=":material/open_in_new:", use_container_width=True):
                st.session_state["active_page"] = "Price Prediction"
                st.rerun()
