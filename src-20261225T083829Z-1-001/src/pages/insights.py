"""Page 4: Market Insights — Accessible Historical Storytelling."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import FEATURE_EXPLANATIONS, NEIGHBORHOOD_LABELS
from src.ui_charts import (
    plot_average_price_by_group,
    plot_bedroom_bathroom_comparison,
    plot_feature_importance_bar,
    plot_house_age_tiers,
    plot_price_by_size_band,
)
from src.ui_components import (
    render_chart_caption,
    render_page_header,
    render_section_heading,
)


def render_market_insights(df: pd.DataFrame, eval_data: dict[str, Any]) -> None:
    """Render Page 4 — ESTATELY Market Insights."""
    render_page_header(
        "MARKET INSIGHTS",
        "Historical Property Price Drivers",
        "Clear, beginner-friendly explanations of patterns observed in the 2006–2010 Ames Housing dataset (historical analysis, not live property listings).",
    )

    st.info(
        "Analytical Note: The patterns below summarize historical transactions in `data/train.csv`. "
        "Statistical association highlights how features move together in past sales — **correlation does not prove causation**."
    )

    # 1. Bedrooms, Bathrooms, and Size Comparisons
    render_section_heading(
        "SPACE & LAYOUT",
        "How Property Size, Bedrooms, and Bathrooms Associate With Price",
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(plot_price_by_size_band(df), use_container_width=True)
        render_chart_caption(
            "Larger living areas consistently command higher average prices: homes above 2,500 sq ft average roughly double compact homes under 1,000 sq ft."
        )
    with c2:
        st.plotly_chart(plot_bedroom_bathroom_comparison(df), use_container_width=True)
        render_chart_caption(
            "For the same bedroom count, adding full bathrooms corresponds to higher average selling prices because extra baths track modern, larger floor plans."
        )

    # 2. House Age & Category Comparisons
    render_section_heading(
        "AGE & QUALITY CATEGORIES",
        "Age Profiles and Finish Quality",
    )
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.plotly_chart(plot_house_age_tiers(df), use_container_width=True)
        render_chart_caption(
            "Homes aged 0–10 years at sale carry the highest average price, while 51–75 year old homes reflect older layouts and smaller footprints."
        )
    with c4:
        cat_col = st.selectbox(
            "Compare Historical Prices by Property Category",
            options=["OverallQual", "KitchenQual", "ExterQual", "GarageCars", "HouseStyle", "CentralAir"],
            index=0,
        )
        st.plotly_chart(
            plot_average_price_by_group(
                df.assign(**{cat_col: df[cat_col].fillna("None").astype(str)}),
                cat_col,
                f"Average Historical Price by {cat_col}",
                cat_col,
            ),
            use_container_width=True,
        )
        render_chart_caption(
            f"Average historical sale price grouped by {cat_col}. Quality tiers (Ex, Gd, TA, Fa) and garage capacity strongly stratify pricing."
        )

    # 3. Location Analysis
    render_section_heading(
        "LOCATION INTELLIGENCE",
        "Neighborhood Price Hierarchy",
    )
    st.plotly_chart(
        plot_average_price_by_group(
            df,
            "Neighborhood",
            "All 25 Ames Neighborhoods Ranked by Average Sale Price",
            "Neighborhood",
            sort_by_price=True,
            label_map=NEIGHBORHOOD_LABELS,
        ),
        use_container_width=True,
    )
    render_chart_caption(
        "Location creates wide price bands across Ames — neighborhoods like Northridge (NoRidge) and Northridge Heights (NridgHt) average over $300,000, while older entry-level districts average near $100,000."
    )

    # 4. Important Price-Associated Features
    render_section_heading(
        "FEATURE ASSOCIATIONS",
        "Which Features Matter Most to Historical Sale Prices?",
    )
    best_name = eval_data["best_model_name"]
    perm_items = eval_data["models"][best_name]["permutation_importance"]
    i1, i2 = st.columns([1.2, 1.0], gap="large")
    with i1:
        st.plotly_chart(
            plot_feature_importance_bar(
                perm_items,
                value_key="importance_mean",
                error_key="importance_std",
                title=f"Top Predictive Features ({best_name} Permutation Importance)",
                xaxis_title="Held-Out RMSE Increase When Shuffled ($)",
                value_format=",.0f",
            ),
            use_container_width=True,
        )
        render_chart_caption(
            "Permutation importance measures how much prediction error increases when a feature's values are shuffled — high importance shows strong predictive signal, not causal proof."
        )
    with i2:
        st.markdown("#### Key Factors Explained Simply")
        for feat in ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "Neighborhood", "YearBuilt", "KitchenQual"]:
            st.markdown(f"**{feat}** — {FEATURE_EXPLANATIONS[feat]}")
