"""Page 3: Interactive Property Explorer & Historical Market Comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import CURRENCY_SYMBOL, NEIGHBORHOOD_LABELS
from src.predictor import find_similar_historical_properties
from src.ui_charts import (
    plot_average_price_by_group,
    plot_correlation_heatmap,
    plot_neighborhood_boxplot,
    plot_price_distribution,
    plot_size_vs_price_scatter,
    plot_year_built_vs_price,
)
from src.ui_components import (
    render_chart_caption,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


def render_property_explorer(df: pd.DataFrame) -> None:
    """Render Page 3 — ESTATELY Property Explorer."""
    render_page_header(
        "PROPERTY EXPLORER",
        "Explore the Housing Market",
        "Discover property trends and understand the factors associated with actual historical house prices in data/train.csv.",
    )

    with st.expander("Filter Historical Properties", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            price_range = st.slider(
                "Price Range ($)",
                min_value=int(df["SalePrice"].min()),
                max_value=int(df["SalePrice"].max()),
                value=(int(df["SalePrice"].min()), int(df["SalePrice"].max())),
                step=5000,
                key="exp_price",
            )
            bed_range = st.slider(
                "Bedrooms Above Grade",
                min_value=int(df["BedroomAbvGr"].min()),
                max_value=int(df["BedroomAbvGr"].max()),
                value=(int(df["BedroomAbvGr"].min()), int(df["BedroomAbvGr"].max())),
                key="exp_beds",
            )
        with f2:
            bath_range = st.slider(
                "Full Bathrooms",
                min_value=int(df["FullBath"].min()),
                max_value=int(df["FullBath"].max()),
                value=(int(df["FullBath"].min()), int(df["FullBath"].max())),
                key="exp_baths",
            )
            area_range = st.slider(
                "Living Area (GrLivArea sq ft)",
                min_value=int(df["GrLivArea"].min()),
                max_value=int(df["GrLivArea"].max()),
                value=(int(df["GrLivArea"].min()), int(df["GrLivArea"].max())),
                step=50,
                key="exp_area",
            )
        with f3:
            year_range = st.slider(
                "Year Built",
                min_value=int(df["YearBuilt"].min()),
                max_value=int(df["YearBuilt"].max()),
                value=(int(df["YearBuilt"].min()), int(df["YearBuilt"].max())),
                key="exp_year",
            )
            all_neighborhoods = sorted(df["Neighborhood"].unique().tolist())
            selected_neighborhoods = st.multiselect(
                "Neighborhoods (All if empty)",
                options=all_neighborhoods,
                default=[],
                format_func=lambda v: f"{v} — {NEIGHBORHOOD_LABELS.get(v, v)}",
                key="exp_neigh",
            )

    filtered = df[
        (df["SalePrice"].between(price_range[0], price_range[1]))
        & (df["BedroomAbvGr"].between(bed_range[0], bed_range[1]))
        & (df["FullBath"].between(bath_range[0], bath_range[1]))
        & (df["GrLivArea"].between(area_range[0], area_range[1]))
        & (df["YearBuilt"].between(year_range[0], year_range[1]))
    ].copy()
    if selected_neighborhoods:
        filtered = filtered[filtered["Neighborhood"].isin(selected_neighborhoods)]

    if filtered.empty:
        render_empty_state(
            "No Historical Records Match These Filters",
            "Try broadening your price, living area, bedroom, or neighborhood filters to explore matching sales.",
        )
    else:
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_kpi_card("Matching Properties", f"{len(filtered):,}", f"of {len(df):,} total sales")
        with s2:
            render_kpi_card("Filtered Average", f"{CURRENCY_SYMBOL}{filtered['SalePrice'].mean():,.0f}", "Mean actual price")
        with s3:
            render_kpi_card("Filtered Median", f"{CURRENCY_SYMBOL}{filtered['SalePrice'].median():,.0f}", "Median actual price", highlight=True)
        with s4:
            render_kpi_card("Median Living Area", f"{filtered['GrLivArea'].median():,.0f} sq ft", f"Built median: {int(filtered['YearBuilt'].median())}")

        tab1, tab2, tab3 = st.tabs(["Price & Size Trends", "Rooms & Neighborhoods", "Construction & Correlations"])
        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_price_distribution(filtered), use_container_width=True)
                render_chart_caption("Distribution of actual sale prices within your active filter slice.")
            with c2:
                st.plotly_chart(plot_size_vs_price_scatter(filtered), use_container_width=True)
                render_chart_caption("Above-grade living area versus selling price, shaded by overall build quality.")
        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    plot_average_price_by_group(
                        filtered, "BedroomAbvGr", "Bedrooms vs Average Price", "Bedrooms Above Grade"
                    ),
                    use_container_width=True,
                )
                render_chart_caption("Average historical prices grouped by above-grade bedroom count.")
            with c2:
                st.plotly_chart(
                    plot_average_price_by_group(
                        filtered, "FullBath", "Bathrooms vs Average Price", "Full Bathrooms"
                    ),
                    use_container_width=True,
                )
                render_chart_caption("Homes with 2–3 full bathrooms show strong average price premiums over 1-bath homes.")
            st.plotly_chart(plot_neighborhood_boxplot(filtered), use_container_width=True)
            render_chart_caption("Neighborhood sale price distributions ordered from lowest to highest median value.")
        with tab3:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_year_built_vs_price(filtered), use_container_width=True)
                render_chart_caption("Construction year versus actual sale price with 10-year decade trend line.")
            with c2:
                st.plotly_chart(plot_correlation_heatmap(filtered), use_container_width=True)
                render_chart_caption("Pearson correlations among top numeric features (association does not imply causation).")

    # My Property vs Historical Market
    render_section_heading(
        "BENCHMARK COMPARISON",
        "MY PROPERTY VS HISTORICAL MARKET",
        "Compare your latest Machine Learning estimate against verified historical transactions.",
    )
    latest = st.session_state.get("latest_prediction")
    if latest is None:
        render_empty_state(
            "No Active Property Estimate",
            "Calculate a property estimate on the Price Prediction page to see how your property compares to historical sales and similar-sized homes.",
        )
        _, mid, _ = st.columns([1.2, 1.0, 1.2])
        with mid:
            if st.button("Go to Price Prediction", type="primary", icon=":material/calculate:", use_container_width=True):
                st.session_state["active_page"] = "Price Prediction"
                st.rerun()
    else:
        pred_val = float(latest["predicted_price"])
        hist_mean = float(df["SalePrice"].mean())
        hist_med = float(df["SalePrice"].median())
        diff_mean = pred_val - hist_mean
        diff_pct = (diff_mean / hist_mean) * 100.0

        st.info(
            "Comparison Note: **Estimated Property Price** is a Machine Learning prediction, whereas **Historical Market** "
            "metrics represent genuine past `SalePrice` transactions in `data/train.csv`."
        )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Estimated Property Price", f"{CURRENCY_SYMBOL}{pred_val:,.0f}", latest["model_used"], highlight=True)
        with m2:
            render_kpi_card("Historical Average Price", f"{CURRENCY_SYMBOL}{hist_mean:,.0f}", "All 1,460 sales")
        with m3:
            render_kpi_card("Historical Median Price", f"{CURRENCY_SYMBOL}{hist_med:,.0f}", "50th percentile")
        with m4:
            sign = "+" if diff_mean >= 0 else "-"
            render_kpi_card(
                "Difference vs Average",
                f"{sign}{CURRENCY_SYMBOL}{abs(diff_mean):,.0f}",
                f"{sign}{abs(diff_pct):.1f}% relative to dataset mean",
            )

        similar = find_similar_historical_properties(df, latest["inputs"])
        if len(similar) >= 3:
            st.write(
                f"Comparable historical subset (**{len(similar)} properties** with similar living area and bedroom count): "
                f"actual sale prices range from **{CURRENCY_SYMBOL}{similar['SalePrice'].min():,.0f}** to "
                f"**{CURRENCY_SYMBOL}{similar['SalePrice'].max():,.0f}** (median **{CURRENCY_SYMBOL}{similar['SalePrice'].median():,.0f}**)."
            )
            st.plotly_chart(
                plot_price_distribution(
                    similar,
                    predicted_price=pred_val,
                    title="Your Estimate vs Comparable Historical Property Sales",
                ),
                use_container_width=True,
            )
        else:
            st.info("Fewer than 3 comparable properties matched that living-area bracket; refer to the overall dataset benchmarks above.")
