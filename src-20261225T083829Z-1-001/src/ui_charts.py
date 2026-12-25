"""ESTATELY Plotly visualization builders with cohesive forest-green, sage, and neutral styling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import CURRENCY_SYMBOL, HOUSE_STYLE_LABELS, NEIGHBORHOOD_LABELS

PRIMARY_GREEN = "#163D32"
SECONDARY_GREEN = "#2E705B"
SAGE_MID = "#7EA593"
SAGE_LIGHT = "#DDE9DF"
TEXT_DARK = "#202B26"
TEXT_MUTED = "#77827B"
GRID_COLOR = "#EDF1ED"
WARM_ACCENT = "#9B6B32"

GREEN_SCALE = ["#DDE9DF", "#A4C6B5", "#5C927E", "#2E705B", "#163D32"]


def _apply_estately_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply clean SaaS styling matching ESTATELY's #F7F8F5 / #FFFFFF / #163D32 palette."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=76, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=TEXT_DARK, size=12),
        title=dict(y=0.96, yanchor="top", font=dict(size=15, color=PRIMARY_GREEN)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E5EAE5", zeroline=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor="#E5EAE5", zeroline=False)
    return fig


def plot_price_distribution(
    df: pd.DataFrame,
    predicted_price: float | None = None,
    title: str = "Historical Sale Price Distribution",
) -> go.Figure:
    """Histogram of actual SalePrice with mean, median, and optional prediction marker."""
    fig = px.histogram(
        df,
        x="SalePrice",
        nbins=38,
        title=title,
        labels={"SalePrice": f"Sale Price ({CURRENCY_SYMBOL})"},
        color_discrete_sequence=[SECONDARY_GREEN],
        opacity=0.88,
    )
    mean_val = float(df["SalePrice"].mean())
    median_val = float(df["SalePrice"].median())

    fig.add_vline(
        x=median_val,
        line_dash="dash",
        line_color=PRIMARY_GREEN,
        line_width=2,
        annotation_text=f"Median: {CURRENCY_SYMBOL}{median_val:,.0f}",
        annotation_position="top left",
        annotation_xshift=-6,
        annotation_y=0.98,
    )
    fig.add_vline(
        x=mean_val,
        line_dash="dot",
        line_color=WARM_ACCENT,
        line_width=2,
        annotation_text=f"Mean: {CURRENCY_SYMBOL}{mean_val:,.0f}",
        annotation_position="top right",
        annotation_xshift=6,
        annotation_y=0.85,
    )
    if predicted_price is not None:
        fig.add_vline(
            x=predicted_price,
            line_dash="solid",
            line_color="#B42318",
            line_width=3,
            annotation_text=f"Your Estimate: {CURRENCY_SYMBOL}{predicted_price:,.0f}",
            annotation_position="bottom right",
            annotation_y=0.70,
        )
    fig.update_xaxes(tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    fig.update_yaxes(title="Properties")
    return _apply_estately_layout(fig)


def plot_average_price_by_group(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    xaxis_title: str,
    sort_by_price: bool = False,
    label_map: dict[str, str] | None = None,
    top_n: int | None = None,
) -> go.Figure:
    """Bar chart showing average SalePrice and record count per group."""
    grouped = (
        df.groupby(group_col, dropna=False)["SalePrice"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    grouped["label"] = grouped[group_col].astype(str)
    if label_map:
        grouped["label"] = grouped["label"].map(
            lambda k: f"{k} — {label_map[k]}" if k in label_map else k
        )
    if sort_by_price:
        grouped = grouped.sort_values("mean", ascending=False)
        if top_n is not None:
            grouped = grouped.head(top_n)
        grouped = grouped.sort_values("mean", ascending=True)
    else:
        grouped = grouped.sort_values(group_col)

    fig = px.bar(
        grouped,
        x="mean" if sort_by_price else "label",
        y="label" if sort_by_price else "mean",
        orientation="h" if sort_by_price else "v",
        title=title,
        color="mean",
        color_continuous_scale=GREEN_SCALE,
        custom_data=["count", "median"],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{y}</b><br>Avg Price: $%{x:,.0f}<br>Median: $%{customdata[1]:,.0f}<br>Properties: %{customdata[0]}<extra></extra>"
            if sort_by_price
            else "<b>%{x}</b><br>Avg Price: $%{y:,.0f}<br>Median: $%{customdata[1]:,.0f}<br>Properties: %{customdata[0]}<extra></extra>"
        )
    )
    fig.update_coloraxes(showscale=False)
    if sort_by_price:
        fig.update_xaxes(
            title=f"Average Sale Price ({CURRENCY_SYMBOL})",
            tickprefix=CURRENCY_SYMBOL,
            tickformat=",.0f",
            showgrid=True,
            gridcolor=GRID_COLOR,
        )
        fig.update_yaxes(title=xaxis_title, showgrid=False)
        height = max(390, min(680, 24 * len(grouped) + 70))
    else:
        fig.update_xaxes(title=xaxis_title, type="category")
        fig.update_yaxes(title=f"Average Sale Price ({CURRENCY_SYMBOL})", tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
        height = 380
    return _apply_estately_layout(fig, height=height)


def plot_price_by_size_band(df: pd.DataFrame) -> go.Figure:
    """Bar chart of average SalePrice across living-area square-footage tiers."""
    temp = df[["GrLivArea", "SalePrice"]].copy()
    bins = [0, 1000, 1500, 2000, 2500, 10000]
    labels = ["< 1,000 sq ft", "1,000–1,499", "1,500–1,999", "2,000–2,499", "2,500+ sq ft"]
    temp["SizeBand"] = pd.cut(temp["GrLivArea"], bins=bins, labels=labels, right=False)
    grouped = (
        temp.groupby("SizeBand", observed=False)["SalePrice"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    grouped["SizeBand"] = grouped["SizeBand"].astype(str)

    fig = px.bar(
        grouped,
        x="SizeBand",
        y="mean",
        title="Average Sale Price by Living Area Size Tier",
        text=grouped["mean"].map(lambda v: f"${v:,.0f}" if pd.notna(v) else "N/A"),
        color="mean",
        color_continuous_scale=GREEN_SCALE,
        custom_data=["count", "median"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg: $%{y:,.0f}<br>Median: $%{customdata[1]:,.0f}<br>Homes: %{customdata[0]}<extra></extra>",
    )
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(title="Living Area Band (GrLivArea)")
    fig.update_yaxes(title=f"Average Sale Price ({CURRENCY_SYMBOL})", tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    return _apply_estately_layout(fig)


def plot_bedroom_bathroom_comparison(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing average price by bedrooms across full bathroom counts."""
    temp = df[df["BedroomAbvGr"].between(1, 5) & df["FullBath"].between(1, 3)].copy()
    if temp.empty:
        return plot_average_price_by_group(
            df, "BedroomAbvGr", "Bedrooms vs Average Price", "Bedrooms Above Grade"
        )
    grouped = (
        temp.groupby(["BedroomAbvGr", "FullBath"])["SalePrice"]
        .agg(["mean", "count"])
        .reset_index()
    )
    grouped["FullBathLabel"] = grouped["FullBath"].astype(str) + " Full Bath"
    fig = px.bar(
        grouped,
        x="BedroomAbvGr",
        y="mean",
        color="FullBathLabel",
        barmode="group",
        title="Average Sale Price by Bedroom & Full Bathroom Combination",
        color_discrete_sequence=[SAGE_MID, SECONDARY_GREEN, PRIMARY_GREEN],
        custom_data=["count"],
    )
    fig.update_traces(
        hovertemplate="<b>%{x} Bedrooms (%{fullData.name})</b><br>Avg Price: $%{y:,.0f}<br>Homes: %{customdata[0]}<extra></extra>"
    )
    fig.update_xaxes(title="Bedrooms Above Grade", type="category")
    fig.update_yaxes(title=f"Average Sale Price ({CURRENCY_SYMBOL})", tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    return _apply_estately_layout(fig, height=400)


def plot_house_age_tiers(df: pd.DataFrame) -> go.Figure:
    """Average and median sale price across historical property age tiers."""
    temp = df.copy()
    ref_year = temp["YrSold"] if "YrSold" in temp.columns else 2010
    temp["HouseAge"] = (ref_year - temp["YearBuilt"]).clip(lower=0)
    bins = [-1, 10, 25, 50, 75, 200]
    labels = ["0–10 yrs", "11–25 yrs", "26–50 yrs", "51–75 yrs", "75+ yrs"]
    temp["AgeTier"] = pd.cut(temp["HouseAge"], bins=bins, labels=labels)
    grouped = (
        temp.groupby("AgeTier", observed=False)["SalePrice"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    grouped["AgeTier"] = grouped["AgeTier"].astype(str)

    fig = px.bar(
        grouped,
        x="AgeTier",
        y="mean",
        title="Average Sale Price by Property Age at Sale",
        text=grouped["mean"].map(lambda v: f"${v:,.0f}" if pd.notna(v) else "N/A"),
        color="mean",
        color_continuous_scale=GREEN_SCALE,
        custom_data=["count", "median"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg: $%{y:,.0f}<br>Median: $%{customdata[1]:,.0f}<br>Homes: %{customdata[0]}<extra></extra>",
    )
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(title="Property Age Tier")
    fig.update_yaxes(title=f"Average Sale Price ({CURRENCY_SYMBOL})", tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    return _apply_estately_layout(fig)


def plot_neighborhood_boxplot(df: pd.DataFrame, top_n: int | None = None) -> go.Figure:
    """Box plot of SalePrice across Ames neighborhoods ordered by median price."""
    medians = df.groupby("Neighborhood")["SalePrice"].median().sort_values(ascending=True)
    if top_n is not None and len(medians) > top_n:
        # Select evenly spread neighborhoods or top/bottom contrast when compacting
        order = medians.tail(top_n).index.tolist()
    else:
        order = medians.index.tolist()

    temp = df[df["Neighborhood"].isin(order)][["Neighborhood", "SalePrice"]].copy()
    temp["Location"] = temp["Neighborhood"].map(
        lambda k: f"{k} — {NEIGHBORHOOD_LABELS.get(k, k)}"
    )
    order_labels = [f"{k} — {NEIGHBORHOOD_LABELS.get(k, k)}" for k in order]

    fig = px.box(
        temp,
        x="SalePrice",
        y="Location",
        category_orders={"Location": order_labels},
        title="Sale Price Distribution by Neighborhood",
        color_discrete_sequence=[SECONDARY_GREEN],
    )
    fig.update_xaxes(
        title=f"Sale Price ({CURRENCY_SYMBOL})",
        tickprefix=CURRENCY_SYMBOL,
        tickformat=",.0f",
        showgrid=True,
        gridcolor=GRID_COLOR,
    )
    fig.update_yaxes(title="", showgrid=False)
    return _apply_estately_layout(fig, height=max(420, min(680, 23 * len(order) + 70)))


def plot_size_vs_price_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of living area vs selling price colored by OverallQual."""
    temp = df.copy()
    temp["Quality"] = temp["OverallQual"].astype(int)
    fig = px.scatter(
        temp,
        x="GrLivArea",
        y="SalePrice",
        color="Quality",
        color_continuous_scale=GREEN_SCALE,
        title="Living Area (GrLivArea) vs Sale Price",
        labels={
            "GrLivArea": "Above-Grade Living Area (sq ft)",
            "SalePrice": f"Sale Price ({CURRENCY_SYMBOL})",
            "Quality": "Quality (1–10)",
        },
        hover_data=["Neighborhood", "BedroomAbvGr", "FullBath", "YearBuilt"],
        opacity=0.76,
    )
    if len(temp) >= 5:
        slope, intercept = np.polyfit(temp["GrLivArea"], temp["SalePrice"], 1)
        x_line = np.linspace(float(temp["GrLivArea"].min()), float(temp["GrLivArea"].max()), 100)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name="Linear Trend",
                line=dict(color=WARM_ACCENT, width=2.2, dash="dash"),
            )
        )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    return _apply_estately_layout(fig, height=400)


def plot_year_built_vs_price(df: pd.DataFrame) -> go.Figure:
    """Scatter & decade average of construction year vs SalePrice."""
    temp = df.copy()
    binned = (
        temp.assign(Decade=(temp["YearBuilt"] // 10) * 10)
        .groupby("Decade")["SalePrice"]
        .mean()
        .reset_index()
    )
    fig = px.scatter(
        temp,
        x="YearBuilt",
        y="SalePrice",
        title="Construction Year vs Sale Price",
        labels={"YearBuilt": "Year Built", "SalePrice": f"Sale Price ({CURRENCY_SYMBOL})"},
        color_discrete_sequence=[SAGE_MID],
        opacity=0.55,
        hover_data=["Neighborhood", "OverallQual", "GrLivArea"],
    )
    fig.add_trace(
        go.Scatter(
            x=binned["Decade"] + 5,
            y=binned["SalePrice"],
            mode="lines+markers",
            name="Decade Average",
            line=dict(color=PRIMARY_GREEN, width=3),
            marker=dict(size=7, color=PRIMARY_GREEN),
        )
    )
    fig.update_yaxes(tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    return _apply_estately_layout(fig, height=400)


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 11) -> go.Figure:
    """Correlation heatmap for the top numeric features most correlated with SalePrice."""
    num_df = df.select_dtypes(include=[np.number]).drop(columns=["Id"], errors="ignore")
    if len(num_df) < 3 or num_df["SalePrice"].nunique() < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Insufficient variance in filtered records to compute correlations.",
            showarrow=False,
        )
        return _apply_estately_layout(fig, height=300)

    corrs = num_df.corr(numeric_only=True)["SalePrice"].abs().dropna().sort_values(ascending=False)
    selected_cols = corrs.head(top_n).index.tolist()
    corr_matrix = num_df[selected_cols].corr(numeric_only=True).round(2)

    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=["#9B6B32", "#F7F8F5", "#2E705B", "#163D32"],
        zmin=-1,
        zmax=1,
        title=f"Correlation Heatmap (Top {len(selected_cols)} Numeric Features)",
    )
    return _apply_estately_layout(fig, height=500)


def plot_prediction_percentile_gauge(
    predicted_price: float,
    price_stats: dict[str, Any],
) -> go.Figure:
    """Visual market-position indicator comparing predicted price against historical quartiles."""
    min_p = float(price_stats["min"])
    q25 = float(price_stats["q25"])
    med = float(price_stats["median"])
    q75 = float(price_stats["q75"])
    p95 = float(price_stats["p95"])
    max_p = max(float(price_stats["max"]), predicted_price * 1.05)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=predicted_price,
            number={"prefix": CURRENCY_SYMBOL, "valueformat": ",.0f", "font": {"color": PRIMARY_GREEN}},
            delta={"reference": med, "prefix": CURRENCY_SYMBOL, "valueformat": ",.0f"},
            title={"text": "Market Position vs Historical Sales", "font": {"size": 14, "color": TEXT_DARK}},
            gauge={
                "axis": {"range": [min_p, max_p], "tickprefix": CURRENCY_SYMBOL, "tickformat": ",.0f"},
                "bar": {"color": PRIMARY_GREEN},
                "steps": [
                    {"range": [min_p, q25], "color": "#F0F2EF"},
                    {"range": [q25, med], "color": "#DDE9DF"},
                    {"range": [med, q75], "color": "#BBD4C2"},
                    {"range": [q75, p95], "color": "#89B79D"},
                    {"range": [p95, max_p], "color": "#E6D5B8"},
                ],
                "threshold": {
                    "line": {"color": WARM_ACCENT, "width": 3},
                    "thickness": 0.8,
                    "value": med,
                },
            },
        )
    )
    return _apply_estately_layout(fig, height=290)


def plot_model_comparison(models_dict: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing 5-fold CV RMSE and Held-Out Test RMSE across models."""
    rows = []
    for name, info in models_dict.items():
        rows.append(
            {
                "Model": name,
                "CV RMSE": info["cv_metrics"]["rmse_mean"],
                "Test RMSE": info["test_metrics"]["rmse"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("CV RMSE", ascending=True)

    fig = go.Figure(
        data=[
            go.Bar(name="5-Fold CV RMSE", x=comp_df["Model"], y=comp_df["CV RMSE"], marker_color=PRIMARY_GREEN),
            go.Bar(name="Held-Out Test RMSE", x=comp_df["Model"], y=comp_df["Test RMSE"], marker_color=SAGE_MID),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Model Comparison: 5-Fold Cross-Validation vs Held-Out Test RMSE",
        yaxis_title=f"RMSE ({CURRENCY_SYMBOL})",
        yaxis_tickprefix=CURRENCY_SYMBOL,
        yaxis_tickformat=",.0f",
        xaxis_tickangle=-18,
    )
    return _apply_estately_layout(fig, height=410)


def plot_actual_vs_predicted(model_info: dict[str, Any]) -> go.Figure:
    """Scatter plot of genuine held-out actual SalePrice vs predicted SalePrice."""
    actual = np.asarray(model_info["test_actual"], dtype=float)
    pred = np.asarray(model_info["test_predictions"], dtype=float)
    min_val = float(min(actual.min(), pred.min()))
    max_val = float(max(actual.max(), pred.max()))

    fig = px.scatter(
        x=actual,
        y=pred,
        title=f"Actual vs Predicted SalePrice — {model_info['name']} (n={len(actual)})",
        labels={"x": f"Actual SalePrice ({CURRENCY_SYMBOL})", "y": f"Predicted SalePrice ({CURRENCY_SYMBOL})"},
        color_discrete_sequence=[SECONDARY_GREEN],
        opacity=0.75,
    )
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Prediction (y = x)",
            line=dict(color=WARM_ACCENT, width=2.2, dash="dash"),
        )
    )
    fig.update_xaxes(tickprefix=CURRENCY_SYMBOL, tickformat=",.0f", showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    return _apply_estately_layout(fig, height=400)


def plot_residuals_distribution(model_info: dict[str, Any]) -> go.Figure:
    """Histogram of held-out test residual errors (Actual - Predicted)."""
    residuals = np.asarray(model_info["test_residuals"], dtype=float)
    fig = px.histogram(
        x=residuals,
        nbins=34,
        title=f"Residual Error Distribution — {model_info['name']}",
        labels={"x": f"Residual Error: Actual − Predicted ({CURRENCY_SYMBOL})"},
        color_discrete_sequence=[PRIMARY_GREEN],
        opacity=0.85,
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=WARM_ACCENT, line_width=2.2)
    fig.update_xaxes(tickprefix=CURRENCY_SYMBOL, tickformat=",.0f")
    fig.update_yaxes(title="Test Properties")
    return _apply_estately_layout(fig, height=400)


def plot_cv_folds(model_info: dict[str, Any]) -> go.Figure:
    """Bar chart showing RMSE across the 5 cross-validation folds."""
    fold_rmse = model_info["cv_metrics"]["fold_rmse"]
    fold_r2 = model_info["cv_metrics"]["fold_r2"]
    folds = [f"Fold {i}" for i in range(1, len(fold_rmse) + 1)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=folds,
                y=fold_rmse,
                marker_color=SECONDARY_GREEN,
                text=[f"${v:,.0f} (R²={r:.3f})" for v, r in zip(fold_rmse, fold_r2)],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"5-Fold Cross-Validation Stability — {model_info['name']}",
        yaxis_title=f"Fold RMSE ({CURRENCY_SYMBOL})",
        yaxis_tickprefix=CURRENCY_SYMBOL,
        yaxis_tickformat=",.0f",
    )
    return _apply_estately_layout(fig, height=360)


def plot_feature_importance_bar(
    items: list[dict[str, Any]],
    value_key: str,
    title: str,
    xaxis_title: str,
    error_key: str | None = None,
    value_format: str = ".4f",
) -> go.Figure:
    """Horizontal bar chart for permutation or model-native feature importance."""
    top = items[:12]
    df_imp = pd.DataFrame(top).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=df_imp[value_key],
            y=df_imp["feature"],
            orientation="h",
            marker_color=PRIMARY_GREEN,
            error_x=dict(type="data", array=df_imp[error_key], visible=True, color=WARM_ACCENT) if error_key else None,
            text=[f"{v:{value_format}}" for v in df_imp[value_key]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=False)
    return _apply_estately_layout(fig, height=max(350, 29 * len(df_imp) + 80))


def format_house_style(val: str) -> str:
    return HOUSE_STYLE_LABELS.get(val, val)
