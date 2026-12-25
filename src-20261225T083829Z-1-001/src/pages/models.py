"""Page 5: Machine Learning Model Intelligence & Evaluation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import CURRENCY_SYMBOL, METRIC_EXPLANATIONS
from src.ui_charts import (
    plot_actual_vs_predicted,
    plot_cv_folds,
    plot_feature_importance_bar,
    plot_model_comparison,
    plot_residuals_distribution,
)
from src.ui_components import (
    render_chart_caption,
    render_kpi_card,
    render_metric_badges,
    render_page_header,
    render_section_heading,
)


def render_model_performance(eval_data: dict[str, Any]) -> None:
    """Render Page 5 — ESTATELY Model Performance."""
    render_page_header(
        "MODEL INTELLIGENCE",
        "Model Intelligence & Evaluation",
        "Understand how accurately the Machine Learning models estimate house prices using genuine 5-fold cross-validation and held-out test metrics.",
    )

    split_cfg = eval_data["split_config"]
    models_dict = eval_data["models"]
    best_name = eval_data["best_model_name"]
    best_info = models_dict[best_name]
    best_cv = best_info["cv_metrics"]
    best_test = best_info["test_metrics"]

    # Best Model Card
    st.markdown(
        f"""
        <div class="est-prediction-card">
            <div class="est-eyebrow">SELECTED CHAMPION PIPELINE ({split_cfg['cv_folds']}-FOLD CV WINNER)</div>
            <div class="est-prediction-price" style="font-size:1.85rem;">{best_name}</div>
            <div class="est-prediction-meta">
                Selected strictly by lowest 5-fold CV RMSE on the {split_cfg['train_rows']:,}-row training split,
                then evaluated once on {split_cfg['test_rows']:,} unseen held-out properties.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_metric_badges(
        [
            ("CV RMSE", f"${best_cv['rmse_mean']:,.0f}"),
            ("Test MAE", f"${best_test['mae']:,.0f}"),
            ("Test RMSE", f"${best_test['rmse']:,.0f}"),
            ("Test R²", f"{best_test['r2']:.4f}"),
            ("Test MAPE", f"{best_test['mape']:.2f}%"),
        ]
    )

    # Full Algorithm Comparison Table
    render_section_heading(
        "ALGORITHM BENCHMARK",
        "Cross-Validation & Held-Out Test Comparison",
        "All metrics are read directly from saved training outputs (`models/evaluation_results.json`) — models are never retrained on page navigation.",
    )
    rows = []
    for name, info in models_dict.items():
        cv_m = info["cv_metrics"]
        te_m = info["test_metrics"]
        rows.append(
            {
                "Algorithm": f"★ {name}" if name == best_name else name,
                "CV RMSE ($)": cv_m["rmse_mean"],
                "CV MAE ($)": cv_m["mae_mean"],
                "CV R²": cv_m["r2_mean"],
                "Test MAE ($)": te_m["mae"],
                "Test MSE ($²)": te_m["mse"],
                "Test RMSE ($)": te_m["rmse"],
                "Test R²": te_m["r2"],
                "Test MAPE (%)": te_m["mape"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("CV RMSE ($)", ascending=True)
    st.dataframe(
        comp_df.style.format(
            {
                "CV RMSE ($)": "${:,.0f}",
                "CV MAE ($)": "${:,.0f}",
                "CV R²": "{:.4f}",
                "Test MAE ($)": "${:,.0f}",
                "Test MSE ($²)": "{:,.0f}",
                "Test RMSE ($)": "${:,.0f}",
                "Test R²": "{:.4f}",
                "Test MAPE (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.plotly_chart(plot_model_comparison(models_dict), use_container_width=True)

    # Interactive Individual Model Diagnostics
    render_section_heading(
        "MODEL DIAGNOSTICS",
        "Inspect Any Implemented Algorithm",
    )
    model_names = list(models_dict.keys())
    default_idx = model_names.index(best_name) if best_name in model_names else 0
    selected = st.selectbox("Select Model to Inspect", options=model_names, index=default_idx)
    info = models_dict[selected]
    st.caption(info["description"])

    te = info["test_metrics"]
    cv_m = info["cv_metrics"]
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Held-Out MAE", f"{CURRENCY_SYMBOL}{te['mae']:,.0f}", f"CV MAE: ${cv_m['mae_mean']:,.0f}")
    with m2:
        render_kpi_card("Held-Out RMSE", f"{CURRENCY_SYMBOL}{te['rmse']:,.0f}", f"CV RMSE: ${cv_m['rmse_mean']:,.0f}")
    with m3:
        render_kpi_card("Held-Out R²", f"{te['r2']:.4f}", f"CV R²: {cv_m['r2_mean']:.4f}", highlight=True)
    with m4:
        render_kpi_card("Held-Out MSE", f"{te['mse']:,.0f}", "Squared dollar error")
    with m5:
        render_kpi_card("Held-Out MAPE", f"{te['mape']:.2f}%", "Mean abs % error")

    d1, d2 = st.columns(2, gap="medium")
    with d1:
        st.plotly_chart(plot_actual_vs_predicted(info), use_container_width=True)
        render_chart_caption("Points closer to the dashed y = x line represent more accurate predictions on unseen test homes.")
    with d2:
        st.plotly_chart(plot_residuals_distribution(info), use_container_width=True)
        render_chart_caption("Centered residual errors near $0 indicate low systematic bias across test predictions.")

    st.plotly_chart(plot_cv_folds(info), use_container_width=True)

    # Feature & Permutation Importance
    render_section_heading(
        "INTERPRETABILITY",
        f"Feature & Permutation Importance — {selected}",
        "Predictive association reflects signal inside the fitted pipeline and does not imply causal impact.",
    )
    i1, i2 = st.columns(2, gap="medium")
    with i1:
        perm_items = info.get("permutation_importance", [])
        if perm_items:
            st.plotly_chart(
                plot_feature_importance_bar(
                    perm_items,
                    value_key="importance_mean",
                    error_key="importance_std",
                    title="Permutation Importance (Test RMSE Increase)",
                    xaxis_title="RMSE Increase When Shuffled ($)",
                    value_format=",.0f",
                ),
                use_container_width=True,
            )
        else:
            st.info("Permutation importance is not applicable for the constant Dummy Regressor baseline.")
    with i2:
        mod_items = info.get("model_feature_importance", [])
        if mod_items:
            st.plotly_chart(
                plot_feature_importance_bar(
                    mod_items,
                    value_key="importance",
                    title="Model-Native Feature Importance",
                    xaxis_title="Normalized Importance Share",
                    value_format=".3f",
                ),
                use_container_width=True,
            )
        else:
            st.info("Model-native feature weights are not applicable for the Dummy Regressor baseline.")

    with st.expander("Beginner-Friendly Explanation of Regression Metrics", expanded=True):
        for metric, desc in METRIC_EXPLANATIONS.items():
            st.markdown(f"- **{metric}:** {desc}")
        st.markdown(
            "- **Why no percentage 'accuracy'?** Classification tasks predict discrete categories and report % accuracy. "
            "House price prediction estimates continuous dollar prices, so error-magnitude metrics (MAE, RMSE, MSE, R², MAPE) are the proper scientific standard."
        )
